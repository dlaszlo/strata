/* Single-token CUDA arithmetic adapted from llama.cpp ggml-cuda/
   quantize.cu, mmvq.cu, vecdotq.cuh, mmvf.cu and dequantize.cuh (2026-12-10).
MIT License

Copyright (c) 2023-2026 The ggml authors

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
*/
#pragma once

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <stdexcept>

namespace strata::comet {
namespace dense_detail {

struct Q4K {
    __half d, dmin;
    uint8_t scales[12], qs[128];
};
struct Q6K {
    uint8_t lo[128], hi[64];
    int8_t scales[16];
    __half d;
};
struct alignas(4) Activation {
    __half d, sum;
    int8_t qs[32];
};
static_assert(sizeof(Q4K) == 144 && sizeof(Q6K) == 210 && sizeof(Activation) == 36);

constexpr unsigned full = 0xffffffffu;
__device__ inline float warp_sum(float x) {
#pragma unroll
    for (int i = 16; i; i >>= 1) x += __shfl_xor_sync(full, x, i);
    return x;
}

// Q8_1 uses the unrounded scale for codes. The reference build uses
// -use_fast_math, including the division immediately before roundf.
static __global__ void quantize(const float *x, Activation *a, int xs) {
    x += size_t(blockIdx.y) * xs;
    a += size_t(blockIdx.y) * gridDim.x * 8;
    const int i = blockIdx.x * 256 + threadIdx.x;
    const int lane = threadIdx.x % 32;
    const float v = x[i];
    float peak = fabsf(v);
#pragma unroll
    for (int bit = 16; bit; bit >>= 1)
        peak = fmaxf(peak, __shfl_xor_sync(full, peak, bit));
    const float d = __fdividef(peak, 127.f);
    const int code = d ? int(roundf(__fdividef(v, d))) : 0;
    Activation &b = a[i / 32];
    b.qs[lane] = int8_t(code);
    const int sum = __reduce_add_sync(full, code);
    if (!lane) {
        b.d = __float2half_rn(d);
        b.sum = __float2half_rn(sum * d);
    }
}

// Q6_K alternates 4-byte and 2-byte block alignment.
__device__ inline int word(const void *p) {
    int bits;
    memcpy(&bits, p, sizeof(bits));
    return bits;
}

__device__ inline void scale_min(const uint8_t *s, int group, int &scale, int &minimum) {
    if (group < 4) {
        scale = s[group] & 63;
        minimum = s[group + 4] & 63;
    } else {
        scale = (s[group + 4] & 15) | ((s[group - 4] >> 6) << 4);
        minimum = (s[group + 4] >> 4) | ((s[group] >> 6) << 4);
    }
}

// Each of 16 lanes handles two groups of eight values. Keep the two
// contributions to the affine dot separate until the superblock scales.
__device__ __forceinline__ float dot(const Q4K &b, const Activation *a, int lane) {
    const int group = 2 * (lane / 4), j = 4 * (lane % 4);
    const uint8_t *p = b.qs + 16 * group + j;
    const int lo = word(p), hi = word(p + 16);
    float pos = 0.f, neg = 0.f;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const Activation &v = a[group + i];
        const int u = word(v.qs + j), w = word(v.qs + j + 16);
        const int x = (lo >> (4 * i)) & 0x0f0f0f0f;
        const int y = (hi >> (4 * i)) & 0x0f0f0f0f;
        const int dp = __dp4a(y, w, __dp4a(x, u, 0));
        const int sum = __dp4a(0x01010101, w, __dp4a(0x01010101, u, 0));
        int scale, minimum;
        scale_min(b.scales, group + i, scale, minimum);
        pos += __half2float(v.d) * (dp * scale);
        neg += __half2float(v.d) * (sum * minimum);
    }
    return __half2float(b.d) * pos - __half2float(b.dmin) * neg;
}

__device__ __forceinline__ float dot(const Q6K &b, const Activation *a, int lane) {
    const int half_block = lane / 8, stripe = (lane / 4) % 2, j = 8 * (lane % 4);
    float total = 0.f;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const Activation &v = a[4 * half_block + stripe + 2 * i];
        int dp = 0;
#pragma unroll
        for (int k = 0; k < 8; k += 4) {
            const unsigned lo = word(b.lo + 8 * lane + k);
            const unsigned hi = word(b.hi + 32 * half_block + j + k);
            const int codes = ((lo >> (4 * i)) & 0x0f0f0f0fu) |
                              (((hi >> (2 * stripe + 4 * i)) & 0x03030303u) << 4);
            const int u = word(v.qs + j + k);
            dp = __dp4a(codes, u, dp);
            dp = __dp4a(int(0xe0e0e0e0u), u, dp); // subtract 32 from each code
        }
        const int scale = b.scales[8 * half_block + (lane % 8) / 2 + 4 * i];
        total += __half2float(v.d) * (dp * scale);
    }
    return __half2float(b.d) * total;
}

template<class Block>
static __global__ void mmvq(const Block *weights, int blocks, const Activation *a, float *out) {
    const int tid = threadIdx.x, lane = tid % 32;
    const Block *row = weights + size_t(blockIdx.x) * blocks;
    float sum = 0.f;
    for (int i = tid / 16; i < blocks; i += 8)
        sum += dot(row[i], a + 8 * i, tid % 16);

    // Ada MMVQ first adds corresponding lanes of warps 1, 2, 3 into
    // warp 0 in that order. Only then does it perform the XOR tree.
    __shared__ float partial[96];
    if (tid >= 32) partial[tid - 32] = sum;
    __syncthreads();
    if (tid >= 32) return;
#pragma unroll
    for (int i = 0; i < 3; ++i) sum += partial[32 * i + lane];
    sum = warp_sum(sum);
    if (!lane) out[blockIdx.x] = sum;
}

template<class T>
static __global__ void router(const T *weights, int cols, const float *x, float *out) {
    const int tid = threadIdx.x;
    const T *row = weights + size_t(blockIdx.x) * cols;
    float sum = 0.f;
    for (int j = 2 * tid; j < cols; j += 2 * blockDim.x) {
        sum += float(row[j]) * x[j];
        sum += float(row[j + 1]) * x[j + 1];
    }
    sum = warp_sum(sum);
    __shared__ float partial[8];
    if (tid % 32 == 0) partial[tid / 32] = sum;
    __syncthreads();
    if (tid < 32) {
        sum = warp_sum(tid < blockDim.x / 32 ? partial[tid] : 0.f);
        if (!tid) out[blockIdx.x] = sum;
    }
}

// As in native_mmvq_multi_kernel, keep the same lane assignment and
// accumulation order for each token. Unroll the token loop so the invariant
// packed weights and their scales can stay in registers across the tile.
template<int N, class Block>
static __global__ void mmvq_batch(const Block *__restrict__ weights, int blocks,
                                  const Activation *__restrict__ a, float *out,
                                  int n, int ys) {
    const int tid = threadIdx.x, first = N * blockIdx.y;
    const Block *row = weights + size_t(blockIdx.x) * blocks;
    float sum[N] = {};
    for (int i = tid / 16; i < blocks; i += 8) {
        const auto &w = row[i];
#pragma unroll
        for (int c = 0; c < N; ++c) {
            // A partial final tile repeats a valid input for unused lanes.
            // Keeping weight decoding unconditional helps common loads hoist.
            const int token = first + c < n ? first + c : first;
            sum[c] += dot(w, a + (size_t(token) * blocks + i) * 8, tid % 16);
        }
    }

    // Give each warp its own columns to reduce. Add the four warp
    // contributions in scalar order before the lane-wise XOR reduction.
    __shared__ float partial[N][128];
#pragma unroll
    for (int c = 0; c < N; ++c) partial[c][tid] = sum[c];
    __syncthreads();
    const int lane = tid % 32;
    for (int c = tid / 32; c < N && first + c < n; c += 4) {
        float s = partial[c][lane];
#pragma unroll
        for (int k = 1; k < 4; ++k) s += partial[c][32 * k + lane];
        s = warp_sum(s);
        if (!lane) out[size_t(first + c) * ys + blockIdx.x] = s;
    }
}

template<int N, class T>
static __global__ void router_batch(const T *__restrict__ weights, int cols,
                                    const float *__restrict__ x, float *out,
                                    int n, int xs, int ys) {
    const int tid = threadIdx.x, first = N * blockIdx.y;
    const T *row = weights + size_t(blockIdx.x) * cols;
    float sum[N] = {};
    for (int j = 2 * tid; j < cols; j += 2 * blockDim.x) {
        const float u = float(row[j]), v = float(row[j + 1]);
#pragma unroll
        for (int c = 0; c < N; ++c) {
            if (first + c < n) {
                const float *token = x + size_t(first + c) * xs;
                sum[c] += u * token[j];
                sum[c] += v * token[j + 1];
            }
        }
    }
    __shared__ float partial[N][8];
#pragma unroll
    for (int c = 0; c < N; ++c) {
        const float s = warp_sum(sum[c]);
        if (tid % 32 == 0) partial[c][tid / 32] = s;
    }
    __syncthreads();
    const int lane = tid % 32, warps = blockDim.x / 32;
    for (int c = tid / 32; c < N && first + c < n; c += warps) {
        const float s = warp_sum(lane < warps ? partial[c][lane] : 0.f);
        if (!lane) out[size_t(first + c) * ys + blockIdx.x] = s;
    }
}

inline int router_threads(int cols) {
    // Match MMVF's smallest warp multiple attaining the fewest passes.
    const int passes = 1 + (cols - 1) / 512;
    return 32 * (1 + (cols - 1) / (64 * passes));
}

template<int N>
inline void launch_batch(const void *weights, int type, int cols, int rows, const float *x,
                         float *y, Activation *a, cudaStream_t stream, int n, int xs, int ys) {
    const dim3 grid(rows, (n + N - 1) / N);
    if (type == 0)
        router_batch<N><<<grid, router_threads(cols), 0, stream>>>(
            static_cast<const float *>(weights), cols, x, y, n, xs, ys);
    else if (type == 30)
        router_batch<N><<<grid, router_threads(cols), 0, stream>>>(
            static_cast<const __nv_bfloat16 *>(weights), cols, x, y, n, xs, ys);
    else if (type == 12)
        mmvq_batch<N><<<grid, 128, 0, stream>>>(static_cast<const Q4K *>(weights), cols / 256, a, y, n, ys);
    else
        mmvq_batch<N><<<grid, 128, 0, stream>>>(static_cast<const Q6K *>(weights), cols / 256, a, y, n, ys);
}

static __global__ void lookup(const Q4K *weights, int token, float *out) {
    const Q4K &b = weights[size_t(token) * 16 + blockIdx.x];
    const int j = threadIdx.x, group = j / 32;
    int scale, minimum;
    scale_min(b.scales, group, scale, minimum);
    const int byte = b.qs[32 * (group / 2) + j % 32];
    const int code = (byte >> (4 * (group % 2))) & 15;
    out[blockIdx.x * 256 + j] = (__half2float(b.d) * scale) * code - __half2float(b.dmin) * minimum;
}

} // namespace dense_detail

// GGUF row-major matrix. Quantized calls need 36 bytes per 32 input
// elements in device scratch. The stream orders quantization and use.
inline void matvec(const void *weights, int type, int cols, int rows, const float *x,
                   float *y, void *scratch, cudaStream_t stream) {
    using namespace dense_detail;
    if (rows <= 0 || cols <= 0 || cols % 2)
        throw std::invalid_argument("invalid Comet matvec shape");
    if (type == 0 || type == 30) {
        const int threads = router_threads(cols);
        if (type == 0)
            router<<<rows, threads, 0, stream>>>(static_cast<const float *>(weights), cols, x, y);
        else
            router<<<rows, threads, 0, stream>>>(static_cast<const __nv_bfloat16 *>(weights), cols, x, y);
        return;
    }
    if (type != 12 && type != 14)
        throw std::invalid_argument("unsupported Comet matvec GGUF type");
    if (cols % 256 || !scratch || size_t(cols / 32) * sizeof(Activation) > (1u << 20))
        throw std::invalid_argument("invalid Comet quantized shape or scratch");
    auto *a = static_cast<Activation *>(scratch);
    quantize<<<cols / 256, 256, 0, stream>>>(x, a, cols);
    if (type == 12)
        mmvq<<<rows, 128, 0, stream>>>(static_cast<const dense_detail::Q4K *>(weights), cols / 256, a, y);
    else
        mmvq<<<rows, 128, 0, stream>>>(static_cast<const dense_detail::Q6K *>(weights), cols / 256, a, y);
}

// Project n independent input rows. The caller supplies distinct input
// and output buffers with token strides in floats. Q4_K and Q6_K require
// n * (cols / 32) * sizeof(Activation) bytes of stream-ordered scratch.
inline void matvec_batch(const void *weights, int type, int cols, int rows, const float *x,
                         float *y, void *scratch, cudaStream_t stream, int n, int xs, int ys) {
    if (n == 1) return matvec(weights, type, cols, rows, x, y, scratch, stream);
    if (n < 1 || n > 2048 || xs < cols || ys < rows || rows <= 0 || cols <= 0 || cols % 2)
        throw std::invalid_argument("invalid Comet matvec batch shape");
    auto *a = static_cast<dense_detail::Activation *>(scratch);
    if (type == 12 || type == 14) {
        if (cols % 256 || !a || size_t(cols / 32) * sizeof(*a) > (1u << 20))
            throw std::invalid_argument("invalid Comet quantized shape or scratch");
        dense_detail::quantize<<<dim3(cols / 256, n), 256, 0, stream>>>(x, a, xs);
    } else if (type != 0 && type != 30) {
        throw std::invalid_argument("unsupported Comet matvec GGUF type");
    }
    if (n <= 4)
        dense_detail::launch_batch<4>(weights, type, cols, rows, x, y, a, stream, n, xs, ys);
    else
        dense_detail::launch_batch<8>(weights, type, cols, rows, x, y, a, stream, n, xs, ys);
}

inline void embed(const void *weights, int token, float *out, cudaStream_t stream) {
    if (token < 0) throw std::invalid_argument("negative Comet token");
    dense_detail::lookup<<<16, 256, 0, stream>>>(static_cast<const dense_detail::Q4K *>(weights), token, out);
}
} // namespace strata::comet
