/* Attention, rotation and quantization adapted from llama.cpp ggml-cuda/fwht.cu,
   cpy-utils.cuh, fattn-vec.cuh and fattn-common.cuh (2026-12-10).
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

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math_constants.h>
#include <cstring>
#include <cfloat>
#include <cstddef>
#include <cstdint>
#include <stdexcept>

namespace strata::comet {
namespace attention_detail {

constexpr unsigned mask = 0xffffffffu;
constexpr float scale = 0.08838834764831844f; // 1/sqrt(128)
struct Q8 {
    __half d;
    int8_t code[32];
};
static_assert(sizeof(Q8) == 34);

// A warp holds one head in stripes of 32. The two 64-wide V transforms
// are independent and self-inverse. Scale before the first butterfly.
template<bool Value>
__device__ inline void rotate(float (&x)[4]) {
    const int lane = threadIdx.x;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        x[j] = __fmul_rn(x[j], Value ? 0.125f : scale);
#pragma unroll
        for (int bit = 1; bit < 32; bit *= 2) {
            float other = __shfl_xor_sync(mask, x[j], bit);
            x[j] = (lane & bit) ? other - x[j] : x[j] + other;
        }
    }
#pragma unroll
    for (int bit = 1; bit < (Value ? 2 : 4); bit *= 2) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            if (!(j & bit)) {
                float a = x[j], b = x[j + bit];
                x[j] = a + b;
                x[j + bit] = a - b;
            }
        }
    }
}

template<int Width>
__device__ inline float abs_scale(float amax) {
#pragma unroll
    for (int i = Width / 2; i; i >>= 1)
        amax = fmaxf(amax, __shfl_xor_sync(mask, amax, i));
    return __fdividef(amax, 127.0f);
}

// Contiguous K plane then V plane, each [capacity, 2, 128].
template<bool Draft>
static __global__ void append(void *cache, int capacity, int pos, float *q,
                              const float *k, const float *v) {
    const int lane = threadIdx.x;
    const int row = blockIdx.x;
    const bool value = row >= 2;
    const int offset = (row & 1) * 128 + lane;
    const int dst = 2 * (pos + (value ? capacity : 0)) + (row & 1);
    if constexpr (Draft) {
#pragma unroll
        for (int j = 0; j < 4; ++j)
            static_cast<__half *>(cache)[128 * dst + 32 * j + lane] =
                __float2half_rn((value ? v : k)[offset + 32 * j]);
    } else {
        const bool query = row >= 4;
        float *query_head = q + (query ? (row - 4) * 128 : 0);
        const float *src = query ? query_head + lane : (value ? v : k) + offset;
        float x[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) x[j] = src[32 * j];
        if (value && !query) rotate<true>(x);
        else rotate<false>(x);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            if (query) {
                query_head[32 * j + lane] = x[j];
            } else {
                Q8 &b = static_cast<Q8 *>(cache)[4 * dst + j];
                float d = abs_scale<32>(fabsf(x[j]));
                if (!lane) b.d = __float2half_rn(d);
                // ggml rounds ties away from zero using the unrounded scale.
                b.code[lane] = int8_t(roundf(x[j] * (d ? __fdividef(1.f, d) : 0.f)));
            }
        }
    }
}

// The Ada Q8 vector kernel in ggml-cuda/fattn-vec.cuh processes 128
// positions per tile. A warp keeps one denominator per token lane and
// accumulates its 32 value vectors in time order. Matching the two trees
// matters because the next projection rounds the result to Q8_1.
__device__ inline float warp_sum(float a) {
#pragma unroll
    for (int i = 16; i; i >>= 1) a += __shfl_xor_sync(mask, a, i);
    return a;
}

static __global__ void target(const Q8 *cache, int capacity, int pos,
                              const float *q, float *out) {
    const int lane = threadIdx.x, w = threadIdx.y, head = blockIdx.x;
    const int col = 4 * lane, split = w / 4;
    const int count = blockDim.y / 4;
    float query[4], peak = 0;
    int packed = 0;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        query[j] = q[head * 128 + col + j] * scale;
        peak = fmaxf(peak, fabsf(query[j]));
    }
    const float qd = abs_scale<8>(peak);
#pragma unroll
    for (int j = 0; j < 4; ++j)
        reinterpret_cast<int8_t *>(&packed)[j] =
            qd ? int8_t(roundf(__fdividef(query[j], qd))) : 0;

    float hi = -FLT_MAX / 2.f, sum = 0.f, acc[4] = {};
    const Q8 *keys = cache + 4 * (head / 16) + lane / 8;
    const Q8 *values = keys + capacity * 8;
    for (int t = 32 * w; t <= pos; t += 128 * count) {
        const int n = min(32, pos - t + 1);
        float score = -CUDART_INF_F, next = hi;
        for (int i = 0; i < n; ++i) {
            const Q8 &key = keys[8 * (t + i)];
            int codes;
            memcpy(&codes, key.code + col % 32, 4);
            const float dot = warp_sum((__half2float(key.d) * qd) * __dp4a(codes, packed, 0));
            if (i == lane) score = dot;
            next = fmaxf(next, dot + 3.f * 0.6931f);
        }
        const float keep = expf(hi - next), weight = expf(score - next);
        sum = sum * keep + weight;
        // The reference CUDA compiler fuses the rescale with the first
        // addition, rounding the first weighted V separately on each tile.
        for (int i = 0; i < n; ++i) {
            const float a = __shfl_sync(mask, weight, i);
            const Q8 &v = values[8 * (t + i)];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float val = __half2float(v.d) * v.code[col % 32 + j];
                acc[j] = i == 0 ? __fmaf_rn(keep, acc[j], __fmul_rn(a, val))
                                : __fmaf_rn(a, val, acc[j]);
            }
        }
        hi = next;
    }

    __shared__ float maxima[16], sums[16], parts[16][128];
    if (!lane) maxima[w] = hi;
    __syncthreads();
    float top = maxima[4 * split];
#pragma unroll
    for (int i = 1; i < 4; ++i) top = fmaxf(top, maxima[4 * split + i]);
    float factor = expf(hi - top);
    sum = warp_sum(sum * factor);
    if (!lane) sums[w] = sum;
#pragma unroll
    for (int j = 0; j < 4; ++j) parts[w][col + j] = acc[j] * factor;
    __syncthreads();
    if (w) return;
    float global = maxima[0];
    for (int i = 1; i < 4 * count; ++i) global = fmaxf(global, maxima[i]);
    float denom = 0.f, result[4] = {};
    for (int s = 0; s < count; ++s) {
        float local = maxima[4 * s], vec[4] = {};
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            local = fmaxf(local, maxima[4 * s + i]);
#pragma unroll
            for (int j = 0; j < 4; ++j) vec[j] += parts[4 * s + i][32 * j + lane];
        }
        float weight = expf(local - global);
        const float subtotal = warp_sum(lane < 4 ? sums[4 * s + lane] : 0.f);
        denom += weight * subtotal;
#pragma unroll
        for (int j = 0; j < 4; ++j) result[j] += weight * vec[j];
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) result[j] /= denom;
    rotate<true>(result);
#pragma unroll
    for (int j = 0; j < 4; ++j) out[128 * head + 32 * j + lane] = result[j];
}

inline void decode_target(const Q8 *cache, int capacity, int position,
                          const float *q, float *out, cudaStream_t stream) {
    // For 32 heads the reference dispatch on the 66-SM 4070 Ti Super
    // fits two CTAs per SM and selects four partitions once the padded
    // cache exceeds 256 rows. Omit a completely masked second partition.
    const int splits = position < 128 ? 1 : position < 256 ? 2 : 4;
    target<<<32, dim3(32, 4 * splits), 0, stream>>>(
        cache, capacity, position, q, out);
}

constexpr int draft_warps = 8;

// Each warp accumulates a disjoint sequence of tokens. The final warp
// merge rescales both numerator and denominator to the global maximum.
static __global__ void decode_draft(const void *cache, int capacity, int pos,
                              const float *q, float *out) {
    const int lane = threadIdx.x, w = threadIdx.y, head = blockIdx.x;
    const int col = 4 * lane;
    float query[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) query[j] = q[head * 128 + col + j] * scale;
    float hi = -CUDART_INF_F, sum = 0, acc[4] = {};
    for (int t = w; t <= pos; t += draft_warps) {
        const int row = t * 2 + head / 16;
        float score = 0, val[4];
        const __half *key = static_cast<const __half *>(cache) + row * 128 + col;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            score += query[j] * __half2float(key[j]);
            val[j] = __half2float(key[capacity * 256 + j]);
        }
        score = warp_sum(score);
        const float next = fmaxf(hi, score);
        const float keep = expf(hi - next), weight = expf(score - next);
        sum = sum * keep + weight;
#pragma unroll
        for (int j = 0; j < 4; ++j) acc[j] = acc[j] * keep + weight * val[j];
        hi = next;
    }

    __shared__ float maxima[draft_warps], sums[draft_warps], values[draft_warps][128];
    if (!lane) {
        maxima[w] = hi;
        sums[w] = sum;
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) values[w][col + j] = acc[j];
    __syncthreads();
    if (w) return;
    float top = maxima[0], denom = 0, result[4] = {};
#pragma unroll
    for (int i = 1; i < draft_warps; ++i) top = fmaxf(top, maxima[i]);
#pragma unroll
    for (int i = 0; i < draft_warps; ++i) {
        float weight = expf(maxima[i] - top);
        denom += weight * sums[i];
#pragma unroll
        for (int j = 0; j < 4; ++j) result[j] += weight * values[i][32 * j + lane];
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) result[j] /= denom;
#pragma unroll
    for (int j = 0; j < 4; ++j) out[128 * head + 32 * j + lane] = result[j];
}
} // namespace attention_detail

inline size_t kv_bytes(int capacity, bool draft) {
    if (capacity < 0) throw std::invalid_argument("negative Comet KV capacity");
    return size_t(capacity) * (draft ? 512 * sizeof(__half) : 16 * sizeof(attention_detail::Q8));
}

// One layer, one sequence. Positions [0, position) must already be valid.
// Overwriting position hides all later rows. Target Q is rotated in place.
inline void attend(void *cache, int capacity, int position, bool draft,
                   float *q, float *k, float *v, float *out, cudaStream_t stream) {
    if (position < 0 || position >= capacity)
        throw std::out_of_range("Comet attention position outside KV cache");
    if (draft) {
        const dim3 threads(32, attention_detail::draft_warps);
        attention_detail::append<true><<<4, 32, 0, stream>>>(cache, capacity, position, q, k, v);
        attention_detail::decode_draft<<<32, threads, 0, stream>>>(cache, capacity, position, q, out);
    } else {
        attention_detail::append<false><<<36, 32, 0, stream>>>(cache, capacity, position, q, k, v);
        attention_detail::decode_target(static_cast<const attention_detail::Q8 *>(cache),
                                        capacity, position, q, out, stream);
    }
}
} // namespace strata::comet
