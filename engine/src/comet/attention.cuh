/* Rotation and quantization adapted from llama.cpp ggml-cuda/fwht.cu,
   cpy-utils.cuh and fattn-common.cuh (2026-12-10).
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
    return __fdiv_rn(amax, 127.0f);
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
                b.code[lane] = int8_t(roundf(x[j] * (d ? __fdiv_rn(1.f, d) : 0.f)));
            }
        }
    }
}

constexpr int warps = 8;

// Each warp accumulates a disjoint sequence of tokens. The final warp
// merge rescales both numerator and denominator to the global maximum.
template<bool Draft>
static __global__ void decode(const void *cache, int capacity, int pos,
                              const float *q, float *out) {
    const int lane = threadIdx.x, w = threadIdx.y, head = blockIdx.x;
    const int col = 4 * lane;
    float query[4], qd = 0;
    int packed = 0;
#pragma unroll
    for (int j = 0; j < 4; ++j) query[j] = q[head * 128 + col + j] * scale;
    if constexpr (!Draft) {
        // The Ada vector kernel uses Q8_1 queries with a float scale.
        float amax = 0;
#pragma unroll
        for (int j = 0; j < 4; ++j) amax = fmaxf(amax, fabsf(query[j]));
        qd = abs_scale<8>(amax);
#pragma unroll
        for (int j = 0; j < 4; ++j)
            reinterpret_cast<int8_t *>(&packed)[j] =
                qd ? int8_t(roundf(__fdiv_rn(query[j], qd))) : 0;
    }

    float hi = -CUDART_INF_F, sum = 0, acc[4] = {};
    for (int t = w; t <= pos; t += warps) {
        const int row = t * 2 + head / 16;
        float score = 0, val[4];
        if constexpr (Draft) {
            const __half *key = static_cast<const __half *>(cache) + row * 128 + col;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                score += query[j] * __half2float(key[j]);
                val[j] = __half2float(key[capacity * 256 + j]);
            }
        } else {
            const Q8 *key = static_cast<const Q8 *>(cache) + row * 4 + lane / 8;
            const Q8 *value = key + capacity * 8;
            // Adjacent blocks are only halfword-aligned.
            int codes;
            memcpy(&codes, key->code + col % 32, 4);
            score = (__half2float(key->d) * qd) * __dp4a(codes, packed, 0);
#pragma unroll
            for (int j = 0; j < 4; ++j)
                val[j] = __half2float(value->d) * value->code[col % 32 + j];
        }
#pragma unroll
        for (int i = 16; i; i >>= 1)
            score += __shfl_xor_sync(mask, score, i);
        const float next = fmaxf(hi, score);
        const float keep = expf(hi - next), weight = expf(score - next);
        sum = sum * keep + weight;
#pragma unroll
        for (int j = 0; j < 4; ++j) acc[j] = acc[j] * keep + weight * val[j];
        hi = next;
    }

    __shared__ float maxima[warps], sums[warps], values[warps][128];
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
    for (int i = 1; i < warps; ++i) top = fmaxf(top, maxima[i]);
#pragma unroll
    for (int i = 0; i < warps; ++i) {
        float weight = expf(maxima[i] - top);
        denom += weight * sums[i];
#pragma unroll
        for (int j = 0; j < 4; ++j) result[j] += weight * values[i][32 * j + lane];
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) result[j] /= denom;
    if constexpr (!Draft) rotate<true>(result);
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
    const dim3 threads(32, attention_detail::warps);
    if (draft) {
        attention_detail::append<true><<<4, 32, 0, stream>>>(cache, capacity, position, q, k, v);
        attention_detail::decode<true><<<32, threads, 0, stream>>>(cache, capacity, position, q, out);
    } else {
        attention_detail::append<false><<<36, 32, 0, stream>>>(cache, capacity, position, q, k, v);
        attention_detail::decode<false><<<32, threads, 0, stream>>>(cache, capacity, position, q, out);
    }
}
} // namespace strata::comet
