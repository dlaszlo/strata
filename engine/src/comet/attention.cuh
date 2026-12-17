/* Attention, rotation and quantization adapted from llama.cpp ggml-cuda/fwht.cu,
   cpy-utils.cuh, fattn-vec.cuh, fattn-common.cuh, fattn-mma-f16.cuh and
   mma.cuh (2026-12-10).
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

// Same four Q8_0 scales and 128 codes per head. Put both heads'
// scales at the end so each set of four key packets is 16-byte aligned.
// K groups the four operands of a lane together. V stays in column order.
struct alignas(16) Q8Row {
    int codes[2][32];
    __half d[2][4];
};
static_assert(sizeof(Q8Row) == 8 * sizeof(Q8));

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
__device__ inline void append_row(void *cache, int capacity, int pos, float *q,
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
                Q8Row &b = static_cast<Q8Row *>(cache)[dst / 2];
                float d = abs_scale<32>(fabsf(x[j]));
                if (!lane) b.d[dst % 2][j] = __float2half_rn(d);
                // ggml rounds ties away from zero using the unrounded scale.
                const int idx = value ? 32 * j + lane : 16 * (lane / 4) + 4 * j + lane % 4;
                reinterpret_cast<int8_t *>(b.codes[dst % 2])[idx] =
                    int8_t(roundf(x[j] * (d ? __fdividef(1.f, d) : 0.f)));
            }
        }
    }
}

template<bool Draft>
static __global__ void append(void *cache, int capacity, int pos, float *q,
                              const float *k, const float *v) {
    append_row<Draft>(cache, capacity, pos, q, k, v);
}

static __global__ void append_target_batch(void *cache, int capacity, int start,
                                           float *q, const float *k, const float *v,
                                           int qs, int ks, int vs) {
    const int t = blockIdx.y;
    append_row<false>(cache, capacity, start + t, q + size_t(t) * qs,
                      k + size_t(t) * ks, v + size_t(t) * vs);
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

template<int Heads>
static __global__ void target(const Q8Row *cache, int capacity, int pos,
                              const float *q, float *out, int qs, int os) {
    // Consecutive CTAs read the same K/V heads. Each query has its own
    // inclusive causal bound even after the whole tile has been appended.
    pos += blockIdx.y;
    q += size_t(blockIdx.y) * qs;
    out += size_t(blockIdx.y) * os;
    const int lane = threadIdx.x, w = threadIdx.y, head = blockIdx.x;
    const int col = 4 * lane, split = w / 4;
    const int count = blockDim.y / 4;
    int qp[Heads][4];
    float qscale[Heads][4], hi[Heads], sum[Heads] = {}, acc[Heads][4] = {};
#pragma unroll
    for (int h = 0; h < Heads; ++h) {
        hi[h] = -FLT_MAX / 2.f;
        float query[4], peak = 0.f;
        int packed = 0;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            query[j] = q[(head * Heads + h) * 128 + col + j] * scale;
            peak = fmaxf(peak, fabsf(query[j]));
        }
        const float qd = abs_scale<8>(peak);
#pragma unroll
        for (int j = 0; j < 4; ++j)
            reinterpret_cast<int8_t *>(&packed)[j] =
                qd ? int8_t(roundf(__fdividef(query[j], qd))) : 0;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            qp[h][j] = __shfl_sync(mask, packed, 8 * j + lane % 8);
            qscale[h][j] = __shfl_sync(mask, qd, 8 * j);
        }
    }
    const int kv = head * Heads / 16;
    const Q8Row *values = cache + capacity;
    for (int t = 32 * w; t <= pos; t += 128 * count) {
        const int n = min(32, pos - t + 1);
        float score[Heads], next[Heads], keep[Heads], weight[Heads];
#pragma unroll
        for (int h = 0; h < Heads; ++h) {
            score[h] = -CUDART_INF_F;
            next[h] = hi[h];
        }
        // Eight lanes own a key. Fold the original XOR distances 16
        // and 8 in registers before the remaining three shuffles.
#pragma unroll 2
        for (int i = 0; i < n; i += 4) {
            const int r = i + lane / 8;
            const Q8Row &key = cache[t + (r < n ? r : 0)];
            int4 codes;
            memcpy(&codes, key.codes[kv] + (lane % 8) * 4, sizeof(codes));
            const int c[4] = {codes.x, codes.y, codes.z, codes.w};
#pragma unroll
            for (int h = 0; h < Heads; ++h) {
                float a[4];
#pragma unroll
                for (int j = 0; j < 4; ++j)
                    a[j] = __fmul_rn(__half2float(key.d[kv][j]) * qscale[h][j], float(__dp4a(c[j], qp[h][j], 0)));
                float dot = (a[0] + a[2]) + (a[1] + a[3]);
#pragma unroll
                for (int bit = 4; bit; bit >>= 1) dot += __shfl_xor_sync(mask, dot, bit);
                const float mine = __shfl_sync(mask, dot, 8 * (lane % 4));
                if (i == 4 * (lane / 4) && lane < n) score[h] = mine;
                if (r < n) next[h] = fmaxf(next[h], dot + 3.f * 0.6931f);
            }
        }
#pragma unroll
        for (int h = 0; h < Heads; ++h) {
            next[h] = fmaxf(next[h], __shfl_xor_sync(mask, next[h], 8));
            next[h] = fmaxf(next[h], __shfl_xor_sync(mask, next[h], 16));
            keep[h] = expf(hi[h] - next[h]);
            weight[h] = expf(score[h] - next[h]);
            sum[h] = sum[h] * keep[h] + weight[h];
            hi[h] = next[h];
        }
        // Two heads can share the same dequantized values. Preserve
        // the first separate product and each head's exact FMA chain.
#pragma unroll 4
        for (int i = 0; i < n; ++i) {
            const Q8Row &v = values[t + i];
            const float d = __half2float(v.d[kv][lane / 8]);
            const int codes = v.codes[kv][lane];
#pragma unroll
            for (int h = 0; h < Heads; ++h) {
                const float a = __shfl_sync(mask, weight[h], i);
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float val = d * int8_t(codes >> (8 * j));
                    acc[h][j] = i == 0 ? __fmaf_rn(keep[h], acc[h][j], __fmul_rn(a, val))
                                       : __fmaf_rn(a, val, acc[h][j]);
                }
            }
        }
    }

    __shared__ float maxima[16], sums[16], parts[16][128];
#pragma unroll
    for (int h = 0; h < Heads; ++h) {
        if (h) __syncthreads();
        if (!lane) maxima[w] = hi[h];
        __syncthreads();
        float top = maxima[4 * split];
#pragma unroll
        for (int i = 1; i < 4; ++i) top = fmaxf(top, maxima[4 * split + i]);
        float factor = expf(hi[h] - top);
        const float subtotal_warp = warp_sum(sum[h] * factor);
        if (!lane) sums[w] = subtotal_warp;
#pragma unroll
        for (int j = 0; j < 4; ++j) parts[w][col + j] = acc[h][j] * factor;
        __syncthreads();
        if (w) continue;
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
        for (int j = 0; j < 4; ++j) out[128 * (head * Heads + h) + 32 * j + lane] = result[j];
    }
}

inline int target_splits(int position) {
    // For 32 heads the reference dispatch on the 66-SM 4070 Ti Super
    // fits two CTAs per SM and selects four partitions once the padded
    // cache exceeds 256 rows. Omit a completely masked second partition.
    return position < 128 ? 1 : position < 256 ? 2 : 4;
}

inline void decode_target(const Q8Row *cache, int capacity, int position,
                          const float *q, float *out, cudaStream_t stream) {
    target<1><<<32, dim3(32, 4 * target_splits(position)), 0, stream>>>(
        cache, capacity, position, q, out, 0, 0);
}

// The Ada F16 vector kernel uses four groups of eight lanes per warp.
// K advances through consecutive runs of eight tokens in each group,
// whereas V visits every fourth token. Reproduce both reduction orders.
static __global__ void draft_vector(const __half *cache, int capacity, int pos,
                                    const float *q, float *out) {
    const int lane = threadIdx.x, w = threadIdx.y, head = blockIdx.x;
    const int group = lane / 8, col = (lane % 8) * 8;
    const int count = blockDim.y / 4, split = w / 4;
    const __half *keys = cache + 128 * (head / 16) + col;
    const __half *values = keys + 256 * capacity;
    float query[16], acc[16] = {};
#pragma unroll
    for (int j = 0; j < 16; ++j)
        query[j] = q[128 * head + col + j % 8 + 64 * (j / 8)] * scale;
    float hi = -FLT_MAX / 2.f, sum = 0.f;
    for (int t = 32 * w; t <= pos; t += 128 * count) {
        float score = -CUDART_INF_F, next = hi;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int row = t + 8 * group + i;
            float dot = 0.f;
            if (row <= pos) {
#pragma unroll
                for (int j = 0; j < 16; ++j) {
                    const float k = __half2float(keys[256 * row + j % 8 + 64 * (j / 8)]);
                    dot = __fmaf_rn(k, query[j], dot);
                }
            }
#pragma unroll
            for (int bit = 4; bit; bit >>= 1)
                dot += __shfl_xor_sync(mask, dot, bit);
            if (row <= pos) {
                if (i == lane % 8) score = dot;
                next = fmaxf(next, dot + 3.f * 0.6931f);
            }
        }
        next = fmaxf(next, __shfl_xor_sync(mask, next, 8));
        next = fmaxf(next, __shfl_xor_sync(mask, next, 16));
        const float keep = expf(hi - next), weight = expf(score - next);
        sum = __fmaf_rn(sum, keep, weight);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int row = t + 4 * i + group;
            const float a = __shfl_sync(mask, weight, 4 * i + group);
#pragma unroll
            for (int j = 0; j < 16; ++j) {
                const int idx = 256 * row + j % 8 + 64 * (j / 8);
                const float val = row <= pos ? __half2float(values[idx]) : 0.f;
                acc[j] = i == 0 ? __fmaf_rn(keep, acc[j], __fmul_rn(a, val))
                                : __fmaf_rn(a, val, acc[j]);
            }
        }
        hi = next;
    }

    // Merge four warps per split, then combine the splits. Reuse shared
    // memory for the second half of a head to stay below 48 KiB per CTA.
    __shared__ float maxima[24], sums[24], parts[96][64];
    if (!lane) maxima[w] = hi;
    __syncthreads();
    float top = maxima[4 * split];
#pragma unroll
    for (int i = 1; i < 4; ++i) top = fmaxf(top, maxima[4 * split + i]);
    const float factor = expf(hi - top);
    sum = warp_sum(sum * factor);
    if (!lane) sums[w] = sum;
    for (int half_idx = 0; half_idx < 2; ++half_idx) {
#pragma unroll
        for (int j = 0; j < 8; ++j)
            parts[4 * w + group][col + j] = acc[8 * half_idx + j] * factor;
        __syncthreads();
        if (w < 2) {
            float global = maxima[0], denom = 0.f, result = 0.f;
            for (int i = 1; i < 4 * count; ++i) global = fmaxf(global, maxima[i]);
            const int d = w * 32 + lane;
            for (int s = 0; s < count; ++s) {
                float local = maxima[4 * s], vec = 0.f;
#pragma unroll
                for (int i = 1; i < 4; ++i) local = fmaxf(local, maxima[4 * s + i]);
#pragma unroll
                for (int i = 0; i < 16; ++i) vec += parts[16 * s + i][d];
                const float weight = expf(local - global);
                denom += weight * warp_sum(lane < 4 ? sums[4 * s + lane] : 0.f);
                result += weight * vec;
            }
            out[128 * head + 64 * half_idx + d] = result / denom;
        }
        __syncthreads();
    }
}

// The reference switches to eight-query tensor-core tiles once its
// 256-row padded cache reaches 8192. On the 66-SM 4070 Ti Super, each
// query tile uses 16 contiguous partitions of the padded KV history.
struct DraftPart {
    float hi, sum, vec[128];
};
constexpr int partitions = 16;
constexpr size_t draft_bytes = partitions * 32 * sizeof(DraftPart);
static_assert(draft_bytes <= (1u << 20));

__device__ inline unsigned pack(__half a, __half b) {
    return unsigned(__half_as_ushort(a)) | (unsigned(__half_as_ushort(b)) << 16);
}
__device__ inline float diff_scale(float d) {
    return d >= -20.f ? expf(d) : 0.f;
}

static __global__ void draft_mma(const __half *cache, int capacity, int pos,
                                 const float *q, DraftPart *parts) {
    const int lane = threadIdx.x, w = threadIdx.y;
    const int row = lane / 4, pair = 2 * (lane % 4);
    const int h = 8 * blockIdx.y;
    const int tiles = 2 * (pos / 256 + 1);
    const int begin = (blockIdx.x * tiles) / partitions;
    const int end = ((blockIdx.x + 1) * tiles) / partitions;
    const __half *key = cache + 128 * (h / 16);
    const __half *value = key + 256 * capacity;
    const __half alpha = __float2half_rn(scale);
    // Convert Q and the scale separately to half before multiplying.
    unsigned query[16];
#pragma unroll
    for (int j = 0; j < 16; ++j) {
        const float *x = q + (h + row) * 128 + pair + j * 8;
        query[j] = pack(__hmul(__float2half_rn(x[0]), alpha), __hmul(__float2half_rn(x[1]), alpha));
    }
    float hi[2] = {-FLT_MAX/2.f, -FLT_MAX/2.f}, sum[2] = {};
    unsigned acc[16] = {};
    __shared__ __half weights[4][8][32];
    for (int tile = begin; tile < end; ++tile) {
        const int base = tile * 128 + w * 16;
        // Each warp computes two 16-token by 8-head score tiles.
        // MMA stores rows 0 and 8 of each pair in the same lane.
        float score[2][4] = {};
#pragma unroll
        for (int i = 0; i < 2; ++i) {
#pragma unroll
            for (int d = 0; d < 128; d += 16) {
                unsigned a[4];
#pragma unroll
                for (int l = 0; l < 4; ++l) {
                    const int t = base + 64 * i + row + 8 * (l % 2);
                    const int k = t * 256 + d + pair + 8 * (l / 2);
                    a[l] = t <= pos ? pack(key[k], key[k + 1]) : 0;
                }
                asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                    "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
                    : "+f"(score[i][0]), "+f"(score[i][1]), "+f"(score[i][2]), "+f"(score[i][3])
                    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
                      "r"(query[d / 8]), "r"(query[d / 8 + 1]));
            }
        }
        // The softmax denominator stays in float. Store half weights
        // transposed for the V product, which accumulates in half.
        __half keep[2];
#pragma unroll
        for (int c = 0; c < 2; ++c) {
            float top = hi[c], add = 0;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                float &s = score[j / 2][2 * (j % 2) + c];
                if (base + row + 64 * (j / 2) + 8 * (j % 2) > pos) s = -CUDART_INF_F;
                top = fmaxf(top, s + 3.f * 0.6931f);
            }
#pragma unroll
            for (int bit = 16; bit >= 4; bit /= 2)
                top = fmaxf(top, __shfl_xor_sync(mask, top, bit));
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float weight = expf(score[j / 2][2 * (j % 2) + c] - top);
                add += weight;
                weights[w][pair + c][row + 8 * j] = __float2half_rn(weight);
            }
            const float factor = diff_scale(hi[c] - top);
            sum[c] = __fmaf_rn(sum[c], factor, add);
            keep[c] = __float2half_rn(factor);
            hi[c] = top;
        }
        __syncwarp();
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            const __half x = __ushort_as_half(acc[j]);
            const __half y = __ushort_as_half(acc[j] >> 16);
            acc[j] = pack(__hmul(x, keep[0]), __hmul(y, keep[1]));
        }
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const __half *b = weights[w][row] + 16 * i + pair;
            const unsigned b0 = pack(b[0], b[1]), b1 = pack(b[8], b[9]);
#pragma unroll
            for (int d = 0; d < 128; d += 16) {
                unsigned a[4];
#pragma unroll
                for (int l = 0; l < 4; ++l) {
                    const int t = base + 64 * i + pair + 8 * (l / 2);
                    const int k = t * 256 + d + row + 8 * (l % 2);
                    a[l] = pack(t <= pos ? value[k] : __float2half_rn(0.f),
                                t < pos ? value[k + 256] : __float2half_rn(0.f));
                }
                asm("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 "
                    "{%0,%1},{%2,%3,%4,%5},{%6,%7},{%0,%1};"
                    : "+r"(acc[d/8]), "+r"(acc[d/8 + 1])
                    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
            }
        }
        __syncwarp();
    }

    __shared__ float maxima[4][8], sums[4][8];
    __shared__ __half vals[4][8][128];
#pragma unroll
    for (int c = 0; c < 2; ++c) {
#pragma unroll
        for (int bit = 16; bit >= 4; bit /= 2)
            sum[c] += __shfl_xor_sync(mask, sum[c], bit);
        if (!row) {
            maxima[w][pair + c] = hi[c];
            sums[w][pair + c] = sum[c];
        }
#pragma unroll
        for (int j = 0; j < 16; ++j)
            vals[w][pair + c][8 * j + row] = __ushort_as_half(acc[j] >> (16 * c));
    }
    __syncthreads();
    const int d = 32 * w + lane;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        DraftPart &dst = parts[(h + j) * partitions + blockIdx.x];
        float top = maxima[0][j], denom[4], result = 0.f;
#pragma unroll
        for (int i = 1; i < 4; ++i) top = fmaxf(top, maxima[i][j]);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float factor = expf(maxima[i][j] - top);
            denom[i] = __fmul_rn(sums[i][j], factor);
            result = __fmaf_rn(factor, __half2float(vals[i][j][d]), result);
        }
        if (!d) {
            dst.sum = (denom[0] + denom[2]) + (denom[1] + denom[3]);
            dst.hi = top;
        }
        dst.vec[d] = result;
    }
}

static __global__ void draft_merge(const DraftPart *parts, float *out) {
    const int head = blockIdx.x, d = threadIdx.x;
    const DraftPart *a = parts + head * partitions;
    float hi = a[partitions-1].hi, sum = a[partitions-1].sum;
    float result = a[partitions-1].vec[d];
    // Stream-K fixup starts at the last partition and walks backwards.
    for (int i = partitions - 2; i >= 0; --i) {
        const float top = fmaxf(hi, a[i].hi);
        const float keep = diff_scale(hi - top), add = diff_scale(a[i].hi - top);
        sum = __fmaf_rn(keep, sum, __fmul_rn(add, a[i].sum));
        result = __fmaf_rn(keep, result, __fmul_rn(add, a[i].vec[d]));
        hi = top;
    }
    out[head * 128 + d] = result / sum;
}

inline void decode_draft(const __half *cache, int capacity, int position,
                         const float *q, float *out, cudaStream_t stream, void *scratch) {
    if (position < 7936) {
        const int splits = position < 256 ? 2 : position < 512 ? 4 : 6;
        draft_vector<<<32, dim3(32, 4 * splits), 0, stream>>>(cache, capacity, position, q, out);
        return;
    }
    DraftPart *parts = static_cast<DraftPart *>(scratch);
    if (!scratch && cudaMallocAsync(&parts, draft_bytes, stream) != cudaSuccess)
        throw std::runtime_error("cannot allocate draft attention workspace");
    draft_mma<<<dim3(partitions, 4), dim3(32, 4), 0, stream>>>(cache, capacity, position, q, parts);
    draft_merge<<<32, 128, 0, stream>>>(parts, out);
    if (!scratch) cudaFreeAsync(parts, stream);
}
} // namespace attention_detail

inline size_t kv_bytes(int capacity, bool draft) {
    if (capacity < 0) throw std::invalid_argument("negative Comet KV capacity");
    return size_t(capacity) * (draft ? 512 * sizeof(__half) : 16 * sizeof(attention_detail::Q8));
}

// Target prompt or verification tile. Strides are in floats. The caller
// reserves all n K/V positions, including any speculative suffix, before
// this call. Rows before start must be valid. Q is rotated in place.
inline void attend_batch(void *cache, int capacity, int start, int n,
                         float *q, float *k, float *v, float *out,
                         int qstride, int kstride, int vstride, int ostride,
                         cudaStream_t stream) {
    using namespace attention_detail;
    if (start < 0 || start >= capacity || n < 1 || n > capacity - start)
        throw std::out_of_range("Comet attention tile outside KV cache");
    if (n > 2048 || qstride < 4096 || kstride < 256 || vstride < 256 || ostride < 4096)
        throw std::invalid_argument("invalid Comet attention tile shape");
    append_target_batch<<<dim3(36, n), 32, 0, stream>>>(
        cache, capacity, start, q, k, v, qstride, kstride, vstride);

    // The partition count changes the reduction tree. Split only at the
    // scalar dispatch boundaries and keep all heads and queries parallel.
    for (int first = 0; first < n;) {
        const int position = start + first;
        const int splits = target_splits(position);
        int rows = n - first;
        if (splits < 4 && rows > 128 * splits - position)
            rows = 128 * splits - position;
        const auto *kv = static_cast<const attention_detail::Q8Row *>(cache);
        const auto *query = q + size_t(first) * qstride;
        auto *result = out + size_t(first) * ostride;
        // Small speculative windows need head parallelism to fill the SMs.
        if (rows <= 4)
            target<1><<<dim3(32, rows), dim3(32, 4 * splits), 0, stream>>>(
                kv, capacity, position, query, result, qstride, ostride);
        else
            target<2><<<dim3(16, rows), dim3(32, 4 * splits), 0, stream>>>(
                kv, capacity, position, query, result, qstride, ostride);
        first += rows;
    }
}

// One layer, one sequence. Positions [0, position) must already be valid.
// Overwriting position hides all later rows. Target Q is rotated in place.
// Long F16 drafts can reuse an aligned device buffer of at least
// attention_detail::draft_bytes on this stream. Null uses the CUDA pool.
inline void attend(void *cache, int capacity, int position, bool draft,
                   float *q, float *k, float *v, float *out, cudaStream_t stream, void *scratch = nullptr) {
    if (position < 0 || position >= capacity)
        throw std::out_of_range("Comet attention position outside KV cache");
    if (draft) {
        attention_detail::append<true><<<4, 32, 0, stream>>>(cache, capacity, position, q, k, v);
        attention_detail::decode_draft(static_cast<const __half *>(cache), capacity, position, q, out, stream, scratch);
    } else {
        attention_detail::append<false><<<36, 32, 0, stream>>>(cache, capacity, position, q, k, v);
        attention_detail::decode_target(static_cast<const attention_detail::Q8Row *>(cache),
                                        capacity, position, q, out, stream);
    }
}
} // namespace strata::comet
