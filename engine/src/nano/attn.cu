// Card kernels of the attention mixer (plan step 4); the contract and the call are described in attn.hpp, the
// oracle's orders in attn_host.hpp. Compiled without fast-math and with -fmad=false: every rounding step below is an
// explicit intrinsic, and every fused multiply-add is one the oracle's binary has.
#include "attn.hpp"

#include "fn_cuda.cuh"
#include "stream_write.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace strata::nano::attn {
namespace {

constexpr int kWidth = 3072;
constexpr int kHeads = 16;
constexpr int kHead = 256;
constexpr int kQRows = kHeads * kHead;     // 4,096
constexpr int kIdxHeads = 4;
constexpr int kIdxHead = 128;
constexpr int kIdxQRows = kIdxHeads * kIdxHead;  // 512
constexpr int kTopK = 2048;
constexpr int kKvPad = 256;
constexpr int kSplitFrom = 512;
constexpr float kScale = 0.0625f;
constexpr int kMaxSpan = 4;                // rows per call (generation 1, verify windows up to 4)
constexpr unsigned kFull = 0xffffffffu;

// K1's blocks: block 0 the index key, blocks 1 .. kSegB the index query, the rest query, key, value and head weights.
constexpr int kThreads = 256;
constexpr int kRowsB = 32;                                   // index-query rows per block
constexpr int kSegB = kIdxQRows / kRowsB;                    // 16 blocks
constexpr int kRowsA = 32;                                   // rows per block of segment A
constexpr int kRowsATotal = kQRows + 2 * kHead + kIdxHeads;  // 4,612: q, k, v, the 4 F32 head weights
constexpr int kBlocksA = (kRowsATotal + kRowsA - 1) / kRowsA;
constexpr int kOutRows = 32;                                 // output-projection rows per block

__device__ __forceinline__ float bf16f(uint16_t h) { return __uint_as_float(uint32_t(h) << 16); }
// ggml_compute_fp32_to_bf16
__device__ __forceinline__ uint16_t bf16_rn(float f) {
    const uint32_t u = __float_as_uint(f);
    if ((u & 0x7fffffffu) > 0x7f800000u) return uint16_t((u >> 16) | 64u);
    return uint16_t((u + (0x7fffu + ((u >> 16) & 1u))) >> 16);
}
__device__ __forceinline__ float f16f(uint16_t h) { return __half2float(__ushort_as_half(h)); }
// a whole 16-bit word is stored (CUDA 13.0 on sm_89 miscompiles byte stores of half bits, LOG.md "Nano step 0")
__device__ __forceinline__ uint16_t f16_rn(float f) { return __half_as_ushort(__float2half_rn(f)); }
__device__ __forceinline__ float shd(float v, int off) { return __shfl_down_sync(kFull, v, off); }

// ---------------------------------------------------------------------------------------------------------------
// Dot products in the oracle's orders. Lane L holds the partial sum of positions L, L+32, L+64, ... (the AVX2
// code's 32 sums by position modulo 32, each a fused multiply-add in position order); the combinations follow.

// ggml_vec_dot_bf16: (c1+c3)+(c2+c4), then halves: offsets 16, 8, 4, 2, 1. Result in lane 0.
__device__ __forceinline__ float reduce_bf16(float v) {
    v = __fadd_rn(v, shd(v, 16));
    v = __fadd_rn(v, shd(v, 8));
    v = __fadd_rn(v, shd(v, 4));
    v = __fadd_rn(v, shd(v, 2));
    return __fadd_rn(v, shd(v, 1));
}
// ggml_vec_dot_f32: (s0+s2)+(s1+s3) (offsets 16, 8), lo+hi (4), then two horizontal adds: pairs (1), then (2).
__device__ __forceinline__ float reduce_f32(float v) {
    v = __fadd_rn(v, shd(v, 16));
    v = __fadd_rn(v, shd(v, 8));
    v = __fadd_rn(v, shd(v, 4));
    v = __fadd_rn(v, shd(v, 1));
    return __fadd_rn(v, shd(v, 2));
}
// ggml_vec_dot_f16_f32: (a0+a1)+(a2+a3) (offsets 8, 16), lo+hi (4), movehl (2), movehdup (1).
__device__ __forceinline__ float reduce_f16_f32(float v) {
    v = __fadd_rn(v, shd(v, 8));
    v = __fadd_rn(v, shd(v, 16));
    v = __fadd_rn(v, shd(v, 4));
    v = __fadd_rn(v, shd(v, 2));
    return __fadd_rn(v, shd(v, 1));
}

// One BF16 weight row against R BF16 inputs in shared memory (R rows of N values): the weights are read once for all
// R rows; each row keeps its own 32 sums, so every output has the one-row order. 32 loads in flight per lane.
template <int R, int N>
__device__ __forceinline__ void warp_row_bf16(const uint16_t* __restrict__ wrow, const uint16_t* xs, int lane,
                                              float (&out)[R]) {
    constexpr int U = 32;
    static_assert(N % (32 * U) == 0, "row width");
    float acc[R];
#pragma unroll
    for (int r = 0; r < R; ++r) acc[r] = 0.0f;
#pragma unroll 1
    for (int i0 = 0; i0 < N; i0 += 32 * U) {
        uint16_t wv[U];
#pragma unroll
        for (int u = 0; u < U; ++u) wv[u] = __ldg(wrow + i0 + 32 * u + lane);
#pragma unroll
        for (int u = 0; u < U; ++u) {
            const float wf = bf16f(wv[u]);
#pragma unroll
            for (int r = 0; r < R; ++r) acc[r] = __fmaf_rn(bf16f(xs[r * N + i0 + 32 * u + lane]), wf, acc[r]);
        }
    }
#pragma unroll
    for (int r = 0; r < R; ++r) out[r] = reduce_bf16(acc[r]);
}

// ---------------------------------------------------------------------------------------------------------------
// The oracle's sequential double sums (layer normalisation, plan 4.5): a block adds the values in any order together
// with their magnitudes; both the oracle's sum and this one lie within B = 4 n 2^-53 sum|x| (1 + 2^-30) of each
// other. If the monotone map that follows the sum (a rounding to F32) gives the same bits at both ends of that
// interval, it gives them for the oracle's sum too; otherwise one thread adds the values in the oracle's order.

__device__ double block_sum_d(double v, double* red) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(kFull, v, off);
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    __syncthreads();
    if (lane == 0) red[warp] = v;
    __syncthreads();
    if (threadIdx.x == 0) {
        double s = 0.0;
        for (int w = 0; w < int(blockDim.x >> 5); ++w) s += red[w];
        red[0] = s;
    }
    __syncthreads();
    const double r = red[0];
    __syncthreads();
    return r;
}

// the rounding after the mean's sum: float(sum) / n
__device__ __forceinline__ float mean_of(double s, int n) { return __fdiv_rn(__double2float_rn(s), float(n)); }
// the rounding after the variance's sum: float(sum / n)
__device__ __forceinline__ float var_of(double s, int n) { return __double2float_rn(__ddiv_rn(s, double(n))); }

template <bool Mean>
__device__ __forceinline__ float bounded(double t, double a, int n, bool& ok) {
    const double B = __dmul_ru(__dmul_ru(4.0 * double(n), 0x1p-53), __dmul_ru(a, 1.0 + 0x1p-30));
    const double lo = __dsub_rd(t, B), hi = __dadd_ru(t, B);
    const float flo = Mean ? mean_of(lo, n) : var_of(lo, n);
    const float fhi = Mean ? mean_of(hi, n) : var_of(hi, n);
    ok = __float_as_uint(flo) == __float_as_uint(fhi);
    return flo;
}

// ggml NORM, then MUL (weight) and ADD (bias), of one row of n F32 values (n = 3,072 or 128, a multiple of 16), by
// the whole block. Thread t < n/16 owns the 16 values from 16 t (two of the oracle's groups of 8). Each result goes
// to emit(i, z). gv: shared scratch of n/8 floats; red: shared scratch of 32 doubles; one: a shared float.
template <class Emit>
__device__ void block_layer_norm(const float* x, int n, float eps, const float* w, const float* b, float* gv,
                                 double* red, float* one, Emit emit) {
    const int t = threadIdx.x;
    const bool own = t < n / 16;
    float v[16];
    double s = 0.0, a = 0.0;
    if (own) {
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            v[i] = x[16 * t + i];
            s += double(v[i]);
            a += fabs(double(v[i]));
        }
    }
    const double ts = block_sum_d(s, red), ta = block_sum_d(a, red);
    bool ok;
    float mean = bounded<true>(ts, ta, n, ok);
    if (!ok) {  // the oracle's order: one by one, in double
        if (t == 0) {
            double q = 0.0;
            for (int i = 0; i < n; ++i) q = __dadd_rn(q, double(x[i]));
            *one = mean_of(q, n);
        }
        __syncthreads();
        mean = *one;
        __syncthreads();
    }
    double gs = 0.0, ga = 0.0;
    if (own) {
#pragma unroll
        for (int i = 0; i < 16; ++i) v[i] = __fsub_rn(v[i], mean);
#pragma unroll
        for (int g = 0; g < 2; ++g) {
            float sq[8];
#pragma unroll
            for (int l = 0; l < 8; ++l) sq[l] = __fmul_rn(v[8 * g + l], v[8 * g + l]);
            const float g0 = __fadd_rn(sq[4], sq[0]), g1 = __fadd_rn(sq[5], sq[1]);
            const float g2 = __fadd_rn(sq[6], sq[2]), g3 = __fadd_rn(sq[7], sq[3]);
            const float gval = __fadd_rn(__fadd_rn(g0, g2), __fadd_rn(g1, g3));
            gv[2 * t + g] = gval;
            gs += double(gval);
            ga += fabs(double(gval));
        }
    }
    const double tg = block_sum_d(gs, red), tga = block_sum_d(ga, red);
    float var = bounded<false>(tg, tga, n, ok);
    if (!ok) {
        if (t == 0) {
            double q = 0.0;
            for (int g = 0; g < n / 8; ++g) q = __dadd_rn(q, double(gv[g]));
            *one = var_of(q, n);
        }
        __syncthreads();
        var = *one;
        __syncthreads();
    }
    const float scale = __fdiv_rn(1.0f, __fsqrt_rn(__fadd_rn(var, eps)));
    if (own) {
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            const int k = 16 * t + i;
            float z = __fmul_rn(v[i], scale);
            z = __fmul_rn(z, w[k]);
            z = __fadd_rn(z, b[k]);
            emit(k, z);
        }
    }
    __syncthreads();
}

// ---------------------------------------------------------------------------------------------------------------
// K1: the input projections. The BF16 products read the input rounded to BF16 (as the oracle's MUL_MAT converts it);
// the F32 head weights and the index query's layer normalisation read the F32 input itself.

struct InArgs {
    DevWeights w;
    DevHistory h;
    DevScratch s;
    const float* x;
    int pos0;
    const int* live_pos;   // if set: the position is read here at run time (a captured graph), pos0 is not used
};

// the span's first position: the live one of a captured graph, else the launch's own
template <typename A>
__device__ __forceinline__ int first_pos(const A& a) { return a.live_pos ? *a.live_pos : a.pos0; }

template <int R>
__global__ void __launch_bounds__(kThreads) attn_in_kernel(InArgs a) {
    a.pos0 = first_pos(a);
    __shared__ uint16_t xs[R * kWidth];
    __shared__ float gv[kWidth / 8];
    __shared__ double red[32];
    __shared__ float one;
    __shared__ float ikbuf[R][kIdxHead];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int blk = blockIdx.x;

    auto stage_x = [&]() {
        for (int i = threadIdx.x; i < R * kWidth; i += kThreads) xs[i] = bf16_rn(a.x[i]);
        __syncthreads();
    };

    if (blk == 0) {  // the index key: 128 rows, then its layer normalisation, then the history (from position 0)
        stage_x();
        for (int o = warp; o < kIdxHead; o += kThreads / 32) {
            float out[R];
            warp_row_bf16<R, kWidth>(a.w.wik + size_t(o) * kWidth, xs, lane, out);
            if (lane == 0)
#pragma unroll
                for (int r = 0; r < R; ++r) {
                    ikbuf[r][o] = out[r];
                    a.s.ikraw[r * kIdxHead + o] = out[r];
                }
        }
        __syncthreads();
        for (int r = 0; r < R; ++r) {
            float* ikn = a.s.ikn + r * kIdxHead;
            uint16_t* dst = a.h.ik + size_t(a.pos0 + r) * kIdxHead;
            block_layer_norm(ikbuf[r], kIdxHead, a.w.ik_eps, a.w.ikn_w, a.w.ikn_b, gv, red, &one,
                             [&](int i, float z) {
                                 ikn[i] = z;
                                 dst[i] = f16_rn(z);
                             });
        }
        return;
    }
    if (blk <= kSegB) {  // the index query: layer norm of the F32 input, rounded to BF16, then 32 rows of attn_q_b
        for (int r = 0; r < R; ++r)
            block_layer_norm(a.x + r * kWidth, kWidth, a.w.iq_eps, a.w.iqn_w, a.w.iqn_b, gv, red, &one,
                             [&](int i, float z) { xs[r * kWidth + i] = bf16_rn(z); });
        __syncthreads();
        const int base = (blk - 1) * kRowsB;
        for (int o = base + warp; o < base + kRowsB; o += kThreads / 32) {
            float out[R];
            warp_row_bf16<R, kWidth>(a.w.wiqb + size_t(o) * kWidth, xs, lane, out);
            if (lane == 0)
#pragma unroll
                for (int r = 0; r < R; ++r) a.s.iq[r * kIdxQRows + o] = out[r];
        }
        return;
    }
    // query, key, value, head weights
    stage_x();
    const int base = (blk - 1 - kSegB) * kRowsA;
    for (int o = base + warp; o < base + kRowsA && o < kRowsATotal; o += kThreads / 32) {
        if (o >= kQRows + 2 * kHead) {  // an indexer head weight: F32 input (not rounded), F32 weights, then the scale
            const int hh = o - kQRows - 2 * kHead;
            const float* wr = a.w.wproj + size_t(hh) * kWidth;
            for (int r = 0; r < R; ++r) {
                const float* xr = a.x + r * kWidth;
                float acc = 0.0f;
                for (int i = lane; i < kWidth; i += 32) acc = __fmaf_rn(xr[i], wr[i], acc);
                acc = reduce_f32(acc);
                if (lane == 0) {
                    a.s.hw_raw[r * kIdxHeads + hh] = acc;
                    a.s.hw[r * kIdxHeads + hh] = __fmul_rn(acc, a.w.proj_scale);
                }
            }
            continue;
        }
        const uint16_t* wr = o < kQRows ? a.w.wq + size_t(o) * kWidth
                           : o < kQRows + kHead ? a.w.wk + size_t(o - kQRows) * kWidth
                                                : a.w.wv + size_t(o - kQRows - kHead) * kWidth;
        float out[R];
        warp_row_bf16<R, kWidth>(wr, xs, lane, out);
        if (lane != 0) continue;
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const size_t pos = size_t(a.pos0 + r);
            if (o < kQRows) a.s.q[r * kQRows + o] = out[r];
            else if (o < kQRows + kHead) a.h.k[pos * kHead + (o - kQRows)] = f16_rn(out[r]);
            else a.h.v[pos * kHead + (o - kQRows - kHead)] = f16_rn(out[r]);
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------
// The selection. Scores map to keys whose unsigned order is the float order (-0 counted as +0, as the comparison
// does); a NaN is counted apart and sends the row to the replay.

__device__ __forceinline__ uint32_t key_of(float f) {
    uint32_t u = __float_as_uint(f);
    if (u == 0x80000000u) u = 0;
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}
__device__ __forceinline__ bool is_nan(float f) { return (__float_as_uint(f) & 0x7fffffffu) > 0x7f800000u; }

// Finds the bin of a histogram (counted from the top) that holds the need-th largest key. bins = 2048 or 1024.
// Returns the bin; above = keys in higher bins. Whole block (256 threads); tsum: shared scratch of 256 + 2 words.
__device__ void find_bin(const uint32_t* hist, int bins, uint32_t need, uint32_t* tsum, int& bin, uint32_t& above) {
    const int t = threadIdx.x, per = bins / kThreads;
    uint32_t s = 0;
    for (int i = 0; i < per; ++i) s += hist[t * per + i];
    tsum[t] = s;
    if (t == 0) {
        tsum[kThreads] = 0xffffffffu;
        tsum[kThreads + 1] = 0;
    }
    __syncthreads();
    if (t == 0) {  // suffix sums over the threads: keys in bins of higher threads
        uint32_t acc = 0;
        for (int u = kThreads - 1; u >= 0; --u) {
            const uint32_t v = tsum[u];
            tsum[u] = acc;
            acc += v;
        }
    }
    __syncthreads();
    uint32_t cum = tsum[t];
    __syncthreads();
    for (int i = per - 1; i >= 0; --i) {
        const int bb = t * per + i;
        const uint32_t c = hist[bb];
        if (cum < need && cum + c >= need) {
            tsum[kThreads] = uint32_t(bb);
            tsum[kThreads + 1] = cum;
        }
        cum += c;
    }
    __syncthreads();
    bin = int(tsum[kThreads]);
    above = tsum[kThreads + 1];
    __syncthreads();
}

// libstdc++'s heap primitives (bits/stl_heap.h, GCC 15) on index/score pairs, comp(a, b) = score[a] > score[b], as
// std::partial_sort runs them for the oracle's ggml_top_k (std::__adjust_heap with std::__push_heap).
__device__ void adjust_heap(int* hi, float* hs, int hole, int len, int vi, float vs) {
    const int top = hole;
    int second = hole;
    while (second < (len - 1) / 2) {
        second = 2 * (second + 1);
        if (hs[second] > hs[second - 1]) second--;
        hi[hole] = hi[second];
        hs[hole] = hs[second];
        hole = second;
    }
    if ((len & 1) == 0 && second == (len - 2) / 2) {
        second = 2 * (second + 1);
        hi[hole] = hi[second - 1];
        hs[hole] = hs[second - 1];
        hole = second - 1;
    }
    int parent = (hole - 1) / 2;
    while (hole > top && hs[parent] > vs) {
        hi[hole] = hi[parent];
        hs[hole] = hs[parent];
        hole = parent;
        parent = (hole - 1) / 2;
    }
    hi[hole] = vi;
    hs[hole] = vs;
}

// std::__heap_select(first, first + k, first + n) on the indices 0 .. n-1 of `scores` (std::__make_heap, then
// std::__pop_heap for every later index whose score beats the top), by the whole block: thread 0 runs the heap, the
// others stage the scores. The heap's members are marked in member[0 .. n) (cleared here). The sort of the heap that
// follows in std::partial_sort, and the swap of the first two outputs, change only the order, not the set.
// hi, hs: shared arrays of k; stage: shared array of kThreads * 4 floats.
__device__ void heap_select_block(const float* scores, int n, int k, uint8_t* member, int* hi, float* hs, float* stage) {
    const int t = threadIdx.x;
    for (int i = t; i < k; i += kThreads) {
        hi[i] = i;
        hs[i] = scores[i];
    }
    for (int i = t; i < n; i += kThreads) member[i] = 0;
    __syncthreads();
    if (t == 0 && k >= 2)
        for (int parent = (k - 2) / 2;; --parent) {
            adjust_heap(hi, hs, parent, k, hi[parent], hs[parent]);
            if (parent == 0) break;
        }
    constexpr int kStage = kThreads * 4;
    for (int c0 = k; c0 < n; c0 += kStage) {
        __syncthreads();
        for (int i = t; i < kStage && c0 + i < n; i += kThreads) stage[i] = scores[c0 + i];
        __syncthreads();
        if (t == 0) {
            const int m = min(kStage, n - c0);
            for (int i = 0; i < m; ++i) {
                const float s = stage[i];
                if (s > hs[0]) adjust_heap(hi, hs, 0, k, c0 + i, s);
            }
        }
    }
    __syncthreads();
    for (int i = t; i < k; i += kThreads) member[hi[i]] = 1;
    __syncthreads();
}

struct IndexArgs {
    DevHistory h;
    DevScratch s;
    int pos0;
    bool lower_index;
    const int* live_pos;
};

constexpr int kIndexRowsPerBlock = 256;

__global__ void __launch_bounds__(kThreads) attn_index_kernel(IndexArgs a) {
    __shared__ uint32_t hs32[2048];
    __shared__ uint32_t tsum[kThreads + 2];
    __shared__ int heap_i[kTopK];
    __shared__ float heap_s[kTopK];
    __shared__ float stage[kThreads * 4];
    __shared__ uint32_t counters[2];
    __shared__ int is_last;
    const int r = blockIdx.y;
    const int visible = first_pos(a) + r + 1;
    if (visible <= kTopK) return;
    const int n_kv = (visible + kKvPad - 1) / kKvPad * kKvPad;
    const size_t cap = size_t(a.s.stride);  // rows of scores, candidates and membership are padded to 256
    const int t = threadIdx.x, warp = t >> 5, lane = t & 31;
    float* scores = a.s.scores + size_t(r) * cap;
    uint32_t* ghist = a.s.hist + size_t(r) * 2048;
    uint32_t* ticket = a.s.ticket + 2 * r;

    for (int i = t; i < 2048; i += kThreads) hs32[i] = 0;
    __syncthreads();

    // scores of this block's history rows
    float q[kIdxHeads][4], wh[kIdxHeads];
#pragma unroll
    for (int hh = 0; hh < kIdxHeads; ++hh) {
        wh[hh] = a.s.hw[r * kIdxHeads + hh];
#pragma unroll
        for (int i = 0; i < 4; ++i) q[hh][i] = a.s.iq[r * kIdxQRows + hh * kIdxHead + lane + 32 * i];
    }
    uint32_t nan_count = 0;
    const int j0 = blockIdx.x * kIndexRowsPerBlock;
    for (int jj = warp; jj < kIndexRowsPerBlock; jj += kThreads / 32) {
        const int j = j0 + jj;
        if (j >= n_kv) break;
        if (j >= visible) {
            if (lane == 0) scores[j] = __uint_as_float(0xff800000u);
            continue;
        }
        float kf[4];
        const uint16_t* kr = a.h.ik + size_t(j) * kIdxHead;
#pragma unroll
        for (int i = 0; i < 4; ++i) kf[i] = f16f(__ldg(kr + lane + 32 * i));
        float score = 0.0f;
#pragma unroll
        for (int hh = 0; hh < kIdxHeads; ++hh) {
            float acc = 0.0f;
#pragma unroll
            for (int i = 0; i < 4; ++i) acc = __fmaf_rn(q[hh][i], kf[i], acc);
            const float qk = reduce_f32(acc);
            score = __fmaf_rn(qk > 0.0f ? qk : 0.0f, wh[hh], score);
        }
        if (lane == 0) {
            score = __fadd_rn(score, 0.0f);  // the mask of a visible row
            scores[j] = score;
            if (is_nan(score)) ++nan_count;
            atomicAdd(&hs32[key_of(score) >> 21], 1u);
        }
    }
    if (lane == 0 && nan_count) atomicAdd(ticket + 1, nan_count);
    __syncthreads();
    for (int i = t; i < 2048; i += kThreads)
        if (hs32[i]) atomicAdd(ghist + i, hs32[i]);
    __threadfence();
    __syncthreads();
    if (t == 0) is_last = atomicAdd(ticket, 1u) == gridDim.x - 1;
    __syncthreads();
    if (!is_last) return;
    __threadfence();

    // the last block of this row selects
    const int n = visible, k = kTopK;
    for (int i = t; i < 2048; i += kThreads) hs32[i] = __ldcg(ghist + i);
    if (t == 0) {
        counters[0] = __ldcg(ticket + 1);  // NaN scores
        counters[1] = 0;
    }
    __syncthreads();
    const bool any_nan = counters[0] != 0;
    int b1, b2, b3;
    uint32_t above1, above2, above3;
    find_bin(hs32, 2048, k, tsum, b1, above1);
    // pass 2: the keys in bin b1, counted by their next 11 bits and kept as candidates
    for (int i = t; i < 2048; i += kThreads) hs32[i] = 0;
    __syncthreads();
    uint32_t* cand = a.s.cand + size_t(r) * cap;
    for (int j = t; j < n; j += kThreads) {
        const uint32_t key = key_of(__ldcg(scores + j));
        if (int(key >> 21) == b1) {
            atomicAdd(&hs32[(key >> 10) & 2047u], 1u);
            cand[atomicAdd(&counters[1], 1u)] = key;
        }
    }
    __syncthreads();
    const uint32_t need2 = uint32_t(k) - above1;
    find_bin(hs32, 2048, need2, tsum, b2, above2);
    // pass 3: the candidates of bin (b1, b2), by their last 10 bits
    for (int i = t; i < 2048; i += kThreads) hs32[i] = 0;
    __syncthreads();
    const uint32_t ncand = counters[1];
    const uint32_t prefix = (uint32_t(b1) << 11) | uint32_t(b2);
    for (uint32_t c = t; c < ncand; c += kThreads) {
        const uint32_t key = cand[c];
        if ((key >> 10) == prefix) atomicAdd(&hs32[key & 1023u], 1u);
    }
    __syncthreads();
    const uint32_t need3 = need2 - above2;
    find_bin(hs32, 1024, need3, tsum, b3, above3);
    const uint32_t cut = (prefix << 10) | uint32_t(b3);
    const uint32_t above = above1 + above2 + above3;
    const uint32_t eq = hs32[b3];
    const bool straddle = above + eq > uint32_t(k);
    const bool replay = (straddle || any_nan) && !a.lower_index;
    uint8_t* member = a.s.member + size_t(r) * cap;
    if (replay) heap_select_block(scores, n, k, member, heap_i, heap_s, stage);

    // ordered compaction: thread t takes the contiguous rows [t C, (t+1) C)
    const int C = (n + kThreads - 1) / kThreads;
    const int lo = min(n, t * C), hi = min(n, lo + C);
    uint32_t strict = 0, ties = 0;
    if (!replay)
        for (int j = lo; j < hi; ++j) {
            const uint32_t key = key_of(__ldcg(scores + j));
            strict += key > cut;
            ties += key == cut;
        }
    else
        for (int j = lo; j < hi; ++j) strict += member[j];
    // exclusive scan of the ties, then of the members
    tsum[t] = ties;
    __syncthreads();
    if (t == 0) {
        uint32_t acc = 0;
        for (int u = 0; u < kThreads; ++u) {
            const uint32_t v = tsum[u];
            tsum[u] = acc;
            acc += v;
        }
    }
    __syncthreads();
    const uint32_t need_ties = uint32_t(k) - above;  // ties taken, lowest index first (all of them without a straddle)
    const uint32_t tie_off = tsum[t];
    const uint32_t take = tie_off >= need_ties ? 0u : min(ties, need_ties - tie_off);
    __syncthreads();
    tsum[t] = strict + take;
    __syncthreads();
    if (t == 0) {
        uint32_t acc = 0;
        for (int u = 0; u < kThreads; ++u) {
            const uint32_t v = tsum[u];
            tsum[u] = acc;
            acc += v;
        }
    }
    __syncthreads();
    uint32_t out = tsum[t], taken = 0;
    int32_t* sel = a.s.sel + size_t(r) * kTopK;
    for (int j = lo; j < hi; ++j) {
        bool m;
        if (replay) m = member[j] != 0;
        else {
            const uint32_t key = key_of(__ldcg(scores + j));
            m = key > cut || (key == cut && taken++ < take);
        }
        if (m && out < uint32_t(k)) sel[out++] = j;
    }
    if (t == 0) {
        int32_t* info = a.s.info + 4 * r;
        info[0] = straddle;
        info[1] = any_nan;
        info[2] = replay;
        info[3] = int32_t(eq);
    }
    // leave the counters zero for the next call
    for (int i = t; i < 2048; i += kThreads) ghist[i] = 0;
    if (t == 0) {
        ticket[0] = 0;
        ticket[1] = 0;
    }
}

// ---------------------------------------------------------------------------------------------------------------
// K3: attention scores of the selected rows, 16 heads per history row (the key row is read once).

struct ScoreArgs {
    DevHistory h;
    DevScratch s;
    int pos0;
    const int* live_pos;
};

constexpr int kScoreEntries = 64;

__global__ void __launch_bounds__(kThreads) attn_score_kernel(ScoreArgs a) {
    __shared__ float qs[kQRows];
    const int r = blockIdx.y;
    const int visible = first_pos(a) + r + 1;
    const int m = min(visible, kTopK);
    const int e0 = blockIdx.x * kScoreEntries;
    if (e0 >= m) return;
    for (int i = threadIdx.x; i < kQRows; i += kThreads) qs[i] = a.s.q[r * kQRows + i];
    __syncthreads();
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int32_t* sel = a.s.sel + size_t(r) * kTopK;
    float* sc = a.s.sc + size_t(r) * kHeads * kTopK;
    for (int e = e0 + warp; e < min(e0 + kScoreEntries, m); e += kThreads / 32) {
        const int j = visible > kTopK ? sel[e] : e;
        const uint16_t* kr = a.h.k + size_t(j) * kHead;
        float kf[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) kf[i] = f16f(__ldg(kr + lane + 32 * i));
#pragma unroll 4
        for (int hh = 0; hh < kHeads; ++hh) {
            float acc = 0.0f;
#pragma unroll
            for (int i = 0; i < 8; ++i) acc = __fmaf_rn(kf[i], qs[hh * kHead + lane + 32 * i], acc);
            acc = reduce_f16_f32(acc);
            if (lane == 0) sc[hh * kTopK + e] = __fadd_rn(__fmul_rn(acc, kScale), 0.0f);
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------
// K4: the running softmax. Block (head, part, row); thread d of the part owns value index d. The running maxima and
// the weights are computed in parallel (a maximum is exact in any order), then each thread runs its chain in
// history order exactly as the oracle: on a new maximum VKQ *= expf(Mold - M), then VKQ = fma(v, w, VKQ), and
// S = fma(S, ms, vs).

struct ChainArgs {
    DevHistory h;
    DevScratch s;
    int pos0;
    int split;
    const int* live_pos;
};

__global__ void __launch_bounds__(kThreads) attn_chain_kernel(ChainArgs a) {
    __shared__ float s_s[kTopK], ms_s[kTopK], vs_s[kTopK];
    __shared__ int j_s[kTopK];
    __shared__ float tmax[kThreads];
    const int r = blockIdx.y;
    const int hh = blockIdx.x / a.split, part = blockIdx.x % a.split;
    const int T = blockDim.x, t = threadIdx.x;
    const int d = part * T + t;
    const int visible = first_pos(a) + r + 1;
    const int m = min(visible, kTopK);
    const int n_kv = (visible + kKvPad - 1) / kKvPad * kKvPad;
    const int32_t* sel = a.s.sel + size_t(r) * kTopK;
    const float* sc = a.s.sc + (size_t(r) * kHeads + hh) * kTopK;
    for (int e = t; e < m; e += T) {
        s_s[e] = sc[e];
        j_s[e] = visible > kTopK ? sel[e] : e;
    }
    __syncthreads();
    const int C = (m + T - 1) / T;
    const int lo = min(m, t * C), hi = min(m, lo + C);
    float lm = __uint_as_float(0xff800000u);
    for (int e = lo; e < hi; ++e) lm = fmaxf(lm, s_s[e]);
    tmax[t] = lm;
    __syncthreads();
    if (t == 0) {
        float acc = __uint_as_float(0xff800000u);
        for (int u = 0; u < T; ++u) {
            const float v = tmax[u];
            tmax[u] = acc;
            acc = fmaxf(acc, v);
        }
    }
    __syncthreads();
    float M = tmax[t];
    for (int e = lo; e < hi; ++e) {
        const float s = s_s[e];
        if (s > M) {
            ms_s[e] = fn_cuda::exp(__fsub_rn(M, s));
            vs_s[e] = 1.0f;
            M = s;
        } else {
            ms_s[e] = 1.0f;
            vs_s[e] = fn_cuda::exp(__fsub_rn(s, M));
        }
    }
    __syncthreads();
    float acc = 0.0f, S = 0.0f;
    const uint16_t* vcol = a.h.v + d;
    constexpr int U = 8;
    float vb[U];
#pragma unroll
    for (int u = 0; u < U; ++u) vb[u] = u < m ? f16f(__ldg(vcol + size_t(j_s[u]) * kHead)) : 0.0f;
    for (int e0 = 0; e0 < m; e0 += U) {
        float nb[U];
#pragma unroll
        for (int u = 0; u < U; ++u) {
            const int e = e0 + U + u;
            nb[u] = e < m ? f16f(__ldg(vcol + size_t(j_s[e]) * kHead)) : 0.0f;
        }
#pragma unroll
        for (int u = 0; u < U; ++u) {
            const int e = e0 + u;
            if (e < m) {
                const float ms = ms_s[e], vs = vs_s[e];
                if (ms != 1.0f) acc = __fmul_rn(acc, ms);  // a factor of 1 leaves every value as it is
                acc = __fmaf_rn(vb[u], vs, acc);
                S = __fmaf_rn(S, ms, vs);
            }
        }
#pragma unroll
        for (int u = 0; u < U; ++u) vb[u] = nb[u];
    }
    float o;
    if (n_kv >= kSplitFrom) o = S == 0.0f ? 0.0f : __fmul_rn(__fadd_rn(acc, 0.0f), __fdiv_rn(1.0f, S));
    else o = __fmul_rn(acc, S == 0.0f ? 0.0f : __fdiv_rn(1.0f, S));
    a.s.att[r * kQRows + hh * kHead + d] = o;
}

// ---------------------------------------------------------------------------------------------------------------
// K5: the output projection, attn_output (4,096 to 3,072) of the BF16-rounded attention output.

struct OutArgs {
    DevWeights w;
    DevScratch s;
    float* y;
    StreamWrite write;   // if write.s_out: the trunk's stream write of each output (y, if set, gets the output too)
};

template <int R>
__global__ void __launch_bounds__(kThreads) attn_out_kernel(OutArgs a) {
    __shared__ uint16_t xs[R * kQRows];
    for (int i = threadIdx.x; i < R * kQRows; i += kThreads) xs[i] = bf16_rn(a.s.att[i]);
    __syncthreads();
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int base = blockIdx.x * kOutRows;
    for (int o = base + warp; o < base + kOutRows; o += kThreads / 32) {
        float out[R];
        warp_row_bf16<R, kQRows>(a.w.wo + size_t(o) * kQRows, xs, lane, out);
        if (lane == 0)
#pragma unroll
            for (int r = 0; r < R; ++r) {
                if (a.y) a.y[r * kWidth + o] = out[r];
                if (a.write.s_out) {
                    const size_t k = size_t(r) * 3 * kWidth + size_t(o) * 3;
                    kern::stream_write_one(a.write.s_in + k, a.write.mix, a.write.write_w, out[r], a.write.s_out + k);
                }
            }
    }
}

__global__ void __launch_bounds__(kThreads) replay_kernel(const float* scores, int n, int k, uint8_t* member) {
    __shared__ int heap_i[kTopK];
    __shared__ float heap_s[kTopK];
    __shared__ float stage[kThreads * 4];
    heap_select_block(scores, n, k, member, heap_i, heap_s, stage);
}

bool launched(const char** err) {
    const cudaError_t e = cudaGetLastError();
    if (e == cudaSuccess) return true;
    if (err) *err = cudaGetErrorString(e);
    return false;
}

size_t al(size_t b) { return (b + 255) / 256 * 256; }

}  // namespace

// The per-row arrays of the selection (scores, candidates, membership) have a stride of the capacity padded to a
// multiple of 256: the index kernel writes -inf up to the padded history length the oracle scores.
size_t row_stride(int capacity) { return (size_t(capacity) + kKvPad - 1) / kKvPad * kKvPad; }

size_t scratch_bytes(int max_rows, int capacity) {
    const size_t R = size_t(max_rows), C = row_stride(capacity);
    return al(R * kQRows * 4) + al(R * kIdxQRows * 4) + 2 * al(R * kIdxHeads * 4) + 2 * al(R * kIdxHead * 4) +
           al(R * C * 4) + al(R * 2048 * 4) + al(R * 2 * 4) + al(R * C * 4) + al(R * C) + al(R * kTopK * 4) +
           al(R * 4 * 4) + al(R * kHeads * kTopK * 4) + al(R * kQRows * 4);
}

DevScratch scratch_layout(void* base, int max_rows, int capacity) {
    const size_t R = size_t(max_rows), C = row_stride(capacity);
    char* p = static_cast<char*>(base);
    auto take = [&](size_t b) {
        char* q = p;
        p += al(b);
        return q;
    };
    DevScratch s;
    s.q = reinterpret_cast<float*>(take(R * kQRows * 4));
    s.iq = reinterpret_cast<float*>(take(R * kIdxQRows * 4));
    s.hw_raw = reinterpret_cast<float*>(take(R * kIdxHeads * 4));
    s.hw = reinterpret_cast<float*>(take(R * kIdxHeads * 4));
    s.ikraw = reinterpret_cast<float*>(take(R * kIdxHead * 4));
    s.ikn = reinterpret_cast<float*>(take(R * kIdxHead * 4));
    s.scores = reinterpret_cast<float*>(take(R * C * 4));
    s.hist = reinterpret_cast<uint32_t*>(take(R * 2048 * 4));
    s.ticket = reinterpret_cast<uint32_t*>(take(R * 2 * 4));
    s.cand = reinterpret_cast<uint32_t*>(take(R * C * 4));
    s.member = reinterpret_cast<uint8_t*>(take(R * C));
    s.sel = reinterpret_cast<int32_t*>(take(R * kTopK * 4));
    s.info = reinterpret_cast<int32_t*>(take(R * 4 * 4));
    s.sc = reinterpret_cast<float*>(take(R * kHeads * kTopK * 4));
    s.att = reinterpret_cast<float*>(take(R * kQRows * 4));
    s.max_rows = max_rows;
    s.capacity = capacity;
    s.stride = int(C);
    return s;
}

void scratch_clear(const DevScratch& s, void* stream) {
    cudaStream_t st = static_cast<cudaStream_t>(stream);
    cudaMemsetAsync(s.hist, 0, size_t(s.max_rows) * 2048 * 4, st);
    cudaMemsetAsync(s.ticket, 0, size_t(s.max_rows) * 2 * 4, st);
}

namespace {
// Both forms of the call. live: the positions are read on the card from live.pos at run time, the index kernel is
// launched iff the host's pos0 sees more than 2,048 positions (its grid for that pos0; index_grid() for another),
// the score kernel with its whole grid of 2,048 entries (blocks past the visible rows return at once).
bool launch(const DevWeights& w, const DevHistory& h, const DevScratch& s, const float* x, float* y, int pos0, int rows,
            const Options& opt, const Live* live, void* stream, const char** err) {
    if (rows < 1 || rows > kMaxSpan || rows > s.max_rows || pos0 < 0 || pos0 + rows > h.capacity ||
        h.capacity > s.capacity ||
        !(opt.chain_split == 1 || opt.chain_split == 2 || opt.chain_split == 4 || opt.chain_split == 8)) {
        if (err) *err = "attn::forward: span, capacity or option out of range";
        return false;
    }
    if (live && (!live->pos || (!y && !live->write.s_out))) {
        if (err) *err = "attn::forward_live: no live position or no output";
        return false;
    }
    const int* lp = live ? live->pos : nullptr;
    cudaStream_t st = static_cast<cudaStream_t>(stream);
    const InArgs in{w, h, s, x, pos0, lp};
    const int in_blocks = 1 + kSegB + kBlocksA;
    switch (rows) {
        case 1: attn_in_kernel<1><<<in_blocks, kThreads, 0, st>>>(in); break;
        case 2: attn_in_kernel<2><<<in_blocks, kThreads, 0, st>>>(in); break;
        case 3: attn_in_kernel<3><<<in_blocks, kThreads, 0, st>>>(in); break;
        default: attn_in_kernel<4><<<in_blocks, kThreads, 0, st>>>(in); break;
    }
    if (!launched(err)) return false;
    const int last_visible = pos0 + rows;
    if (last_visible > kTopK) {
        const int n_kv = (last_visible + kKvPad - 1) / kKvPad * kKvPad;
        const dim3 grid((n_kv + kIndexRowsPerBlock - 1) / kIndexRowsPerBlock, rows);
        attn_index_kernel<<<grid, kThreads, 0, st>>>(IndexArgs{h, s, pos0, opt.lower_index_ties, lp});
        if (!launched(err)) return false;
    }
    const int m_max = live ? kTopK : last_visible < kTopK ? last_visible : kTopK;
    attn_score_kernel<<<dim3((m_max + kScoreEntries - 1) / kScoreEntries, rows), kThreads, 0, st>>>(
        ScoreArgs{h, s, pos0, lp});
    if (!launched(err)) return false;
    attn_chain_kernel<<<dim3(kHeads * opt.chain_split, rows), kHead / opt.chain_split, 0, st>>>(
        ChainArgs{h, s, pos0, opt.chain_split, lp});
    if (!launched(err)) return false;
    const OutArgs out{w, s, y, live ? live->write : StreamWrite{}};
    const int out_blocks = kWidth / kOutRows;
    switch (rows) {
        case 1: attn_out_kernel<1><<<out_blocks, kThreads, 0, st>>>(out); break;
        case 2: attn_out_kernel<2><<<out_blocks, kThreads, 0, st>>>(out); break;
        case 3: attn_out_kernel<3><<<out_blocks, kThreads, 0, st>>>(out); break;
        default: attn_out_kernel<4><<<out_blocks, kThreads, 0, st>>>(out); break;
    }
    return launched(err);
}
}  // namespace

bool forward(const DevWeights& w, const DevHistory& h, const DevScratch& s, const float* x, float* y, int pos0,
             int rows, const Options& opt, void* stream, const char** err) {
    return launch(w, h, s, x, y, pos0, rows, opt, nullptr, stream, err);
}

bool forward_live(const DevWeights& w, const DevHistory& h, const DevScratch& s, const float* x, float* y, int pos0,
                  int rows, const Options& opt, const Live& live, void* stream, const char** err) {
    return launch(w, h, s, x, y, pos0, rows, opt, &live, stream, err);
}

const void* index_kernel() { return reinterpret_cast<const void*>(&attn_index_kernel); }

unsigned index_grid(int last_visible) {
    const int n_kv = (last_visible + kKvPad - 1) / kKvPad * kKvPad;
    return unsigned((n_kv + kIndexRowsPerBlock - 1) / kIndexRowsPerBlock);
}

bool replay_partial_sort(const float* scores, int n, int k, uint8_t* member, void* stream, const char** err) {
    if (k < 1 || k > kTopK || n < k) {
        if (err) *err = "replay_partial_sort: k out of range";
        return false;
    }
    replay_kernel<<<1, kThreads, 0, static_cast<cudaStream_t>(stream)>>>(scores, n, k, member);
    return launched(err);
}


bool mix_rows(const DevHistory& h, const DevScratch& s, int pos0, int rows, const Options& opt, void* stream,
              const char** err) {
    if (rows < 1 || rows > s.max_rows || pos0 < 0 || pos0 + rows > h.capacity || h.capacity > s.capacity ||
        !(opt.chain_split == 1 || opt.chain_split == 2 || opt.chain_split == 4 || opt.chain_split == 8)) {
        if (err) *err = "attn::mix_rows: span, capacity or option out of range";
        return false;
    }
    cudaStream_t st = static_cast<cudaStream_t>(stream);
    const int last_visible = pos0 + rows;
    if (last_visible > kTopK) {
        const int n_kv = (last_visible + kKvPad - 1) / kKvPad * kKvPad;
        const dim3 grid((n_kv + kIndexRowsPerBlock - 1) / kIndexRowsPerBlock, rows);
        attn_index_kernel<<<grid, kThreads, 0, st>>>(IndexArgs{h, s, pos0, opt.lower_index_ties, nullptr});
        if (!launched(err)) return false;
    }
    const int m_max = last_visible < kTopK ? last_visible : kTopK;
    attn_score_kernel<<<dim3((m_max + kScoreEntries - 1) / kScoreEntries, rows), kThreads, 0, st>>>(ScoreArgs{h, s, pos0, nullptr});
    if (!launched(err)) return false;
    attn_chain_kernel<<<dim3(kHeads * opt.chain_split, rows), kHead / opt.chain_split, 0, st>>>(
        ChainArgs{h, s, pos0, opt.chain_split, nullptr});
    return launched(err);
}
}  // namespace strata::nano::attn
