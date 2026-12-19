// Card kernels of Nano's trunk (plan step 3): stream read and write, the exact RMS normalisation, the BF16 products
// in two forms, the sparse column-major down product with zero skipping, and the recurrent mixer. Every kernel works
// on a span of R rows (R <= 8 per launch; generation is R = 1, a verify pass a few rows) and gives each row the bytes
// that one row alone gives: rows of a span only share weight reads.
//
// Arithmetic: the oracle's order, operator by operator (trunk_ref.hpp has the host version and the reasons). This
// file is compiled with -fmad=false and without fast-math: every fused multiply-add is written out with __fmaf_rn,
// everything else is a separate rounding.
#pragma once

#include "fn_cuda.cuh"
#include "stream_write.cuh"

#include <cstdint>

namespace strata::nano::kern {

constexpr unsigned kFull = 0xFFFFFFFFu;
constexpr int kW = 3072;
constexpr int kMaxR = 8;

__device__ __forceinline__ float bf(uint32_t h) { return __uint_as_float(h << 16); }
__device__ __forceinline__ uint16_t to_bf16(float s) {
    const uint32_t u = __float_as_uint(s);
    if ((u & 0x7fffffffu) > 0x7f800000u) return uint16_t((u >> 16) | 64);
    return uint16_t((u + (0x7fffu + ((u >> 16) & 1u))) >> 16);
}
// the oracle's dot of n < 32 F32 values (the leftover loop from +0, fused)
__device__ __forceinline__ float dot_short(const float* w, const float* s, int n) {
    float a = 0.0f;
    for (int i = 0; i < n; ++i) a = __fmaf_rn(w[i], s[i], a);
    return a;
}

// ----------------------------------------------------------------------------------------- exact RMS normalisation
// The oracle adds the n squares (each rounded to F32) one by one in double, then mean = float(sum / n). The card adds
// them as a tree in double and knows how far that can be from the sequential sum: both are within (steps) x 2^-53 x
// sum of the exact sum. If the two ends of that interval map to the same F32 mean, so does the oracle's sum (the map
// is monotone); otherwise the sum is redone in the oracle's order by one thread (plan 4.5). The counter `seq` counts
// those redos; `force_seq` takes the sequential path always (test T3 checks that both paths agree).
struct NormStats {
    unsigned long long* seq = nullptr;     // number of sequential redos (optional)
    int force_seq = 0;
};
__device__ __forceinline__ float mean_of(double s, int n) { return __double2float_rn(__ddiv_rn(s, double(n))); }

// Block-wide: v[0..n) in shared memory (already the values to square). All threads of the block call it; returns the
// oracle's scale 1 / sqrtf(mean + eps) to every thread. `red` is shared scratch of 33 doubles.
static __device__ float block_norm_scale(const float* v, int n, float eps, double* red, NormStats st) {
    double p = 0.0;
    int steps = 0;
    for (int i = threadIdx.x; i < n; i += blockDim.x, ++steps) p = __dadd_rn(p, double(__fmul_rn(v[i], v[i])));
    for (int off = 16; off > 0; off >>= 1) p = __dadd_rn(p, __shfl_down_sync(kFull, p, off));
    const int warps = int(blockDim.x >> 5);
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = p;
    __syncthreads();
    if (threadIdx.x == 0) {
        double s = 0.0;
        for (int w = 0; w < warps; ++w) s = __dadd_rn(s, red[w]);
        // steps of the tree: the per-thread chain, 5 shuffle levels, the warp chain; the oracle's chain: n - 1
        const double depth = double(steps + 5 + warps + n + 4);
        const double bound = __dmul_rn(s, depth * 0x1p-52);
        const float lo = mean_of(__dsub_rn(s, bound), n), hi = mean_of(__dadd_rn(s, bound), n);
        float mean;
        if (lo == hi && !st.force_seq) mean = lo;
        else {
            double q = 0.0;
            for (int i = 0; i < n; ++i) q = __dadd_rn(q, double(__fmul_rn(v[i], v[i])));
            mean = mean_of(q, n);
            if (st.seq) atomicAdd(st.seq, 1ull);
        }
        red[32] = double(__fdiv_rn(1.0f, __fsqrt_rn(__fadd_rn(mean, eps))));
    }
    __syncthreads();
    const float scale = float(red[32]);
    __syncthreads();
    return scale;
}

// Warp-wide version for short rows (the recurrent mixer's 128- and 64-wide norms): v in shared memory, lane-strided.
static __device__ float warp_norm_scale(const float* v, int n, float eps, NormStats st) {
    const int lane = threadIdx.x & 31;
    double p = 0.0;
    int steps = 0;
    for (int i = lane; i < n; i += 32, ++steps) p = __dadd_rn(p, double(__fmul_rn(v[i], v[i])));
    for (int off = 16; off > 0; off >>= 1) p = __dadd_rn(p, __shfl_down_sync(kFull, p, off));
    float mean = 0.0f;
    if (lane == 0) {
        const double depth = double(steps + 5 + n + 4);
        const double bound = __dmul_rn(p, depth * 0x1p-52);
        const float lo = mean_of(__dsub_rn(p, bound), n), hi = mean_of(__dadd_rn(p, bound), n);
        if (lo == hi && !st.force_seq) mean = lo;
        else {
            double q = 0.0;
            for (int i = 0; i < n; ++i) q = __dadd_rn(q, double(__fmul_rn(v[i], v[i])));
            mean = mean_of(q, n);
            if (st.seq) atomicAdd(st.seq, 1ull);
        }
    }
    mean = __shfl_sync(kFull, mean, 0);
    return __fdiv_rn(1.0f, __fsqrt_rn(__fadd_rn(mean, eps)));
}

// ------------------------------------------------------------------------------------------------- prologues
// What a product kernel does before its weight loop: it fills shared memory with the R input rows rounded to BF16.
enum Pro : int {
    kProVec = 0,      // the F32 input rows are given (x, row stride xs)
    kProStream = 1,   // stream read and norm: a[j] = dot3(read_w, s[j]); x = a * scale(a) * norm_w   (n_in = 3072)
    kProNorm = 2,     // plain norm of the given rows: x = in * scale(in) * norm_w
};
struct ProArgs {
    const float* x = nullptr;   // kProVec, kProNorm: input rows
    long long xs = 0;           // row stride of x in floats
    const float* streams = nullptr;   // kProStream: R rows of 3 x 3072 (s[j * 3 + r])
    const float* read_w = nullptr;    // 3 read weights
    const float* norm_w = nullptr;    // the norm's weights
    float eps = 1e-5f;
    float* dbg_a = nullptr;     // optional: the read result a (kProStream), R x n_in, written by block 0
    float* dbg_x = nullptr;     // optional: the normalised F32 input, R x n_in, written by block 0
    NormStats st;
};

// Fills xsm[r * n_in + i] (BF16) for r < R; tmp is shared scratch of n_in floats; red of 33 doubles.
// `cta` is the logical block that stores the optional debug outputs (block 0); `xf`, if given, receives the
// normalised F32 rows too (R x n_in, shared memory: the joined token's fused router reads them).
template <int PRO>
__device__ void prologue(const ProArgs& p, int R, int n_in, uint16_t* xsm, float* tmp, double* red, int cta = -1,
                         float* xf = nullptr) {
    if (cta < 0) cta = int(blockIdx.x);
    for (int r = 0; r < R; ++r) {
        if constexpr (PRO == kProVec) {
            for (int i = threadIdx.x; i < n_in; i += blockDim.x) {
                xsm[r * n_in + i] = to_bf16(p.x[r * p.xs + i]);
                if (xf) xf[r * n_in + i] = p.x[r * p.xs + i];
            }
        } else {
            if constexpr (PRO == kProStream) {
                const float* s = p.streams + (long long) r * 3 * n_in;
                const float w0 = p.read_w[0], w1 = p.read_w[1], w2 = p.read_w[2];
                for (int j = threadIdx.x; j < n_in; j += blockDim.x) {
                    float a = 0.0f;
                    a = __fmaf_rn(w0, s[j * 3], a);
                    a = __fmaf_rn(w1, s[j * 3 + 1], a);
                    a = __fmaf_rn(w2, s[j * 3 + 2], a);
                    tmp[j] = a;
                }
            } else {
                for (int i = threadIdx.x; i < n_in; i += blockDim.x) tmp[i] = p.x[r * p.xs + i];
            }
            __syncthreads();
            const float scale = block_norm_scale(tmp, n_in, p.eps, red, p.st);
            for (int j = threadIdx.x; j < n_in; j += blockDim.x) {
                const float xv = __fmul_rn(__fmul_rn(tmp[j], scale), p.norm_w[j]);
                xsm[r * n_in + j] = to_bf16(xv);
                if (xf) xf[r * n_in + j] = xv;
                if (cta == 0 && p.dbg_x) p.dbg_x[(long long) r * n_in + j] = xv;
                if (cta == 0 && p.dbg_a && PRO == kProStream) p.dbg_a[(long long) r * n_in + j] = tmp[j];
            }
            __syncthreads();
        }
    }
    __syncthreads();
}

// ------------------------------------------------------------------------------------------------- epilogues
enum Epi : int {
    kEpiStore = 0,    // y[r * ys + o] = value
    kEpiRelu2 = 1,    // h = value (stored if y), act = relu2(h) as F32 (if act) and as BF16 (actb)
    kEpiWrite = 2,    // f = value (+ add[r][o]); out[r][o * 3 + q] = dot3(mix[q], s[r][o]) + fma(w[q], f, 0)
};
struct EpiArgs {
    float* act = nullptr;          // kEpiRelu2: F32 activation (optional)
    uint16_t* actb = nullptr;      // kEpiRelu2: BF16 activation, the down product's input
    long long as = 0;              // row stride of act / actb
    const float* add = nullptr;    // kEpiWrite: optional second term (the routed part's shared-expert sum)
    long long adds = 0;
    const float* s_in = nullptr;   // kEpiWrite: the streams the mix reads, R x 3 x 3072
    const float* mix = nullptr;    // 3 x 3 (row q = mix[q * 3 ..])
    const float* write_w = nullptr;
    float* s_out = nullptr;        // R x 3 x 3072
    float* dbg_mixed = nullptr;    // optional, R x 3 x 3072
    float* dbg_written = nullptr;
    float* dbg_f = nullptr;        // optional: f, R x 3072 (with the add; the product alone is in y)
};

__device__ __forceinline__ float relu2(float x) { return fn_cuda::relu2(x); }

__device__ __forceinline__ void epi_write(const EpiArgs& e, int r, int o, float f) {
    if (e.add) f = __fadd_rn(f, e.add[r * e.adds + o]);
    if (e.dbg_f) e.dbg_f[(long long) r * kW + o] = f;
    const long long k = (long long) r * 3 * kW + o * 3;
    stream_write_one(e.s_in + k, e.mix, e.write_w, f, e.s_out + k, e.dbg_mixed ? e.dbg_mixed + k : nullptr,
                     e.dbg_written ? e.dbg_written + k : nullptr);
}

template <int EPI>
__device__ __forceinline__ void epilogue(const EpiArgs& e, float* y, long long ys, int r, int o, float v) {
    if constexpr (EPI == kEpiStore) {
        y[r * ys + o] = v;
    } else if constexpr (EPI == kEpiRelu2) {
        if (y) y[r * ys + o] = v;
        const float a = relu2(v);
        if (e.act) e.act[r * e.as + o] = a;
        e.actb[r * e.as + o] = to_bf16(a);
    } else {
        if (y) y[r * ys + o] = v;
        epi_write(e, r, o, v);
    }
}

// The stream write alone, for a mixer output computed elsewhere (the attention mixer's projection is step 4's):
// grid-stride over R x 3072 outputs.
// (The non-template kernels are defined only where the trunk's launchers are: another translation unit that wants
// the device bodies alone defines STRATA_NANO_TRUNK_BODIES_ONLY before including this header.)
#ifndef STRATA_NANO_TRUNK_BODIES_ONLY
__global__ void k_write(EpiArgs e, const float* f, int R) {
    for (int k = blockIdx.x * blockDim.x + threadIdx.x; k < R * kW; k += gridDim.x * blockDim.x)
        epi_write(e, k / kW, k % kW, f[k]);
}
#endif

// ------------------------------------------------------------------------------------------------- BF16 products
// Up to 6 row-major matrices with the same input, one kernel ("segments"; the recurrent mixer's six projections).
struct Seg {
    const uint16_t* w = nullptr;   // rows x n_in, row-major
    float* y = nullptr;            // output, row stride ys
    long long ys = 0;
    int rows = 0;
};
struct Segs {
    Seg s[6];
    int n = 0;
    int total = 0;
};
__device__ __forceinline__ int seg_of(const Segs& g, int& o) {
    int k = 0;
    while (k + 1 < g.n && o >= g.s[k].rows) { o -= g.s[k].rows; ++k; }
    return k;
}

// eight products into the eight sums of positions 8t .. 8t+7
__device__ __forceinline__ void fma8(float* s, const uint4 w, const uint4 x) {
    s[0] = __fmaf_rn(__uint_as_float(x.x << 16), __uint_as_float(w.x << 16), s[0]);
    s[1] = __fmaf_rn(__uint_as_float(x.x & 0xFFFF0000u), __uint_as_float(w.x & 0xFFFF0000u), s[1]);
    s[2] = __fmaf_rn(__uint_as_float(x.y << 16), __uint_as_float(w.y << 16), s[2]);
    s[3] = __fmaf_rn(__uint_as_float(x.y & 0xFFFF0000u), __uint_as_float(w.y & 0xFFFF0000u), s[3]);
    s[4] = __fmaf_rn(__uint_as_float(x.z << 16), __uint_as_float(w.z << 16), s[4]);
    s[5] = __fmaf_rn(__uint_as_float(x.z & 0xFFFF0000u), __uint_as_float(w.z & 0xFFFF0000u), s[5]);
    s[6] = __fmaf_rn(__uint_as_float(x.w << 16), __uint_as_float(w.w << 16), s[6]);
    s[7] = __fmaf_rn(__uint_as_float(x.w & 0xFFFF0000u), __uint_as_float(w.w & 0xFFFF0000u), s[7]);
}
// Thread t (0..3) of a row group holds the sums of positions 8t + j. The oracle's combination (s[l] + s[l+16]) +
// (s[l+8] + s[l+24]), then t[m] + t[m+4], then (t0 + t2) + (t1 + t3), across the four threads; result in thread 0.
__device__ __forceinline__ float combine4(float* s, int t) {
    float o[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) o[j] = __shfl_down_sync(kFull, s[j], 2, 4);
    if (t < 2) {
#pragma unroll
        for (int j = 0; j < 8; ++j) s[j] = __fadd_rn(s[j], o[j]);
    }
#pragma unroll
    for (int j = 0; j < 8; ++j) o[j] = __shfl_down_sync(kFull, s[j], 1, 4);
    if (t == 0) {
#pragma unroll
        for (int j = 0; j < 8; ++j) s[j] = __fadd_rn(s[j], o[j]);
    }
    float g[4];
#pragma unroll
    for (int m = 0; m < 4; ++m) g[m] = __fadd_rn(s[m], s[m + 4]);
    return __fadd_rn(__fadd_rn(g[0], g[2]), __fadd_rn(g[1], g[3]));
}
// one lane per position mod 32 (the warp form): 16, 8, 4, 2, 1 with shuffles; result in lane 0
__device__ __forceinline__ float combine_warp_bf16(float a) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) a = __fadd_rn(a, __shfl_down_sync(kFull, a, off));
    return a;
}
// the same for ggml_vec_dot_f32: 16, 8, 4, then 1 and 2 (two horizontal adds); result in lane 0
__device__ __forceinline__ float combine_warp_f32(float a) {
    a = __fadd_rn(a, __shfl_down_sync(kFull, a, 16));
    a = __fadd_rn(a, __shfl_down_sync(kFull, a, 8));
    a = __fadd_rn(a, __shfl_down_sync(kFull, a, 4));
    a = __fadd_rn(a, __shfl_down_sync(kFull, a, 1));
    a = __fadd_rn(a, __shfl_down_sync(kFull, a, 2));
    return a;
}

// Kernel forms (T3 checks that every form gives the same bytes):
//   kForm16  16-byte loads, four threads per output, U loads in flight (the plan's default, item 9)
//   kFormWarp one lane per position mod 32, one warp per output, U two-byte loads in flight (the existing form)
enum Form : int { kForm16 = 0, kFormWarp = 1 };

// y = W x for R rows, outputs spread over the grid (grid-stride over output tiles). Dynamic shared memory:
// R * n_in BF16 for the inputs, plus n_in floats of scratch for the prologue's norm. n_in a multiple of 32 (16 bytes
// x 4 threads x 8 for kForm16: a multiple of 32 also suffices since each thread loads one 16-byte piece per 32).
// The weight loop of k_prod after its prologue, for logical block `cta` of `ncta` (grid-stride over the output
// tiles; a fused kernel of the joined token calls it with its own block numbering). Every output is computed by one
// thread group alone, so the bytes do not depend on the grid.
template <int R, int U, int FORM, int EPI>
__device__ __forceinline__ void prod_tiles(const Segs& g, int n_in, const uint16_t* xsm, const EpiArgs& ea, int cta,
                                           int ncta) {
    if constexpr (FORM == kForm16) {
        const int per_block = int(blockDim.x >> 2);
        const int t = threadIdx.x & 3;
        const int K = n_in / 32;
        const uint4* xv = reinterpret_cast<const uint4*>(xsm);
        for (int base = cta * per_block; base < g.total; base += ncta * per_block) {
            int o = base + int(threadIdx.x >> 2);
            const bool valid = o < g.total;
            int oo = valid ? o : 0;
            const int k_seg = seg_of(g, oo);
            const Seg& sg = g.s[k_seg];
            const uint4* row = reinterpret_cast<const uint4*>(sg.w + (size_t) oo * n_in);
            float s[R][8];
#pragma unroll
            for (int r = 0; r < R; ++r)
#pragma unroll
                for (int j = 0; j < 8; ++j) s[r][j] = 0.0f;
            const int KK = valid ? K : 0;
            int k = 0;
            for (; k + U <= KK; k += U) {
                uint4 v[U];
#pragma unroll
                for (int u = 0; u < U; ++u) v[u] = __ldg(row + (k + u) * 4 + t);
#pragma unroll
                for (int u = 0; u < U; ++u)
#pragma unroll
                    for (int r = 0; r < R; ++r) fma8(s[r], v[u], xv[r * (n_in / 8) + (k + u) * 4 + t]);
            }
            for (; k < KK; ++k) {
                const uint4 v = __ldg(row + k * 4 + t);
#pragma unroll
                for (int r = 0; r < R; ++r) fma8(s[r], v, xv[r * (n_in / 8) + k * 4 + t]);
            }
#pragma unroll
            for (int r = 0; r < R; ++r) {
                const float val = combine4(s[r], t);
                if (valid && t == 0) epilogue<EPI>(ea, sg.y, sg.ys, r, oo, val);
            }
        }
    } else {
        const int per_block = int(blockDim.x >> 5);
        const int lane = threadIdx.x & 31;
        for (int base = cta * per_block; base < g.total; base += ncta * per_block) {
            const int o = base + int(threadIdx.x >> 5);
            if (o >= g.total) continue;   // whole warps only
            int oo = o;
            const int k_seg = seg_of(g, oo);
            const Seg& sg = g.s[k_seg];
            const uint16_t* row = sg.w + (size_t) oo * n_in;
            float a[R];
#pragma unroll
            for (int r = 0; r < R; ++r) a[r] = 0.0f;
            int i = lane;
            for (; i + 32 * (U - 1) < n_in; i += 32 * U) {
                uint16_t wv[U];
#pragma unroll
                for (int u = 0; u < U; ++u) wv[u] = __ldg(row + i + 32 * u);
#pragma unroll
                for (int u = 0; u < U; ++u)
#pragma unroll
                    for (int r = 0; r < R; ++r) a[r] = __fmaf_rn(bf(xsm[r * n_in + i + 32 * u]), bf(wv[u]), a[r]);
            }
            for (; i < n_in; i += 32) {
                const uint16_t wv = __ldg(row + i);
#pragma unroll
                for (int r = 0; r < R; ++r) a[r] = __fmaf_rn(bf(xsm[r * n_in + i]), bf(wv), a[r]);
            }
#pragma unroll
            for (int r = 0; r < R; ++r) {
                const float val = combine_warp_bf16(a[r]);
                if (lane == 0) epilogue<EPI>(ea, sg.y, sg.ys, r, oo, val);
            }
        }
    }
}

template <int R, int U, int FORM, int PRO, int EPI>
__global__ void __launch_bounds__(256) k_prod(Segs g, int n_in, ProArgs pa, EpiArgs ea) {
    extern __shared__ __align__(16) unsigned char smem[];
    uint16_t* xsm = reinterpret_cast<uint16_t*>(smem);
    float* tmp = reinterpret_cast<float*>(smem + ((size_t(R) * n_in * 2 + 15) & ~size_t(15)));
    __shared__ double red[33];
    prologue<PRO>(pa, R, n_in, xsm, tmp, red);
    prod_tiles<R, U, FORM, EPI>(g, n_in, xsm, ea, int(blockIdx.x), int(gridDim.x));
}

// --------------------------------------------------------------------------- sparse column-major down product
// y[r][o] = sum over i of act[r][i] * W[o][i] with W stored by column (wt[i * n_out + o]). The oracle's 32 sums by
// position mod 32 are kept: block (tile, l) adds, in increasing i, the rows i = l (mod 32) where any row of the span
// has a non-zero activation (zero skipping, plan 3.5 item 7; with `skip` off every i of the class), into its 32-bit
// partial sums part[r][l][o]. The last block of a tile to finish combines the 32 sums in the oracle's order.
// Skipping a zero term changes a partial sum only when that sum is a zero (it can flip the zero's sign), and a sign
// of zero changes no later non-zero value; so a combined output that is not zero is exact, and an output that is +-0
// is computed again in the dense order with every term (LOG.md, Nano engine base: the plan's 4.4 guard assumed normal
// weights; 25 of the 32 trunk down matrices hold BF16 subnormals). `redo` counts those recomputations.
struct DownArgs {
    const uint16_t* wt = nullptr;      // n_in x n_out, column-major copy of the down matrix
    const uint16_t* actb = nullptr;    // R x n_in activations (BF16), row stride as
    long long as = 0;
    int n_in = 0, n_out = 0;
    int skip = 1;
    float* part = nullptr;             // R x 32 x n_out scratch
    unsigned* tickets = nullptr;       // one per tile, zero before the first launch; each launch leaves them zero
    unsigned long long* redo = nullptr;
    float* y = nullptr;                // R x n_out, the product (optional with kEpiWrite)
    long long ys = 0;
};

// Dense recompute of one output in the oracle's order (rare: only outputs that came out as +-0).
static __device__ float down_dense_one(const DownArgs& d, int r, int o) {
    float s[32];
    for (int l = 0; l < 32; ++l) {
        float a = 0.0f;
        for (int i = l; i < d.n_in; i += 32)
            a = __fmaf_rn(bf(d.actb[r * d.as + i]), bf(d.wt[(size_t) i * d.n_out + o]), a);
        s[l] = a;
    }
    float t8[8];
    for (int l = 0; l < 8; ++l) t8[l] = __fadd_rn(__fadd_rn(s[l], s[l + 16]), __fadd_rn(s[l + 8], s[l + 24]));
    float g[4];
    for (int m = 0; m < 4; ++m) g[m] = __fadd_rn(t8[m], t8[m + 4]);
    return __fadd_rn(__fadd_rn(g[0], g[2]), __fadd_rn(g[1], g[3]));
}

// grid (n_out / (8 * blockDim.x), 32); dynamic shared memory: n_in / 32 shorts for the class's row list
template <int R, int U, int EPI>
__global__ void __launch_bounds__(128) k_down(DownArgs d, EpiArgs ea) {
    extern __shared__ __align__(16) unsigned char smem[];
    uint16_t* list = reinterpret_cast<uint16_t*>(smem);
    __shared__ int count;
    __shared__ unsigned last;
    const int l = blockIdx.y;
    const int K = d.n_in / 32;
    // the class's rows with a non-zero activation in any row of the span, in increasing order (warp 0)
    if (threadIdx.x < 32) {
        int base = 0;
        for (int m0 = 0; m0 < K; m0 += 32) {
            const int m = m0 + int(threadIdx.x);
            bool nz = false;
            if (m < K) {
                if (!d.skip) nz = true;
                else
#pragma unroll
                    for (int r = 0; r < R; ++r) nz |= d.actb[r * d.as + l + 32 * m] != 0;
            }
            const unsigned bal = __ballot_sync(kFull, nz);
            if (nz) list[base + __popc(bal & ((1u << threadIdx.x) - 1u))] = uint16_t(m);
            base += __popc(bal);
        }
        if (threadIdx.x == 0) count = base;
    }
    __syncthreads();
    const int c = count;
    const int o0 = (blockIdx.x * blockDim.x + threadIdx.x) * 8;
    const bool valid = o0 < d.n_out;
    float s[R][8];
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
        for (int j = 0; j < 8; ++j) s[r][j] = 0.0f;
    if (valid) {
        int n = 0;
        for (; n + U <= c; n += U) {
            uint4 v[U];
            float xv[U][R];
#pragma unroll
            for (int u = 0; u < U; ++u) {
                const int i = l + 32 * int(list[n + u]);
                v[u] = __ldg(reinterpret_cast<const uint4*>(d.wt + (size_t) i * d.n_out + o0));
#pragma unroll
                for (int r = 0; r < R; ++r) xv[u][r] = bf(d.actb[r * d.as + i]);
            }
#pragma unroll
            for (int u = 0; u < U; ++u)
#pragma unroll
                for (int r = 0; r < R; ++r) {
                    const float x = xv[u][r];
                    s[r][0] = __fmaf_rn(x, __uint_as_float(v[u].x << 16), s[r][0]);
                    s[r][1] = __fmaf_rn(x, __uint_as_float(v[u].x & 0xFFFF0000u), s[r][1]);
                    s[r][2] = __fmaf_rn(x, __uint_as_float(v[u].y << 16), s[r][2]);
                    s[r][3] = __fmaf_rn(x, __uint_as_float(v[u].y & 0xFFFF0000u), s[r][3]);
                    s[r][4] = __fmaf_rn(x, __uint_as_float(v[u].z << 16), s[r][4]);
                    s[r][5] = __fmaf_rn(x, __uint_as_float(v[u].z & 0xFFFF0000u), s[r][5]);
                    s[r][6] = __fmaf_rn(x, __uint_as_float(v[u].w << 16), s[r][6]);
                    s[r][7] = __fmaf_rn(x, __uint_as_float(v[u].w & 0xFFFF0000u), s[r][7]);
                }
        }
        for (; n < c; ++n) {
            const int i = l + 32 * int(list[n]);
            const uint4 v = __ldg(reinterpret_cast<const uint4*>(d.wt + (size_t) i * d.n_out + o0));
#pragma unroll
            for (int r = 0; r < R; ++r) {
                const float x = bf(d.actb[r * d.as + i]);
                s[r][0] = __fmaf_rn(x, __uint_as_float(v.x << 16), s[r][0]);
                s[r][1] = __fmaf_rn(x, __uint_as_float(v.x & 0xFFFF0000u), s[r][1]);
                s[r][2] = __fmaf_rn(x, __uint_as_float(v.y << 16), s[r][2]);
                s[r][3] = __fmaf_rn(x, __uint_as_float(v.y & 0xFFFF0000u), s[r][3]);
                s[r][4] = __fmaf_rn(x, __uint_as_float(v.z << 16), s[r][4]);
                s[r][5] = __fmaf_rn(x, __uint_as_float(v.z & 0xFFFF0000u), s[r][5]);
                s[r][6] = __fmaf_rn(x, __uint_as_float(v.w << 16), s[r][6]);
                s[r][7] = __fmaf_rn(x, __uint_as_float(v.w & 0xFFFF0000u), s[r][7]);
            }
        }
#pragma unroll
        for (int r = 0; r < R; ++r)
#pragma unroll
            for (int j = 0; j < 8; ++j) d.part[((size_t) r * 32 + l) * d.n_out + o0 + j] = s[r][j];
    }
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) last = atomicAdd(&d.tickets[blockIdx.x], 1u) == 31u;
    __syncthreads();
    if (!last) return;
    __threadfence();
    if (valid) {
        for (int r = 0; r < R; ++r)
            for (int j = 0; j < 8; ++j) {
                const int o = o0 + j;
                float p[32];
#pragma unroll
                for (int q = 0; q < 32; ++q) p[q] = ((volatile const float*) d.part)[((size_t) r * 32 + q) * d.n_out + o];
                float t8[8];
#pragma unroll
                for (int q = 0; q < 8; ++q) t8[q] = __fadd_rn(__fadd_rn(p[q], p[q + 16]), __fadd_rn(p[q + 8], p[q + 24]));
                float g[4];
#pragma unroll
                for (int m = 0; m < 4; ++m) g[m] = __fadd_rn(t8[m], t8[m + 4]);
                float v = __fadd_rn(__fadd_rn(g[0], g[2]), __fadd_rn(g[1], g[3]));
                if (v == 0.0f && d.skip) {
                    v = down_dense_one(d, r, o);
                    if (d.redo) atomicAdd(d.redo, 1ull);
                }
                if constexpr (EPI == kEpiStore) d.y[r * d.ys + o] = v;
                else {
                    if (d.y) d.y[r * d.ys + o] = v;
                    epi_write(ea, r, o, v);
                }
            }
    }
    if (threadIdx.x == 0) d.tickets[blockIdx.x] = 0u;
}

#ifndef STRATA_NANO_TRUNK_BODIES_ONLY
// column-major copy of a row-major BF16 matrix (rows x cols) for the down products
__global__ void k_transpose(const uint16_t* __restrict__ w, uint16_t* __restrict__ wt, int rows, int cols) {
    __shared__ uint16_t tile[32][33];
    const int c0 = blockIdx.x * 32, r0 = blockIdx.y * 32;
    for (int k = threadIdx.y; k < 32; k += blockDim.y) {
        const int r = r0 + k, c = c0 + threadIdx.x;
        tile[k][threadIdx.x] = (r < rows && c < cols) ? w[(size_t) r * cols + c] : 0;
    }
    __syncthreads();
    for (int k = threadIdx.y; k < 32; k += blockDim.y) {
        const int c = c0 + k, r = r0 + threadIdx.x;
        if (c < cols && r < rows) wt[(size_t) c * rows + r] = tile[threadIdx.x][k];
    }
}
#endif

// ------------------------------------------------------------------------------------------------- recurrent mixer
// One block per head (24), 256 threads; the rows of the span one after another, the head's state in registers:
// warp w holds value rows j = 8w .. 8w+7, lane l the keys l, l+32, l+64, l+96 (the oracle's 32 sums of a 128-long
// F32 dot are exactly these four per lane). Channel layout of the projections (18,528 per row): q 3,072 (head h at
// 128h), k 9,216 (update u, head h at 3072 + 3072u + 128h), v 4,608 (12288 + 1536u + 64h), gate 1,536 (16896 + 64h),
// beta 72 (18432 + 24u + h), alpha 24 (18504 + h).
struct RecArgs {
    const float* proj = nullptr;   // R x 18,528
    long long ps = 18528;
    float* conv = nullptr;         // 16,896 x 3 conv history (oldest first), updated
    float* state = nullptr;        // 24 x 64 x 128, updated
    const float* conv_w = nullptr; // 16,896 x 4
    const float* dt_bias = nullptr, *ssm_a = nullptr, *ssm_norm = nullptr;
    float* y = nullptr;            // R x 1,536
    long long ys = 1536;
    NormStats st;
    // optional traces (row stride as in the oracle's nodes)
    float* dbg_conv = nullptr;     // R x 16,896
    float* dbg_silu = nullptr;     // R x 16,896
    float* dbg_attn = nullptr;     // R x 1,536: the read-out after the last update (head h, row j < 64)
    float* dbg_gated = nullptr;    // R x 1,536
    // optional per-row copies for a verify pass's rollback (plan item 19): after each row r < R - 1, the conv history
    // (16,896 x 3) and the state (24 x 64 x 128) as they stand after that row, at conv_rows + r * 50,688 and
    // state_rows + r * 196,608 (the last row's are the live conv and state)
    float* conv_rows = nullptr;
    float* state_rows = nullptr;
};
constexpr int kProj = 18528;
constexpr int kQ0 = 0, kK0 = 3072, kV0 = 12288, kG0 = 16896, kB0 = 18432, kA0 = 18504;
// The oracle's constants: 1/sqrtf(128) (SCALE after the q and k norms, and GATED_DELTA_NET's own scale), and the
// q/k norm's epsilon 1e-6/128.
__device__ __forceinline__ float rec_scale() { return __fdiv_rn(1.0f, __fsqrt_rn(128.0f)); }
__device__ __forceinline__ float rec_eps() { return __fdiv_rn(1e-6f, 128.0f); }

#ifndef STRATA_NANO_TRUNK_BODIES_ONLY
__global__ void __launch_bounds__(256) k_rec(RecArgs a, int R) {
    const int h = blockIdx.x;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    __shared__ float xs[128 + 3 * 128 + 3 * 64];   // q, k (u), v (u) of this head after conv and SiLU
    __shared__ float qn[128], kn[3][128];
    __shared__ float o[64], gt[64];
    __shared__ float gsh[1], bsh[3];
    float S[8][4];
    float* gS = a.state + (size_t) h * 64 * 128;
#pragma unroll
    for (int jj = 0; jj < 8; ++jj)
#pragma unroll
        for (int m = 0; m < 4; ++m) S[jj][m] = gS[(warp * 8 + jj) * 128 + lane + 32 * m];
    const float scale = rec_scale(), eps = rec_eps();
    for (int r = 0; r < R; ++r) {
        const float* p = a.proj + r * a.ps;
        // convolution over the last four positions, then SiLU, for the head's 704 channels
        for (int k = threadIdx.x; k < 704; k += blockDim.x) {
            int c;
            if (k < 128) c = kQ0 + h * 128 + k;
            else if (k < 512) { const int u = (k - 128) >> 7; c = kK0 + u * 3072 + h * 128 + ((k - 128) & 127); }
            else { const int u = (k - 512) >> 6; c = kV0 + u * 1536 + h * 64 + ((k - 512) & 63); }
            float* hist = a.conv + (size_t) c * 3;
            const float in0 = hist[0], in1 = hist[1], in2 = hist[2], in3 = p[c];
            const float* w = a.conv_w + (size_t) c * 4;
            float s = 0.0f;
            s = __fadd_rn(s, __fmul_rn(in0, w[0]));   // the oracle's convolution is not contracted (trunk_ref.hpp)
            s = __fadd_rn(s, __fmul_rn(in1, w[1]));
            s = __fadd_rn(s, __fmul_rn(in2, w[2]));
            s = __fadd_rn(s, __fmul_rn(in3, w[3]));
            hist[0] = in1; hist[1] = in2; hist[2] = in3;
            if (a.conv_rows && r + 1 < R) {
                float* keep = a.conv_rows + (size_t) r * (16896 * 3) + (size_t) c * 3;
                keep[0] = in1; keep[1] = in2; keep[2] = in3;
            }
            const float sv = fn_cuda::silu_poly(s);
            xs[k] = sv;
            if (a.dbg_conv) a.dbg_conv[(size_t) r * 16896 + c] = s;
            if (a.dbg_silu) a.dbg_silu[(size_t) r * 16896 + c] = sv;
        }
        if (threadIdx.x == 0) {
            gsh[0] = __fmul_rn(fn_cuda::softplus(__fadd_rn(p[kA0 + h], a.dt_bias[h])), a.ssm_a[h]);
            for (int u = 0; u < 3; ++u) bsh[u] = fn_cuda::sigmoid(p[kB0 + u * 24 + h]);
        }
        __syncthreads();
        // q and the three k: RMS norm (128 wide), then the scale, each a separate rounding
        if (warp < 4) {
            const float* v = warp == 0 ? xs : xs + 128 + (warp - 1) * 128;
            const float sc = warp_norm_scale(v, 128, eps, a.st);
            float* dst = warp == 0 ? qn : kn[warp - 1];
            for (int i = lane; i < 128; i += 32) dst[i] = __fmul_rn(__fmul_rn(v[i], sc), scale);
        }
        __syncthreads();
        const float decay = fn_cuda::exp(gsh[0]);
#pragma unroll
        for (int jj = 0; jj < 8; ++jj)
#pragma unroll
            for (int m = 0; m < 4; ++m) S[jj][m] = __fmul_rn(S[jj][m], decay);
        for (int u = 0; u < 3; ++u) {
            const float b = bsh[u];
            float kk[4];
#pragma unroll
            for (int m = 0; m < 4; ++m) kk[m] = kn[u][lane + 32 * m];
#pragma unroll
            for (int jj = 0; jj < 8; ++jj) {
                const int j = warp * 8 + jj;
                float d = 0.0f;
#pragma unroll
                for (int m = 0; m < 4; ++m) d = __fmaf_rn(S[jj][m], kk[m], d);
                d = combine_warp_f32(d);
                d = __shfl_sync(kFull, d, 0);
                const float delta = __fmul_rn(__fsub_rn(xs[512 + u * 64 + j], d), b);
#pragma unroll
                for (int m = 0; m < 4; ++m) S[jj][m] = __fmaf_rn(kk[m], delta, S[jj][m]);
            }
        }
        {
            float qq[4];
#pragma unroll
            for (int m = 0; m < 4; ++m) qq[m] = qn[lane + 32 * m];
#pragma unroll
            for (int jj = 0; jj < 8; ++jj) {
                float d = 0.0f;
#pragma unroll
                for (int m = 0; m < 4; ++m) d = __fmaf_rn(S[jj][m], qq[m], d);
                d = combine_warp_f32(d);
                if (lane == 0) o[warp * 8 + jj] = __fmul_rn(d, scale);
            }
        }
        __syncthreads();
        if (threadIdx.x < 64) {
            const int j = threadIdx.x;
            const float gv = __fmul_rn(o[j], fn_cuda::silu_poly(p[kG0 + h * 64 + j]));
            gt[j] = gv;
            if (a.dbg_attn) a.dbg_attn[(size_t) r * 1536 + h * 64 + j] = o[j];
            if (a.dbg_gated) a.dbg_gated[(size_t) r * 1536 + h * 64 + j] = gv;
        }
        __syncthreads();
        if (warp == 0) {
            const float sc = warp_norm_scale(gt, 64, 1e-5f, a.st);
            for (int j = lane; j < 64; j += 32)
                a.y[r * a.ys + h * 64 + j] = __fmul_rn(__fmul_rn(gt[j], sc), a.ssm_norm[h * 64 + j]);
        }
        if (a.state_rows && r + 1 < R) {
            float* keep = a.state_rows + (size_t) r * (24 * 64 * 128) + (size_t) h * 64 * 128;
#pragma unroll
            for (int jj = 0; jj < 8; ++jj)
#pragma unroll
                for (int m = 0; m < 4; ++m) keep[(warp * 8 + jj) * 128 + lane + 32 * m] = S[jj][m];
        }
        __syncthreads();
    }
#pragma unroll
    for (int jj = 0; jj < 8; ++jj)
#pragma unroll
        for (int m = 0; m < 4; ++m) gS[(warp * 8 + jj) * 128 + lane + 32 * m] = S[jj][m];
}
#endif

}  // namespace strata::nano::kern
