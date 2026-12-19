// Wide card kernels of the prompt paths (prompt_dev.hpp). Compiled with -fmad=false and without fast math: every
// fused multiply-add is written out, every other operation is a separate rounding.
//
// The trunk's device routines (norms, epilogues, BF16 rounding) are taken from trunk_kernels.cuh itself, included in
// an unnamed namespace so that its kernels stay local to this file (trunk_card.cu owns their linked copies). The
// attention mixer's layer normalisation is attn.cu's, copied below with its bounded double sums; T4 and T2 of the
// prompt paths compare the results with the token step and the oracle.
#include "prompt_dev.hpp"

#include "fn_cuda.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace {
namespace tk {   // the trunk's routines, local to this file
namespace strata::nano {
namespace fn_cuda = ::strata::nano::fn_cuda;
}
#include "trunk_kernels.cuh"
}  // namespace tk
namespace ek {   // step 5's expert kernels (join_dev.cu owns the linked copies), local to this file
namespace strata::nano {
namespace fn_cuda = ::strata::nano::fn_cuda;
}
#include "experts_cuda.cuh"
}  // namespace ek
}  // namespace

namespace strata::nano::prompt::dev {
namespace {

namespace K = tk::strata::nano::kern;   // this file's copy of trunk_kernels.cuh

void check(cudaError_t e, const char* what) {
    if (e != cudaSuccess) throw std::runtime_error(std::string("prompt kernels: ") + what + ": " + cudaGetErrorString(e));
}
void launched(const char* what) { check(cudaGetLastError(), what); }

constexpr unsigned kFull = 0xffffffffu;
constexpr int kW = 3072;

__device__ __forceinline__ uint16_t f16_rn(float f) { return __half_as_ushort(__float2half_rn(f)); }

// ------------------------------------------------------------------------------------------------- wide product
// CTA: 256 threads, a tile of 32 rows x 16 outputs; warp w the 8 x 8 sub-tile (rows 8 (w & 3), outputs 8 (w >> 2));
// lane j the partial sums of positions j, j + 32, j + 64, ... of its 64 (row, output) pairs. K runs in chunks of 128
// positions (4 per lane), staged in shared memory as 4 BF16 values per (row, lane) in position order.
constexpr int kBM = 32, kBN = 16, kKC = 128;

struct WideArgs {
    const uint16_t* x;
    long long ldx;
    int R, K, N;
    Seg segs[6];
    int seg0[7];
    int nseg;
    const uint16_t* wt;
    EpiTargets t;
};

__device__ __forceinline__ void scatter8(uint16_t* base, int row, int k_in_chunk, uint4 v) {
    const int c = k_in_chunk >> 5, j0 = k_in_chunk & 31;
    const uint32_t w[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
    for (int e = 0; e < 8; ++e) {
        const uint16_t h = uint16_t(e & 1 ? w[e >> 1] >> 16 : w[e >> 1] & 0xffffu);
        base[((row * 32 + j0 + e) << 2) + c] = h;
    }
}

template <int EPI>
__device__ __forceinline__ void epilogue(const WideArgs& a, int m, int n, float v) {
    const EpiTargets& t = a.t;
    if constexpr (EPI == int(Epi::Store)) {
        int k = 0;
        while (k + 1 < a.nseg && n >= a.seg0[k + 1]) ++k;
        a.segs[k].y[(long long) m * a.segs[k].ys + (n - a.seg0[k])] = v;
    } else if constexpr (EPI == int(Epi::Relu2)) {
        const float r = K::relu2(v);
        if (t.act) t.act[(long long) m * t.as + n] = r;
        t.actb[(long long) m * t.as + n] = K::to_bf16(r);
    } else if constexpr (EPI == int(Epi::Write)) {
        K::EpiArgs e;
        e.add = t.add;
        e.adds = t.adds;
        e.s_in = t.s_in;
        e.mix = t.mix;
        e.write_w = t.write_w;
        e.s_out = t.s_out;
        e.dbg_f = t.f_out;
        K::epi_write(e, m, n, v);
    } else {
        if (n < 4096) t.q[(long long) m * 4096 + n] = v;
        else if (n < 4352) t.hk[(long long) (t.pos0 + m) * 256 + (n - 4096)] = f16_rn(v);
        else if (n < 4608) t.hv[(long long) (t.pos0 + m) * 256 + (n - 4352)] = f16_rn(v);
        else t.ikraw[(long long) m * 128 + (n - 4608)] = v;
    }
}

template <int EPI, bool CM>
__global__ void __launch_bounds__(256) k_wide(WideArgs a) {
    __shared__ __align__(16) uint2 xs[2][kBM][32];
    __shared__ __align__(16) uint2 ws[2][kBN][32];
    __shared__ const uint16_t* wrow[kBN];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int wr = warp & 3, wc = warp >> 2;
    const int m0 = blockIdx.y * kBM, n0 = blockIdx.x * kBN;
    if (!CM && tid < kBN) {
        const int n = n0 + tid;
        const uint16_t* p = nullptr;
        if (n < a.N) {
            int k = 0;
            while (k + 1 < a.nseg && n >= a.seg0[k + 1]) ++k;
            p = a.segs[k].w + (size_t) (n - a.seg0[k]) * a.K;
        }
        wrow[tid] = p;
    }
    __syncthreads();
    const uint4 zero = make_uint4(0, 0, 0, 0);
    uint4 xv[2], wv;
    auto load = [&](int k0) {
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int v = tid + 256 * i, r = v >> 4, kk = (v & 15) * 8;
            const int m = m0 + r;
            xv[i] = m < a.R ? __ldg(reinterpret_cast<const uint4*>(a.x + (size_t) m * a.ldx + k0 + kk)) : zero;
        }
        if constexpr (CM) {
            const int k = tid >> 1, nn = (tid & 1) * 8;
            const int n = n0 + nn;
            wv = n < a.N ? __ldg(reinterpret_cast<const uint4*>(a.wt + (size_t) (k0 + k) * a.N + n)) : zero;
        } else {
            const int o = tid >> 4, kk = (tid & 15) * 8;
            const uint16_t* p = wrow[o];
            wv = p ? __ldg(reinterpret_cast<const uint4*>(p + k0 + kk)) : zero;
        }
    };
    auto store = [&](int buf) {
        uint16_t* xb = reinterpret_cast<uint16_t*>(&xs[buf][0][0]);
        uint16_t* wb = reinterpret_cast<uint16_t*>(&ws[buf][0][0]);
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int v = tid + 256 * i;
            scatter8(xb, v >> 4, (v & 15) * 8, xv[i]);
        }
        if constexpr (CM) {
            const int k = tid >> 1, nn = (tid & 1) * 8;
            const int c = k >> 5, j = k & 31;
            const uint32_t w[4] = {wv.x, wv.y, wv.z, wv.w};
#pragma unroll
            for (int e = 0; e < 8; ++e) wb[(((nn + e) * 32 + j) << 2) + c] = uint16_t(e & 1 ? w[e >> 1] >> 16 : w[e >> 1] & 0xffffu);
        } else {
            scatter8(wb, tid >> 4, (tid & 15) * 8, wv);
        }
    };
    float acc[8][8];
#pragma unroll
    for (int r = 0; r < 8; ++r)
#pragma unroll
        for (int o = 0; o < 8; ++o) acc[r][o] = 0.0f;
    const int nch = a.K / kKC;
    load(0);
    store(0);
    __syncthreads();
    for (int ch = 0; ch < nch; ++ch) {
        const int buf = ch & 1;
        if (ch + 1 < nch) load((ch + 1) * kKC);
        uint2 xw[8], ww[8];
#pragma unroll
        for (int r = 0; r < 8; ++r) xw[r] = xs[buf][wr * 8 + r][lane];
#pragma unroll
        for (int o = 0; o < 8; ++o) ww[o] = ws[buf][wc * 8 + o][lane];
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            float xf[8], wf[8];
#pragma unroll
            for (int r = 0; r < 8; ++r) {
                const uint32_t u = c < 2 ? xw[r].x : xw[r].y;
                xf[r] = __uint_as_float(c & 1 ? (u & 0xffff0000u) : (u << 16));
            }
#pragma unroll
            for (int o = 0; o < 8; ++o) {
                const uint32_t u = c < 2 ? ww[o].x : ww[o].y;
                wf[o] = __uint_as_float(c & 1 ? (u & 0xffff0000u) : (u << 16));
            }
#pragma unroll
            for (int r = 0; r < 8; ++r)
#pragma unroll
                for (int o = 0; o < 8; ++o) acc[r][o] = __fmaf_rn(xf[r], wf[o], acc[r][o]);
        }
        if (ch + 1 < nch) store(buf ^ 1);
        __syncthreads();
    }
    // the oracle's combination 16, 8, 4, 2, 1 (as a butterfly: lane l and lane l ^ off add the same two values, and an
    // addition does not depend on the order of its operands, so every lane ends with the tree's result)
#pragma unroll
    for (int r = 0; r < 8; ++r)
#pragma unroll
        for (int o = 0; o < 8; ++o) {
            float v = acc[r][o];
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) v = __fadd_rn(v, __shfl_xor_sync(kFull, v, off));
            acc[r][o] = v;
        }
#pragma unroll
    for (int q = 0; q < 64; ++q) {
        if ((q & 31) != lane) continue;
        const int m = m0 + wr * 8 + (q >> 3), n = n0 + wc * 8 + (q & 7);
        if (m < a.R && n < a.N) epilogue<EPI>(a, m, n, acc[q >> 3][q & 7]);
    }
}

template <int EPI>
void launch_wide(const WideArgs& a) {
    const dim3 grid((a.N + kBN - 1) / kBN, (a.R + kBM - 1) / kBM);
    if (grid.y > 65535) throw std::runtime_error("prompt kernels: too many rows for one wide product");
    if (a.wt) k_wide<EPI, true><<<grid, 256>>>(a);
    else k_wide<EPI, false><<<grid, 256>>>(a);
    launched("wide product");
}

// ------------------------------------------------------------------------------------------------- prologues
__global__ void k_embed_rows(const uint16_t* __restrict__ e, int R, float* __restrict__ s) {
    const long long n = (long long) R * kW;
    for (long long k = blockIdx.x * (long long) blockDim.x + threadIdx.x; k < n; k += (long long) gridDim.x * blockDim.x) {
        const float v = __uint_as_float(uint32_t(e[k]) << 16);
        const long long r = k / kW, j = k % kW;
        float* d = s + r * 3 * kW + j * 3;
        d[0] = v;
        d[1] = v;
        d[2] = v;
    }
}

// kern::prologue for one row per block: the stream read (PRO 1) or the given row (PRO 2), the RMS norm, the BF16 row
template <int PRO>
__global__ void __launch_bounds__(256) k_pro(const float* __restrict__ in, long long xs, int n_in, const float* read_w,
                                             const float* norm_w, float eps, uint16_t* __restrict__ xb,
                                             float* __restrict__ x_f32, unsigned long long* redo) {
    extern __shared__ float tmp[];
    __shared__ double red[33];
    const int r = blockIdx.x;
    if constexpr (PRO == K::kProStream) {
        const float* s = in + (long long) r * 3 * n_in;
        const float w0 = read_w[0], w1 = read_w[1], w2 = read_w[2];
        for (int j = threadIdx.x; j < n_in; j += blockDim.x) {
            float a = 0.0f;
            a = __fmaf_rn(w0, s[j * 3], a);
            a = __fmaf_rn(w1, s[j * 3 + 1], a);
            a = __fmaf_rn(w2, s[j * 3 + 2], a);
            tmp[j] = a;
        }
    } else {
        for (int i = threadIdx.x; i < n_in; i += blockDim.x) tmp[i] = in[r * xs + i];
    }
    __syncthreads();
    K::NormStats st;
    st.seq = redo;
    const float scale = K::block_norm_scale(tmp, n_in, eps, red, st);
    for (int j = threadIdx.x; j < n_in; j += blockDim.x) {
        const float xv = __fmul_rn(__fmul_rn(tmp[j], scale), norm_w[j]);
        xb[(long long) r * n_in + j] = K::to_bf16(xv);
        if (x_f32) x_f32[(long long) r * n_in + j] = xv;
    }
}

__global__ void k_round(const float* __restrict__ x, long long xs, int R, int n_in, uint16_t* __restrict__ xb) {
    const long long n = (long long) R * n_in;
    for (long long k = blockIdx.x * (long long) blockDim.x + threadIdx.x; k < n; k += (long long) gridDim.x * blockDim.x)
        xb[k] = K::to_bf16(x[(k / n_in) * xs + k % n_in]);
}

int grid_for(long long n) { return int(std::min<long long>((n + 255) / 256, 65535)); }

// ------------------------------------------------------------------------------------------------- attention input
// attn.cu's layer normalisation (ggml NORM, then MUL and ADD) with its bounded double sums, unchanged.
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
__device__ __forceinline__ float ln_mean_of(double s, int n) { return __fdiv_rn(__double2float_rn(s), float(n)); }
__device__ __forceinline__ float ln_var_of(double s, int n) { return __double2float_rn(__ddiv_rn(s, double(n))); }
template <bool Mean>
__device__ __forceinline__ float bounded(double t, double a, int n, bool& ok) {
    const double B = __dmul_ru(__dmul_ru(4.0 * double(n), 0x1p-53), __dmul_ru(a, 1.0 + 0x1p-30));
    const double lo = __dsub_rd(t, B), hi = __dadd_ru(t, B);
    const float flo = Mean ? ln_mean_of(lo, n) : ln_var_of(lo, n);
    const float fhi = Mean ? ln_mean_of(hi, n) : ln_var_of(hi, n);
    ok = __float_as_uint(flo) == __float_as_uint(fhi);
    return flo;
}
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
    if (!ok) {
        if (t == 0) {
            double q = 0.0;
            for (int i = 0; i < n; ++i) q = __dadd_rn(q, double(x[i]));
            *one = ln_mean_of(q, n);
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
            *one = ln_var_of(q, n);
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
// ggml_vec_dot_f32's combination: 16, 8, 4, then 1, 2 (result in lane 0)
__device__ __forceinline__ float reduce_f32(float v) {
    v = __fadd_rn(v, __shfl_down_sync(kFull, v, 16));
    v = __fadd_rn(v, __shfl_down_sync(kFull, v, 8));
    v = __fadd_rn(v, __shfl_down_sync(kFull, v, 4));
    v = __fadd_rn(v, __shfl_down_sync(kFull, v, 1));
    return __fadd_rn(v, __shfl_down_sync(kFull, v, 2));
}

// One row per block (256 threads): the index key's layer norm (ikraw -> ikn, F16 into the history), the index query's
// layer norm of the F32 input (-> BF16 iqb), and the four F32 head weights (warps 0-3).
__global__ void __launch_bounds__(256) k_attn_rows(AttnInArgs a, const float* __restrict__ x, int pos0,
                                                   uint16_t* __restrict__ iqb) {
    __shared__ float gv[kW / 8];
    __shared__ double red[32];
    __shared__ float one;
    __shared__ float ik[128];
    const int r = blockIdx.x, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const float* xr = x + (long long) r * kW;
    if (threadIdx.x < 128) ik[threadIdx.x] = a.ikraw[r * 128 + threadIdx.x];
    __syncthreads();
    float* ikn = a.ikn + r * 128;
    uint16_t* dst = a.hik + (long long) (pos0 + r) * 128;
    block_layer_norm(ik, 128, a.ik_eps, a.ikn_w, a.ikn_b, gv, red, &one, [&](int i, float z) {
        ikn[i] = z;
        dst[i] = f16_rn(z);
    });
    uint16_t* qb = iqb + (long long) r * kW;
    block_layer_norm(xr, kW, a.iq_eps, a.iqn_w, a.iqn_b, gv, red, &one, [&](int i, float z) { qb[i] = K::to_bf16(z); });
    if (warp < 4) {
        const float* wr = a.wproj + (long long) warp * kW;
        float acc = 0.0f;
        for (int i = lane; i < kW; i += 32) acc = __fmaf_rn(xr[i], wr[i], acc);
        acc = reduce_f32(acc);
        if (lane == 0) {
            a.hw_raw[r * 4 + warp] = acc;
            a.hw[r * 4 + warp] = __fmul_rn(acc, a.proj_scale);
        }
    }
}

WideArgs make_args(const uint16_t* x, long long ldx, int R, int Kd, const Seg* segs, int nseg, const uint16_t* wt, int N,
                   const EpiTargets& t) {
    if (Kd % kKC) throw std::runtime_error("prompt kernels: product width not a multiple of 128");
    if (N % 8) throw std::runtime_error("prompt kernels: output count not a multiple of 8");
    if (ldx % 8) throw std::runtime_error("prompt kernels: input row stride not a multiple of 8");
    WideArgs a{};
    a.x = x;
    a.ldx = ldx;
    a.R = R;
    a.K = Kd;
    a.N = N;
    a.wt = wt;
    a.t = t;
    if (!wt) {
        if (nseg < 1 || nseg > 6) throw std::runtime_error("prompt kernels: 1 to 6 segments");
        int s0 = 0;
        for (int k = 0; k < nseg; ++k) {
            a.segs[k] = segs[k];
            a.seg0[k] = s0;
            s0 += segs[k].rows;
        }
        a.seg0[nseg] = s0;
        a.nseg = nseg;
        if (s0 != N) throw std::runtime_error("prompt kernels: segment rows do not add up to N");
    } else {
        a.nseg = nseg;
        if (nseg == 1) {
            a.segs[0] = segs[0];
            a.seg0[0] = 0;
            a.seg0[1] = N;
        }
    }
    return a;
}


// ------------------------------------------------------------------------------------------------- tensor-core experts
// The same block-sum arithmetic as step 5's k_up / k_down, with each block's exact integer sum taken from the int8
// tensor-core product m16n8k32 (one 32-wide block of K is one MMA, its int32 result is the block's isum, exact) instead
// of dp4a; the float steps are unchanged: sum = fma(float(isum_b), e8m0_half(e_b) * d_b, sum), blocks in order, then
// (up) the activation and its Q8_0 coding per 32 hidden units. Pairs are grouped by expert (chunks of at most 64 pairs
// of one expert), so the expert's rows are read once per chunk instead of once per pair. Warp w of a CTA computes pairs
// 16w .. 16w+15 of the chunk against 32 outputs (four 8-wide MMA tiles).
namespace X = ek::strata::nano::xp::cuda;

__device__ __forceinline__ void mma_s8(int (&d)[4], const int (&a)[4], int b0, int b1) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};"
                 : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(0));
}
__device__ __forceinline__ uint32_t ld4(const uint8_t* p) {
    return uint32_t(p[0]) | (uint32_t(p[1]) << 8) | (uint32_t(p[2]) << 16) | (uint32_t(p[3]) << 24);
}
// the four int8 codes k .. k+3 of Q8_0 block b (34 bytes: F16 scale, 32 codes) of one input row
__device__ __forceinline__ int a_word(const uint8_t* row, int b, int k) { return int(ld4(row + b * X::kQ8Bytes + 2 + k)); }
__device__ __forceinline__ float a_scale(const uint8_t* row, int b) {
    return X::f16_bits_to_f32(uint16_t(row[b * X::kQ8Bytes] | (row[b * X::kQ8Bytes + 1] << 8)));
}

struct TcArgs {
    const uint8_t* full;      // the arena: slot s at full + s * kExpertBytes (up, then down)
    const int32_t* plist;     // pairs (row * 10 + rank), grouped by expert
    const int4* chunks;       // {slot, first index into plist, pairs (<= 64), 0}
    const uint8_t* in;        // up: rows x 816 coded latent; down: pairs x 4,352 coded hidden
    uint8_t* hid;             // up's output
    float* out;               // down's output, pairs x 768
};

// grid (128 hidden blocks, chunks), 128 threads
__global__ void __launch_bounds__(128) k_up_tc(TcArgs a) {
    const int4 ch = a.chunks[blockIdx.y];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
    const int first = warp * 16;
    if (first >= ch.z) return;
    const uint8_t* W = a.full + (unsigned long long) ch.x * X::kExpertBytes;
    const int o0 = blockIdx.x * 32;
    const int i0 = first + g, i1 = first + g + 8;
    const bool v0 = i0 < ch.z, v1 = i1 < ch.z;
    const int p0 = v0 ? a.plist[ch.y + i0] : 0, p1 = v1 ? a.plist[ch.y + i1] : 0;
    const uint8_t* r0 = a.in + (size_t) (p0 / X::kUsed) * X::kInBlocks * X::kQ8Bytes;
    const uint8_t* r1 = a.in + (size_t) (p1 / X::kUsed) * X::kInBlocks * X::kQ8Bytes;
    float acc[4][4];
#pragma unroll
    for (int n = 0; n < 4; ++n)
#pragma unroll
        for (int e = 0; e < 4; ++e) acc[n][e] = 0.f;
    for (int b = 0; b < X::kInBlocks; ++b) {
        const int af[4] = {v0 ? a_word(r0, b, t * 4) : 0, v1 ? a_word(r1, b, t * 4) : 0, v0 ? a_word(r0, b, 16 + t * 4) : 0,
                           v1 ? a_word(r1, b, 16 + t * 4) : 0};
        const float d0 = v0 ? a_scale(r0, b) : 0.f, d1 = v1 ? a_scale(r1, b) : 0.f;
#pragma unroll
        for (int n = 0; n < 4; ++n) {
            const uint8_t* blk = W + (size_t) (o0 + n * 8 + g) * X::kUpRowBytes + b * X::kMxBlock;   // B column g
            const uint32_t q = ld4(blk + 1 + t * 4);
            int c[4];
            mma_s8(c, af, int(X::mx_lut4(q & 0x0F0F0F0Fu)), int(X::mx_lut4((q >> 4) & 0x0F0F0F0Fu)));
            // c[0], c[1]: pair g, outputs 2t, 2t + 1 of the tile; c[2], c[3]: pair g + 8
#pragma unroll
            for (int e = 0; e < 2; ++e) {
                const uint8_t* wb = W + (size_t) (o0 + n * 8 + 2 * t + e) * X::kUpRowBytes + b * X::kMxBlock;
                const float ws = X::e8m0_half(wb[0]);
                acc[n][e] = __fmaf_rn(__int2float_rn(c[e]), __fmul_rn(ws, d0), acc[n][e]);
                acc[n][2 + e] = __fmaf_rn(__int2float_rn(c[2 + e]), __fmul_rn(ws, d1), acc[n][2 + e]);
            }
        }
    }
    __shared__ float y[4][16][33];
#pragma unroll
    for (int n = 0; n < 4; ++n)
#pragma unroll
        for (int e = 0; e < 2; ++e) {
            y[warp][g][n * 8 + 2 * t + e] = acc[n][e];
            y[warp][g + 8][n * 8 + 2 * t + e] = acc[n][2 + e];
        }
    __syncwarp();
    for (int i = 0; i < 16 && first + i < ch.z; ++i) {
        const int p = a.plist[ch.y + first + i];
        const float v = y[warp][i][lane];
        const float act = v > 0.f ? ::strata::nano::fn_cuda::relu2(v) : 0.f;
        X::code_block_warp(act, a.hid + (size_t) p * X::kHidBlocks * X::kQ8Bytes + (size_t) blockIdx.x * X::kQ8Bytes, lane);
    }
}

// grid (24 output tiles of 32, chunks), 128 threads
__global__ void __launch_bounds__(128) k_down_tc(TcArgs a) {
    const int4 ch = a.chunks[blockIdx.y];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
    const int first = warp * 16;
    if (first >= ch.z) return;
    const uint8_t* W = a.full + (unsigned long long) ch.x * X::kExpertBytes + X::kMatrixBytes;
    const int o0 = blockIdx.x * 32;
    const int i0 = first + g, i1 = first + g + 8;
    const bool v0 = i0 < ch.z, v1 = i1 < ch.z;
    const int p0 = v0 ? a.plist[ch.y + i0] : 0, p1 = v1 ? a.plist[ch.y + i1] : 0;
    const uint8_t* r0 = a.in + (size_t) p0 * X::kHidBlocks * X::kQ8Bytes;
    const uint8_t* r1 = a.in + (size_t) p1 * X::kHidBlocks * X::kQ8Bytes;
    float acc[4][4];
#pragma unroll
    for (int n = 0; n < 4; ++n)
#pragma unroll
        for (int e = 0; e < 4; ++e) acc[n][e] = 0.f;
    for (int b = 0; b < X::kHidBlocks; ++b) {
        const int af[4] = {v0 ? a_word(r0, b, t * 4) : 0, v1 ? a_word(r1, b, t * 4) : 0, v0 ? a_word(r0, b, 16 + t * 4) : 0,
                           v1 ? a_word(r1, b, 16 + t * 4) : 0};
        const float d0 = v0 ? a_scale(r0, b) : 0.f, d1 = v1 ? a_scale(r1, b) : 0.f;
#pragma unroll
        for (int n = 0; n < 4; ++n) {
            const uint8_t* blk = W + (size_t) (o0 + n * 8 + g) * X::kDownRowBytes + b * X::kMxBlock;
            const uint32_t q = ld4(blk + 1 + t * 4);
            int c[4];
            mma_s8(c, af, int(X::mx_lut4(q & 0x0F0F0F0Fu)), int(X::mx_lut4((q >> 4) & 0x0F0F0F0Fu)));
#pragma unroll
            for (int e = 0; e < 2; ++e) {
                const uint8_t* wb = W + (size_t) (o0 + n * 8 + 2 * t + e) * X::kDownRowBytes + b * X::kMxBlock;
                const float ws = X::e8m0_half(wb[0]);
                acc[n][e] = __fmaf_rn(__int2float_rn(c[e]), __fmul_rn(ws, d0), acc[n][e]);
                acc[n][2 + e] = __fmaf_rn(__int2float_rn(c[2 + e]), __fmul_rn(ws, d1), acc[n][2 + e]);
            }
        }
    }
#pragma unroll
    for (int n = 0; n < 4; ++n)
#pragma unroll
        for (int e = 0; e < 2; ++e) {
            const int o = o0 + n * 8 + 2 * t + e;
            if (v0) a.out[(size_t) p0 * X::kIn + o] = acc[n][e];
            if (v1) a.out[(size_t) p1 * X::kIn + o] = acc[n][2 + e];
        }
}
}  // namespace

int wide(const uint16_t* x, long long ldx, int R, int Kd, const Seg* segs, int nseg, const uint16_t* wt, int N, Epi epi,
          const EpiTargets& t) {
    if (R < 1) return 0;
    const WideArgs a = make_args(x, ldx, R, Kd, segs, nseg, wt, N, t);
    switch (epi) {
        case Epi::Store: launch_wide<int(Epi::Store)>(a); break;
        case Epi::Relu2: launch_wide<int(Epi::Relu2)>(a); break;
        case Epi::Write:
            if (N != kW) throw std::runtime_error("prompt kernels: a stream write has 3072 outputs");
            launch_wide<int(Epi::Write)>(a);
            break;
        case Epi::AttnIn: launch_wide<int(Epi::AttnIn)>(a); break;
    }
    return 1;
}

int experts(const uint8_t* full, const uint16_t* home, const int32_t* picks, const uint8_t* codes, int R, uint8_t* hid,
             float* out) {
    namespace X = ek::strata::nano::xp::cuda;
    if (R < 1) return 0;
    if (R * X::kUsed > 65535) throw std::runtime_error("prompt kernels: too many rows for one expert launch");
    const X::Bank bank{full, nullptr, 0};
    X::k_up<<<dim3(X::kHid / 32, R * X::kUsed), 256>>>(bank, home, picks, codes, hid, nullptr, nullptr);
    launched("expert up products");
    X::k_down<<<dim3(X::kIn / 8, R * X::kUsed), 256>>>(bank, home, picks, hid, out);
    launched("expert down products");
    return 2;
}

int experts_tc(const uint8_t* full, const int32_t* plist, const int* chunks, int nchunks, const uint8_t* codes,
               uint8_t* hid, float* out) {
    if (nchunks < 1) return 0;
    if (nchunks > 65535) throw std::runtime_error("prompt kernels: too many expert chunks for one launch");
    const TcArgs a{full, plist, reinterpret_cast<const int4*>(chunks), codes, hid, out};
    k_up_tc<<<dim3(X::kHid / 32, nchunks), 128>>>(a);
    launched("tensor-core expert up products");
    TcArgs d = a;
    d.in = hid;
    k_down_tc<<<dim3(X::kIn / 32, nchunks), 128>>>(d);
    launched("tensor-core expert down products");
    return 2;
}

int embed_rows(const uint16_t* emb, int R, float* streams) {
    k_embed_rows<<<grid_for((long long) R * kW), 256>>>(emb, R, streams);
    launched("embedding rows");
    return 1;
}

int pro_stream(const float* streams, int R, const float* read_w, const float* norm_w, float eps, uint16_t* xb, float* x_f32,
                unsigned long long* redo) {
    if (R < 1) return 0;
    k_pro<K::kProStream><<<R, 256, kW * sizeof(float)>>>(streams, 0, kW, read_w, norm_w, eps, xb, x_f32, redo);
    launched("stream prologue");
    return 1;
}

int pro_norm(const float* x, long long xs, int R, int n_in, const float* norm_w, float eps, uint16_t* xb,
              unsigned long long* redo) {
    if (R < 1) return 0;
    if (n_in > 12288) throw std::runtime_error("prompt kernels: norm row too wide");
    k_pro<K::kProNorm><<<R, 256, size_t(n_in) * sizeof(float)>>>(x, xs, n_in, nullptr, norm_w, eps, xb, nullptr, redo);
    launched("norm prologue");
    return 1;
}

int pro_vec(const float* x, long long xs, int R, int n_in, uint16_t* xb) {
    if (R < 1) return 0;
    k_round<<<grid_for((long long) R * n_in), 256>>>(x, xs, R, n_in, xb);
    launched("rounding");
    return 1;
}

int attn_in(const AttnInArgs& a, const float* x, int R, int pos0, uint16_t* xb, uint16_t* iqb) {
    if (R < 1) return 0;
    int n = pro_vec(x, kW, R, kW, xb);
    const Seg segs[4] = {{a.wq, nullptr, 0, 4096}, {a.wk, nullptr, 0, 256}, {a.wv, nullptr, 0, 256}, {a.wik, nullptr, 0, 128}};
    EpiTargets t;
    t.q = a.q;
    t.hk = a.hk;
    t.hv = a.hv;
    t.ikraw = a.ikraw;
    t.pos0 = pos0;
    n += wide(xb, kW, R, kW, segs, 4, nullptr, 4736, Epi::AttnIn, t);
    k_attn_rows<<<R, 256>>>(a, x, pos0, iqb);
    launched("attention rows");
    ++n;
    const Seg qs{a.wiqb, a.iq, 512, 512};
    return n + wide(iqb, kW, R, kW, &qs, 1, nullptr, 512, Epi::Store, EpiTargets{});
}

int attn_out(const uint16_t* wo, const float* att, int R, uint16_t* xb, float* y) {
    if (R < 1) return 0;
    const int n = pro_vec(att, 4096, R, 4096, xb);
    const Seg s{wo, y, kW, kW};
    return n + wide(xb, 4096, R, 4096, &s, 1, nullptr, kW, Epi::Store, EpiTargets{});
}

}  // namespace strata::nano::prompt::dev
