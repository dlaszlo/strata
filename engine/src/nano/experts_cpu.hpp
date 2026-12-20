// Routed experts of Mistral 5 Nano on the CPU: the block-sum kernels of plan R4 step 5 (items 2, 3, 4, 17) and the
// host executor. The arithmetic is experts.hpp's specification, bit for bit; the forms come from the step-0 bench
// (engine/bench/nano/nano_cpu_experts.hpp on branch nano-step0). The plain T2 control replaces both products
// with Strata's AVX2 dot and uses the same activation, coding, grouping and rank layout.
//
//   up      dense block-sum, 8 rows per pass, up to three inputs sharing one read of the weights (rows of a span
//           that picked the same expert)
//   act     relu(16 tanh(x / 16))^2; tanhf only for inputs above zero (the result is +0 for every other input)
//   code    the reference's AVX2 quantize_row_q8_0, plus a bit mask of the non-zero codes of each block
//   down    column-major copy of the down matrix (one 384-byte column of codes per hidden unit, the scales apart):
//           only the columns whose code is non-zero are read (zero skipping, exact by plan 4.4: a skipped group
//           adds an integer zero, and no sum is ever minus zero); the float steps keep their block order
//
// Integer sums are exact in any instruction: the signed form (two sign operations, maddubs, madd: the reference's
// own helper) or AVX-VNNI dpbusd. The non-negative activation codes go to dpbusd as unsigned bytes directly; the one
// exception is the -128 of a block whose maximum is below about 3.7e-37 (experts.hpp), whose scale is 0, so the
// block's float step returns its sum unchanged whatever the integer is.
//
// One parameter per choice (Options): integer form, activation form, down form, worker count and chunk sizes. The
// row-major down forms are test arms (and the fallback when no column-major copy exists).
//
// Build without fast-math, with -ffp-contract=off; every fused multiply-add is written out.
#pragma once

#include "experts.hpp"
#include "strata/quant/dot.hpp"

#include <immintrin.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <map>
#include <memory>
#include <stdexcept>
#include <thread>
#include <vector>

#if !defined(__AVX2__) || !defined(__FMA__) || !defined(__F16C__)
#error "experts_cpu.hpp needs AVX2, FMA and F16C"
#endif
#if defined(__FAST_MATH__)
#error "experts_cpu.hpp: exact kernels, build without -ffast-math"
#endif

namespace strata::nano::xp::cpu {

enum class Int : uint8_t { Signed, Vnni };      // integer sums: the reference's sign helper, or AVX-VNNI dpbusd
enum class Act : uint8_t { Skip, Full };        // tanhf only for inputs > 0 (production); for every input (test arm)
enum class Down : uint8_t { Cm, RmSkip, RmDense };  // column-major sparse (production); row-major, block skip; dense

#if defined(__AVXVNNI__)
constexpr bool kHaveVnni = true;
#else
constexpr bool kHaveVnni = false;  // Int::Vnni then runs the signed helper
#endif

struct Options {
    Int ints = kHaveVnni ? Int::Vnni : Int::Signed;
    Act act = Act::Skip;
    Down down = Down::Cm;
    int up_chunk = 512;     // up rows per job (a multiple of 32)
    int down_tiles = 4;     // 32-row tiles of the down product per job
    quant::DotFn plain_dot = nullptr;  // null means block-sum, including Down::RmDense

    bool fast_plain = false;  // alternate single-input implementation, same AVX2 reduction order

    // Resolve once on the caller, outside the worker pool. T2 uses Placement::all_host and the original
    // row-major banks. A mixed placement only changes the host products, never the card arithmetic.
    static Options plain_avx2() {
        const auto* kernel = quant::dot_kernel(quant::Type::MXFP4, quant::Arith::Avx2, quant::Isa::Avx2);
        if (!kernel || !kernel->fn || kernel->isa != quant::Isa::Avx2 || kernel->act != quant::Type::Q8_0)
            throw std::runtime_error("CpuExperts: plain MXFP4 x Q8_0 AVX2 dot unavailable");
        Options opt;
        opt.down = Down::RmDense;
        opt.plain_dot = kernel->fn;
        return opt;
    }
};

// ---------------------------------------------------------------- column-major down matrix
// Column i (hidden unit, 0..4095), 32-row tile t (0..23): 16 bytes at i*384 + t*16; byte j holds row 32t+j (low
// nibble) and 32t+16+j (high nibble). Scales: at kCmColsBytes + b*768 + t*32 + p, the E8M0 byte of row
// 32t + cm_slot_row(p) for block b, in the order the column kernel's accumulators hold the rows. Same size as the
// row-major matrix.
constexpr int kTile = 32;
constexpr int kTiles = kIn / kTile;                                   // 24
constexpr size_t kCmColBytes = size_t(kIn) / 2;                       // 384
constexpr size_t kCmColsBytes = size_t(kHid) * kCmColBytes;           // 1,572,864
static_assert(kCmColsBytes + size_t(kHidBlocks) * kIn == kMatrixBytes, "the column-major copy keeps the size");

constexpr int cm_slot_row(int p) { return (p % 8) < 4 ? 4 * (p / 8) + (p % 8) : 16 + 4 * (p / 8) + (p % 8) - 4; }
constexpr int cm_row_slot(int rr) { return rr < 16 ? 8 * (rr / 4) + rr % 4 : 8 * ((rr - 16) / 4) + 4 + (rr - 16) % 4; }

// Builds the column-major copy of one row-major down matrix (768 rows x 128 blocks).
inline void cm_from_rm(const uint8_t* rm, uint8_t* cm) {
    std::memset(cm, 0, kCmColsBytes);
    for (int r = 0; r < kIn; ++r) {
        const int t = r / kTile, rr = r % kTile;
        for (int b = 0; b < kHidBlocks; ++b) {
            const uint8_t* blk = rm + size_t(r) * kDownRowBytes + size_t(b) * kMxBlock;
            for (int j = 0; j < kQK; ++j) {
                const int nib = j < 16 ? (blk[1 + j] & 0xf) : (blk[1 + j - 16] >> 4);
                uint8_t& dst = cm[size_t(b * kQK + j) * kCmColBytes + size_t(t) * 16 + size_t(rr % 16)];
                dst = uint8_t(dst | (rr < 16 ? nib : nib << 4));
            }
            cm[kCmColsBytes + size_t(b) * kIn + size_t(t) * kTile + size_t(cm_row_slot(rr))] = blk[0];
        }
    }
}

// ---------------------------------------------------------------- vector helpers

alignas(16) inline constexpr int8_t kValuesFp4[16] = {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12};

inline __m256i expand_mx32(const uint8_t* qs) {  // 16 bytes of codes -> 32 signed bytes, element order
    const __m128i lut = _mm_load_si128(reinterpret_cast<const __m128i*>(kValuesFp4));
    const __m128i m4 = _mm_set1_epi8(0x0f);
    const __m128i q = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qs));
    const __m128i lo = _mm_shuffle_epi8(lut, _mm_and_si128(q, m4));
    const __m128i hi = _mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16(q, 4), m4));
    return _mm256_set_m128i(hi, lo);
}

inline __m256 e8m0_half_v(__m256i x) {  // 8 lanes of E8M0 bytes (as int32) -> e8m0_half
    const __m256i normal = _mm256_slli_epi32(_mm256_sub_epi32(x, _mm256_set1_epi32(1)), 23);
    const __m256i den = _mm256_sllv_epi32(_mm256_set1_epi32(0x00200000), x);
    const __m256i small = _mm256_cmpgt_epi32(_mm256_set1_epi32(2), x);
    return _mm256_castsi256_ps(_mm256_blendv_epi8(normal, den, small));
}

inline __m256 e8m0_half_strided(const uint8_t* p, size_t stride) {
    return e8m0_half_v(_mm256_setr_epi32(p[0], p[stride], p[2 * stride], p[3 * stride], p[4 * stride],
                                         p[5 * stride], p[6 * stride], p[7 * stride]));
}

inline __m256 e8m0_half_8(const uint8_t* p) {
    return e8m0_half_v(_mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(p))));
}

inline float h2f(uint16_t h) { return _cvtsh_ss(h); }

// Signed codes on both sides (up matrix: weights x coded latent); lane g = elements 4g..4g+3.
template <Int IP>
inline __m256i dot_ss(__m256i w, __m256i x) {
    const __m256i aw = _mm256_sign_epi8(w, w);
    const __m256i sx = _mm256_sign_epi8(x, w);
#if defined(__AVXVNNI__)
    if constexpr (IP == Int::Vnni) return _mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), aw, sx);
#endif
    return _mm256_madd_epi16(_mm256_maddubs_epi16(aw, sx), _mm256_set1_epi16(1));
}

// Non-negative codes (the coded activation) against signed weights, added to acc.
template <Int IP>
inline __m256i dot_us_acc(__m256i acc, __m256i a, __m256i w) {
#if defined(__AVXVNNI__)
    if constexpr (IP == Int::Vnni) return _mm256_dpbusd_avx_epi32(acc, a, w);
#endif
    const __m256i aw = _mm256_sign_epi8(w, w);
    const __m256i sa = _mm256_sign_epi8(a, w);
    return _mm256_add_epi32(acc, _mm256_madd_epi16(_mm256_maddubs_epi16(aw, sa), _mm256_set1_epi16(1)));
}

// The same scales as the plain AVX2 dot, including the two subnormal E8M0 values.
inline const std::array<float, 256> kPlainScale = [] {
    std::array<float, 256> v{};
    for (size_t i = 0; i < v.size(); ++i) v[i] = e8m0_half_ref(uint8_t(i));
    return v;
}();

// One coded input shared by a range of output rows. Keep the four-product groups, two alternating
// FMA chains and final sum of quant/x86/x86_dots.inc dot_mxfp4_q8_0.
template <int Width>
inline void plain_eight(quant::DotFn dot, const uint8_t* w, int r0, int r1, const BlockQ8* a, float* out) {
    constexpr bool up = Width == kIn;
    constexpr int nb = Width / kQK;
    constexpr size_t stride = nb * kMxBlock;
    static_assert((up || Width == kHid) && nb % 2 == 0);
    __m256i y[nb], bias[up ? nb : 1];
    __m256 dy[nb];
    const __m256i zero = _mm256_setzero_si256();
    const __m256i offset = _mm256_set1_epi8(12);
    __m256i bad = zero;
    int max_d = 0;
    for (int b = 0; b < nb; ++b) {
        max_d = std::max(max_d, a[b].d & 0x7fff);
        dy[b] = _mm256_set1_ps(h2f(a[b].d));
        y[b] = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a[b].qs));
        if constexpr (up) {
            // Use unsigned weights w+12 and subtract 12 * sum(y) per four-product group.
            bad = _mm256_or_si256(bad, _mm256_cmpeq_epi8(y[b], _mm256_set1_epi8(-128)));
            bias[b] = _mm256_sub_epi32(zero, dot_us_acc<Int::Vnni>(zero, offset, y[b]));
        } else {
            // The coded activation is normally nonnegative, so it can be the unsigned operand.
            bad = _mm256_or_si256(bad, y[b]);
        }
    }
    // Preserve the oracle's signed-byte wrap at -128 and the original handling of NaN payloads.
    if ((r1 - r0) % 8 || max_d >= 0x7c00 || _mm256_movemask_epi8(bad)) {
        for (int r = r0; r < r1; ++r) dot(Width, out + (r - r0), w + size_t(r) * stride, a);
        return;
    }
    __m256i lut = _mm256_broadcastsi128_si256(_mm_load_si128(reinterpret_cast<const __m128i*>(kValuesFp4)));
    if constexpr (up) lut = _mm256_add_epi8(lut, offset);
    const __m256i shift = _mm256_setr_epi32(0, 0, 0, 0, 4, 4, 4, 4);
    __m256 sums[8];
    for (int r = r0; r < r1; ++r) {
        const uint8_t* row = w + size_t(r) * stride;
        __m256 acc[2] = {_mm256_setzero_ps(), _mm256_setzero_ps()};
#if defined(__GNUC__)
#pragma GCC unroll 12
#endif
        for (int k = 0; k < nb; k += 2) {
            for (int j = 0; j < 2; ++j) {
                const int b = k + j;
                const uint8_t* p = row + b * kMxBlock;
                const __m128i q = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p + 1));
                const __m256i n = _mm256_srlv_epi32(_mm256_broadcastsi128_si256(q), shift);
                const __m256i x = _mm256_shuffle_epi8(lut, _mm256_and_si256(n, _mm256_set1_epi8(15)));
                __m256i prod;
                if constexpr (up) prod = dot_us_acc<Int::Vnni>(bias[b], x, y[b]);
                else prod = dot_us_acc<Int::Vnni>(zero, y[b], x);
                const __m256 scale = _mm256_mul_ps(dy[b], _mm256_set1_ps(kPlainScale[p[0]]));
                acc[j] = _mm256_fmadd_ps(scale, _mm256_cvtepi32_ps(prod), acc[j]);
            }
        }
        sums[(r - r0) % 8] = _mm256_add_ps(acc[0], acc[1]);
        if ((r - r0) % 8 != 7) continue;

        // Pair rows i and i+4. As in hsum_float_8, add the high and low halves, then
        // lanes two apart, then adjacent lanes. Every add stays within one output row.
        __m256 s[4];
        for (int i = 0; i < 4; ++i) {
            const __m256 lo = _mm256_permute2f128_ps(sums[i], sums[i + 4], 0x20);
            const __m256 hi = _mm256_permute2f128_ps(sums[i], sums[i + 4], 0x31);
            s[i] = _mm256_add_ps(hi, lo);
        }
        __m256 z[2];
        for (int i = 0; i < 2; ++i) {
            const __m256 u = s[2 * i], v = s[2 * i + 1];
            z[i] = _mm256_add_ps(_mm256_shuffle_ps(u, v, 0x44), _mm256_shuffle_ps(u, v, 0xee));
        }
        const __m256 even = _mm256_shuffle_ps(z[0], z[1], 0x88);
        const __m256 odd = _mm256_shuffle_ps(z[0], z[1], 0xdd);
        _mm256_storeu_ps(out + (r - r0 - 7), _mm256_add_ps(even, odd));
    }
}

inline __m256i reduce8_i32(const __m256i p[8]) {  // lane i = horizontal sum of p[i] (exact integer sums)
    const __m256i h01 = _mm256_hadd_epi32(p[0], p[1]), h23 = _mm256_hadd_epi32(p[2], p[3]);
    const __m256i h45 = _mm256_hadd_epi32(p[4], p[5]), h67 = _mm256_hadd_epi32(p[6], p[7]);
    const __m256i a = _mm256_hadd_epi32(h01, h23), b = _mm256_hadd_epi32(h45, h67);
    return _mm256_add_epi32(_mm256_permute2x128_si256(a, b, 0x20), _mm256_permute2x128_si256(a, b, 0x31));
}

inline uint32_t nonzero_bits(__m256i q) {
    return ~uint32_t(_mm256_movemask_epi8(_mm256_cmpeq_epi8(q, _mm256_setzero_si256())));
}

inline uint32_t nonzero_bits(const BlockQ8& b) {
    return nonzero_bits(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(b.qs)));
}

// ---------------------------------------------------------------- coding and activation

// The reference's AVX2 quantize_row_q8_0 (quants.c:301-353), plus the bit mask of non-zero codes per block.
inline void quantize_q8_0(const float* x, BlockQ8* y, uint32_t* nz, int nb) {
    const __m256 sign_bit = _mm256_set1_ps(-0.0f);
    const __m256i perm = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
    for (int i = 0; i < nb; ++i, x += kQK) {
        __m256 v0 = _mm256_loadu_ps(x), v1 = _mm256_loadu_ps(x + 8), v2 = _mm256_loadu_ps(x + 16),
               v3 = _mm256_loadu_ps(x + 24);
        __m256 max_abs = _mm256_andnot_ps(sign_bit, v0);
        max_abs = _mm256_max_ps(max_abs, _mm256_andnot_ps(sign_bit, v1));
        max_abs = _mm256_max_ps(max_abs, _mm256_andnot_ps(sign_bit, v2));
        max_abs = _mm256_max_ps(max_abs, _mm256_andnot_ps(sign_bit, v3));
        __m128 max4 = _mm_max_ps(_mm256_extractf128_ps(max_abs, 1), _mm256_castps256_ps128(max_abs));
        max4 = _mm_max_ps(max4, _mm_movehl_ps(max4, max4));
        max4 = _mm_max_ss(max4, _mm_movehdup_ps(max4));
        const float max_scalar = _mm_cvtss_f32(max4);
        const float d = max_scalar / 127.f;
        y[i].d = _cvtss_sh(d, 0);
        const float id = (max_scalar != 0.0f) ? 127.f / max_scalar : 0.0f;
        const __m256 mul = _mm256_set1_ps(id);
        v0 = _mm256_round_ps(_mm256_mul_ps(v0, mul), _MM_ROUND_NEAREST);
        v1 = _mm256_round_ps(_mm256_mul_ps(v1, mul), _MM_ROUND_NEAREST);
        v2 = _mm256_round_ps(_mm256_mul_ps(v2, mul), _MM_ROUND_NEAREST);
        v3 = _mm256_round_ps(_mm256_mul_ps(v3, mul), _MM_ROUND_NEAREST);
        __m256i i0 = _mm256_packs_epi32(_mm256_cvtps_epi32(v0), _mm256_cvtps_epi32(v1));
        __m256i i2 = _mm256_packs_epi32(_mm256_cvtps_epi32(v2), _mm256_cvtps_epi32(v3));
        i0 = _mm256_permutevar8x32_epi32(_mm256_packs_epi16(i0, i2), perm);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(y[i].qs), i0);
        if (nz) nz[i] = nonzero_bits(i0);
    }
}

template <Act A>
inline void activate(float* y, int n) {
    for (int i = 0; i < n; ++i) {
        if constexpr (A == Act::Skip) y[i] = y[i] > 0.f ? fn::relu2(y[i]) : 0.f;
        else y[i] = fn::relu2(y[i]);
    }
}

// ---------------------------------------------------------------- up matrix (dense, block-sum)

// Rows [r0, r1) (multiples of 8) for NR coded inputs at once: the weights are read once. out[k][r - r0].
template <int NR, Int IP>
inline void up_bs(const uint8_t* w, int r0, int r1, const BlockQ8* const* x, float* const* out) {
    for (int r = r0; r < r1; r += 8) {
        __m256 acc[NR];
        for (int k = 0; k < NR; ++k) acc[k] = _mm256_setzero_ps();
        const uint8_t* row0 = w + size_t(r) * kUpRowBytes;
        for (int b = 0; b < kInBlocks; ++b) {
            const uint8_t* blk = row0 + size_t(b) * kMxBlock;
            __m256i xv[NR];
            for (int k = 0; k < NR; ++k) xv[k] = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x[k][b].qs));
            __m256i p[NR][8];
            for (int i = 0; i < 8; ++i) {
                const __m256i wv = expand_mx32(blk + size_t(i) * kUpRowBytes + 1);
                for (int k = 0; k < NR; ++k) p[k][i] = dot_ss<IP>(wv, xv[k]);
            }
            const __m256 ws = e8m0_half_strided(blk, kUpRowBytes);
            for (int k = 0; k < NR; ++k) {
                const __m256 sc = _mm256_mul_ps(ws, _mm256_set1_ps(h2f(x[k][b].d)));
                acc[k] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(reduce8_i32(p[k])), sc, acc[k]);
            }
        }
        for (int k = 0; k < NR; ++k) _mm256_storeu_ps(out[k] + (r - r0), acc[k]);
    }
}

// ---------------------------------------------------------------- down matrix, row-major (test arms, fallback)

template <int NR, Int IP, bool Skip>
inline void down_rm_bs(const uint8_t* w, int r0, int r1, const BlockQ8* const* a, const uint32_t* const* nz,
                       float* const* out) {
    uint8_t list[kHidBlocks];
    int nbl = 0;
    for (int b = 0; b < kHidBlocks; ++b) {
        uint32_t m = Skip ? 0u : 1u;
        for (int k = 0; k < NR; ++k) m |= nz[k][b];
        if (m) list[nbl++] = uint8_t(b);
    }
    for (int r = r0; r < r1; r += 8) {
        __m256 acc[NR];
        for (int k = 0; k < NR; ++k) acc[k] = _mm256_setzero_ps();
        const uint8_t* row0 = w + size_t(r) * kDownRowBytes;
        for (int bi = 0; bi < nbl; ++bi) {
            const int b = list[bi];
            const uint8_t* blk = row0 + size_t(b) * kMxBlock;
            __m256i av[NR];
            for (int k = 0; k < NR; ++k) av[k] = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a[k][b].qs));
            __m256i p[NR][8];
            for (int i = 0; i < 8; ++i) {
                const __m256i wv = expand_mx32(blk + size_t(i) * kDownRowBytes + 1);
                for (int k = 0; k < NR; ++k) p[k][i] = dot_us_acc<IP>(_mm256_setzero_si256(), av[k], wv);
            }
            const __m256 ws = e8m0_half_strided(blk, kDownRowBytes);
            for (int k = 0; k < NR; ++k) {
                const __m256 sc = _mm256_mul_ps(ws, _mm256_set1_ps(h2f(a[k][b].d)));
                acc[k] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(reduce8_i32(p[k])), sc, acc[k]);
            }
        }
        for (int k = 0; k < NR; ++k) _mm256_storeu_ps(out[k] + (r - r0), acc[k]);
    }
}

// ---------------------------------------------------------------- down matrix, column-major (production)

// Four columns' codes for one 32-row tile, interleaved: W[v] lane j = the 4 bytes (columns c0..c3) of row
// cm_slot_row(8v + j).
inline void cm_load4(const uint8_t* cols, const int c[4], int t, __m256i W[4]) {
    __m256i C[4];
    for (int i = 0; i < 4; ++i) C[i] = expand_mx32(cols + size_t(c[i]) * kCmColBytes + size_t(t) * 16);
    const __m256i t0 = _mm256_unpacklo_epi8(C[0], C[1]), t1 = _mm256_unpackhi_epi8(C[0], C[1]);
    const __m256i t2 = _mm256_unpacklo_epi8(C[2], C[3]), t3 = _mm256_unpackhi_epi8(C[2], C[3]);
    W[0] = _mm256_unpacklo_epi16(t0, t2);
    W[1] = _mm256_unpackhi_epi16(t0, t2);
    W[2] = _mm256_unpacklo_epi16(t1, t3);
    W[3] = _mm256_unpackhi_epi16(t1, t3);
}

inline void cm_store_tile(const __m256 acc[4], float* out_tile) {
    alignas(32) float tmp[kTile];
    for (int v = 0; v < 4; ++v) _mm256_store_ps(tmp + 8 * v, acc[v]);
    for (int p = 0; p < kTile; ++p) out_tile[cm_slot_row(p)] = tmp[p];
}

// Tiles [t0, t1) of 32 rows; reads only the columns whose code is non-zero in some input. out[k][r - 32 t0].
template <int NR, Int IP>
inline void down_cm_bs(const uint8_t* cm, int t0, int t1, const BlockQ8* const* a, const uint32_t* const* nz,
                       float* const* out) {
    const uint8_t* scales = cm + kCmColsBytes;
    for (int t = t0; t < t1; ++t) {
        __m256 acc[NR][4];
        for (int k = 0; k < NR; ++k)
            for (int v = 0; v < 4; ++v) acc[k][v] = _mm256_setzero_ps();
        for (int b = 0; b < kHidBlocks; ++b) {
            uint32_t m = 0;
            for (int k = 0; k < NR; ++k) m |= nz[k][b];
            if (!m) continue;
            __m256i ia[NR][4];
            for (int k = 0; k < NR; ++k)
                for (int v = 0; v < 4; ++v) ia[k][v] = _mm256_setzero_si256();
            const uint8_t* cols = cm + size_t(b) * kQK * kCmColBytes;
            while (m) {
                int c[4], n = 0;
                while (m && n < 4) { c[n++] = __builtin_ctz(m); m &= m - 1; }
                for (int i = n; i < 4; ++i) c[i] = c[0];  // padding column, multiplied by a zero code
                __m256i W[4];
                cm_load4(cols, c, t, W);
                for (int k = 0; k < NR; ++k) {
                    uint32_t q = 0;
                    for (int i = 0; i < n; ++i) q |= uint32_t(uint8_t(a[k][b].qs[c[i]])) << (8 * i);
                    const __m256i qv = _mm256_set1_epi32(int(q));
                    for (int v = 0; v < 4; ++v) ia[k][v] = dot_us_acc<IP>(ia[k][v], qv, W[v]);
                }
            }
            const uint8_t* s = scales + size_t(b) * kIn + size_t(t) * kTile;
            __m256 ws[4];
            for (int v = 0; v < 4; ++v) ws[v] = e8m0_half_8(s + 8 * v);
            for (int k = 0; k < NR; ++k) {
                const __m256 d = _mm256_set1_ps(h2f(a[k][b].d));
                for (int v = 0; v < 4; ++v)
                    acc[k][v] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(ia[k][v]), _mm256_mul_ps(ws[v], d), acc[k][v]);
            }
        }
        for (int k = 0; k < NR; ++k) cm_store_tile(acc[k], out[k] + size_t(t - t0) * kTile);
    }
}

// ---------------------------------------------------------------- spinning worker pool

// A flat batch per call: jobs are claimed with one fetch_add; run() returns when every job is done and every worker
// has left the batch. Spin between nearby batches, park across model load, prompt staging and user input.
// With host_works the calling thread claims jobs too.
class SpinPool {
public:
    using JobFn = void (*)(void* ctx, int job);

    SpinPool(int n_workers, bool host_works) : host_works_(host_works), slots_(new Slot[size_t(std::max(n_workers, 1))]) {
        for (int i = 0; i < n_workers; ++i) th_.emplace_back([this, i] { worker(i); });
    }
    ~SpinPool() {
        // Change the value as well as notifying, including for a worker
        // about to wait. A zero epoch is otherwise only used at startup.
        quit_.store(true, std::memory_order_release);
        epoch_.fetch_add(1, std::memory_order_release);
        epoch_.notify_all();
        for (auto& t : th_) t.join();
    }
    SpinPool(const SpinPool&) = delete;
    SpinPool& operator=(const SpinPool&) = delete;

    int workers() const { return int(th_.size()); }

    void run(JobFn fn, void* ctx, int njobs) {
        if (njobs <= 0) return;
        fn_ = fn;
        ctx_ = ctx;
        njobs_ = njobs;
        next_.store(0, std::memory_order_relaxed);
        done_.store(0, std::memory_order_relaxed);
        const uint64_t e = epoch_.load(std::memory_order_relaxed) + 1;
        epoch_.store(e, std::memory_order_release);
        epoch_.notify_all();
        if (host_works_ || th_.empty()) drain();
        while (done_.load(std::memory_order_acquire) < njobs) _mm_pause();
        for (size_t i = 0; i < th_.size(); ++i)
            while (slots_[i].finished.load(std::memory_order_acquire) != e) _mm_pause();
    }

private:
    struct alignas(64) Slot {
        std::atomic<uint64_t> finished{0};
    };
    void drain() {
        for (;;) {
            const int j = next_.fetch_add(1, std::memory_order_acq_rel);
            if (j >= njobs_) break;
            fn_(ctx_, j);
            done_.fetch_add(1, std::memory_order_release);
        }
    }
    void worker(int i) {
        uint64_t seen = 0;
        for (;;) {
            uint64_t e;
            unsigned spins = 0;
            while ((e = epoch_.load(std::memory_order_acquire)) == seen) {
                if (++spins < 131072) _mm_pause();
                else epoch_.wait(seen, std::memory_order_acquire);
            }
            if (quit_.load(std::memory_order_acquire)) return;
            seen = e;
            drain();
            slots_[size_t(i)].finished.store(e, std::memory_order_release);
        }
    }

    bool host_works_;
    alignas(64) std::atomic<uint64_t> epoch_{0};
    alignas(64) std::atomic<int> next_{0};
    alignas(64) std::atomic<int> done_{0};
    alignas(64) JobFn fn_ = nullptr;
    void* ctx_ = nullptr;
    int njobs_ = 0;
    std::atomic<bool> quit_{false};
    std::unique_ptr<Slot[]> slots_;
    std::vector<std::thread> th_;
};

// ---------------------------------------------------------------- the host executor

// Runs the host's part of one routed block for a span of rows: the experts whose place is Host (up, activation,
// coding, down) and the down matrix of the half-resident ones (from the codes their card sent). Rows of the span
// that picked the same expert share its weight reads (up to three per pass).
//
//   latent      rows x 24 coded latent blocks (816 bytes per row), coded once for all devices
//   half_codes  rows x 10 x 128 coded hidden blocks: the codes the cards wrote for half-resident experts, at
//               [row][rank]; only read for those pairs (may be null when there are none)
//   out         rows x 10 x 768 floats, one result row per (row, rank); only the host's pairs are written
//   hid_out     optional, rows x 10 x 128 blocks: the hidden codes the host used, for stage comparisons (T3)
//   up_out      optional, rows x 10 x 4096 floats: raw host products before activation (T1)
class CpuExperts {
public:
    explicit CpuExperts(int workers = 5, bool host_works = true) : pool_(workers, host_works) {}

    struct Stats {
        int up_items = 0, down_items = 0, up_groups = 0, down_groups = 0;
    };

    Stats run(const Work& work, const HostTier& tier, int b, int rows, const BlockQ8* latent, const BlockQ8* half_codes,
              float* out, BlockQ8* hid_out = nullptr, const Options& opt = {}, float* up_out = nullptr) {
        if (opt.plain_dot && opt.down != Down::RmDense)
            throw std::invalid_argument("CpuExperts: plain AVX2 requires dense row-major down weights");
        if (opt.up_chunk <= 0 || opt.up_chunk % 32 || kHid % opt.up_chunk || opt.down_tiles <= 0 || kTiles % opt.down_tiles)
            throw std::invalid_argument("CpuExperts: chunk sizes must divide the matrices");
        Ctx c;
        c.tier = &tier;
        c.b = b;
        c.latent = latent;
        c.out = out;
        c.up_out = up_out;
        c.opt = opt;
        const size_t pairs = size_t(rows) * kUsed;
        if (hid_out) {
            c.hid = hid_out;
        } else {
            hid_.resize(pairs * kHidBlocks);
            c.hid = hid_.data();
        }
        nz_.resize(pairs * kHidBlocks);
        c.nz = nz_.data();
        c.up = group(work.up[int(Exec::Host)]);
        c.down = group(work.down[int(Exec::Host)]);
        for (const auto& g : c.up) {
            if (!tier.up[tier.at(b, g.expert)]) throw std::runtime_error("host up matrix missing for expert " + std::to_string(g.expert));
        }
        for (const auto& g : c.down) {
            const size_t at = tier.at(b, g.expert);
            if (!(opt.down == Down::Cm ? tier.down_cm[at] : tier.down_rm[at]))
                throw std::runtime_error("host down matrix missing for expert " + std::to_string(g.expert));
        }
        // half-resident pairs: the card's codes, and their masks
        for (const auto& it : work.down[int(Exec::Host)]) {
            if (home_place(it.home) != Place::Half) continue;
            if (!half_codes) throw std::invalid_argument("CpuExperts: half-resident pair without card codes");
            const size_t p = size_t(it.row) * kUsed + it.rank;
            if (c.hid + p * kHidBlocks != half_codes + p * kHidBlocks)
                std::memcpy(c.hid + p * kHidBlocks, half_codes + p * kHidBlocks, kHidCodeBytes);
            for (int k = 0; k < kHidBlocks; ++k) c.nz[p * kHidBlocks + size_t(k)] = nonzero_bits(c.hid[p * kHidBlocks + size_t(k)]);
        }
        c.up_jobs_per = kHid / opt.up_chunk;
        c.down_jobs_per = kTiles / opt.down_tiles;
        pool_.run(&up_job, &c, int(c.up.size()) * c.up_jobs_per);
        pool_.run(&down_job, &c, int(c.down.size()) * c.down_jobs_per);
        Stats s;
        s.up_items = int(work.up[int(Exec::Host)].size());
        s.down_items = int(work.down[int(Exec::Host)].size());
        s.up_groups = int(c.up.size());
        s.down_groups = int(c.down.size());
        return s;
    }

private:
    struct Group {
        uint16_t expert;
        uint8_t n;
        uint32_t pair[3];  // row * 10 + rank
        uint16_t row[3];
    };
    struct Ctx {
        const HostTier* tier;
        int b;
        const BlockQ8* latent;
        float* out;
        float* up_out;
        BlockQ8* hid;
        uint32_t* nz;
        Options opt;
        std::vector<Group> up, down;
        int up_jobs_per, down_jobs_per;
    };

    // pairs of one expert, in (row, rank) order, at most three to a group
    static std::vector<Group> group(const std::vector<Work::Item>& items) {
        std::map<uint16_t, std::vector<const Work::Item*>> by;
        for (const auto& it : items) by[it.expert].push_back(&it);
        std::vector<Group> g;
        for (auto& [e, v] : by)
            for (size_t i = 0; i < v.size(); i += 3) {
                Group x{};
                x.expert = e;
                x.n = uint8_t(std::min<size_t>(3, v.size() - i));
                for (int k = 0; k < x.n; ++k) {
                    x.pair[k] = uint32_t(v[i + size_t(k)]->row) * kUsed + v[i + size_t(k)]->rank;
                    x.row[k] = v[i + size_t(k)]->row;
                }
                g.push_back(x);
            }
        return g;
    }

    // The oracle accumulates four-product groups into alternating AVX2 vectors. Preserve the whole
    // row in one dot, including zero blocks. Job partitions split output coordinates only.
    template <int NR, int Width>
    static void plain_rows(const Options& opt, const uint8_t* w, int r0, int r1, const BlockQ8* const* a, float* const* out) {
        const auto dot = opt.plain_dot;
        if constexpr (NR == 1) {
            if (opt.fast_plain) return plain_eight<Width>(dot, w, r0, r1, a[0], out[0]);
        }
        constexpr size_t stride = Width / kQK * kMxBlock;
        for (int r = r0; r < r1; ++r)
            for (int k = 0; k < NR; ++k)
                dot(Width, out[k] + (r - r0), w + size_t(r) * stride, a[k]);
    }

    template <int NR, Int IP, Act A>
    static void up_n(const Ctx& c, const Group& g, int r0, int r1) {
        const uint8_t* w = c.tier->up[c.tier->at(c.b, g.expert)];
        alignas(32) float tmp[3][512];
        float* o[3];
        const BlockQ8* x[3];
        for (int k = 0; k < NR; ++k) { o[k] = tmp[k]; x[k] = c.latent + size_t(g.row[k]) * kInBlocks; }
        for (int s = r0; s < r1; s += 512) {
            const int e = std::min(r1, s + 512);
            if (c.opt.plain_dot) plain_rows<NR, kIn>(c.opt, w, s, e, x, o);
            else up_bs<NR, IP>(w, s, e, x, o);
            for (int k = 0; k < NR; ++k) {
                const size_t p = g.pair[k];
                if (c.up_out) std::memcpy(c.up_out + p * kHid + s, o[k], size_t(e - s) * sizeof(float));
                activate<A>(o[k], e - s);
                quantize_q8_0(o[k], c.hid + p * kHidBlocks + size_t(s / kQK), c.nz + p * kHidBlocks + size_t(s / kQK), (e - s) / kQK);
            }
        }
    }

    template <int NR, Int IP>
    static void down_n(const Ctx& c, const Group& g, int t0, int t1) {
        const BlockQ8* a[3];
        const uint32_t* nz[3];
        float* o[3];
        for (int k = 0; k < NR; ++k) {
            const size_t p = g.pair[k];
            a[k] = c.hid + p * kHidBlocks;
            nz[k] = c.nz + p * kHidBlocks;
            o[k] = c.out + p * kIn + size_t(t0) * kTile;
        }
        const size_t at = c.tier->at(c.b, g.expert);
        if (c.opt.plain_dot) {
            plain_rows<NR, kHid>(c.opt, c.tier->down_rm[at], t0 * kTile, t1 * kTile, a, o);
            return;
        }
        switch (c.opt.down) {
        case Down::Cm: down_cm_bs<NR, IP>(c.tier->down_cm[at], t0, t1, a, nz, o); break;
        case Down::RmSkip: down_rm_bs<NR, IP, true>(c.tier->down_rm[at], t0 * kTile, t1 * kTile, a, nz, o); break;
        case Down::RmDense: down_rm_bs<NR, IP, false>(c.tier->down_rm[at], t0 * kTile, t1 * kTile, a, nz, o); break;
        }
    }

    template <Int IP, Act A>
    static void up_dispatch(const Ctx& c, const Group& g, int r0, int r1) {
        switch (g.n) {
        case 1: up_n<1, IP, A>(c, g, r0, r1); break;
        case 2: up_n<2, IP, A>(c, g, r0, r1); break;
        default: up_n<3, IP, A>(c, g, r0, r1); break;
        }
    }
    template <Int IP>
    static void down_dispatch(const Ctx& c, const Group& g, int t0, int t1) {
        switch (g.n) {
        case 1: down_n<1, IP>(c, g, t0, t1); break;
        case 2: down_n<2, IP>(c, g, t0, t1); break;
        default: down_n<3, IP>(c, g, t0, t1); break;
        }
    }

    static void up_job(void* ctx, int j) {
        const Ctx& c = *static_cast<const Ctx*>(ctx);
        const Group& g = c.up[size_t(j / c.up_jobs_per)];
        const int r0 = (j % c.up_jobs_per) * c.opt.up_chunk, r1 = r0 + c.opt.up_chunk;
        const bool vnni = c.opt.ints == Int::Vnni, skip = c.opt.act == Act::Skip;
        if (vnni && skip) up_dispatch<Int::Vnni, Act::Skip>(c, g, r0, r1);
        else if (vnni) up_dispatch<Int::Vnni, Act::Full>(c, g, r0, r1);
        else if (skip) up_dispatch<Int::Signed, Act::Skip>(c, g, r0, r1);
        else up_dispatch<Int::Signed, Act::Full>(c, g, r0, r1);
    }
    static void down_job(void* ctx, int j) {
        const Ctx& c = *static_cast<const Ctx*>(ctx);
        const Group& g = c.down[size_t(j / c.down_jobs_per)];
        const int t0 = (j % c.down_jobs_per) * c.opt.down_tiles, t1 = t0 + c.opt.down_tiles;
        if (c.opt.ints == Int::Vnni) down_dispatch<Int::Vnni>(c, g, t0, t1);
        else down_dispatch<Int::Signed>(c, g, t0, t1);
    }

    SpinPool pool_;
    std::vector<BlockQ8> hid_;
    std::vector<uint32_t> nz_;
};

}  // namespace strata::nano::xp::cpu
