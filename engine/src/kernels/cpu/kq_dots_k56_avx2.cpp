// kq_dots_k56_avx2.cpp - see kq_dots_avx2.hpp: the Q5_K and Q6_K rows (Qwen4 UD-Q4_K_XL's Q5_K gate/up and Q5_K / Q6_K down) for several tokens.
//
// Each token's result is the bits of the quant layer's single-token Avx2 dot of the same row (src/quant/x86/dot_avx2.cpp, dot_q5_K_q8_K_opt and
// dot_q6_K_q8_K_opt, themselves bit-identical to the plain x86_dots.inc kernels).  The weights of a block are unpacked once (5-bit / 6-bit values,
// scales, mins) and every token's integer lanes and float steps are formed from them:
//   * the integer part of a block is exact in 8 int32 lanes, so the order in which the products are added does not matter;
//   * the float part is the single-token kernel's, step for step: acc = fma(D, float(lanes), acc) per block with D = float(d_w) * d_a, the lanes
//     added as ((l0 + l4) + (l2 + l6)) + ((l1 + l5) + (l3 + l7)); Q5_K's min part is one scalar float per token, accm = accm + dm * float(mtot).
// That scalar update is plain C on purpose, as in dot_q5_K_q8_K_opt: the compiler contracts it into an FMA exactly as it does there, which is why
// this file is compiled with dot_avx2.cpp's options (-ffp-contract=fast under GCC / Clang, /arch:AVX2 under MSVC; cmake/backends/cpu.cmake) and not
// with kq_dots_avx2.cpp's.  native_expert.cpp checks the bits against the pool's own dot once per type before it uses these rows (kq256_ok).
// AVX2 + FMA + F16C only, no EVEX / ZMM instruction.
#include "kq_dots_avx2.hpp"

#include <immintrin.h>

#include <cstdint>
#include <cstring>

namespace strata::kernels::cpu::kqd {

static_assert(sizeof(block_q5_K) == 176 && sizeof(block_q6_K) == 210 && sizeof(block_q8_K) == 292, "block layouts of the format spec");

namespace {

#if defined(_MSC_VER)
inline float h2f(uint16_t h) { return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128((int)h))); }
#else
inline float h2f(uint16_t h) { return _cvtsh_ss(h); }
#endif

inline uint32_t ld32(const uint8_t* p) { uint32_t v; std::memcpy(&v, p, 4); return v; }
inline uint16_t ld16(const uint8_t* p) { return (uint16_t)(p[0] | (p[1] << 8)); }
inline float ldf(const uint8_t* p) { float v; std::memcpy(&v, p, 4); return v; }
inline __m256i ld256(const uint8_t* p) { return _mm256_loadu_si256((const __m256i*)p); }

// ((v0 + v4) + (v2 + v6)) + ((v1 + v5) + (v3 + v7))
inline float tree8(__m256 v) {
    const __m128 a = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    const __m128 b = _mm_add_ps(a, _mm_movehl_ps(a, a));
    return _mm_cvtss_f32(_mm_add_ss(b, _mm_shuffle_ps(b, b, 1)));
}
inline __m256i madd_group(__m256i u8, __m256i s8, __m256i scale16) { return _mm256_madd_epi16(_mm256_maddubs_epi16(u8, s8), scale16); }
inline __m256 acc_step(__m256 acc, float D, __m256i lanes) { return _mm256_fmadd_ps(_mm256_set1_ps(D), _mm256_cvtepi32_ps(lanes), acc); }

// the fifth bit of sub-block J: bit J of qh[l] for element l of the 32-group, moved to bit 4
template <int J>
inline __m256i q5_bit(__m256i qh) {
    const __m256i sh = (J <= 4) ? _mm256_slli_epi16(qh, 4 - (J <= 4 ? J : 4)) : _mm256_srli_epi16(qh, (J > 4 ? J : 4) - 4);
    return _mm256_and_si256(sh, _mm256_set1_epi8(0x10));
}

}  // namespace

// ============================================================================================================================================
// Q5_K x Q8_K : 176-byte blocks (d, dmin, scales[12], qh[32], qs[128]); activation 292 bytes (d float, qs[256], bsums[16] int16)
// ============================================================================================================================================
void q5k_dot(const block_q5_K* x, int nb, const void* const* act, int nt, float* res) {
    const uint8_t* xr = (const uint8_t*)x;
    const __m256i lowmask = _mm256_set1_epi8(0x0f);
    __m256 acc[8];
    float accm[8];
    for (int t = 0; t < nt; ++t) { acc[t] = _mm256_setzero_ps(); accm[t] = 0.0f; }
    for (int i = 0; i < nb; ++i) {
        const uint8_t* xb = xr + (size_t)i * 176;
        // 6-bit scales and mins: sc[j] = scale j in both halves of a 32-bit word (one broadcast per sub-block), m = the mins as 32-bit words
        const uint32_t u0 = ld32(xb + 4), u1 = ld32(xb + 8), u2 = ld32(xb + 12);
        const uint32_t sc_lo = u0 & 0x3f3f3f3fu, m_lo = u1 & 0x3f3f3f3fu;
        const uint32_t sc_hi = (u2 & 0x0f0f0f0fu) | (((u0 >> 6) & 0x03030303u) << 4);
        const uint32_t m_hi = ((u2 >> 4) & 0x0f0f0f0fu) | (((u1 >> 6) & 0x03030303u) << 4);
        const __m256i scd = _mm256_cvtepu8_epi32(_mm_cvtsi64_si128((long long)((uint64_t)sc_lo | ((uint64_t)sc_hi << 32))));
        alignas(32) uint32_t sc[8];
        _mm256_store_si256((__m256i*)sc, _mm256_or_si256(scd, _mm256_slli_epi32(scd, 16)));
        const __m256i m = _mm256_cvtepu8_epi32(_mm_cvtsi64_si128((long long)((uint64_t)m_lo | ((uint64_t)m_hi << 32))));
        // the 5-bit values of the 8 sub-blocks, decoded once for every token
        const __m256i qh = ld256(xb + 16);
        const uint8_t* wq = xb + 48;
        __m256i q[8];
        {
            const __m256i q0 = ld256(wq), q1 = ld256(wq + 32), q2 = ld256(wq + 64), q3 = ld256(wq + 96);
            q[0] = _mm256_or_si256(_mm256_and_si256(q0, lowmask), q5_bit<0>(qh));
            q[1] = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(q0, 4), lowmask), q5_bit<1>(qh));
            q[2] = _mm256_or_si256(_mm256_and_si256(q1, lowmask), q5_bit<2>(qh));
            q[3] = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(q1, 4), lowmask), q5_bit<3>(qh));
            q[4] = _mm256_or_si256(_mm256_and_si256(q2, lowmask), q5_bit<4>(qh));
            q[5] = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(q2, 4), lowmask), q5_bit<5>(qh));
            q[6] = _mm256_or_si256(_mm256_and_si256(q3, lowmask), q5_bit<6>(qh));
            q[7] = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(q3, 4), lowmask), q5_bit<7>(qh));
        }
        const float dw = h2f(ld16(xb)), dmw = h2f(ld16(xb + 2));
        for (int t = 0; t < nt; ++t) {
            const uint8_t* yb = (const uint8_t*)act[t] + (size_t)i * 292;
            const uint8_t* aq = yb + 4;
            __m256i s0 = _mm256_setzero_si256(), s1 = _mm256_setzero_si256();
            for (int j = 0; j < 8; j += 2) {
                s0 = _mm256_add_epi32(s0, madd_group(q[j], ld256(aq + 32 * j), _mm256_set1_epi32((int)sc[j])));
                s1 = _mm256_add_epi32(s1, madd_group(q[j + 1], ld256(aq + 32 * j + 32), _mm256_set1_epi32((int)sc[j + 1])));
            }
            const float da = ldf(yb);
            acc[t] = acc_step(acc[t], dw * da, _mm256_add_epi32(s0, s1));
            // the min part: one integer per block, sum_j m_j * (bsums[2j] + bsums[2j+1]) (the pair added as 16-bit integers)
            const __m256i bs = ld256(yb + 260);
            const __m256i p = _mm256_madd_epi16(_mm256_add_epi16(bs, _mm256_srli_epi32(bs, 16)), m);
            const __m128i v4 = _mm_add_epi32(_mm256_castsi256_si128(p), _mm256_extracti128_si256(p, 1));
            const __m128i v2 = _mm_add_epi32(v4, _mm_shuffle_epi32(v4, 0x4e));
            const int mtot = _mm_cvtsi128_si32(_mm_add_epi32(v2, _mm_shuffle_epi32(v2, 0xb1)));
            // plain C arithmetic, as in dot_q5_K_q8_K_opt (see the head of this file)
            const float dm = dmw * da;
            accm[t] = accm[t] + dm * (float)mtot;
        }
    }
    for (int t = 0; t < nt; ++t) res[t] = tree8(acc[t]) - accm[t];
}

// ============================================================================================================================================
// Q6_K x Q8_K : 210-byte blocks: ql[128], qh[64], scales[16] int8, d half
// ============================================================================================================================================
void q6k_dot(const block_q6_K* x, int nb, const void* const* act, int nt, float* res) {
    const uint8_t* xr = (const uint8_t*)x;
    const __m256i lowmask = _mm256_set1_epi8(0x0f);
    const __m256i hmask = _mm256_set1_epi8(0x30);
    // scale pair (sc[2k], sc[2k+1]) broadcast as 32 bits, then word 0 to the low 128-bit lane and word 1 to the high lane
    const __m256i pick = _mm256_set_epi8(3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0);
    __m256 acc[8];
    for (int t = 0; t < nt; ++t) acc[t] = _mm256_setzero_ps();
    for (int i = 0; i < nb; ++i) {
        const uint8_t* xb = xr + (size_t)i * 210;
        const uint8_t* ql = xb;
        const uint8_t* qhp = xb + 128;
        const __m256i sc16v = _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i*)(xb + 192)));
        alignas(32) int16_t sc16[16];
        _mm256_store_si256((__m256i*)sc16, sc16v);
        // the 6-bit values of the 8 groups of 32 (group 4h + k: k = 0..3) and their scale-pair vectors, decoded once for every token
        __m256i q[8], sv[8];
        for (int h = 0; h < 2; ++h) {
            const __m256i a = ld256(ql + 64 * h);
            const __m256i b = ld256(ql + 64 * h + 32);
            const __m256i hb = ld256(qhp + 32 * h);
            q[4 * h + 0] = _mm256_or_si256(_mm256_and_si256(a, lowmask), _mm256_and_si256(_mm256_slli_epi16(hb, 4), hmask));
            q[4 * h + 1] = _mm256_or_si256(_mm256_and_si256(b, lowmask), _mm256_and_si256(_mm256_slli_epi16(hb, 2), hmask));
            q[4 * h + 2] = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(a, 4), lowmask), _mm256_and_si256(hb, hmask));
            q[4 * h + 3] = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(b, 4), lowmask), _mm256_and_si256(_mm256_srli_epi16(hb, 2), hmask));
            for (int k = 0; k < 4; ++k) {
                int32_t pr;
                std::memcpy(&pr, &sc16[8 * h + 2 * k], 4);
                sv[4 * h + k] = _mm256_shuffle_epi8(_mm256_set1_epi32(pr), pick);
            }
        }
        const float dw = h2f(ld16(xb + 208));
        for (int t = 0; t < nt; ++t) {
            const uint8_t* yb = (const uint8_t*)act[t] + (size_t)i * 292;
            __m256i s0 = _mm256_setzero_si256(), s1 = _mm256_setzero_si256();
            for (int h = 0; h < 2; ++h) {
                const uint8_t* aq = yb + 4 + 128 * h;
                s0 = _mm256_add_epi32(s0, madd_group(q[4 * h + 0], ld256(aq), sv[4 * h + 0]));
                s1 = _mm256_add_epi32(s1, madd_group(q[4 * h + 1], ld256(aq + 32), sv[4 * h + 1]));
                s0 = _mm256_add_epi32(s0, madd_group(q[4 * h + 2], ld256(aq + 64), sv[4 * h + 2]));
                s1 = _mm256_add_epi32(s1, madd_group(q[4 * h + 3], ld256(aq + 96), sv[4 * h + 3]));
            }
            // bias: -32 * sum over sub-block pairs of scale_t * bsums_t, lane t / 2
            const __m256i bias = _mm256_madd_epi16(ld256(yb + 260), sc16v);
            const __m256i lanes = _mm256_sub_epi32(_mm256_add_epi32(s0, s1), _mm256_slli_epi32(bias, 5));
            acc[t] = acc_step(acc[t], dw * ldf(yb), lanes);
        }
    }
    for (int t = 0; t < nt; ++t) res[t] = tree8(acc[t]);
}

}  // namespace strata::kernels::cpu::kqd
