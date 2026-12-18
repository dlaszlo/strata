// Host forms of the attention mixer's operators (plan step 4), each in the oracle's exact order (plan 4.3).
//
// The oracle is the reference's CPU backend (ggml-cpu at llama.cpp b13456, built with AVX2, FMA and F16C, run with one
// thread and one position per decode). Every routine here reproduces what that build computes, operation for
// operation, so that its result equals the oracle's bytes; the card kernels (attn.cu) follow the same orders and are
// compared with these routines and with the oracle's recordings (nano-attn-t1, test T1). Where the oracle's result
// depends on whether the compiler fused a multiply and an add, the fused or separate form below was read from the
// disassembly of the oracle's libggml-cpu.so (plan 4.7); the sites are named at each routine.
//
//   dot_bf16      ggml_vec_dot_bf16, AVX2 branch (vec.cpp): 32 sums by position modulo 32, each a fused
//                 multiply-add (vfmadd231ps in the binary), combined (c1+c3)+(c2+c4), then halves 4, 2, 1
//   dot_f32       ggml_vec_dot_f32, AVX branch: the same 32 fused sums, combined (s0+s2)+(s1+s3), then lo+hi and two
//                 horizontal adds (vhaddps): (t0+t1)+(t2+t3)
//   dot_f16_f32   ggml_vec_dot_f16_f32 (the F16 key type's vec_dot, the query stays F32): 32 fused sums, combined
//                 (a0+a1)+(a2+a3), then lo+hi, movehl, movehdup: (r0+r2)+(r1+r3)
//   layer_norm    ggml NORM (ops.cpp ggml_compute_forward_norm_f32): mean from a sequential double sum; variance by
//                 ggml_vec_cvar_f32 (AVX2: groups of 8 squared in F32 and reduced hi+lo, movehl, movehdup, not fused
//                 in the binary; the group values added in double); scale = 1/sqrtf(var + eps); y *= scale
//   indexer       ggml_compute_forward_lightning_indexer: per key row, per head, score = fma(max(qk, 0), w, score)
//                 (vmaxss then vfmadd231ss in the binary), then score + mask (vaddss)
//   attention     ggml_compute_forward_flash_attn_ext_f16_one_chunk with one thread: s = dot * scale, s + mask
//                 (separate vmulss, vaddss), running maximum, VKQ scaled by expf(Mold - M) on a new maximum, else
//                 weight expf(s - M); VKQ += v * weight (vfmadd213ps); S = fma(S, ms, vs) (vfmadd132ss). From a
//                 history of 512 rows the split path runs with one chunk and reduces it: VKQ*0 + VKQ*1 turns -0 into
//                 +0, and the final scale is skipped when S is 0; below 512 rows the one-chunk path scales by
//                 S == 0 ? 0 : 1/S.
//
// The 16-bit conversions are the hardware's (F16C) round-to-nearest-even, as the oracle's ggml_cpu_fp32_to_fp16 and
// F16 to F32 widening are. This file must be compiled without fast-math and with -ffp-contract=off (nano-host does
// both); every fused multiply-add of the oracle is written out as std::fma.
#pragma once

#include "fn.hpp"
#include "select.hpp"

#include <immintrin.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

namespace strata::nano::attn {

// Shapes of the attention mixer (plan 1.5); checked against the model binding by the tests.
inline constexpr int kWidth = 3072;
inline constexpr int kHeads = 16;
inline constexpr int kHead = 256;            // key, value and query width per head; one key/value head
inline constexpr int kQRows = kHeads * kHead;  // 4,096
inline constexpr int kIdxHeads = 4;
inline constexpr int kIdxHead = 128;
inline constexpr int kIdxQRows = kIdxHeads * kIdxHead;  // 512
inline constexpr int kTopK = 2048;
inline constexpr int kKvPad = 256;           // the reference pads the history length to a multiple of 256
inline constexpr int kSplitFrom = 512;       // flash attention takes the split path from this padded length
inline constexpr float kScale = 0.0625f;     // 1/sqrt(256)

inline int padded_len(int visible) { return (visible + kKvPad - 1) / kKvPad * kKvPad; }

// ggml_compute_fp32_to_bf16 (ggml-impl.h): round to nearest even, NaN forced quiet.
inline uint16_t bf16_from_f32(float f) {
    const uint32_t u = fn::f_bits(f);
    if ((u & 0x7fffffffu) > 0x7f800000u) return uint16_t((u >> 16) | 64);
    return uint16_t((u + (0x7fffu + ((u >> 16) & 1u))) >> 16);
}
inline float f32_from_bf16(uint16_t h) { return fn::bits_f(uint32_t(h) << 16); }
inline uint16_t f16_from_f32(float f) { return _cvtss_sh(f, _MM_FROUND_TO_NEAREST_INT); }
inline float f32_from_f16(uint16_t h) { return _cvtsh_ss(h); }

// ggml_vec_dot_bf16 on BF16 inputs; n is a multiple of 32.
inline float dot_bf16(const uint16_t* x, const uint16_t* w, int n) {
    float s[32] = {};
    for (int i = 0; i < n; i += 32)
        for (int l = 0; l < 32; ++l) s[l] = std::fma(f32_from_bf16(x[i + l]), f32_from_bf16(w[i + l]), s[l]);
    float c[8];
    for (int l = 0; l < 8; ++l) c[l] = (s[l] + s[l + 16]) + (s[l + 8] + s[l + 24]);
    float g[4];
    for (int l = 0; l < 4; ++l) g[l] = c[l + 4] + c[l];
    return (g[0] + g[2]) + (g[1] + g[3]);
}

// ggml_vec_dot_f32; n is a multiple of 32.
inline float dot_f32(const float* x, const float* y, int n) {
    float s[32] = {};
    for (int i = 0; i < n; i += 32)
        for (int l = 0; l < 32; ++l) s[l] = std::fma(x[i + l], y[i + l], s[l]);
    float a[8];
    for (int l = 0; l < 8; ++l) a[l] = (s[l] + s[l + 16]) + (s[l + 8] + s[l + 24]);
    float t[4];
    for (int l = 0; l < 4; ++l) t[l] = a[l] + a[l + 4];
    return (t[0] + t[1]) + (t[2] + t[3]);
}

// ggml_vec_dot_f16_f32 with x = an F16 key row, y = the F32 query; n is a multiple of 32.
inline float dot_f16_f32(const uint16_t* k, const float* q, int n) {
    float s[32] = {};
    for (int i = 0; i < n; i += 32)
        for (int l = 0; l < 32; ++l) s[l] = std::fma(f32_from_f16(k[i + l]), q[i + l], s[l]);
    float a[8];
    for (int l = 0; l < 8; ++l) a[l] = (s[l] + s[l + 8]) + (s[l + 16] + s[l + 24]);
    float r[4];
    for (int l = 0; l < 4; ++l) r[l] = a[l] + a[l + 4];
    return (r[0] + r[2]) + (r[1] + r[3]);
}

// One BF16 matrix-vector product as the oracle's MUL_MAT computes it for one position: the input rounded to BF16
// once, then one dot_bf16 per output row. w holds rows x n values, row-major (GGUF order).
inline void matvec_bf16(const float* x, const uint16_t* w, int n, int rows, float* y) {
    std::vector<uint16_t> xb(n);
    for (int i = 0; i < n; ++i) xb[i] = bf16_from_f32(x[i]);
    for (int o = 0; o < rows; ++o) y[o] = dot_bf16(xb.data(), w + size_t(o) * n, n);
}
// The F32 product (indexer.proj): no conversion of the input.
inline void matvec_f32(const float* x, const float* w, int n, int rows, float* y) {
    for (int o = 0; o < rows; ++o) y[o] = dot_f32(x, w + size_t(o) * n, n);
}

// ggml NORM on a contiguous row (eps from the graph); y may not alias x.
inline void layer_norm(const float* x, int n, float eps, float* y) {
    double sum = 0.0;
    for (int i = 0; i < n; ++i) sum += double(x[i]);
    const float mean = float(sum) / float(n);
    double var_sum = 0.0;
    int i = 0;
    for (; i + 7 < n; i += 8) {
        float sq[8];
        for (int l = 0; l < 8; ++l) {
            const float v = x[i + l] - mean;
            y[i + l] = v;
            sq[l] = v * v;
        }
        float g[4];
        for (int l = 0; l < 4; ++l) g[l] = sq[l + 4] + sq[l];
        var_sum += double((g[0] + g[2]) + (g[1] + g[3]));
    }
    for (; i < n; ++i) {
        const float v = x[i] - mean;
        y[i] = v;
        var_sum += double(v * v);
    }
    const float variance = float(var_sum / n);
    const float scale = 1.0f / std::sqrt(variance + eps);
    for (int j = 0; j < n; ++j) y[j] *= scale;
}

// The graph's NORM, MUL (weight), ADD (bias) as three separate F32 steps.
inline void layer_norm_affine(const float* x, int n, float eps, const float* w, const float* b, float* y) {
    layer_norm(x, n, eps, y);
    for (int i = 0; i < n; ++i) y[i] = y[i] * w[i];
    for (int i = 0; i < n; ++i) y[i] = y[i] + b[i];
}

// Lightning-indexer scores of one position over n_kv history rows: q holds 4 heads of 128, w the 4 head weights
// (already scaled), keys n_kv rows of 128 F16 values. The mask is 0 for rows 0 .. visible-1 and -inf after them.
inline void indexer_scores(const float* q, const float* w, const uint16_t* keys, int visible, int n_kv, float* out) {
    float kf[kIdxHead];
    const float ninf = -std::numeric_limits<float>::infinity();
    for (int j = 0; j < n_kv; ++j) {
        for (int i = 0; i < kIdxHead; ++i) kf[i] = f32_from_f16(keys[size_t(j) * kIdxHead + i]);
        float score = 0.0f;
        for (int h = 0; h < kIdxHeads; ++h) {
            const float qk = dot_f32(q + h * kIdxHead, kf, kIdxHead);
            score = std::fma(qk > 0.0f ? qk : 0.0f, w[h], score);
        }
        out[j] = score + (j < visible ? 0.0f : ninf);
    }
}

// The rows one position attends to: rows 0 .. visible-1, restricted to the indexer's choice when visible > 2,048.
// sel: the selected rows (any order), used only when visible > kTopK. Returns a byte per history row.
inline std::vector<uint8_t> allowed_rows(int visible, int n_kv, const int32_t* sel, int nsel) {
    std::vector<uint8_t> allow(n_kv, 0);
    if (visible <= kTopK) {
        for (int j = 0; j < visible; ++j) allow[j] = 1;
    } else {
        for (int i = 0; i < nsel; ++i)
            if (sel[i] >= 0 && sel[i] < visible) allow[sel[i]] = 1;
    }
    return allow;
}

// Flash attention of one position: q 16 x 256 (F32), K and V n_kv x 256 (F16), allow[j] for the rows whose mask is 0.
// out 16 x 256 (F32), head-major as the graph's kqv_out.
inline void attention(const float* q, const uint16_t* K, const uint16_t* V, const uint8_t* allow, int n_kv, float* out) {
    const float ninf = -std::numeric_limits<float>::infinity();
    for (int h = 0; h < kHeads; ++h) {
        float acc[kHead] = {};
        float S = 0.0f, M = ninf;
        for (int j = 0; j < n_kv; ++j) {
            if (!allow[j]) continue;
            float s = dot_f16_f32(K + size_t(j) * kHead, q + h * kHead, kHead);
            s = s * kScale;
            s = s + 0.0f;  // the mask value of an allowed row
            float ms = 1.0f, vs = 1.0f;
            if (s > M) {
                const float Mold = M;
                M = s;
                ms = fn::exp(Mold - M);
                for (int d = 0; d < kHead; ++d) acc[d] *= ms;
            } else {
                vs = fn::exp(s - M);
            }
            const uint16_t* v = V + size_t(j) * kHead;
            for (int d = 0; d < kHead; ++d) acc[d] = std::fma(f32_from_f16(v[d]), vs, acc[d]);
            S = std::fma(S, ms, vs);
        }
        float* o = out + h * kHead;
        if (n_kv >= kSplitFrom) {
            // ggml_flash_attn_ext_reduce_partials with one chunk: M_final = -inf, scale_old = 0, scale_new = 1
            if (S == 0.0f) {
                for (int d = 0; d < kHead; ++d) o[d] = 0.0f;
                continue;
            }
            for (int d = 0; d < kHead; ++d) o[d] = acc[d] + 0.0f;
            const float inv = 1.0f / S;
            for (int d = 0; d < kHead; ++d) o[d] *= inv;
        } else {
            const float inv = S == 0.0f ? 0.0f : 1.0f / S;
            for (int d = 0; d < kHead; ++d) o[d] = acc[d] * inv;
        }
    }
}

// The final mask of the graph's TOP_K_MASK (F16): the causal mask's value (0) at the chosen rows that are visible,
// -inf everywhere else.
inline std::vector<uint16_t> topk_mask_f16(const std::vector<uint8_t>& allow) {
    std::vector<uint16_t> m(allow.size());
    for (size_t j = 0; j < allow.size(); ++j) m[j] = allow[j] ? uint16_t(0) : uint16_t(0xfc00);
    return m;
}

}  // namespace strata::nano::attn
