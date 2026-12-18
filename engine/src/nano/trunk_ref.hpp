// Host versions of Nano's trunk operators in the oracle's order (plan 4.3), one function per operator of step 3: the
// stream read, mix and write, the RMS normalisation, the BF16 and F32 products, the recurrent mixer, the activation, and
// the output step. They are the reference the card kernels are compared with (test T1 replays them on the oracle's
// recorded inputs first, so that a disagreement between card and oracle can be told apart from one in this file).
//
// The oracle is ggml-cpu of llama.cpp b13456 built for AVX2 with FMA, one thread, one position per decode. Its order,
// operator by operator (all read in the reference's source; the fusions the compiler made were settled by T1 on the
// recorded rows, see the comments at each place):
//   BF16 product   input rounded to BF16 (nearest even, ggml_compute_fp32_to_bf16); 32 sums by position mod 32, each
//                  sum = fma(x, w, sum) (vec.cpp ggml_vec_dot_bf16, AVX2 branch, contracted by the compiler); combined
//                  (s[l] + s[l+16]) + (s[l+8] + s[l+24]) for l < 8, then t[m] = s[m] + s[m+4], then
//                  (t[0] + t[2]) + (t[1] + t[3])  ("16, 8, 4, 2, 1").
//   F32 product    n a multiple of 32: 32 sums by position mod 32 with fma (ggml_vec_dot_f32), combined
//                  (s[l] + s[l+16]) + (s[l+8] + s[l+24]), then t[m] = s[m] + s[m+4], then (t[0] + t[1]) + (t[2] + t[3])
//                  (GGML_F32x8_REDUCE: two horizontal adds, "16, 8, 4, 1, 2"). n below 32 (the stream products, n = 3
//                  and 1): a float sum from +0 over the elements in order, sum = fma(x, y, sum).
//   RMS norm       squares in F32, added one by one in double; mean = float(sum / n); scale = 1 / sqrtf(mean + eps);
//                  y = x * scale, then a separate multiplication by the weight (the graph's MUL node).
//   convolution    ssm_conv: sum = 0; sum += x[t] * w[t] over the four positions, a product and an add each (the
//                  compiler did not contract this loop; T1 on the recorded rows decided it against the fused form)
//   activation     relu(16 tanh(x / 16))^2, each step rounded (fn::relu2); the BF16 product after it rounds again.
#pragma once

#include "fn.hpp"

#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

namespace strata::nano::ref {

inline uint16_t to_bf16(float s) {
    uint32_t u;
    std::memcpy(&u, &s, 4);
    if ((u & 0x7fffffffu) > 0x7f800000u) return uint16_t((u >> 16) | 64);
    return uint16_t((u + (0x7fffu + ((u >> 16) & 1u))) >> 16);
}
inline float from_bf16(uint16_t h) {
    const uint32_t u = uint32_t(h) << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

// the 32 partial sums of a row, combined as ggml_vec_dot_bf16 (AVX2) does
inline float combine_bf16(const float* s) {
    float t8[8];
    for (int l = 0; l < 8; ++l) t8[l] = (s[l] + s[l + 16]) + (s[l + 8] + s[l + 24]);
    float g[4];
    for (int m = 0; m < 4; ++m) g[m] = t8[m] + t8[m + 4];
    return (g[0] + g[2]) + (g[1] + g[3]);
}
// the same for ggml_vec_dot_f32 (GGML_F32x8_REDUCE)
inline float combine_f32(const float* s) {
    float t8[8];
    for (int l = 0; l < 8; ++l) t8[l] = (s[l] + s[l + 16]) + (s[l + 8] + s[l + 24]);
    float g[4];
    for (int m = 0; m < 4; ++m) g[m] = t8[m] + t8[m + 4];
    return (g[0] + g[1]) + (g[2] + g[3]);
}

// One output of a BF16 product: w is the weight row, x the input already rounded to BF16; n a multiple of 32.
inline float dot_bf16(const uint16_t* w, const uint16_t* x, int n) {
    float s[32] = {};
    for (int i = 0; i < n; ++i) s[i & 31] = std::fma(from_bf16(x[i]), from_bf16(w[i]), s[i & 31]);
    return combine_bf16(s);
}
// y[o] for o < rows: the BF16 product of a row-major matrix (rows x n) with the F32 input x
inline void gemv_bf16(const uint16_t* w, int rows, int n, const float* x, float* y) {
    std::vector<uint16_t> xb(n);
    for (int i = 0; i < n; ++i) xb[i] = to_bf16(x[i]);
    for (int o = 0; o < rows; ++o) y[o] = dot_bf16(w + size_t(o) * n, xb.data(), n);
}
// n a multiple of 32
inline float dot_f32(const float* x, const float* y, int n) {
    float s[32] = {};
    for (int i = 0; i < n; ++i) s[i & 31] = std::fma(x[i], y[i], s[i & 31]);
    return combine_f32(s);
}
// n below 32: the leftover loop from +0
inline float dot_f32_short(const float* x, const float* y, int n) {
    float s = 0.0f;
    for (int i = 0; i < n; ++i) s = std::fma(x[i], y[i], s);
    return s;
}

// RMS normalisation of n values without the weight: y = x * scale
inline void rms_norm(const float* x, int n, float eps, float* y) {
    double sum = 0.0;
    for (int i = 0; i < n; ++i) sum += double(x[i] * x[i]);
    const float mean = float(sum / double(n));
    const float scale = 1.0f / std::sqrt(mean + eps);
    for (int i = 0; i < n; ++i) y[i] = x[i] * scale;
}

constexpr int W = 3072;
constexpr float kEpsNorm = 1e-5f;                 // nemochonk.attention.layer_norm_rms_epsilon
constexpr float kEpsRec = 1e-6f / 128.0f;         // the recurrent mixer's query and key norm (models.h)

// Stream read: a[j] = sum over the three streams with the read weights (MUL_MAT, n = 3), then the norm and its weight.
// Streams are laid out as the oracle holds them: s[j * 3 + r].
inline void stream_read_norm(const float* s, const float* read_w, const float* norm_w, float* a, float* x) {
    for (int j = 0; j < W; ++j) a[j] = dot_f32_short(read_w, s + j * 3, 3);
    rms_norm(a, W, kEpsNorm, x);
    for (int j = 0; j < W; ++j) x[j] = x[j] * norm_w[j];
}
// Stream write: out[j*3 + r] = mix(s)[j][r] + write_w[r] * y[j]  (two MUL_MATs, n = 3 and n = 1, and an ADD)
inline void stream_write(const float* s, const float* mix, const float* write_w, const float* y, float* mixed,
                         float* written, float* out) {
    for (int j = 0; j < W; ++j)
        for (int r = 0; r < 3; ++r) {
            mixed[j * 3 + r] = dot_f32_short(mix + r * 3, s + j * 3, 3);
            written[j * 3 + r] = dot_f32_short(write_w + r, y + j, 1);
            out[j * 3 + r] = mixed[j * 3 + r] + written[j * 3 + r];
        }
}

// The feed-forward activation of n values (fn::relu2 is the graph's SCALE, TANH, SCALE, RELU, SQR)
inline void relu2(const float* h, int n, float* a) {
    for (int i = 0; i < n; ++i) a[i] = fn::relu2(h[i]);
}

// ---------------------------------------------------------------------------------------------- recurrent mixer
struct Rec {
    static constexpr int H = 24, K = 128, V = 64, U = 3, C = 16896;
    static constexpr int q0 = 0, k0 = H * K, v0 = H * K + U * H * K;    // channel offsets of q, k (u, h, i), v (u, h, j)
};

// One position of the recurrent mixer, from the projections to the gated, normalised output (1,536 values).
//   proj      q, k, v (16,896 channels, the CONCAT of the three products), in the oracle's channel order
//   gate      attn_gate product (1,536), alpha (24), beta (72) products
//   conv      3 x 16,896 conv history in the cache's order (channel c: conv[c * 3 + t], oldest first); updated
//   state     24 heads x 128 x 128 (head h, value row j, key i: state[h * 16384 + j * 128 + i]); updated in place.
//             Rows j >= 64 stay zero from a zero start; they are kept so the layout equals the cache's.
// Intermediate results are written to the optional `trace` pointers in the oracle's node layouts.
struct RecTrace {
    float* conv_out = nullptr;   // SSM_CONV, 16,896
    float* silu = nullptr;       // SILU, 16,896
    float* attn = nullptr;       // GATED_DELTA_NET attention part, 3 x 3,072 (token t, head h, row j)
    float* gated = nullptr;      // o * silu(gate), 1,536
};
inline void recurrent(const float* proj, const float* gate, const float* alpha, const float* beta_in, float* conv,
                      float* state, const float* conv_w, const float* dt_bias, const float* ssm_a, const float* ssm_norm,
                      float* y, RecTrace tr = {}) {
    using R = Rec;
    std::vector<float> xc(R::C), xs(R::C);
    for (int c = 0; c < R::C; ++c) {
        const float in[4] = {conv[c * 3], conv[c * 3 + 1], conv[c * 3 + 2], proj[c]};
        float s = 0.0f;
        for (int t = 0; t < 4; ++t) s = s + in[t] * conv_w[c * 4 + t];   // not contracted in the oracle (T1)
        xc[c] = s;
        conv[c * 3] = in[1];
        conv[c * 3 + 1] = in[2];
        conv[c * 3 + 2] = in[3];
    }
    for (int c = 0; c < R::C; ++c) xs[c] = fn::silu_poly(xc[c]);
    if (tr.conv_out) std::memcpy(tr.conv_out, xc.data(), sizeof(float) * R::C);
    if (tr.silu) std::memcpy(tr.silu, xs.data(), sizeof(float) * R::C);
    const float kscale = 1.0f / std::sqrt(float(R::K));      // the graph's SCALE after the q and k norms
    std::vector<float> q(R::H * R::K), k(R::U * R::H * R::K);
    for (int h = 0; h < R::H; ++h) {
        rms_norm(&xs[R::q0 + h * R::K], R::K, kEpsRec, &q[h * R::K]);
        for (int i = 0; i < R::K; ++i) q[h * R::K + i] = q[h * R::K + i] * kscale;
    }
    for (int u = 0; u < R::U; ++u)
        for (int h = 0; h < R::H; ++h) {
            float* kk = &k[(u * R::H + h) * R::K];
            rms_norm(&xs[R::k0 + (u * R::H + h) * R::K], R::K, kEpsRec, kk);
            for (int i = 0; i < R::K; ++i) kk[i] = kk[i] * kscale;
        }
    float g[R::H], beta[R::U * R::H];
    for (int h = 0; h < R::H; ++h) g[h] = fn::softplus(alpha[h] + dt_bias[h]) * ssm_a[h];
    for (int i = 0; i < R::U * R::H; ++i) beta[i] = fn::sigmoid(beta_in[i]);
    const float oscale = 1.0f / std::sqrt(float(R::K));      // GATED_DELTA_NET's own scale
    std::vector<float> o(R::H * R::V);
    for (int h = 0; h < R::H; ++h) {
        float* S = state + size_t(h) * R::K * R::K;
        const float d = fn::exp(g[h]);
        for (int e = 0; e < R::K * R::K; ++e) S[e] = S[e] * d;
        for (int u = 0; u < R::U; ++u) {
            const float* kk = &k[(u * R::H + h) * R::K];
            float vrow[R::K] = {};
            for (int j = 0; j < R::V; ++j) vrow[j] = xs[R::v0 + (u * R::H + h) * R::V + j];
            const float b = beta[u * R::H + h];
            float delta[R::K];
            for (int j = 0; j < R::K; ++j) delta[j] = (vrow[j] - dot_f32(S + j * R::K, kk, R::K)) * b;
            for (int j = 0; j < R::K; ++j)
                for (int i = 0; i < R::K; ++i) S[j * R::K + i] = std::fma(kk[i], delta[j], S[j * R::K + i]);
            if (tr.attn) {   // the oracle reads out after every sub-step; the query is zero for the first two
                for (int j = 0; j < R::K; ++j) {
                    float z[R::K] = {};
                    tr.attn[u * R::H * R::K + h * R::K + j] =
                        (u == R::U - 1 ? dot_f32(S + j * R::K, &q[h * R::K], R::K) : dot_f32(S + j * R::K, z, R::K)) * oscale;
                }
            }
        }
        for (int j = 0; j < R::V; ++j) o[h * R::V + j] = dot_f32(S + j * R::K, &q[h * R::K], R::K) * oscale;
    }
    std::vector<float> gt(R::H * R::V);
    for (int i = 0; i < R::H * R::V; ++i) gt[i] = o[i] * fn::silu_poly(gate[i]);
    if (tr.gated) std::memcpy(tr.gated, gt.data(), sizeof(float) * R::H * R::V);
    for (int h = 0; h < R::H; ++h) rms_norm(&gt[h * R::V], R::V, kEpsNorm, &y[h * R::V]);
    for (int i = 0; i < R::H * R::V; ++i) y[i] = y[i] * ssm_norm[i];
}

}  // namespace strata::nano::ref
