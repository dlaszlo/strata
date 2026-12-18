// The router and the combination of the ten expert results of Mistral 5 Nano, host specification (plan R4 4.3,
// 4.6; reference src/llama-graph.cpp build_moe_ffn and src/models/nemochonk.cpp build_moe).
//
//   logits    ffn_gate_inp (F32, 512 rows x 3072) times the routed input, one ggml_vec_dot_f32 per row: four 8-lane
//             sums with fused multiply-adds over the row in steps of 32, combined x0+x2, x1+x3, x0+x1, then the
//             two 128-bit halves, then two horizontal adds (ggml-cpu/vec.cpp:11, simd-mappings.h GGML_F32x8_REDUCE)
//   probs     sigmoid of each logit (fn::sigmoid, the oracle's 1 / (1 + expf(-x)))
//   select    probs + exp_probs_b, for the selection only; the ten best by a full std::sort, descending (ties: the
//             library's order, select.hpp)
//   weights   the unbiased probs of the ten picks; their sum in double, rounded to F32 (ggml_vec_sum_f32); the sum
//             clamped as MAX(MIN(sum, inf), 6.103515625e-5); each weight divided by it; then times 3.16
//   combine   each expert's result row times its weight, then added in rank order from rank zero:
//             ((y0 w0 + y1 w1) + y2 w2) + ... (ggml_mul, then a chain of ggml_add)
#pragma once

#include "experts.hpp"
#include "fn.hpp"
#include "select.hpp"

#include <cmath>
#include <cstdint>
#include <limits>

namespace strata::nano::router {

constexpr int kWidth = 3072;
constexpr int kExperts = xp::kExperts;
constexpr int kUsed = xp::kUsed;
constexpr float kWeightsScale = 3.16f;
constexpr float kSumFloor = 6.103515625e-5f;

// ggml_vec_dot_f32 on an AVX2 build, for n a multiple of 32 (the router's 3,072). Scalar, fused multiply-adds
// written out; the lane structure is the vector code's.
inline float dot_f32(const float* w, const float* x, int n) {
    float s[4][8] = {};
    for (int i = 0; i < n; i += 32)
        for (int j = 0; j < 4; ++j)
            for (int l = 0; l < 8; ++l) s[j][l] = std::fma(w[i + 8 * j + l], x[i + 8 * j + l], s[j][l]);
    for (int l = 0; l < 8; ++l) { s[0][l] = s[0][l] + s[2][l]; s[1][l] = s[1][l] + s[3][l]; }
    for (int l = 0; l < 8; ++l) s[0][l] = s[0][l] + s[1][l];
    float t0[4];
    for (int l = 0; l < 4; ++l) t0[l] = s[0][l] + s[0][l + 4];
    return (t0[0] + t0[1]) + (t0[2] + t0[3]);
}

// Picks and weights from the probabilities and the selection scores of one row.
inline void finish(const float* probs, const float* sel, int32_t* picks, float* weights) {
    select::router_topk(sel, kExperts, kUsed, picks);
    double sum = 0.0;
    for (int k = 0; k < kUsed; ++k) sum += double(probs[picks[k]]);
    float s = float(sum);
    s = s < std::numeric_limits<float>::infinity() ? s : std::numeric_limits<float>::infinity();  // MIN(s, inf)
    s = s > kSumFloor ? s : kSumFloor;                                                            // MAX(., floor)
    for (int k = 0; k < kUsed; ++k) weights[k] = (probs[picks[k]] / s) * kWeightsScale;
}

// The host fallback for the card router's flagged rows (plan 4.6): rows x 512 probs and scores, rows x 10 picks and
// weights, rows tie flags. A flagged row's picks and weights are replaced by the oracle's sort; returns the number of
// rows replayed. Every consumer of the card router's picks runs this before the picks are used.
inline int replay_ties(int rows, const float* probs, const float* sel, int32_t* picks, float* weights, const int32_t* tie) {
    int n = 0;
    for (int r = 0; r < rows; ++r)
        if (tie[r]) {
            finish(probs + size_t(r) * kExperts, sel + size_t(r) * kExperts, picks + size_t(r) * kUsed, weights + size_t(r) * kUsed);
            ++n;
        }
    return n;
}

// The whole router for one row. W: 512 x 3072 (row e at W + e * 3072), bias: 512.
// x: 3072 F32, the routed input exactly as the oracle holds it: the F32 product of the RMS norm and
// ffn_pre_exp_norm (the node both ffn_gate_inp and ffn_latent_down read), NOT the BF16-rounded copy the latent
// projection makes of it. Rounding x to BF16 first changes the logits (nano-router-t1 checks the node identity).
inline void route(const float* W, const float* bias, const float* x, float* logits, float* probs, float* sel,
                  int32_t* picks, float* weights) {
    for (int e = 0; e < kExperts; ++e) {
        logits[e] = dot_f32(W + size_t(e) * kWidth, x, kWidth);
        probs[e] = fn::sigmoid(logits[e]);
        sel[e] = probs[e] + bias[e];
    }
    finish(probs, sel, picks, weights);
}

// rows: 10 result rows of 768 (rank order); weights: 10. out: 768.
inline void combine(const float* rows, const float* weights, float* out) {
    for (int i = 0; i < xp::kIn; ++i) {
        float acc = rows[i] * weights[0];
        for (int k = 1; k < kUsed; ++k) acc = acc + rows[size_t(k) * xp::kIn + size_t(i)] * weights[k];
        out[i] = acc;
    }
}

}  // namespace strata::nano::router
