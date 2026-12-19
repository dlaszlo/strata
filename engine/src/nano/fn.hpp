// The scalar functions of the Nano graph, written as the oracle computes them (plan 4.3 and 4.7).
//
// The oracle is the reference's CPU backend (ggml-cpu at llama.cpp b13456). Where it calls the C library, the host
// side calls the same function of the same library; where it has its own polynomial, the polynomial is ported
// operation by operation with every fused multiply-add written out. The card side is in fn_cuda.cuh. Each routine
// is compared with the oracle over all 2^32 inputs by nano-fn-oracle (test T5) before any kernel uses it.
//
//   tanh      ggml_tanh: tanhf of the C library (unary-ops.cpp op_tanh)
//   exp       ggml_exp: expf (op_exp); also the decay of the recurrent update and the running softmax
//   sigmoid   ggml_sigmoid: 1 / (1 + expf(-x)) (op_sigmoid)
//   softplus  ggml_softplus: x > 20 ? x : log1pf(expf(x)) (op_softplus)
//   silu      ggml_silu on rows: groups of 8 from the row start use the AVX2 polynomial ggml_v_silu; the
//             remaining elements use x / (1 + expf(-x)) (vec.cpp ggml_vec_silu_f32). Nano's rows (1,536 and
//             16,896 wide) are whole groups of 8, so only silu_poly is used; silu_tail is tested for completeness.
//   relu2     the feed-forward activation relu(16 tanh(x / 16))^2 as the graph builds it: scale by 1/16, tanh,
//             scale by 16, relu, square (llama-graph.cpp build_relu_clamp and LLM_FFN_RELU_SQR), each rounded to F32.
//
// This file must be compiled without fast-math and with -ffp-contract=off (nano-host does both).
#pragma once

#include <cmath>
#include <cstdint>
#include <cstring>

namespace strata::nano::fn {

inline float bits_f(uint32_t u) { float f; std::memcpy(&f, &u, 4); return f; }
inline uint32_t f_bits(float f) { uint32_t u; std::memcpy(&u, &f, 4); return u; }

inline float tanh(float x) { return ::tanhf(x); }
inline float exp(float x) { return ::expf(x); }
inline float sigmoid(float x) { return 1.0f / (1.0f + ::expf(-x)); }
inline float softplus(float x) { return (x > 20.0f) ? x : ::log1pf(::expf(x)); }
inline float silu_tail(float x) { return x / (1.0f + ::expf(-x)); }
inline float relu2(float x) {
    float t = ::tanhf(x * 0.0625f) * 16.0f;
    t = (t > 0.0f) ? t : 0.0f;
    return t * t;
}

// ggml_v_expf (vec.h, AVX2 branch) for one lane. The vector code takes a slow path for the whole group when any
// lane has |n| > 126, but both paths give the same value for a lane with |n| <= 126, so the lane result does not
// depend on its neighbours.
inline float expf_poly(float x) {
    const float r = 0x1.8p23f;
    const float z = std::fma(x, 0x1.715476p+0f, r);
    const float n = z - r;
    const float b = std::fma(-n, 0x1.7f7d1cp-20f, std::fma(-n, 0x1.62e4p-1f, x));
    const uint32_t e = f_bits(z) << 23;
    const float k = bits_f(e + f_bits(1.0f));
    const bool c = std::fabs(n) > 126.0f;
    const float u = b * b;
    const float j = std::fma(std::fma(std::fma(0x1.0e4020p-7f, b, 0x1.573e2ep-5f), u,
                                      std::fma(0x1.555e66p-3f, b, 0x1.fffdb6p-2f)),
                             u, 0x1.ffffecp-1f * b);
    if (!c) return std::fma(j, k, k);
    const uint32_t g = (n <= 0.0f) ? 0x82000000u : 0u;
    const float s1 = bits_f(g + 0x7f000000u);
    const float s2 = bits_f(e - g);
    if (std::fabs(n) > 192.0f) return s1 * s1;
    return std::fma(s2, j, s2) * s1;
}

// ggml_v_silu for one lane: x / (1 + ggml_v_expf(0 - x)).
inline float silu_poly(float x) {
    const float neg = 0.0f - x;
    return x / (1.0f + expf_poly(neg));
}

}  // namespace strata::nano::fn
