// The trunk's stream write of one feature (plan R4 1.3; spec NANO-STEP6-JOIN-SPEC-ASTRA.md section 2, shared
// operations): out[q] = dot3(mix[q], s) + fma(write_w[q], f, +0) for the three streams q, each dot from +0 with
// explicit fused multiply-adds, then one rounded add. One device body for every kernel that writes streams (the
// trunk's epilogues in trunk_kernels.cuh, the attention mixer's output projection in its fused form in attn.cu), so
// the order cannot drift between them. Compiled with -fmad=false and without fast math.
#pragma once

namespace strata::nano::kern {

// s, out: the feature's three stream values (s[q], out[q]); dbg_m, dbg_w (optional): the mix and the write term
__device__ __forceinline__ void stream_write_one(const float* s, const float* mix, const float* write_w, float f,
                                                 float* out, float* dbg_m = nullptr, float* dbg_w = nullptr) {
    const float s0 = s[0], s1 = s[1], s2 = s[2];
#pragma unroll
    for (int q = 0; q < 3; ++q) {
        float m = 0.0f;
        m = __fmaf_rn(mix[q * 3 + 0], s0, m);
        m = __fmaf_rn(mix[q * 3 + 1], s1, m);
        m = __fmaf_rn(mix[q * 3 + 2], s2, m);
        const float w = __fmaf_rn(write_w[q], f, 0.0f);
        if (dbg_m) dbg_m[q] = m;
        if (dbg_w) dbg_w[q] = w;
        out[q] = __fadd_rn(m, w);
    }
}

}  // namespace strata::nano::kern
