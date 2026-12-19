// Independent scalar oracle for the plain AVX2 expert reduction, shared by T1 and T3.
#pragma once
#include "experts.hpp"

namespace strata::nano::xp {

// One group of four products per lane. Combine alternating blocks before the horizontal reduction.
inline float plain_ref(const uint8_t* w, const BlockQ8* x, int blocks) {
    float acc[2][8]{};
    for (int i = 0; i < blocks; ++i, w += kMxBlock) {
        const float scale = e8m0_half_ref(*w) * f16_to_f32_ref(x[i].d);
        for (int lane = 0; lane < 8; ++lane) {
            int sum = 0;
            for (int j = 4 * lane; j < 4 * lane + 4; ++j) {
                const int v = mx_code(w, j), q = x[i].qs[j];
                // AVX2 sign_epi8 negates the activation byte before widening (-128 wraps).
                sum += (v < 0 && q == -128 ? -v : v) * q;
            }
            float& v = acc[i % 2][lane];
            v = std::fma(float(sum), scale, v);
        }
    }
    for (int i = 0; i < 8; ++i) acc[0][i] += acc[1][i];
    for (int n : {4, 2, 1})
        for (int i = 0; i < n; ++i) acc[0][i] += acc[0][i + n];
    return acc[0][0];
}

inline void expert_plain_ref(const uint8_t* up, const uint8_t* down, const BlockQ8* x, float* out) {
    std::vector<float> h(kHid);
    for (int i = 0; i < kHid; ++i) h[i] = act_ref(plain_ref(up + size_t(i) * kUpRowBytes, x, kInBlocks));
    std::vector<BlockQ8> codes(kHidBlocks);
    quantize_q8_0_ref(h.data(), codes.data(), kHidBlocks);
    for (int i = 0; i < kIn; ++i) out[i] = plain_ref(down + size_t(i) * kDownRowBytes, codes.data(), kHidBlocks);
}

}  // namespace strata::nano::xp
