// Card versions of the functions of fn.hpp. Compiled without fast-math and with -fmad=false: every rounding step is
// an explicit intrinsic, so the compiler can neither fuse nor reorder it.
//
// The C library's tanhf and log1pf are correctly rounded in glibc 2.41 and later (one result per input), so a
// computation in double precision rounded once to float returns the same value wherever the double result is not
// within its own error of a rounding boundary. glibc's expf is not correctly rounded (its error bound is about
// 0.502 ULP); the double-precision form equals it where both round the same way. Whether these forms equal the
// oracle for every input is not argued here: nano-fn-oracle compares them over all 2^32 inputs (test T5), and an
// input where they differ is listed by the test, never waved through.
#pragma once

#include <cstdint>

namespace strata::nano::fn_cuda {

__device__ __forceinline__ float tanh(float x) { return __double2float_rn(::tanh(double(x))); }
__device__ __forceinline__ float exp(float x) { return __double2float_rn(::exp(double(x))); }
__device__ __forceinline__ float sigmoid(float x) { return __fdiv_rn(1.0f, __fadd_rn(1.0f, exp(-x))); }
__device__ __forceinline__ float softplus(float x) {
    return (x > 20.0f) ? x : __double2float_rn(::log1p(double(exp(x))));
}
__device__ __forceinline__ float silu_tail(float x) { return __fdiv_rn(x, __fadd_rn(1.0f, exp(-x))); }
__device__ __forceinline__ float relu2(float x) {
    float t = __fmul_rn(tanh(__fmul_rn(x, 0.0625f)), 16.0f);
    t = (t > 0.0f) ? t : 0.0f;
    return __fmul_rn(t, t);
}

__device__ __forceinline__ float expf_poly(float x) {
    const float r = 0x1.8p23f;
    const float z = __fmaf_rn(x, 0x1.715476p+0f, r);
    const float n = __fsub_rn(z, r);
    const float b = __fmaf_rn(-n, 0x1.7f7d1cp-20f, __fmaf_rn(-n, 0x1.62e4p-1f, x));
    const uint32_t e = __float_as_uint(z) << 23;
    const float k = __uint_as_float(e + __float_as_uint(1.0f));
    const bool c = fabsf(n) > 126.0f;
    const float u = __fmul_rn(b, b);
    const float j = __fmaf_rn(__fmaf_rn(__fmaf_rn(0x1.0e4020p-7f, b, 0x1.573e2ep-5f), u,
                                        __fmaf_rn(0x1.555e66p-3f, b, 0x1.fffdb6p-2f)),
                              u, __fmul_rn(0x1.ffffecp-1f, b));
    if (!c) return __fmaf_rn(j, k, k);
    const uint32_t g = (n <= 0.0f) ? 0x82000000u : 0u;
    const float s1 = __uint_as_float(g + 0x7f000000u);
    const float s2 = __uint_as_float(e - g);
    if (fabsf(n) > 192.0f) return __fmul_rn(s1, s1);
    return __fmul_rn(__fmaf_rn(s2, j, s2), s1);
}

__device__ __forceinline__ float silu_poly(float x) {
    return __fdiv_rn(x, __fadd_rn(1.0f, expf_poly(__fsub_rn(0.0f, x))));
}

}  // namespace strata::nano::fn_cuda
