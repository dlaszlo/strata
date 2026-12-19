// Card versions of the functions of fn.hpp. Compiled without fast-math and with -fmad=false: every rounding step is
// an explicit intrinsic, so the compiler can neither fuse nor reorder it.
//
// The C library's tanhf and log1pf are correctly rounded in glibc 2.41 and later (one result per input), so a
// computation in double precision rounded once to float returns the same value wherever the double result is not
// within its own error of a rounding boundary. glibc's expf is not correctly rounded (its error bound is about
// 0.502 ULP; a correctly rounded exp differs from it on 170,648 inputs), so exp() below is a port of glibc's own
// algorithm (sysdeps/ieee754/flt-32/e_expf.c: k/32 table, cubic in double precision) with the multiply-adds fused
// the way the library's FMA build runs them on an AVX2 machine. Whether these forms equal the oracle for every input
// is not argued here: nano-fn-oracle compares them over all 2^32 inputs (test T5), and an input where they differ is
// listed by the test, never waved through.
#pragma once

#include <cstdint>

namespace strata::nano::fn_cuda {

__device__ __forceinline__ float tanh(float x) { return __double2float_rn(::tanh(double(x))); }
// 2^(i/32) as double bits, minus i << 47 (the exponent part that ki adds back)
__constant__ unsigned long long kExp2Tab[32] = {0x3ff0000000000000ull, 0x3fefd9b0d3158574ull, 0x3fefb5586cf9890full, 0x3fef9301d0125b51ull, 0x3fef72b83c7d517bull, 0x3fef54873168b9aaull, 0x3fef387a6e756238ull, 0x3fef1e9df51fdee1ull, 0x3fef06fe0a31b715ull, 0x3feef1a7373aa9cbull, 0x3feedea64c123422ull, 0x3feece086061892dull, 0x3feebfdad5362a27ull, 0x3feeb42b569d4f82ull, 0x3feeab07dd485429ull, 0x3feea47eb03a5585ull, 0x3feea09e667f3bcdull, 0x3fee9f75e8ec5f74ull, 0x3feea11473eb0187ull, 0x3feea589994cce13ull, 0x3feeace5422aa0dbull, 0x3feeb737b0cdc5e5ull, 0x3feec49182a3f090ull, 0x3feed503b23e255dull, 0x3feee89f995ad3adull, 0x3feeff76f2fb5e47ull, 0x3fef199bdd85529cull, 0x3fef3720dcef9069ull, 0x3fef5818dcfba487ull, 0x3fef7c97337b9b5full, 0x3fefa4afa2a490daull, 0x3fefd0765b6e4540ull};

__device__ __forceinline__ float exp(float x) {
    const uint32_t abstop = (__float_as_uint(x) >> 20) & 0x7ff;
    if (abstop >= 0x42b) {                                      // |x| >= 88 or NaN
        if (__float_as_uint(x) == 0xff800000u) return 0.0f;
        if (abstop >= 0x7f8) return __fadd_rn(x, x);
        if (x > 0x1.62e42ep6f) return __int_as_float(0x7f800000);
        if (x < -0x1.9fe368p6f) return 0.0f;
    }
    const double inv_ln2_n = 0x1.71547652b82fep+0 * 32, shift = 0x1.8p+52;
    const double xd = double(x);
    double kd = __fma_rn(inv_ln2_n, xd, shift);
    const unsigned long long ki = __double_as_longlong(kd);
    kd = __dsub_rn(kd, shift);
    const double r = __fma_rn(inv_ln2_n, xd, -kd);
    const double s = __longlong_as_double(kExp2Tab[ki % 32] + (ki << 47));
    const double z = __fma_rn(0x1.c6af84b912394p-5 / 32 / 32 / 32, r, 0x1.ebfce50fac4f3p-3 / 32 / 32);
    const double r2 = __dmul_rn(r, r);
    double y = __fma_rn(0x1.62e42ff0c52d6p-1 / 32, r, 1.0);
    y = __fma_rn(z, r2, y);
    return __double2float_rn(__dmul_rn(y, s));
}
__device__ __forceinline__ float sigmoid(float x) { return __fdiv_rn(1.0f, __fadd_rn(1.0f, exp(-x))); }
// glibc's log1pf (CORE-MATH, correctly rounded). log1p in double precision rounded once to float equals it except
// where the double result lands exactly on a float midpoint and ties-to-even picks the wrong side; over the inputs
// softplus gives it (expf of every float) T5 found two such y, listed here with glibc's results, as CORE-MATH itself
// lists its hard cases.
__device__ __forceinline__ float log1p(float y) {
    const uint32_t b = __float_as_uint(y);
    if (b == 0x3efd81adu) return __uint_as_float(0x3ecdeee1u);
    if (b == 0x3710001bu) return __uint_as_float(0x370ffff3u);
    return __double2float_rn(::log1p(double(y)));
}
__device__ __forceinline__ float softplus(float x) { return (x > 20.0f) ? x : log1p(exp(x)); }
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
