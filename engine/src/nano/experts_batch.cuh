// Prompt-only plain experts. Each group consists of four (full slot << 16 | original pair) entries for one
// expert. The first is valid. A short group ends with pair IDs 0xffff. Only local full slots are listed.
#pragma once

#include "experts_plain.cuh"

namespace strata::nano::xp::cuda {

namespace batch {

constexpr int kPairs = 4;
constexpr int kRows = 32;                  // one hidden Q8_0 block or 32 down outputs
constexpr int kThreads = kRows * 16;       // one half warp per output row
constexpr int kStage = kThreads / kPairs;
constexpr int kPad = 0xffff;

template <int NB>
struct Codes {
    uint2 words[NB * 8];   // four int8 codes and a byte mask for sign_epi8's -128 exception
    float d[NB];
};

// Each quarter of the CTA stages one input. Q8_0's 34-byte stride guarantees two-byte alignment only.
template <int NB>
__device__ __forceinline__ void stage(Codes<NB>& c, const uint8_t* input, int i) {
    static_assert(kQ8Bytes == 34 && NB <= kStage);
    const auto* src = reinterpret_cast<const uint16_t*>(input);
    if (i < NB) c.d[i] = f16_bits_to_f32(src[17 * i]);
#pragma unroll
    for (int j = i; j < NB * 8; j += kStage) {
        const int offset = 17 * (j / 8) + 1 + 2 * (j % 8);
        const uint32_t y = uint32_t(src[offset]) | (uint32_t(src[offset + 1]) << 16);
        c.words[j] = make_uint2(y, __vcmpeq4(y, 0x80808080u));
    }
}

// The same even/odd blocks and lane sums as plain_dot. Each weight unpack and scale serves four independent
// accumulators. For the AVX2 wrap case, select the magnitude in just those bytes whose input code is -128.
template <int NB>
__device__ __forceinline__ void dot(const uint8_t* __restrict__ row, const Codes<NB>* codes, float* acc) {
    static_assert(kMxBlock == 17 && NB % 4 == 0);
    const int a = (threadIdx.x >> 3) & 1, j = threadIdx.x & 7, k = j & 3;
#pragma unroll 2
    for (int i = 0; i < NB; i += 2) {
        const int ib = i + a, off = ib & 3;
        const auto* words = reinterpret_cast<const uint32_t*>(row + ib * kMxBlock - off);
        const uint32_t v = __ldg(words + (j < 5 ? j : 0));
        const uint32_t lo = __shfl_sync(kFull, v, k, 8), hi = __shfl_sync(kFull, v, k + 1, 8);
        const uint32_t q = __funnelshift_rc(lo, hi, 8 * (off + 1));
        const float scale = e8m0_half(uint8_t(__shfl_sync(kFull, v, 0, 8) >> (8 * off)));

        // Pack four magnitude indices into two selector bytes for the same tables as mx_lut4.
        const uint32_t nib = (q >> (j & 4)) & 0x0f0f0f0fu;
        const uint32_t t = nib & 0x07070707u;
        const uint32_t s = __byte_perm(t | (t >> 4), 0, 0x4420);
        const uint32_t mag = __byte_perm(0x03020100u, 0x0c080604u, s);
        const uint32_t neg = __byte_perm(0xfdfeff00u, 0xf4f8fafcu, s);
        const uint32_t sign = ((nib >> 3) & 0x01010101u) * 255u;
        const uint32_t flip = (mag ^ neg) & sign;
#pragma unroll
        for (int z = 0; z < kPairs; ++z) {
            const uint2 y = codes[z].words[8 * ib + j];
            const uint32_t w = mag ^ (flip & ~y.y);
            const int sum = __dp4a(int(w), int(y.x), 0);
            const float d = __fmul_rn(codes[z].d[ib], scale);
            acc[z] = __fmaf_rn(d, __int2float_rn(sum), acc[z]);
        }
    }
#pragma unroll
    for (int offset = 8; offset; offset >>= 1)
#pragma unroll
        for (int z = 0; z < kPairs; ++z)
            acc[z] = __fadd_rn(acc[z], __shfl_down_sync(kFull, acc[z], offset));
}

template <bool Up>
__global__ void __launch_bounds__(kThreads, 2) product(Bank bank, const uint32_t* __restrict__ list,
                                                       const uint8_t* __restrict__ input, uint8_t* __restrict__ hid,
                                                       float* __restrict__ out) {
    constexpr int NB = Up ? kInBlocks : kHidBlocks;
    __shared__ Codes<NB> codes[kPairs];
    const uint32_t* group = list + blockIdx.y * kPairs;
    const uint32_t first = group[0];
    const int z = threadIdx.x / kStage;
    const int id = group[z] & kPad;
    // Keep every lane in the dot for short groups. Padded entries duplicate a valid input but never store a result.
    const int p = id == kPad ? int(first & kPad) : id;
    stage(codes[z], input + size_t(Up ? p / kUsed : p) * NB * kQ8Bytes, threadIdx.x % kStage);
    const int i = threadIdx.x / 16, row = blockIdx.x * kRows + i;
    const uint8_t* W = full_slot(bank, first >> 16) + (Up ? 0 : kMatrixBytes);
    __syncthreads();
    float acc[kPairs] = {};
    dot(W + size_t(row) * NB * kMxBlock, codes, acc);
    if constexpr (Up) {
        __shared__ float y[kPairs][kRows];
        if ((threadIdx.x & 15) == 0) {
#pragma unroll
            for (int t = 0; t < kPairs; ++t) y[t][i] = acc[t];
        }
        __syncthreads();
        const int warp = threadIdx.x / 32, lane = threadIdx.x & 31;
        if (warp < kPairs) {
            const int pair = group[warp] & kPad;
            if (pair != kPad) {
                const float v = y[warp][lane];
                const float act = v > 0.f ? fn_cuda::relu2(v) : 0.f;
                code_block_warp(act, hid + (size_t(pair) * kHidBlocks + blockIdx.x) * kQ8Bytes, lane);
            }
        }
    } else if ((threadIdx.x & 15) == 0) {
#pragma unroll
        for (int t = 0; t < kPairs; ++t) {
            const int pair = group[t] & kPad;
            if (pair != kPad) out[size_t(pair) * kIn + row] = acc[t];
        }
    }
}

}  // namespace batch

inline void launch_plain_batch(Bank bank, const uint32_t* list, int groups, const uint8_t* latent, uint8_t* hid,
                               float* out, cudaStream_t st) {
    if (groups < 1) return;
    batch::product<true><<<dim3(kHid / batch::kRows, groups), batch::kThreads, 0, st>>>(
        bank, list, latent, hid, nullptr);
    batch::product<false><<<dim3(kIn / batch::kRows, groups), batch::kThreads, 0, st>>>(
        bank, list, hid, nullptr, out);
}

}  // namespace strata::nano::xp::cuda
