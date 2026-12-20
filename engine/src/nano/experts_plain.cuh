// Routed experts on a card in the plain arithmetic of the CPU control (xp::cpu::Options::plain_avx2): every product is
// Strata's AVX2 MXFP4 x Q8_0 dot (quant x86/x86_dots.inc dot_mxfp4_q8_0, the oracle's ggml-cpu form) bit for bit,
// instead of the block-sum steps of experts_cuda.cuh. Used by both plain-card schedules.
//
// The AVX2 dot, per output (n = 768 or 4,096, an even number of blocks, so its scalar tail never runs):
//   two accumulators of 8 lanes, accum1 for even blocks, accum2 for odd blocks, in block order;
//   lane j of block ib holds the integer sum of elements 4j .. 4j+3 (j < 4: the low nibbles of code bytes 4j .. 4j+3;
//   j >= 4: the high nibbles of code bytes 4(j-4) .. +3), from _mm256_maddubs_epi16(|x|, sign(y, x)) and
//   _mm256_madd_epi16(., 1); sign_epi8 negates y where x < 0, and -(-128) stays -128, so a code of -128 against a
//   negative weight value v gives -128 |v| (not +128 |v|): kept exactly here;
//   accum = fma(h2f(y.d) * e8m0_half(x.e), float(isum), accum)   (one rounding for the product of the scales);
//   v = accum1 + accum2; result = ((v0 + v4) + (v2 + v6)) + ((v1 + v5) + (v3 + v7))   (hsum_float_8).
// Every float step is an explicit rounding intrinsic, so the result does not depend on -fmad.
//
// The activation and its coding are k_up's (relu2 above zero, then the reference's quantize_row_q8_0), which already
// equal xp::cpu::activate<Act::Skip> and xp::cpu::quantize_q8_0 bit for bit.
//
// Placement: full slots only. A pair computes on this card when its home is this card's full slot (Place Card0 for
// bank.card 0, Card1 for bank.card 1); every other pair returns at once and its output bytes stay as they were. A
// half-resident pair whose up executor is this card is not computed: when half_out is not null, the F16 scale of
// each of its 128 blocks there is set to NaN (0x7E00), so a placement with half slots fails loudly instead of reading
// stale codes (the join refuses half slots for the plain card path). half_out may be null.
//
// Like experts_cuda.cuh this header defines kernels: include it from one translation unit per target.
#pragma once

#include "experts_cuda.cuh"

namespace strata::nano::xp::cuda {

constexpr uint16_t kPlainHalfPoison = 0x7E00;  // F16 NaN
constexpr int kPlainUpRows = 32;               // up rows per CTA (one hidden block)
constexpr int kPlainDownRows = 16;             // down rows per CTA

// Lane j (0..7) of block blk's AVX2 vector: the integer sum of elements 4j .. 4j+3 against the input codes a32
// (8 words of 4 int8 codes, element order), with sign_epi8's wrap of -128.
__device__ __forceinline__ int plain_lane_isum(uint32_t q, int j, const int* a32) {
    const uint32_t nib = j < 4 ? (q & 0x0F0F0F0Fu) : ((q >> 4) & 0x0F0F0F0Fu);
    const int y = a32[j];
    // AVX2 sign_epi8 leaves -128 unchanged even for a negative weight.
    // Use the magnitude nibble in those bytes, preserving both encodings of zero.
    const uint32_t clear = __vcmpeq4(uint32_t(y), 0x80808080u) & 0x08080808u;
    return __dp4a(int(mx_lut4(nib & ~clear)), y, 0);
}

// One output of the AVX2 dot over nb blocks (nb even), by the 16 lanes of a half warp: lane l = 8a + j holds
// accumulator a (0: even blocks, 1: odd blocks), vector lane j. All 32 lanes call it (both halves of the warp work
// on their own rows). Returns the result in lane 0 of each half (lanes 0 and 16).
__device__ __forceinline__ float plain_dot(const uint8_t* __restrict__ row, const int8_t* aq, const float* ad, int nb,
                                           int lane) {
    const int a = (lane >> 3) & 1, j = lane & 7;
    float acc = 0.f;
    for (int ib = a; ib < nb; ib += 2) {
        const uint8_t* blk = row + (size_t) ib * kMxBlock;
        // A 17-byte block starts at byte ib % 4 of an aligned word.
        // Five words cover it, including the scale. Both row lengths
        // are multiples of four, so even the last read stays in the row.
        static_assert(kMxBlock == 17 && kUpRowBytes % 4 == 0 && kDownRowBytes % 4 == 0);
        const int off = ib & 3, k = j & 3;
        const auto* words = reinterpret_cast<const uint32_t*>(blk - off);
        const uint32_t v = __ldg(words + (j < 5 ? j : 0));
        const uint32_t lo = __shfl_sync(kFull, v, k, 8);
        const uint32_t hi = __shfl_sync(kFull, v, k + 1, 8);
        // Clamp (not modulo) so a 32-bit shift returns hi for offset 3.
        const uint32_t q = __funnelshift_rc(lo, hi, 8 * (off + 1));
        const uint8_t e = uint8_t(__shfl_sync(kFull, v, 0, 8) >> (8 * off));
        const int isum = plain_lane_isum(q, j, reinterpret_cast<const int*>(aq + ib * kQK));
        const float d = __fmul_rn(ad[ib], e8m0_half(e));
        acc = __fmaf_rn(d, __int2float_rn(isum), acc);
    }
    float v = __fadd_rn(acc, __shfl_down_sync(kFull, acc, 8));  // lanes 8a+j, a = 0: accum1 + accum2
    v = __fadd_rn(v, __shfl_down_sync(kFull, v, 4));             // j < 4: v_j + v_{j+4}
    v = __fadd_rn(v, __shfl_down_sync(kFull, v, 2));             // j < 2: (v0+v4)+(v2+v6), (v1+v5)+(v3+v7)
    return __fadd_rn(v, __shfl_down_sync(kFull, v, 1));          // j = 0
}

__device__ __forceinline__ bool plain_full_here(const Bank& bank, uint16_t hm) {
    return home_place(hm) == 1 + bank.card;
}

// Shared tile bodies for the standalone kernels and the cooperative token graph.
// Each active CTA owns one tile at a time. The graph synchronizes before scratch reuse.
constexpr int kPlainUpSmem = kIn + sizeof(float) * (kInBlocks + kPlainUpRows);
constexpr int kPlainDownSmem = kHid + sizeof(float) * kHidBlocks;

// grid (128, rows * 10), 256 threads: CTA (h, p) computes hidden units 32h .. 32h+31 of pair p (warp w: units
// 32h + 4w .. +3, two per pass, one per half warp), then warp 0 applies the activation and codes the block into hid.
__device__ __forceinline__ void plain_up_tile(Bank bank, const uint16_t* __restrict__ home,
                                             const int32_t* __restrict__ picks, const uint8_t* __restrict__ latent,
                                             uint8_t* __restrict__ hid, uint8_t* __restrict__ half_out,
                                             float* __restrict__ dump, int p, int h, unsigned char* scratch) {
    auto* aq = reinterpret_cast<int8_t*>(scratch);
    auto* ad = reinterpret_cast<float*>(scratch + kIn);
    float* y = ad + kInBlocks;
    const int e = picks[p];
    if (e < 0 || e >= kExperts) return;
    const uint16_t hm = home[e];
    if (home_place(hm) == 3 && up_exec(hm) == 1 + bank.card) {
        if (half_out && threadIdx.x == 0)
            *reinterpret_cast<uint16_t*>(half_out + (size_t) p * kHidBlocks * kQ8Bytes + (size_t) h * kQ8Bytes) =
                kPlainHalfPoison;
        return;
    }
    if (!plain_full_here(bank, hm)) return;
    const uint8_t* W = full_slot(bank, home_slot(hm));
    stage_codes(latent + (size_t) (p / kUsed) * kInBlocks * kQ8Bytes, kInBlocks, aq, ad);
    __syncthreads();
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    for (int pass = 0; pass < 2; ++pass) {
        const int i = warp * 4 + pass * 2 + (lane >> 4);   // unit 32h + i
        const float v = plain_dot(W + (size_t) (h * kPlainUpRows + i) * kUpRowBytes, aq, ad, kInBlocks, lane);
        if ((lane & 15) == 0) y[i] = v;
    }
    __syncthreads();
    if (warp == 0) {
        const float v = y[lane];
        if (dump) dump[(size_t) p * kHid + h * kPlainUpRows + lane] = v;
        const float act = v > 0.f ? fn_cuda::relu2(v) : 0.f;
        code_block_warp(act, hid + (size_t) p * kHidBlocks * kQ8Bytes + (size_t) h * kQ8Bytes, lane);
    }
}

__global__ void __launch_bounds__(256) k_plain_up(Bank bank, const uint16_t* __restrict__ home,
                                                  const int32_t* __restrict__ picks, const uint8_t* __restrict__ latent,
                                                  uint8_t* __restrict__ hid, uint8_t* __restrict__ half_out,
                                                  float* __restrict__ dump) {
    __shared__ __align__(16) unsigned char scratch[kPlainUpSmem];
    plain_up_tile(bank, home, picks, latent, hid, half_out, dump, blockIdx.y, blockIdx.x, scratch);
}

// grid (48, rows * 10), 256 threads: CTA (g, p) computes outputs 16g .. 16g+15 of pair p from its 128 coded hidden
// blocks (warp w: outputs 16g + 2w, 16g + 2w + 1, one per half warp).
__device__ __forceinline__ void plain_down_tile(Bank bank, const uint16_t* __restrict__ home,
                                               const int32_t* __restrict__ picks, const uint8_t* __restrict__ hid,
                                               float* __restrict__ out, int p, int g, unsigned char* scratch) {
    auto* aq = reinterpret_cast<int8_t*>(scratch);
    auto* ad = reinterpret_cast<float*>(scratch + kHid);
    const int e = picks[p];
    if (e < 0 || e >= kExperts) return;
    const uint16_t hm = home[e];
    if (!plain_full_here(bank, hm)) return;
    const uint8_t* W = full_slot(bank, home_slot(hm)) + kMatrixBytes;
    stage_codes(hid + (size_t) p * kHidBlocks * kQ8Bytes, kHidBlocks, aq, ad);
    __syncthreads();
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int r = g * kPlainDownRows + warp * 2 + (lane >> 4);
    const float v = plain_dot(W + (size_t) r * kDownRowBytes, aq, ad, kHidBlocks, lane);
    if ((lane & 15) == 0) out[(size_t) p * kIn + r] = v;
}

__global__ void __launch_bounds__(256) k_plain_down(Bank bank, const uint16_t* __restrict__ home,
                                                    const int32_t* __restrict__ picks, const uint8_t* __restrict__ hid,
                                                    float* __restrict__ out) {
    __shared__ __align__(16) unsigned char scratch[kPlainDownSmem];
    plain_down_tile(bank, home, picks, hid, out, blockIdx.y, blockIdx.x, scratch);
}

// Same arguments, buffers and layouts as launch_experts (experts_cuda.cuh); half_out may be null.
inline void launch_plain_experts(Bank bank, const uint16_t* home, const int32_t* picks, int rows, const uint8_t* latent,
                                 uint8_t* hid, uint8_t* half_out, float* out, float* dump, cudaStream_t st) {
    k_plain_up<<<dim3(kHid / kPlainUpRows, rows * kUsed), 256, 0, st>>>(bank, home, picks, latent, hid, half_out, dump);
    k_plain_down<<<dim3(kIn / kPlainDownRows, rows * kUsed), 256, 0, st>>>(bank, home, picks, hid, out);
}

// Only the down product of this card's full pairs, from given codes (rows x 10 x 128 blocks).
inline void launch_plain_down(Bank bank, const uint16_t* home, const int32_t* picks, int rows, const uint8_t* hid,
                              float* out, cudaStream_t st) {
    k_plain_down<<<dim3(kIn / kPlainDownRows, rows * kUsed), 256, 0, st>>>(bank, home, picks, hid, out);
}

}  // namespace strata::nano::xp::cuda
