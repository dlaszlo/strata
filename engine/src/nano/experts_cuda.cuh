// Routed experts and the router of Mistral 5 Nano on the cards (plan R4 step 5, items 3, 4 and 16): the same
// arithmetic as experts.hpp and router.hpp, bit for bit, on the 4070 and on the 4060.
//
//   k_code_q8       F32 rows -> Q8_0 blocks (the reference's quantize_row_q8_0, -128 for a block whose 127 / max
//                   overflows): the latent is coded once, on the card that projects it, and the 816 bytes per row go
//                   to every device that has work
//   k_up            the up matrix of every (row, rank) pair whose up executor is this card (full slots and half
//                   slots), with the activation and its coding fused: a block of 32 hidden units is one CTA, so the
//                   activation's maximum and the codes are made where the sums are; a half-resident pair's codes go
//                   to the host buffer (mapped memory in the engine), the others stay on the card
//   k_down          the down matrix of every pair whose down executor is this card
//   k_combine       the ten result rows, each from the device that computed it (by the home table), times their
//                   weights, added in rank order
//   k_router        ffn_gate_inp x the routed input in ggml_vec_dot_f32's order (one lane per partial sum), sigmoid,
//                   the selection bias, and (in the last CTA of the row) the ten best ranked: a row where any two of
//                   the eleven best are equal (or any score is NaN) is flagged, and the host replays the oracle's
//                   std::sort for it (plan 4.6)
//
// Kernel count per routed block (plan item 6, budget 8 per block; step 6 counts the joint launches):
//   4070: k_router 1, latent coding 1 (k_code_q8, or fused into the latent projection's epilogue by the trunk), k_up 1,
//         k_down 1, k_combine 1 (could become the prologue of the routed normalisation): 5, or 4 with the coding fused
//   4060: k_up 1, k_down 1 (its own launches, on its own stream)
//   k_up and k_down return at once for pairs that are not theirs, so the counts do not change with the placement.
//
// Which pairs a card computes is read from the 16-bit home table (experts.hpp) and the picks on every launch, so a
// captured graph follows new picks and new placements without being captured again. Expert matrices: per card one
// pool of full slots (up, then down, 3,342,336 bytes a slot) and one pool of half slots (an up matrix,
// 1,671,168 bytes); slot s of a pool is at base + s * slot size.
//
// Block-sum float steps: sum = fma(float(isum_b), e8m0_half(e_b) * d_b, sum), blocks in order, with explicit
// rounding intrinsics; the file is compiled with -fmad=false and without fast-math as well.
#pragma once

#include "fn_cuda.cuh"

#include <cuda_fp16.h>
#include <cstdint>

namespace strata::nano::xp::cuda {

constexpr int kQK = 32;
constexpr int kIn = 768;
constexpr int kHid = 4096;
constexpr int kInBlocks = 24;
constexpr int kHidBlocks = 128;
constexpr int kMxBlock = 17;
constexpr int kExperts = 512;
constexpr int kUsed = 10;
constexpr int kQ8Bytes = 34;
constexpr unsigned long long kMatrixBytes = 1671168ull;
constexpr unsigned long long kExpertBytes = 2 * kMatrixBytes;
constexpr int kUpRowBytes = kInBlocks * kMxBlock;     // 408
constexpr int kDownRowBytes = kHidBlocks * kMxBlock;  // 2,176
constexpr int kRouterWidth = 3072;
constexpr unsigned kFull = 0xFFFFFFFFu;

struct Bank {
    const uint8_t* full;  // full slots: up matrix, then down matrix
    const uint8_t* half;  // half slots: up matrix
    int card;             // 0: this is the 4070 (Place Card0), 1: the 4060 (Place Card1)
    // Step 7: the slots' addresses as tables on the card (an arena slot or a slot lent from the attention history), so
    // a captured graph stays valid when a slot moves. Null: slot s is at full + s * kExpertBytes (half + s *
    // kMatrixBytes). Each address is 16-byte aligned.
    const uint8_t* const* full_ptr = nullptr;
    const uint8_t* const* half_ptr = nullptr;
};
__device__ __forceinline__ const uint8_t* full_slot(const Bank& b, int s) {
    return b.full_ptr ? b.full_ptr[s] : b.full + (unsigned long long) s * kExpertBytes;
}
__device__ __forceinline__ const uint8_t* half_slot(const Bank& b, int s) {
    return b.half_ptr ? b.half_ptr[s] : b.half + (unsigned long long) s * kMatrixBytes;
}

// ---------------------------------------------------------------- homes (experts.hpp)
__device__ __forceinline__ int home_place(uint16_t h) { return h >> 14; }  // 0 host, 1 card0, 2 card1, 3 half
__device__ __forceinline__ int home_slot(uint16_t h) { return h & 0x1FFF; }
__device__ __forceinline__ int home_half_card(uint16_t h) { return (h >> 13) & 1; }
// executor of the up / down matrix: 0 host, 1 card 0, 2 card 1
__device__ __forceinline__ int up_exec(uint16_t h) {
    const int p = home_place(h);
    return p == 3 ? 1 + home_half_card(h) : p;
}
__device__ __forceinline__ int down_exec(uint16_t h) {
    const int p = home_place(h);
    return p == 3 ? 0 : p;
}

// ---------------------------------------------------------------- scalar pieces
__device__ __forceinline__ float e8m0_half(uint8_t x) {
    return __uint_as_float(x < 2 ? (0x00200000u << x) : (uint32_t(x - 1) << 23));
}
__device__ __forceinline__ float f16_bits_to_f32(uint16_t h) { return __half2float(__ushort_as_half(h)); }

// The F16 scale written as one aligned 16-bit word: CUDA 13.0 compiles a two-byte store of the half's bits on sm_89
// to a value conversion (LOG.md, "Nano step 0").
__device__ __forceinline__ void put_d(uint8_t* blk, float d) {
    *reinterpret_cast<uint16_t*>(blk) = __half_as_ushort(__float2half_rn(d));
}

// cvtps_epi32 after rounding to nearest even (INT32_MIN for NaN or out of range), then signed saturation to 8 bits
__device__ __forceinline__ int8_t q8_code(float q) {
    if (!(fabsf(q) < 2147483648.0f)) return -128;
    const int v = __float2int_rn(q);
    return int8_t(v < -128 ? -128 : (v > 127 ? 127 : v));
}

// one block of 32 values, one per lane, coded into blk (34 bytes); all 32 lanes call it
__device__ __forceinline__ void code_block_warp(float x, uint8_t* blk, int lane) {
    float m = fabsf(x);
    for (int off = 16; off > 0; off >>= 1) m = fmaxf(m, __shfl_xor_sync(kFull, m, off));
    const float d = __fdiv_rn(m, 127.f);
    const float id = m != 0.f ? __fdiv_rn(127.f, m) : 0.f;
    blk[2 + lane] = uint8_t(q8_code(__fmul_rn(x, id)));
    if (lane == 0) put_d(blk, d);
}

// four MXFP4 codes (one per byte, 0..15) to their int8 values {0,1,2,3,4,6,8,12,0,-1,-2,-3,-4,-6,-8,-12}
__device__ __forceinline__ uint32_t mx_lut4(uint32_t b) {
    constexpr uint32_t L0 = 0x03020100u, L1 = 0x0C080604u, H0 = 0xFDFEFF00u, H1 = 0xF4F8FAFCu;
    const uint32_t t = b & 0x07070707u;
    const uint32_t u = t | (t >> 4);
    const uint32_t s = (u & 0x000000FFu) | ((u >> 8) & 0x0000FF00u);
    const uint32_t lo = __byte_perm(L0, L1, s), hi = __byte_perm(H0, H1, s);
    const uint32_t m = __vcmpgtu4(b, 0x07070707u);
    return lo ^ ((lo ^ hi) & m);
}

// exact integer sum of one MXFP4 block (blk: scale byte, 16 code bytes) with 32 int8 codes (a32: 8 words)
__device__ __forceinline__ int block_isum(const uint8_t* blk, const int* a32) {
    int isum = 0;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const uint32_t q = uint32_t(blk[1 + 4 * k]) | (uint32_t(blk[2 + 4 * k]) << 8) | (uint32_t(blk[3 + 4 * k]) << 16) |
                           (uint32_t(blk[4 + 4 * k]) << 24);
        isum = __dp4a(int(mx_lut4(q & 0x0F0F0F0Fu)), a32[k], isum);
        isum = __dp4a(int(mx_lut4((q >> 4) & 0x0F0F0F0Fu)), a32[4 + k], isum);
    }
    return isum;
}

// Q8_0 blocks (34 bytes each) of one input into shared memory: codes as int8 (aligned for word reads), scales as F32
__device__ __forceinline__ void stage_codes(const uint8_t* src, int nb, int8_t* aq, float* ad) {
    for (int i = threadIdx.x; i < nb * 32; i += blockDim.x) aq[i] = int8_t(src[(i >> 5) * kQ8Bytes + 2 + (i & 31)]);
    for (int b = threadIdx.x; b < nb; b += blockDim.x)
        ad[b] = f16_bits_to_f32(uint16_t(src[b * kQ8Bytes] | (src[b * kQ8Bytes + 1] << 8)));
}

// ---------------------------------------------------------------- coding

// x: rows x n floats (n a multiple of 32); out: rows x n/32 blocks. One warp per block.
__global__ void k_code_q8(const float* __restrict__ x, int n, int rows, uint8_t* __restrict__ out) {
    const int lane = threadIdx.x & 31;
    const long long blk = (long long) blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (blk >= (long long) rows * (n / 32)) return;
    code_block_warp(x[blk * 32 + lane], out + blk * kQ8Bytes, lane);
}

// ---------------------------------------------------------------- experts

// Shared memory of one up tile and one down tile (the bodies below take it as raw bytes, 16-byte aligned, so a fused
// kernel can lend them its own buffers): up: 8 x 1,632 row bytes, 768 codes, 24 scales, 32 sums; down: 8 x 2,176
// row bytes, 4,096 codes, 128 scales.
constexpr int kUpSmem = 8 * 4 * kUpRowBytes + kIn + kInBlocks * 4 + 32 * 4;   // 14,048
constexpr int kDownSmem = 8 * kDownRowBytes + kHid + kHidBlocks * 4;           // 22,016

// One up tile: hidden units 32h .. 32h+31 of pair p = row * 10 + rank, if this card is the pair's up executor (the
// whole CTA calls it, uniformly). Warp w computes units 32h + 4w .. +3 (its four rows read with 16-byte loads into
// shared memory), lane b < 24 the integer sum of block b, then 24 float steps in block order. Warp 0 then applies the
// activation (tanh only above zero) and codes the 32 values as one Q8_0 block. Ends with a CTA barrier, so the
// caller may reuse `sm` at once.
__device__ __forceinline__ void up_tile(const Bank& bank, const uint16_t* __restrict__ home, const int32_t* __restrict__ picks,
                                        const uint8_t* __restrict__ latent, uint8_t* __restrict__ hid,
                                        uint8_t* __restrict__ half_out, float* __restrict__ dump, int p, int h,
                                        unsigned char* sm) {
    const int e = picks[p];
    if (e < 0 || e >= kExperts) return;
    const uint16_t hm = home[e];
    if (up_exec(hm) != 1 + bank.card) return;
    const bool half = home_place(hm) == 3;
    const uint8_t* W = half ? half_slot(bank, home_slot(hm)) : full_slot(bank, home_slot(hm));

    uint8_t(*rows_sm)[4 * kUpRowBytes] = reinterpret_cast<uint8_t(*)[4 * kUpRowBytes]>(sm);
    int8_t* aq = reinterpret_cast<int8_t*>(sm + 8 * 4 * kUpRowBytes);
    float* ad = reinterpret_cast<float*>(sm + 8 * 4 * kUpRowBytes + kIn);
    float* y = ad + kInBlocks;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    stage_codes(latent + (size_t) (p / kUsed) * kInBlocks * kQ8Bytes, kInBlocks, aq, ad);
    const int r0 = h * 32 + warp * 4;
    const uint4* src = reinterpret_cast<const uint4*>(W + (size_t) r0 * kUpRowBytes);  // 4 rows = 1,632 bytes, 16-aligned
    for (int i = lane; i < 4 * kUpRowBytes / 16; i += 32) reinterpret_cast<uint4*>(rows_sm[warp])[i] = __ldg(src + i);
    __syncthreads();
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        int isum = 0;
        float sc = 0.f;
        if (lane < kInBlocks) {
            const uint8_t* blk = rows_sm[warp] + i * kUpRowBytes + lane * kMxBlock;
            isum = block_isum(blk, reinterpret_cast<const int*>(aq + lane * 32));
            sc = __fmul_rn(e8m0_half(blk[0]), ad[lane]);
        }
        float acc = 0.f;
#pragma unroll
        for (int j = 0; j < kInBlocks; ++j)
            acc = __fmaf_rn(__int2float_rn(__shfl_sync(kFull, isum, j)), __shfl_sync(kFull, sc, j), acc);
        if (lane == 0) y[warp * 4 + i] = acc;
    }
    __syncthreads();
    if (warp == 0) {
        const float v = y[lane];
        if (dump) dump[(size_t) p * kHid + h * 32 + lane] = v;
        const float a = v > 0.f ? fn_cuda::relu2(v) : 0.f;
        uint8_t* dst = (half ? half_out : hid) + (size_t) p * kHidBlocks * kQ8Bytes + (size_t) h * kQ8Bytes;
        code_block_warp(a, dst, lane);
    }
    __syncthreads();
}

// grid (128, rows * 10), 256 threads: CTA (h, p) is up_tile(p, h).
//   latent    rows x 816 bytes (coded latent)
//   hid       rows x 10 x 4,352 bytes: codes of the card's full pairs
//   half_out  rows x 10 x 4,352 bytes: codes of the card's half-resident pairs (for the host's down product)
//   dump      optional rows x 10 x 4,096 floats: the up sums before the activation (tests)
__global__ void __launch_bounds__(256) k_up(Bank bank, const uint16_t* __restrict__ home, const int32_t* __restrict__ picks,
                                            const uint8_t* __restrict__ latent, uint8_t* __restrict__ hid,
                                            uint8_t* __restrict__ half_out, float* __restrict__ dump) {
    __shared__ __align__(16) unsigned char sm[kUpSmem];
    up_tile(bank, home, picks, latent, hid, half_out, dump, blockIdx.y, blockIdx.x, sm);
}

// One down tile: outputs 8g .. 8g+7 of pair p if this card is its down executor (the whole CTA calls it); warp w
// output 8g + w (its row read with 16-byte loads into shared memory), lane l the integer sums of blocks l, l+32,
// l+64, l+96, then 128 float steps in block order. Ends with a CTA barrier.
__device__ __forceinline__ void down_tile(const Bank& bank, const uint16_t* __restrict__ home, const int32_t* __restrict__ picks,
                                          const uint8_t* __restrict__ hid, float* __restrict__ out, int p, int g,
                                          unsigned char* sm) {
    const int e = picks[p];
    if (e < 0 || e >= kExperts) return;
    const uint16_t hm = home[e];
    if (down_exec(hm) != 1 + bank.card) return;
    const uint8_t* W = full_slot(bank, home_slot(hm)) + kMatrixBytes;

    uint8_t(*row_sm)[kDownRowBytes] = reinterpret_cast<uint8_t(*)[kDownRowBytes]>(sm);
    int8_t* aq = reinterpret_cast<int8_t*>(sm + 8 * kDownRowBytes);
    float* ad = reinterpret_cast<float*>(sm + 8 * kDownRowBytes + kHid);
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    stage_codes(hid + (size_t) p * kHidBlocks * kQ8Bytes, kHidBlocks, aq, ad);
    const int r = g * 8 + warp;
    const uint4* src = reinterpret_cast<const uint4*>(W + (size_t) r * kDownRowBytes);  // 2,176 bytes, 16-aligned
    for (int i = lane; i < kDownRowBytes / 16; i += 32) reinterpret_cast<uint4*>(row_sm[warp])[i] = __ldg(src + i);
    __syncthreads();
    int isum[4];
    float sc[4];
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int b = lane + 32 * k;
        const uint8_t* blk = row_sm[warp] + b * kMxBlock;
        isum[k] = block_isum(blk, reinterpret_cast<const int*>(aq + b * 32));
        sc[k] = __fmul_rn(e8m0_half(blk[0]), ad[b]);
    }
    float acc = 0.f;
#pragma unroll
    for (int k = 0; k < 4; ++k)
#pragma unroll
        for (int j = 0; j < 32; ++j)
            acc = __fmaf_rn(__int2float_rn(__shfl_sync(kFull, isum[k], j)), __shfl_sync(kFull, sc[k], j), acc);
    if (lane == 0) out[(size_t) p * kIn + r] = acc;
    __syncthreads();
}

// grid (96, rows * 10), 256 threads: CTA (g, p) is down_tile(p, g).
//   hid   rows x 10 x 4,352 bytes of codes; out: rows x 10 x 768 floats
__global__ void __launch_bounds__(256) k_down(Bank bank, const uint16_t* __restrict__ home, const int32_t* __restrict__ picks,
                                              const uint8_t* __restrict__ hid, float* __restrict__ out) {
    __shared__ __align__(16) unsigned char sm[kDownSmem];
    down_tile(bank, home, picks, hid, out, blockIdx.y, blockIdx.x, sm);
}

// one output of the combination: rank 0's weighted result, then the nine others added in rank order
__device__ __forceinline__ float combine_vals(const float* v, const float* w) {
    float acc = __fmul_rn(v[0], w[0]);
#pragma unroll
    for (int k = 1; k < kUsed; ++k) acc = __fadd_rn(acc, __fmul_rn(v[k], w[k]));
    return acc;
}
__device__ __forceinline__ float combine_one(const float* const* src, const float* w, int i) {
    float v[kUsed];
#pragma unroll
    for (int k = 0; k < kUsed; ++k) v[k] = src[k][i];
    return combine_vals(v, w);
}

// grid rows, 256 threads: out[row][i] = ((y0 w0 + y1 w1) + y2 w2) + ..., y_k from the buffer of the device that
// computed pair (row, k): this card (card0), the other card (card1) or the host (host experts and half-residents).
// weights: rows x 10. All result buffers are rows x 10 x 768.
__global__ void k_combine(const uint16_t* __restrict__ home, const int32_t* __restrict__ picks, const float* __restrict__ weights,
                          const float* __restrict__ r_card0, const float* __restrict__ r_card1, const float* __restrict__ r_host,
                          float* __restrict__ out) {
    const int row = blockIdx.x;
    __shared__ const float* src[kUsed];
    __shared__ float w[kUsed];
    if (threadIdx.x < kUsed) {
        const size_t p = (size_t) row * kUsed + threadIdx.x;
        const int ex = down_exec(home[picks[p]]);
        const float* base = ex == 1 ? r_card0 : ex == 2 ? r_card1 : r_host;
        src[threadIdx.x] = base + p * kIn;
        w[threadIdx.x] = weights[p];
    }
    __syncthreads();
    for (int i = threadIdx.x; i < kIn; i += blockDim.x) out[(size_t) row * kIn + i] = combine_one(src, w, i);
}

// ---------------------------------------------------------------- router

// The selection of one row by one CTA of 256 threads (two scores each): rank of a score = the number of strictly
// greater scores. Without ties among the eleven best (and without NaN) the ten best are those of rank 0..9, in that
// order, and equal the oracle's std::sort. Only the first holder of a rank writes it; tie[row] = 1 when that does not
// hold (the picks are then not valid: the host replays the sort). Weights as router.hpp computes them.
__device__ __forceinline__ void router_select_row(int row, const float* probs, const float* sel, int32_t* picks,
                                                  float* weights, int32_t* tie) {
    __shared__ float s[kExperts];
    __shared__ int cnt[kUsed + 1];
    __shared__ int pk[kUsed];
    __shared__ int bad;
    for (int i = threadIdx.x; i < kExperts; i += blockDim.x) s[i] = __ldcg(sel + (size_t) row * kExperts + i);
    if (threadIdx.x <= kUsed) cnt[threadIdx.x] = 0;
    if (threadIdx.x == 0) bad = 0;
    __syncthreads();
    for (int i = threadIdx.x; i < kExperts; i += blockDim.x) {
        const float v = s[i];
        int rank = 0;
        for (int j = 0; j < kExperts; ++j) rank += s[j] > v;
        if (v != v) atomicOr(&bad, 1);
        if (rank < kUsed) {
            const int before = atomicAdd(&cnt[rank], 1);
            if (before == 0) pk[rank] = i;
        }
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        int t = bad;
        for (int r = 0; r < kUsed; ++r) t |= cnt[r] != 1;   // = select::router_tie: ten distinct leaders, the 11th below
        tie[row] = t;
        if (!t) {
            double sum = 0.0;
            for (int k = 0; k < kUsed; ++k) sum = __dadd_rn(sum, (double) __ldcg(probs + (size_t) row * kExperts + pk[k]));
            float sf = __double2float_rn(sum);
            sf = sf < __int_as_float(0x7f800000) ? sf : __int_as_float(0x7f800000);
            sf = sf > 6.103515625e-5f ? sf : 6.103515625e-5f;
            for (int k = 0; k < kUsed; ++k) {
                picks[(size_t) row * kUsed + k] = pk[k];
                weights[(size_t) row * kUsed + k] = __fmul_rn(__fdiv_rn(__ldcg(probs + (size_t) row * kExperts + pk[k]), sf), 3.16f);
            }
        }
    }
}

// Expert e's router logit by one warp (x: the 3,072 F32 inputs, in shared memory), then its probability and score
// (the logit too if `logits`); row pointers.
__device__ __forceinline__ void router_expert(const float* __restrict__ W, const float* __restrict__ bias, const float* xs,
                                              int e, int lane, float* logits, float* probs, float* sel) {
    const float* w = W + (size_t) e * kRouterWidth;
    float s = 0.f;
    for (int t = 0; t < kRouterWidth; t += 32) s = __fmaf_rn(__ldg(w + t + lane), xs[t + lane], s);
    s = __fadd_rn(s, __shfl_down_sync(kFull, s, 16));
    s = __fadd_rn(s, __shfl_down_sync(kFull, s, 8));
    s = __fadd_rn(s, __shfl_down_sync(kFull, s, 4));
    s = __fadd_rn(s, __shfl_down_sync(kFull, s, 1));
    s = __fadd_rn(s, __shfl_down_sync(kFull, s, 2));
    if (lane == 0) {
        if (logits) logits[e] = s;
        const float pr = fn_cuda::sigmoid(s);
        probs[e] = pr;
        sel[e] = __fadd_rn(pr, bias[e]);
    }
}

// One kernel for the whole router. grid (64, rows), 256 threads: warp w of CTA g computes expert 8g + w. Lane L holds
// the partial sum of positions 32t + L (L = 8j + l: the vector code's accumulator j, lane l), then the reduction of
// GGML_F32x8_REDUCE: lanes L += L+16 (x0+=x2, x1+=x3), L += L+8 (x0+=x1), l += l+4 (the 128-bit halves), then
// (0+1) + (2+3); then sigmoid and the selection bias. The last CTA of a row to finish (a counter per row, reset by
// that CTA, so a captured graph can replay) runs the selection.
// W: 512 x 3072, bias: 512, x: rows x 3072; logits (optional), probs, sel: rows x 512; done: rows counters, zero
// before the first launch; picks, weights: rows x 10; tie: rows.
__global__ void __launch_bounds__(256) k_router(const float* __restrict__ W, const float* __restrict__ bias,
                                                const float* __restrict__ x, float* __restrict__ logits, float* probs,
                                                float* sel, unsigned* done, int32_t* __restrict__ picks,
                                                float* __restrict__ weights, int32_t* __restrict__ tie) {
    __shared__ float xs[kRouterWidth];
    __shared__ bool last;
    const int row = blockIdx.y;
    for (int i = threadIdx.x; i < kRouterWidth; i += blockDim.x) xs[i] = x[(size_t) row * kRouterWidth + i];
    __syncthreads();
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int e = blockIdx.x * 8 + warp;
    router_expert(W, bias, xs, e, lane, logits ? logits + (size_t) row * kExperts : nullptr,
                  probs + (size_t) row * kExperts, sel + (size_t) row * kExperts);
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) {
        last = atomicAdd(done + row, 1u) == gridDim.x - 1;
        if (last) done[row] = 0;
    }
    __syncthreads();
    if (!last) return;
    __threadfence();
    router_select_row(row, probs, sel, picks, weights, tie);
}

// ---------------------------------------------------------------- launchers (device pointers, one stream)

inline void launch_code_q8(const float* x, int n, int rows, uint8_t* out, cudaStream_t st) {
    const long long blocks = (long long) rows * (n / 32);
    k_code_q8<<<unsigned((blocks + 7) / 8), 256, 0, st>>>(x, n, rows, out);
}
inline void launch_experts(Bank bank, const uint16_t* home, const int32_t* picks, int rows, const uint8_t* latent,
                           uint8_t* hid, uint8_t* half_out, float* out, float* dump, cudaStream_t st) {
    k_up<<<dim3(kHid / 32, rows * kUsed), 256, 0, st>>>(bank, home, picks, latent, hid, half_out, dump);
    k_down<<<dim3(kIn / 8, rows * kUsed), 256, 0, st>>>(bank, home, picks, hid, out);
}
inline void launch_combine(const uint16_t* home, const int32_t* picks, const float* weights, int rows, const float* r_card0,
                           const float* r_card1, const float* r_host, float* out, cudaStream_t st) {
    k_combine<<<rows, 256, 0, st>>>(home, picks, weights, r_card0, r_card1, r_host, out);
}
inline void launch_router(const float* W, const float* bias, const float* x, int rows, float* logits, float* probs,
                          float* sel, unsigned* done, int32_t* picks, float* weights, int32_t* tie, cudaStream_t st) {
    k_router<<<dim3(kExperts / 8, rows), 256, 0, st>>>(W, bias, x, logits, probs, sel, done, picks, weights, tie);
}

}  // namespace strata::nano::xp::cuda
