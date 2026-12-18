// engine/src/inkling2/cuda/ink_attn_pf_gqa.cuh - fused tensor-core flash attention for prompt chunks, one KV head per block (sm_80+; written for sm_89)
//
// MIT License
// Copyright (c) 2026 Niko1221 and the Strata contributors
//
// Used for prompt chunks (M >= 64) when STRATA_INK_PF_FA=1 (ink_runner.cuh, pf_fa); off by default because the rounding is not that of the default
// path (cuBLAS BF16 GEMMs over 2048-key tiles with the FP32 scores of every tile in memory).
//
// Why: k_ink_flash_pf_mma (ink_rtx5060ti_opt.cuh) gives every query head its own block, so each K/V tile is read and converted to FP16 three times
// (24 query heads share 8 KV heads), with 32-key tiles and no overlap of the next tile's load with the current tile's MMAs. Here a block owns one
// KV head and 64 query rows of its 3 query heads (12 warps, one 16-row slab of one head each): every 48-key tile is read from memory once for the
// three heads, converted to FP16 in shared memory, and the next tile's bytes are loaded into registers while the MMAs of the current one run.
//
// Arithmetic: q x (1/sqrt(128)) rounded to FP16; K and V converted to FP32 (FP8 x its FP32 scale, as ink_kv_load4 does) and rounded to FP16;
// scores and PV on m16n8k16 FP16 MMAs with FP32 accumulation; probabilities rounded to FP16 for PV, the denominator in FP32; online softmax per
// 48-key tile starting from the per-query sink (m = sink, l = 1). Bias = rel_table[row, head, min(qpos - key, 1024)]. Global visits read keys
// 0..qpos, sliding-window visits the last 1024 positions through the ring (key % cap_pos). Every KV format and host-tail cells are read through
// the ink_kv_load4 rules; the FP8 on-card case (the daily one) has its own fast load.
#pragma once

#include "ink_attn.cuh"
#include "ink_cuda.cuh"

#include <cstdint>

namespace strata::ink {

constexpr int kInkPfGqaRows    = 64;    // query rows per block (per head)
constexpr int kInkPfGqaKeys    = 48;    // keys per tile: 48 keys x 32 words of K (and of V) = 4 words of each per thread
constexpr int kInkPfGqaThreads = 384;   // 12 warps = 3 heads x 4 slabs of 16 rows

__global__ void __launch_bounds__(kInkPfGqaThreads, 1) k_ink_flash_pf_gqa(
    const float* __restrict__ q,          // [M, 24, 128]
    InkKvVisitDesc kv,
    const float* __restrict__ rel_table,  // [M, 24, 1025]
    const float* __restrict__ sinks,      // [M, 24]
    const float* __restrict__ gate_attn,  // [M, 24, 128]
    int slot0, int p0, int M, bool is_swa,
    float* __restrict__ out) {            // [M, 24, 128]
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    constexpr int kStr = 136;              // 128 + 8 halves: ldmatrix rows land in different banks
    constexpr int NK = kInkPfGqaKeys;
    __shared__ alignas(16) __half s_k[NK][kStr];
    __shared__ alignas(16) __half s_v[NK][kStr];

    const int q_cta = blockIdx.x * kInkPfGqaRows;
    const int kh    = blockIdx.y;
    if (q_cta >= M || kh >= kInkKVHeads) return;

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g    = lane >> 2;
    const int tig  = lane & 3;
    const int h    = kh * 3 + (warp >> 2);
    const int nq   = min(kInkPfGqaRows, M - q_cta);

    // ---- this warp's 16 rows of head h: Q as A fragments (FP16, pre-scaled) ----
    constexpr float scale = 0.08838834764831845f;
    const int r0 = q_cta + (warp & 3) * 16 + g;
    const int r1 = r0 + 8;
    uint32_t qa[8][4];
    {
        const float* qp_row0 = q + ((size_t)min(r0, M - 1) * kInkHeads + h) * kInkHeadDim;
        const float* qp_row1 = q + ((size_t)min(r1, M - 1) * kInkHeads + h) * kInkHeadDim;
#pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
            const int c0 = ks * 16 + 2 * tig;
            const int c1 = c0 + 8;
            __half2 a0 = __float2half2_rn(0.0f), a1 = a0, a2 = a0, a3 = a0;
            if (r0 < M) {
                a0 = __float22half2_rn(make_float2(qp_row0[c0] * scale, qp_row0[c0 + 1] * scale));
                a2 = __float22half2_rn(make_float2(qp_row0[c1] * scale, qp_row0[c1 + 1] * scale));
            }
            if (r1 < M) {
                a1 = __float22half2_rn(make_float2(qp_row1[c0] * scale, qp_row1[c0 + 1] * scale));
                a3 = __float22half2_rn(make_float2(qp_row1[c1] * scale, qp_row1[c1 + 1] * scale));
            }
            qa[ks][0] = *reinterpret_cast<const uint32_t*>(&a0);
            qa[ks][1] = *reinterpret_cast<const uint32_t*>(&a1);
            qa[ks][2] = *reinterpret_cast<const uint32_t*>(&a2);
            qa[ks][3] = *reinterpret_cast<const uint32_t*>(&a3);
        }
    }

    const int qp0 = p0 + r0;
    const int qp1 = p0 + r1;
    const float* rt0 = rel_table + ((size_t)min(r0, M - 1) * kInkHeads + h) * (kInkRelExtent + 1);
    const float* rt1 = rel_table + ((size_t)min(r1, M - 1) * kInkHeads + h) * (kInkRelExtent + 1);
    const float rt0_far = (r0 < M) ? rt0[kInkRelExtent] : 0.0f;
    const float rt1_far = (r1 < M) ? rt1[kInkRelExtent] : 0.0f;

    float m0 = (r0 < M) ? sinks[(size_t)r0 * kInkHeads + h] : -1e30f;
    float m1 = (r1 < M) ? sinks[(size_t)r1 * kInkHeads + h] : -1e30f;
    float l0 = 1.0f, l1 = 1.0f;
    float o[16][4] = {};

    const int k_beg = is_swa ? max(0, (p0 + q_cta) - kInkSwaWin + 1) : 0;
    const int k_end = p0 + q_cta + nq;
    const int kv_stride = (kv.host_cap > 0) ? kv.dev_cap : kv.cap_pos;

    // ---- the load side: thread t fills key lj = t / 8, words lw..lw+3 (dims 4*lw .. 4*lw+15) of K and V ----
    const int lj = tid >> 3;
    const int lw = (tid & 7) * 4;
    uint4 rk = make_uint4(0u, 0u, 0u, 0u), rv = rk;
    float rks = 0.0f, rvs = 0.0f;
    int r_state = 0;   // 0: key outside the range (zeros), 1: FP8 on the card (raw bytes in rk/rv), 2: any other cell (read at conversion)
    auto key_pidx = [&](int kp) { return is_swa ? (kp % kv.cap_pos) : kp; };
    auto load_raw = [&](int kt) {
        const int kp = kt + lj;
        r_state = 0;
        if (kp >= k_end) return;
        const int p_idx = key_pidx(kp);
        if (kv.kv_fmt == 1 && (is_swa || kv.host_cap == 0 || p_idx < kv.dev_cap)) {
            const size_t hb = ((size_t)slot0 * kv_stride + p_idx) * kInkKVHeads + kh;
            const size_t b  = hb * kInkHeadDim + (size_t)lw * 4;
            rk = *reinterpret_cast<const uint4*>(kv.k_f8 + b);
            rv = *reinterpret_cast<const uint4*>(kv.v_f8 + b);
            rks = kv.k_sc[hb];
            rvs = kv.v_sc[hb];
            r_state = 1;
        } else {
            r_state = 2;
        }
    };
    auto store_tile = [&](int kt) {
        __half* dk = &s_k[lj][lw * 4];
        __half* dv = &s_v[lj][lw * 4];
        if (r_state == 1) {
            const uint32_t kw[4] = {rk.x, rk.y, rk.z, rk.w};
            const uint32_t vw[4] = {rv.x, rv.y, rv.z, rv.w};
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float2 k0 = e4m3x2_to_f32x2((uint16_t)(kw[i] & 0xFFFFu)), k1 = e4m3x2_to_f32x2((uint16_t)(kw[i] >> 16));
                const float2 v0 = e4m3x2_to_f32x2((uint16_t)(vw[i] & 0xFFFFu)), v1 = e4m3x2_to_f32x2((uint16_t)(vw[i] >> 16));
                *reinterpret_cast<__half2*>(dk + 4 * i + 0) = __float22half2_rn(make_float2(k0.x * rks, k0.y * rks));
                *reinterpret_cast<__half2*>(dk + 4 * i + 2) = __float22half2_rn(make_float2(k1.x * rks, k1.y * rks));
                *reinterpret_cast<__half2*>(dv + 4 * i + 0) = __float22half2_rn(make_float2(v0.x * rvs, v0.y * rvs));
                *reinterpret_cast<__half2*>(dv + 4 * i + 2) = __float22half2_rn(make_float2(v1.x * rvs, v1.y * rvs));
            }
        } else if (r_state == 2) {
            const int p_idx = key_pidx(kt + lj);
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                float4 k4, v4;
                ink_kv_load4(kv, slot0, p_idx, kh, lw + i, k4, v4);
                *reinterpret_cast<__half2*>(dk + 4 * i + 0) = __float22half2_rn(make_float2(k4.x, k4.y));
                *reinterpret_cast<__half2*>(dk + 4 * i + 2) = __float22half2_rn(make_float2(k4.z, k4.w));
                *reinterpret_cast<__half2*>(dv + 4 * i + 0) = __float22half2_rn(make_float2(v4.x, v4.y));
                *reinterpret_cast<__half2*>(dv + 4 * i + 2) = __float22half2_rn(make_float2(v4.z, v4.w));
            }
        } else {
            const uint4 z = make_uint4(0u, 0u, 0u, 0u);
            reinterpret_cast<uint4*>(dk)[0] = z; reinterpret_cast<uint4*>(dk)[1] = z;
            reinterpret_cast<uint4*>(dv)[0] = z; reinterpret_cast<uint4*>(dv)[1] = z;
        }
    };
    auto pack_f16x2 = [](float a, float b) -> uint32_t {
        __half2 p = __float22half2_rn(make_float2(a, b));
        return *reinterpret_cast<const uint32_t*>(&p);
    };

    if (k_beg < k_end) load_raw(k_beg);
    for (int kt = k_beg; kt < k_end; kt += NK) {
        const int nt = min(NK, k_end - kt);
        __syncthreads();                                  // the previous tile's MMAs are done with s_k / s_v
        store_tile(kt);
        if (kt + NK < k_end) load_raw(kt + NK);           // the next tile's bytes travel while this one is computed
        __syncthreads();

        // S = Q K^T for 48 keys: 6 n-tiles of 8
        float s[6][4] = {};
#pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
#pragma unroll
            for (int n = 0; n < 6; ++n) {
                uint32_t b0, b1;
                const uint32_t b_addr = (uint32_t)__cvta_generic_to_shared(&s_k[n * 8 + (lane & 7)][ks * 16 + (((lane >> 3) & 1) << 3)]);
                asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n" : "=r"(b0), "=r"(b1) : "r"(b_addr));
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                    : "+f"(s[n][0]), "+f"(s[n][1]), "+f"(s[n][2]), "+f"(s[n][3])
                    : "r"(qa[ks][0]), "r"(qa[ks][1]), "r"(qa[ks][2]), "r"(qa[ks][3]), "r"(b0), "r"(b1));
            }
        }

        // bias, causal / window mask, running max
        const bool all_far = (!is_swa) && (kt + NK - 1 <= qp0 - kInkRelExtent);
        float rm0 = -1e30f, rm1 = -1e30f;
#pragma unroll
        for (int n = 0; n < 6; ++n) {
            const int k0 = n * 8 + 2 * tig;
            const int kp_a = kt + k0, kp_b = kp_a + 1;
            if (all_far) {
                s[n][0] = (r0 < M) ? (s[n][0] + rt0_far) : -1e30f;
                s[n][1] = (r0 < M) ? (s[n][1] + rt0_far) : -1e30f;
                s[n][2] = (r1 < M) ? (s[n][2] + rt1_far) : -1e30f;
                s[n][3] = (r1 < M) ? (s[n][3] + rt1_far) : -1e30f;
            } else {
                const bool v0a = (r0 < M) && (k0 < nt)     && (kp_a <= qp0) && (!is_swa || (qp0 - kp_a) < kInkSwaWin);
                const bool v0b = (r0 < M) && (k0 + 1 < nt) && (kp_b <= qp0) && (!is_swa || (qp0 - kp_b) < kInkSwaWin);
                const bool v1a = (r1 < M) && (k0 < nt)     && (kp_a <= qp1) && (!is_swa || (qp1 - kp_a) < kInkSwaWin);
                const bool v1b = (r1 < M) && (k0 + 1 < nt) && (kp_b <= qp1) && (!is_swa || (qp1 - kp_b) < kInkSwaWin);
                s[n][0] = v0a ? (s[n][0] + rt0[min(qp0 - kp_a, kInkRelExtent)]) : -1e30f;
                s[n][1] = v0b ? (s[n][1] + rt0[min(qp0 - kp_b, kInkRelExtent)]) : -1e30f;
                s[n][2] = v1a ? (s[n][2] + rt1[min(qp1 - kp_a, kInkRelExtent)]) : -1e30f;
                s[n][3] = v1b ? (s[n][3] + rt1[min(qp1 - kp_b, kInkRelExtent)]) : -1e30f;
            }
            rm0 = fmaxf(rm0, fmaxf(s[n][0], s[n][1]));
            rm1 = fmaxf(rm1, fmaxf(s[n][2], s[n][3]));
        }
        rm0 = fmaxf(rm0, __shfl_xor_sync(0xFFFFFFFFu, rm0, 1));
        rm0 = fmaxf(rm0, __shfl_xor_sync(0xFFFFFFFFu, rm0, 2));
        rm1 = fmaxf(rm1, __shfl_xor_sync(0xFFFFFFFFu, rm1, 1));
        rm1 = fmaxf(rm1, __shfl_xor_sync(0xFFFFFFFFu, rm1, 2));

        const float m0_new = fmaxf(m0, rm0);
        const float m1_new = fmaxf(m1, rm1);
        const float al0 = (m0_new > -1e29f) ? __expf(m0 - m0_new) : 0.0f;
        const float al1 = (m1_new > -1e29f) ? __expf(m1 - m1_new) : 0.0f;
        m0 = m0_new; m1 = m1_new;
#pragma unroll
        for (int j = 0; j < 16; ++j) { o[j][0] *= al0; o[j][1] *= al0; o[j][2] *= al1; o[j][3] *= al1; }

        float ls0 = 0.0f, ls1 = 0.0f;
        uint32_t pa[3][4];
#pragma unroll
        for (int c = 0; c < 3; ++c) {
            float p[2][4];
#pragma unroll
            for (int u = 0; u < 2; ++u) {
                const int n = 2 * c + u;
                p[u][0] = (s[n][0] > -1e29f) ? __expf(s[n][0] - m0) : 0.0f;
                p[u][1] = (s[n][1] > -1e29f) ? __expf(s[n][1] - m0) : 0.0f;
                p[u][2] = (s[n][2] > -1e29f) ? __expf(s[n][2] - m1) : 0.0f;
                p[u][3] = (s[n][3] > -1e29f) ? __expf(s[n][3] - m1) : 0.0f;
                ls0 += p[u][0] + p[u][1];
                ls1 += p[u][2] + p[u][3];
            }
            pa[c][0] = pack_f16x2(p[0][0], p[0][1]);
            pa[c][1] = pack_f16x2(p[0][2], p[0][3]);
            pa[c][2] = pack_f16x2(p[1][0], p[1][1]);
            pa[c][3] = pack_f16x2(p[1][2], p[1][3]);
        }
        ls0 += __shfl_xor_sync(0xFFFFFFFFu, ls0, 1); ls0 += __shfl_xor_sync(0xFFFFFFFFu, ls0, 2);
        ls1 += __shfl_xor_sync(0xFFFFFFFFu, ls1, 1); ls1 += __shfl_xor_sync(0xFFFFFFFFu, ls1, 2);
        l0 = l0 * al0 + ls0;
        l1 = l1 * al1 + ls1;

        // O += P V: 3 k-steps of 16 keys (a step past the tile's last key is skipped: its probabilities are all 0)
#pragma unroll
        for (int c = 0; c < 3; ++c) {
            if (c * 16 >= nt) break;
#pragma unroll
            for (int j = 0; j < 16; ++j) {
                uint32_t vb0, vb1;
                const uint32_t v_addr = (uint32_t)__cvta_generic_to_shared(&s_v[c * 16 + (lane & 15)][j * 8]);
                asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0, %1}, [%2];\n" : "=r"(vb0), "=r"(vb1) : "r"(v_addr));
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                    : "+f"(o[j][0]), "+f"(o[j][1]), "+f"(o[j][2]), "+f"(o[j][3])
                    : "r"(pa[c][0]), "r"(pa[c][1]), "r"(pa[c][2]), "r"(pa[c][3]), "r"(vb0), "r"(vb1));
            }
        }
    }

    const float inv0 = 1.0f / fmaxf(l0, 1e-20f);
    const float inv1 = 1.0f / fmaxf(l1, 1e-20f);
    const size_t ob0 = ((size_t)r0 * kInkHeads + h) * kInkHeadDim;
    const size_t ob1 = ((size_t)r1 * kInkHeads + h) * kInkHeadDim;
#pragma unroll
    for (int j = 0; j < 16; ++j) {
        const int c0 = j * 8 + 2 * tig;
        if (r0 < M) {
            out[ob0 + c0 + 0] = o[j][0] * inv0 / (1.0f + __expf(-gate_attn[ob0 + c0 + 0]));
            out[ob0 + c0 + 1] = o[j][1] * inv0 / (1.0f + __expf(-gate_attn[ob0 + c0 + 1]));
        }
        if (r1 < M) {
            out[ob1 + c0 + 0] = o[j][2] * inv1 / (1.0f + __expf(-gate_attn[ob1 + c0 + 0]));
            out[ob1 + c0 + 1] = o[j][3] * inv1 / (1.0f + __expf(-gate_attn[ob1 + c0 + 1]));
        }
    }
#else
    (void)q; (void)kv; (void)rel_table; (void)sinks; (void)gate_attn; (void)slot0; (void)p0; (void)M; (void)is_swa; (void)out;
#endif
}

inline void launch_ink_flash_pf_gqa(cudaStream_t st, const float* q, const InkKvVisitDesc& kv, const float* rel_table, const float* sinks,
                                    const float* gate_attn, int slot0, int p0, int M, bool is_swa, float* out) {
    k_ink_flash_pf_gqa<<<dim3((M + kInkPfGqaRows - 1) / kInkPfGqaRows, kInkKVHeads), kInkPfGqaThreads, 0, st>>>(
        q, kv, rel_table, sinks, gate_attn, slot0, p0, M, is_swa, out);
}

}  // namespace strata::ink
