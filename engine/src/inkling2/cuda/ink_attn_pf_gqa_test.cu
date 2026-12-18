// engine/src/inkling2/cuda/ink_attn_pf_gqa_test.cu - the fused prompt attention k_ink_flash_pf_gqa (ink_attn_pf_gqa.cuh) against an FP64 reference
// and against k_ink_flash_pf_mma (the RTX 50 prompt kernel), on synthetic data: global and sliding-window visits, FP8 and FP16 K/V, a host-tail
// K/V, a chunk with a partial last block, and a chunk at a deep position.
//
// Output: one line per case: relative L2 error and max abs error of both kernels against the reference (sampled rows, all heads), and the kernel
// times of both (ms, one launch; on a busy machine they are only a rough guide). Exit 0 when every case of the new kernel is below 3e-3 relative
// L2 error and not more than 1.5x the old kernel's error; 77 (skipped) without a CUDA device of sm_80 or newer.
#include "ink_attn.cuh"
#include "ink_attn_pf_gqa.cuh"
#include "ink_cuda.cuh"
#include "ink_rtx5060ti_opt.cuh"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

using namespace strata::ink;

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { std::fprintf(stderr, "CUDA %s at %d: %s\n", #x, __LINE__, cudaGetErrorString(e_)); std::exit(1); } } while (0)

static uint64_t g_rng = 0x1234567ull;
static float urand() {   // [-0.5, 0.5)
    g_rng = g_rng * 6364136223846793005ull + 1442695040888963407ull;
    return (float)((g_rng >> 40) & 0xFFFFFF) / 16777216.0f - 0.5f;
}

struct Case {
    const char* name;
    bool swa;
    int fmt;        // 1 = FP8, 0 = FP16
    int p0;         // first position of the chunk
    int M;          // rows of the chunk
    int dev_cap;    // global: cells on the card (the rest is the host tail); 0 = all on the card
};

template <class T> static T* dev_upload(const std::vector<T>& h) {
    T* d = nullptr;
    CK(cudaMalloc(&d, h.size() * sizeof(T)));
    CK(cudaMemcpy(d, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice));
    return d;
}

// the card part [dev_cap positions] and the mapped host tail [host_cap positions] of one K/V array, as the runner lays them out
template <class E> static void split_kv(const std::vector<E>& all, size_t per_pos, int dev_cap, int host_cap, E*& d_card, E*& h_tail) {
    std::vector<E> card(all.begin(), all.begin() + (size_t)dev_cap * per_pos);
    d_card = dev_upload(card);
    h_tail = nullptr;
    if (host_cap > 0) {
        void* h = nullptr;
        CK(cudaHostAlloc(&h, (size_t)host_cap * per_pos * sizeof(E), cudaHostAllocMapped));
        std::memcpy(h, all.data() + (size_t)dev_cap * per_pos, (size_t)host_cap * per_pos * sizeof(E));
        void* hd = nullptr;
        CK(cudaHostGetDevicePointer(&hd, h, 0));
        h_tail = static_cast<E*>(hd);
    }
}

static bool run_case(const Case& c) {
    const int M = c.M, p0 = c.p0, total = p0 + M;
    const int cap = c.swa ? (kInkSwaWin + 512) : total;          // the sliding window's ring, or the whole context
    const int dev_cap = (!c.swa && c.dev_cap > 0) ? c.dev_cap : cap;
    const int host_cap = cap - dev_cap;
    const size_t D = kInkHeadDim;

    // K/V as FP32 values per (position, kv head); what the cache holds is their FP8 (with a per-cell scale) or FP16 form
    std::vector<float> kf((size_t)total * kInkKVHeads * D), vf(kf.size()), ksc((size_t)total * kInkKVHeads), vsc(ksc.size());
    for (int p = 0; p < total; ++p)
        for (int kh = 0; kh < kInkKVHeads; ++kh) {
            const size_t cell = (size_t)p * kInkKVHeads + kh;
            const float ka = 0.5f + 4.0f * (urand() + 0.5f), va = 0.2f + 2.0f * (urand() + 0.5f);
            ksc[cell] = ka / 448.0f; vsc[cell] = va / 448.0f;
            for (size_t d = 0; d < D; ++d) { kf[cell * D + d] = 2.0f * urand() * ka; vf[cell * D + d] = 2.0f * urand() * va; }
        }
    // the cache bytes (ring slot p % cap for the window) and the values they decode to (used by the reference)
    std::vector<uint8_t> k8((size_t)cap * kInkKVHeads * D), v8(k8.size());
    std::vector<__half> k16(k8.size()), v16(k8.size());
    std::vector<float> ksc_c((size_t)cap * kInkKVHeads), vsc_c(ksc_c.size());
    std::vector<float> kdec(kf.size()), vdec(vf.size());
    for (int p = 0; p < total; ++p)
        for (int kh = 0; kh < kInkKVHeads; ++kh) {
            const size_t cell = (size_t)p * kInkKVHeads + kh;
            const size_t slot = (size_t)(c.swa ? (p % cap) : p) * kInkKVHeads + kh;
            const bool live = !c.swa || p >= total - cap;   // a ring slot keeps its newest position
            for (size_t d = 0; d < D; ++d) {
                if (c.fmt == 1) {
                    const __nv_fp8_e4m3 kq(kf[cell * D + d] / ksc[cell]), vq(vf[cell * D + d] / vsc[cell]);
                    kdec[cell * D + d] = (float)kq * ksc[cell];
                    vdec[cell * D + d] = (float)vq * vsc[cell];
                    if (live) { k8[slot * D + d] = kq.__x; v8[slot * D + d] = vq.__x; }
                } else {
                    const __half kq = __float2half_rn(kf[cell * D + d]), vq = __float2half_rn(vf[cell * D + d]);
                    kdec[cell * D + d] = __half2float(kq);
                    vdec[cell * D + d] = __half2float(vq);
                    if (live) { k16[slot * D + d] = kq; v16[slot * D + d] = vq; }
                }
            }
            if (live) { ksc_c[slot] = ksc[cell]; vsc_c[slot] = vsc[cell]; }
        }

    std::vector<float> q((size_t)M * kInkHeads * D), rt((size_t)M * kInkHeads * (kInkRelExtent + 1)), sk((size_t)M * kInkHeads), ga(q.size());
    for (auto& x : q) x = 3.0f * urand();
    for (auto& x : rt) x = 2.0f * urand();
    for (auto& x : sk) x = 4.0f * urand();
    for (auto& x : ga) x = 4.0f * urand();

    // device K/V: card part [dev_cap] and host tail [host_cap] (mapped), as the runner lays them out
    InkKvVisitDesc kv{};
    kv.cap_pos = cap; kv.dev_cap = dev_cap; kv.host_cap = host_cap; kv.is_swa = c.swa; kv.kv_fmt = (uint8_t)c.fmt;
    auto split_bytes = [&](const auto& all, size_t per_pos, auto*& d_card, auto*& h_tail) { split_kv(all, per_pos, dev_cap, host_cap, d_card, h_tail); };
    if (c.fmt == 1) {
        split_bytes(k8, kInkKVHeads * D, kv.k_f8, kv.h_k_f8);
        split_bytes(v8, kInkKVHeads * D, kv.v_f8, kv.h_v_f8);
        split_bytes(ksc_c, kInkKVHeads, kv.k_sc, kv.h_k_sc);
        split_bytes(vsc_c, kInkKVHeads, kv.v_sc, kv.h_v_sc);
    } else {
        split_bytes(k16, kInkKVHeads * D, kv.k_f16, kv.h_k_f16);
        split_bytes(v16, kInkKVHeads * D, kv.v_f16, kv.h_v_f16);
    }
    float* d_q = dev_upload(q); float* d_rt = dev_upload(rt); float* d_sk = dev_upload(sk); float* d_ga = dev_upload(ga);
    float *d_o_new = nullptr, *d_o_old = nullptr;
    CK(cudaMalloc(&d_o_new, q.size() * 4)); CK(cudaMalloc(&d_o_old, q.size() * 4));
    CK(cudaMemset(d_o_new, 0, q.size() * 4)); CK(cudaMemset(d_o_old, 0, q.size() * 4));

    cudaEvent_t e0, e1, e2;
    CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1)); CK(cudaEventCreate(&e2));
    for (int rep = 0; rep < 2; ++rep) {   // the second launch is the timed one
        CK(cudaEventRecord(e0));
        launch_ink_flash_pf_gqa(0, d_q, kv, d_rt, d_sk, d_ga, 0, p0, M, c.swa, d_o_new);
        CK(cudaEventRecord(e1));
        k_ink_flash_pf_mma<<<dim3((M + 63) / 64, kInkHeads), 128>>>(d_q, kv, d_rt, d_sk, d_ga, 0, p0, M, c.swa, d_o_old);
        CK(cudaEventRecord(e2));
        CK(cudaGetLastError());
        CK(cudaDeviceSynchronize());
    }
    float t_new = 0, t_old = 0;
    CK(cudaEventElapsedTime(&t_new, e0, e1)); CK(cudaEventElapsedTime(&t_old, e1, e2));
    std::vector<float> o_new(q.size()), o_old(q.size());
    CK(cudaMemcpy(o_new.data(), d_o_new, q.size() * 4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(o_old.data(), d_o_old, q.size() * 4, cudaMemcpyDeviceToHost));

    // FP64 reference on sampled rows, all heads
    const int rows[] = {0, 1, 7, 8, 63, 64, 65, M / 2, M - 9, M - 2, M - 1};
    double e2n = 0, e2o = 0, r2 = 0, mxn = 0, mxo = 0;
    std::vector<double> sc;
    for (int r : rows) {
        if (r < 0 || r >= M) continue;
        const int qp = p0 + r;
        const int kb = c.swa ? std::max(0, qp - kInkSwaWin + 1) : 0;
        for (int h = 0; h < kInkHeads; ++h) {
            const int kh = h / 3;
            const float* qr = &q[((size_t)r * kInkHeads + h) * D];
            const float* rr = &rt[((size_t)r * kInkHeads + h) * (kInkRelExtent + 1)];
            sc.assign(qp - kb + 1, 0.0);
            double mx = sk[(size_t)r * kInkHeads + h];
            for (int kp = kb; kp <= qp; ++kp) {
                const float* kr = &kdec[((size_t)kp * kInkKVHeads + kh) * D];
                double s = 0;
                for (size_t d = 0; d < D; ++d) s += (double)qr[d] * kr[d];
                s = s * 0.08838834764831845 + rr[std::min(qp - kp, kInkRelExtent)];
                sc[kp - kb] = s;
                mx = std::max(mx, s);
            }
            double den = std::exp(sk[(size_t)r * kInkHeads + h] - mx);
            std::vector<double> acc(D, 0.0);
            for (int kp = kb; kp <= qp; ++kp) {
                const double p = std::exp(sc[kp - kb] - mx);
                den += p;
                const float* vr = &vdec[((size_t)kp * kInkKVHeads + kh) * D];
                for (size_t d = 0; d < D; ++d) acc[d] += p * vr[d];
            }
            for (size_t d = 0; d < D; ++d) {
                const size_t i = ((size_t)r * kInkHeads + h) * D + d;
                const double ref = acc[d] / den / (1.0 + std::exp(-(double)ga[i]));
                r2 += ref * ref;
                e2n += (o_new[i] - ref) * (o_new[i] - ref); mxn = std::max(mxn, std::fabs(o_new[i] - ref));
                e2o += (o_old[i] - ref) * (o_old[i] - ref); mxo = std::max(mxo, std::fabs(o_old[i] - ref));
            }
        }
    }
    const double reln = std::sqrt(e2n / r2), relo = std::sqrt(e2o / r2);
    const bool ok = std::isfinite(reln) && reln < 3e-3 && reln <= 1.5 * relo + 1e-6;
    std::printf("%-26s new rel %.2e max %.2e | old rel %.2e max %.2e | new %.3f ms old %.3f ms | %s\n",
                c.name, reln, mxn, relo, mxo, t_new, t_old, ok ? "ok" : "FAIL");
    return ok;
}

int main() {
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess || n == 0) { std::printf("no CUDA device: skipped\n"); return 77; }
    cudaDeviceProp p{};
    CK(cudaGetDeviceProperties(&p, 0));
    if (p.major < 8) { std::printf("%s is below sm_80: skipped\n", p.name); return 77; }
    std::printf("%s (sm_%d%d)\n", p.name, p.major, p.minor);
    const Case cases[] = {
        {"global fp8 first chunk", false, 1, 0, 512, 0},
        {"global fp8 p0=3584", false, 1, 3584, 512, 0},
        {"global fp8 partial M=200", false, 1, 1000, 200, 0},
        {"swa fp8 p0=4096", true, 1, 4096, 512, 0},
        {"swa fp8 first chunk", true, 1, 0, 512, 0},
        {"global fp16 p0=2048", false, 0, 2048, 512, 0},
        {"global fp8 host tail", false, 1, 3584, 512, 2048},
        {"global fp8 p0=32256", false, 1, 32256, 512, 0},
    };
    bool all = true;
    for (const Case& c : cases) all = run_case(c) && all;
    std::printf("%s\n", all ? "PASS" : "FAIL");
    return all ? 0 : 1;
}
