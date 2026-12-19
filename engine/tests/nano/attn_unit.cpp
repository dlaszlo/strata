// nano-attn-unit: the attention mixer's card kernels against its host forms on synthetic weights and histories (no
// model file), and the card replay of the oracle's indexer selection against the host's std::partial_sort.
//
//   nano-attn-unit DEVICE [--quick] [--lock-fd FD]
//
// Cases: history lengths around the flash-attention split (255-257, 511-513) and the indexer's start (2,047-2,049,
// 2,303-2,305); histories whose index scores tie at the cut (the replay runs), the same with the lower-index switch;
// exact capacities 2,049 and 2,305 (the padded scores must stay inside the scratch); spans of 2 and 3 rows against
// one-row calls, with the scratch poisoned before use; the replay kernel alone on tied, NaN and full-context
// (262,144) inputs. Every comparison is bitwise. Uses one card; takes the GPU lock
// ${XDG_RUNTIME_DIR:-/run/user/UID}/gpu.lock itself (or checks a held descriptor given by --lock-fd) and holds it
// until the card memory is freed.
#include "attn_common.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

using namespace strata::nano::attn;
using namespace strata::nano::attn::test;

namespace {
int failures = 0, checks = 0;

void check(bool ok) {
    ++checks;
    if (!ok) ++failures;
}

std::vector<uint16_t> rand_bf16(std::mt19937& g, size_t n, float sd) {
    std::normal_distribution<float> d(0.0f, sd);
    std::vector<uint16_t> v(n);
    for (auto& x : v) x = bf16_from_f32(d(g));
    return v;
}
std::vector<float> rand_f32(std::mt19937& g, size_t n, float mean, float sd) {
    std::normal_distribution<float> d(mean, sd);
    std::vector<float> v(n);
    for (auto& x : v) x = d(g);
    return v;
}

HostWeights make_weights(std::mt19937& g) {
    HostWeights w;
    w.wq = rand_bf16(g, size_t(kQRows) * kWidth, 0.02f);
    w.wk = rand_bf16(g, size_t(kHead) * kWidth, 0.02f);
    w.wv = rand_bf16(g, size_t(kHead) * kWidth, 0.02f);
    w.wik = rand_bf16(g, size_t(kIdxHead) * kWidth, 0.02f);
    w.wiqb = rand_bf16(g, size_t(kIdxQRows) * kWidth, 0.02f);
    w.wo = rand_bf16(g, size_t(kWidth) * kQRows, 0.02f);
    w.wproj = rand_f32(g, size_t(kIdxHeads) * kWidth, 0.0f, 0.02f);
    w.iqn_w = rand_f32(g, kWidth, 1.0f, 0.1f);
    w.iqn_b = rand_f32(g, kWidth, 0.0f, 0.05f);
    w.ikn_w = rand_f32(g, kIdxHead, 1.0f, 0.1f);
    w.ikn_b = rand_f32(g, kIdxHead, 0.0f, 0.05f);
    w.proj_scale = 1.0f / std::sqrt(512.0f);
    w.iq_eps = 1e-6f;
    w.ik_eps = 1e-6f;
    return w;
}

// Random history rows 0 .. rows-1; `zero_ik` of the index keys (spread over the history) are all-zero rows, whose
// index score is exactly 0, so that the cut can fall inside that group.
void fill_history(std::mt19937& g, HostHistory& h, int rows, int zero_ik) {
    std::normal_distribution<float> d(0.0f, 1.0f);
    for (size_t i = 0; i < size_t(rows) * kHead; ++i) {
        h.k[i] = f16_from_f32(d(g));
        h.v[i] = f16_from_f32(d(g));
    }
    for (size_t i = 0; i < size_t(rows) * kIdxHead; ++i) h.ik[i] = f16_from_f32(d(g));
    std::uniform_int_distribution<int> pick(0, rows - 1);
    for (int z = 0; z < zero_ik; ++z) {
        const int j = pick(g);
        std::fill(h.ik.begin() + size_t(j) * kIdxHead, h.ik.begin() + size_t(j + 1) * kIdxHead, uint16_t(0));
    }
}

// Compares every intermediate of span row r with the host step.
void compare(Card& c, const HostStep& e, const HostHistory& hh, int pos, int r, const std::string& where) {
    const auto& s = c.s;
    auto rd = [&](const float* p, size_t n) { return dev_read(p + size_t(r) * n, n); };
    check(same("q", rd(s.q, kQRows).data(), e.q.data(), kQRows, where));
    check(same("iq", rd(s.iq, kIdxQRows).data(), e.iq.data(), kIdxQRows, where));
    check(same("hw_raw", rd(s.hw_raw, kIdxHeads).data(), e.hw_raw.data(), kIdxHeads, where));
    check(same("hw", rd(s.hw, kIdxHeads).data(), e.hw.data(), kIdxHeads, where));
    check(same("ikraw", rd(s.ikraw, kIdxHead).data(), e.ikraw.data(), kIdxHead, where));
    check(same("ikn", rd(s.ikn, kIdxHead).data(), e.ikn.data(), kIdxHead, where));
    const auto k = dev_read(c.h.k + size_t(pos) * kHead, kHead);
    const auto v = dev_read(c.h.v + size_t(pos) * kHead, kHead);
    const auto ik = dev_read(c.h.ik + size_t(pos) * kIdxHead, kIdxHead);
    check(same("history k", k.data(), hh.k.data() + size_t(pos) * kHead, kHead, where));
    check(same("history v", v.data(), hh.v.data() + size_t(pos) * kHead, kHead, where));
    check(same("history ik", ik.data(), hh.ik.data() + size_t(pos) * kIdxHead, kIdxHead, where));
    if (e.indexer) {
        const int n = std::min(e.n_kv, s.stride);
        const auto sc = dev_read(s.scores + size_t(r) * s.stride, size_t(n));
        check(same("scores", sc.data(), e.scores.data(), size_t(n), where));
        const auto sel = dev_read(s.sel + size_t(r) * kTopK, kTopK);
        std::vector<uint8_t> got(e.n_kv, 0);
        bool ascending = true;
        for (int i = 0; i < kTopK; ++i) {
            if (sel[i] >= 0 && sel[i] < e.n_kv) got[sel[i]] = 1;
            if (i && sel[i] <= sel[i - 1]) ascending = false;
        }
        check(ascending);
        check(same("selection", got.data(), e.allow.data(), size_t(e.n_kv), where));
    }
    check(same("att", rd(s.att, kQRows).data(), e.att.data(), kQRows, where));
    check(same("y", dev_read(c.y + size_t(r) * kWidth, kWidth).data(), e.y.data(), kWidth, where));
}

int info_of(Card& c, int r, int field) { return dev_read(c.s.info + 4 * r, 4)[field]; }

// One position: host and card from the same history; returns the card's replay flag (info[2]) when the indexer ran.
int one(Card& c, const HostWeights& w, HostHistory hh, int pos, const std::vector<float>& x, const Options& opt,
        const std::string& name) {
    c.set_history(hh, pos);
    const HostStep e = host_forward(w, hh, x.data(), pos, opt.lower_index_ties);
    c.run(x.data(), pos, 1, opt);
    compare(c, e, hh, pos, 0, name + " pos " + std::to_string(pos));
    return e.indexer ? info_of(c, 0, 2) * 2 + info_of(c, 0, 0) : -1;
}

void replay_cases(int device, bool quick) {
    std::mt19937 g(7);
    cuda_ok(cudaSetDevice(device), "cudaSetDevice");
    struct Case { const char* name; int n; int distinct; bool nan; };
    std::vector<Case> cases = {{"few values 2049", 2049, 3, false}, {"few values 4096", 4096, 5, false},
                               {"zeros 2305", 2305, 40, false},    {"distinct 3000", 3000, 0, false},
                               {"nan 4096", 4096, 7, true},        {"few values 262144", 262144, 9, false}};
    if (quick) cases.pop_back();
    float* ds = nullptr;
    uint8_t* dm = nullptr;
    cuda_ok(cudaMalloc(&ds, 262144 * 4), "cudaMalloc");
    cuda_ok(cudaMalloc(&dm, 262144), "cudaMalloc");
    for (const Case& cs : cases) {
        std::vector<float> s(cs.n);
        std::normal_distribution<float> d(0.0f, 1.0f);
        for (int i = 0; i < cs.n; ++i) s[i] = cs.distinct ? float(int(g() % cs.distinct)) * 0.5f - 1.0f : d(g);
        if (cs.distinct == 40) for (int i = 0; i < cs.n; ++i) s[i] = (g() % 4) ? d(g) * (d(g) > 0) : 0.0f;
        if (cs.nan) for (int i = 0; i < 9; ++i) s[g() % cs.n] = std::nanf("");
        std::vector<int32_t> top(kTopK);
        strata::nano::select::indexer_topk_oracle(s.data(), cs.n, kTopK, top.data());
        std::vector<uint8_t> want(cs.n, 0);
        for (int i : top) want[i] = 1;
        cuda_ok(cudaMemcpy(ds, s.data(), size_t(cs.n) * 4, cudaMemcpyHostToDevice), "upload");
        const char* err = nullptr;
        if (!replay_partial_sort(ds, cs.n, kTopK, dm, nullptr, &err)) throw std::runtime_error(err);
        cuda_ok(cudaDeviceSynchronize(), "replay");
        check(same("replay membership", dev_read(dm, cs.n).data(), want.data(), size_t(cs.n), cs.name));
    }
    cudaFree(ds);
    cudaFree(dm);
}
}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: nano-attn-unit DEVICE [--quick] [--lock-fd FD]\n");
        return 2;
    }
    const int device = std::atoi(argv[1]);
    bool quick = false;
    const char* lock_fd = nullptr;
    for (int i = 2; i < argc; ++i) {
        if (!std::strcmp(argv[i], "--quick")) quick = true;
        else if (!std::strcmp(argv[i], "--lock-fd") && i + 1 < argc) lock_fd = argv[++i];
        else {
            std::fprintf(stderr, "unknown argument %s\n", argv[i]);
            return 2;
        }
    }
    try {
        RuntimeLock gpu_lock("gpu.lock", lock_fd);  // declared first: released after every card allocation is freed
        replay_cases(device, quick);
        std::mt19937 g(1234);
        const HostWeights w = make_weights(g);
        Options opt;
        auto xrow = [&]() { return rand_f32(g, kWidth, 0.0f, 1.0f); };

        {   // lengths around the split and the indexer's start; chain split 1, 4 and 8 give the same bytes
            const int cap = 2560;
            Card c(device, w, cap, 4);
            HostHistory hh(cap);
            fill_history(g, hh, cap, 0);
            for (int pos : {0, 1, 31, 254, 255, 256, 510, 511, 512, 2046, 2047, 2048, 2302, 2303, 2304}) {
                const auto x = xrow();
                one(c, w, hh, pos, x, opt, "lengths");
            }
            const auto x = xrow();
            for (int split : {1, 2, 8}) {
                Options o = opt;
                o.chain_split = split;
                one(c, w, hh, 2304, x, o, "split " + std::to_string(split));
                one(c, w, hh, 300, x, o, "split " + std::to_string(split));
            }
        }
        {   // ties at the cut: the replay must run and give the oracle's set; then the lower-index switch
            const int cap = 2560;
            Card c(device, w, cap, 4);
            int replayed = 0;
            for (int trial = 0; trial < 6; ++trial) {
                HostHistory hh(cap);
                fill_history(g, hh, cap, 1500);
                const int pos = 2304;
                const auto x = xrow();
                const int f = one(c, w, hh, pos, x, opt, "ties trial " + std::to_string(trial));
                if (f == 3) ++replayed;  // straddle and replayed
                Options lo = opt;
                lo.lower_index_ties = true;
                one(c, w, hh, pos, x, lo, "lower-index trial " + std::to_string(trial));
            }
            std::printf("tie trials with a straddled cut (replayed): %d of 6\n", replayed);
            check(replayed > 0);
        }
        for (int cap : {2049, 2305}) {  // exact capacities: the padded scores stay inside the scratch
            Card c(device, w, cap, 4);
            HostHistory hh(cap);
            fill_history(g, hh, cap, 0);
            const auto x = xrow();
            one(c, w, hh, cap - 1, x, opt, "capacity " + std::to_string(cap));
        }
        // spans: 2, 3 and 4 rows against one-row host steps, across 256, 512 and 2,048 and at the end of capacity 2,305
        for (auto [cap, pos0, rows] : {std::tuple{2305, 2302, 3}, std::tuple{2560, 2046, 3}, std::tuple{2560, 254, 3},
                                       std::tuple{2560, 510, 2}, std::tuple{2560, 2045, 4}, std::tuple{2305, 2301, 4},
                                       std::tuple{2560, 253, 4}}) {
            Card c(device, w, cap, 4);
            HostHistory hh(cap);
            fill_history(g, hh, cap, 0);
            c.set_history(hh, pos0);
            std::vector<float> xs;
            std::vector<HostStep> want;
            for (int r = 0; r < rows; ++r) {
                const auto x = xrow();
                xs.insert(xs.end(), x.begin(), x.end());
                want.push_back(host_forward(w, hh, x.data(), pos0 + r));
            }
            c.run(xs.data(), pos0, rows, opt);
            for (int r = 0; r < rows; ++r)
                compare(c, want[r], hh, pos0 + r, r,
                        "span " + std::to_string(pos0) + "+" + std::to_string(rows) + " row " + std::to_string(r));
        }
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
    std::printf("nano-attn-unit: %d checks, %d failures\n", checks, failures);
    return failures || checks == 0 ? 1 : 0;
}
