// T3 for the zero skipping of Nano's trunk down products (plan step 3), on synthetic data the recorded rows rarely
// give: activations that are mostly zero (as after the squared ReLU) and outputs that are exactly zero, by exact
// cancellation or because every non-zero input meets a zero weight. With zero skipping on, those outputs are
// recomputed densely in the oracle's order; the test needs at least one such redo, and the bytes of every output of
// every row (spans of 1..8 rows, the union of their non-zero inputs) must equal the oracle-order host product, with
// zero skipping on and off. No model is read; it takes only the GPU lock.
//
//   nano-trunk-t3 --card DEV [--hidden 4096|12288] [--unroll 2|4|8] [--down-threads 32|64|96|128]
#include "trunk_card.hpp"
#include "trunk_common.hpp"
#include "trunk_ref.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

using namespace strata::nano;

namespace {
const char* arg(int argc, char** argv, const char* name) {
    for (int k = 1; k + 1 < argc; ++k)
        if (!std::strcmp(argv[k], name)) return argv[k + 1];
    return nullptr;
}
}  // namespace

int main(int argc, char** argv) {
    const char* card = arg(argc, argv, "--card");
    if (!card) { std::fprintf(stderr, "usage: nano-trunk-t3 --card DEV [--hidden N] [--unroll U] [--down-threads T]\n"); return 2; }
    const int n_in = arg(argc, argv, "--hidden") ? std::atoi(arg(argc, argv, "--hidden")) : Dims::shared_hidden;
    if (n_in != Dims::shared_hidden && n_in != Dims::dense_hidden) { std::fprintf(stderr, "bad --hidden\n"); return 2; }
    constexpr int W = 3072, R = 8;
    int checks = 0, failures = 0;
    unsigned long long redos_total = 0;
    try {
        // weights: random BF16; activations: 90% zero, the rest positive BF16 values
        std::mt19937 rng(1234);
        std::normal_distribution<float> nd(0.0f, 0.05f);
        std::vector<uint16_t> w(size_t(W) * n_in), wt(size_t(W) * n_in);
        for (auto& v : w) v = ref::to_bf16(nd(rng));
        std::vector<float> x(size_t(R) * n_in, 0.0f);
        std::uniform_real_distribution<float> ud(0.0f, 1.0f);
        for (auto& v : x)
            if (ud(rng) < 0.1f) v = ref::from_bf16(ref::to_bf16(ud(rng) * ud(rng) + 1e-3f));
        // outputs made exactly zero for every row: o % 7 == 0 cancels the two first shared non-zero inputs and zeroes
        // the rest; o % 11 == 0 has zero weights on every input that is non-zero in some row (dense zeros elsewhere,
        // with signs, so the dense sum adds signed zeros)
        std::vector<char> nz(n_in, 0);
        for (int r = 0; r < R; ++r)
            for (int i = 0; i < n_in; ++i) nz[i] |= x[size_t(r) * n_in + i] != 0.0f;
        // two inputs that are non-zero with the same value in every row
        const int i1 = 5, i2 = 37;
        for (int r = 0; r < R; ++r) x[size_t(r) * n_in + i1] = x[size_t(r) * n_in + i2] = ref::from_bf16(ref::to_bf16(0.75f));
        nz[i1] = nz[i2] = 1;
        for (int o = 0; o < W; ++o) {
            uint16_t* row = &w[size_t(o) * n_in];
            if (o % 7 == 0) {
                for (int i = 0; i < n_in; ++i)
                    if (nz[i]) row[i] = 0;
                row[i1] = ref::to_bf16(0.125f);
                row[i2] = ref::to_bf16(-0.125f);
            } else if (o % 11 == 0) {
                for (int i = 0; i < n_in; ++i)
                    if (nz[i]) row[i] = (i & 1) ? 0x8000 : 0;
            }
        }
        for (int o = 0; o < W; ++o)
            for (int i = 0; i < n_in; ++i) wt[size_t(i) * W + o] = w[size_t(o) * n_in + i];
        std::vector<float> want(size_t(R) * W);
        for (int r = 0; r < R; ++r) ref::gemv_bf16(w.data(), W, n_in, &x[size_t(r) * n_in], &want[size_t(r) * W]);
        int zeros = 0;
        for (float v : want) zeros += v == 0.0f;
        std::printf("synthetic down product %d x %d, %d rows, %d exactly zero outputs\n", W, n_in, R, zeros);

        t3::RuntimeLock gpu_lock("gpu.lock");
        for (int skip = 1; skip >= 0; --skip) {
            TrunkConfig cfg;
            if (const char* v = arg(argc, argv, "--unroll")) cfg.unroll = std::atoi(v);
            if (const char* v = arg(argc, argv, "--down-threads")) cfg.down_threads = std::atoi(v);
            cfg.zero_skip = skip;
            if (const std::string why = cfg.invalid(); !why.empty()) throw std::runtime_error("config: " + why);
            TrunkCard c(std::atoi(card), cfg, R);
            DevBlock b;
            uint16_t* dw = static_cast<uint16_t*>(c.alloc(wt.size() * 2));
            c.put(dw, wt.data(), wt.size() * 2);
            b.down_t = dw;
            b.hidden = n_in;
            b.ffn = int(Ffn::Routed);
            std::vector<uint16_t> xb(x.size());
            for (size_t k = 0; k < x.size(); ++k) xb[k] = ref::to_bf16(x[k]);
            float* d = static_cast<float*>(c.alloc(size_t(R) * W * 4));
            for (int n : {1, 2, 3, 4, 5, 8}) {
                c.put(c.act_bf16(), xb.data(), size_t(n) * n_in * 2);
                c.ffn_down(b, nullptr, nullptr, d, n, nullptr);
                std::vector<float> got(size_t(n) * W);
                c.sync();
                c.get(got.data(), d, got.size() * 4);
                // rows of a span see the union of the span's non-zero inputs; the result must not depend on it
                size_t diffs = 0, first = 0;
                for (size_t k = 0; k < got.size(); ++k)
                    if (std::memcmp(&got[k], &want[k], 4)) { if (!diffs) first = k; ++diffs; }
                ++checks;
                if (diffs) {
                    ++failures;
                    std::printf("skip %d span %d: %zu outputs differ, first row %zu output %zu got %.9g want %.9g\n", skip,
                                n, diffs, first / W, first % W, double(got[first]), double(want[first]));
                } else std::printf("skip %d span %d: ok\n", skip, n);
            }
            const unsigned long long redos = c.down_redos();
            std::printf("skip %d: %llu outputs recomputed densely\n", skip, redos);
            if (skip) {
                redos_total = redos;
                ++checks;
                if (redos == 0) { ++failures; std::printf("zero skipping never took the dense redo\n"); }
            }
            c.free(d);
            c.free(dw);
        }
    } catch (const std::exception& e) {
        std::fprintf(stderr, "nano-trunk-t3: %s\n", e.what());
        return 2;
    }
    std::printf("T3 trunk zero skipping: %d checks, %d differ, %llu dense redos\n", checks, failures, redos_total);
    return failures || checks == 0 ? 1 : 0;
}
