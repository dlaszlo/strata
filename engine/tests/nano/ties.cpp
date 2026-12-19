// nano-ties: tie fixtures of the Nano plan (4.6, part of T5). The oracle's two selections are computed by the
// reference's own CPU library (ggml_argsort_top_k for the router, ggml_top_k for the indexer) on rows built to hold
// equal scores, and compared with the host forms of select.hpp:
//   * router: the order of the ten picks must be the oracle's, element for element; the tie flag must be set on
//     every row where the oracle's picks or their order depend on equal scores;
//   * indexer: the oracle's set must equal the host replay (indexer_topk_oracle) element for element; Strata's
//     lower-index rule is reported against it (equal sets are required only when the cut is not tied).
// Run with LD_LIBRARY_PATH naming the reference's library folder. Exit 0 when all required equalities hold.
#include "select.hpp"

#include <ggml.h>
#include <ggml-cpu.h>

#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <set>
#include <string>
#include <vector>

using namespace strata::nano;

namespace {

int failures = 0;
#define CHECK(c, what) do { if (!(c)) { std::fprintf(stderr, "FAIL %s\n", what); ++failures; } } while (0)

// Oracle: run one selection node over `rows` rows of `n` scores.
std::vector<int32_t> oracle(const std::vector<float>& s, int n, int rows, int k, bool router) {
    ggml_init_params ip{size_t(n) * rows * 12 + ggml_graph_overhead() + (16u << 20), nullptr, false};
    ggml_context* ctx = ggml_init(ip);
    ggml_tensor* x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n, rows);
    std::memcpy(x->data, s.data(), s.size() * sizeof(float));
    ggml_tensor* y = router ? ggml_cont(ctx, ggml_argsort_top_k(ctx, x, k)) : ggml_top_k(ctx, x, k);
    ggml_cgraph* g = ggml_new_graph(ctx);
    ggml_build_forward_expand(g, y);
    if (ggml_graph_compute_with_ctx(ctx, g, 1) != GGML_STATUS_SUCCESS) { std::fprintf(stderr, "compute failed\n"); std::exit(1); }
    std::vector<int32_t> out(size_t(k) * rows);
    std::memcpy(out.data(), y->data, out.size() * sizeof(int32_t));
    ggml_free(ctx);
    return out;
}

// Rows with many equal values: each generator fills one row.
using Gen = void (*)(std::mt19937&, float*, int);
void all_equal(std::mt19937&, float* r, int n) { for (int i = 0; i < n; ++i) r[i] = 0.5f; }
void three_values(std::mt19937& g, float* r, int n) {
    const float v[] = {0.25f, 0.5f, 0.75f};
    for (int i = 0; i < n; ++i) r[i] = v[g() % 3];
}
void signed_zeros(std::mt19937& g, float* r, int n) {   // +0 and -0 compare equal
    for (int i = 0; i < n; ++i) r[i] = (g() % 4 == 0) ? 1.0f : ((g() & 1) ? 0.0f : -0.0f);
}
void sigmoid_top(std::mt19937& g, float* r, int n) {     // sigmoid outputs near 1 have few distinct values
    std::normal_distribution<float> d(9.0f, 3.0f);
    for (int i = 0; i < n; ++i) r[i] = 1.0f / (1.0f + std::exp(-d(g)));
}
void relu_scores(std::mt19937& g, float* r, int n) {     // indexer: many exact zeros, a few positive values
    std::uniform_int_distribution<int> q(0, 7);
    for (int i = 0; i < n; ++i) { const int v = q(g) - 5; r[i] = v > 0 ? float(v) * 0.125f : 0.0f; }
}
void masked_tail(std::mt19937& g, float* r, int n) {     // causal mask: -inf at the end of the row
    std::uniform_real_distribution<float> u(0, 1);
    for (int i = 0; i < n; ++i) r[i] = i < n / 2 ? std::floor(u(g) * 8) / 8 : -INFINITY;
}
void distinct(std::mt19937& g, float* r, int n) {
    std::uniform_real_distribution<float> u(-1, 1);
    for (int i = 0; i < n; ++i) r[i] = u(g) + float(i) * 1e-3f;
}

struct Named { const char* name; Gen gen; };
const Named gens[] = {{"all equal", all_equal}, {"three values", three_values}, {"signed zeros", signed_zeros},
                      {"sigmoid near 1", sigmoid_top}, {"relu scores", relu_scores}, {"masked tail", masked_tail},
                      {"distinct", distinct}};

}  // namespace

int main() {
    std::mt19937 rng(20261218);
    // Router: 512 scores, 10 picks, 64 rows per generator.
    for (const Named& g : gens) {
        const int n = 512, k = 10, rows = 64;
        std::vector<float> s(size_t(n) * rows);
        for (int r = 0; r < rows; ++r) g.gen(rng, &s[size_t(r) * n], n);
        const auto want = oracle(s, n, rows, k, true);
        int flagged = 0, order_equal = 0;
        for (int r = 0; r < rows; ++r) {
            int32_t got[10];
            select::router_topk(&s[size_t(r) * n], n, k, got);
            const bool same = std::equal(got, got + k, &want[size_t(r) * k]);
            order_equal += same;
            CHECK(same, (std::string("router order, ") + g.name).c_str());
            // the flag must be set wherever the oracle's result could depend on equal scores
            const bool tie = select::router_tie(&s[size_t(r) * n], n, k);
            flagged += tie;
            std::vector<float> top(&s[size_t(r) * n], &s[size_t(r) * n] + n);
            std::sort(top.begin(), top.end(), std::greater<float>());
            bool any = false;
            for (int i = 1; i <= k; ++i) any |= top[i] == top[i - 1];
            CHECK(tie == any, (std::string("router tie flag, ") + g.name).c_str());
        }
        std::printf("router  %-15s rows %d, order equal to the oracle %d, tie flag set %d\n", g.name, rows, order_equal, flagged);
    }
    // Indexer: rows of 2,049 / 4,096 / 10,000 / 262,144 (the full context) scores, 2,048 picks.
    for (int n : {2049, 4096, 10000, 262144}) {
        for (const Named& g : gens) {
            const int k = 2048, rows = n > 10000 ? 2 : 8;
            std::vector<float> s(size_t(n) * rows);
            for (int r = 0; r < rows; ++r) g.gen(rng, &s[size_t(r) * n], n);
            const auto want = oracle(s, n, rows, k, false);
            int replay_equal = 0, tied_cuts = 0, lower_equal = 0, untied_lower_equal = 0, untied = 0;
            for (int r = 0; r < rows; ++r) {
                const float* row = &s[size_t(r) * n];
                std::vector<int32_t> got(k);
                select::indexer_topk_oracle(row, n, k, got.data());
                const bool same = std::equal(got.begin(), got.end(), &want[size_t(r) * k]);
                replay_equal += same;
                CHECK(same, (std::string("indexer replay, ") + g.name).c_str());
                std::vector<uint8_t> member;
                select::indexer_topk_lower_index(row, n, k, member);
                // the membership is ambiguous only when the group of scores equal to the 2,048th straddles the cut
                std::vector<float> sorted(row, row + n);
                std::nth_element(sorted.begin(), sorted.begin() + k, sorted.end(), std::greater<float>());
                const float after = sorted[size_t(k)];
                const float kth = *std::min_element(sorted.begin(), sorted.begin() + k);
                const bool straddles = kth == after;
                std::set<int32_t> a(&want[size_t(r) * k], &want[size_t(r) * k] + k), b;
                for (int i = 0; i < n; ++i) if (member[i]) b.insert(i);
                const bool set_equal = a == b;
                lower_equal += set_equal;
                if (straddles) ++tied_cuts;
                else { ++untied; untied_lower_equal += set_equal; CHECK(set_equal, "indexer set at an untied cut"); }
            }
            std::printf("indexer n=%-6d %-15s rows %d, replay equal %d, tied cuts %d, lower-index set equal %d "
                        "(untied cuts %d, equal %d)\n", n, g.name, rows, replay_equal, tied_cuts, lower_equal, untied,
                        untied_lower_equal);
        }
    }
    std::printf("%s (%d failures)\n", failures ? "tie fixtures: FAILED" : "tie fixtures: passed", failures);
    return failures ? 1 : 0;
}
