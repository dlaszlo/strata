// nano-fn-oracle: test T5 of the Nano plan. Every scalar function of fn.hpp (host) and fn_cuda.cuh (card) is compared
// with the oracle over all 2^32 float inputs. The oracle values come from the reference's own CPU library (ggml-cpu
// of llama.cpp b13456): each function is built as the graph node the reference builds, and computed by that library,
// so what is tested is the oracle's compiled code, not a reading of its source.
//
//   nano-fn-oracle [--fn NAME[,NAME...]] [--device N] [--threads T] [--chunk-log2 L] [--first-bits B --count C]
//                  [--card-against-host]
//
// --card-against-host compares the card with the host routine instead of the oracle, so that the card part holds the
// GPU lock for minutes, not for the oracle's whole run. It is valid only after the host routines have equalled the
// oracle over the same range (bit equality is transitive); the host comparison is then skipped.
//
// Run with LD_LIBRARY_PATH naming the reference's library folder (libggml-base, libggml-cpu); the card part needs
// the shared GPU lock, which the caller takes. Exit 0 only when every compared value is bit-identical. Two NaNs
// with different payloads are counted apart and do not fail the test (a NaN is an error of the run either way).
#include "fn.hpp"

#include <ggml.h>
#include <ggml-cpu.h>

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#ifdef NANO_FN_DEVICE
// fn_device.cu
bool nano_fn_device_eval(const std::string& name, const float* in, float* out, size_t n, int device, std::string& err);
#endif

using namespace strata::nano;

namespace {

struct Function {
    const char* name;
    int row;                                                     // row length of the oracle graph
    std::function<ggml_tensor*(ggml_context*, ggml_tensor*)> graph;
    float (*host)(float);
};

ggml_tensor* relu2_graph(ggml_context* c, ggml_tensor* x) {
    // build_relu_clamp(x, 16) then ggml_sqr, as llama-graph.cpp builds the feed-forward activation
    ggml_tensor* t = ggml_scale(c, ggml_tanh(c, ggml_scale(c, x, 1.0f / 16.0f)), 16.0f);
    return ggml_sqr(c, ggml_relu(c, t));
}

const std::vector<Function>& functions() {
    static const std::vector<Function> f = {
        {"tanh", 4096, [](ggml_context* c, ggml_tensor* x) { return ggml_tanh(c, x); }, fn::tanh},
        {"exp", 4096, [](ggml_context* c, ggml_tensor* x) { return ggml_exp(c, x); }, fn::exp},
        {"sigmoid", 4096, [](ggml_context* c, ggml_tensor* x) { return ggml_sigmoid(c, x); }, fn::sigmoid},
        {"softplus", 4096, [](ggml_context* c, ggml_tensor* x) { return ggml_softplus(c, x); }, fn::softplus},
        {"silu_poly", 4096, [](ggml_context* c, ggml_tensor* x) { return ggml_silu(c, x); }, fn::silu_poly},
        {"silu_tail", 1, [](ggml_context* c, ggml_tensor* x) { return ggml_silu(c, x); }, fn::silu_tail},
        {"relu2", 4096, relu2_graph, fn::relu2},
    };
    return f;
}

struct Tally {
    uint64_t compared = 0, differ = 0, nan_payload = 0;
    std::vector<uint32_t> examples;   // first differing inputs
    void add(uint32_t in, uint32_t want, uint32_t got) {
        ++compared;
        if (want == got) return;
        const bool wn = (want & 0x7fffffffu) > 0x7f800000u, gn = (got & 0x7fffffffu) > 0x7f800000u;
        if (wn && gn) { ++nan_payload; return; }
        ++differ;
        if (examples.size() < 16) examples.push_back(in);
    }
};

void parallel(int threads, size_t n, const std::function<void(size_t, size_t)>& f) {
    std::vector<std::thread> pool;
    const size_t step = (n + threads - 1) / threads;
    for (int t = 0; t < threads; ++t) {
        const size_t a = std::min(n, t * step), b = std::min(n, a + step);
        pool.emplace_back([&, a, b] { f(a, b); });
    }
    for (auto& th : pool) th.join();
}

}  // namespace

int main(int argc, char** argv) {
    std::string only;
    bool card_against_host = false;
    int device = -1, threads = 4, chunk_log2 = 22;
    uint64_t first = 0, count = 1ull << 32;
    for (int i = 1; i < argc; i += 2) {
        const std::string k = argv[i];
        if (k == "--card-against-host") { card_against_host = true; --i; continue; }
        if (i + 1 >= argc) { std::fprintf(stderr, "option %s needs a value\n", argv[i]); return 2; }
        if (k == "--fn") only = argv[i + 1];
        else if (k == "--device") device = std::atoi(argv[i + 1]);
        else if (k == "--threads") threads = std::atoi(argv[i + 1]);
        else if (k == "--chunk-log2") chunk_log2 = std::atoi(argv[i + 1]);
        else if (k == "--first-bits") first = std::strtoull(argv[i + 1], nullptr, 0);
        else if (k == "--count") count = std::strtoull(argv[i + 1], nullptr, 0);
        else { std::fprintf(stderr, "unknown option %s\n", argv[i]); return 2; }
    }
#ifndef NANO_FN_DEVICE
    if (device >= 0) { std::fprintf(stderr, "this build has no card part\n"); return 2; }
#endif
    const size_t chunk = size_t(1) << chunk_log2;
    if (count == 0 || first + count > (1ull << 32) || chunk % 4096) { std::fprintf(stderr, "bad range\n"); return 2; }
    if (!only.empty()) {                     // every named function must exist; an empty selection is refused
        std::stringstream names(only);
        std::string name;
        int named = 0;
        while (std::getline(names, name, ',')) {
            bool known = false;
            for (const Function& f : functions()) known |= name == f.name;
            if (!known) { std::fprintf(stderr, "unknown function %s\n", name.c_str()); return 2; }
            ++named;
        }
        if (named == 0) { std::fprintf(stderr, "empty --fn\n"); return 2; }
    }
    if (card_against_host && device < 0) { std::fprintf(stderr, "--card-against-host needs --device\n"); return 2; }
    std::printf("%s: ggml %s, %d threads; inputs 0x%08llx + %llu\n",
                card_against_host ? "card against the host routines" : "oracle", ggml_version(), threads,
                (unsigned long long) first, (unsigned long long) count);
    bool all_ok = true;
    std::vector<float> in(chunk), want(chunk), host(chunk), dev(device >= 0 ? chunk : 0);
    for (const Function& f : functions()) {
        if (!only.empty() && ("," + only + ",").find(std::string(",") + f.name + ",") == std::string::npos) continue;
        // one context per function: input, the graph's intermediates and output
        ggml_init_params ip{chunk * sizeof(float) * 8 + ggml_graph_overhead() + (1u << 20), nullptr, false};
        ggml_context* ctx = ggml_init(ip);
        if (!ctx) { std::fprintf(stderr, "ggml_init failed\n"); return 1; }
        ggml_tensor* x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, f.row, int64_t(chunk / f.row));
        ggml_tensor* y = f.graph(ctx, x);
        ggml_cgraph* g = ggml_new_graph(ctx);
        ggml_build_forward_expand(g, y);
        ggml_cplan plan = ggml_graph_plan(g, threads, nullptr);
        std::vector<uint8_t> work(plan.work_size);
        plan.work_data = work.data();
        Tally th, td;
        for (uint64_t base = first; base < first + count; base += chunk) {
            const size_t n = size_t(std::min<uint64_t>(chunk, first + count - base));
            for (size_t i = 0; i < chunk; ++i) in[i] = fn::bits_f(uint32_t(base + std::min<size_t>(i, n - 1)));
            parallel(threads, n, [&](size_t a, size_t b) { for (size_t i = a; i < b; ++i) host[i] = f.host(in[i]); });
            if (card_against_host) {
                std::memcpy(want.data(), host.data(), n * sizeof(float));
            } else {
                std::memcpy(x->data, in.data(), chunk * sizeof(float));
                if (ggml_graph_compute(g, &plan) != GGML_STATUS_SUCCESS) { std::fprintf(stderr, "compute failed\n"); return 1; }
                std::memcpy(want.data(), y->data, chunk * sizeof(float));
                for (size_t i = 0; i < n; ++i) th.add(fn::f_bits(in[i]), fn::f_bits(want[i]), fn::f_bits(host[i]));
            }
#ifdef NANO_FN_DEVICE
            if (device >= 0) {
                std::string err;
                if (!nano_fn_device_eval(f.name, in.data(), dev.data(), n, device, err)) {
                    std::fprintf(stderr, "card: %s\n", err.c_str());
                    return 1;
                }
                for (size_t i = 0; i < n; ++i) td.add(fn::f_bits(in[i]), fn::f_bits(want[i]), fn::f_bits(dev[i]));
            }
#endif
        }
        auto show = [&](const char* side, const Tally& t) {
            std::printf("%-10s %-5s compared %llu, differ %llu, NaN payload only %llu%s", f.name, side,
                        (unsigned long long) t.compared, (unsigned long long) t.differ,
                        (unsigned long long) t.nan_payload, t.differ ? ", first inputs:" : "");
            for (uint32_t e : t.examples) std::printf(" 0x%08x", e);
            std::printf("\n");
            if (t.differ) all_ok = false;
        };
        if (!card_against_host) show("host", th);
        if (device >= 0) show(card_against_host ? "card=host" : "card", td);
        ggml_free(ctx);
        std::fflush(stdout);
    }
    std::printf("%s\n", all_ok ? "T5 functions: all bit-identical (NaN results counted apart: equal as NaN, payloads may "
                                  "differ)" : "T5 functions: DIFFERENCES");
    return all_ok ? 0 : 1;
}
