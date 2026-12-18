// T6 for Nano's trunk (plan step 3): the card chains the first three blocks (recurrent with a dense part twice, then
// recurrent only: no attention and no experts, so the chain is step 3's alone) over a run of recorded rows, from the
// token's embedding, with the recurrent state carried from row to row. Checked against nodes.tsv, bit for bit:
//   - the streams after every block of every row (l_out-B),
//   - the recurrent state (new_state-B, 128 x 128 x 24: the card keeps the 64 used rows of each head, so its state is
//     padded with zero rows before hashing) and the convolution's 3-row history (conv_input-B (view)) at the end of
//     every span, so with --span 1 after every row,
//   - the kernel launches of every span of 1, 2, 4 or 8 rows against this step's budget (trunk.hpp): 5 for a
//     recurrent block with a dense part, 3 for a recurrent-only block; one launch more fails the run.
// --drift also runs a 64-bit model of the first block's recurrence on the card's own projections and reports how
// far the card's (and so the oracle's) 32-bit state drifts from it, for information.
//
//   nano-trunk-t6 --model GGUF --rows DIR --card DEV [--from ROW] [--to ROW] [--span S] [--drift]
//                 [--form 0|1] [--unroll 2|4|8] [--no-skip] [--seq-norm]
//                 [--time REPS [--card2 DEV] [--out-second ROWS]]
//
// --time (for a quiet machine only; the numbers mean nothing on a busy one): after the checks, every block is
// launched REPS times on spans of 1 and 8 rows and the output step REPS times, on the first card and, with --card2,
// the second card's share of the output rows alone; mean milliseconds per call, launch costs included.
//
// --from 0 starts from the empty state; any other row starts from the recurrent state the oracle recorded in that
// row's full recording (the row must be among the full rows). The plan's T6 asks for a non-zero start and at least
// 2,400 positions; the summary line says whether this run met that or was a partial run.
#include "trunk_card.hpp"
#include "trunk_common.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <chrono>
#include <cstring>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
#include <vector>

using namespace strata::nano;
using namespace strata::nano::t3;

namespace {

const char* arg(int argc, char** argv, const char* name) {
    for (int k = 1; k + 1 < argc; ++k)
        if (!std::strcmp(argv[k], name)) return argv[k + 1];
    return nullptr;
}
bool flag(int argc, char** argv, const char* name) {
    for (int k = 1; k < argc; ++k)
        if (!std::strcmp(argv[k], name)) return true;
    return false;
}
int int_arg(int argc, char** argv, const char* name, int def) {
    const char* v = arg(argc, argv, name);
    if (!v) return def;
    char* end = nullptr;
    const long x = std::strtol(v, &end, 10);
    if (!*v || *end || x < 0 || x > 1000000) throw std::runtime_error(std::string("bad ") + name + " " + v);
    return int(x);
}

constexpr int kBlocks = 3;
constexpr int kStreams = 9216;
constexpr int kBudget[kBlocks] = {5, 5, 3};   // trunk.hpp: recurrent + dense, recurrent + dense, recurrent only
constexpr int kC = 16896, kH = 24, kK = 128, kV = 64;

// A 64-bit model of one recurrent block's state (conv history and the 64 used rows of each head), fed with the
// card's 32-bit projections of each row.
struct Drift64 {
    std::vector<double> conv, S;   // conv [c][3], S [h][j<64][i]
    std::vector<float> conv_w, dt, a;
    void init(const std::vector<float>& c0, const std::vector<float>& s0) {
        conv.assign(c0.begin(), c0.end());
        S.assign(s0.begin(), s0.end());
    }
    void step(const float* p) {
        std::vector<double> xs(kC);
        for (int c = 0; c < kC; ++c) {
            const double in[4] = {conv[c * 3], conv[c * 3 + 1], conv[c * 3 + 2], double(p[c])};
            double x = 0;
            for (int t = 0; t < 4; ++t) x += in[t] * double(conv_w[c * 4 + t]);
            conv[c * 3] = in[1];
            conv[c * 3 + 1] = in[2];
            conv[c * 3 + 2] = in[3];
            xs[c] = x / (1.0 + std::exp(-x));
        }
        auto norm = [&](const double* x, double* y) {
            double ss = 0;
            for (int i = 0; i < kK; ++i) ss += x[i] * x[i];
            const double sc = 1.0 / std::sqrt(ss / kK + 1e-6 / 128) / std::sqrt(double(kK));
            for (int i = 0; i < kK; ++i) y[i] = x[i] * sc;
        };
        for (int h = 0; h < kH; ++h) {
            const double al = double(p[18504 + h]) + double(dt[h]);
            const double g = (al > 30 ? al : std::log1p(std::exp(al))) * double(a[h]);
            const double d = std::exp(g);
            double* Sh = &S[size_t(h) * kV * kK];
            for (int e = 0; e < kV * kK; ++e) Sh[e] *= d;
            for (int u = 0; u < 3; ++u) {
                double k[kK];
                norm(&xs[3072 + (u * kH + h) * kK], k);
                const double b = 1.0 / (1.0 + std::exp(-double(p[18432 + u * kH + h])));
                for (int j = 0; j < kV; ++j) {
                    double dot = 0;
                    for (int i = 0; i < kK; ++i) dot += Sh[j * kK + i] * k[i];
                    const double delta = (xs[12288 + (u * kH + h) * kV + j] - dot) * b;
                    for (int i = 0; i < kK; ++i) Sh[j * kK + i] += k[i] * delta;
                }
            }
        }
    }
};

}  // namespace

int main(int argc, char** argv) {
    const char* model_path = arg(argc, argv, "--model");
    const char* dir = arg(argc, argv, "--rows");
    const char* card = arg(argc, argv, "--card");
    if (!model_path || !dir || !card) {
        std::fprintf(stderr, "usage: nano-trunk-t6 --model GGUF --rows DIR --card DEV [--from R] [--to R] [--span S]\n");
        return 2;
    }
    int checks = 0, failures = 0, run_from = 0, run_n = 0;
    try {
        // the tokens and the oracle's hashes of every block's streams
        std::vector<int> tokens;
        {
            std::ifstream f(std::string(dir) + "/tokens.txt");
            for (int t; f >> t;) tokens.push_back(t);
            if (tokens.empty()) throw std::runtime_error("no tokens.txt");
        }
        const int from = int_arg(argc, argv, "--from", 0);
        const int to = int_arg(argc, argv, "--to", int(tokens.size()) - 1);
        const int span = int_arg(argc, argv, "--span", 8);
        if (from > to || to >= int(tokens.size())) throw std::runtime_error("bad --from/--to");
        if (span < 1 || span > 64) throw std::runtime_error("--span must be in 1..64");
        const bool drift = flag(argc, argv, "--drift");
        const int N = to - from + 1;
        run_from = from;
        run_n = N;
        // per row and block: [0] the streams, [1] the recurrent state, [2] the convolution history
        std::vector<uint64_t> want(size_t(N) * kBlocks * 3, 0);
        std::vector<char> have(want.size(), 0);
        {
            std::ifstream f(std::string(dir) + "/nodes.tsv");
            if (!f) throw std::runtime_error("no nodes.tsv");
            std::string line;
            while (std::getline(f, line)) {
                std::vector<std::string> c;
                std::stringstream ss(line);
                for (std::string x; std::getline(ss, x, '\t');) c.push_back(x);
                if (c.size() < 7) continue;
                int kind = -1, blk = 0;
                const char* shape = nullptr;
                if (c[2].rfind("l_out-", 0) == 0) kind = 0, blk = std::atoi(c[2].c_str() + 6), shape = "3,3072,1,1";
                else if (c[2].rfind("new_state-", 0) == 0) kind = 1, blk = std::atoi(c[2].c_str() + 10), shape = "128,128,24,1";
                else if (c[2].rfind("conv_input-", 0) == 0 && c[2].size() > 7 && c[2].compare(c[2].size() - 7, 7, " (view)") == 0)
                    kind = 2, blk = std::atoi(c[2].c_str() + 11), shape = "3,16896,1,1";
                if (kind < 0) continue;
                const int row = std::atoi(c[0].c_str());
                if (row < from || row > to || blk >= kBlocks) continue;
                if (c[4] != "f32" || c[5] != shape) throw std::runtime_error("unexpected node: " + line);
                const size_t k = (size_t(row - from) * kBlocks + blk) * 3 + kind;
                want[k] = std::stoull(c[6], nullptr, 16);
                have[k] = 1;
            }
            for (size_t k = 0; k < have.size(); ++k)
                if (!have[k]) throw std::runtime_error("nodes.tsv lacks node kind " + std::to_string(k % 3) + " of block " +
                                                       std::to_string(k / 3 % kBlocks) + " in row " +
                                                       std::to_string(from + int(k / 3 / kBlocks)));
        }

        TrunkConfig cfg;
        if (const char* v = arg(argc, argv, "--form")) cfg.form = std::atoi(v);
        if (const char* v = arg(argc, argv, "--unroll")) cfg.unroll = std::atoi(v);
        if (const char* v = arg(argc, argv, "--out-second")) cfg.out_rows_second = std::atoi(v);
        cfg.zero_skip = !flag(argc, argv, "--no-skip");
        cfg.force_seq_norm = flag(argc, argv, "--seq-norm");
        if (const std::string why = cfg.invalid(); !why.empty()) throw std::runtime_error("card config: " + why);
        std::printf("T6 config: rows %d..%d span %d form %d unroll %d zero_skip %d seq_norm %d\n", from, to, span, cfg.form,
                    cfg.unroll, cfg.zero_skip, cfg.force_seq_norm);

        RuntimeLock model_lock("nano-model.lock");
        Model m(model_path);
        Weights wt(m);
        require_floor(uint64_t(N) * kStreams * 4 * 2, "before the streams");

        // the embeddings, repeated into the three streams (the oracle's GET_ROWS of BF16 and REPEAT are exact)
        std::vector<float> s(size_t(N) * kStreams);
        {
            const Tensor* e = m.find("token_embd.weight");
            if (!e || e->type != kBF16) throw std::runtime_error("token_embd.weight is not BF16");
            std::vector<uint16_t> row(3072);
            for (int r = 0; r < N; ++r) {
                const int tok = tokens[from + r];
                if (tok < 0 || tok >= Dims::vocab) throw std::runtime_error("token out of range");
                if (!m.file().pread_at(e->offset + uint64_t(tok) * 3072 * 2, row.data(), 3072 * 2))
                    throw std::runtime_error("short read of an embedding");
                for (int j = 0; j < 3072; ++j) {
                    uint32_t u = uint32_t(row[j]) << 16;
                    float v;
                    std::memcpy(&v, &u, 4);
                    for (int q = 0; q < 3; ++q) s[size_t(r) * kStreams + j * 3 + q] = v;
                }
            }
        }

        // the recorded recurrent state of the first row, when not starting from the empty state
        std::vector<std::vector<float>> conv0(kBlocks), state0(kBlocks);
        if (from > 0) {
            rows::Row r(dir, from, [](uint64_t bytes) { require_floor(bytes + (256ull << 20), "before a row"); });
            for (int b = 0; b < kBlocks; ++b) {
                const Taps t = taps(r, m.blocks().at(b));
                if (t.conv_hist->bytes != 16896ull * 3 * 4 || t.state_in->bytes != 24ull * 128 * 128 * 4)
                    throw std::runtime_error("unexpected recorded state size");
                const float* c = r.f32(*t.conv_hist);
                conv0[b].assign(c, c + 16896 * 3);
                const float* st = r.f32(*t.state_in);
                state0[b].resize(24 * 64 * 128);
                for (int h = 0; h < 24; ++h)
                    for (int j = 0; j < 128; ++j)
                        for (int q = 0; q < 128; ++q) {
                            const float v = st[(h * 128 + j) * 128 + q];
                            if (j < 64) state0[b][(h * 64 + j) * 128 + q] = v;
                            else if (v != 0.0f || std::signbit(v))
                                throw std::runtime_error("recorded state has non-zero padded rows");
                        }
            }
        }

        const int reps = int_arg(argc, argv, "--time", 0);
        const char* card2 = arg(argc, argv, "--card2");
        if (card2 && std::atoi(card2) == std::atoi(card)) throw std::runtime_error("--card2 must be another card");
        if (card2 && (reps == 0 || cfg.out_rows_second == 0)) throw std::runtime_error("--card2 needs --time and a share");
        if (reps > 0 && span < 8 && N >= 8) std::printf("note: --span %d, so spans of 8 are not timed\n", span);
        RuntimeLock gpu_lock("gpu.lock");
        TrunkCard c(std::atoi(card), cfg, span);
        float* tb = reps > 0 ? static_cast<float*>(c.alloc(uint64_t(std::min(span, 8)) * kStreams * 4)) : nullptr;
        float* sa = static_cast<float*>(c.alloc(uint64_t(N) * kStreams * 4));
        float* sb = static_cast<float*>(c.alloc(uint64_t(N) * kStreams * 4));
        c.put(sa, s.data(), s.size() * 4);
        for (int b = 0; b < kBlocks; ++b) {
            DevBlock db = c.upload(m, b, [&](const std::string& name, uint64_t bytes) {
                const auto& v = wt.raw(name);
                if (v.size() != bytes) throw std::runtime_error("size of " + name);
                return v.data();
            });
            for (const Tensor& tt : m.tensors())
                if (tt.block == b) wt.drop(tt.name);
            RecState st = c.new_state();
            if (from > 0) {
                c.put(st.conv, conv0[b].data(), conv0[b].size() * 4);
                c.put(st.state, state0[b].data(), state0[b].size() * 4);
            }
            Drift64 d64;
            float* pj = nullptr;
            std::vector<float> ph;
            if (drift && b == 0) {
                d64.conv_w.assign(wt.f32(bw(0, "ssm_conv1d.weight")), wt.f32(bw(0, "ssm_conv1d.weight")) + kC * 4);
                d64.dt.assign(wt.f32(bw(0, "ssm_dt.bias")), wt.f32(bw(0, "ssm_dt.bias")) + kH);
                d64.a.assign(wt.f32(bw(0, "ssm_a.weight")), wt.f32(bw(0, "ssm_a.weight")) + kH);
                d64.init(from > 0 ? conv0[0] : std::vector<float>(kC * 3, 0.0f),
                         from > 0 ? state0[0] : std::vector<float>(kH * kV * kK, 0.0f));
                pj = static_cast<float*>(c.alloc(uint64_t(span) * 18528 * 4));
                ph.resize(size_t(span) * 18528);
            }
            int spans = 0, bad = 0, bad_state = 0, over = 0;
            std::vector<float> cs(kC * 3), ss(kH * kV * kK), full(size_t(kH) * kK * kK, 0.0f);
            for (int r0 = 0; r0 < N; r0 += span, ++spans) {
                const int n = std::min(span, N - r0);
                if (pj) {   // the 64-bit model's input: this span's projections (an extra launch, outside the count)
                    c.proj(db, sa + size_t(r0) * kStreams, pj, n, nullptr);
                    c.sync();
                    c.get(ph.data(), pj, size_t(n) * 18528 * 4);
                    for (int r = 0; r < n; ++r) d64.step(ph.data() + size_t(r) * 18528);
                }
                c.reset_launches();
                c.block(db, &st, sa + size_t(r0) * kStreams, sb + size_t(r0) * kStreams, n, nullptr, nullptr, nullptr,
                        nullptr);
                if ((n == 1 || n == 2 || n == 4 || n == 8) && c.launches() > (unsigned long long) kBudget[b]) {
                    if (over < 3) std::printf("block %d span at row %d: %llu launches, budget %d\n", b, from + r0,
                                              c.launches(), kBudget[b]);
                    ++over;
                }
                // the state at the span's last row
                c.sync();
                c.get(cs.data(), st.conv, cs.size() * 4);
                c.get(ss.data(), st.state, ss.size() * 4);
                for (int h = 0; h < kH; ++h)
                    std::memcpy(&full[size_t(h) * kK * kK], &ss[size_t(h) * kV * kK], size_t(kV) * kK * 4);
                const size_t k = (size_t(r0 + n - 1) * kBlocks + b) * 3;
                const uint64_t hs = rows::node_hash_f32(full.data(), full.size() * 4);
                const uint64_t hc = rows::node_hash_f32(cs.data(), cs.size() * 4);
                checks += 2;
                if (hs != want[k + 1] || hc != want[k + 2]) {
                    if (bad_state < 5) std::printf("block %d row %d: state %s, conv history %s\n", b, from + r0 + n - 1,
                                                   hs == want[k + 1] ? "ok" : "DIFF", hc == want[k + 2] ? "ok" : "DIFF");
                    bad_state += (hs != want[k + 1]) + (hc != want[k + 2]);
                }
            }
            if (pj) {
                double mx = 0, ref = 0;
                for (size_t e = 0; e < ss.size(); ++e) {
                    mx = std::max(mx, std::fabs(double(ss[e]) - d64.S[e]));
                    ref = std::max(ref, std::fabs(d64.S[e]));
                }
                std::printf("block 0 drift after %d rows (information): 32-bit state vs 64-bit model max abs %.3g, "
                            "normalised %.3g\n", N, mx, ref > 0 ? mx / ref : 0.0);
                c.free(pj);
            }
            c.get(s.data(), sb, s.size() * 4);
            for (int r = 0; r < N; ++r) {
                const uint64_t h = rows::node_hash_f32(s.data() + size_t(r) * kStreams, size_t(kStreams) * 4);
                const uint64_t w = want[(size_t(r) * kBlocks + b) * 3];
                ++checks;
                if (h != w) {
                    if (bad < 5) std::printf("block %d row %d: streams hash %016llx want %016llx\n", b, from + r,
                                             (unsigned long long) h, (unsigned long long) w);
                    ++bad;
                }
            }
            failures += bad + bad_state + over;
            std::printf("block %d: streams of %d of %d rows differ; %d state checks differ over %d spans; %d spans over "
                        "the budget of %d launches\n", b, bad, N, bad_state, spans, over, kBudget[b]);
            if (reps > 0) {   // timing: the state is no longer checked, the output goes to a scratch buffer
                for (int n : {1, 8}) {
                    if (n > span || n > N) continue;
                    c.sync();
                    const auto t0 = std::chrono::steady_clock::now();
                    for (int k = 0; k < reps; ++k)
                        c.block(db, &st, sa, tb, n, nullptr, nullptr, nullptr, nullptr);
                    c.sync();
                    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
                    std::printf("time block %d span %d: %.4f ms per call (%d calls)\n", b, n, ms / reps, reps);
                }
            }
            c.release(st);
            c.release(db);
            std::swap(sa, sb);
            if (bad || bad_state) break;   // the next block would only repeat this difference
        }
        std::printf("counters: norm sums redone %llu, down outputs redone %llu\n", c.norm_redos(), c.down_redos());
        if (reps > 0) {   // the output step: the first card's rows, and the second card's share alone
            const int V = Dims::vocab, second = card2 ? cfg.out_rows_second : 0, first = V - second;
            const auto& w = wt.raw("output.weight");
            float* hr = static_cast<float*>(c.alloc(12));
            float* on = static_cast<float*>(c.alloc(3072 * 4));
            c.put(hr, wt.f32("hc_head_read.weight"), 12);
            c.put(on, wt.f32("output_norm.weight"), 3072 * 4);
            uint16_t* w1 = static_cast<uint16_t*>(c.alloc(uint64_t(first) * 3072 * 2));
            c.put(w1, w.data(), uint64_t(first) * 3072 * 2);
            float* lg = static_cast<float*>(c.alloc(uint64_t(V) * 4));
            float* x = static_cast<float*>(c.alloc(3072 * 4));
            auto timed = [&](TrunkCard& cc, const char* what, auto&& call) {
                cc.sync();
                const auto t0 = std::chrono::steady_clock::now();
                for (int k = 0; k < reps; ++k) call();
                cc.sync();
                const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
                std::printf("time %s: %.4f ms per call (%d calls)\n", what, ms / reps, reps);
            };
            const std::string l1 = "output on card " + std::string(card) + " (" + std::to_string(first) + " rows)";
            timed(c, l1.c_str(), [&] { c.output_from_streams(hr, on, sa, w1, first, lg, V, 1, x); });
            c.free(w1);
            c.free(lg);
            c.free(hr);
            c.free(on);
            if (card2) {
                TrunkCard c2(std::atoi(card2), cfg, 1);
                uint16_t* w2 = static_cast<uint16_t*>(c2.alloc(uint64_t(second) * 3072 * 2));
                c2.put(w2, w.data() + uint64_t(first) * 3072 * 2, uint64_t(second) * 3072 * 2);
                float* x2 = static_cast<float*>(c2.alloc(3072 * 4));
                float* lg2 = static_cast<float*>(c2.alloc(uint64_t(second) * 4));
                std::vector<float> xh(3072);
                c.sync();
                c.get(xh.data(), x, 3072 * 4);
                c2.put(x2, xh.data(), 3072 * 4);
                const std::string l2 = "output on card " + std::string(card2) + " (" + std::to_string(second) + " rows)";
                timed(c2, l2.c_str(), [&] { c2.output_from_x(x2, w2, second, lg2, second, 1); });
                c2.free(w2);
                c2.free(x2);
                c2.free(lg2);
            }
            wt.drop("output.weight");
            c.free(x);
        }
        c.free(tb);
        c.free(sa);
        c.free(sb);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "nano-trunk-t6: %s\n", e.what());
        return 2;
    }
    std::printf("T6 trunk chain: %d checks, %d differ; %s start at row %d over %d positions: %s\n", checks, failures,
                run_from > 0 ? "recorded" : "empty", run_from, run_n,
                run_from > 0 && run_n >= 2400 ? "the plan's T6 setting" : "a partial run, not the plan's T6 (needs a "
                                                                           "non-zero start and >= 2400 positions)");
    if (checks == 0) return 1;
    return failures ? 1 : 0;
}
