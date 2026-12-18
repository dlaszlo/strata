// nano-trunk-t1: test T1 of plan step 3 for the trunk operators. Each operator runs on the oracle's recorded inputs
// (the full rows written by nano-oracle-rec) and must return the recorded bytes.
//
//   nano-trunk-t1 --model GGUF --rows DIR [--row-list 0,5,255] [--blocks 0,2,3,4,39] [--host] [--card DEV]
//                 [--card2 DEV] [--form 0|1] [--unroll 2|4|8] [--no-skip] [--seq-norm] [--out-second ROWS]
//
// The card options select one setting of every choice T3 compares (kernel form, loads in flight, zero skipping in
// the down products, the norms' fast path, the output split over --card and --card2); each setting must return the
// oracle's bytes, so all settings give the same bytes.
//
// --host runs the host versions of trunk_ref.hpp, --card DEV the card kernels on CUDA device DEV (both may be given).
// Stages per block: stream read and norm; the recurrent projections; the recurrent mixer (convolution, norms, state
// update, gate, norm); the output projection and stream write; the feed-forward part (read, up, activation, down,
// for routed blocks the routed tail from the recorded expert sum, write); the experts' input (moe read); and for
// block 39 the output step. Every compared tensor is reported as "row block stage tensor ok|DIFF (first index,
// values)"; the exit code is 1 when any differs.
//
// Locks: the model file is read only after ${XDG_RUNTIME_DIR}/nano-model.lock is held, and a card run also holds the
// GPU lock (taken second). Weights are copied out with pread, so no weight page is mapped.
#include "trunk_common.hpp"
#include "trunk_ref.hpp"
#if defined(NANO_CUDA)
#include "trunk_card_t1.hpp"
#endif

#include <cmath>
#include <cstdio>
#include <cstring>
#include <memory>
#include <optional>
#include <set>
#include <sstream>
#include <string>
#include <vector>

using namespace strata::nano;
using namespace strata::nano::t3;

namespace {

const char* arg(int argc, char** argv, const char* name) {
    for (int i = 1; i + 1 < argc; ++i)
        if (!std::strcmp(argv[i], name)) return argv[i + 1];
    return nullptr;
}
bool flag(int argc, char** argv, const char* name) {
    for (int i = 1; i < argc; ++i)
        if (!std::strcmp(argv[i], name)) return true;
    return false;
}
std::vector<int> ints(const char* s) {
    std::vector<int> v;
    std::stringstream ss(s);
    std::string c;
    while (std::getline(ss, c, ',')) {
        const auto d = c.find('-');
        if (d == std::string::npos) v.push_back(std::stoi(c));
        else {
            const int a = std::stoi(c.substr(0, d)), b = std::stoi(c.substr(d + 1));
            if (b < a) throw std::runtime_error("reversed range " + c);
            for (int i = a; i <= b; ++i) v.push_back(i);
        }
    }
    return v;
}

int failures = 0, checks = 0;

void compare(const char* who, int row, int block, const char* stage, const char* what, const float* got,
             const rows::Row& r, const rows::Node& want, size_t count = 0) {
    const float* w = r.f32(want);
    const size_t n = count ? count : want.bytes / 4;
    ++checks;
    for (size_t i = 0; i < n; ++i)
        if (std::memcmp(&got[i], &w[i], 4) != 0) {
            ++failures;
            size_t diffs = 0;
            for (size_t k = i; k < n; ++k) diffs += std::memcmp(&got[k], &w[k], 4) != 0;
            std::printf("%s row %d block %d %s %s DIFF at %zu of %zu (%zu differ): got %.9g want %.9g\n", who, row, block,
                        stage, what, i, n, diffs, double(got[i]), double(w[i]));
            return;
        }
    std::printf("%s row %d block %d %s %s ok (%zu)\n", who, row, block, stage, what, n);
}

// ------------------------------------------------------------------------------------------------- host stages
void host_block(Weights& wt, const rows::Row& r, const Block& b, const Taps& t) {
    const int i = b.index, row = r.row();
    std::vector<float> a(ref::W), x(ref::W);
    ref::stream_read_norm(r.f32(*t.s_in), wt.f32(bw(i, "hc_attn_read.weight")), wt.f32(bw(i, "attn_norm.weight")),
                          a.data(), x.data());
    compare("host", row, i, "read", "a", a.data(), r, *t.a_read);
    compare("host", row, i, "read", "x", x.data(), r, *t.a_x);
    std::vector<float> y_in;
    if (b.mixer == Mixer::Recurrent) {
        const float* ax = r.f32(*t.a_x);
        struct P { const char* name; const rows::Node* node; int rows; };
        const P ps[] = {{"attn_q.weight", t.q, 3072}, {"attn_k.weight", t.k, 9216}, {"attn_v.weight", t.v, 4608},
                        {"attn_gate.weight", t.gate, 1536}, {"ssm_beta.weight", t.beta, 72}, {"ssm_alpha.weight", t.alpha, 24}};
        for (const P& p : ps) {
            std::vector<float> o(p.rows);
            ref::gemv_bf16(wt.bf16(bw(i, p.name)), p.rows, ref::W, ax, o.data());
            compare("host", row, i, "proj", p.name, o.data(), r, *p.node);
        }
        // the recurrent mixer from the recorded projections, conv history and state
        std::vector<float> proj(ref::Rec::C);
        std::memcpy(proj.data(), r.f32(*t.q), 3072 * 4);
        std::memcpy(proj.data() + 3072, r.f32(*t.k), 9216 * 4);
        std::memcpy(proj.data() + 12288, r.f32(*t.v), 4608 * 4);
        std::vector<float> conv(r.f32(*t.conv_hist), r.f32(*t.conv_hist) + 3 * ref::Rec::C);
        std::vector<float> state(r.f32(*t.state_in), r.f32(*t.state_in) + 24 * 128 * 128);
        std::vector<float> co(ref::Rec::C), si(ref::Rec::C), at(3 * 3072), ga(1536), y(1536);
        ref::RecTrace tr{co.data(), si.data(), at.data(), ga.data()};
        ref::recurrent(proj.data(), r.f32(*t.gate), r.f32(*t.alpha), r.f32(*t.beta), conv.data(), state.data(),
                       wt.f32(bw(i, "ssm_conv1d.weight")), wt.f32(bw(i, "ssm_dt.bias")), wt.f32(bw(i, "ssm_a.weight")),
                       wt.f32(bw(i, "ssm_norm.weight")), y.data(), tr);
        compare("host", row, i, "rec", "conv", co.data(), r, *t.conv_out);
        compare("host", row, i, "rec", "silu", si.data(), r, *t.silu);
        compare("host", row, i, "rec", "attn", at.data(), r, *t.gdn, 3 * 3072);
        // the new state follows the attention part in the GATED_DELTA_NET node
        {
            const float* want = r.f32(*t.gdn) + 3 * 3072;
            ++checks;
            if (std::memcmp(state.data(), want, state.size() * 4) != 0) {
                ++failures;
                std::printf("host row %d block %d rec state DIFF\n", row, i);
            } else std::printf("host row %d block %d rec state ok (%zu)\n", row, i, state.size());
            // the conv history the oracle stores next is the last three inputs of conv_input
            std::vector<float> want_conv(3 * ref::Rec::C);
            const float* ci = r.f32(*t.conv_in);
            for (int c = 0; c < ref::Rec::C; ++c)
                for (int k = 0; k < 3; ++k) want_conv[c * 3 + k] = ci[c * 4 + 1 + k];
            ++checks;
            if (std::memcmp(conv.data(), want_conv.data(), want_conv.size() * 4) != 0) {
                ++failures;
                std::printf("host row %d block %d rec conv-history DIFF\n", row, i);
            } else std::printf("host row %d block %d rec conv-history ok\n", row, i);
        }
        compare("host", row, i, "rec", "gated", ga.data(), r, *t.gated);
        compare("host", row, i, "rec", "y", y.data(), r, *t.y);
    }
    // output projection (recurrent mixer only: the attention mixer's projection belongs to step 4) and stream write,
    // from the recorded mixer result
    {
        if (b.mixer == Mixer::Recurrent) {
            std::vector<float> o(ref::W);
            ref::gemv_bf16(wt.bf16(bw(i, "attn_output.weight")), ref::W, 1536, r.f32(*t.y), o.data());
            compare("host", row, i, "write", "out", o.data(), r, *t.out);
        }
        std::vector<float> mixed(3 * ref::W), written(3 * ref::W), s(3 * ref::W);
        ref::stream_write(r.f32(*t.s_in), wt.f32(bw(i, "hc_attn_mix.weight")), wt.f32(bw(i, "hc_attn_write.weight")),
                          r.f32(*t.out), mixed.data(), written.data(), s.data());
        compare("host", row, i, "write", "mixed", mixed.data(), r, *t.mix);
        compare("host", row, i, "write", "written", written.data(), r, *t.written);
        compare("host", row, i, "write", "streams", s.data(), r, *t.mid);
    }
    if (b.ffn != Ffn::None) {
        const bool dense = b.ffn == Ffn::Dense;
        const int hidden = dense ? Dims::dense_hidden : Dims::shared_hidden;
        std::vector<float> a2(ref::W), x2(ref::W), h(hidden), act(hidden), d(ref::W);
        ref::stream_read_norm(r.f32(*t.mid), wt.f32(bw(i, "hc_ffn_read.weight")), wt.f32(bw(i, "ffn_norm.weight")),
                              a2.data(), x2.data());
        compare("host", row, i, "ffn", "a", a2.data(), r, *t.f_read);
        compare("host", row, i, "ffn", "x", x2.data(), r, *t.f_x);
        ref::gemv_bf16(wt.bf16(bw(i, dense ? "ffn_up.weight" : "ffn_up_shexp.weight")), hidden, ref::W, r.f32(*t.f_x), h.data());
        compare("host", row, i, "ffn", "up", h.data(), r, *t.up);
        ref::relu2(r.f32(*t.up), hidden, act.data());
        compare("host", row, i, "ffn", "act", act.data(), r, *t.act);
        ref::gemv_bf16(wt.bf16(bw(i, dense ? "ffn_down.weight" : "ffn_down_shexp.weight")), ref::W, hidden, r.f32(*t.act), d.data());
        compare("host", row, i, "ffn", "down", d.data(), r, *t.down);
        std::vector<float> f(r.f32(*t.down), r.f32(*t.down) + ref::W);
        if (!dense) {
            std::vector<float> rx(Dims::latent), lu(ref::W);
            ref::rms_norm(r.f32(*t.moe_out), Dims::latent, ref::kEpsNorm, rx.data());
            const float* rw = wt.f32(bw(i, "ffn_routed_norm.weight"));
            for (int k = 0; k < Dims::latent; ++k) rx[k] = rx[k] * rw[k];
            compare("host", row, i, "routed", "norm", rx.data(), r, *t.r_x);
            ref::gemv_bf16(wt.bf16(bw(i, "ffn_latent_up.weight")), ref::W, Dims::latent, r.f32(*t.r_x), lu.data());
            compare("host", row, i, "routed", "latent_up", lu.data(), r, *t.lat_up);
            for (int k = 0; k < ref::W; ++k) f[k] = r.f32(*t.down)[k] + r.f32(*t.lat_up)[k];
            compare("host", row, i, "routed", "sum", f.data(), r, *t.f_sum);
            std::vector<float> ea(ref::W), ex(ref::W);
            ref::stream_read_norm(r.f32(*t.s_in), wt.f32(bw(i, "hc_moe_read.weight")),
                                  wt.f32(bw(i, "ffn_pre_exp_norm.weight")), ea.data(), ex.data());
            compare("host", row, i, "moe", "a", ea.data(), r, *t.moe_read);
            compare("host", row, i, "moe", "x", ex.data(), r, *t.moe_x);
            std::vector<float> lat(Dims::latent);
            ref::gemv_bf16(wt.bf16(bw(i, "ffn_latent_down.weight")), Dims::latent, ref::W, r.f32(*t.moe_x), lat.data());
            compare("host", row, i, "moe", "latent", lat.data(), r, *t.latent);
        }
        std::vector<float> mixed(3 * ref::W), written(3 * ref::W), s(3 * ref::W);
        ref::stream_write(r.f32(*t.mid), wt.f32(bw(i, "hc_ffn_mix.weight")), wt.f32(bw(i, "hc_ffn_write.weight")),
                          f.data(), mixed.data(), written.data(), s.data());
        compare("host", row, i, "ffn", "mixed", mixed.data(), r, *t.f_mix);
        compare("host", row, i, "ffn", "written", written.data(), r, *t.f_written);
        compare("host", row, i, "ffn", "streams", s.data(), r, *t.l_out);
    }
    if (t.logits) {
        std::vector<float> a3(ref::W), x3(ref::W);
        ref::stream_read_norm(r.f32(*t.l_out), wt.f32("hc_head_read.weight"), wt.f32("output_norm.weight"), a3.data(), x3.data());
        compare("host", row, i, "output", "a", a3.data(), r, *t.h_read);
        compare("host", row, i, "output", "x", x3.data(), r, *t.h_x);
        std::vector<float> lg(Dims::vocab);
        ref::gemv_bf16(wt.bf16("output.weight"), Dims::vocab, ref::W, r.f32(*t.h_x), lg.data());
        compare("host", row, i, "output", "logits", lg.data(), r, *t.logits);
    }
}

}  // namespace

int main(int argc, char** argv) {
    const char* model_path = arg(argc, argv, "--model");
    const char* dir = arg(argc, argv, "--rows");
    if (!model_path || !dir) {
        std::fprintf(stderr, "usage: nano-trunk-t1 --model GGUF --rows DIR [--row-list L] [--blocks L] [--host] [--card DEV]\n");
        return 2;
    }
    std::vector<int> row_list, blocks;
    try {
        row_list = ints(arg(argc, argv, "--row-list") ? arg(argc, argv, "--row-list") : "0,5,51,255,2049");
        blocks = ints(arg(argc, argv, "--blocks") ? arg(argc, argv, "--blocks") : "0,2,3,4,39");
    } catch (const std::exception& e) {
        std::fprintf(stderr, "nano-trunk-t1: bad list: %s\n", e.what());
        return 2;
    }
    const bool host = flag(argc, argv, "--host");
    const char* card = arg(argc, argv, "--card");
    if (!host && !card) { std::fprintf(stderr, "nano-trunk-t1: give --host, --card DEV or both\n"); return 2; }
    if (row_list.empty() || blocks.empty()) { std::fprintf(stderr, "nano-trunk-t1: empty row or block list\n"); return 2; }
    try {
        RuntimeLock model_lock("nano-model.lock");
        Model m(model_path);
        Weights wt(m);
#if defined(NANO_CUDA)
        std::unique_ptr<RuntimeLock> gpu_lock;
        std::unique_ptr<card::Trunk> ct;
        if (card) {
            TrunkConfig cfg;
            if (const char* v = arg(argc, argv, "--form")) cfg.form = std::atoi(v);
            if (const char* v = arg(argc, argv, "--unroll")) cfg.unroll = std::atoi(v);
            if (const char* v = arg(argc, argv, "--out-second")) cfg.out_rows_second = std::atoi(v);
            cfg.zero_skip = !flag(argc, argv, "--no-skip");
            cfg.force_seq_norm = flag(argc, argv, "--seq-norm");
            const char* card2 = arg(argc, argv, "--card2");
            if (const std::string why = cfg.invalid(); !why.empty()) throw std::runtime_error("card config: " + why);
            if (card2 && std::atoi(card2) == std::atoi(card)) throw std::runtime_error("--card2 must be another card");
            if (card2 && cfg.out_rows_second == 0) throw std::runtime_error("--card2 with --out-second 0 splits nothing");
            std::printf("card config: form %d unroll %d zero_skip %d seq_norm %d second card %s rows %d\n", cfg.form,
                        cfg.unroll, cfg.zero_skip, cfg.force_seq_norm, card2 ? card2 : "-", card2 ? cfg.out_rows_second : 0);
            gpu_lock = std::make_unique<RuntimeLock>("gpu.lock");
            ct = std::make_unique<card::Trunk>(std::atoi(card), card2 ? std::atoi(card2) : -1, m, wt, cfg);
            ct->on_plain = [](int blk, const char* st, const char* what, size_t first, size_t diffs, size_t n, float g,
                              float w) {
                ++checks;
                if (diffs) {
                    ++failures;
                    std::printf("card block %d %s %s DIFF at %zu of %zu (%zu differ): got %.9g want %.9g\n", blk, st,
                                what, first, n, diffs, double(g), double(w));
                } else std::printf("card block %d %s %s ok (%zu)\n", blk, st, what, n);
            };
        }
#else
        if (card) throw std::runtime_error("built without CUDA");
#endif
        for (int row : row_list) {
            rows::Row r(dir, row, [](uint64_t bytes) { require_floor(bytes + (256ull << 20), "before a row"); });
            for (int bi : blocks) {
                const Block& b = m.blocks().at(bi);
                const Taps t = taps(r, b);
                if (host) host_block(wt, r, b, t);
#if defined(NANO_CUDA)
                if (ct) ct->t1_block(r, b, t, [&](int blk, const char* st, const char* what, const float* got,
                                                   const rows::Node& want, size_t count) {
                    compare("card", row, blk, st, what, got, r, want, count);
                });
#endif
            }
        }
#if defined(NANO_CUDA)
        if (ct) std::printf("card counters: norm sums redone %llu, down outputs redone %llu\n", ct->card().norm_redos(),
                            ct->card().down_redos());
        ct.reset();
        gpu_lock.reset();
#endif
    } catch (const std::exception& e) {
        std::fprintf(stderr, "nano-trunk-t1: %s\n", e.what());
        return 2;
    }
    // what this run covered, so that a one-card run is never read as the two-card identity
    std::printf("T1 trunk: %d checks, %d differ; host %s, card %s, output %s\n", checks, failures, host ? "yes" : "no",
                card ? card : "no", !card ? "-" : arg(argc, argv, "--card2") ? "split over two cards" : "whole on one card");
    if (checks == 0) { std::fprintf(stderr, "nano-trunk-t1: no comparison was made\n"); return 1; }
    return failures ? 1 : 0;
}
