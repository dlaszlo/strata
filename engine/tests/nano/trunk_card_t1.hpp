// The card half of nano-trunk-t1: every step-3 kernel on the oracle's recorded inputs of one block and R rows, on the
// first card, and the output step split over the first and the second card.
#pragma once

#include "trunk_card.hpp"
#include "trunk_common.hpp"
#include "trunk_ref.hpp"

#include <cstring>
#include <functional>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace strata::nano::card {

using Cmp = std::function<void(int block, const char* stage, const char* what, const float* got, const rows::Node& want,
                               size_t count)>;

class Trunk {
public:
    // dev: the first card (trunk); dev2 < 0: the whole output matrix on the first card
    Trunk(int dev, int dev2, const Model& m, t3::Weights& wt, const TrunkConfig& cfg, int rows = 1)
        : m_(m), wt_(wt), cfg_(cfg), R(rows), c_(dev, cfg, rows) {
        if (dev2 >= 0 && cfg.out_rows_second > 0) c2_ = std::make_unique<TrunkCard>(dev2, cfg, rows);
    }
    ~Trunk() {
        if (have_) c_.release(cur_);
        c_.free(w_out_);
        c_.free(hr_);
        c_.free(on_);
        if (c2_) c2_->free(w_out2_);
    }

    void t1_block(const rows::Row& r, const Block& b, const t3::Taps& t, const Cmp& cmp) {
        if (R > 1 && c2_) throw std::invalid_argument("span T1 uses whole output on each device");
        use(b.index);
        const int i = b.index;
        Buf s_in(c_, R * 9216), mid(c_, R * 9216), s_out(c_, R * 9216), proj(c_, R * kern_proj), y(c_, R * 1536);
        Buf a(c_, R * 3072), x(c_, R * 3072), conv(c_, R * 16896), silu(c_, R * 16896), attn(c_, R * 1536), gated(c_, R * 1536);
        Buf out(c_, R * 3072), mixed(c_, R * 9216), written(c_, R * 9216);
        BlockDebug dbg;
        dbg.a = a.p; dbg.x = x.p; dbg.conv = conv.p; dbg.silu = silu.p; dbg.attn = attn.p; dbg.gated = gated.p;
        dbg.out = out.p; dbg.mixed = mixed.p; dbg.written = written.p;
        s_in.put(r.f32(*t.s_in));
        if (b.mixer == Mixer::Recurrent) {
            c_.proj(cur_, s_in.p, proj.p, R, &dbg);
            cmp(i, "read", "a", a.get().data(), *t.a_read, 0);
            cmp(i, "read", "x", x.get().data(), *t.a_x, 0);
            const auto pv = proj.get();
            const rows::Node* pn[6] = {t.q, t.k, t.v, t.gate, t.beta, t.alpha};
            const char* names[6] = {"attn_q", "attn_k", "attn_v", "attn_gate", "ssm_beta", "ssm_alpha"};
            const int offs[6] = {0, 3072, 12288, 16896, 18432, 18504};

            // the mixer from the recorded projections, conv history and state
            std::vector<float> rp(R * kern_proj);
            for (int k = 0; k < 6; ++k) {
                int width = (k == 5 ? kern_proj : offs[k + 1]) - offs[k];
                if (pn[k]->bytes != size_t(R * width) * 4) throw std::runtime_error("projection shape");
                std::vector<float> column(R * width);
                for (int j = 0; j < R; ++j) {
                    const int start = j * kern_proj + offs[k];
                    std::copy_n(pv.data() + start, width, column.data() + j * width);
                    std::copy_n(r.f32(*pn[k]) + j * width, width, rp.data() + start);
                }
                cmp(i, "proj", names[k], column.data(), *pn[k], column.size());
            }
            proj.put(rp.data());
            RecState st = c_.new_state();
            c_.put(st.conv, r.f32(*t.conv_hist), t.conv_hist->bytes);
            std::vector<float> s0(24 * 64 * 128);
            const float* sin = r.f32(*t.state_in);
            bool upper_zero = true;
            for (int h = 0; h < 24; ++h)
                for (int j = 0; j < 128; ++j)
                    for (int q = 0; q < 128; ++q) {
                        const float v = sin[(h * 128 + j) * 128 + q];
                        if (j < 64) s0[(h * 64 + j) * 128 + q] = v;
                        else upper_zero &= (v == 0.0f && !std::signbit(v));
                    }
            if (!upper_zero) throw std::runtime_error("recorded state has non-zero padded rows");
            c_.put(st.state, s0.data(), s0.size() * 4);
            c_.recurrent(cur_, st, proj.p, y.p, R, &dbg);
            cmp(i, "rec", "conv", conv.get().data(), *t.conv_out, 0);
            cmp(i, "rec", "silu", silu.get().data(), *t.silu, 0);
            // Read-out at the third update of each row. The final state follows all R read-outs.
            {
                const auto got = attn.get();
                std::vector<float> want(R * 1536);
                const float* g = r.f32(*t.gdn);
                for (int row = 0; row < R; ++row)
                    for (int h = 0; h < 24; ++h)
                        std::copy_n(g + row * 9216 + 6144 + h * 128, 64, want.data() + row * 1536 + h * 64);
                plain_cmp(i, "rec", "attn", got, want);
                std::vector<float> st_got(s0.size()), st_want(s0.size());
                c_.get(st_got.data(), st.state, st_got.size() * 4);
                for (int h = 0; h < 24; ++h)
                    for (int j = 0; j < 64; ++j)
                        for (int q = 0; q < 128; ++q) st_want[(h * 64 + j) * 128 + q] = g[R * 9216 + (h * 128 + j) * 128 + q];
                plain_cmp(i, "rec", "state", st_got, st_want);
                std::vector<float> cv(16896 * 3), cw(16896 * 3);
                c_.get(cv.data(), st.conv, cv.size() * 4);
                const float* ci = r.f32(*t.conv_in);
                for (int c = 0; c < 16896; ++c)
                    for (int k = 0; k < 3; ++k) cw[c * 3 + k] = ci[c * (R + 3) + R + k];
                plain_cmp(i, "rec", "conv-history", cv, cw);
            }
            cmp(i, "rec", "gated", gated.get().data(), *t.gated, 0);
            cmp(i, "rec", "y", y.get().data(), *t.y, 0);
            c_.release(st);
            y.put(r.f32(*t.y));
            c_.out_write(cur_, y.p, s_in.p, mid.p, R, &dbg);
            cmp(i, "write", "out", out.get().data(), *t.out, 0);
        } else {
            c_.read_norm(cur_, s_in.p, x.p, R);
            cmp(i, "read", "x", x.get().data(), *t.a_x, 0);
            out.put(r.f32(*t.out));
            c_.stream_write(cur_, out.p, s_in.p, mid.p, R, &dbg);
        }
        cmp(i, "write", "mixed", mixed.get().data(), *t.mix, 0);
        cmp(i, "write", "written", written.get().data(), *t.written, 0);
        cmp(i, "write", "streams", mid.get().data(), *t.mid, 0);
        if (b.ffn != Ffn::None) {
            const bool dense = b.ffn == Ffn::Dense;
            const int hidden = dense ? Dims::dense_hidden : Dims::shared_hidden;
            Buf fa(c_, R * 3072), fx(c_, R * 3072), up(c_, R * hidden), act(c_, R * hidden), down(c_, R * 3072), f(c_, R * 3072);
            Buf fm(c_, R * 9216), fw(c_, R * 9216), rx(c_, R * 768), lu(c_, R * 3072), moe(c_, R * 768), d(c_, R * 3072);
            BlockDebug fd;
            fd.f_a = fa.p; fd.f_x = fx.p; fd.up = up.p; fd.act = act.p; fd.down = down.p; fd.f = f.p;
            fd.f_mixed = fm.p; fd.f_written = fw.p; fd.r_x = rx.p; fd.lat_up = lu.p;
            mid.put(r.f32(*t.mid));
            c_.ffn_up(cur_, mid.p, R, &fd);
            cmp(i, "ffn", "a", fa.get().data(), *t.f_read, 0);
            cmp(i, "ffn", "x", fx.get().data(), *t.f_x, 0);
            cmp(i, "ffn", "up", up.get().data(), *t.up, 0);
            cmp(i, "ffn", "act", act.get().data(), *t.act, 0);
            // the down product from the recorded activation
            std::vector<uint16_t> ab(R * hidden);
            for (int k = 0; k < R * hidden; ++k) ab[k] = ref::to_bf16(r.f32(*t.act)[k]);
            c_.put(c_.act_bf16(), ab.data(), ab.size() * 2);
            if (dense) {
                c_.ffn_down(cur_, mid.p, s_out.p, nullptr, R, &fd);
                cmp(i, "ffn", "down", down.get().data(), *t.down, 0);
            } else {
                c_.ffn_down(cur_, mid.p, nullptr, d.p, R, &fd);
                cmp(i, "ffn", "down", d.get().data(), *t.down, 0);
                d.put(r.f32(*t.down));
                moe.put(r.f32(*t.moe_out));
                c_.routed_tail(cur_, moe.p, d.p, mid.p, s_out.p, R, &fd);
                cmp(i, "routed", "norm", rx.get().data(), *t.r_x, 0);
                cmp(i, "routed", "latent_up", lu.get().data(), *t.lat_up, 0);
                cmp(i, "routed", "sum", f.get().data(), *t.f_sum, 0);
                Buf ma(c_, R * 3072), mx(c_, R * 3072), lat(c_, R * 768);
                BlockDebug md;
                md.m_a = ma.p; md.m_x = mx.p;
                c_.moe_in(cur_, s_in.p, lat.p, R, &md);
                cmp(i, "moe", "a", ma.get().data(), *t.moe_read, 0);
                cmp(i, "moe", "x", mx.get().data(), *t.moe_x, 0);
                cmp(i, "moe", "latent", lat.get().data(), *t.latent, 0);
            }
            cmp(i, "ffn", "mixed", fm.get().data(), *t.f_mix, 0);
            cmp(i, "ffn", "written", fw.get().data(), *t.f_written, 0);
            cmp(i, "ffn", "streams", s_out.get().data(), *t.l_out, 0);
        }
        if (t.logits) output(r, t, cmp);
    }

    TrunkCard& card() { return c_; }

private:
    static constexpr int kern_proj = 18528;
    struct Buf {
        TrunkCard& c;
        size_t n;
        float* p;
        Buf(TrunkCard& card, size_t count) : c(card), n(count), p(static_cast<float*>(card.alloc(count * 4))) {}
        ~Buf() { c.free(p); }
        void put(const float* h) { c.put(p, h, n * 4); }
        std::vector<float> get() { std::vector<float> v(n); c.sync(); c.get(v.data(), p, n * 4); return v; }
    };

    void plain_cmp(int block, const char* stage, const char* what, const std::vector<float>& got,
                   const std::vector<float>& want) {
        size_t first = got.size(), diffs = 0;
        for (size_t k = 0; k < got.size(); ++k)
            if (std::memcmp(&got[k], &want[k], 4) != 0) { if (first == got.size()) first = k; ++diffs; }
        on_plain(block, stage, what, first, diffs, got.size(), diffs ? got[first] : 0.f, diffs ? want[first] : 0.f);
    }

    void use(int index) {
        if (have_ && cur_.index == index) return;
        if (have_) c_.release(cur_);
        have_ = false;
        cur_ = c_.upload(m_, index, [&](const std::string& name, uint64_t bytes) {
            const auto& v = wt_.raw(name);
            if (v.size() != bytes) throw std::runtime_error("size of " + name);
            return v.data();
        });
        have_ = true;
        // the host copies of this block's weights are not needed any more
        for (const Tensor& tt : m_.tensors())
            if (tt.block == index) wt_.drop(tt.name);
    }

    void output(const rows::Row& r, const t3::Taps& t, const Cmp& cmp) {
        const int V = Dims::vocab, second = c2_ ? cfg_.out_rows_second : 0, first = V - second;
        if (!w_out_) {
            const auto& w = wt_.raw("output.weight");
            w_out_ = static_cast<uint16_t*>(c_.alloc(uint64_t(first) * 3072 * 2));
            c_.put(w_out_, w.data(), uint64_t(first) * 3072 * 2);
            if (c2_) {
                w_out2_ = static_cast<uint16_t*>(c2_->alloc(uint64_t(second) * 3072 * 2));
                c2_->put(w_out2_, w.data() + uint64_t(first) * 3072 * 2, uint64_t(second) * 3072 * 2);
            }
            wt_.drop("output.weight");
            hr_ = static_cast<float*>(c_.alloc(12));
            on_ = static_cast<float*>(c_.alloc(3072 * 4));
            c_.put(hr_, wt_.f32("hc_head_read.weight"), 12);
            c_.put(on_, wt_.f32("output_norm.weight"), 3072 * 4);
        }
        Buf l(c_, R * 9216), x(c_, R * 3072), lg(c_, R * size_t(V));
        l.put(r.f32(*t.l_out));
        c_.output_from_streams(hr_, on_, l.p, w_out_, first, lg.p, V, R, x.p);
        std::vector<float> logits = lg.get();
        const std::vector<float> xv = x.get();
        cmp(Dims::blocks - 1, "output", "x", xv.data(), *t.h_x, 0);
        if (c2_) {
            float* x2 = static_cast<float*>(c2_->alloc(3072 * 4));
            float* lg2 = static_cast<float*>(c2_->alloc(uint64_t(second) * 4));
            c2_->put(x2, xv.data(), 3072 * 4);
            c2_->output_from_x(x2, w_out2_, second, lg2, second, 1);
            c2_->sync();
            c2_->get(logits.data() + first, lg2, uint64_t(second) * 4);
            c2_->free(x2);
            c2_->free(lg2);
        }
        cmp(Dims::blocks - 1, "output", c2_ ? "logits-split" : "logits-whole", logits.data(), *t.logits, 0);
    }

public:
    std::function<void(int, const char*, const char*, size_t, size_t, size_t, float, float)> on_plain;

private:
    const Model& m_;
    t3::Weights& wt_;
    TrunkConfig cfg_;
    int R;
    TrunkCard c_;
    std::unique_ptr<TrunkCard> c2_;
    DevBlock cur_;
    bool have_ = false;
    uint16_t *w_out_ = nullptr, *w_out2_ = nullptr;
    float *hr_ = nullptr, *on_ = nullptr;
};

}  // namespace strata::nano::card
