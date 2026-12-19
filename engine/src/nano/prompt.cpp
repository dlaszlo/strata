// Prompt reading (prompt.hpp): the host scheduler of the three paths. The short path drives the existing multi-row
// kernels of the trunk (trunk_card.hpp), the attention mixer (attn.hpp) and the router (join_dev.hpp); the medium and
// long paths add the wide kernels of prompt_dev.hpp.
#include "prompt.hpp"

#include "attn.hpp"
#include "experts.hpp"
#include "join_dev.hpp"
#include "join_parts.hpp"
#include "memory.hpp"
#include "router.hpp"
#include "trunk_card.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace strata::nano::prompt {
namespace {

constexpr int kW = Dims::width;
constexpr int kS = 3 * kW;   // floats of one row's three streams
constexpr int kAttnRows = 4; // rows per attn::forward call (its span limit)

void check(cudaError_t e, const char* what) {
    if (e != cudaSuccess) throw std::runtime_error(std::string("prompt: ") + what + ": " + cudaGetErrorString(e));
}

}  // namespace

struct Reader::Impl {
    join::Session& session;
    join::Parts P;
    Options opt;
    Path last = Path::Auto;
    Stats st;

    // short path: the trunk's multi-row launches with this reader's own scratch (the weights are the session's)
    int short_rows = 0;
    std::unique_ptr<TrunkCard> sc;
    std::vector<void*> own;
    float *s_a = nullptr, *s_b = nullptr, *x_att = nullptr, *att_y = nullptr, *att_all = nullptr, *x_moe = nullptr,
          *latent = nullptr, *moe_sum = nullptr, *probs = nullptr, *sel = nullptr, *rw = nullptr, *r_host = nullptr,
          *logits = nullptr;
    uint16_t* emb = nullptr;
    uint8_t* codes = nullptr;
    int32_t *picks = nullptr, *tie = nullptr;
    unsigned* done = nullptr;
    void* attn_base = nullptr;
    attn::DevScratch ascratch;
    // host side
    std::vector<int32_t> picks_h, tie_h;
    std::vector<float> weights_h, probs_h, sel_h, out_h;
    std::vector<xp::BlockQ8> codes_h;
    std::vector<uint16_t> emb_h;

    Impl(join::Session& s, const Options& o) : session(s), P(s.parts()), opt(o) {
        if (o.short_max < 1 || o.medium_max < o.short_max || o.span < 1 || o.tile < 0 || o.attn_rows < 1)
            throw std::invalid_argument("prompt: options out of range");
    }
    ~Impl() {
        try { sync(); } catch (...) {}
        for (void* p : own) cudaFree(p);
    }

    void sync() {
        check(cudaSetDevice(P.device), "cudaSetDevice");
        check(cudaGetLastError(), "kernel launch");
        check(cudaDeviceSynchronize(), "cudaDeviceSynchronize");
    }
    template <typename T>
    T* buf(uint64_t count) {
        void* p = P.card->alloc(count * sizeof(T));   // checks the card's free memory first
        own.push_back(p);
        return static_cast<T*>(p);
    }
    void put(void* d, const void* h, uint64_t n) { check(cudaMemcpy(d, h, n, cudaMemcpyHostToDevice), "copy to card"); }
    void get(void* h, const void* d, uint64_t n) { check(cudaMemcpy(h, d, n, cudaMemcpyDeviceToHost), "copy from card"); }

    // the short path's buffers, for passes of up to R rows (taken on first use, kept)
    void need_short(int R) {
        if (R <= short_rows) return;
        if (short_rows) throw std::logic_error("prompt: short buffers are sized once");
        check(cudaSetDevice(P.device), "cudaSetDevice");
        sc = std::make_unique<TrunkCard>(P.device, P.trunk, R);
        s_a = buf<float>(uint64_t(R) * kS);
        s_b = buf<float>(uint64_t(R) * kS);
        x_att = buf<float>(uint64_t(R) * kW);
        att_y = buf<float>(uint64_t(R) * kW);
        att_all = buf<float>(uint64_t(R) * 4096);
        x_moe = buf<float>(uint64_t(R) * kW);
        latent = buf<float>(uint64_t(R) * xp::kIn);
        moe_sum = buf<float>(uint64_t(R) * xp::kIn);
        probs = buf<float>(uint64_t(R) * xp::kExperts);
        sel = buf<float>(uint64_t(R) * xp::kExperts);
        rw = buf<float>(uint64_t(R) * xp::kUsed);
        r_host = buf<float>(uint64_t(R) * xp::kUsed * xp::kIn);
        logits = buf<float>(Dims::vocab);
        emb = buf<uint16_t>(uint64_t(R) * kW);
        codes = buf<uint8_t>(uint64_t(R) * xp::kInCodeBytes);
        picks = buf<int32_t>(uint64_t(R) * xp::kUsed);
        tie = buf<int32_t>(uint64_t(R));
        done = buf<unsigned>(uint64_t(R));
        check(cudaMemset(done, 0, size_t(R) * sizeof(unsigned)), "cudaMemset");   // the router leaves them zero
        const size_t sb = attn::scratch_bytes(kAttnRows, P.capacity);
        attn_base = P.card->alloc(sb + 256);
        own.push_back(attn_base);
        void* base = reinterpret_cast<void*>((reinterpret_cast<uintptr_t>(attn_base) + 255) & ~uintptr_t(255));
        ascratch = attn::scratch_layout(base, kAttnRows, P.capacity);
        attn::scratch_clear(ascratch, nullptr);
        picks_h.resize(size_t(R) * xp::kUsed);
        tie_h.resize(size_t(R));
        weights_h.resize(size_t(R) * xp::kUsed);
        probs_h.resize(size_t(R) * xp::kExperts);
        sel_h.resize(size_t(R) * xp::kExperts);
        out_h.resize(size_t(R) * xp::kUsed * xp::kIn);
        codes_h.resize(size_t(R) * xp::kInBlocks);
        emb_h.resize(size_t(R) * kW);
        mid_ = buf<float>(uint64_t(R) * kS);
        proj_ = buf<float>(uint64_t(R) * 18528);
        y_ = buf<float>(uint64_t(R) * 4096);
        d_ = buf<float>(uint64_t(R) * kW);
        short_rows = R;
    }

    // The embedding rows of `n` tokens (BF16, from the file) widened and repeated into the three streams.
    void embed_rows(const int* tokens, int n, float* streams) {
        const Tensor& e = P.m->embedding();
        for (int i = 0; i < n; ++i) {
            if (tokens[i] < 0 || tokens[i] >= Dims::vocab) throw std::out_of_range("prompt: token outside the vocabulary");
            if (!P.m->file().pread_at(e.offset + uint64_t(tokens[i]) * kW * 2, emb_h.data() + size_t(i) * kW, size_t(kW) * 2))
                throw std::runtime_error("prompt: short read of an embedding row");
        }
        put(emb, emb_h.data(), size_t(n) * kW * 2);
        for (int i = 0; i < n; ++i) join::dev::embed(emb + size_t(i) * kW, streams + size_t(i) * kS, kW, nullptr);
    }

    // The router's picks and weights of R rows on the host, a flagged row replayed there (plan 4.6), and the
    // corrected ones back on the card before any consumer reads them; the coded latent on the host.
    void route_host(int R) {
        get(tie_h.data(), tie, size_t(R) * 4);
        get(picks_h.data(), picks, size_t(R) * xp::kUsed * 4);
        get(weights_h.data(), rw, size_t(R) * xp::kUsed * 4);
        uint64_t flagged = 0;
        for (int r = 0; r < R; ++r) flagged += tie_h[size_t(r)] != 0;
        if (flagged) {
            get(probs_h.data(), probs, size_t(R) * xp::kExperts * 4);
            get(sel_h.data(), sel, size_t(R) * xp::kExperts * 4);
            router::replay_ties(R, probs_h.data(), sel_h.data(), picks_h.data(), weights_h.data(), tie_h.data());
            put(picks, picks_h.data(), size_t(R) * xp::kUsed * 4);
            put(rw, weights_h.data(), size_t(R) * xp::kUsed * 4);
            P.count_ties(flagged);
        }
    }

    // One row-major pass of R <= short_rows rows from the session's position: every block for all R rows, then the
    // output step for the last row (when logits are wanted).
    void short_pass(const int* tokens, int R, float* logits_out, const Probe& probe) {
        const int p0 = *P.pos;
        TrunkCard& c = *sc;
        c.reset_launches();
        unsigned long long own_launches = 0;
        embed_rows(tokens, R, s_a);
        own_launches += uint64_t(R);
        float* s_in = s_a;
        float* s_out = s_b;
        const Model& m = *P.m;
        for (const Block& blk : m.blocks()) {
            const int b = blk.index;
            const DevBlock& db = P.blocks[size_t(b)];
            const int r = P.routed_of[size_t(b)];
            RowsView v;
            v.block = b;
            v.routed = r;
            v.pos0 = p0;
            v.rows = R;
            if (r >= 0) {
                c.moe_in(db, s_in, latent, x_moe, R);
                join::dev::router(P.router_w[size_t(r)], P.router_b[size_t(r)], x_moe, R, nullptr, probs, sel, done,
                                  picks, rw, tie, nullptr);
                join::dev::code_q8(latent, xp::kIn, R, codes, nullptr);
                own_launches += 2;
                sync();
                route_host(R);
                get(codes_h.data(), codes, size_t(R) * xp::kInCodeBytes);
            }
            float* dst = blk.ffn == Ffn::None ? s_out : c_mid();
            if (blk.mixer == Mixer::Recurrent) {
                RecState& rs = P.rec[size_t(P.rec_of[size_t(b)])];
                c.proj(db, s_in, proj_buf(), R, nullptr);
                c.recurrent(db, rs, proj_buf(), y_buf(), R, nullptr);
                c.out_write(db, y_buf(), s_in, dst, R, nullptr);
                v.conv = rs.conv;
                v.state = rs.state;
            } else {
                const int a = P.att_of[size_t(b)];
                c.read_norm(db, s_in, x_att, R);
                for (int r0 = 0; r0 < R; r0 += kAttnRows) {
                    const int n = std::min(kAttnRows, R - r0);
                    const char* err = nullptr;
                    if (!attn::forward(P.aw[size_t(a)], P.hist[size_t(a)], ascratch, x_att + size_t(r0) * kW,
                                       att_y + size_t(r0) * kW, p0 + r0, n, P.aopt, nullptr, &err))
                        throw std::runtime_error(std::string("prompt: ") + (err ? err : "attention launch failed"));
                    own_launches += (p0 + r0 + n > Dims::idx_top_k) ? 5 : 4;
                    check(cudaMemcpyAsync(att_all + size_t(r0) * 4096, ascratch.att, size_t(n) * 4096 * 4,
                                          cudaMemcpyDeviceToDevice, nullptr), "copy");
                }
                c.stream_write(db, att_y, s_in, dst, R, nullptr);
                v.x_att = x_att;
                v.att = att_all;
                v.hist_k = P.hist[size_t(a)].k;
                v.hist_v = P.hist[size_t(a)].v;
                v.hist_ik = P.hist[size_t(a)].ik;
                v.hist_capacity = P.hist[size_t(a)].capacity;
            }
            if (blk.ffn == Ffn::Dense) {
                c.ffn_up(db, c_mid(), R, nullptr);
                c.ffn_down(db, c_mid(), s_out, nullptr, R, nullptr);
            } else if (blk.ffn == Ffn::Routed) {
                c.ffn_up(db, c_mid(), R, nullptr);
                c.ffn_down(db, c_mid(), nullptr, d_buf(), R, nullptr);
                // the host experts (they overlap the mixer and the shared expert the card runs meanwhile)
                P.host_experts(r, picks_h.data(), R, codes_h.data(), out_h.data());
                st.host_expert_pairs += uint64_t(R) * xp::kUsed;
                put(r_host, out_h.data(), size_t(R) * xp::kUsed * xp::kIn * 4);
                join::dev::combine(P.home, picks, rw, R, nullptr, nullptr, r_host, moe_sum, nullptr);
                ++own_launches;
                c.routed_tail(db, moe_sum, d_buf(), c_mid(), s_out, R, nullptr);
                v.x_moe = x_moe;
                v.latent = latent;
                v.moe_sum = moe_sum;
                v.picks = picks_h.data();
                v.weights = weights_h.data();
                v.expert_out = out_h.data();
            }
            v.streams = s_out;
            if (probe) {
                sync();
                probe(v);
            }
            std::swap(s_in, s_out);
        }
        if (logits_out) {
            c.output_from_streams(P.head_read, P.out_norm, s_in + size_t(R - 1) * kS, P.w_out, Dims::vocab, logits,
                                  Dims::vocab, 1, nullptr);
            sync();
            get(logits_out, logits, size_t(Dims::vocab) * 4);
        } else {
            sync();
        }
        st.launches += c.launches() + own_launches;
        *P.pos = p0 + R;
    }

    // the mixer's and the feed-forward part's row buffers (TrunkCard keeps its own private; the products take these)
    float* c_mid() { return mid_; }
    float* proj_buf() { return proj_; }
    float* y_buf() { return y_; }
    float* d_buf() { return d_; }
    float *mid_ = nullptr, *proj_ = nullptr, *y_ = nullptr, *d_ = nullptr;

    void read(const int* tokens, int n, float* logits_out, const Probe& probe) {
        if (n < 1) throw std::invalid_argument("prompt: nothing to read");
        const int p0 = *P.pos;
        if (int64_t(p0) + n > P.capacity) throw std::runtime_error("prompt: the history is full");
        if (P.untouched() < int64_t(8 * kGiB)) throw std::runtime_error("prompt: below the owner's 8 GiB memory floor");
        for (int i = 0; i < n; ++i)
            if (tokens[i] < 0 || tokens[i] >= Dims::vocab) throw std::out_of_range("prompt: token outside the vocabulary");
        Path path = opt.path == Path::Auto ? path_for(n) : opt.path;
        last = path;
        st.launches = 0;
        ++st.passes;
        st.rows += uint64_t(n);
        // (medium and long come with the wide kernels; until then they take the short path's pass)
        const int R = std::min(n, opt.short_max);
        need_short(opt.short_max);   // sized once, for the largest short pass
        for (int i = 0; i < n; i += R) {
            const int k = std::min(R, n - i);
            short_pass(tokens + i, k, i + k == n ? logits_out : nullptr, probe);
        }
    }

    Path path_for(int n) const {
        if (n <= opt.short_max) return Path::Short;
        if (n <= opt.medium_max) return Path::Medium;
        return Path::Long;
    }
};

Reader::Reader(join::Session& s, const Options& o) : impl_(new Impl(s, o)) {}
Reader::~Reader() = default;
void Reader::read(const int* tokens, int n, float* logits, const Probe& probe) { impl_->read(tokens, n, logits, probe); }
Path Reader::path_for(int n) const { return impl_->path_for(n); }
Path Reader::last_path() const { return impl_->last; }
Reader::Stats Reader::stats() const { return impl_->st; }

}  // namespace strata::nano::prompt
