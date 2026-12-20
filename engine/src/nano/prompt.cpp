// Prompt reading (prompt.hpp): the host scheduler of the three paths. The short path drives the existing multi-row
// kernels of the trunk (trunk_card.hpp), the attention mixer (attn.hpp) and the router (join_dev.hpp); the medium and
// long paths add the wide kernels of prompt_dev.hpp.
#include "prompt.hpp"
#include "expert_list.hpp"

#include "attn.hpp"
#include "prompt_dev.hpp"
#include "experts.hpp"
#include "join_dev.hpp"
#include "join_parts.hpp"
#include "memory.hpp"
#include "router.hpp"
#include "trunk_card.hpp"

#include <cuda_runtime.h>
#include <fcntl.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <cstring>
#include <future>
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
        if (o.short_max < 1 || o.medium_max < o.short_max || o.span < 1 || o.tile < 0 || o.tile > kMaxTile ||
            o.attn_rows < 1)
            throw std::invalid_argument("prompt: options out of range");
        if (o.all_logits && o.path != Path::Short) throw std::invalid_argument("prompt: all_logits needs the short path");
    }
    ~Impl() {
        try { sync(); } catch (...) {}
        for (void* p : own) cudaFree(p);
        for (void* p : town) cudaFree(p);
        if (pinned) cudaFreeHost(pinned);
        if (sfd >= 0) ::close(sfd);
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
        const size_t own0 = own.size();
        try {
            alloc_short(R);
        } catch (...) {   // nothing half-made stays: the next call starts again from no buffers
            try { sync(); } catch (...) {}
            for (size_t i = own0; i < own.size(); ++i) cudaFree(own[i]);
            own.resize(own0);
            sc.reset();
            throw;
        }
        short_rows = R;
    }
    void alloc_short(int R) {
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
        logits = buf<float>(uint64_t(opt.all_logits ? R : 1) * Dims::vocab);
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
        grow_host(R);
        mid_ = buf<float>(uint64_t(R) * kS);
        proj_ = buf<float>(uint64_t(R) * 18528);
        y_ = buf<float>(uint64_t(R) * 4096);
        d_ = buf<float>(uint64_t(R) * kW);
    }

    // The host arrays both paths share, grown (never shrunk) to R rows; the memory floor is checked before growing.
    template <typename V>
    static uint64_t extra(const V& v, size_t n) {
        return n > v.size() ? uint64_t(n - v.size()) * sizeof(typename V::value_type) : 0;
    }
    void grow_host(int R) {
        const size_t r = size_t(R);
        const uint64_t add = extra(picks_h, r * xp::kUsed) + extra(tie_h, r) + extra(weights_h, r * xp::kUsed) +
                             extra(probs_h, r * xp::kExperts) + extra(sel_h, r * xp::kExperts) +
                             extra(out_h, r * xp::kUsed * xp::kIn) + extra(codes_h, r * xp::kInBlocks) + extra(emb_h, r * kW);
        // the tensor-core experts' pair list and chunks (reserved: stage_tile fills them without reallocating)
        const size_t np = xp::prompt_list::capacity(r * xp::kUsed);
        const size_t nc = (r * xp::kUsed / 64 + xp::kExperts + 1) * 4;
        const uint64_t add_tc = (np > plist_h.capacity() ? (np - plist_h.capacity()) * 4 : 0) +
                                (nc > chunks_h.capacity() ? (nc - chunks_h.capacity()) * 4 : 0);
        if (!add && !add_tc) return;
        floor_check(add + add_tc, "the prompt's host arrays");
        plist_h.reserve(np);
        chunks_h.reserve(nc);
        if (!add) return;
        auto g = [](auto& v, size_t n) { if (v.size() < n) v.resize(n); };
        g(picks_h, r * xp::kUsed);
        g(tie_h, r);
        g(weights_h, r * xp::kUsed);
        g(probs_h, r * xp::kExperts);
        g(sel_h, r * xp::kExperts);
        g(out_h, r * xp::kUsed * xp::kIn);
        g(codes_h, r * xp::kInBlocks);
        g(emb_h, r * kW);
    }
    void floor_check(uint64_t add, const char* what) {
        if (P.untouched() - int64_t(add) < int64_t(8 * kGiB))
            throw std::runtime_error(std::string("prompt: below the owner's 8 GiB memory floor (") + what + ")");
    }

    // Keep the usual BF16 kernels for each contiguous text run. For projected rows
    // upload the three identical streams directly, preserving every F32 bit.
    int embed_rows(const int* tokens, int pos, int n, float* streams, uint16_t* scratch, bool tiled) {
        const Tensor& e = P.m->embedding();
        int launches = 0;
        for (int first = 0; first < n;) {
            float* dst = streams + size_t(first) * kS;
            if (tokens[first] == vision::placeholder) {
                std::array<float, kS> row;
                vision::expand(*opt.images->at(pos + first), row.data());
                put(dst, row.data(), sizeof(row));
                ++first;
                continue;
            }
            int count = 0;
            while (first + count < n && tokens[first + count] != vision::placeholder) {
                const uint64_t off = e.offset + uint64_t(tokens[first + count]) * kW * 2;
                if (!P.m->file().pread_at(off, emb_h.data() + size_t(count) * kW, size_t(kW) * 2))
                    throw std::runtime_error("prompt: short read of an embedding row");
                ++count;
            }
            put(scratch, emb_h.data(), size_t(count) * kW * 2);
            if (tiled) {
                launches += prompt::dev::embed_rows(scratch, count, dst);
            } else {
                for (int i = 0; i < count; ++i)
                    join::dev::embed(scratch + size_t(i) * kW, dst + size_t(i) * kS, kW, nullptr);
                launches += count;
            }
            first += count;
        }
        return launches;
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
        own_launches += embed_rows(tokens, p0, R, s_a, emb, false);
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
                point("route");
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
                    if (probe)   // the attention output before its projection, for the probe only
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
            const int out_rows = opt.all_logits ? R : 1;   // every row's, or the last row's
            c.output_from_streams(P.head_read, P.out_norm, s_in + size_t(R - out_rows) * kS, P.w_out, Dims::vocab,
                                  logits, Dims::vocab, out_rows, nullptr);
            sync();
            get(logits_out, logits, size_t(out_rows) * Dims::vocab * 4);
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
        if (*P.broken) throw std::runtime_error("prompt: a step or prompt pass failed; reset(), load() or restore() first");
        if (P.out_rows != Dims::vocab)   // the output step reads all rows of w_out on card 0
            throw std::runtime_error("prompt: the output matrix is split across the cards; the prompt paths need it whole");
        const int p0 = *P.pos;
        if (int64_t(p0) + n > P.capacity) throw std::runtime_error("prompt: the history is full");
        floor_check(0, "before the prompt");
        int first_image = -1;
        for (int i = 0; i < n; ++i) {
            if (tokens[i] == vision::placeholder && opt.images && opt.images->at(p0 + i)) {
                if (first_image < 0) first_image = p0 + i;
            } else if (tokens[i] < 0 || tokens[i] >= Dims::vocab) {
                throw std::out_of_range("prompt: token outside the vocabulary");
            }
        }
        if (opt.all_logits && n > opt.short_max) throw std::invalid_argument("prompt: all_logits takes one short pass");
        Path path = opt.path == Path::Auto ? path_for(n) : opt.path;
        last = path;
        st.launches = 0;
        // buffers first (no state changes yet), then the passes: the session is broken until they all complete
        int span = 0;
        if (path == Path::Short) {
            need_short(opt.short_max);   // sized once, for the largest short pass
            grow_host(opt.short_max);
        } else {
            span = path == Path::Medium ? n : std::min(n, opt.span);   // medium: one span; long: spans of opt.span
            need_tiled(span);
            grow_host(cur.T);
        }
        if (P.reserve_history) P.reserve_history(p0 + n);   // before any multi-row history write
        *P.broken = true;
        if (*P.first_image < 0) *P.first_image = first_image;
        try {
            if (path == Path::Short) {
                const int R = std::min(n, opt.short_max);
                for (int i = 0; i < n; i += R) {
                    const int k = std::min(R, n - i);
                    point("pass");
                    short_pass(tokens + i, k, i + k == n ? logits_out : nullptr, probe);
                    if (opt.boundary) opt.boundary(*P.pos);
                }
            } else {
                for (int i = 0; i < n; i += span) {
                    floor_check(0, "at a span");
                    const int k = std::min(span, n - i);
                    point("pass");
                    span_pass(tokens + i, k, i + k == n ? logits_out : nullptr, probe);
                    if (opt.boundary) opt.boundary(*P.pos);
                }
            }
        } catch (...) {
            if (!slot_of.empty()) forget_arena();   // nothing staged before the failure is trusted again
            if (P.wait1) P.wait1();  // drain peer reads even on STOP inside the mixer or staging
            throw;   // the session stays broken (states may be ahead of its position) until it is recovered
        }
        ++st.passes;
        st.rows += uint64_t(n);
        *P.broken = false;
    }

    // ---------------------------------------------------------------------------------------------- medium and long
    // Layer-major spans: the span's three streams stay on the card (updated in place: every write reads and writes the
    // same row and output), and every block runs all of the span's tiles before the next block. A row's operations
    // and their order are the token step's; the recurrent state takes the tiles in order, and an attention tile writes
    // its history rows before its own rows read them.
    //
    // One layout sizes the preflight and the allocation: the span (S rows of streams), the tile (T rows of every
    // per-row buffer), the indexer's rows per call, and in block-sum sessions with card experts an arena of
    // min(512, 10 T) full slots (every expert a tile can pick, so a tile never falls back to the host) with its
    // hidden codes.
    static constexpr int kMaxTile = 6553;   // the expert launches' grid: 10 T <= 65,535
    struct Layout {
        int S = 0, T = 0, attn_rows = 0, slots = 0;
    };
    Layout cur;                      // the allocated layout (all zero: none)
    std::unique_ptr<TrunkCard> tc;   // the recurrent kernel, the stream write and the output step (its scratch: 8 rows)
    float *sp = nullptr;             // span streams, span x 9216
    uint16_t *t_xb = nullptr, *t_iqb = nullptr, *t_actb = nullptr, *t_emb = nullptr;
    float *t_proj = nullptr, *t_y = nullptr, *t_x = nullptr, *t_lat = nullptr, *t_msum = nullptr, *t_d = nullptr,
          *t_q = nullptr, *t_att = nullptr, *t_iq = nullptr, *t_hwr = nullptr, *t_hw = nullptr, *t_ikr = nullptr,
          *t_ikn = nullptr, *t_probs = nullptr, *t_sel = nullptr, *t_rw = nullptr, *t_rhost = nullptr, *t_logits = nullptr;
    int32_t *t_picks = nullptr, *t_tie = nullptr;
    unsigned* t_done = nullptr;
    uint8_t* t_codes = nullptr;
    unsigned long long* t_redo = nullptr;
    void* t_attn = nullptr;
    attn::DevScratch tscratch;

    struct Alloc {
        void** dst;
        uint64_t bytes;
    };
    template <typename T>
    static Alloc al(T*& p, uint64_t count) { return Alloc{reinterpret_cast<void**>(&p), count * sizeof(T)}; }
    std::vector<Alloc> allocs_of(const Layout& L) {
        const uint64_t R = uint64_t(L.T);
        std::vector<Alloc> a = {
            al(sp, uint64_t(L.S) * kS), al(t_xb, R * 12288), al(t_iqb, R * kW), al(t_actb, R * Dims::dense_hidden),
            al(t_emb, R * kW), al(t_proj, R * 18528), al(t_y, R * 4096), al(t_x, R * kW), al(t_lat, R * xp::kIn),
            al(t_msum, R * xp::kIn), al(t_d, R * kW), al(t_q, R * 4096), al(t_att, R * 4096), al(t_iq, R * 512),
            al(t_hwr, R * 4), al(t_hw, R * 4), al(t_ikr, R * 128), al(t_ikn, R * 128), al(t_probs, R * xp::kExperts),
            al(t_sel, R * xp::kExperts), al(t_rw, R * xp::kUsed), al(t_rhost, R * xp::kUsed * xp::kIn),
            al(t_logits, uint64_t(Dims::vocab)), al(t_picks, R * xp::kUsed), al(t_tie, R), al(t_done, R),
            al(t_codes, R * xp::kInCodeBytes), al(t_redo, 1),
            Alloc{&t_attn, attn::scratch_bytes(L.attn_rows, P.capacity) + 256}};
        if (L.slots) {
            a.push_back(al(arena, uint64_t(L.slots) * xp::kExpertBytes));
            a.push_back(al(t_hid, R * xp::kUsed * xp::kHidCodeBytes));
            a.push_back(al(t_home, uint64_t(xp::kExperts)));
            a.push_back(al(t_plist, xp::prompt_list::capacity(R * xp::kUsed)));
            a.push_back(al(t_chunks, (R * xp::kUsed / 64 + xp::kExperts + 1) * 4));
        }
        return a;
    }
    static constexpr uint64_t kGrain = 2ull << 20;   // cudaMalloc's granularity, counted for every buffer
    uint64_t bytes_of(const Layout& L) {
        uint64_t b = 0;
        for (const Alloc& a : allocs_of(L)) b += (a.bytes + kGrain - 1) / kGrain * kGrain;
        return b;
    }
    uint64_t held = 0;               // bytes of the allocated layout (as bytes_of counts them)
    std::vector<void*> town;         // its buffers

    void free_tiled() {
        if (!town.empty()) {
            try { sync(); } catch (...) {}
            for (void* p : town) P.card->free(p);
            town.clear();
        }
        cur = Layout{};
        held = 0;
        arena_slots = 0;
        if (!slot_of.empty()) forget_arena();
    }

    // The layout for a span of S rows: the given tile (Options::tile) or the largest power of two up to 4,096 that
    // fits, the indexer's rows halved down to 32 when even the smallest tile does not fit. Counts card 0's free memory
    // with this reader's current buffers given back, TrunkCard::alloc's 256 MiB margin and a 512 MiB reserve.
    Layout fit(int S) {
        check(cudaSetDevice(P.device), "cudaSetDevice");
        size_t fr = 0, tot = 0;
        check(cudaMemGetInfo(&fr, &tot), "cudaMemGetInfo");
        const uint64_t reserve = (256ull << 20) + (512ull << 20) + kGrain * 40;
        const uint64_t avail = uint64_t(fr) + held > reserve ? uint64_t(fr) + held - reserve : 0;
        const bool card = card_experts_on();
        const int max_tile = card && P.prompt1 ? join::Pools::kPromptRows : 4096;
        for (int ar = opt.attn_rows; ar >= std::min(32, opt.attn_rows); ar /= 2) {
            for (int T = opt.tile ? opt.tile : max_tile; T >= (opt.tile ? opt.tile : 64); T /= 2) {
                Layout L;
                L.S = S;
                L.T = std::min(T, S);
                L.attn_rows = ar;
                L.slots = card ? std::min(xp::kExperts, xp::kUsed * L.T) : 0;
                if (bytes_of(L) <= avail) return L;
            }
        }
        Layout L;
        L.S = S;
        L.T = std::min(opt.tile ? opt.tile : 64, S);
        L.attn_rows = std::min(32, opt.attn_rows);
        L.slots = card ? std::min(xp::kExperts, xp::kUsed * L.T) : 0;
        throw std::runtime_error("prompt: card 0 has no room for a span of " + std::to_string(S) + " rows (" +
                                 std::to_string(bytes_of(L) >> 20) + " MiB needed at tile " + std::to_string(L.T) +
                                 ", " + std::to_string(avail >> 20) + " MiB available)");
    }

    // Buffers for a span of S rows: the allocated layout when it holds S rows, otherwise a new fit (all buffers given
    // back first). Published only after every allocation succeeded; a failure leaves no buffers.
    void need_tiled(int S) {
        if (cur.S >= S) return;
        const Layout L = fit(S);
        free_tiled();
        try {
            if (!tc) tc = std::make_unique<TrunkCard>(P.device, P.trunk, 8);
            if (L.slots && !pinned) {
                const size_t bytes = (P.stage_cached ? 2 : 1) * size_t(kPinExperts) * xp::kExpertBytes;
                floor_check(bytes, "the staging buffer");
                check(cudaHostAlloc(reinterpret_cast<void**>(&pinned), bytes, 0),
                      "cudaHostAlloc");
            }
            for (const Alloc& a : allocs_of(L)) {   // poisoned (all bits set): nothing may read before writing
                void* p = P.card->alloc(a.bytes);
                town.push_back(p);
                *a.dst = p;
                check(cudaMemset(p, 0xff, a.bytes), "cudaMemset");
            }
            check(cudaMemset(t_done, 0, size_t(L.T) * sizeof(unsigned)), "cudaMemset");
            check(cudaMemset(t_redo, 0, 8), "cudaMemset");
            tscratch = attn::scratch_layout(
                reinterpret_cast<void*>((reinterpret_cast<uintptr_t>(t_attn) + 255) & ~uintptr_t(255)), L.attn_rows,
                P.capacity);
            attn::scratch_clear(tscratch, nullptr);
            if (L.slots) {
                slot_of.assign(xp::kExperts, -1);
                home_h.assign(xp::kExperts, xp::make_home(xp::Place::Host));
            }
            sync();
        } catch (...) {
            free_tiled();
            throw;
        }
        cur = L;
        held = bytes_of(L);
        arena_slots = L.slots;
        staged_block = -1;
        next_slot = 0;
        st.tile = L.T;
        st.span = L.S;
        st.attn_rows = L.attn_rows;
        st.arena_slots = L.slots;
    }

    // ---------------------------------------------------------------------------------------------- card experts
    // Card-enabled sessions (Options::card_experts): a tile's experts run on card 0 from an arena of full slots that
    // holds the current routed block's staged experts (only those the tile's rows picked, read from the file once per
    // block and span while they fit). The arena is this reader's: after any failure it is marked empty, so nothing
    // half-staged is ever used.
    static constexpr int kPinExperts = 16;
    uint8_t* arena = nullptr;
    int arena_slots = 0, staged_block = -1, next_slot = 0;
    uint16_t* t_home = nullptr;
    uint8_t* t_hid = nullptr;
    int32_t *t_plist = nullptr, *t_chunks = nullptr;   // the tensor-core form: pairs grouped by expert, their chunks
    std::vector<int32_t> plist_h, chunks_h;
    int nchunks = 0;
    uint8_t* pinned = nullptr;
    std::vector<int> slot_of;
    std::vector<uint16_t> home_h;

    bool card_experts_on() const { return (P.blocksum || P.plain_card) && opt.card_experts; }

    // A fault point (tests) and a STOP point: a stopped pass fails like any other (the session stays broken until it
    // is recovered; the arena is forgotten).
    void point(const char* where) {
        if (opt.fault) opt.fault(where);
        if (opt.stop && opt.stop()) throw std::runtime_error("prompt: stopped");
    }

    // One expert matrix from the model file through this reader's own descriptor; its page cache is released.
    int sfd = -1;
    void open_staging() {
        if (sfd < 0) {
            sfd = ::open(P.m->file().path().c_str(), O_RDONLY | O_CLOEXEC);
            if (sfd < 0) throw std::runtime_error("prompt: cannot open the model file for expert staging");
        }
    }
    void read_matrix(uint64_t off, uint8_t* dst) const {
        for (size_t got = 0; got < xp::kMatrixBytes;) {
            const ssize_t k = ::pread(sfd, dst + got, xp::kMatrixBytes - got, off_t(off + got));
            if (k < 0 && errno == EINTR) continue;
            if (k <= 0) throw std::runtime_error("prompt: short read of an expert");
            got += size_t(k);
        }
        ::posix_fadvise(sfd, off_t(off), off_t(xp::kMatrixBytes), POSIX_FADV_DONTNEED);
    }

    void forget_arena() {
        staged_block = -1;
        next_slot = 0;
        std::fill(slot_of.begin(), slot_of.end(), -1);
    }

    // Stages the experts the tile's T rows picked in routed block r (physical block blk) and uploads the homes. The
    // arena holds every expert a tile can pick (fit), so this never falls back to the host.
    void stage_tile(int r, const Block& blk, int T, const uint16_t* remote) {
        if (!arena || arena_slots < std::min(xp::kExperts, xp::kUsed * T)) throw std::logic_error("prompt: no arena for the tile");
        std::vector<char> in(xp::kExperts, 0);
        int distinct = 0;
        for (size_t k = 0; k < size_t(T) * xp::kUsed; ++k) {
            const int e = picks_h[k];
            if (e < 0 || e >= xp::kExperts) throw std::runtime_error("prompt: a pick outside the experts");
            if (remote && xp::home_place(remote[e]) == xp::Place::Card1) continue;
            if (!in[size_t(e)]) { in[size_t(e)] = 1; ++distinct; }
        }
        if (distinct > arena_slots) throw std::logic_error("prompt: more experts than slots");
        if (staged_block != r) {
            forget_arena();
            staged_block = r;
        }
        std::vector<int> need;
        for (int e = 0; e < xp::kExperts; ++e)
            if (in[size_t(e)] && slot_of[size_t(e)] < 0) need.push_back(e);
        if (next_slot + int(need.size()) > arena_slots) {   // full: keep only this tile's experts, restage the rest
            forget_arena();
            staged_block = r;
            need.clear();
            for (int e = 0; e < xp::kExperts; ++e)
                if (in[size_t(e)]) need.push_back(e);
        }
        const int b_saved = staged_block;
        staged_block = -1;   // until the staging below is complete
        // Fill one pinned batch while the previous batch travels to card 0. Drain the
        // default stream even on STOP or error before the reader can reuse its buffers.
        struct Upload {
            bool busy = false;
            void wait() {
                if (busy) check(cudaStreamSynchronize(nullptr), "staging completion");
                busy = false;
            }
            ~Upload() { if (busy) cudaStreamSynchronize(nullptr); }
        } upload;
        for (size_t i = 0; i < need.size(); i += kPinExperts) {
            const size_t offset = P.stage_cached ? ((i / kPinExperts) & 1) * kPinExperts : 0;
            auto* batch = pinned + offset * xp::kExpertBytes;
            const size_t n = std::min(need.size() - i, size_t(kPinExperts));
            // the batch's reads pass through the page cache (released after each read) while the floor is measured
            // with some lag: count the batch and 64 MiB on top
            floor_check(uint64_t(n) * xp::kExpertBytes + (64ull << 20), "while staging experts");
            // The caller owns all cache, device and cancellation operations.
            // Overlap only independent positional reads into this same bounded
            // batch. The ordinary (no reuse) reader keeps its serial path.
            auto read_one = [&](size_t j) {
                const int e = need[i + j];
                uint8_t* dst = batch + j * xp::kExpertBytes;
                read_matrix(Model::expert_offset(*blk.up_exps, e), dst);
                read_matrix(Model::expert_offset(*blk.down_exps, e), dst + xp::kMatrixBytes);
            };
            size_t misses[kPinExperts], count = 0, hits[kPinExperts], cached = 0;
            const uint8_t* sources[kPinExperts]{};
            for (size_t j = 0; j < n; ++j) {
                point("stage");
                if (!P.stage_cached) {
                    open_staging();
                    read_one(j);
                } else if (!P.stage_cached(r, need[i + j], batch + j * xp::kExpertBytes, sources[j])) {
                    misses[count++] = j;
                } else if (sources[j]) {
                    hits[cached++] = j;
                }
            }
            if (count || cached) {
                if (count) open_staging();
                constexpr size_t readers = 4;
                // First-touch the cache pages alongside the reads. Only the
                // caller can admit a batch, mutate the LRU or publish buffers.
                std::unique_ptr<uint8_t[]> copies[kPinExperts];
                const size_t keep = count ? P.seed_count(count) : 0;
                auto part = [&](size_t k) {
                    for (size_t h = k; h < cached; h += readers) {
                        const size_t j = hits[h];
                        std::memcpy(batch + j * xp::kExpertBytes, sources[j], xp::kExpertBytes);
                    }
                    for (; k < count; k += readers) {
                        read_one(misses[k]);
                        if (k < keep) {
                            copies[k].reset(new uint8_t[xp::kExpertBytes]);
                            std::memcpy(copies[k].get(), batch + misses[k] * xp::kExpertBytes, xp::kExpertBytes);
                        }
                    }
                };
                // On an exception, destruction joins every async task before
                // the pinned buffer can be reused or the descriptor closed.
                std::future<void> tasks[readers - 1];
                for (size_t k = 1; k < std::min(readers, std::max(count, cached)); ++k)
                    tasks[k - 1] = std::async(std::launch::async | std::launch::deferred, part, k);
                part(0);
                for (auto& task : tasks) if (task.valid()) task.get();
                // A STOP during I/O waits for at most this batch. Drop its
                // pending disk fills before they enter the LRU or reach CUDA.
                if (count) point("stage-read");
                for (size_t k = 0; k < count; ++k) {
                    const size_t j = misses[k];
                    P.seed_cached(r, need[i + j], std::move(copies[k]));
                }
            }
            auto* dst = arena + uint64_t(next_slot) * xp::kExpertBytes;
            if (P.stage_cached) {
                upload.wait();
                upload.busy = true;
                check(cudaMemcpyAsync(dst, batch, n * xp::kExpertBytes, cudaMemcpyHostToDevice, nullptr), "expert staging");
            } else {
                check(cudaMemcpy(dst, batch, n * xp::kExpertBytes, cudaMemcpyHostToDevice), "expert staging");
            }
            for (size_t j = 0; j < n; ++j) slot_of[size_t(need[i + j])] = next_slot++;
            st.staged_experts += n;
            st.staged_bytes += n * xp::kExpertBytes;
        }
        upload.wait();
        staged_block = b_saved;
        for (int e = 0; e < xp::kExperts; ++e)
            home_h[size_t(e)] = remote && xp::home_place(remote[e]) == xp::Place::Card1 ? remote[e] :
                                slot_of[size_t(e)] >= 0 ? xp::make_home(xp::Place::Card0, slot_of[size_t(e)])
                                                        : xp::make_home(xp::Place::Host);
        put(t_home, home_h.data(), size_t(xp::kExperts) * 2);
        if (opt.expert_tensor_cores && !P.plain_card) {   // pairs grouped by expert (in pair order), chunks of at most 64 of one expert
            const size_t np = size_t(T) * xp::kUsed;
            if (np > plist_h.capacity()) throw std::logic_error("prompt: the pair list was not reserved");
            std::vector<int> count(xp::kExperts + 1, 0);
            for (size_t k = 0; k < np; ++k) ++count[size_t(picks_h[k]) + 1];
            for (int e = 0; e < xp::kExperts; ++e) count[size_t(e) + 1] += count[size_t(e)];
            plist_h.assign(np, 0);
            std::vector<int> at(count.begin(), count.end() - 1);
            for (size_t k = 0; k < np; ++k) plist_h[size_t(at[size_t(picks_h[k])]++)] = int32_t(k);
            chunks_h.clear();
            for (int e = 0; e < xp::kExperts; ++e)
                for (int i = count[size_t(e)]; i < count[size_t(e) + 1]; i += 64)
                    chunks_h.insert(chunks_h.end(), {slot_of[size_t(e)], i, std::min(64, count[size_t(e) + 1] - i), 0});
            nchunks = int(chunks_h.size() / 4);
            put(t_plist, plist_h.data(), np * 4);
            put(t_chunks, chunks_h.data(), chunks_h.size() * 4);
        }
    }

    // the router's results of a tile on the host (route_host on the tile buffers)
    void route_tile(int T) {
        get(tie_h.data(), t_tie, size_t(T) * 4);
        get(picks_h.data(), t_picks, size_t(T) * xp::kUsed * 4);
        get(weights_h.data(), t_rw, size_t(T) * xp::kUsed * 4);
        uint64_t flagged = 0;
        for (int r = 0; r < T; ++r) flagged += tie_h[size_t(r)] != 0;
        if (flagged) {
            get(probs_h.data(), t_probs, size_t(T) * xp::kExperts * 4);
            get(sel_h.data(), t_sel, size_t(T) * xp::kExperts * 4);
            router::replay_ties(T, probs_h.data(), sel_h.data(), picks_h.data(), weights_h.data(), tie_h.data());
            put(t_picks, picks_h.data(), size_t(T) * xp::kUsed * 4);
            put(t_rw, weights_h.data(), size_t(T) * xp::kUsed * 4);
            P.count_ties(flagged);
        }
    }

    // One block for the T rows of a tile at span row t0 (position p).
    void tile_block(const Block& blk, int t0, int T, const Probe& probe, uint64_t& launches) {
        namespace pd = prompt::dev;
        point("tile");
        const int b = blk.index, p = *P.pos + t0;
        const DevBlock& db = P.blocks[size_t(b)];
        const int r = P.routed_of[size_t(b)];
        float* S = sp + size_t(t0) * kS;
        RowsView v;
        v.block = b;
        v.routed = r;
        v.pos0 = p;
        v.rows = T;
        uint16_t remote[xp::kExperts];
        const float* peer = nullptr;
        if (r >= 0) {   // the early route reads the block's input streams
            launches += pd::pro_stream(S, T, db.moe_read, db.pre_exp_norm, 1e-5f, t_xb, t_x, t_redo);
            const pd::Seg s{db.latent_down, t_lat, xp::kIn, xp::kIn};
            launches += pd::wide(t_xb, kW, T, kW, &s, 1, nullptr, xp::kIn, pd::Epi::Store, pd::EpiTargets{});
            join::dev::router(P.router_w[size_t(r)], P.router_b[size_t(r)], t_x, T, nullptr, t_probs, t_sel, t_done,
                              t_picks, t_rw, t_tie, nullptr);
            join::dev::code_q8(t_lat, xp::kIn, T, t_codes, nullptr);
            launches += 2;   // one kernel each (join_dev.cu)
            sync();
            route_tile(T);
            point("route");
            if (!card_experts_on()) get(codes_h.data(), t_codes, size_t(T) * xp::kInCodeBytes);
            // Dispatch before the mixer. An operator probe needs all ranks in t_rhost.
            else if (P.prompt1 && !probe) peer = P.prompt1(r, T, picks_h.data(), t_codes, remote);
        }
        if (blk.mixer == Mixer::Recurrent) {
            RecState& rs = P.rec[size_t(P.rec_of[size_t(b)])];
            launches += pd::pro_stream(S, T, db.attn_read, db.attn_norm, 1e-5f, t_xb, nullptr, t_redo);
            const uint16_t* w[6] = {db.q, db.k, db.v, db.gate, db.beta, db.alpha};
            const int rows[6] = {3072, 9216, 4608, 1536, 72, 24}, offs[6] = {0, 3072, 12288, 16896, 18432, 18504};
            pd::Seg segs[6];
            for (int k = 0; k < 6; ++k) segs[k] = pd::Seg{w[k], t_proj + offs[k], 18528, rows[k]};
            launches += pd::wide(t_xb, kW, T, kW, segs, 6, nullptr, 18528, pd::Epi::Store, pd::EpiTargets{});
            tc->recurrent(db, rs, t_proj, t_y, T, nullptr);   // counted by tc
            launches += pd::pro_vec(t_y, db.out_in, T, db.out_in, t_xb);
            const pd::Seg so{db.out, nullptr, 0, kW};
            pd::EpiTargets et;
            et.s_in = S;
            et.mix = db.attn_mix;
            et.write_w = db.attn_write;
            et.s_out = S;
            launches += pd::wide(t_xb, db.out_in, T, db.out_in, &so, 1, nullptr, kW, pd::Epi::Write, et);
            v.conv = rs.conv;
            v.state = rs.state;
        } else {
            const int a = P.att_of[size_t(b)];
            const attn::DevWeights& aw = P.aw[size_t(a)];
            const attn::DevHistory& h = P.hist[size_t(a)];
            float* x_att = r >= 0 ? t_d : t_x;   // keep the routed input for the probe
            launches += pd::pro_stream(S, T, db.attn_read, db.attn_norm, 1e-5f, t_xb, x_att, t_redo);
            pd::AttnInArgs ai{};
            ai.wq = aw.wq; ai.wk = aw.wk; ai.wv = aw.wv; ai.wik = aw.wik; ai.wiqb = aw.wiqb; ai.wproj = aw.wproj;
            ai.iqn_w = aw.iqn_w; ai.iqn_b = aw.iqn_b; ai.ikn_w = aw.ikn_w; ai.ikn_b = aw.ikn_b;
            ai.proj_scale = aw.proj_scale; ai.iq_eps = aw.iq_eps; ai.ik_eps = aw.ik_eps;
            ai.hk = h.k; ai.hv = h.v; ai.hik = h.ik;
            ai.q = t_q; ai.iq = t_iq; ai.hw_raw = t_hwr; ai.hw = t_hw; ai.ikraw = t_ikr; ai.ikn = t_ikn;
            launches += pd::attn_in(ai, x_att, T, p, t_xb, t_iqb);
            for (int r0 = 0; r0 < T; r0 += cur.attn_rows) {
                const int n = std::min(cur.attn_rows, T - r0);
                attn::DevScratch s = tscratch;
                s.q = t_q + size_t(r0) * 4096;
                s.iq = t_iq + size_t(r0) * 512;
                s.hw_raw = t_hwr + size_t(r0) * 4;
                s.hw = t_hw + size_t(r0) * 4;
                s.ikraw = t_ikr + size_t(r0) * 128;
                s.ikn = t_ikn + size_t(r0) * 128;
                s.att = t_att + size_t(r0) * 4096;
                const char* err = nullptr;
                if (!attn::mix_rows(h, s, p + r0, n, P.aopt, nullptr, &err))
                    throw std::runtime_error(std::string("prompt: ") + (err ? err : "attention launch failed"));
                launches += p + r0 + n > Dims::idx_top_k ? 3 : 2;   // K2 only for rows that see more than top-k
            }
            launches += pd::attn_out(aw.wo, t_att, T, t_xb, t_y);
            tc->stream_write(db, t_y, S, S, T, nullptr);   // counted by tc
            v.x_att = x_att;
            v.att = t_att;
            v.hist_k = h.k;
            v.hist_v = h.v;
            v.hist_ik = h.ik;
            v.hist_capacity = h.capacity;
        }
        if (blk.ffn != Ffn::None) {
            launches += pd::pro_stream(S, T, db.ffn_read, db.ffn_norm, 1e-5f, t_xb, nullptr, t_redo);
            const pd::Seg su{db.up, nullptr, 0, db.hidden};
            pd::EpiTargets eu;
            eu.actb = t_actb;
            eu.as = db.hidden;
            launches += pd::wide(t_xb, kW, T, kW, &su, 1, nullptr, db.hidden, pd::Epi::Relu2, eu);
            if (blk.ffn == Ffn::Dense) {
                pd::EpiTargets ed;
                ed.s_in = S;
                ed.mix = db.ffn_mix;
                ed.write_w = db.ffn_write;
                ed.s_out = S;
                launches += pd::wide(t_actb, db.hidden, T, db.hidden, nullptr, 0, db.down_t, kW, pd::Epi::Write, ed);
            } else {
                float* dd = t_proj;   // the shared part (the recurrent projections are done with t_proj)
                const pd::Seg sd{nullptr, dd, kW, kW};
                launches += pd::wide(t_actb, db.hidden, T, db.hidden, &sd, 1, db.down_t, kW, pd::Epi::Store, pd::EpiTargets{});
                const bool on_card = card_experts_on();
                if (on_card) {
                    stage_tile(r, blk, T, peer ? remote : nullptr);
                    if (P.plain_card && P.prompt1) {
                        // Reuse the tensor-core list buffers. A packed list contains
                        // only this card's pairs, with their original result indices.
                        const size_t pairs = size_t(T) * xp::kUsed;
                        plist_h.resize(xp::prompt_list::capacity(pairs));
                        const auto batch = xp::prompt_list::pack(home_h.data(), 0, picks_h.data(), pairs,
                                                                 reinterpret_cast<uint32_t*>(plist_h.data()));
                        if (batch.groups) {
                            put(t_plist, plist_h.data(), batch.groups * xp::prompt_list::width * sizeof(uint32_t));
                            launches += join::dev::plain_batch(arena, {}, reinterpret_cast<uint32_t*>(t_plist),
                                                               batch.groups, t_codes, t_hid, t_rhost, nullptr);
                        }
                    } else if (P.plain_card)
                        launches += join::dev::plain_prompt_experts(arena, t_home, t_picks, T, t_codes, t_hid, t_rhost);
                    else
                        launches += opt.expert_tensor_cores
                                    ? pd::experts_tc(arena, t_plist, t_chunks, nchunks, t_codes, t_hid, t_rhost)
                                    : pd::experts(arena, t_home, t_picks, t_codes, T, t_hid, t_rhost);
                    const float* other = nullptr;
                    if (peer) {
                        P.wait1();
                        // The default stream has finished reading the hidden codes
                        // before this copy. Combine reads only the ranks owned by 1.
                        static_assert(xp::kHidCodeBytes >= xp::kIn * sizeof(float));
                        check(cudaMemcpy(t_hid, peer, size_t(T) * xp::kUsed * xp::kIn * 4,
                                         cudaMemcpyHostToDevice), "card 1 prompt results");
                        other = reinterpret_cast<const float*>(t_hid);
                    }
                    join::dev::combine(t_home, t_picks, t_rw, T, t_rhost, other, nullptr, t_msum, nullptr);
                    ++launches;
                    st.card_expert_pairs += uint64_t(T) * xp::kUsed;
                } else {
                    P.host_experts(r, picks_h.data(), T, codes_h.data(), out_h.data());
                    st.host_expert_pairs += uint64_t(T) * xp::kUsed;
                    put(t_rhost, out_h.data(), size_t(T) * xp::kUsed * xp::kIn * 4);
                    join::dev::combine(P.home, t_picks, t_rw, T, nullptr, nullptr, t_rhost, t_msum, nullptr);
                    ++launches;
                }
                launches += pd::pro_norm(t_msum, xp::kIn, T, xp::kIn, db.routed_norm, 1e-5f, t_xb, t_redo);
                const pd::Seg sl{db.latent_up, nullptr, 0, kW};
                pd::EpiTargets el;
                el.add = dd;
                el.adds = kW;
                el.s_in = S;
                el.mix = db.ffn_mix;
                el.write_w = db.ffn_write;
                el.s_out = S;
                launches += pd::wide(t_xb, xp::kIn, T, xp::kIn, &sl, 1, nullptr, kW, pd::Epi::Write, el);
                v.x_moe = t_x;
                v.latent = t_lat;
                v.moe_sum = t_msum;
                v.picks = picks_h.data();
                v.weights = weights_h.data();
                v.expert_out = on_card ? nullptr : out_h.data();
                v.expert_out_dev = on_card ? t_rhost : nullptr;
            }
        }
        v.streams = S;
        if (probe) {
            sync();
            probe(v);
        }
    }

    void span_pass(const int* tokens, int n, float* logits_out, const Probe& probe) {
        const int T = std::min(cur.T, n);
        uint64_t launches = 0;
        tc->reset_launches();
        for (int t0 = 0; t0 < n; t0 += T) {
            const int k = std::min(T, n - t0);
            launches += embed_rows(tokens + t0, *P.pos + t0, k, sp + size_t(t0) * kS, t_emb, true);
        }
        for (const Block& blk : P.m->blocks())
            for (int t0 = 0; t0 < n; t0 += T) {
                tile_block(blk, t0, std::min(T, n - t0), probe, launches);
                ++st.tiles;
            }
        if (logits_out) {
            tc->output_from_streams(P.head_read, P.out_norm, sp + size_t(n - 1) * kS, P.w_out, Dims::vocab, t_logits,
                                    Dims::vocab, 1, nullptr);
            sync();
            get(logits_out, t_logits, size_t(Dims::vocab) * 4);
        } else {
            sync();
        }
        ++st.spans;
        st.launches += tc->launches() + launches;
        *P.pos += n;
    }

    Path path_for(int n) const {
        return opt.path_for(n);
    }
};

Reader::Reader(join::Session& s, const Options& o) : impl_(new Impl(s, o)) {}
Reader::~Reader() = default;
void Reader::read(const int* tokens, int n, float* logits, const Probe& probe) { impl_->read(tokens, n, logits, probe); }
Path Reader::path_for(int n) const { return impl_->path_for(n); }
Path Reader::last_path() const { return impl_->last; }
Reader::Stats Reader::stats() const { return impl_->st; }
void Reader::reset_stats() {
    const Stats k = impl_->st;
    impl_->st = Stats{};
    impl_->st.tile = k.tile;
    impl_->st.span = k.span;
    impl_->st.attn_rows = k.attn_rows;
    impl_->st.arena_slots = k.arena_slots;
}

}  // namespace strata::nano::prompt
