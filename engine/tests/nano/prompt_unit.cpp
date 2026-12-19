// nano-prompt-unit: the prompt paths' wide card kernels (prompt_dev.hpp) against the token step's kernels on synthetic
// weights and inputs (no model file): T3/T4 identity per operator, every comparison bitwise.
//
//   nano-prompt-unit DEVICE [--lock-fd FD]
//
// Trunk (trunk_card.hpp, launches of at most 8 rows) against the wide forms, for spans of 1, 5, 8, 37 and 300 rows:
// the recurrent mixer's six fused projections (stream read and norm in the prologue), its output projection with the
// stream write, the dense up product with relu2 and BF16 coding, the dense and the shared down products by column
// (write and store), the routed tail (norm, latent up, the shared part added, write), the experts' input (latent down
// product and the F32 routed input), the attention block's normalised read.
// Attention (attn::forward in calls of at most 4 rows) against attn_in + attn::mix_rows in sub-tiles + attn_out, from
// a random history: spans that start at 0, cross 2,048 visible rows, and lie past 2,304 with a tied indexer cut.
// Experts: the tensor-core form (experts_tc) against step 5's kernels (experts), 1-300 rows, hidden codes and outputs.
// Takes the GPU lock ${XDG_RUNTIME_DIR:-/run/user/UID}/gpu.lock itself (or checks a held descriptor, --lock-fd).
#include "attn_common.hpp"
#include "prompt_dev.hpp"
#include "trunk_card.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

using namespace strata::nano;
using namespace strata::nano::attn::test;
namespace pd = strata::nano::prompt::dev;

namespace {

int failures = 0, checks = 0;
void check(bool ok) {
    ++checks;
    if (!ok) ++failures;
}

std::vector<void*> owned;
template <class T>
T* dalloc(size_t n) {
    T* p = nullptr;
    cuda_ok(cudaMalloc(&p, n * sizeof(T) + 16), "cudaMalloc");
    owned.push_back(p);
    return p;
}
template <class T>
T* dup(const std::vector<T>& v) {
    T* p = dalloc<T>(v.size());
    cuda_ok(cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice), "upload");
    return p;
}
uint16_t to_bf16(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    if ((u & 0x7fffffffu) > 0x7f800000u) return uint16_t((u >> 16) | 64);
    return uint16_t((u + (0x7fffu + ((u >> 16) & 1u))) >> 16);
}
std::vector<uint16_t> rbf16(std::mt19937& g, size_t n, float sd) {
    std::normal_distribution<float> d(0.0f, sd);
    std::vector<uint16_t> v(n);
    for (auto& x : v) x = to_bf16(d(g));
    return v;
}
std::vector<float> rf32(std::mt19937& g, size_t n, float mean, float sd) {
    std::normal_distribution<float> d(mean, sd);
    std::vector<float> v(n);
    for (auto& x : v) x = d(g);
    return v;
}
template <class T>
bool eq_dev(const char* what, const T* a, const T* b, size_t n, const std::string& where) {
    const auto x = dev_read(a, n), y = dev_read(b, n);
    return same(what, x.data(), y.data(), n, where);
}

// one synthetic block with every trunk tensor the prompt products use (a recurrent mixer, a dense part of `hidden`
// and the routed parts)
DevBlock make_block(std::mt19937& g, int hidden) {
    DevBlock b;
    b.attn_read = dup(rf32(g, 3, 0.5f, 0.2f));
    b.attn_mix = dup(rf32(g, 9, 0.3f, 0.3f));
    b.attn_write = dup(rf32(g, 3, 0.5f, 0.2f));
    b.attn_norm = dup(rf32(g, 3072, 1.0f, 0.1f));
    b.ffn_read = dup(rf32(g, 3, 0.5f, 0.2f));
    b.ffn_mix = dup(rf32(g, 9, 0.3f, 0.3f));
    b.ffn_write = dup(rf32(g, 3, 0.5f, 0.2f));
    b.ffn_norm = dup(rf32(g, 3072, 1.0f, 0.1f));
    b.moe_read = dup(rf32(g, 3, 0.5f, 0.2f));
    b.pre_exp_norm = dup(rf32(g, 3072, 1.0f, 0.1f));
    b.q = dup(rbf16(g, 3072ull * 3072, 0.02f));
    b.k = dup(rbf16(g, 9216ull * 3072, 0.02f));
    b.v = dup(rbf16(g, 4608ull * 3072, 0.02f));
    b.gate = dup(rbf16(g, 1536ull * 3072, 0.02f));
    b.beta = dup(rbf16(g, 72ull * 3072, 0.02f));
    b.alpha = dup(rbf16(g, 24ull * 3072, 0.02f));
    b.out = dup(rbf16(g, 3072ull * 1536, 0.02f));
    b.out_in = 1536;
    b.up = dup(rbf16(g, size_t(hidden) * 3072, 0.02f));
    b.down_t = dup(rbf16(g, size_t(hidden) * 3072, 0.02f));
    b.hidden = hidden;
    b.latent_down = dup(rbf16(g, 768ull * 3072, 0.02f));
    b.latent_up = dup(rbf16(g, 3072ull * 768, 0.02f));
    b.routed_norm = dup(rf32(g, 768, 1.0f, 0.1f));
    return b;
}

void trunk_case(int dev, std::mt19937& g, const DevBlock& db, int R) {
    const std::string at = "trunk R=" + std::to_string(R) + " hidden=" + std::to_string(db.hidden);
    TrunkCard tc(dev, TrunkConfig{}, R);
    float* s_in = dup(rf32(g, size_t(R) * 9216, 0.0f, 1.0f));
    float* s_mid = dup(rf32(g, size_t(R) * 9216, 0.0f, 1.0f));
    float* y_in = dup(rf32(g, size_t(R) * 1536, 0.0f, 1.0f));
    float* moe = dup(rf32(g, size_t(R) * 768, 0.0f, 1.0f));
    float* dd = dup(rf32(g, size_t(R) * 3072, 0.0f, 0.1f));
    float *a = dalloc<float>(size_t(R) * 18528), *b = dalloc<float>(size_t(R) * 18528);
    float *c = dalloc<float>(size_t(R) * 9216), *d = dalloc<float>(size_t(R) * 9216);
    uint16_t* xb = dalloc<uint16_t>(size_t(R) * 12288);
    uint16_t* actb = dalloc<uint16_t>(size_t(R) * 12288);
    unsigned long long* redo = dalloc<unsigned long long>(1);
    cuda_ok(cudaMemset(redo, 0, 8), "memset");
    // six projections
    tc.proj(db, s_in, a, R, nullptr);
    pd::pro_stream(s_in, R, db.attn_read, db.attn_norm, 1e-5f, xb, nullptr, redo);
    {
        const uint16_t* w[6] = {db.q, db.k, db.v, db.gate, db.beta, db.alpha};
        const int rows[6] = {3072, 9216, 4608, 1536, 72, 24}, offs[6] = {0, 3072, 12288, 16896, 18432, 18504};
        pd::Seg segs[6];
        for (int k = 0; k < 6; ++k) segs[k] = pd::Seg{w[k], b + offs[k], 18528, rows[k]};
        pd::wide(xb, 3072, R, 3072, segs, 6, nullptr, 18528, pd::Epi::Store, pd::EpiTargets{});
    }
    cuda_ok(cudaDeviceSynchronize(), "proj");
    check(eq_dev("proj", a, b, size_t(R) * 18528, at));
    // output projection with the stream write
    tc.out_write(db, y_in, s_in, c, R, nullptr);
    pd::pro_vec(y_in, 1536, R, 1536, xb);
    {
        const pd::Seg s{db.out, nullptr, 0, 3072};
        pd::EpiTargets t;
        t.s_in = s_in;
        t.mix = db.attn_mix;
        t.write_w = db.attn_write;
        t.s_out = d;
        pd::wide(xb, 1536, R, 1536, &s, 1, nullptr, 3072, pd::Epi::Write, t);
    }
    cuda_ok(cudaDeviceSynchronize(), "out_write");
    check(eq_dev("out_write", c, d, size_t(R) * 9216, at));
    // up product with relu2, then the down product by column with the stream write and as a store
    tc.ffn_up(db, s_mid, R, nullptr);
    pd::pro_stream(s_mid, R, db.ffn_read, db.ffn_norm, 1e-5f, xb, nullptr, redo);
    {
        const pd::Seg s{db.up, nullptr, 0, db.hidden};
        pd::EpiTargets t;
        t.actb = actb;
        t.as = db.hidden;
        pd::wide(xb, 3072, R, 3072, &s, 1, nullptr, db.hidden, pd::Epi::Relu2, t);
    }
    cuda_ok(cudaDeviceSynchronize(), "ffn_up");
    check(eq_dev("ffn_up actb", tc.act_bf16(), actb, size_t(R) * db.hidden, at));
    tc.ffn_down(db, s_mid, c, nullptr, R, nullptr);
    {
        pd::EpiTargets t;
        t.s_in = s_mid;
        t.mix = db.ffn_mix;
        t.write_w = db.ffn_write;
        t.s_out = d;
        pd::wide(actb, db.hidden, R, db.hidden, nullptr, 0, db.down_t, 3072, pd::Epi::Write, t);
    }
    cuda_ok(cudaDeviceSynchronize(), "ffn_down write");
    check(eq_dev("ffn_down write", c, d, size_t(R) * 9216, at));
    tc.ffn_down(db, s_mid, nullptr, a, R, nullptr);
    {
        const pd::Seg s{nullptr, b, 3072, 3072};
        pd::wide(actb, db.hidden, R, db.hidden, &s, 1, db.down_t, 3072, pd::Epi::Store, pd::EpiTargets{});
    }
    cuda_ok(cudaDeviceSynchronize(), "ffn_down store");
    check(eq_dev("ffn_down store", a, b, size_t(R) * 3072, at));
    // routed tail
    tc.routed_tail(db, moe, dd, s_mid, c, R, nullptr);
    pd::pro_norm(moe, 768, R, 768, db.routed_norm, 1e-5f, xb, redo);
    {
        const pd::Seg s{db.latent_up, nullptr, 0, 3072};
        pd::EpiTargets t;
        t.add = dd;
        t.adds = 3072;
        t.s_in = s_mid;
        t.mix = db.ffn_mix;
        t.write_w = db.ffn_write;
        t.s_out = d;
        pd::wide(xb, 768, R, 768, &s, 1, nullptr, 3072, pd::Epi::Write, t);
    }
    cuda_ok(cudaDeviceSynchronize(), "routed_tail");
    check(eq_dev("routed_tail", c, d, size_t(R) * 9216, at));
    // the experts' input: the latent product and the F32 routed input
    {
        float *lat1 = dalloc<float>(size_t(R) * 768), *lat2 = dalloc<float>(size_t(R) * 768);
        float *x1 = dalloc<float>(size_t(R) * 3072), *x2 = dalloc<float>(size_t(R) * 3072);
        tc.moe_in(db, s_in, lat1, x1, R);
        pd::pro_stream(s_in, R, db.moe_read, db.pre_exp_norm, 1e-5f, xb, x2, redo);
        const pd::Seg s{db.latent_down, lat2, 768, 768};
        pd::wide(xb, 3072, R, 3072, &s, 1, nullptr, 768, pd::Epi::Store, pd::EpiTargets{});
        cuda_ok(cudaDeviceSynchronize(), "moe_in");
        check(eq_dev("moe_in latent", lat1, lat2, size_t(R) * 768, at));
        check(eq_dev("moe_in x_moe", x1, x2, size_t(R) * 3072, at));
        tc.read_norm(db, s_in, x1, R);
        pd::pro_stream(s_in, R, db.attn_read, db.attn_norm, 1e-5f, xb, x2, redo);
        cuda_ok(cudaDeviceSynchronize(), "read_norm");
        check(eq_dev("read_norm", x1, x2, size_t(R) * 3072, at));
    }
}

HostWeights make_attn_weights(std::mt19937& g) {
    HostWeights w;
    w.wq = rbf16(g, 4096ull * 3072, 0.02f);
    w.wk = rbf16(g, 256ull * 3072, 0.02f);
    w.wv = rbf16(g, 256ull * 3072, 0.02f);
    w.wik = rbf16(g, 128ull * 3072, 0.02f);
    w.wiqb = rbf16(g, 512ull * 3072, 0.02f);
    w.wo = rbf16(g, 3072ull * 4096, 0.02f);
    w.wproj = rf32(g, 4ull * 3072, 0.0f, 0.02f);
    w.iqn_w = rf32(g, 3072, 1.0f, 0.1f);
    w.iqn_b = rf32(g, 3072, 0.0f, 0.05f);
    w.ikn_w = rf32(g, 128, 1.0f, 0.1f);
    w.ikn_b = rf32(g, 128, 0.0f, 0.05f);
    w.proj_scale = 1.0f / std::sqrt(512.0f);
    w.iq_eps = 1e-6f;
    w.ik_eps = 1e-6f;
    return w;
}

// attn::forward in calls of at most 4 rows against the tile form, from the same random history rows 0 .. p0-1
void attn_case(int dev, std::mt19937& g, const HostWeights& hw, int p0, int R, int sub, int zero_ik) {
    const std::string at = "attention p0=" + std::to_string(p0) + " R=" + std::to_string(R) + " sub=" + std::to_string(sub);
    const int cap = p0 + R + 7;
    Card A(dev, hw, cap, 4), B(dev, hw, cap, sub);
    HostHistory hh(cap);
    std::normal_distribution<float> d(0.0f, 1.0f);
    for (size_t i = 0; i < size_t(p0) * 256; ++i) {
        hh.k[i] = attn::f16_from_f32(d(g));
        hh.v[i] = attn::f16_from_f32(d(g));
    }
    for (size_t i = 0; i < size_t(p0) * 128; ++i) hh.ik[i] = attn::f16_from_f32(d(g));
    if (p0 > 0)
        for (int z = 0; z < zero_ik; ++z) {
            const int j = int(g() % unsigned(p0));
            std::fill(hh.ik.begin() + size_t(j) * 128, hh.ik.begin() + size_t(j + 1) * 128, uint16_t(0));
        }
    if (p0 > 0) {
        A.set_history(hh, p0);
        B.set_history(hh, p0);
    }
    const std::vector<float> x = rf32(g, size_t(R) * 3072, 0.0f, 1.0f);
    std::vector<float> ya(size_t(R) * 3072), atta(size_t(R) * 4096);
    attn::Options opt;
    for (int r0 = 0; r0 < R; r0 += 4) {
        const int n = std::min(4, R - r0);
        A.run(x.data() + size_t(r0) * 3072, p0 + r0, n, opt);
        cuda_ok(cudaMemcpy(ya.data() + size_t(r0) * 3072, A.y, size_t(n) * 3072 * 4, cudaMemcpyDeviceToHost), "y");
        cuda_ok(cudaMemcpy(atta.data() + size_t(r0) * 4096, A.s.att, size_t(n) * 4096 * 4, cudaMemcpyDeviceToHost), "att");
    }
    // the tile form on card B
    cuda_ok(cudaSetDevice(dev), "cudaSetDevice");
    float* xd = dup(x);
    float *q = dalloc<float>(size_t(R) * 4096), *iq = dalloc<float>(size_t(R) * 512), *hwr = dalloc<float>(size_t(R) * 4),
          *hwd = dalloc<float>(size_t(R) * 4), *ikr = dalloc<float>(size_t(R) * 128), *ikn = dalloc<float>(size_t(R) * 128),
          *att = dalloc<float>(size_t(R) * 4096), *y = dalloc<float>(size_t(R) * 3072);
    uint16_t *xb = dalloc<uint16_t>(size_t(R) * 4096), *iqb = dalloc<uint16_t>(size_t(R) * 3072);
    pd::AttnInArgs a{};
    a.wq = B.w.wq; a.wk = B.w.wk; a.wv = B.w.wv; a.wik = B.w.wik; a.wiqb = B.w.wiqb; a.wproj = B.w.wproj;
    a.iqn_w = B.w.iqn_w; a.iqn_b = B.w.iqn_b; a.ikn_w = B.w.ikn_w; a.ikn_b = B.w.ikn_b;
    a.proj_scale = B.w.proj_scale; a.iq_eps = B.w.iq_eps; a.ik_eps = B.w.ik_eps;
    a.hk = B.h.k; a.hv = B.h.v; a.hik = B.h.ik;
    a.q = q; a.iq = iq; a.hw_raw = hwr; a.hw = hwd; a.ikraw = ikr; a.ikn = ikn;
    pd::attn_in(a, xd, R, p0, xb, iqb);
    for (int r0 = 0; r0 < R; r0 += sub) {
        const int n = std::min(sub, R - r0);
        attn::DevScratch s = B.s;
        s.q = q + size_t(r0) * 4096;
        s.iq = iq + size_t(r0) * 512;
        s.hw = hwd + size_t(r0) * 4;
        s.att = att + size_t(r0) * 4096;
        const char* err = nullptr;
        if (!attn::mix_rows(B.h, s, p0 + r0, n, opt, nullptr, &err)) throw std::runtime_error(err ? err : "mix_rows");
    }
    pd::attn_out(B.w.wo, att, R, xb, y);
    cuda_ok(cudaDeviceSynchronize(), "tile");
    const auto yb = dev_read(y, size_t(R) * 3072), attb = dev_read(att, size_t(R) * 4096);
    check(same("att", atta.data(), attb.data(), atta.size(), at));
    check(same("y", ya.data(), yb.data(), ya.size(), at));
    const size_t used = size_t(p0 + R);
    check(eq_dev("history k", A.h.k, B.h.k, used * 256, at));
    check(eq_dev("history v", A.h.v, B.h.v, used * 256, at));
    check(eq_dev("history ik", A.h.ik, B.h.ik, used * 128, at));
}


// The tensor-core experts against step 5's kernels: random MXFP4 experts in `nexp` card slots, random coded latents
// (F16 scales, int8 codes), random picks among them; hidden codes and outputs must be equal byte for byte.
void experts_case(int dev, std::mt19937& g, int R, int nexp) {
    const std::string at = "experts R=" + std::to_string(R) + " experts=" + std::to_string(nexp);
    cuda_ok(cudaSetDevice(dev), "cudaSetDevice");
    constexpr size_t kExpert = 2ull * 1671168, kLatent = 24 * 34, kHid = 128 * 34;
    std::vector<uint8_t> w(size_t(nexp) * kExpert);
    std::uniform_int_distribution<int> byte(0, 255), sc(118, 130), code(-127, 127);
    for (size_t i = 0; i < w.size(); ++i) w[i] = uint8_t(byte(g));
    for (int e = 0; e < nexp; ++e)   // every 17-byte block's scale byte in a sane range (both matrices)
        for (size_t o = 0; o < kExpert; o += 17) w[size_t(e) * kExpert + o] = uint8_t(sc(g));
    std::vector<uint8_t> lat(size_t(R) * kLatent);
    std::uniform_real_distribution<float> dd(0.001f, 0.05f);
    for (int r = 0; r < R; ++r)
        for (int b = 0; b < 24; ++b) {
            uint8_t* blk = lat.data() + size_t(r) * kLatent + size_t(b) * 34;
            const uint16_t h = attn::f16_from_f32(dd(g));
            blk[0] = uint8_t(h & 0xff);
            blk[1] = uint8_t(h >> 8);
            for (int k = 0; k < 32; ++k) blk[2 + k] = uint8_t(int8_t(code(g)));
        }
    std::vector<int32_t> picks(size_t(R) * 10);
    std::vector<int> ids(nexp);
    for (int e = 0; e < nexp; ++e) ids[size_t(e)] = e;
    for (int r = 0; r < R; ++r) {
        std::shuffle(ids.begin(), ids.end(), g);
        for (int k = 0; k < 10; ++k) picks[size_t(r) * 10 + size_t(k)] = ids[size_t(k)];
    }
    std::vector<uint16_t> home(512, 0);
    for (int e = 0; e < nexp; ++e) home[size_t(e)] = uint16_t((1u << 14) | unsigned(e));   // card 0, slot e
    std::vector<int32_t> plist, chunks;   // pairs grouped by expert, chunks of at most 64
    for (int e = 0; e < nexp; ++e) {
        std::vector<int32_t> mine;
        for (size_t k = 0; k < picks.size(); ++k)
            if (picks[k] == e) mine.push_back(int32_t(k));
        for (size_t i = 0; i < mine.size(); i += 64)
            chunks.insert(chunks.end(), {e, int32_t(plist.size() + i), int32_t(std::min<size_t>(64, mine.size() - i)), 0});
        plist.insert(plist.end(), mine.begin(), mine.end());
    }
    const uint8_t* dw = dup(w);
    const uint8_t* dl = dup(lat);
    const int32_t* dp = dup(picks);
    const uint16_t* dh = dup(home);
    const int32_t* dpl = dup(plist);
    const int32_t* dch = dup(chunks);
    uint8_t *h1 = dalloc<uint8_t>(size_t(R) * 10 * kHid), *h2 = dalloc<uint8_t>(size_t(R) * 10 * kHid);
    float *o1 = dalloc<float>(size_t(R) * 10 * 768), *o2 = dalloc<float>(size_t(R) * 10 * 768);
    cuda_ok(cudaMemset(h1, 0xff, size_t(R) * 10 * kHid), "memset");
    cuda_ok(cudaMemset(h2, 0x00, size_t(R) * 10 * kHid), "memset");
    cuda_ok(cudaMemset(o1, 0xff, size_t(R) * 10 * 768 * 4), "memset");
    cuda_ok(cudaMemset(o2, 0x00, size_t(R) * 10 * 768 * 4), "memset");
    pd::experts(dw, dh, dp, dl, R, h1, o1);
    pd::experts_tc(dw, dpl, dch, int(chunks.size() / 4), dl, h2, o2);
    cuda_ok(cudaDeviceSynchronize(), "experts");
    check(eq_dev("expert hidden codes", h1, h2, size_t(R) * 10 * kHid, at));
    check(eq_dev("expert outputs", o1, o2, size_t(R) * 10 * 768, at));
}
}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: nano-prompt-unit DEVICE [--lock-fd FD]\n");
        return 2;
    }
    const int dev = std::atoi(argv[1]);
    const char* lock_fd = nullptr;
    for (int i = 2; i < argc; ++i)
        if (!std::strcmp(argv[i], "--lock-fd") && i + 1 < argc) lock_fd = argv[++i];
    try {
        RuntimeLock gpu_lock("gpu.lock", lock_fd);   // released after every card allocation is freed
        cuda_ok(cudaSetDevice(dev), "cudaSetDevice");
        std::mt19937 g(20261219);
        {
            const DevBlock dense = make_block(g, 12288);
            for (int R : {1, 5, 8, 37, 300}) trunk_case(dev, g, dense, R);
            const DevBlock shared = make_block(g, 4096);
            for (int R : {3, 64}) trunk_case(dev, g, shared, R);
        }
        for (void* p : owned) cudaFree(p);
        owned.clear();
        experts_case(dev, g, 1, 10);
        experts_case(dev, g, 37, 24);
        experts_case(dev, g, 300, 40);
        for (void* p : owned) cudaFree(p);
        owned.clear();
        const HostWeights hw = make_attn_weights(g);
        attn_case(dev, g, hw, 0, 37, 16, 0);
        attn_case(dev, g, hw, 2030, 40, 7, 0);
        attn_case(dev, g, hw, 2400, 300, 64, 400);
        for (void* p : owned) cudaFree(p);
        owned.clear();
        cuda_ok(cudaDeviceSynchronize(), "end");
    } catch (const std::exception& e) {
        std::fprintf(stderr, "nano-prompt-unit: %s\n", e.what());
        return 2;
    }
    std::printf("nano-prompt-unit: %d checks, %d failures\n", checks, failures);
    return failures ? 1 : 0;
}
