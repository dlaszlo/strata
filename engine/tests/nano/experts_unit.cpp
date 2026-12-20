// nano-experts-unit: host tests of the Nano expert kernels and the placement interface (plan R4 step 5), on
// synthetic data (no model file, no card).
//
//   placement   the 16-bit homes, validation, assign() with expert numbers 0, 255, 256 and 511
//   coding      the AVX2 quantize_row_q8_0 against the scalar specification, including the -128 blocks
//   up / down   every kernel form (1-3 inputs, signed and VNNI integer sums, column-major sparse, row-major with
//               and without block skipping) against dot_bs_ref
//   activation  tanh skipped for inputs that are not positive, against fn::relu2 on special and random inputs
//   executor    CpuExperts over a three-row span with shared experts, host and half-resident pairs, every option,
//               against expert_ref, result rows and hidden codes byte for byte
//   plain       AVX2 against an independent scalar sum, including split ownership and shared experts
#include "expert_plain_ref.hpp"
#include "expert_list.hpp"
#include "experts_cpu.hpp"
#include "router.hpp"

#include <cinttypes>
#include <cstdio>
#include <cstring>
#include <limits>
#include <random>
#include <vector>

using namespace strata::nano;
using namespace strata::nano::xp;

namespace {

int failures = 0;
#define CHECK(c, ...)                                                    \
    do {                                                                 \
        if (!(c)) {                                                      \
            ++failures;                                                  \
            std::printf("FAIL %s:%d: ", __FILE__, __LINE__);             \
            std::printf(__VA_ARGS__);                                    \
            std::printf("\n");                                           \
        }                                                                \
    } while (0)

bool same(const void* a, const void* b, size_t n) { return std::memcmp(a, b, n) == 0; }

std::mt19937_64 rng(12345);

// a random MXFP4 matrix: random codes, scales mostly near 2^-4 .. 2^0, a few extreme bytes
std::vector<uint8_t> random_matrix(uint64_t salt) {
    std::mt19937_64 g(salt);
    std::vector<uint8_t> m(kMatrixBytes);
    for (size_t i = 0; i < m.size(); ++i) m[i] = uint8_t(g());
    for (size_t b = 0; b < m.size(); b += kMxBlock) {
        const uint64_t r = g() % 100;
        m[b] = r == 0 ? 0 : r == 1 ? 1 : r == 2 ? 254 : r == 3 ? 255 : uint8_t(118 + g() % 10);
    }
    return m;
}

std::vector<float> random_latent(int n, uint64_t salt, float scale = 1.f) {
    std::mt19937_64 g(salt);
    std::normal_distribution<float> nd(0.f, scale);
    std::vector<float> x(static_cast<size_t>(n));
    for (auto& v : x) v = nd(g);
    return x;
}

void test_prompt_list() {
    constexpr size_t pairs = 65530;
    uint16_t home[512];
    for (int i = 0; i < 512; ++i) home[i] = make_home(Place::Card1, 8191 - i);
    std::vector<int32_t> picks(pairs);
    for (size_t i = 0; i < pairs; ++i) picks[i] = i % 512;
    std::vector<uint32_t> list(prompt_list::capacity(pairs) + 1, 0xabcdefu);
    CHECK(!prompt_list::pack(home, 0, picks.data(), pairs, list.data()).groups, "no local pairs");
    const auto batch = prompt_list::pack(home, 1, picks.data(), pairs, list.data());
    CHECK(batch.hits == int(pairs) && list.back() == 0xabcdefu, "pair count and bound");
    size_t index = 0;
    for (int e = 0; e < 512; ++e) {
        for (size_t p = e; p < pairs; p += 512) {
            const uint32_t expected = (uint32_t(8191 - e) << 16) | uint32_t(p);
            CHECK(list[index++] == expected, "stable order and slot");
        }
        while (index % 4) CHECK(list[index++] == 0xffffu, "tail padding");
    }
    CHECK(index == size_t(batch.groups) * 4, "packed size");
    for (const int invalid : {-1, 512}) {
        picks.back() = invalid;
        bool refused = false;
        try {
            prompt_list::pack(home, 1, picks.data(), pairs, list.data());
        } catch (const std::out_of_range&) {
            refused = true;
        }
        CHECK(refused, "invalid expert");
    }
}

void test_placement() {
    for (int p = 0; p < 4; ++p)
        for (int s : {0, 1, 255, 256, 511, kSlotLimit - 1})
            for (int c = 0; c < 2; ++c) {
                if (p != 3 && c) continue;
                const Home h = make_home(Place(p), p == 0 ? 0 : s, c);
                CHECK(int(home_place(h)) == p && home_slot(h) == (p == 0 ? 0 : s) && home_half_card(h) == c, "home %d %d %d", p, s, c);
            }
    for (int bad = 0; bad < 4; ++bad) {
        bool threw = false;
        try {
            if (bad == 0) make_home(Place::Card0, kSlotLimit);       // 8192 would mask to slot 0
            if (bad == 1) make_home(Place::Card1, -1);
            if (bad == 2) make_home(Place::Card0, 0, 1);              // card bit outside Half
            if (bad == 3) make_home(Place::Host, 5);
        } catch (const std::exception&) { threw = true; }
        CHECK(threw, "invalid home %d accepted", bad);
    }
    CHECK(up_exec(make_home(Place::Half, 3, 1)) == Exec::Card1 && down_exec(make_home(Place::Half, 3, 1)) == Exec::Host, "half executors");
    CHECK(up_exec(make_home(Place::Half, 3, 0)) == Exec::Card0, "half on card 0");

    Placement pl(28);
    pl.set(5, 256, make_home(Place::Card0, 1));
    pl.set(5, 511, make_home(Place::Card1, 0));
    pl.set(5, 255, make_home(Place::Half, 0, 1));
    pl.set(27, 0, make_home(Place::Card0, 0));
    pl.validate(2, 1, 0, 1);
    CHECK(pl.at(5, 0) == make_home(Place::Host) && pl.at(5, 256) == make_home(Place::Card0, 1), "256 is not 0");
    bool threw = false;
    try { pl.at(5, 512); } catch (const std::out_of_range&) { threw = true; }
    CHECK(threw, "expert 512 accepted");
    Placement dup = pl;
    dup.set(6, 3, make_home(Place::Card0, 1));
    threw = false;
    try { dup.validate(2, 1, 0, 1); } catch (const std::runtime_error&) { threw = true; }
    CHECK(threw, "a slot used twice passed");
    threw = false;
    try { pl.validate(1, 1, 0, 1); } catch (const std::runtime_error&) { threw = true; }
    CHECK(threw, "a slot outside its pool passed");

    const int32_t picks[20] = {256, 0, 255, 511, 1, 2, 3, 4, 5, 6, 0, 256, 7, 8, 9, 10, 11, 12, 13, 255};
    const Work w = assign(pl, 5, picks, 2);
    CHECK(w.up[int(Exec::Card0)].size() == 2 && w.down[int(Exec::Card0)].size() == 2, "card 0 pairs");
    CHECK(w.up[int(Exec::Card1)].size() == 3 && w.down[int(Exec::Card1)].size() == 1, "card 1 pairs (one full, two half ups)");
    CHECK(w.up[int(Exec::Host)].size() == 15 && w.down[int(Exec::Host)].size() == 17, "host pairs");
    bool found = false;
    for (const auto& it : w.up[int(Exec::Card0)]) found |= it.expert == 256 && it.row == 1 && it.rank == 1;
    CHECK(found, "expert 256 kept its number");
    const int32_t bad[10] = {512, 0, 1, 2, 3, 4, 5, 6, 7, 8};
    threw = false;
    try { assign(pl, 5, bad, 1); } catch (const std::out_of_range&) { threw = true; }
    CHECK(threw, "pick 512 accepted");
}

void test_coding() {
    std::vector<float> x(static_cast<size_t>(kHid));
    for (int trial = 0; trial < 64; ++trial) {
        x = random_latent(kHid, 100 + trial, trial % 3 == 0 ? 1e-3f : 1.f);
        if (trial == 1) for (int i = 0; i < 64; ++i) x[size_t(i)] = 0.f;
        if (trial == 2) for (int i = 0; i < 32; ++i) x[size_t(i)] = (i % 3) * 1e-38f;  // 127 / max overflows
        if (trial == 3) for (int i = 0; i < 32; ++i) x[size_t(i)] = float(i) * 1.4e-45f;  // subnormal
        if (trial == 4) for (int i = 0; i < 32; ++i) x[size_t(i)] = -0.f;
        if (trial == 5) { x[0] = 127.f; for (int i = 1; i < 32; ++i) x[size_t(i)] = float(i) + 0.5f; }  // ties
        if (trial == 6) for (int i = 0; i < 32; ++i) x[size_t(i)] = 3e38f * (i & 1 ? 1.f : -1.f);
        std::vector<BlockQ8> a(kHidBlocks), r(kHidBlocks);
        std::vector<uint32_t> nz(kHidBlocks);
        cpu::quantize_q8_0(x.data(), a.data(), nz.data(), kHidBlocks);
        quantize_q8_0_ref(x.data(), r.data(), kHidBlocks);
        CHECK(same(a.data(), r.data(), kHidCodeBytes), "coding trial %d", trial);
        for (int b = 0; b < kHidBlocks; ++b) {
            uint32_t m = 0;
            for (int j = 0; j < 32; ++j) m |= uint32_t(r[size_t(b)].qs[j] != 0) << j;
            CHECK(m == nz[size_t(b)], "mask trial %d block %d", trial, b);
        }
        if (trial == 2) CHECK(r[0].d == 0 && r[0].qs[0] == -128 && r[0].qs[31] == -128, "overflowing block codes -128");
    }
}

void test_activation() {
    std::vector<float> v = {0.f, -0.f, 1e-45f, -1e-45f, 1e-38f, 1.f, -1.f, 16.f, 1e30f, -1e30f,
                            std::numeric_limits<float>::infinity(), -std::numeric_limits<float>::infinity(),
                            std::numeric_limits<float>::quiet_NaN()};
    for (int i = 0; i < 100000; ++i) {
        uint32_t u = uint32_t(rng());
        float f;
        std::memcpy(&f, &u, 4);
        v.push_back(f);
    }
    std::vector<float> a = v, b = v;
    cpu::activate<cpu::Act::Skip>(a.data(), int(a.size()));
    cpu::activate<cpu::Act::Full>(b.data(), int(b.size()));
    for (size_t i = 0; i < v.size(); ++i) {
        const float r = fn::relu2(v[i]);
        CHECK(same(&a[i], &r, 4) && same(&b[i], &r, 4), "activation of %a", double(v[i]));
        if (failures > 20) return;
    }
}

template <int NR, cpu::Int IP>
void up_one(const std::vector<uint8_t>& w, const std::vector<std::vector<BlockQ8>>& x) {
    std::vector<float> o[NR];
    float* op[NR];
    const BlockQ8* xp[NR];
    for (int k = 0; k < NR; ++k) { o[k].resize(kHid); op[k] = o[k].data(); xp[k] = x[size_t(k)].data(); }
    cpu::up_bs<NR, IP>(w.data(), 0, kHid, xp, op);
    for (int k = 0; k < NR; ++k)
        for (int r = 0; r < kHid; ++r) {
            const float ref = dot_bs_ref(w.data() + size_t(r) * kUpRowBytes, x[size_t(k)].data(), kInBlocks);
            CHECK(same(&o[k][size_t(r)], &ref, 4), "up NR %d int %d input %d row %d", NR, int(IP), k, r);
            if (failures > 20) return;
        }
}

template <int NR, cpu::Int IP>
void down_one(const std::vector<uint8_t>& rm, const std::vector<uint8_t>& cm, const std::vector<std::vector<BlockQ8>>& a) {
    std::vector<uint32_t> nzv[NR];
    const uint32_t* nz[NR];
    const BlockQ8* ap[NR];
    for (int k = 0; k < NR; ++k) {
        nzv[k].resize(kHidBlocks);
        for (int b = 0; b < kHidBlocks; ++b) nzv[k][size_t(b)] = cpu::nonzero_bits(a[size_t(k)][size_t(b)]);
        nz[k] = nzv[k].data();
        ap[k] = a[size_t(k)].data();
    }
    for (int form = 0; form < 3; ++form) {
        std::vector<float> o[NR];
        float* op[NR];
        for (int k = 0; k < NR; ++k) { o[k].assign(kIn, -1.f); op[k] = o[k].data(); }
        if (form == 0) cpu::down_cm_bs<NR, IP>(cm.data(), 0, cpu::kTiles, ap, nz, op);
        if (form == 1) cpu::down_rm_bs<NR, IP, true>(rm.data(), 0, kIn, ap, nz, op);
        if (form == 2) cpu::down_rm_bs<NR, IP, false>(rm.data(), 0, kIn, ap, nz, op);
        for (int k = 0; k < NR; ++k)
            for (int r = 0; r < kIn; ++r) {
                const float ref = dot_bs_ref(rm.data() + size_t(r) * kDownRowBytes, a[size_t(k)].data(), kHidBlocks);
                CHECK(same(&o[k][size_t(r)], &ref, 4), "down form %d NR %d int %d input %d row %d", form, NR, int(IP), k, r);
                if (failures > 20) return;
            }
    }
}

// a coded activation like the model's: most codes zero, some all-zero blocks, one block of -128 (scale 0)
std::vector<BlockQ8> sparse_codes(uint64_t salt, bool tiny_block) {
    std::mt19937_64 g(salt);
    std::vector<float> h(kHid);
    for (int i = 0; i < kHid; ++i) {
        const float y = std::normal_distribution<float>(-1.f, 1.f)(g);
        h[size_t(i)] = act_ref(y);
    }
    for (int i = 64; i < 128; ++i) h[size_t(i)] = 0.f;
    if (tiny_block) for (int i = 128; i < 160; ++i) h[size_t(i)] = 1e-38f;
    std::vector<BlockQ8> c(kHidBlocks);
    quantize_q8_0_ref(h.data(), c.data(), kHidBlocks);
    return c;
}

void test_kernels() {
    const auto up = random_matrix(7), down = random_matrix(8);
    std::vector<uint8_t> cm(kMatrixBytes);
    cpu::cm_from_rm(down.data(), cm.data());
    std::vector<std::vector<BlockQ8>> x;
    for (int k = 0; k < 3; ++k) {
        auto f = random_latent(kIn, 200 + k);
        if (k == 2) for (int i = 0; i < 32; ++i) f[size_t(i)] = 1e-38f;
        x.emplace_back(kInBlocks);
        quantize_q8_0_ref(f.data(), x.back().data(), kInBlocks);
    }
    up_one<1, cpu::Int::Signed>(up, x);
    up_one<3, cpu::Int::Signed>(up, x);
    up_one<1, cpu::Int::Vnni>(up, x);
    up_one<2, cpu::Int::Vnni>(up, x);
    up_one<3, cpu::Int::Vnni>(up, x);
    std::vector<std::vector<BlockQ8>> a = {sparse_codes(300, false), sparse_codes(301, true), sparse_codes(302, false)};
    down_one<1, cpu::Int::Signed>(down, cm, a);
    down_one<3, cpu::Int::Signed>(down, cm, a);
    down_one<1, cpu::Int::Vnni>(down, cm, a);
    down_one<2, cpu::Int::Vnni>(down, cm, a);
    down_one<3, cpu::Int::Vnni>(down, cm, a);
    std::printf("VNNI in this build: %s\n", cpu::kHaveVnni ? "yes" : "no (Int::Vnni ran the signed form)");
}

void test_executor() {
    // a three-row span; experts 0, 255, 256 and 511 on the host with distinct weights, 17 and 300 half-resident,
    // expert 256 picked by all three rows (one group of three), 255 by two rows
    const int rows = 3, b = 4;
    const int32_t picks[rows * kUsed] = {256, 0, 255, 17, 1, 2, 3, 4, 5, 6,
                                         7, 256, 511, 8, 9, 10, 300, 11, 12, 255,
                                         13, 14, 15, 16, 18, 19, 20, 21, 22, 256};
    Placement pl(28);
    pl.set(b, 17, make_home(Place::Half, 0, 0));
    pl.set(b, 300, make_home(Place::Half, 1, 1));
    HostTier tier(28);
    std::map<int, std::vector<uint8_t>> ups, downs, cms;
    for (int i = 0; i < rows * kUsed; ++i) {
        const int e = picks[i];
        if (ups.count(e)) continue;
        ups[e] = random_matrix(1000 + uint64_t(e));
        downs[e] = random_matrix(5000 + uint64_t(e));
        cms[e].resize(kMatrixBytes);
        cpu::cm_from_rm(downs[e].data(), cms[e].data());
        const size_t at = tier.at(b, e);
        if (home_place(pl.at(b, e)) == Place::Host) tier.up[at] = ups[e].data();
        tier.down_cm[at] = cms[e].data();
        tier.down_rm[at] = downs[e].data();
    }
    std::vector<BlockQ8> latent(size_t(rows) * kInBlocks);
    for (int r = 0; r < rows; ++r) {
        const auto f = random_latent(kIn, 400 + uint64_t(r));
        cpu::quantize_q8_0(f.data(), latent.data() + size_t(r) * kInBlocks, nullptr, kInBlocks);
    }
    std::vector<float> ref(size_t(rows) * kUsed * kIn);
    std::vector<BlockQ8> ref_hid(size_t(rows) * kUsed * kHidBlocks);
    for (int p = 0; p < rows * kUsed; ++p) {
        const int e = picks[p];
        expert_ref(ups[e].data(), downs[e].data(), latent.data() + size_t(p / kUsed) * kInBlocks, ref.data() + size_t(p) * kIn,
                   ref_hid.data() + size_t(p) * kHidBlocks);
    }
    // distinct experts must give distinct rows: 0 and 256 picked at the same rank would alias with 8-bit numbers
    CHECK(!same(ref.data() + 0 * kIn, ref.data() + 1 * kIn, kIn * 4), "experts 256 and 0 give the same row");
    const std::vector<BlockQ8> half_codes = ref_hid;  // what the cards would send for the half-resident pairs
    const Work w = assign(pl, b, picks, rows);
    cpu::CpuExperts ex(3, true);
    int arm = 0;
    for (int ip = 0; ip < 2; ++ip)
        for (int act = 0; act < 2; ++act)
            for (int dn = 0; dn < 3; ++dn)
                for (int chunk : {512, 256}) {
                    cpu::Options o;
                    o.ints = ip ? cpu::Int::Vnni : cpu::Int::Signed;
                    o.act = act ? cpu::Act::Full : cpu::Act::Skip;
                    o.down = cpu::Down(dn);
                    o.up_chunk = chunk;
                    o.down_tiles = chunk == 512 ? 4 : 3;
                    std::vector<float> out(ref.size(), -7.f);
                    std::vector<BlockQ8> hid(ref_hid.size());
                    const auto st = ex.run(w, tier, b, rows, latent.data(), half_codes.data(), out.data(), hid.data(), o);
                    CHECK(st.up_items == 28 && st.down_items == 30, "arm %d: host pairs %d %d", arm, st.up_items, st.down_items);
                    CHECK(st.up_groups == 25, "arm %d: up groups %d (25 experts; 256 x3 and 255 x2 each one group)", arm, st.up_groups);
                    for (int p = 0; p < rows * kUsed; ++p) {
                        CHECK(same(out.data() + size_t(p) * kIn, ref.data() + size_t(p) * kIn, kIn * 4), "arm %d pair %d (expert %d)", arm, p, picks[p]);
                        CHECK(same(hid.data() + size_t(p) * kHidBlocks, ref_hid.data() + size_t(p) * kHidBlocks, kHidCodeBytes), "arm %d codes of pair %d", arm, p);
                    }
                    ++arm;
                }
}

void test_plain() {
    constexpr int rows = 3, pairs = rows * kUsed, b = 27;
    const int32_t picks[pairs] = {256, 511, 255, 0, 17, 1, 2, 3, 4, 5,
                                  0, 256, 511, 17, 1, 2, 3, 4, 5, 6,
                                  17, 1, 2, 3, 4, 5, 6, 7, 0, 256};
    Placement pl(28);
    for (int i = 1; i <= 7; ++i) pl.set(b, i, make_home(i % 2 ? Place::Card0 : Place::Card1, i));
    pl.set(b, 17, make_home(Place::Half, 0, 1));
    HostTier tier(28);
    std::map<int, std::vector<uint8_t>> up, down;
    auto matrix = [](uint64_t seed) {
        auto m = random_matrix(seed);
        for (size_t j = 0; j < m.size(); j += kMxBlock) m[j] = uint8_t(100 + m[j] % 24);
        return m;
    };
    for (int e : {0, 255, 256, 511, 17}) {
        if (e != 17) tier.up[tier.at(b, e)] = (up[e] = matrix(10 + e)).data();
        tier.down_rm[tier.at(b, e)] = (down[e] = matrix(50 + e)).data();
    }
    std::vector<BlockQ8> latent(rows * kInBlocks), half(pairs * kHidBlocks), hid(half.size());
    quantize_q8_0_ref(random_latent(rows * kIn, 42).data(), latent.data(), rows * kInBlocks);
    quantize_q8_0_ref(random_latent(pairs * kHid, 43).data(), half.data(), pairs * kHidBlocks);
    std::vector<float> raw(pairs * kHid, -7.f), out(pairs * kIn, -7.f);
    auto expected_raw = raw, expected_out = out;
    auto expected_hid = hid;
    bool differs = false;
    for (int p = 0; p < pairs; ++p) {
        const int e = picks[p];
        if (down_exec(pl.at(b, e)) != Exec::Host) continue;
        auto* codes = expected_hid.data() + p * kHidBlocks;
        if (e == 17) {
            std::memcpy(codes, half.data() + p * kHidBlocks, kHidCodeBytes);
        } else {
            const auto* x = latent.data() + p / kUsed * kInBlocks;
            float act[kHid];
            for (int i = 0; i < kHid; ++i) {
                const auto* w = up.at(e).data() + i * kUpRowBytes;
                const float v = plain_ref(w, x, kInBlocks);
                expected_raw[p * kHid + i] = v;
                act[i] = act_ref(v);
                if (!differs && v != dot_bs_ref(w, x, kInBlocks)) differs = true;
            }
            quantize_q8_0_ref(act, codes, kHidBlocks);
        }
        for (int i = 0; i < kIn; ++i)
            expected_out[p * kIn + i] = plain_ref(down.at(e).data() + i * kDownRowBytes, codes, kHidBlocks);
    }
    CHECK(differs, "fixture must distinguish plain from block-sum");
    const Work work = assign(pl, b, picks, rows);
    auto opt = cpu::Options::plain_avx2();
    opt.up_chunk = 1024;
    opt.down_tiles = 3;
    cpu::CpuExperts host(2);
    host.run(work, tier, b, rows, latent.data(), half.data(), out.data(), hid.data(), opt, raw.data());
    CHECK(same(raw.data(), expected_raw.data(), raw.size() * sizeof(float)), "plain raw up or non-host rank changed");
    CHECK(same(hid.data(), expected_hid.data(), hid.size() * sizeof(BlockQ8)), "plain hidden codes");
    CHECK(same(out.data(), expected_out.data(), out.size() * sizeof(float)), "plain down or non-host rank changed");
    opt.down = cpu::Down::RmSkip;
    bool rejected = false;
    try { host.run(work, tier, b, rows, latent.data(), half.data(), out.data(), nullptr, opt); }
    catch (const std::invalid_argument&) { rejected = true; }
    CHECK(rejected, "plain must reject sparse down");
}

// Compare the single-input CPU path to independent AVX2 dots. Exercise a nonzero
// starting row and partial groups as well as exceptional codes and scales.
template <int Width>
void check_cpu_rows() {
    constexpr int nb = Width / kQK, stride = nb * kMxBlock;
    std::mt19937 rng(Width);
    const auto dot = cpu::Options::plain_avx2().plain_dot;
    std::vector<uint8_t> weights(20 * stride);
    BlockQ8 a[nb];
    for (int test = 0; test < 128; ++test) {
        for (auto& b : weights) b = uint8_t(rng());
        for (auto& b : a) {
            b.d = uint16_t(rng() % 0x7c00);
            for (auto& y : b.qs) y = int8_t(int(rng() % (Width == kIn ? 255 : 128)) - (Width == kIn ? 127 : 0));
        }
        constexpr uint16_t scales[] = {0, 1, 0x8000, 0x7bff, 0x7c00, 0x7e01};
        if (test < 6) a[0].d = scales[test];
        if (test == 6) a[0].qs[1] = -128;
        if (test == 7) a[0].qs[1] = -1;
        const int n = (test % 9 == 8 ? 15 : 16);
        float got[16], ref[16];
        cpu::plain_eight<Width>(dot, weights.data(), 3, 3 + n, a, got);
        for (int i = 0; i < n; ++i) dot(Width, ref + i, weights.data() + (3 + i) * stride, a);
        CHECK(!std::memcmp(ref, got, n * sizeof(float)), "CPU width %d test %d", Width, test);
    }
}

void test_router_spec() {
    // dot_f32 against a direct 8-lane emulation written another way: four accumulators of 8 lanes over steps of 32
    const auto w = random_latent(3072, 900), x = random_latent(3072, 901);
    float acc[32] = {};
    for (int i = 0; i < 3072; ++i) acc[i % 32] = std::fma(w[size_t(i)], x[size_t(i)], acc[i % 32]);
    for (int l = 0; l < 16; ++l) acc[l] = acc[l] + acc[l + 16];
    for (int l = 0; l < 8; ++l) acc[l] = acc[l] + acc[l + 8];
    for (int l = 0; l < 4; ++l) acc[l] = acc[l] + acc[l + 4];
    const float r = (acc[0] + acc[1]) + (acc[2] + acc[3]);
    const float d = router::dot_f32(w.data(), x.data(), 3072);
    CHECK(same(&r, &d, 4), "router dot");
    // weights: the floor applies to a tiny sum
    float probs[512], sel[512], wts[10];
    int32_t pk[10];
    for (int i = 0; i < 512; ++i) probs[i] = sel[i] = float(i) * 1e-9f;
    router::finish(probs, sel, pk, wts);
    CHECK(pk[0] == 511 && pk[9] == 502, "router order");
    CHECK(wts[0] == (probs[511] / 6.103515625e-5f) * 3.16f, "router floor");
}

}  // namespace

int main() {
    test_prompt_list();
    test_placement();
    test_coding();
    test_activation();
    test_kernels();
    test_executor();
    test_plain();
    check_cpu_rows<kIn>();
    check_cpu_rows<kHid>();
    test_router_spec();
    std::printf("nano-experts-unit: %d failures\n", failures);
    return failures ? 1 : 0;
}
