// nano-experts-t3: T3 of plan R4 4.8 for the routed experts and the router: the same results bit for bit wherever
// an expert is computed. Synthetic expert weights (distinct per expert number; no model file), a three-row span in
// which rows share experts, picks that include expert numbers 0, 255, 256 and 511 (and 1 and 257, which an 8-bit
// table would alias with 257 and 1).
//
//   nano-experts-t3 [--card0 DEVICE] [--card1 DEVICE] [--lock-fd FD]   (defaults 0 and 1)
//
// A full T3 needs two distinct devices; with one (or --card1 equal to --card0) both places run on it and the run
// ends with "ONE CARD" and exit status 3, never PASS.
//
// Takes the shared GPU lock (run_guard.hpp) before any card memory and holds it to the end; checks the owner's 8 GiB
// floor first. Placements, each compared at every stage with the specification (expert_ref, router.hpp):
//   host       all experts on the host (CpuExperts)
//   mixed      some experts in full slots of the 4070 (Card0) and of the 4060 (Card1), the rest on the host
//   half       half-resident experts on either card (up on the card, down on the host from the card's codes), full
//              slots on both cards and host experts; slot 0, the last slots and a slot reused by another expert
//   cards      every picked expert on a card (full or half)
// Stages: the latent's codes (card coding = host coding, a -128 block included), each pair's hidden codes, each
// pair's result row, the combined output (k_combine on Card0 = router::combine). Router (k_router on each card):
// logits, probabilities, scores and tie flags against router::route; then the host fallback for flagged rows
// (router::replay_ties) and the combination with the resulting picks and weights, against the specification.
// Fixtures: random (twice, so k_router's row counters are seen to reset), all equal (flagged), ten distinct leaders
// above 502 equal scores (not flagged), the tenth equal to the eleventh (flagged), two equal leaders (flagged). The number of checks is verified at the end, so an empty run cannot pass.
#include "experts.hpp"
#include "experts_card.hpp"
#include "experts_cpu.hpp"
#include "router.hpp"
#include "run_guard.hpp"

#include <cstdio>
#include <cstring>
#include <map>
#include <memory>
#include <random>
#include <string>
#include <vector>

using namespace strata::nano;
using namespace strata::nano::xp;

namespace {

int failures = 0, checks = 0;
#define CHECK(c, ...)                                        \
    do {                                                     \
        ++checks;                                            \
        if (!(c)) {                                          \
            ++failures;                                      \
            std::printf("FAIL %s:%d: ", __FILE__, __LINE__); \
            std::printf(__VA_ARGS__);                        \
            std::printf("\n");                               \
        }                                                    \
    } while (0)
bool same(const void* a, const void* b, size_t n) { return std::memcmp(a, b, n) == 0; }

std::vector<uint8_t> random_matrix(uint64_t salt) {
    std::mt19937_64 g(salt);
    std::vector<uint8_t> m(kMatrixBytes);
    for (auto& v : m) v = uint8_t(g());
    for (size_t b = 0; b < m.size(); b += kMxBlock) m[b] = uint8_t(118 + g() % 10);
    return m;
}

constexpr int kRows = 3, kBlock = 7;
constexpr int32_t kPicks[kRows * kUsed] = {256, 0, 255, 511, 1, 257, 2, 3, 4, 5,
                                           6, 256, 7, 8, 511, 9, 10, 11, 12, 255,
                                           257, 13, 14, 15, 16, 17, 18, 19, 1, 256};
constexpr int kFull0 = 10, kFull1 = 8, kHalf0 = 4, kHalf1 = 4;

struct Experts {
    std::map<int, std::vector<uint8_t>> up, down, cm;
};

int run_case(const char* name, const Placement& pl, const Experts& ex, card::Card& c0, card::Card& c1,
             const std::vector<BlockQ8>& latent, const std::vector<float>& ref_rows, const std::vector<BlockQ8>& ref_hid,
             const std::vector<float>& weights, const std::vector<float>& ref_comb) {
    const size_t pairs = size_t(kRows) * kUsed;
    pl.validate(kFull0, kFull1, kHalf0, kHalf1);
    HostTier tier(pl.blocks());
    for (const auto& [e, m] : ex.up) {
        const size_t at = tier.at(kBlock, e);
        const Place p = home_place(pl.at(kBlock, e));
        if (p == Place::Host) tier.up[at] = m.data();
        if (p == Place::Host || p == Place::Half) tier.down_cm[at] = ex.cm.at(e).data();
    }
    card::Card* cards[2] = {&c0, &c1};
    for (const auto& [e, m] : ex.up) {
        const Home h = pl.at(kBlock, e);
        const Place p = home_place(h);
        if (p == Place::Card0 || p == Place::Card1) cards[p == Place::Card1]->upload_full(home_slot(h), m.data(), ex.down.at(e).data());
        if (p == Place::Half) cards[home_half_card(h)]->upload_half(home_slot(h), m.data());
    }
    c0.set_homes(pl.block(kBlock));
    c1.set_homes(pl.block(kBlock));
    std::vector<BlockQ8> hid[2], half[2];
    std::vector<float> out[2];
    for (int c = 0; c < 2; ++c) {
        hid[c].resize(pairs * kHidBlocks);
        half[c].resize(pairs * kHidBlocks);
        out[c].resize(pairs * kIn);
        cards[c]->experts(kPicks, kRows, latent.data(), hid[c].data(), half[c].data(), out[c].data());
    }
    std::vector<BlockQ8> half_codes(pairs * kHidBlocks);
    for (size_t p = 0; p < pairs; ++p) {
        const Home h = pl.at(kBlock, kPicks[p]);
        if (home_place(h) == Place::Half)
            std::memcpy(half_codes.data() + p * kHidBlocks, half[home_half_card(h)].data() + p * kHidBlocks, kHidCodeBytes);
    }
    cpu::CpuExperts host(3, true);
    std::vector<float> hout(pairs * kIn, -9.f);
    std::vector<BlockQ8> hhid(pairs * kHidBlocks);
    const Work w = assign(pl, kBlock, kPicks, kRows);
    host.run(w, tier, kBlock, kRows, latent.data(), half_codes.data(), hout.data(), hhid.data());
    int counted[4] = {};
    for (size_t p = 0; p < pairs; ++p) {
        const Place pc = home_place(pl.at(kBlock, kPicks[p]));
        ++counted[int(pc)];
        const BlockQ8* codes = pc == Place::Card0 ? hid[0].data() : pc == Place::Card1 ? hid[1].data()
                             : pc == Place::Half ? half_codes.data() : hhid.data();
        const float* row = pc == Place::Card0 ? out[0].data() : pc == Place::Card1 ? out[1].data() : hout.data();
        CHECK(same(codes + p * kHidBlocks, ref_hid.data() + p * kHidBlocks, kHidCodeBytes), "%s: codes of pair %zu (expert %d)", name, p, kPicks[p]);
        CHECK(same(row + p * kIn, ref_rows.data() + p * kIn, kIn * 4), "%s: result of pair %zu (expert %d, place %d)", name, p, kPicks[p], int(pc));
    }
    std::vector<float> comb(size_t(kRows) * kIn);
    c0.combine(kPicks, kRows, weights.data(), out[0].data(), out[1].data(), hout.data(), comb.data());
    CHECK(same(comb.data(), ref_comb.data(), comb.size() * 4), "%s: combined output", name);
    std::printf("%-6s pairs host %d, card0 %d, card1 %d, half %d\n", name, counted[0], counted[1], counted[2], counted[3]);
    return counted[1] + counted[2] + counted[3];
}

// One router call on a card, then the host fallback for flagged rows (router::replay_ties), compared in full with
// router::route; then the replayed picks and weights consumed by the card's combination (k_combine) against
// router::combine. Returns the number of flagged rows.
int route_case(card::Card& c, const char* which, const char* name, const std::vector<float>& W, const std::vector<float>& bias,
               const std::vector<float>& x, const int want_tie[kRows]) {
    std::vector<float> lg(size_t(kRows) * kExperts), pr(lg.size()), sl(lg.size()), wt(size_t(kRows) * kUsed);
    std::vector<int32_t> pk(size_t(kRows) * kUsed), tie(kRows);
    c.route(W.data(), bias.data(), x.data(), kRows, lg.data(), pr.data(), sl.data(), pk.data(), wt.data(), tie.data());
    std::vector<float> ref_w(size_t(kRows) * kUsed);
    std::vector<int32_t> ref_k(size_t(kRows) * kUsed);
    int flagged = 0;
    for (int r = 0; r < kRows; ++r) {
        float l[512], p[512], s[512];
        router::route(W.data(), bias.data(), x.data() + size_t(r) * 3072, l, p, s, ref_k.data() + size_t(r) * kUsed, ref_w.data() + size_t(r) * kUsed);
        CHECK(same(l, lg.data() + size_t(r) * 512, 2048) && same(p, pr.data() + size_t(r) * 512, 2048) &&
              same(s, sl.data() + size_t(r) * 512, 2048), "%s %s row %d: logits/probs/scores", which, name, r);
        const bool tied = select::router_tie(s, 512, 10);
        CHECK(tie[size_t(r)] == int(tied), "%s %s row %d: tie flag %d, host says %d", which, name, r, tie[size_t(r)], int(tied));
        if (want_tie[r] >= 0) CHECK(tie[size_t(r)] == want_tie[r], "%s %s row %d: tie flag %d, fixture wants %d", which, name, r, tie[size_t(r)], want_tie[r]);
        if (!tie[size_t(r)])
            CHECK(same(ref_k.data() + size_t(r) * 10, pk.data() + size_t(r) * 10, 40) && same(ref_w.data() + size_t(r) * 10, wt.data() + size_t(r) * 10, 40),
                  "%s %s row %d: card picks/weights", which, name, r);
        flagged += tie[size_t(r)] != 0;
    }
    const int replayed = router::replay_ties(kRows, pr.data(), sl.data(), pk.data(), wt.data(), tie.data());
    CHECK(replayed == flagged, "%s %s: %d rows replayed, %d flagged", which, name, replayed, flagged);
    CHECK(same(ref_k.data(), pk.data(), ref_k.size() * 4) && same(ref_w.data(), wt.data(), ref_w.size() * 4),
          "%s %s: picks/weights after the host fallback", which, name);
    // consumption: the combination reads the (replayed) picks for the executor and the weights for the sum
    std::mt19937_64 g(31);
    std::uniform_real_distribution<float> ud(-4.f, 4.f);
    std::vector<float> res(size_t(kRows) * kUsed * kIn), comb(size_t(kRows) * kIn), ref(comb.size());
    for (auto& v : res) v = ud(g);
    c.combine(pk.data(), kRows, wt.data(), res.data(), res.data(), res.data(), comb.data());
    for (int r = 0; r < kRows; ++r)
        router::combine(res.data() + size_t(r) * kUsed * kIn, ref_w.data() + size_t(r) * kUsed, ref.data() + size_t(r) * kIn);
    CHECK(same(comb.data(), ref.data(), comb.size() * 4), "%s %s: combination with the router's picks", which, name);
    return flagged;
}

void test_router(card::Card& c, const char* which) {
    std::mt19937_64 g(77);
    std::normal_distribution<float> nd(0.f, 0.05f);
    std::vector<float> W(size_t(kExperts) * 3072), bias(kExperts), x(size_t(kRows) * 3072);
    for (auto& v : W) v = nd(g);
    for (auto& v : bias) v = nd(g) * 0.1f;
    for (auto& v : x) v = nd(g) * 20.f;
    for (int i = 0; i < 3072; ++i) x[3072 + size_t(i)] = 0.f;  // row 1: logits 0, probs 0.5 for every expert
    const int any[kRows] = {-1, -1, -1};
    // random bias: no ties (twice: the row counters of k_router must reset between launches)
    route_case(c, which, "random", W, bias, x, any);
    route_case(c, which, "random again", W, bias, x, any);
    // zero bias: row 1's 512 scores are all equal: flagged, the host's sort decides
    const std::vector<float> zero(kExperts, 0.f);
    const int all_equal[kRows] = {-1, 1, -1};
    CHECK(route_case(c, which, "all equal", W, zero, x, all_equal) >= 1, "%s: no flagged row", which);
    // ten distinct leaders above 502 equal scores (row 1): no tie (the eleventh is below the tenth)
    std::vector<float> leaders(kExperts, 0.f);
    for (int i = 0; i < kUsed; ++i) leaders[size_t(37 * i + 5)] = 0.01f * float(i + 1);
    const int no_tie[kRows] = {-1, 0, -1};
    route_case(c, which, "leaders", W, leaders, x, no_tie);
    // the tenth equal to the eleventh (row 1): flagged
    std::vector<float> cut = leaders;
    cut[300] = 0.01f;
    const int flag1[kRows] = {-1, 1, -1};
    route_case(c, which, "tie at the cut", W, cut, x, flag1);
    // two equal leaders (row 1): flagged
    std::vector<float> top = leaders;
    top[size_t(37 * 8 + 5)] = 0.1f;
    route_case(c, which, "tie at the top", W, top, x, flag1);
}

}  // namespace

int main(int argc, char** argv) {
    int d0 = 0, d1 = 1;
    bool one_card = false;
    const char* lock_fd = nullptr;
    for (int i = 1; i + 1 < argc; i += 2) {
        const std::string k = argv[i];
        if (k == "--card0") d0 = std::atoi(argv[i + 1]);
        else if (k == "--card1") d1 = std::atoi(argv[i + 1]);
        else if (k == "--lock-fd") lock_fd = argv[i + 1];
        else { std::fprintf(stderr, "unknown option %s\n", argv[i]); return 2; }
    }
    try {
        testing::require_floor(nullptr, 256ull << 20, "before the run");   // about 60 matrices of 1.6 MB plus buffers
        testing::RuntimeLock gpu_lock("gpu.lock", lock_fd);                // held until the cards' memory is freed
        const int nd = card::device_count();
        if (nd < 1) throw std::runtime_error("no CUDA device");
        if (d0 < 0 || d0 >= nd) throw std::runtime_error("no device " + std::to_string(d0));
        if (d1 < 0 || d1 >= nd || d1 == d0) {
            one_card = true;   // both places on one device: not the full T3
            d1 = d0;
        }
        std::printf("card0 on device %d, card1 on device %d%s\n", d0, d1, one_card ? " (ONE-CARD RUN)" : "");
        Experts ex;
        for (int32_t e : kPicks)
            if (!ex.up.count(e)) {
                ex.up[e] = random_matrix(100 + uint64_t(e));
                ex.down[e] = random_matrix(9000 + uint64_t(e));
                ex.cm[e].resize(kMatrixBytes);
                cpu::cm_from_rm(ex.down[e].data(), ex.cm[e].data());
            }
        std::mt19937_64 g(5);
        std::normal_distribution<float> nd_(0.f, 1.f);
        std::vector<float> lat(size_t(kRows) * kIn);
        for (auto& v : lat) v = nd_(g);
        for (int i = 0; i < 32; ++i) lat[size_t(kIn + i)] = 1e-38f;  // a block whose 127/max overflows: codes -128
        std::vector<BlockQ8> latent(size_t(kRows) * kInBlocks), card_latent(latent.size());
        cpu::quantize_q8_0(lat.data(), latent.data(), nullptr, kRows * kInBlocks);
        CHECK(latent[kInBlocks].qs[0] == -128, "the overflow block codes -128");
        card::Card c0(d0, 0, kFull0, kHalf0, kRows), c1(d1, 1, kFull1, kHalf1, kRows);
        c0.code(lat.data(), kIn, kRows, card_latent.data());
        CHECK(same(latent.data(), card_latent.data(), latent.size() * sizeof(BlockQ8)), "card coding of the latent");
        {
            std::vector<float> h(kHid);
            for (int i = 0; i < kHid; ++i) h[size_t(i)] = act_ref(nd_(g) - 1.f);
            for (int i = 0; i < 32; ++i) h[size_t(i)] = 2e-38f;
            std::vector<BlockQ8> a(kHidBlocks), b(kHidBlocks);
            cpu::quantize_q8_0(h.data(), a.data(), nullptr, kHidBlocks);
            c1.code(h.data(), kHid, 1, b.data());
            CHECK(same(a.data(), b.data(), kHidCodeBytes), "card coding of a hidden row");
        }
        const size_t pairs = size_t(kRows) * kUsed;
        std::vector<float> ref_rows(pairs * kIn);
        std::vector<BlockQ8> ref_hid(pairs * kHidBlocks);
        for (size_t p = 0; p < pairs; ++p)
            expert_ref(ex.up[kPicks[p]].data(), ex.down[kPicks[p]].data(), latent.data() + (p / kUsed) * kInBlocks,
                       ref_rows.data() + p * kIn, ref_hid.data() + p * kHidBlocks);
        CHECK(!same(ref_rows.data(), ref_rows.data() + kIn, kIn * 4), "experts 256 and 0 give the same row");
        std::vector<float> weights(pairs);
        for (size_t p = 0; p < pairs; ++p) weights[p] = 0.05f + 0.01f * float(p % kUsed) + 1e-3f * float(p / kUsed);
        std::vector<float> ref_comb(size_t(kRows) * kIn);
        for (int r = 0; r < kRows; ++r)
            router::combine(ref_rows.data() + size_t(r) * kUsed * kIn, weights.data() + size_t(r) * kUsed, ref_comb.data() + size_t(r) * kIn);

        const int blocks = 28;
        int on_cards = 0;
        on_cards += run_case("host", Placement::all_host(blocks), ex, c0, c1, latent, ref_rows, ref_hid, weights, ref_comb);

        Placement mixed(blocks);
        mixed.set(kBlock, 256, make_home(Place::Card0, 0));
        mixed.set(kBlock, 0, make_home(Place::Card0, kFull0 - 1));
        mixed.set(kBlock, 511, make_home(Place::Card1, kFull1 - 1));
        mixed.set(kBlock, 255, make_home(Place::Card1, 0));
        mixed.set(kBlock, 3, make_home(Place::Card0, 3));
        on_cards += run_case("mixed", mixed, ex, c0, c1, latent, ref_rows, ref_hid, weights, ref_comb);

        Placement half(blocks);
        half.set(kBlock, 256, make_home(Place::Half, 0, 0));
        half.set(kBlock, 257, make_home(Place::Half, kHalf1 - 1, 1));
        half.set(kBlock, 1, make_home(Place::Half, kHalf0 - 1, 0));
        half.set(kBlock, 511, make_home(Place::Card0, 0));   // slot 0 now holds another expert than in "mixed"
        half.set(kBlock, 255, make_home(Place::Card1, kFull1 - 1));
        half.set(kBlock, 0, make_home(Place::Half, 0, 1));
        on_cards += run_case("half", half, ex, c0, c1, latent, ref_rows, ref_hid, weights, ref_comb);

        Placement cards(blocks);
        int s0 = 0, s1 = 0, h0 = 0, h1 = 0;
        for (const auto& [e, m] : ex.up) {
            (void) m;
            if (e % 2 == 0 && s0 < kFull0) cards.set(kBlock, e, make_home(Place::Card0, s0++));
            else if (s1 < kFull1) cards.set(kBlock, e, make_home(Place::Card1, s1++));
            else if (h0 < kHalf0) cards.set(kBlock, e, make_home(Place::Half, h0++, 0));
            else if (h1 < kHalf1) cards.set(kBlock, e, make_home(Place::Half, h1++, 1));
            else if (s0 < kFull0) cards.set(kBlock, e, make_home(Place::Card0, s0++));
            else throw std::logic_error("the pools are too small for the 'cards' case");
        }
        on_cards += run_case("cards", cards, ex, c0, c1, latent, ref_rows, ref_hid, weights, ref_comb);
        CHECK(on_cards >= 50, "only %d pairs went to cards", on_cards);

        test_router(c0, "card0");
        test_router(c1, "card1");
    } catch (const std::exception& e) {
        std::fprintf(stderr, "nano-experts-t3: %s\n", e.what());
        return 1;
    }
    const bool ok = failures == 0 && checks >= 300;
    if (!ok) { std::printf("T3 experts and router: FAIL (%d checks, %d failures)\n", checks, failures); return 1; }
    if (one_card) {
        std::printf("T3 experts and router: ONE CARD (%d checks, no differences; both places on one device, not a T3 pass)\n", checks);
        return 3;
    }
    std::printf("T3 experts and router: PASS (%d checks, 0 failures)\n", checks);
    return 0;
}
