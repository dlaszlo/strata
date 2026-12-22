// The page-locked share of the experts a prompt streams, the ring depth and the lend cap it decides: no GPU, no model.
#include <cstdint>
#include <cstdio>
#include <vector>

#include "../../src/prefill/pinned_share_rule.hpp"

namespace rule = strata::prefill::pinned_rule;

static int failed = 0;
#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #x); ++failed; } } while (0)

struct Expert {
    int32_t slot;      // on the card that reads the prompt, -1: none
    uint64_t bytes;
    bool locked;       // its host copy is page-locked
};

static double share(const std::vector<Expert>& experts, int64_t first_lent) {
    rule::StreamedBytes sum;
    for (const Expert& e : experts) sum.add(e.slot, first_lent, e.bytes, e.locked);
    return sum.share();
}

int main() {
    {   // no resident expert: every expert is streamed, the figure over all of them
        CHECK(share({{-1, 100, true}, {-1, 100, true}}, -1) == 1.0);
        CHECK(share({{-1, 100, true}, {-1, 300, false}}, -1) == 0.25);   // by bytes, not by count
        CHECK(share({{-1, 100, false}, {-1, 100, false}}, -1) == 0.0);
    }
    {   // --resident-experts: the card holds a quarter without a RAM copy, the RAM copy page-locks the rest
        std::vector<Expert> experts;
        for (int i = 0; i < 100; ++i) experts.push_back({i < 26 ? i : -1, 100, i >= 26});
        CHECK(share(experts, -1) == 1.0);
        CHECK(rule::direct(share(experts, -1)));
        // four borrowed slots whose experts the RAM copy did not keep: streamed, not locked
        CHECK(share(experts, 22) == 74.0 / 78.0);
        // all of the card's slots borrowed: the figure over every expert
        CHECK(share(experts, 0) == 0.74);
        // ...and with the lend region in the RAM copy the borrowed slots' experts are locked too
        for (int i = 22; i < 26; ++i) experts[(size_t) i].locked = true;
        CHECK(share(experts, 22) == 1.0);
    }
    {   // a borrowed slot counts from the first one on; the slot below it stays the card's
        const std::vector<Expert> experts = {{4, 100, false}, {5, 100, true}, {6, 100, false}, {-1, 200, true}};
        CHECK(share(experts, 5) == 0.75);
        CHECK(share(experts, 7) == 1.0);
        CHECK(share(experts, -1) == 1.0);
    }
    {   // nothing to stream
        CHECK(share({}, -1) == 1.0);
        CHECK(share({{0, 100, false}, {1, 100, false}}, -1) == 1.0);
        CHECK(share({{0, 100, false}, {1, 100, false}}, 1) == 0.0);
    }
    {   // two cards: an expert only the second card holds has no slot on the first and is streamed to it
        // the peer card's experts stay in the RAM copy, a helper card's do not
        const std::vector<Expert> peer = {{0, 100, false}, {-1, 100, true}, {-1, 100, true}};
        const std::vector<Expert> helper = {{0, 100, false}, {-1, 100, false}, {-1, 300, true}};
        CHECK(share(peer, -1) == 1.0);
        CHECK(share(helper, -1) == 0.75);
    }
    {   // which share plans the loan
        CHECK(rule::planned(false, 0.0, 0.0, true) == 0.0);     // the default: over every expert, before the RAM copy is locked
        CHECK(rule::planned(false, 0.74, 1.0, false) == 0.74);
        CHECK(rule::planned(true, 0.0, 0.0, true) == 1.0);      // the RAM copy will lock every one of them
        CHECK(rule::planned(true, 0.0, 0.0, false) == 0.0);     // a pageable or budgeted copy: nothing to count on
        CHECK(rule::planned(true, 0.74, 1.0, false) == 1.0);    // an arena locked by need
        // once locked: lowered, never raised
        CHECK(rule::settled(1.0, 1.0) == 1.0);
        CHECK(rule::settled(1.0, 0.6) == 0.6);
        CHECK(rule::settled(0.0, 1.0) == 0.0);
    }
    {   // the ring: what the share asks for, and the cap
        CHECK(rule::ring_wanted(1.0, true) == 1024 && rule::ring_wanted(1.0, false) == 384);
        CHECK(rule::ring_wanted(0.9, true) == 1024 && rule::ring_wanted(0.89, true) == 96);
        CHECK(rule::ring_wanted(0.0, true) == 96 && rule::ring_wanted(0.74, false) == 96);
        CHECK(rule::ring_cap(true, false) == 1024);             // Q2_0's own pack
        CHECK(rule::ring_cap(true, true) == 512);               // a native pack never holds 1024
        CHECK(rule::ring_cap(false, true) == 512 && rule::ring_cap(false, false) == 512);
        CHECK(rule::ring_clamped(rule::ring_wanted(1.0, true), rule::ring_cap(true, true)) == 512);
        CHECK(rule::ring_clamped(rule::ring_wanted(1.0, false), rule::ring_cap(false, true)) == 384);
        CHECK(rule::ring_clamped(96, 512) == 96 && rule::ring_clamped(4, 512) == 16 && rule::ring_clamped(0, 512) == 16);
    }
    CHECK(rule::lend_pct(1.0) == 90 && rule::lend_pct(0.9) == 90 && rule::lend_pct(0.89) == 85 && rule::lend_pct(0.0) == 85);
    if (failed != 0) return 1;
    std::printf("pinned_share_rule_test: all checks passed\n");
    return 0;
}
