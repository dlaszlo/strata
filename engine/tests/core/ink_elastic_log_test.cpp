// The counts and the words of the elastic expert pool's log lines (src/inkling2/ink_elastic_log.h), with the slot policy the engine uses (strata/core/ink_expert_policy.hpp).
#include "ink_elastic_log.h"
#include "strata/core/ink_expert_policy.hpp"

#include <cstdio>
#include <string>
#include <vector>

static int failures = 0;
#define CHECK(c) do { if (!(c)) { std::printf("FAILED %s:%d: %s\n", __FILE__, __LINE__, #c); ++failures; } } while (0)

namespace {
struct TierClass { strata::core::InkExpertPolicy pol; };   // what elastic_slot_pool_experts reads of InkHybridEngine::TierClass

bool has(const std::string& s, const char* part) { return s.find(part) != std::string::npos; }
}  // namespace

int main() {
    // two size classes, 60 + 40 experts, 20 + 10 of them in slots: a load with 30 experts on the card and 70 in host memory
    constexpr size_t kTotal = 100;
    std::vector<TierClass> cls(2);
    for (int c = 0; c < 2; ++c) {
        std::vector<int> owner(c ? 10 : 20);
        for (size_t s = 0; s < owner.size(); ++s) owner[s] = (int)s;
        cls[(size_t)c].pol.init(c ? 40 : 60, {}, owner);
    }
    auto now = [&] { return ink2::elastic_slot_pool_experts(cls, kTotal); };
    CHECK(now().on_card == 30 && now().on_host == 70);

    // the K/V takes the end of the pool: all ten slots of the second class and the last three of the first
    for (int s = 9; s >= 0; --s) CHECK(cls[1].pol.kill_slot(s) == s);
    for (int s = 19; s >= 17; --s) CHECK(cls[0].pol.kill_slot(s) == s);
    CHECK(now().on_card == 17 && now().on_host == 83);
    const std::string taken = ink2::elastic_taken_line(true, 13, 26.0, now(), kTotal);
    CHECK(taken == "[InkElastic] 13 chunks (26.0 MiB) of the expert slots at the end of the pool went to the K/V: 17 of 100 experts stay on the card, 83 on the host");
    CHECK(cls[1].pol.kill_slot(4) == -1 && now().on_card == 17);     // a slot that is off already changes nothing

    // the context ends: the slots are back and empty, so no expert is back yet
    for (int s = 0; s < 10; ++s) cls[1].pol.revive_slot(s);
    for (int s = 17; s < 20; ++s) cls[0].pol.revive_slot(s);
    CHECK(now().on_card == 17 && now().on_host == 83);
    const std::string back = ink2::elastic_returned_line(true, 8192, 13, now());
    CHECK(has(back, "K/V back to 8192 tokens, 13 chunks went back to the expert slots") && has(back, "empty") && has(back, "(17 on the card, 83 on the host)"));

    // the next round fills five of them
    for (int k = 20; k < 25; ++k) cls[1].pol.add_use(k, 9.0f);
    CHECK(cls[1].pol.round().size() == 5);
    CHECK(now().on_card == 22 && now().on_host == 78);

    // the table pool keeps its words: its tail is the coldest, and its experts are read back at once
    CHECK(ink2::elastic_taken_line(false, 2, 4.0, {3000, 72}, 3072) ==
          "[InkElastic] 2 chunks (4.0 MiB) of the coldest experts went to the K/V: 3000 of 3072 experts stay on the card, 72 on the host");
    CHECK(ink2::elastic_returned_line(false, 8192, 2, {3072, 0}) ==
          "[InkElastic] context ended: K/V back to 8192 tokens, 2 chunks went back to the experts (3072 on the card, 0 on the host)");

    CHECK(ink2::elastic_slot_pool_experts(std::vector<TierClass>{}, 0).on_card == 0);
    std::printf(failures ? "ink_elastic_log_test: %d FAILED\n" : "ink_elastic_log_test: OK\n", failures);
    return failures ? 1 : 0;
}
