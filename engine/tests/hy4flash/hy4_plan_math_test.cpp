// #6744: the Hy4-Flash work arena's score buffer (no GPU, no model). The numbers are the reporter's / Boston's allocation trace.
#include <cstdint>
#include <cstdio>

#include "hy4_plan_math.h"
#include "hy4_cold_budget.h"

static int failed = 0;
#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #x); ++failed; } } while (0)

int main() {
    using namespace hy4;
    // Lazy cold slots can all be filled between two pressure samples.
    constexpr uint64_t gib = 1ull << 30, slot = 2ull << 20;
    CHECK(cold_untouched_kib(15000, 12000, 2000, 1000) == 9000);
    CHECK(cold_untouched_kib(12000, 15000, 11000, 2000) == 0);
    CHECK(cold_untouched_kib(15000, 12000, UINT64_MAX, 0) == 0);
    CHECK(cold_untouched_kib(UINT64_MAX, 12000, 0, 0) == 0);
    CHECK(!cold_can_start(12 * gib + 2 * slot - 1, 8 * gib, slot));
    CHECK(cold_can_start(12 * gib + 2 * slot, 8 * gib, slot));
    CHECK(!cold_can_start(14 * gib, 8 * gib - 1, slot));
    CHECK(!cold_can_start(14 * gib, 14 * gib, slot));
    CHECK(cold_start_budget(11 * gib, 0, 0) == 0);
    CHECK(cold_start_budget(14 * gib, 0, 0) == 2 * gib);
    CHECK(cold_start_budget(14 * gib, 8 * gib, slot) == 2 * gib - 2 * slot);
    CHECK(cold_start_budget(14 * gib, 13 * gib, slot) == gib - 2 * slot);
    CHECK(cold_start_budget(14 * gib, 13 * gib, UINT64_MAX) == 0);
    int active = 2;
    for (int tick = 0; tick < 10; ++tick) {
        active = cold_slot_target(12 * gib, 8 * gib, 0, slot, active, 8192);
        CHECK(active == 1536);  // the same 3 GiB can only be promised once
    }
    CHECK(cold_slot_target(11 * gib, 8 * gib, gib, slot, active, 8192) == active);
    CHECK(cold_slot_target(9 * gib, 8 * gib, 3 * gib, slot, active, 8192) == active);
    CHECK(cold_slot_target(8 * gib, 8 * gib, 3 * gib, slot, active, 8192) == 1024);
    CHECK(cold_slot_target(8 * gib, 8 * gib, 0, slot, active, 8192) == 2);
    CHECK(cold_slot_target(0, 8 * gib, gib, slot, active, 8192) == 2);
    CHECK(cold_slot_target(25 * gib, 8 * gib, 0, slot, 2, 64) == 64);
    // the trace on an RTX A6000 at --max-context 1048576, chunk 8192: dalloc of 8,590,196,736 bytes right after the experts
    CHECK(score_buffer_bytes(8192, 1048576) == 8590196736ull);
    CHECK(score_buffer_bytes(8192, 524288) == 4295229440ull);                  // 512K: 4,295,229,440 (also in the trace)
    CHECK(score_buffer_bytes(4096, 1048576) == 4295098368ull);                 // the R9700's chunk of 4096 at 1M
    // at 128K it is small, so the old plan was right there: the activation scratch is the larger term
    const uint64_t act = 2ull * 8192 * 16384 * 4, moe = 8192ull * 16 * 1536 * 6;
    CHECK(score_buffer_bytes(8192, 131072) < moe);
    CHECK(work_arena_bytes(act, 8192, 131072, moe) == moe);
    // from 256K up the score buffer is the arena and the plan has to reserve it: 1M at chunk 8192 adds 7.4 GB over the old estimate
    CHECK(work_arena_bytes(act, 8192, 1048576, moe) == 8590196736ull);
    CHECK(work_arena_bytes(act, 8192, 1048576, moe) > moe + 7000000000ull);
    CHECK(work_arena_bytes(act, 8192, 262144, moe) == 2147745792ull);
    if (failed) return 1;
    std::printf("hy4_plan_math_test: ok\n");
    return 0;
}
