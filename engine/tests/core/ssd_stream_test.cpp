// SPDX-License-Identifier: MIT
// tests/core/ssd_stream_test.cpp - unit tests for 3-tier NVMe streaming primitives:
//   1. TwoPriorityExpertScheduler: q_demand preempts 512 KiB chunked q_prefetch, late slot binding,
//      promote_to_demand deduplication, drop_stale cancellation, and proj_ready[3] overlap + slot-reuse reset
//   2. MoeWavePlan: pe128 prompt-end recency scoring, Order A wave planning, resident pinning, <= 1.0 reads/expert
//   3. VramCopybackQueue + IdlePreloader (<100us active yield)
//   4. RouterLookahead v2: shared-expert residual input, 2-layer L+1/L+2 prediction, zero-drop latest mailbox

#include "strata/core/moe_wave_plan.hpp"
#include "strata/core/router_lookahead_v2.hpp"
#include "strata/core/ssd_stream_scheduler.hpp"

#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <future>
#include <latch>
#include <mutex>
#include <thread>
#include <vector>

#define CHECK(cond) do { \
    if (!(cond)) { \
        std::fprintf(stderr, "ssd_stream_test FAIL at line %d: %s\n", __LINE__, #cond); \
        std::abort(); \
    } \
} while (0)

namespace {

using namespace strata::core;

void test_proj_ready_overlap_and_slot_reuse() {
    constexpr size_t kBlob = 1536 * 1024;  // 1.5 MiB: gate+up = 1.0 MiB, down = 512 KiB
    constexpr size_t kDnOff = 1024 * 1024;
    std::vector<uint8_t> disk(kBlob * 4);
    for (size_t i = 0; i < disk.size(); ++i) disk[i] = static_cast<uint8_t>((i * 37 + 13) & 0xFFu);
    std::vector<uint8_t> slot_mem(kBlob * 2, 0);

    std::atomic<bool> gate_up_observed_before_down{false};
    std::atomic<bool> allow_down_finish{false};

    TwoPriorityExpertScheduler sched;
    sched.start(
        1, 2,
        [&](int /*file_idx*/, uint64_t off, uint8_t* dst, size_t len) -> bool {
            // Delay the down projection slightly so compute can prove gate+up became ready first!
            if (off % kBlob >= kDnOff) {
                while (!allow_down_finish.load(std::memory_order_acquire)) {
                    std::this_thread::sleep_for(std::chrono::microseconds(50));
                }
            }
            std::memcpy(dst, disk.data() + off, len);
            return true;
        });

    // First load into slot 0
    auto req1 = StreamExpertReq::make_contiguous_split(
        10, 0, 1, 0, slot_mem.data(), 0, 0, kBlob, kDnOff);
    sched.enqueue_demand(req1);

    // Wait for gate+up while down is still blocked -> MUST succeed immediately!
    CHECK(sched.slot_state(0)->wait_gate_up());
    CHECK(sched.slot_state(0)->proj_ready[2].load(std::memory_order_acquire) == kProjPending);
    gate_up_observed_before_down.store(true);
    allow_down_finish.store(true, std::memory_order_release);
    CHECK(sched.slot_state(0)->wait_down());
    CHECK(std::memcmp(slot_mem.data(), disk.data(), kBlob) == 0);
    CHECK(gate_up_observed_before_down.load());

    // CRITICAL SLOT-REUSE INVARIANT: enqueueing a NEW expert into slot 0 MUST reset proj_ready[0..2]
    // to kProjPending BEFORE the queue push so compute never observes stale kProjReady!
    allow_down_finish.store(false, std::memory_order_release);
    auto req2 = StreamExpertReq::make_contiguous_split(
        11, 1, 1, 0, slot_mem.data(), 0, kBlob, kBlob, kDnOff);
    sched.enqueue_demand(req2);
    CHECK(sched.slot_state(0)->wait_gate_up());
    CHECK(sched.slot_state(0)->proj_ready[2].load(std::memory_order_acquire) == kProjPending);
    allow_down_finish.store(true, std::memory_order_release);
    CHECK(sched.slot_state(0)->wait_down());
    CHECK(std::memcmp(slot_mem.data(), disk.data() + kBlob, kBlob) == 0);

    sched.stop();
    std::printf("ssd_stream_test: proj_ready[3] overlap + slot-reuse reset PASS\n");
}

void test_demand_preempts_chunked_prefetch_and_drop_stale() {
    constexpr size_t kBlob = 4 * kPrefetchChunkBytes;  // 2 MiB = 4 chunks of 512 KiB
    std::vector<uint8_t> slot_mem(4 * kBlob, 0);
    std::atomic<int> next_pf_slot{1};
    std::atomic<bool> demand_finished_before_prefetch{false};
    std::atomic<int> pf_chunks_done{0};

    TwoPriorityExpertScheduler sched;
    sched.start(
        1, 4,
        [&](int /*file_idx*/, uint64_t off, uint8_t* dst, size_t len) -> bool {
            std::memset(dst, static_cast<int>((off >> 20) + 1), len);
            if (len == kPrefetchChunkBytes) {
                pf_chunks_done.fetch_add(1, std::memory_order_release);
                std::this_thread::sleep_for(std::chrono::milliseconds(4));
            }
            return true;
        },
        [&](const StreamExpertReq& /*req*/, int& out_slot, uint8_t*& out_dst) -> bool {
            int s = next_pf_slot.fetch_add(1);
            if (s >= 4) return false;
            out_slot = s;
            out_dst = slot_mem.data() + static_cast<size_t>(s) * kBlob;
            return true;
        });

    // Queue a 2 MiB late-bound prefetch for layer 5, plus a stale one for layer 1
    auto pf5 = StreamExpertReq::make_contiguous_split(500, 5, 1, -1, nullptr, 0, 0, kBlob, 0);
    auto pf1 = StreamExpertReq::make_contiguous_split(100, 1, 1, -1, nullptr, 0, kBlob, kBlob, 0);
    CHECK(sched.enqueue_prefetch(pf5));
    CHECK(sched.enqueue_prefetch(pf1));
    CHECK(!sched.enqueue_prefetch(pf5));  // deduplicated!

    // Wait for first 512 KiB chunk of pf5 to start, then inject a demand read on slot 0!
    while (pf_chunks_done.load(std::memory_order_acquire) < 1) {
        std::this_thread::sleep_for(std::chrono::microseconds(100));
    }
    auto dem = StreamExpertReq::make_contiguous_split(200, 2, 1, 0, slot_mem.data(), 0, 2 * kBlob, kBlob, 0);
    sched.enqueue_demand(dem);
    sched.wait_all_demand();
    // Demand MUST have finished BEFORE all 4 chunks of pf5 completed (preempted at chunk boundary!)
    demand_finished_before_prefetch.store(pf_chunks_done.load(std::memory_order_acquire) < 4);
    CHECK(demand_finished_before_prefetch.load());

    // drop_stale(layer=3, gen=1) must drop or cancel layer 1 prefetch
    sched.drop_stale(3, 1);
    sched.wait_all();

    const auto st = sched.stats();
    CHECK(st.demand_completed == 1);
    CHECK(st.prefetch_preempted >= 1);
    CHECK(st.prefetch_dropped >= 1);
    sched.stop();
    std::printf("ssd_stream_test: demand preempts 512 KiB prefetch + drop_stale PASS (preempted=%llu, dropped=%llu)\n",
                (unsigned long long) st.prefetch_preempted, (unsigned long long) st.prefetch_dropped);
}

void test_promote_to_demand() {
    constexpr size_t kBlob = 64 * 1024;
    std::vector<uint8_t> slot_mem(2 * kBlob, 0);
    std::atomic<int> read_calls{0};
    std::atomic<bool> hold{true};

    TwoPriorityExpertScheduler sched;
    sched.start(
        1, 2,
        [&](int, uint64_t, uint8_t* dst, size_t len) -> bool {
            while (hold.load(std::memory_order_acquire)) std::this_thread::sleep_for(std::chrono::microseconds(50));
            read_calls.fetch_add(1, std::memory_order_relaxed);
            std::memset(dst, 0x5A, len);
            return true;
        });

    // Block worker on job A, enqueue prefetch B, then promote B to demand!
    auto jobA = StreamExpertReq::make_contiguous_split(1, 0, 1, 0, slot_mem.data(), 0, 0, kBlob, 0);
    auto jobB = StreamExpertReq::make_contiguous_split(2, 1, 1, -1, nullptr, 0, kBlob, kBlob, 0);
    sched.enqueue_demand(jobA);
    CHECK(sched.enqueue_prefetch(jobB));
    CHECK(sched.promote_to_demand(2, 1, slot_mem.data() + kBlob));
    hold.store(false, std::memory_order_release);
    sched.wait_all();

    CHECK(read_calls.load() == 2);  // NO duplicate read for promoted key 2!
    CHECK(slot_mem[kBlob] == 0x5A);
    CHECK(sched.stats().prefetch_promoted == 1);
    sched.stop();
    std::printf("ssd_stream_test: promote_to_demand deduplication PASS\n");
}

void test_cancelled_prefetch_keeps_demand_inflight() {
    constexpr size_t kChunk = 4096;
    constexpr size_t kBlob = 2 * kChunk;
    std::vector<uint8_t> slots(3 * kBlob);
    std::latch prefetch_started(1), demand_started(1), next_read_started(1);
    std::latch finish_prefetch(1), finish_demand(1);
    std::atomic<bool> demand_completed{false};

    TwoPriorityExpertScheduler sched;
    sched.start(2, 3, [&](int, uint64_t, uint8_t* dst, size_t) {
        if (dst == slots.data()) {
            prefetch_started.count_down();
            finish_prefetch.wait();
        } else if (dst == slots.data() + kBlob) {
            demand_started.count_down();
            finish_demand.wait();
        } else {
            CHECK(dst == slots.data() + 2 * kBlob);
            next_read_started.count_down();
        }
        return true;
    }, nullptr, [&](const StreamExpertReq& req, bool ok, bool was_prefetch) {
        if (was_prefetch) CHECK(!ok);
        if (req.slot == 1) demand_completed.store(true, std::memory_order_release);
    }, kChunk);

    auto prefetch = StreamExpertReq::make_contiguous_split(1, 0, 1, 0, slots.data(), 0, 0, kBlob, 0);
    auto demand = prefetch;
    demand.slot = 1;
    demand.dst += kBlob;
    CHECK(sched.enqueue_prefetch(prefetch));
    prefetch_started.wait();
    CHECK(sched.enqueue_demand(demand));
    demand_started.wait();

    // Only the prefetch worker can pick this up, after retiring the cancelled read.
    auto next = StreamExpertReq::make_contiguous_split(2, 0, 1, 2, slots.data() + 2 * kBlob, 0, kBlob, kBlob, 0);
    CHECK(sched.enqueue_demand(next));
    finish_prefetch.count_down();
    next_read_started.wait();
    CHECK(sched.stats().prefetch_dropped == 1);
    auto hint = prefetch;
    hint.slot = -1;
    hint.dst = nullptr;
    CHECK(!sched.enqueue_prefetch(hint));

    // The original slot is quiescent even though the same key is still reading into slot 1.
    sched.cancel_slot(0);
    std::thread cancel([&] {
        sched.cancel_slot(1);
        CHECK(demand_completed.load(std::memory_order_acquire));
    });
    while (!sched.slot_state(1)->cancelled.load(std::memory_order_acquire)) std::this_thread::yield();
    finish_demand.count_down();
    cancel.join();
    sched.wait_all();
    sched.stop();
    std::printf("ssd_stream_test: cancelled prefetch keeps same-key demand in flight PASS\n");
}

void test_demand_cancels_binding_prefetch() {
    constexpr size_t kChunk = 4096, kBlob = 2 * kChunk;
    std::vector<uint8_t> slots(2 * kBlob);
    std::latch binding(1), finish_binding(1);
    std::atomic<int> prefetch_reads{0};
    TwoPriorityExpertScheduler sched;
    sched.start(2, 2, [&](int, uint64_t, uint8_t* dst, size_t) {
        if (dst < slots.data() + kBlob) ++prefetch_reads;
        return true;
    }, [&](const StreamExpertReq&, int& slot, uint8_t*& dst) {
        binding.count_down();
        finish_binding.wait();
        slot = 0;
        dst = slots.data();
        return true;
    }, nullptr, kChunk);

    auto req = StreamExpertReq::make_contiguous_split(7, 0, 1, -1, nullptr, 0, 0, kBlob, 0);
    CHECK(sched.enqueue_prefetch(req));
    binding.wait();
    req.slot = 1;
    req.dst = slots.data() + kBlob;
    CHECK(sched.enqueue_demand(req));
    sched.wait_all_demand();
    finish_binding.count_down();
    sched.wait_all();
    CHECK(prefetch_reads.load() == 0);
    CHECK(sched.stats().prefetch_dropped == 1);
    std::printf("ssd_stream_test: demand cancels a binding prefetch PASS\n");
}

void test_same_slot_promotion_keeps_published_readiness() {
    constexpr size_t kChunk = 4096, kBlob = 2 * kChunk;
    std::vector<uint8_t> slot(kBlob);
    std::latch down_started(1), finish_down(1);
    int reads = 0;
    TwoPriorityExpertScheduler sched;
    sched.start(1, 1, [&](int, uint64_t off, uint8_t*, size_t) {
        ++reads;
        if (off == kChunk && reads == 2) {
            down_started.count_down();
            finish_down.wait();
        }
        return true;
    }, nullptr, nullptr, kChunk);

    auto req = StreamExpertReq::make_contiguous_split(5, 0, 1, 0, slot.data(), 0, 0, kBlob, kChunk);
    CHECK(sched.enqueue_prefetch(req));
    down_started.wait();
    const bool enqueued = sched.enqueue_demand(req);
    const bool gate_up_still_ready =
        sched.slot_state(0)->proj_ready[0].load() == kProjReady &&
        sched.slot_state(0)->proj_ready[1].load() == kProjReady;
    finish_down.count_down();
    sched.wait_all();

    CHECK(!enqueued);
    CHECK(gate_up_still_ready);
    CHECK(sched.slot_state(0)->proj_ready[2].load() == kProjReady);
    CHECK(reads == 2);
    CHECK(sched.stats().prefetch_promoted == 1);
    std::printf("ssd_stream_test: same-slot promotion keeps published readiness PASS\n");
}

void test_cancel_slot_waits_for_queued_demand() {
    constexpr size_t kBlob = 4096;
    std::vector<uint8_t> slots(2 * kBlob);
    std::latch busy(1), release_worker(1);
    std::promise<void> cancelled;
    auto returned = cancelled.get_future();
    TwoPriorityExpertScheduler sched;
    sched.start(1, 2, [&](int, uint64_t off, uint8_t*, size_t) {
        if (off == 0) {
            busy.count_down();
            release_worker.wait();
        }
        return true;
    });

    auto req = StreamExpertReq::make_contiguous_split(1, 0, 1, 0, slots.data(), 0, 0, kBlob, 0);
    CHECK(sched.enqueue_demand(req));
    busy.wait();
    req = StreamExpertReq::make_contiguous_split(2, 0, 1, 1, slots.data() + kBlob, 0, kBlob, kBlob, 0);
    CHECK(sched.enqueue_demand(req));
    std::thread cancel([&] {
        sched.cancel_slot(1);
        cancelled.set_value();
    });
    while (!sched.slot_state(1)->cancelled.load(std::memory_order_acquire)) std::this_thread::yield();
    // The only worker is parked, so the target demand must still be queued.
    CHECK(returned.wait_for(std::chrono::milliseconds(100)) == std::future_status::timeout);
    release_worker.count_down();
    cancel.join();
    CHECK(sched.slot_state(1)->proj_ready[0].load() == kProjReady);
    std::printf("ssd_stream_test: cancel_slot waits for queued demand PASS\n");
}

void test_cancel_slot_cancels_inflight_prefetch() {
    constexpr size_t kChunk = 4096, kBlob = 2 * kChunk;
    std::vector<uint8_t> slot(kBlob);
    std::latch reading(1), finish_chunk(1);
    int reads = 0;
    TwoPriorityExpertScheduler sched;
    sched.start(1, 1, [&](int, uint64_t off, uint8_t*, size_t) {
        ++reads;
        if (off == 0) {
            reading.count_down();
            finish_chunk.wait();
        }
        return true;
    }, nullptr, nullptr, kChunk);
    CHECK(sched.enqueue_prefetch(StreamExpertReq::make_contiguous_split(1, 0, 1, 0, slot.data(), 0, 0, kBlob, 0)));
    reading.wait();
    std::thread cancel([&] { sched.cancel_slot(0); });
    // stats() takes the scheduler lock, after cancel_slot has set the ticket flag.
    while (!sched.slot_state(0)->cancelled.load(std::memory_order_acquire)) std::this_thread::yield();
    (void)sched.stats();
    finish_chunk.count_down();
    cancel.join();
    CHECK(reads == 1);
    CHECK(sched.stats().prefetch_dropped == 1);
    CHECK(sched.slot_state(0)->proj_ready[0].load() == kProjError);
    std::printf("ssd_stream_test: cancel_slot cancels in-flight prefetch PASS\n");
}

void test_cancelled_prefetch_cannot_publish_into_replacement_load() {
    constexpr size_t kChunk = 4096, kBlob = 2 * kChunk;
    std::vector<uint8_t> slot(kBlob);
    std::latch old_read_started(1), finish_old_read(1);
    std::atomic<bool> old_read_completed{false};
    TwoPriorityExpertScheduler sched;
    sched.start(2, 1, [&](int, uint64_t off, uint8_t* dst, size_t bytes) {
        if (off == 0) {
            old_read_started.count_down();
            finish_old_read.wait();
            std::memset(dst, 0x11, bytes);
        } else {
            CHECK(off == kBlob);
            CHECK(old_read_completed.load(std::memory_order_acquire));
            const auto* state = sched.slot_state(0);
            CHECK(state);
            for (const auto& ready : state->proj_ready) {
                CHECK(ready.load() == kProjPending);
            }
            std::memset(dst, 0x22, bytes);
        }
        return true;
    }, nullptr, [&](const StreamExpertReq&, bool ok, bool prefetch) {
        CHECK(ok != prefetch);
        if (prefetch) old_read_completed.store(true, std::memory_order_release);
    }, kChunk);

    auto req = StreamExpertReq::make_contiguous_split(9, 0, 1, 0, slot.data(), 0, 0, kBlob, 0);
    CHECK(sched.enqueue_prefetch(req));
    old_read_started.wait();
    sched.drop_stale(1, 1);
    req.layer = 1;
    req.spans[0].file_off = kBlob;
    CHECK(sched.enqueue_demand(req));
    finish_old_read.count_down();
    sched.wait_all();
    CHECK(sched.slot_state(0)->wait_all());
    CHECK(std::all_of(slot.begin(), slot.end(), [](uint8_t b) { return b == 0x22; }));
    CHECK(sched.stats().prefetch_dropped == 1);
    std::printf("ssd_stream_test: cancelled prefetch leaves replacement readiness alone PASS\n");
}

void test_cancel_slot_waits_for_binding_prefetch() {
    constexpr size_t kBlob = 4096;
    std::vector<uint8_t> slot(kBlob);
    std::latch binding(1), finish_binding(1);
    std::promise<void> cancelled;
    auto returned = cancelled.get_future();
    int reads = 0, completions = 0;
    TwoPriorityExpertScheduler sched;
    sched.start(1, 1, [&](int, uint64_t, uint8_t*, size_t) {
        ++reads;
        return true;
    }, [&](const StreamExpertReq&, int& out_slot, uint8_t*& dst) {
        binding.count_down();
        finish_binding.wait();
        // The binder leaves readiness to the scheduler. Its reset clears the slot flag.
        out_slot = 0;
        dst = slot.data();
        return true;
    }, [&](const StreamExpertReq& req, bool ok, bool prefetch) {
        CHECK(req.slot == 0 && !ok && prefetch);
        ++completions;
    });

    CHECK(sched.enqueue_prefetch(StreamExpertReq::make_contiguous_split(1, 0, 1, -1, nullptr, 0, 0, kBlob, 0)));
    binding.wait();
    std::thread cancel([&] {
        sched.cancel_slot(0);
        cancelled.set_value();
    });
    while (!sched.slot_state(0)->cancelled.load(std::memory_order_acquire)) std::this_thread::yield();
    CHECK(returned.wait_for(std::chrono::milliseconds(100)) == std::future_status::timeout);
    finish_binding.count_down();
    cancel.join();
    CHECK(reads == 0);
    CHECK(completions == 1);
    CHECK(sched.slot_state(0)->proj_ready[0].load() == kProjError);
    std::printf("ssd_stream_test: cancel_slot waits for a binding prefetch and cancels it PASS\n");
}

void test_cancel_slot_reports_queued_bound_prefetch() {
    constexpr size_t kBlob = 4096;
    std::vector<uint8_t> slots(2 * kBlob);
    std::latch busy(1), release_worker(1);
    int completions = 0;
    TwoPriorityExpertScheduler sched;
    sched.start(1, 2, [&](int, uint64_t off, uint8_t*, size_t) {
        CHECK(off == 0);
        busy.count_down();
        release_worker.wait();
        return true;
    }, nullptr, [&](const StreamExpertReq& req, bool ok, bool prefetch) {
        if (!prefetch) return;
        CHECK(req.slot == 1 && req.key == 2 && !ok);
        CHECK(sched.stats().prefetch_dropped == 1);
        ++completions;
    });

    CHECK(sched.enqueue_demand(StreamExpertReq::make_contiguous_split(1, 0, 1, 0, slots.data(), 0, 0, kBlob, 0)));
    busy.wait();
    CHECK(sched.enqueue_prefetch(StreamExpertReq::make_contiguous_split(2, 0, 1, 1, slots.data() + kBlob, 0, kBlob, kBlob, 0)));
    sched.cancel_slot(1);
    CHECK(completions == 1);
    CHECK(sched.pending_prefetch() == 0);
    for (const auto& ready : sched.slot_state(1)->proj_ready) {
        CHECK(ready.load() == kProjError);
    }
    release_worker.count_down();
    sched.wait_all();
    std::printf("ssd_stream_test: cancel_slot reports a queued bound prefetch PASS\n");
}

void test_moe_wave_plan_pe128() {
    // Prompt of T=512 tokens, top_k=2, 32 experts; cache S=12 slots, 4 already resident.
    constexpr int T = 512, K = 2, E = 32;
    std::vector<int32_t> ids(T * K);
    for (int t = 0; t < T; ++t) {
        // Early tokens use low expert IDs; prompt-end tokens concentrate on experts 28..31!
        ids[t * K + 0] = (t < 384) ? (t % 20) : (28 + (t % 4));
        ids[t * K + 1] = (t < 384) ? ((t * 3) % 24) : (28 + ((t + 1) % 4));
    }
    const auto w_pe = compute_pe128_scores(ids.data(), T, K, E);
    CHECK(w_pe[28] > w_pe[0] * 2.0f);
    CHECK(w_pe[31] > w_pe[5] * 2.0f);

    std::vector<int32_t> active;
    for (int e = 0; e < E; ++e) if (w_pe[e] > 0.0f) active.push_back(e);
    std::vector<uint8_t> res(E, 0);
    res[28] = 1; res[29] = 1; res[0] = 1; res[1] = 1;

    const auto plan = plan_moe_waves(active, res, w_pe, 12);
    CHECK(plan.wave0_residents.size() == 4);
    CHECK(plan.wave0_residents[0] == 28 || plan.wave0_residents[0] == 29);
    CHECK(plan.reads_per_expert() < 1.0);
    // Hottest misses (30, 31) MUST appear in the FINAL cold wave so they stay resident for decode token 1!
    CHECK(!plan.cold_waves.empty());
    const auto& last_wave = plan.cold_waves.back();
    bool has30 = std::find(last_wave.begin(), last_wave.end(), 30) != last_wave.end();
    bool has31 = std::find(last_wave.begin(), last_wave.end(), 31) != last_wave.end();
    CHECK(has30 && has31);
    // Every miss read at most once across all waves
    std::vector<int32_t> seen;
    for (const auto& w : plan.cold_waves) seen.insert(seen.end(), w.begin(), w.end());
    CHECK(seen.size() == plan.total_misses);
    std::sort(seen.begin(), seen.end());
    CHECK(std::unique(seen.begin(), seen.end()) == seen.end());
    std::printf("ssd_stream_test: moe_wave_plan pe128 PASS (waves=%zu, pinned=%zu, reads/exp=%.3f)\n",
                plan.cold_waves.size(), plan.pinned_residents.size(), plan.reads_per_expert());
}

void test_copyback_and_idle_preloader() {
    std::vector<uint8_t> dev(1024, 0xAB), host(1024, 0);
    VramCopybackQueue cb(8);
    cb.start([](const VramCopybackQueue::Job& j) {
        std::memcpy(j.host_dst, j.dev_src, j.bytes);
        return true;
    });
    CHECK(cb.try_enqueue({42, 3, 7, dev.data(), host.data(), dev.size()}));
    cb.drain();
    CHECK(cb.completed() == 1);
    CHECK(host[0] == 0xAB && host[1023] == 0xAB);
    cb.stop();

    IdlePreloader idle;
    std::atomic<int> steps{0};
    idle.start([&](const std::atomic<bool>& should_yield) -> bool {
        if (should_yield.load(std::memory_order_acquire)) return false;
        return steps.fetch_add(1) < 5;
    }, 10);  // 10 ms threshold for fast test
    std::this_thread::sleep_for(std::chrono::milliseconds(60));
    idle.notify_active();
    CHECK(idle.steps_done() >= 5);
    idle.stop();
    std::printf("ssd_stream_test: VramCopybackQueue + IdlePreloader PASS\n");
}

void test_router_lookahead_v2() {
    constexpr int D = 16, E = 8;
    float x_attn[D], sh[D], x_pred[D];
    for (int i = 0; i < D; ++i) { x_attn[i] = 0.1f * i; sh[i] = (i == 3) ? 5.0f : 0.0f; }
    build_lookahead_residual_input(x_attn, sh, x_pred, D, 1.0f);
    CHECK(std::fabs(x_pred[3] - 5.3f) < 1e-5f);

    std::vector<float> rw(E * D, 0.0f);
    // Expert 6 aligns strongly with dim 3 (shared expert signal!)
    rw[6 * D + 3] = 2.0f;
    rw[2 * D + 3] = 1.0f;
    auto pred = predict_router_topk_f32(11, 2, x_pred, rw.data(), nullptr, D, E, 2, false);
    CHECK(pred.layer == 11 && pred.ahead == 2);
    CHECK(pred.experts.size() == 2);
    CHECK(pred.experts[0] == 6 && pred.experts[1] == 2);
    CHECK(pred.confidences[0] > pred.confidences[1]);

    LatestLookaheadMailbox<int> mb;
    mb.submit(1);
    mb.submit(2);
    mb.submit(3);
    int v = 0;
    CHECK(mb.take(v) && v == 3);
    CHECK(!mb.take(v));
    CHECK(mb.submitted() == 3 && mb.overwritten() == 2);
    std::printf("ssd_stream_test: router_lookahead_v2 PASS\n");
}

void test_stop_cancels_queued_reads() {
    constexpr size_t kBlob = 4096;
    std::vector<uint8_t> slots(3 * kBlob);
    std::latch active_read_started(1), finish_active_read(1);
    std::array<int, 4> reads{};
    std::array<int, 4> completions{};
    std::array<bool, 4> succeeded{};
    int bindings = 0;

    TwoPriorityExpertScheduler sched;
    sched.start(1, 3, [&](int, uint64_t off, uint8_t*, size_t) {
        ++reads[off / kBlob];
        if (off == 0) {
            active_read_started.count_down();
            finish_active_read.wait();
        }
        return true;
    }, [&](const StreamExpertReq&, int& slot, uint8_t*& dst) {
        ++bindings;
        slot = 1;
        dst = slots.data() + kBlob;
        return true;
    }, [&](const StreamExpertReq& req, bool ok, bool) {
        ++completions[req.key];
        succeeded[req.key] = ok;
    });

    auto active = StreamExpertReq::make_contiguous_split(0, 0, 1, 0, slots.data(), 0, 0, kBlob, 0);
    auto bound = StreamExpertReq::make_contiguous_split(1, 0, 1, 1, slots.data() + kBlob, 0, kBlob, kBlob, 0);
    auto unbound = StreamExpertReq::make_contiguous_split(2, 0, 1, -1, nullptr, 0, 2 * kBlob, kBlob, 0);
    auto queued = StreamExpertReq::make_contiguous_split(3, 0, 1, 2, slots.data() + 2 * kBlob, 0, 3 * kBlob, kBlob, 0);
    CHECK(sched.enqueue_demand(active));
    active_read_started.wait();
    CHECK(sched.enqueue_prefetch(bound));
    CHECK(sched.enqueue_prefetch(unbound));
    CHECK(sched.enqueue_demand(queued));

    std::thread stop([&] { sched.stop(); });
    // The only worker stays busy until stop() has entered shutdown.
    while (!sched.slot_state(0)->cancelled.load(std::memory_order_acquire)) std::this_thread::yield();
    finish_active_read.count_down();
    stop.join();

    CHECK(reads[0] == 1);
    CHECK(reads[1] == 0);
    CHECK(reads[2] == 0);
    CHECK(reads[3] == 0);
    CHECK(bindings == 0);
    CHECK(completions[0] == 1 && succeeded[0]);
    CHECK(completions[1] == 1 && !succeeded[1]);
    CHECK(completions[2] == 0);
    CHECK(completions[3] == 1 && !succeeded[3]);
    for (int slot : {1, 2}) {
        for (const auto& ready : sched.slot_state(slot)->proj_ready) {
            CHECK(ready.load(std::memory_order_acquire) == kProjError);
        }
    }
    CHECK(sched.pending_demand() == 0);
    CHECK(sched.pending_prefetch() == 0);
    CHECK(sched.stats().prefetch_dropped == 2);
    std::printf("ssd_stream_test: stop cancels queued reads PASS\n");
}

}  // namespace

int main() {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    std::setvbuf(stderr, nullptr, _IONBF, 0);
    test_proj_ready_overlap_and_slot_reuse();
    test_demand_preempts_chunked_prefetch_and_drop_stale();
    test_promote_to_demand();
    test_cancelled_prefetch_keeps_demand_inflight();
    test_demand_cancels_binding_prefetch();
    test_same_slot_promotion_keeps_published_readiness();
    test_cancel_slot_waits_for_queued_demand();
    test_cancel_slot_cancels_inflight_prefetch();
    test_cancelled_prefetch_cannot_publish_into_replacement_load();
    test_cancel_slot_waits_for_binding_prefetch();
    test_cancel_slot_reports_queued_bound_prefetch();
    test_moe_wave_plan_pe128();
    test_copyback_and_idle_preloader();
    test_router_lookahead_v2();
    test_stop_cancels_queued_reads();
    std::printf("ssd_stream_test: ALL 15 SUITES PASSED\n");
    return 0;
}
