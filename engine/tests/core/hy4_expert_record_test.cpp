#undef NDEBUG
#include "hy4_cpu_experts.h"
#include "hy4_expert_trace.h"

#include <cassert>
#include <future>

using namespace hy4;
constexpr int L = ExpertTrace::layers, E = ExpertTrace::experts, K = ExpertTrace::picks;

void check_lanes() {
    assert(!trace_unsupported_mode(0, false, false));
    assert(trace_unsupported_mode(2, false, false));
    assert(trace_unsupported_mode(0, true, false));
    assert(trace_unsupported_mode(0, false, true));
    assert(trace_unsupported_mode(0, true, true));
    struct Case { int tier; bool pad, staged, cpu, tail; uint8_t want; bool bad = false; };
    const Case cases[] = {
        {0, false, false, true, true, er::card},
        {1, false, false, false, false, er::mapped},
        {2, false, false, false, false, er::card},  // adaptive residency
        {0, false, true, false, false, er::card, true},
        {4, true, false, true, true, er::peer},
        {4, true, true, false, false, er::peer, true},
        {2, true, true, true, true, er::staged_ram},
        {2, true, false, true, true, tail_lane},
        {2, true, false, true, false, er::cpu_ram},
        {3, true, false, true, false, er::cpu_ssd},
        {3, true, false, false, false, er::unavailable},
    };
    for (const auto& c : cases) {
        const auto lane = resolve_trace_lane(c.tier, c.pad, c.staged, c.cpu, c.tail);
        assert(lane.lane == c.want && lane.bad == c.bad);
    }
}

int main(int argc, char** argv) {
    if (argc != 5) return 2;
    check_lanes();
    const std::string mode = argv[3], fault = argv[4];
    const bool burst = fault == "movement-burst";
    constexpr int reclaim_slots = 340, ready_slots = 32;
    CpuExperts cpu;
    std::vector<std::vector<bool>> ram(1, std::vector<bool>(E, false)), cold = ram;
    for (int e = 0; e < 3; ++e) cold[0][e] = true;
    std::string err;
    if (!cpu.init(argv[2], 2, &ram, err) || !cpu.set_cold_experts(cold, err)) {
        std::fprintf(stderr, "%s\n", err.c_str());
        return 2;
    }
    std::vector<uint32_t> body_sizes;
    assert(CpuExperts::read_body_bytes(argv[2], body_sizes, err));

    std::vector<size_t> sizes(L * E, body_sizes[0]);
    std::vector<er::Pool> pools;
    pools.emplace_back("hy4-adaptive", "gpu0", "adaptive", body_sizes[0],
                       std::vector<int>(burst ? reclaim_slots : 1, -1));
    pools.emplace_back("hy4-cold", "ram", "cold", cpu.cold_slot_bytes(),
                       std::vector<int>(cpu.cold_slots(), -1));
    pools.emplace_back("hy4-local", "gpu0", "static");
    pools.emplace_back("hy4-ram", "ram", "backing");
    pools.emplace_back("hy4-mapped", "ram", "backing");
    pools.emplace_back("hy4-peer1", "gpu1", "peer");
    for (int i = 3; i < L * E; ++i) {
        const int pool = i == 19 || i == 24 || i == 25 ? 3 : i == 20 ? 4 : i == 21 ? 5 : 2;
        pools[pool].owners.push_back(i);
    }

    FILE* file = std::fopen(argv[1], "wb");
    assert(file);
    ExpertTrace trace(file, mode == "detailed", 0, std::move(sizes), std::move(pools));
    constexpr int n = 513;
    std::array<std::vector<int32_t>, 8> ids;
    size_t i = 0;
    for (auto& p : trace.buffers.storage()) {
        auto& payload = ids[i++];
        payload.resize(L * n * K);
        p.ids = payload.data();
    }
    trace.start("hy4-host-fixture");
    trace.begin("hy4-fixture", n);
    er::Hy4Work receipt{};

    auto forward = [&](int pos, int rows, er::Phase phase, const int8_t* parents, const uint8_t* depths) {
        trace.begin_forward(pos, rows, phase, parents, depths);
        assert(trace.current);
        auto& p = *trace.current;
        receipt[phase == er::prompt ? er::Hy4Work::prompt :
                phase == er::verify ? er::Hy4Work::verify : er::Hy4Work::decode] += rows;
        for (int l = 0; l < L; ++l) {
            auto& v = p.visits[l];
            v.stamp = er::now_ns();
            v.lanes.fill(er::card);
            for (int r = 0; r < rows; ++r)
                for (int k = 0; k < K; ++k)
                    p.ids[(l * rows + r) * K + k] = 3 + k;
        }
    };
    forward(0, n, er::prompt, nullptr, nullptr);
    auto& p = *trace.current;
    p.ids[0] = 0;
    p.ids[1] = 1;
    p.ids[2] = 2;
    p.ids[3] = 21;
    p.ids[4] = 24;
    p.ids[5] = 25;
    p.ids[(n - 1) * K] = 2;
    p.ids[n * K - 1] = 21;
    for (int e = 0; e < 3; ++e) p.visits[0].lanes[e] = er::cpu_ssd;
    p.visits[0].lanes[21] = er::peer;
    p.visits[0].lanes[24] = p.visits[0].lanes[25] = er::staged_ram;
    std::vector<uint8_t> use(n * K, 0);
    use[0] = use[1] = use[2] = use[3] = use[(n - 1) * K] = use[n * K - 1] = 1;
    std::vector<float> z(n * CpuExperts::kDim, 0.125f), out(z.size()), weights(n * K, 1.0f / K);
    cpu.record_cold(&p.cold);
    cpu.submit(0, n, z.data(), p.ids, weights.data(), use.data(), out.data(), false, p.cpu_skips.data());
    cpu.wait();
    cpu.record_cold(nullptr);

    const auto stats = cpu.stats();
    assert(stats.pairs == 4 && stats.cold_reads == 3 && stats.cold_hits == 1 && stats.cold_errors == 0);
    assert(stats.skipped_unresident == 2 && p.cpu_skips[0] == (1u << 3) && p.cpu_skips[n - 1] == (1u << 15));
    assert(p.cold.uses.size() == 4 && p.cold.uses[2].wave == 3 && p.cold.uses[3].subblock == 512);
    receipt[er::Hy4Work::cpu_pairs] = stats.pairs;
    receipt[er::Hy4Work::cpu_skips] = stats.skipped_unresident;
    receipt[er::Hy4Work::cold_reads] = stats.cold_reads;
    receipt[er::Hy4Work::cold_hits] = stats.cold_hits;
    receipt[er::Hy4Work::cold_bytes] = stats.cold_bytes;
    if (fault == "duplicate") p.ids[11] = p.ids[10];
    if (fault == "missing-visit") p.visits[40].stamp = 0;
    if (fault == "bad-fence") {
        p.fenced = true;
        p.fence = [] { return false; };
    }
    std::promise<void> release;
    if (fault == "ring-full" || burst) {
        p.fenced = true;
        p.fence = [gate = release.get_future().share()] { gate.wait(); return true; };
    }
    for (int e : {24, 25}) {
        er::Movement copy{"pinned-bounce", "card",
                          e == 24 ? "prompt-stage-hy4-gather" : "prompt-stage-hy4-full", body_sizes[0], e};
        copy.visit = 0;
        copy.observed_ns = er::now_ns();
        trace.move(copy);
    }
    receipt[er::Hy4Work::prompt_copies] = 2;
    receipt[er::Hy4Work::prompt_bytes] = 2 * body_sizes[0];
    if (fault == "skip-on-card") p.cpu_skips[0] |= 1u << 6;
    if (fault == "wave-not-ready") {
        p.cold.observe_gate(true, true);
        assert(p.cold.drops == 0);
        p.cold.observe_gate(false, true);
        p.cold.observe_gate(true, false);
        assert(p.cold.drops == 2);
    }
    trace.end_forward(fault != "failed-forward");
    if (fault == "ring-full") {
        for (int i = 0; i < 32; ++i) trace.move(er::Movement{"ram", "card", "fixture", 0});
        release.set_value();
        trace.end(receipt);
        trace.stop();
        return 0;
    }
    if (burst) {
        {
            ExpertTrace::MovementBatch reclaim(&trace);
            {
                ExpertTrace::MovementBatch flush(&trace);
                for (int s = 0; s < ready_slots; ++s) {
                    const int key = E + 32 + s;
                    er::Movement promotion{"scratch", "card", "hy4-decode-promote", body_sizes[0], key};
                    promotion.pool = ExpertTrace::adaptive_pool;
                    promotion.slot = s;
                    promotion.pending = promotion.defer_ready = true;
                    promotion.observed_ns = er::now_ns();
                    trace.move(promotion);
                    er::Movement ready{"card", "card", "hy4-promote-ready", 0, key};
                    ready.storage_slot = s;
                    ready.observed_ns = er::now_ns();
                    trace.move(ready);
                }
            }
            for (int s = 0; s < reclaim_slots; ++s) {
                er::Movement move{"card", "capacity", "hy4-reclaim", 0};
                move.pool = ExpertTrace::adaptive_pool;
                move.slot = s;
                move.active = 0;
                move.evicted = s < ready_slots ? E + 32 + s : -1;
                move.observed_ns = er::now_ns();
                trace.move(move);
            }
        }
        receipt[er::Hy4Work::promotes] = ready_slots;
        release.set_value();
        trace.end(receipt);
        trace.stop();
        return 0;
    }

    forward(n, 1, er::decode, nullptr, nullptr);
    trace.current->ids[0] = 19;
    trace.current->ids[1] = 20;
    trace.current->ids[2] = 21;
    trace.current->visits[0].lanes[19] = er::staged_ram;
    trace.current->visits[0].lanes[20] = er::mapped;
    trace.current->visits[0].lanes[21] = er::peer;
    const uint64_t stamp = er::now_ns();
    er::Movement copy{"ram", "card", "hy4-decode-stage", body_sizes[0], 19};
    copy.visit = 0;
    copy.observed_ns = stamp;
    trace.move(copy);
    receipt[er::Hy4Work::streamed_bytes] = copy.bytes;
    receipt[er::Hy4Work::decode_copies] = 1;
    er::Movement promotion{"scratch", "card", "hy4-decode-promote", body_sizes[0], 19};
    promotion.pool = ExpertTrace::adaptive_pool;
    promotion.slot = 0;
    promotion.observed_ns = er::now_ns();
    promotion.pending = promotion.defer_ready = true;
    trace.move(promotion);
    trace.end_forward(true);

    er::Movement ready{"card", "card", "hy4-promote-ready", 0, 19};
    ready.storage_slot = 0;
    ready.observed_ns = er::now_ns();
    trace.move(ready);
    ++receipt[er::Hy4Work::promotes];
    trace.draft(n + 2, 3);
    receipt[er::Hy4Work::drafts] = 3;
    const int8_t parents[] = {-1, 0, 0, 2};
    const uint8_t depths[] = {0, 1, 1, 2};
    forward(n + 1, 4, er::verify, parents, depths);
    trace.current->ids[0] = 19;
    trace.current->ids[2 * K] = 22;
    trace.current->ids[2 * K + 14] = 23;
    trace.current->ids[2 * K + 15] = 21;
    trace.current->ids[3 * K] = 26;
    trace.current->visits[0].lanes[23] = tail_lane;
    trace.current->visits[0].lanes[21] = er::peer;
    trace.current->peer_tail_skips[2] = 1u << 15;
    receipt[er::Hy4Work::tail] = 2;  // A dropped route plus a peer pick excluded only from the CPU mask.
    trace.end_forward(true);
    if (fault == "double-verify") {
        trace.begin_forward(n + 1, 4, er::verify, parents, depths);
        if (trace.current) {
            // End the wrong forward with no packet error to test the pairing
            // guard in isolation. Copy a complete, already prepared payload
            // by constructing the same all-card visit geometry.
            for (int l = 0; l < L; ++l) {
                trace.current->visits[l].stamp = er::now_ns();
                trace.current->visits[l].lanes.fill(er::card);
            }
            for (int i = 0; i < L * 4 * K; ++i) trace.current->ids[i] = 3 + i % K;
            trace.end_forward(true);
        }
    }
    const int32_t accepted_path[] = {0, 2, 3};
    trace.finish_verify(accepted_path, 2, 3, fault == "wrong-verify-size" ? 3 : 4);
    receipt[er::Hy4Work::kept] = 2;
    receipt[er::Hy4Work::rejected] = 1;
    receipt[er::Hy4Work::discarded] = 1;
    receipt[er::Hy4Work::accepted] = 2;
    receipt[er::Hy4Work::offered] = 3;
    receipt[er::Hy4Work::verify_steps] = 1;
    receipt[er::Hy4Work::generated] = 4;
    if (fault == "drop") trace.drop();
    if (fault != "aborted-request") trace.end(receipt);
    trace.stop();
    return 0;
}
