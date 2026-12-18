#pragma once

// Host-side expert-use writer. Engines supply ordered observations and own the
// bounded transport. A single consumer calls the writer.
#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstdarg>
#include <cstdio>
#include <map>
#include <string>
#include <string_view>
#include <tuple>
#include <utility>
#include <vector>

namespace strata::expert_record {

inline bool valid_request_id(std::string_view id) {
    auto alnum = [](char c) {
        return (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9');
    };
    return !id.empty() && id.size() <= 128 && alnum(id.front()) &&
           std::all_of(id.begin(), id.end(), [&](char c) { return alnum(c) || c == '_' || c == '-'; });
}

enum Phase { prompt, decode, draft, verify };
enum Lane { card, peer, mapped, staged_ram, cpu_ram, staged_ssd, cpu_ssd, unavailable, staged_direct, lane_count };
inline constexpr const char* phases[] = {"prompt", "decode", "draft", "verify"};
inline constexpr const char* lanes[] = {
    "card", "peer", "mapped", "staged_ram", "cpu_ram", "staged_ssd", "cpu_ssd", "unavailable", "staged_direct"
};
inline constexpr bool resident(int lane) { return lane <= peer; }
inline constexpr uint16_t skipped = UINT16_MAX;
inline constexpr uint16_t tail_dropped = UINT16_MAX - 1;
inline constexpr int expert_mask = 0xfff;
inline constexpr int lane_shift = 12;

struct Row {
    int slot = 0;
    int position = 0;
    int branch = -1;
    Phase phase = prompt;
    int parent = -1;
};

struct Pool {
    Pool(std::string name, std::string tier_name, std::string pool_role, size_t bytes = 0,
         std::vector<int> initial = {})
        : id(std::move(name)), tier(std::move(tier_name)), role(std::move(pool_role)),
          slot_bytes(bytes), owners(std::move(initial)) {}

    std::string id, tier, role;
    size_t slot_bytes = 0;
    std::vector<int> owners;
    std::vector<bool> active;
    std::vector<size_t> sizes;
    std::vector<int> pending;
    std::vector<uint64_t> ticks;
    bool snapshot_only = false;
    int swaps = -1, layer = -1;
};

// Effective Inkling policy state. Other adapters can omit these fields or
// emit their own engine-specific keys under settings.
struct InkPolicyState {
    bool adaptive = false, legacy = false, snapshot_pending = false;
    int round_rows = 0, rows_since = 0, snapshot_age = 0;
    uint32_t legacy_step = 0;
    std::vector<float> scores, device, previous, batch, snapshot;
};

struct StrataPolicyState {
    int swaps = 0, every = 0;
    double margin = 0, decay = 0;
    bool async = false;
};

struct Movement {
    const char* source = "";
    const char* destination = "";
    const char* reason = "";
    uint64_t bytes = 0;
    int key = -1, pool = -1, slot = -1, evicted = -1;
    int active = -1;  // 0/1 for capacity events
    int visit = -1;
    int use = -1;     // 0/1 when prefetch consumption is known
    bool pending = false;
    bool late = false;
    int storage_slot = -1;
    uint64_t observed_ns = 0;
    uint64_t submitted_ns = 0, ready_ns = 0, consumed_ns = 0;
    bool readiness_upper_bound = false;
    bool admission = false;
    uint64_t completed_ns = 0;
    bool completion_upper_bound = false, submission_lower_bound = false;
    int subblock = -1, wave = -1;
    const char* projection = nullptr;
    uint64_t file_offset = 0, requested_bytes = 0, aligned_bytes = 0, gate_up_bytes = 0;
    bool defer_ready = false;  // a later host observation supplies the ready event
    int body_count = 0;        // contiguous expert IDs in a Q36 staging copy
    uint64_t units = 0;         // optional Q36 dispatch/diagnostic count
    bool late_known = true;
};

struct Counts {
    uint64_t picks = 0, invocations = 0, committed = 0, rejected = 0;
    std::array<uint64_t, lane_count> execution{};
};

// Observed at the engine's dispatch, copy and verdict boundaries, before serialization.
struct EngineWork {
    enum Field { lookups, hits, cpu, staged, peer, tail, copies, drafts, offered, accepted, rejected, count };
    static constexpr const char* names[] = {"lookups", "hits", "cpu", "staged", "peer", "tail", "copies", "drafts",
                                            "offered", "accepted", "rejected"};
    std::array<uint64_t, count> values{};
    uint64_t& operator[](Field field) { return values[field]; }
    void add(const EngineWork& work) {
        for (size_t i = 0; i < values.size(); ++i) values[i] += work.values[i];
    }
};

// Hy4's request-boundary receipts from the forward driver, CPU pool and cache.
struct Hy4Work {
    enum Field { prompt, decode, verify, drafts, kept, rejected, cpu_pairs, cpu_skips,
                 cold_reads, cold_hits, cold_bytes, cold_errors, streamed_bytes,
                 promotes, tail, generated, prompt_bytes, prompt_copies, decode_copies,
                 verify_steps, offered, accepted, discarded, count };
    static constexpr const char* names[] = {"prompt", "decode", "verify", "drafts", "kept",
        "rejected", "cpu_pairs", "cpu_skips", "cold_reads", "cold_hits", "cold_bytes",
        "cold_errors", "streamed_bytes", "promotes", "tail", "generated", "prompt_bytes",
        "prompt_copies", "decode_copies", "verify_steps", "offered", "accepted", "discarded"};
    std::array<uint64_t, count> values{};
    uint64_t& operator[](Field field) { return values[field]; }
    void add(const Hy4Work& work) {
        for (size_t i = 0; i < values.size(); ++i) values[i] += work.values[i];
    }
};

// Q36 counts worker decisions, including its routed MTP layer. A shared
// dispatch is charged once, to the request owning its first input row.
struct OrnithWork {
    enum Field { hybrid_card, cpu, peer, peer_launches, tier_hits, tier_misses, tier_in, tier_out,
                 tier_blob, primary_swaps, peer_swaps, peer_swap_bytes, prompt_layers,
                 peer_prompt_refusals, check_rows, check_bad, offered, accepted, rejected, cpu_skips, cpu_shadow,
                 stage_card_copies, stage_ram_copies, stage_card_bytes, stage_ram_bytes, merge_bytes,
                 peer_activation_download_bytes, count };
    static constexpr const char* names[] = {
        "hybrid_card", "cpu", "peer", "peer_launches", "tier_hits", "tier_misses", "tier_in", "tier_out",
        "tier_blob", "primary_swaps", "peer_swaps", "peer_swap_bytes", "prompt_layers",
        "peer_prompt_refusals", "check_rows", "check_bad", "offered", "accepted", "rejected", "cpu_skips", "cpu_shadow",
        "stage_card_copies", "stage_ram_copies", "stage_card_bytes", "stage_ram_bytes", "merge_bytes",
        "peer_activation_download_bytes"
    };
    std::array<uint64_t, count> values{};
    uint64_t& operator[](Field field) { return values[field]; }
    void add(const OrnithWork& other) {
        for (size_t i = 0; i < values.size(); ++i) values[i] += other.values[i];
    }
    OrnithWork since(const OrnithWork& before) const {
        OrnithWork delta;
        for (size_t i = 0; i < values.size(); ++i) delta.values[i] = values[i] - before.values[i];
        return delta;
    }
};

// The same counters printed by DONE for a fresh solo text request.
struct EngineReceipt {
    int64_t prompt = 0, generated = 0;
    int64_t lookups = 0, hits = 0, offload = 0;
    int64_t prompt_copies = 0, offered = 0, accepted = 0;
};

inline bool prompt_device_copy(const Movement& move) {
    return std::string_view(move.reason).starts_with("prompt-stage") && std::string_view(move.destination) == "card";
}

inline bool dispatch_copy(const Movement& move) {
    const std::string_view reason(move.reason);
    return reason == "fill" || reason == "adaptive-fetch" || reason.starts_with("prompt-stage") ||
           reason.starts_with("verify-stage-");
}

inline uint64_t now_ns() {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
}

class Writer {
public:
    Writer(FILE* file, bool detailed, int experts, int top_k, std::vector<int> visits,
           std::vector<size_t> bytes, std::vector<Pool> pools, int verify_rows = 64, int draft_visit = -1)
        : file_(file), detailed_(detailed), experts_(experts), top_k_(top_k), verify_rows_(verify_rows), draft_visit_(draft_visit),
          visits_(std::move(visits)), bytes_(std::move(bytes)), pools_(std::move(pools)), seen_(4 * experts) {}

    void header(const char* engine, const char* model_build = "", const InkPolicyState& policy = {},
                const StrataPolicyState* strata = nullptr, int ornith_n_embd = 0) {
        hy4_ = std::string_view(engine) == "hy4";
        ornith_ = ornith_n_embd > 0;
        engine_work_ = strata != nullptr || hy4_;
        print("{\"type\":\"header\",\"format\":\"strata-expert-use\",\"version\":%d,"
              "\"mode\":\"%s\",\"engine\":\"%s\",\"clock\":\"host_monotonic_ns\","
              "\"placement\":\"observed\",\"first_seq\":1,\"model_build\":",
              (engine_work_ || ornith_) ? 3 : draft_visit_ >= 0 ? 2 : 1, detailed_ ? "detailed" : "counters", engine);
        string(model_build);
        if (hy4_) print(",\"hy4_format\":2");
        print(",\"geometry\":{\"top_k\":%d,\"experts\":[", top_k_);
        for (size_t layer = 0; layer < bytes_.size() / experts_; ++layer)
            print("%s%d", layer ? "," : "", experts_);
        print("],\"visit_layers\":[");
        for (size_t v = 0; v < visits_.size(); ++v) print("%s%d", v ? "," : "", visits_[v]);
        print("]");
        if (draft_visit_ >= 0) print(",\"draft_visit\":%d", draft_visit_);
        if (ornith_) print(",\"n_embd\":%d", ornith_n_embd);
        print("},\"tiers\":[");
        std::map<std::string, const char*> tiers{{"gpu0", "card"}};
        for (const auto& p : pools_) tiers.emplace(p.tier, p.tier == "ram" ? "ram" : "card");
        bool comma = false;
        for (const auto& t : tiers) {
            print("%s{\"id\":", comma ? "," : ""); string(t.first.c_str());
            print(",\"kind\":\"%s\"}", t.second); comma = true;
        }
        print("],\"pools\":[");
        for (size_t pi = 0; pi < pools_.size(); ++pi) {
            const Pool& p = pools_[pi];
            print("%s{\"id\":", pi ? "," : ""); string(p.id.c_str());
            print(",\"tier\":"); string(p.tier.c_str());
            print(",\"role\":"); string(p.role.c_str());
            if (p.layer >= 0) print(",\"layer\":%d", p.layer);
            if (p.swaps >= 0) print(",\"swaps\":%d", p.swaps);
            if (p.snapshot_only) print(",\"snapshot_only\":true");
            if (!p.ticks.empty()) {
                print(",\"ticks\":[");
                for (size_t i = 0; i < p.ticks.size(); ++i) print("%s%llu", i ? "," : "", ull(p.ticks[i]));
                print("]");
            }
            if (p.slot_bytes) print(",\"slot_bytes\":%zu", p.slot_bytes);
            print(",\"slots\":[");
            for (size_t i = 0; i < p.owners.size(); ++i) {
                if (i) print(",");
                const bool active = p.active.empty() || p.active[i];
                if (!p.sizes.empty()) {
                    print("{\"bytes\":%zu,\"active\":%s,\"body\":", p.sizes[i], active ? "true" : "false");
                    body(p.owners[i]); print("}");
                } else if (!p.pending.empty() && p.pending[i] >= 0) {
                    print("{\"pending\":"); body(p.pending[i]); print("}");
                } else if (!active) print("{\"active\":false}");
                else body(p.owners[i]);
            }
            print("]}");
        }
        print("],\"bodies\":[");
        for (size_t key = 0; key < bytes_.size(); ++key) {
            print("%s{\"id\":", key ? "," : ""); body(static_cast<int>(key));
            print(",\"bytes\":%zu}", bytes_[key]);
        }
        print("]");
        if (strata) {
            print(",\"settings\":{\"swaps\":%d,\"adapt_every\":%d,\"margin\":%.9g,"
                  "\"decay\":%.9g,\"adapt_async\":%s}", strata->swaps, strata->every,
                  strata->margin, strata->decay, strata->async ? "true" : "false");
        } else if (policy.adaptive || policy.legacy) {
            print(",\"settings\":{\"ink_legacy\":%s,\"round_rows\":%d,\"ink_rows_since\":%d,"
                  "\"ink_snapshot_age\":%d,\"ink_legacy_step\":%u,\"ink_snapshot_pending\":%s",
                  policy.legacy ? "true" : "false", policy.round_rows, policy.rows_since,
                  policy.snapshot_age, policy.legacy_step, policy.snapshot_pending ? "true" : "false");
            const auto scores = [&](const char* name, const std::vector<float>& values) {
                print(",\"%s\":[", name);
                bool comma = false;
                for (size_t key = 0; key < values.size(); ++key) {
                    if (values[key] == 0) continue;
                    if (comma) print(",");
                    print("["); body(static_cast<int>(key)); print(",%.9g]", double(values[key]));
                    comma = true;
                }
                print("]");
            };
            scores("scores", policy.scores);
            scores("ink_device", policy.device);
            scores("ink_previous_snapshot", policy.previous);
            scores("ink_batch", policy.batch);
            if (policy.snapshot_pending) scores("ink_snapshot", policy.snapshot);
            print("}");
        }
        print("}\n");
    }

    void begin_request(int slot, const char* id, int prompt_length, uint64_t stamp) {
        auto& req = requests_[slot];
        req = Request{};
        req.id = id;
        event("request_begin", stamp);
        print(",\"slot\":%d,\"request\":", slot); string(id);
        print(",\"prompt_length\":%d}\n", prompt_length);
    }

    // One dispatch at one physical layer/visit, with rows in the dispatch's actual order.
    void record_routes(uint64_t sequence, uint64_t stamp, int visit, int stage, int device,
                       const Row* rows, int n, const uint16_t* picks, int* picks_per_row,
                       const std::vector<int>& chunk_ends = {}, int* tail_per_row = nullptr,
                       uint64_t chunk = 0, uint64_t window = 0, bool chunk_dispatch = true, uint64_t observed = 0,
                       int cpu_subblock_rows = 0, const uint16_t* cpu_skips = nullptr,
                       const uint16_t* peer_tail_skips = nullptr,
                       const char* q36_path = nullptr, bool q36_peer_planned = false, bool q36_peer_compare = false, bool q36_cpu_reference = false) {
        const int layer = visits_[visit];
        std::fill(seen_.begin(), seen_.end(), 0);
        if (cpu_subblock_rows) seen_cpu_.resize(seen_.size());
        size_t group = 0;
        for (int r = 0; r < n; ++r) {
            if (cpu_subblock_rows && r % cpu_subblock_rows == 0)
                std::fill(seen_cpu_.begin(), seen_cpu_.end(), 0);
            if (chunk_dispatch && group < chunk_ends.size() && chunk_ends[group] == r) {
                ++group;
                std::fill(seen_.begin(), seen_.end(), 0);
            }
            const Row& row = rows[r];
            auto& req = requests_.at(row.slot);
            if (row.phase == verify) {
                if (row.branch < 0 || row.branch >= verify_rows_) { ++invalid_; continue; }
                if (!req.verify_sequence) {
                    req.verify_sequence = sequence;
                    req.verify_picks.assign(size_t(verify_rows_) * visits_.size() * top_k_, skipped);
                }
                if (req.verify_sequence != sequence) { ++invalid_; continue; }
                const size_t base = (row.branch * visits_.size() + visit) * top_k_;
                std::copy_n(picks + r * top_k_, top_k_, req.verify_picks.data() + base);
            }
            auto& counters = req.counts[row.phase];
            if (counters.empty()) counters.resize(visits_.size() * experts_);
            const int before = picks_per_row[r];
            const uint16_t unresident = cpu_skips ? cpu_skips[r] : 0;
            const uint16_t peer_tail = peer_tail_skips ? peer_tail_skips[r] : 0;
            for (int k = 0; k < top_k_; ++k) {
                const uint16_t pick = picks[r * top_k_ + k];
                const bool cpu_skip = k < 16 && ((unresident >> k) & 1);
                const bool peer_tail_skip = k < 16 && ((peer_tail >> k) & 1);
                if (cpu_skip || peer_tail_skip) {
                    if ((pick >> lane_shift) != peer || (cpu_skip && peer_tail_skip)) ++invalid_;
                    req.hy4_cpu_skips += cpu_skip;
                    req.hy4_peer_tail_skips += peer_tail_skip;
                }
                if (pick == skipped) continue;
                if (pick == tail_dropped) {
                    if (tail_per_row) ++tail_per_row[r];
                    continue;
                }
                const int expert = pick & expert_mask;
                const int lane = pick >> lane_shift;
                if (expert >= experts_ || lane >= lane_count) { ++invalid_; continue; }
                if (lane == unavailable) ++invalid_;
                ++assignments_;
                ++picks_per_row[r];
                auto& c = counters[visit * experts_ + expert];
                ++c.picks;
                ++c.execution[lane];
                const uint64_t slot_bit = uint64_t{1} << row.slot;
                auto& seen = (cpu_subblock_rows && (lane == cpu_ram || lane == cpu_ssd) ?
                              seen_cpu_ : seen_)[row.phase * experts_ + expert];
                if (!(seen & slot_bit)) ++c.invocations;
                seen |= slot_bit;
            }
            if (picks_per_row[r] == before) ++invalid_;
        }
        if (!detailed_) return;
        event("route", stamp);
        if (q36_path)
            print(",\"q36_path\":\"%s\",\"q36_peer_planned\":%s,\"q36_peer_compare\":%s,\"q36_cpu_reference\":%s",
                  q36_path, q36_peer_planned ? "true" : "false", q36_peer_compare ? "true" : "false",
                  q36_cpu_reference ? "true" : "false");
        if (observed) print(",\"observed_ns\":%llu", ull(observed));
        const bool mixed = std::any_of(rows + 1, rows + n, [&](Row row) { return row.phase != rows[0].phase; });
        print(",\"sequence\":%llu,\"chunk\":%llu", ull(sequence), ull(chunk));
        if (window) print(",\"window\":%llu", ull(window));
        if (cpu_subblock_rows) print(",\"cpu_subblock_rows\":%d", cpu_subblock_rows);
        print(",\"phase\":\"%s\",\"layer\":%d,\"visit\":%d,\"stage\":%d,\"device\":%d,\"rows\":[",
              mixed ? "mixed" : phases[rows[0].phase], layer, visit, stage, device);
        for (int r = 0; r < n; ++r) {
            print("%s[", r ? "," : "");
            bool comma = false;
            for (int k = 0; k < top_k_; ++k) {
                const auto pick = picks[r * top_k_ + k];
                if (pick == skipped || pick == tail_dropped) continue;
                print("%s%d", comma ? "," : "", pick & expert_mask);
                comma = true;
            }
            print("]");
        }
        print("]");
        if (!chunk_ends.empty()) {
            print(",\"%s\":[", chunk_dispatch ? "dispatch_ends" : "chunk_ends");
            for (size_t g = 0; g < chunk_ends.size(); ++g) print("%s%d", g ? "," : "", chunk_ends[g]);
            print("]");
        }
        print(",\"row_info\":[");
        group = 0;
        for (int r = 0; r < n; ++r) {
            if (group < chunk_ends.size() && chunk_ends[group] == r) ++group;
            const Row& row = rows[r];
            print("%s{\"slot\":%d,\"position\":%d,\"branch\":%d,\"parent\":%d,\"phase\":\"%s\",\"request\":",
                  r ? "," : "", row.slot, row.position, row.branch, row.parent, phases[row.phase]);
            string(requests_.at(row.slot).id.c_str());
            const int tail = std::count(picks + r * top_k_, picks + (r + 1) * top_k_, tail_dropped);
            print(",\"chunk\":%llu,\"tail_dropped\":%d,\"lanes\":[", ull(chunk + group), tail);
            bool comma = false;
            for (int k = 0; k < top_k_; ++k) {
                const auto pick = picks[r * top_k_ + k];
                if (pick == skipped || pick == tail_dropped) continue;
                print("%s%d", comma ? "," : "", pick >> lane_shift);
                comma = true;
            }
            print("]");
            if (cpu_skips && cpu_skips[r])
                print_hy4_skips("cpu_skips", cpu_skips[r], picks + r * top_k_);
            if (peer_tail_skips && peer_tail_skips[r])
                print_hy4_skips("peer_tail_skips", peer_tail_skips[r], picks + r * top_k_);
            print("}");
        }
        print("]}\n");
    }

    void record_direct_staging(const Row* rows, int n, int visit, const uint16_t* picks,
                               uint64_t sequence, uint64_t stamp, uint64_t submitted, uint64_t ready) {
        for (int r = 0; r < n; ++r)
            for (int k = 0; k < top_k_; ++k) {
                const auto pick = picks[r * top_k_ + k];
                if ((pick >> lane_shift) != staged_direct) continue;
                const int key = visits_[visit] * experts_ + (pick & expert_mask);
                Movement movement{"ram", "gpu0-scratch", "device-staging", bytes_[key],
                                  key, -1, -1, -1, -1, visit};
                movement.submitted_ns = submitted;
                movement.ready_ns = movement.completed_ns = ready;
                movement.submission_lower_bound = movement.readiness_upper_bound = movement.completion_upper_bound = true;
                record_movement(movement, uint64_t{1} << rows[r].slot, sequence, stamp);
            }
    }

    void record_rows(uint64_t sequence, uint64_t stamp, const Row* rows, int n,
                     const int* counts, int executed_visits, const int* tail = nullptr) {
        uint64_t assignments = 0, bypassed = 0;
        int full = 0, routed_drafts = 0;
        const int expected = executed_visits * top_k_;
        for (int r = 0; r < n; ++r) {
            auto& req = requests_.at(rows[r].slot);
            const int dropped = tail ? tail[r] : 0;
            ++req.rows[rows[r].phase];
            routed_drafts += rows[r].phase == draft;
            assignments += counts[r];
            bypassed += dropped;
            req.tail_drops += dropped;
            if (counts[r] != expected) ++req.short_rows;
            if (counts[r] + dropped != expected) ++invalid_;
            const int target_visits = draft_visit_ >= 0 ? draft_visit_ : int(visits_.size());
            if (rows[r].phase != draft && executed_visits == target_visits && counts[r] == expected) ++full;
            else ++req.partial;
        }
        event("forward", stamp);
        print(",\"sequence\":%llu,\"rows\":%d,\"visits\":%d,\"full_rows\":%d,"
              "\"assignments\":%llu,\"tail_dropped\":%llu,\"partial\":%s",
              ull(sequence), n, executed_visits, full, ull(assignments), ull(bypassed), full == n ? "false" : "true");
        if (routed_drafts) print(",\"routed_draft_rows\":%d", routed_drafts);
        print("}\n");
    }

    void record_policy_step(uint64_t sequence, uint64_t stamp, int rows, bool round) {
        if (!detailed_ || rows < 0) return;
        event("step", stamp);
        print(",\"sequence\":%llu,\"rows\":%d,\"compare\":false}\n", ull(sequence), rows);
        if (round) {
            event("round", stamp);
            print(",\"sequence\":%llu,\"mode\":\"observed\",\"compare\":false}\n", ull(sequence));
        }
    }

    void record_observed_round(uint64_t sequence, uint64_t stamp, int max_swaps) {
        if (!detailed_) return;
        event("round", stamp);
        print(",\"sequence\":%llu,\"mode\":\"observed\",\"compare\":false,\"max_swaps\":%d}\n",
              ull(sequence), max_swaps);
    }

    void record_commit(int slot, uint64_t sequence, int committed, int rejected, uint64_t stamp,
                       const int32_t* path = nullptr, int discarded = 0) {
        auto& req = requests_.at(slot);
        req.committed += committed;
        req.rejected += rejected;
        req.discarded += discarded;
        const int accepted = committed + discarded;
        const int executed = accepted + rejected;
        if (sequence != req.verify_sequence || executed > verify_rows_) {
            ++invalid_;
        } else {
            for (int r = 0; r < executed; ++r) {
                bool kept = false, cut = false;
                for (int i = 0; i < accepted; ++i) {
                    if ((path ? path[i] : i) != r) continue;
                    if (i < committed) kept = true;
                    else cut = true;
                }
                for (size_t v = 0; v < visits_.size(); ++v)
                    for (int k = 0; k < top_k_; ++k) {
                        const auto pick = req.verify_picks[(r * visits_.size() + v) * top_k_ + k];
                        if (pick == skipped || pick == tail_dropped) continue;
                        const int expert = pick & expert_mask;
                        if (expert >= experts_) { ++invalid_; continue; }
                        auto& c = req.counts[verify][v * experts_ + expert];
                        if (kept) ++c.committed;
                        else if (!cut) ++c.rejected;
                    }
            }
        }
        req.verify_sequence = 0;
        event("commit", stamp);
        print(",\"sequence\":%llu,\"slot\":%d,\"request\":", ull(sequence), slot);
        string(req.id.c_str());
        print(",\"committed_rows\":%d,\"rejected_rows\":%d,\"kept_rows\":[", committed, rejected);
        for (int i = 0; i < committed; ++i) print("%s%d", i ? "," : "", path ? path[i] : i);
        if (hy4_) {
            print("],\"accepted_path\":[");
            for (int i = 0; i < accepted; ++i) print("%s%d", i ? "," : "", path ? path[i] : i);
        }
        print("]}\n");
    }

    void record_draft(int slot, int position, int rows, uint64_t stamp) {
        requests_.at(slot).rows[draft] += rows;
        event("draft", stamp);
        print(",\"slot\":%d,\"request\":", slot); string(requests_.at(slot).id.c_str());
        print(",\"position\":%d,\"rows\":%d,\"assignments\":0}\n", position, rows);
    }

    void record_movement(const Movement& m, uint64_t participants, uint64_t sequence, uint64_t stamp) {
        // A shared movement belongs to each participating request. Card,
        // backing and cold-ring occupancy are distinct even when bytes are shared.
        const Pool* pool = m.pool >= 0 ? &pools_.at(m.pool) : nullptr;
        const bool cold = pool ? pool->role == "cold" : std::string_view(m.destination) == "cold";
        const bool ram = pool && pool->tier == "ram" && !cold;
        const bool card_pool = pool && !ram && !cold;
        const bool admission = m.admission || (pool && m.key >= 0 && m.slot >= 0);
        const bool eviction = m.evicted >= 0;
        for (auto& [slot, req] : requests_) {
            if (!(participants & (uint64_t{1} << slot))) continue;
            req.admissions += card_pool && admission;
            req.evictions += card_pool && eviction;
            req.ram_admissions += ram && admission;
            req.ram_evictions += ram && eviction;
            req.cold_admissions += cold && admission;
            req.cold_evictions += cold && eviction;
            req.useful_prefetch += m.use == 1;
            req.loans += card_pool && m.active == 0;
            req.refills += card_pool && m.active == 1;
            req.promotions += card_pool && m.key >= 0 && m.pending;
            req.movement_bytes += m.active < 0 ? m.bytes : 0;
            if (hy4_) {
                const std::string_view reason(m.reason);
                req.hy4_reads += reason == "cold-demand";
                req.hy4_hits += reason == "cold-hit";
                if (reason == "cold-demand") req.hy4_bytes += bytes_.at(m.key);
                if (reason == "hy4-decode-stage") {
                    req.hy4_streamed += m.bytes;
                    ++req.hy4_decode_copies;
                }
                if (prompt_device_copy(m)) req.hy4_prompt_bytes += m.bytes;
                req.hy4_promotes += reason == "hy4-promote-ready" ||
                    ((reason == "hy4-prefill-promote" || reason == "hy4-decode-promote") && !m.pending);
            }
            if (engine_work_) {
                req.dispatch_copies += dispatch_copy(m);
                req.prompt_device_copies += prompt_device_copy(m);
            }
        }
        if (!detailed_) return;
        event(m.active >= 0 ? "capacity" : "movement", stamp);
        print(",\"sequence\":%llu,\"requests\":[", ull(sequence));
        bool comma = false;
        for (const auto& [slot, req] : requests_) {
            if (!(participants & (uint64_t{1} << slot))) continue;
            if (comma) print(",");
            string(req.id.c_str());
            comma = true;
        }
        print("],\"request_slots\":[");
        comma = false;
        for (const auto& entry : requests_) {
            if (!(participants & (uint64_t{1} << entry.first))) continue;
            print("%s%d", comma ? "," : "", entry.first);
            comma = true;
        }
        print("],\"tier_kind\":\"%s\"", card_pool ? "card" : ram ? "ram" : cold ? "cold" : "none");
        if (m.observed_ns) print(",\"observed_ns\":%llu", ull(m.observed_ns));
        if (m.submitted_ns) print(",\"submitted_ns\":%llu,\"submission_lower_bound\":%s",
                                  ull(m.submitted_ns), m.submission_lower_bound ? "true" : "false");
        if (m.ready_ns) print(",\"ready_ns\":%llu,\"readiness_upper_bound\":%s",
                              ull(m.ready_ns), m.readiness_upper_bound ? "true" : "false");
        if (m.completed_ns) print(",\"completed_ns\":%llu,\"completion_upper_bound\":%s",
                                  ull(m.completed_ns), m.completion_upper_bound ? "true" : "false");
        if (m.consumed_ns) print(",\"consumed_ns\":%llu", ull(m.consumed_ns));
        if (m.subblock >= 0) print(",\"subblock\":%d,\"wave\":%d", m.subblock, m.wave);
        if (m.projection) print(",\"projection\":\"%s\",\"file_offset\":%llu,\"requested_bytes\":%llu",
                                m.projection, ull(m.file_offset), ull(m.requested_bytes));
        if (m.aligned_bytes) print(",\"aligned_bytes\":%llu,\"gate_up_bytes\":%llu",
                                   ull(m.aligned_bytes), ull(m.gate_up_bytes));
        if (m.visit >= 0) print(",\"visit\":%d", m.visit);
        if (m.active >= 0) {
            print(",\"pool\":"); string(pools_[m.pool].id.c_str());
            print(",\"slots\":[%d],\"active\":%s,\"reason\":\"%s\"", m.slot, m.active ? "true" : "false", m.reason);
            if (m.evicted >= 0) { print(",\"evicted\":"); body(m.evicted); }
            print("}\n");
            return;
        }
        print(",\"source\":\"%s\",\"destination\":\"%s\",\"reason\":\"%s\",\"bytes\":%llu",
              m.source, m.destination, m.reason, ull(m.bytes));
        if (m.key >= 0) { print(",\"body\":"); body(m.key); }
        if (m.evicted >= 0) { print(",\"evicted\":"); body(m.evicted); }
        if (m.body_count) print(",\"body_count\":%d", m.body_count);
        if (m.units) print(",\"units\":%llu", ull(m.units));
        if (m.use >= 0) {
            print(",\"unused\":%s", m.use ? "false" : "true");
            if (m.late_known) print(",\"late\":%s", m.late ? "true" : "false");
        }
        if (m.use < 0 && m.projection) print(",\"late\":%s", m.late ? "true" : "false");
        if (m.storage_slot >= 0) print(",\"storage_slot\":%d", m.storage_slot);
        if (admission) print(",\"admission\":true");
        if (m.pool >= 0) {
            print(",\"pool\":"); string(pools_[m.pool].id.c_str());
            print(",\"slot\":%d,\"%s\":", m.slot, m.pending ? "pending" : "install"); body(m.key);
        }
        print("}\n");
        if (m.pending && !m.defer_ready) record_ready(m.pool, m.slot, stamp, (engine_work_ || ornith_) ? m.ready_ns : 0);
    }

    void record_ready(int pool, int slot, uint64_t stamp, uint64_t observed = 0) {
        if (!detailed_) return;
        event("ready", stamp);
        print(",\"pool\":"); string(pools_.at(pool).id.c_str());
        if (observed) print(",\"ready_ns\":%llu,\"completed_ns\":%llu,"
                            "\"readiness_upper_bound\":true,\"completion_upper_bound\":true",
                            ull(observed), ull(observed));
        print(",\"slot\":%d}\n", slot);
    }

    void record_engine_work(int slot, const EngineWork& work) {
        auto it = requests_.find(slot);
        if (it == requests_.end()) { ++invalid_; return; }
        it->second.work.add(work);
    }

    void record_hy4_work(int slot, const Hy4Work& work) {
        requests_.at(slot).hy4 = work;
    }

    void record_engine_receipt(int slot, EngineReceipt receipt) {
        auto it = requests_.find(slot);
        if (it == requests_.end() || it->second.has_receipt) { ++invalid_; return; }
        it->second.receipt = receipt;
        it->second.has_receipt = true;
    }

    void record_ornith_prompt(int slot, int n) { requests_.at(slot).ornith_prompt = n; }

    void record_ornith_work(int slot, const OrnithWork& native, const OrnithWork& evidence) {
        requests_.at(slot).ornith_native.add(native);
        requests_.at(slot).ornith_evidence.add(evidence);
    }

    void flush_request(int slot, uint64_t stamp) {
        const auto it = requests_.find(slot);
        if (it == requests_.end()) return;
        const Request& req = it->second;
        if (req.verify_sequence) ++invalid_;
        event("request_end", stamp);
        print(",\"slot\":%d,\"request\":", slot); string(req.id.c_str());
        print(",\"rows\":[%llu,%llu,%llu,%llu],\"partial_rows\":%llu,\"short_rows\":%llu,"
              "\"committed_rows\":%llu,\"rejected_rows\":%llu,\"admissions\":%llu,\"evictions\":%llu,"
              "\"useful_prefetches\":%llu,\"loans\":%llu,\"refills\":%llu,\"promotions\":%llu,"
              "\"movement_bytes\":%llu,\"tail_dropped\":%llu,\"ram_admissions\":%llu,\"ram_evictions\":%llu,"
              "\"cold_admissions\":%llu,\"cold_evictions\":%llu,\"counters\":[",
              ull(req.rows[prompt]), ull(req.rows[decode]), ull(req.rows[draft]), ull(req.rows[verify]),
              ull(req.partial), ull(req.short_rows), ull(req.committed), ull(req.rejected),
              ull(req.admissions), ull(req.evictions), ull(req.useful_prefetch), ull(req.loans), ull(req.refills),
              ull(req.promotions), ull(req.movement_bytes), ull(req.tail_drops), ull(req.ram_admissions),
              ull(req.ram_evictions), ull(req.cold_admissions), ull(req.cold_evictions));
        bool comma = false;
        for (int phase = prompt; phase <= verify; ++phase) {
            const auto& counters = req.counts[phase];
            for (size_t i = 0; i < counters.size(); ++i) {
                const auto& c = counters[i];
                if (!c.picks) continue;
                const int expert = i % experts_, visit = i / experts_;
                uint64_t hits = 0;
                for (int lane = 0; lane < lane_count; ++lane)
                    if (resident(lane)) hits += c.execution[lane];
                const uint64_t miss = c.picks - hits, bytes = bytes_[visits_[visit] * experts_ + expert];
                print("%s[\"%s\",%d,%d,%d,%llu,%llu,%llu,%llu,%llu,%llu,[", comma ? "," : "",
                      phases[phase], visits_[visit], visit, expert, ull(c.picks), ull(c.invocations),
                      ull(hits), ull(miss), ull(hits * bytes), ull(miss * bytes));
                for (int lane = 0; lane < lane_count; ++lane)
                    print("%s%llu", lane ? "," : "", ull(c.execution[lane]));
                print("],%llu,%llu]", ull(c.committed), ull(c.rejected));
                comma = true;
            }
        }
        print("]");
        if (engine_work_) {
            print(",\"dispatch_copies\":%llu,\"prompt_device_copies\":%llu",
                  ull(req.dispatch_copies), ull(req.prompt_device_copies));
            print_work(req.work);
            if (req.has_receipt) {
                const auto& r = req.receipt;
                print(",\"engine_report\":{\"prompt\":%lld,\"generated\":%lld,\"lookups\":%lld,\"hits\":%lld,"
                      "\"offload\":%lld,\"prompt_copies\":%lld,\"offered\":%lld,\"accepted\":%lld}",
                      (long long) r.prompt, (long long) r.generated, (long long) r.lookups, (long long) r.hits,
                      (long long) r.offload, (long long) r.prompt_copies, (long long) r.offered, (long long) r.accepted);
            }
            work_total_.add(req.work);
            if (hy4_) {
                print(",\"discarded_rows\":%llu", ull(req.discarded));
                print_hy4_work(req.hy4);
                print(",\"hy4_dispatch\":{\"cold_reads\":%llu,\"cold_hits\":%llu,"
                      "\"cold_bytes\":%llu,\"streamed_bytes\":%llu,\"promotes\":%llu,"
                      "\"prompt_bytes\":%llu,\"decode_copies\":%llu,"
                      "\"cpu_skips\":%llu,\"peer_tail_skips\":%llu}",
                      ull(req.hy4_reads), ull(req.hy4_hits), ull(req.hy4_bytes),
                      ull(req.hy4_streamed), ull(req.hy4_promotes),
                      ull(req.hy4_prompt_bytes), ull(req.hy4_decode_copies),
                      ull(req.hy4_cpu_skips), ull(req.hy4_peer_tail_skips));
                hy4_total_.add(req.hy4);
            }
        }
        if (ornith_) {
            print(",\"ornith_prompt_rows\":%d", req.ornith_prompt);
            print_ornith("ornith_work", req.ornith_native);
            print_ornith("ornith_evidence", req.ornith_evidence);
        }
        print("}\n");
        requests_.erase(it);
        std::fflush(file_);
    }

    void invalidate() { ++invalid_; }

    void end(uint64_t dropped, const OrnithWork& ornith_native = {}) {
        while (!requests_.empty()) flush_request(requests_.begin()->first, now_ns());
        print("{\"type\":\"end\",\"complete\":%s,\"events\":%llu,\"assignments\":%llu,"
              "\"dropped_records\":%llu,\"invalid_rows\":%llu",
              dropped || invalid_ || failed_ ? "false" : "true", ull(events_), ull(assignments_),
              ull(dropped + failed_), ull(invalid_));
        if (engine_work_) print_work(work_total_);
        if (hy4_) print_hy4_work(hy4_total_);
        if (ornith_) print_ornith("ornith_work", ornith_native);
        print("}\n");
        std::fflush(file_);
        if (std::ferror(file_)) std::fprintf(stderr, "[expert-use] write failed\n");
    }

private:
    bool engine_work_ = false, ornith_ = false;
    void print_ornith(const char* key, const OrnithWork& work) {
        print(",\"%s\":{", key);
        for (size_t i = 0; i < work.values.size(); ++i)
            print("%s\"%s\":%llu", i ? "," : "", OrnithWork::names[i], ull(work.values[i]));
        print("}");
    }
    EngineWork work_total_;
    bool hy4_ = false;
    Hy4Work hy4_total_;

    void print_hy4_skips(const char* field, uint16_t mask, const uint16_t* picks) {
        print(",\"%s\":[", field);
        bool comma = false;
        for (int k = 0; k < std::min(top_k_, 16); ++k) {
            if (!((mask >> k) & 1)) continue;
            print("%s%d", comma ? "," : "", picks[k] & expert_mask);
            comma = true;
        }
        print("]");
    }

    void print_hy4_work(const Hy4Work& work) {
        print(",\"hy4_work\":{");
        for (size_t i = 0; i < work.values.size(); ++i)
            print("%s\"%s\":%llu", i ? "," : "", Hy4Work::names[i], ull(work.values[i]));
        print("}");
    }

    void print_work(const EngineWork& work) {
        print(",\"engine_work\":{");
        for (size_t i = 0; i < work.values.size(); ++i)
            print("%s\"%s\":%llu", i ? "," : "", EngineWork::names[i], ull(work.values[i]));
        print("}");
    }

    struct Request {
        std::string id;
        EngineWork work;
        Hy4Work hy4;
        OrnithWork ornith_native, ornith_evidence;
        int ornith_prompt = -1;
        EngineReceipt receipt;
        bool has_receipt = false;
        uint64_t dispatch_copies = 0, prompt_device_copies = 0;
        uint64_t hy4_reads = 0, hy4_hits = 0, hy4_bytes = 0, hy4_streamed = 0, hy4_promotes = 0;
        uint64_t hy4_prompt_bytes = 0, hy4_decode_copies = 0, discarded = 0;
        uint64_t hy4_cpu_skips = 0, hy4_peer_tail_skips = 0;
        std::array<std::vector<Counts>, 4> counts;
        std::vector<uint16_t> verify_picks;
        uint64_t verify_sequence = 0;
        uint64_t rows[4]{};
        uint64_t partial = 0, short_rows = 0, tail_drops = 0, committed = 0, rejected = 0;
        uint64_t admissions = 0, evictions = 0, useful_prefetch = 0, loans = 0, refills = 0;
        uint64_t ram_admissions = 0, ram_evictions = 0, cold_admissions = 0, cold_evictions = 0;
        uint64_t promotions = 0, movement_bytes = 0;
    };

    static unsigned long long ull(uint64_t n) { return static_cast<unsigned long long>(n); }
#if defined(__GNUC__)
    __attribute__((format(printf, 2, 3)))
#endif
    void print(const char* format, ...) {
        va_list args;
        va_start(args, format);
        if (std::vfprintf(file_, format, args) < 0) failed_ = 1;
        va_end(args);
    }
    void string(const char* s) {
        print("\"");
        for (const unsigned char* p = reinterpret_cast<const unsigned char*>(s); *p; ++p) {
            if (*p == '"' || *p == '\\') print("\\%c", *p);
            else if (*p < 32 || *p >= 127) print("\\u%04x", unsigned(*p));
            else print("%c", *p);
        }
        print("\"");
    }
    void body(int key) {
        if (key < 0) print("null");
        else print("[%d,%d]", key / experts_, key % experts_);
    }
    void event(const char* kind, uint64_t stamp) {
        print("{\"type\":\"%s\",\"seq\":%llu,\"timestamp_ns\":%llu", kind, ull(++events_), ull(stamp));
    }

    FILE* file_;
    bool detailed_;
    int experts_, top_k_, verify_rows_, draft_visit_;
    std::vector<int> visits_;
    std::vector<size_t> bytes_;
    std::vector<Pool> pools_;
    std::map<int, Request> requests_;
    std::vector<uint64_t> seen_, seen_cpu_;
    uint64_t events_ = 0, assignments_ = 0, invalid_ = 0, failed_ = 0;
};

}  // namespace strata::expert_record
