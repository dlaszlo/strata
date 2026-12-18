#pragma once

#include "hy4_expert_record.h"

#include <strata/core/expert_record.hpp>
#include <strata/core/expert_record_ring.hpp>

#include <functional>
#include <thread>

namespace hy4 {
namespace er = strata::expert_record;

constexpr uint8_t tail_lane = 255;

// Each changes the ownership or executor of a route outside the trace hooks.
// Check the resolved modes, since a requested accelerator can fall back.
inline const char* trace_unsupported_mode(int span_max, bool decode_cold_gpu, bool elastic) {
    if (span_max >= 2) return "HY4_LAYER_SPAN";
    if (decode_cold_gpu) return "STRATA_HY4_DEC_COLD_GPU";
    if (elastic) return "STRATA_CPUEXP_COLD_FLOOR_MB";
    return nullptr;
}

struct TraceLane {
    uint8_t lane;
    bool bad;
};

inline TraceLane resolve_trace_lane(int tier, bool pad, bool staged, bool cpu, bool tail) {
    if (!pad) return {tier == 1 ? er::mapped : er::card, staged};
    if (tier == 4) return {er::peer, staged};
    if (staged) return {er::staged_ram, false};
    if (tail) return {tail_lane, false};
    if (cpu) return {tier == 3 ? er::cpu_ssd : er::cpu_ram, false};
    return {er::unavailable, false};
}

class ExpertTrace {
public:
    static constexpr int layers = 41, experts = 512, picks = 16, verify_max = 8;
    static constexpr int adaptive_pool = 0, cold_pool = 1;

    struct Visit {
        std::array<uint8_t, experts> lanes, staged;
        uint64_t stamp = 0;
    };

    struct Packet {
        enum Kind { begin, forward, commit, draft, movement, end } kind{};
        int32_t* ids = nullptr;  // pinned payload owned by this ring slot
        std::function<bool()> fence;
        uint64_t sequence = 0;
        int n = 0, position = 0, kept = 0, accepted = 0;
        bool fenced = false, bad = false, request = false;
        std::string id;
        std::vector<er::Row> rows;
        std::array<Visit, layers> visits;
        std::vector<uint16_t> cpu_skips, peer_tail_skips;  // [visit][row], bits in router pick order
        std::array<int32_t, verify_max> path{};
        std::vector<er::Movement> moves;
        ColdTrace cold;
        er::Hy4Work receipt;
    };

    using Buffers = er::Ring<Packet, 8>;
    Buffers buffers;
    Packet* current = nullptr;

    // Nested cache operations share the outer packet. Open it lazily, so
    // polling with no completed movements does not touch the ring.
    class MovementBatch {
    public:
        explicit MovementBatch(ExpertTrace* trace) : trace_(trace) {
            if (trace_) ++trace_->movement_depth_;
        }
        ~MovementBatch() {
            if (!trace_ || --trace_->movement_depth_ || !trace_->movement_) return;
            trace_->movement_ = nullptr;
            trace_->buffers.publish();
        }
        MovementBatch(const MovementBatch&) = delete;
        MovementBatch& operator=(const MovementBatch&) = delete;

    private:
        ExpertTrace* trace_;
    };

    ExpertTrace(FILE* file, bool detailed, int device, std::vector<size_t> bytes,
                std::vector<er::Pool> pools)
        : file_(file), device_(device), bytes_(bytes),
          writer_(file, detailed, experts, picks, visits(), std::move(bytes), std::move(pools), verify_max) {}

    void start(const char* model) {
        writer_.header("hy4", model);
        drain_ = std::thread([this] { drain(); });
    }

    void stop() {
        if (!drain_.joinable()) return;
        if (active_) drop();
        buffers.stop();
        drain_.join();
    }

    ~ExpertTrace() { stop(); }
    void drop() { ++drops_; }

    void begin(const char* id, int prompt) {
        if (active_) drop();
        active_ = true;
        if (auto* p = reserve(Packet::begin)) {
            p->id = id;
            p->n = prompt;
            buffers.publish();
        }
    }

    void begin_forward(int position, int n, er::Phase phase, const int8_t* parents,
                       const uint8_t* depths) {
        if (!active_) { drop(); return; }
        if (pending_ && phase == er::verify) drop();
        ++sequence_;
        current = reserve(Packet::forward);
        if (!current) return;
        auto& p = *current;
        p.n = n;
        p.rows.resize(n);
        p.cpu_skips.assign(size_t(layers) * n, 0);
        p.peer_tail_skips.assign(size_t(layers) * n, 0);
        p.cold.uses.clear();
        p.cold.drops = 0;
        p.cold.limit = size_t(layers) * experts * ((n + 511) / 512);
        for (auto& visit : p.visits) {
            visit.stamp = 0;
            visit.staged.fill(0);
        }
        for (int i = 0; i < n; ++i)
            p.rows[i] = {0, position + (depths ? depths[i] : i), phase == er::verify ? i : -1,
                         phase, parents ? parents[i] : -1};
        if (phase == er::verify) { pending_ = n; verify_sequence_ = sequence_; }
    }

    void end_forward(bool ok) {
        if (!current) return;
        current->bad |= !ok;
        current = nullptr;
        buffers.publish();
    }

    void finish_verify(const int32_t* path, int kept, int accepted, int executed) {
        if (pending_ != executed || kept < 1 || kept > accepted || accepted > executed ||
            executed > verify_max) { drop(); return; }
        pending_ = 0;
        if (auto* p = reserve(Packet::commit)) {
            p->sequence = verify_sequence_;
            p->n = executed;
            p->kept = kept;
            p->accepted = accepted;
            std::copy_n(path, accepted, p->path.begin());
            buffers.publish();
        }
    }

    void draft(int position, int n) {
        if (n <= 0) return;
        if (auto* p = reserve(Packet::draft)) {
            p->position = position;
            p->n = n;
            buffers.publish();
        }
    }

    void move(er::Movement m) {
        auto* p = current;
        if (!p) {
            if (!movement_) {
                movement_ = reserve(Packet::movement);
                if (!movement_) return;
                movement_->sequence = 0;
            }
            p = movement_;
        }
        if (p->moves.size() == max_moves) drop();
        else p->moves.push_back(m);
        if (!current && !movement_depth_) {
            movement_ = nullptr;
            buffers.publish();
        }
    }

    void end(const er::Hy4Work& work) {
        if (pending_) drop();
        if (auto* p = reserve(Packet::end)) {
            p->receipt = work;
            buffers.publish();
        }
        active_ = false;
    }

private:
    static constexpr size_t max_moves = 2 * layers * experts;
    FILE* file_;
    const int device_;
    const std::vector<size_t> bytes_;
    er::Writer writer_;
    std::thread drain_;
    uint64_t sequence_ = 0, verify_sequence_ = 0, drops_ = 0, rejected_packets_ = 0;
    int pending_ = 0;
    int movement_depth_ = 0;
    Packet* movement_ = nullptr;
    bool active_ = false;
    er::EngineWork work_{};

    static std::vector<int> visits() {
        std::vector<int> result(layers);
        for (int i = 0; i < layers; ++i) result[i] = i;
        return result;
    }

    Packet* reserve(Packet::Kind kind) {
        if (drops_) { drop(); return nullptr; }
        Packet* p = buffers.reserve(false);
        if (!p) { drop(); return nullptr; }
        p->kind = kind;
        p->sequence = sequence_;
        p->fenced = p->bad = false;
        p->request = active_;
        p->moves.clear();
        return p;
    }

    void cold_use(const ColdUse& u, uint64_t sequence, uint64_t stamp) {
        er::Movement m{"ssd", "cold", u.hit ? "cold-hit" : "cold-demand", 0, u.key};
        m.visit = u.key / experts;
        m.storage_slot = u.slot;
        m.subblock = u.subblock;
        m.wave = u.wave;
        m.aligned_bytes = u.aligned_bytes;
        m.gate_up_bytes = u.gate_up_bytes;
        m.observed_ns = u.hit ? u.gate_use : u.queued;
        m.consumed_ns = u.gate_use;
        if (!u.hit) {
            m.pool = cold_pool;
            m.slot = u.slot;
            m.evicted = u.evicted;
        }
        writer_.record_movement(m, 1, sequence, stamp);
        for (int i = 0; i < u.count; ++i) {
            const auto& read = u.reads[i];
            m.pool = m.slot = m.evicted = -1;
            m.reason = u.prefetch ? "cold-prefetch-read" : "cold-demand-read";
            m.projection = u.gate_up_bytes == u.aligned_bytes ? "body" : i == 0 ? "gate+up" : "down";
            m.file_offset = read.offset;
            m.bytes = read.bytes;
            m.requested_bytes = read.requested;
            m.observed_ns = m.submitted_ns = read.submitted;
            m.completed_ns = read.completed;
            m.consumed_ns = m.ready_ns = i == 0 ? u.gate_use : u.down_use;
            m.readiness_upper_bound = true;
            m.late = i == 0 ? u.gate_late : u.down_late;
            writer_.record_movement(m, 1, sequence, stamp);
        }
    }

    bool emit_forward(const Packet& p, uint64_t stamp) {
        if (p.bad || p.cold.drops) return false;
        const int n = p.n;
        const size_t stride = size_t(n) * picks;
        std::vector<uint16_t> encoded(stride * layers);
        std::vector<int> counts(n), tail(n);
        std::vector<uint8_t> cold_lanes(size_t(layers) * experts * ((n + 511) / 512), er::unavailable);
        for (const auto& u : p.cold.uses) {
            if (u.key < 0 || u.key >= layers * experts || u.slot < 0 || u.subblock < 0 || u.subblock >= n ||
                u.subblock % 512 || u.prefetch || u.hit != (u.wave == 0) ||
                u.count != (u.hit ? 0 : u.aligned_bytes == u.gate_up_bytes ? 1 : 2))
                return false;
            auto& lane = cold_lanes[size_t(u.subblock / 512) * layers * experts + u.key];
            if (lane != er::unavailable) return false;
            lane = u.hit ? er::cpu_ram : er::cpu_ssd;
            uint64_t next_offset = u.reads[0].offset;
            for (int i = 0; i < u.count; ++i) {
                const auto& rd = u.reads[i];
                const uint64_t needed = i == 0 ? u.gate_up_bytes : u.aligned_bytes - u.gate_up_bytes;
                const uint64_t minimum = i == 0 ? std::min(u.body_bytes, needed) : u.body_bytes - u.gate_up_bytes;
                if (!rd.ok || rd.offset != next_offset || rd.requested != needed ||
                    rd.bytes < minimum || rd.bytes > needed ||
                    rd.submitted < u.queued || rd.completed < rd.submitted ||
                    rd.completed > (i == 0 ? u.gate_use : u.down_use)) return false;
                next_offset += rd.requested;
            }
        }
        er::EngineWork totals;
        for (int l = 0; l < layers; ++l) {
            if (!p.visits[l].stamp) return false;
            for (int r = 0; r < n; ++r) {
                int seen[picks];
                for (int k = 0; k < picks; ++k) {
                    const size_t offset = l * stride + size_t(r) * picks + k;
                    const int e = p.ids[offset];
                    if (e < 0 || e >= experts || std::find(seen, seen + k, e) != seen + k) return false;
                    seen[k] = e;
                    int lane = p.visits[l].lanes[e];
                    if (lane == er::cpu_ssd) lane = cold_lanes[size_t(r / 512) * layers * experts + l * experts + e];
                    if (lane == tail_lane) {
                        encoded[offset] = er::tail_dropped;
                        ++totals[er::EngineWork::tail];
                        continue;
                    }
                    if (lane == er::unavailable || lane >= er::lane_count) return false;
                    encoded[offset] = e | (lane << er::lane_shift);
                    totals[er::EngineWork::hits] += lane == er::card;
                    totals[er::EngineWork::cpu] += lane == er::cpu_ram || lane == er::cpu_ssd;
                    totals[er::EngineWork::staged] += lane == er::mapped || lane == er::staged_ram;
                    totals[er::EngineWork::peer] += lane == er::peer;
                }
            }
        }
        totals[er::EngineWork::lookups] = totals[er::EngineWork::hits] + totals[er::EngineWork::cpu];
        work_.add(totals);
        for (int l = 0; l < layers; ++l)
            writer_.record_routes(p.sequence, stamp, l, 0, device_, p.rows.data(), n,
                                  encoded.data() + l * stride, counts.data(), {}, tail.data(),
                                  p.sequence, p.rows.front().phase == er::verify ? p.sequence : 0,
                                  true, p.visits[l].stamp, 512, p.cpu_skips.data() + size_t(l) * n,
                                  p.peer_tail_skips.data() + size_t(l) * n);
        writer_.record_rows(p.sequence, stamp, p.rows.data(), n, counts.data(), layers, tail.data());
        for (const auto& u : p.cold.uses) cold_use(u, p.sequence, stamp);
        return true;
    }

    void drain() {
        while (auto* p = buffers.take()) {
            const bool ready = !p->fenced || p->fence();
            if (!ready) ++rejected_packets_;
            if (!rejected_packets_) {
                const uint64_t stamp = er::now_ns();
                switch (p->kind) {
                case Packet::begin:
                    writer_.begin_request(0, p->id.c_str(), p->n, stamp);
                    work_ = {};
                    break;
                case Packet::forward:
                    if (!emit_forward(*p, stamp)) rejected_packets_ += 1 + p->cold.drops;
                    break;
                case Packet::commit:
                    writer_.record_commit(0, p->sequence, p->kept, p->n - p->accepted,
                                          stamp, p->path.data(), p->accepted - p->kept);
                    break;
                case Packet::draft:
                    writer_.record_draft(0, p->position, p->n, stamp);
                    break;
                case Packet::movement:
                    break;
                case Packet::end:
                    work_[er::EngineWork::copies] = p->receipt.values[er::Hy4Work::prompt_copies];
                    work_[er::EngineWork::drafts] = p->receipt.values[er::Hy4Work::drafts];
                    work_[er::EngineWork::offered] = p->receipt.values[er::Hy4Work::offered];
                    work_[er::EngineWork::accepted] = p->receipt.values[er::Hy4Work::accepted];
                    work_[er::EngineWork::rejected] = p->receipt.values[er::Hy4Work::rejected];
                    writer_.record_engine_work(0, work_);
                    writer_.record_hy4_work(0, p->receipt);
                    writer_.flush_request(0, stamp);
                    break;
                }
                if (!rejected_packets_) for (auto m : p->moves) {
                    if (std::string_view(m.reason) == "hy4-promote-ready") {
                        writer_.record_ready(adaptive_pool, m.storage_slot, stamp, m.observed_ns);
                    } else if (p->fenced && m.submitted_ns && !m.pending) {
                        m.completed_ns = m.ready_ns = stamp;
                        m.completion_upper_bound = m.readiness_upper_bound = true;
                    }
                    writer_.record_movement(m, p->request ? 1 : 0, p->sequence, stamp);
                }
            }
            buffers.release();
        }
        writer_.end(drops_ + rejected_packets_);
        std::fclose(file_);
    }

};

}  // namespace hy4
