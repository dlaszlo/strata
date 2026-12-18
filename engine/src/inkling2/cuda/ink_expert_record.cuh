#pragma once

#include "../ink_expert_transport.h"

#include <atomic>
#include <condition_variable>
#include <cstring>
#include <memory>
#include <mutex>
#include <thread>

namespace strata::ink {

namespace er = strata::expert_record;

// GPU pointers are fixed for the lifetime of the runner, including CUDA graph
// capture/replay. The only readback is a batched asynchronous copy after a forward.
struct InkRouteSink {
    uint16_t* out = nullptr;
    const InkExpertDev* experts = nullptr;
    er::Lane cold = er::unavailable;
    bool peer = false;
    const uint8_t* ssd = nullptr;

    __device__ void drop(int offset) const { out[offset] = er::tail_dropped; }

    __device__ void pick(int offset, int expert) const {
        if (expert < 0 || expert >= kInkExperts) { out[offset] = er::skipped; return; }
        const int tier = experts[expert].tier;
        int lane = tier == 0 ? er::card : tier == 1 ? er::mapped : peer ? er::peer : cold;
        if (ssd && (lane == er::cpu_ram || lane == er::staged_ram) && ssd[expert])
            lane = lane == er::cpu_ram ? er::cpu_ssd : er::staged_ssd;
        out[offset] = uint16_t(expert | (lane << er::lane_shift));
    }
};

class InkExpertRecord {
public:
    struct Stage { int gpu; cudaStream_t stream; };

    static const char* path() { return std::getenv("STRATA_EXPERT_RECORD"); }

    InkExpertRecord(const char* filename, int experts, int top_k, std::vector<int> visits,
                    std::vector<int> owners, std::vector<Stage> stages, int rows, int slots,
                    const uint32_t* doorbell_seq = nullptr)
        : experts_(experts), top_k_(top_k), layers_(std::move(visits)), owners_(std::move(owners)),
          stages_(std::move(stages)), rows_(rows), pitches_(size_t(rows) * top_k),
          dev_(stages_.size()), requests_(slots), prompt_ends_(slots), pending_(slots),
          doorbell_seq_(doorbell_seq) {
        before_.reserve(move_capacity);
        file_ = std::fopen(filename, "wb");
    }

    bool start(bool detail, const char* model_build, std::vector<size_t> bytes, std::vector<er::Pool> pools,
               const er::InkPolicyState& policy = {}, const std::vector<uint8_t>& ssd = {}) {
        if (!file_) return false;
        detailed_ = detail;
        int original;
        INK_CK(cudaGetDevice(&original));
        bool ok = true;
        for (size_t s = 0; s < stages_.size() && ok; ++s) {
            INK_CK(cudaSetDevice(stages_[s].gpu));
            ok = cudaMalloc(&dev_[s], layers_.size() * pitches_ * sizeof(uint16_t)) == cudaSuccess;
            for (auto& p : ring_.storage()) {
                if (!ok) break;
                p.events.resize(stages_.size());
                ok = cudaEventCreateWithFlags(&p.events[s], cudaEventBlockingSync | cudaEventDisableTiming) == cudaSuccess;
            }
        }
        if (ok && !ssd.empty()) {
            INK_CK(cudaSetDevice(stages_[0].gpu));
            ok = cudaMalloc(&ssd_, ssd.size()) == cudaSuccess;
            if (ok)
                ok = cudaMemcpy(ssd_, ssd.data(), ssd.size(), cudaMemcpyHostToDevice) == cudaSuccess;
        }
        INK_CK(cudaSetDevice(original));
        for (auto& p : ring_.storage()) {
            if (!ok) break;
            const size_t payload = layers_.size() * pitches_;
            const size_t status = (payload + 1) & ~size_t{1};
            ok = cudaHostAlloc(&p.picks, status * sizeof(uint16_t) + 2 * sizeof(uint32_t),
                               cudaHostAllocPortable) == cudaSuccess;
            if (ok) p.bells = reinterpret_cast<uint32_t*>(p.picks + status);
            p.rows.resize(rows_);
            p.counts.resize(rows_);
            p.tail.resize(rows_);
            p.cpus.resize(layers_.size() * experts_);
            p.stage_used.resize(stages_.size());
            p.movements.reserve(move_capacity);
            p.kept.resize(rows_);
            p.chunk_ends.reserve(rows_);
        }
        if (!ok) { (void)cudaGetLastError(); return false; }
        writer_ = std::make_unique<er::Writer>(file_, detail, experts_, top_k_, layers_, std::move(bytes), std::move(pools), kInkMaxTree);
        writer_->header("inkling", model_build, policy);
        worker_ = std::thread([this] { drain(); });
        return true;
    }

    ~InkExpertRecord() {
        if (worker_.joinable()) {
            for (size_t slot = 0; slot < requests_.size(); ++slot) end_request(int(slot));
            flush_movements();
            ring_.stop();
            worker_.join();
            dropped_ += cold_.remaining();
            drain_background(0, er::now_ns());
            writer_->end(dropped_);
        }
        int original = 0;
        (void)cudaGetDevice(&original);
        for (size_t s = 0; s < stages_.size(); ++s) {
            (void)cudaSetDevice(stages_[s].gpu);
            for (auto& p : ring_.storage())
                if (s < p.events.size() && p.events[s]) (void)cudaEventDestroy(p.events[s]);
            if (dev_[s]) (void)cudaFree(dev_[s]);
        }
        for (auto& marker : transfers_) {
            if (!marker.event) continue;
            (void)cudaSetDevice(marker.device);
            (void)cudaEventDestroy(marker.event);
        }
        if (ssd_) {
            (void)cudaSetDevice(stages_[0].gpu);
            (void)cudaFree(ssd_);
        }
        (void)cudaSetDevice(original);
        for (auto& p : ring_.storage()) if (p.picks) (void)cudaFreeHost(p.picks);
        if (file_) std::fclose(file_);
    }

    void request(int slot, const char* id, int prompt_end) {
        if (requests_[slot]) end_request(slot);
        Packet* p = reserve(Kind::begin, true);
        if (!p) return;
        std::snprintf(p->id, sizeof(p->id), "%s", *id ? id : "local");
        p->slot = slot;
        p->n = prompt_end;
        requests_[slot] = true;
        prompt_ends_[slot] = prompt_end;
        publish();
    }

    void end_request(int slot) {
        if (!requests_[slot]) return;
        resolve(slot, -1);
        auto* p = reserve(Kind::end, true);
        if (!p) return;
        p->slot = slot;
        publish();
        requests_[slot] = false;
    }

    void begin(int rows, int slot, int pos, er::Phase phase, const int32_t* row_slots = nullptr,
               const int32_t* positions = nullptr, const uint8_t* depths = nullptr,
               const int8_t* parents = nullptr, bool prefill_window = false) {
        offset_ = 0;
        forward_open_ = true;
        oversize_ = rows > rows_;
        if (oversize_) { ++dropped_; return; }
        for (int r = 0; r < rows; ++r) {
            const int s = row_slots ? row_slots[r] : slot;
            if (!requests_[s]) {
                char fallback[32];
                std::snprintf(fallback, sizeof(fallback), "local-slot-%d", s);
                request(s, fallback, 0);
            }
            // The contiguous compatibility verifier can resolve via rollback until
            // the next forward on this slot or its request end.
            if (pending_[s].rows) resolve(s, -1);
        }
        current_ = reserve(Kind::forward, false);
        if (!current_) return;
        current_->sequence = ++sequence_;
        current_->submit_bound = transfer_submit();
        current_->chunk = next_chunk_++;
        current_->window = (prefill_window || phase == er::verify) ? ++window_ : 0;
        current_->n = rows;
        current_->participants = 0;
        current_->step_rows = -1;
        current_->round = false;
        current_->chunk_ends.clear();
        current_->chunk_dispatch = false;
        // An unwritten visit must never inherit valid routes from the previous
        // forward. Tail skip retains at least the first pick in every visit.
        const size_t width = size_t(rows) * top_k_ * sizeof(uint16_t);
        const size_t pitch = pitches_ * sizeof(uint16_t);
        if (stages_.size() == 1) {
            INK_CK(cudaMemset2DAsync(dev_[0], pitch, 0xff, width, layers_.size(), stages_[0].stream));
        } else {
            int original;
            INK_CK(cudaGetDevice(&original));
            for (size_t s = 0; s < stages_.size(); ++s) {
                INK_CK(cudaSetDevice(stages_[s].gpu));
                INK_CK(cudaMemset2DAsync(dev_[s], pitch, 0xff, width, layers_.size(), stages_[s].stream));
            }
            INK_CK(cudaSetDevice(original));
        }
        current_->capture_bells = doorbell_seq_ && rows == 1;
        if (current_->capture_bells)
            INK_CK(cudaMemcpyAsync(current_->bells, doorbell_seq_, sizeof(uint32_t),
                                   cudaMemcpyDeviceToHost, stages_[0].stream));
        std::fill(current_->cpus.begin(), current_->cpus.end(), 0);
        std::fill_n(current_->counts.begin(), rows, 0);
        std::fill_n(current_->tail.begin(), rows, 0);
        std::fill(current_->stage_used.begin(), current_->stage_used.end(), 0);
        for (int r = 0; r < rows; ++r) {
            const int s = row_slots ? row_slots[r] : slot;
            const int position = positions ? positions[r] : pos + (depths ? depths[r] : r);
            const auto actual = expert_transport::phase_at(phase, position, prompt_ends_[s]);
            current_->rows[r] = actual == er::verify
                ? pending_[s].row(sequence_, s, position, parents ? parents + r : nullptr)
                : er::Row{s, position, -1, actual};
            current_->participants |= uint64_t{1} << s;
        }
    }

    void offset(int value) { offset_ = value; }

    void chunks(const std::vector<std::pair<int, int>>& chunks, bool separate_dispatches) {
        if (!current_) return;
        if (!chunks.empty()) next_chunk_ += chunks.size() - 1;
        current_->chunk_dispatch = separate_dispatches;
        for (const auto& [offset, rows] : chunks) current_->chunk_ends.push_back(offset + rows);
    }

    void policy_step(int rows) { if (current_) current_->step_rows = rows; }
    void policy_round() { if (current_) current_->round = true; }

    InkRouteSink sink(int visit, int stage, const InkExpertDev* experts, er::Lane cold, bool peer) const {
        if (oversize_) return {};
        return {dev_[stage] + size_t(visit) * pitches_ + size_t(offset_) * top_k_, experts, cold, peer,
                ssd_ && stage == 0 ? ssd_ + layers_[visit] * experts_ : nullptr};
    }

    void cpu(int visit, int expert) {
        if (current_) current_->cpus[visit * experts_ + expert] = 1;
    }

    uint64_t transfer_submit() const { return detailed_ ? er::now_ns() : 0; }

    void movement(er::Movement m, cudaStream_t stream = nullptr) {
        if (forward_open_ && !current_) { ++dropped_; return; }
        auto& moves = current_ ? current_->movements : before_;
        if (moves.size() == move_capacity) { ++dropped_; return; }
        m.observed_ns = er::now_ns();
        Transfer* marker = nullptr;
        if (m.submitted_ns && !m.completed_ns) marker = stream ? mark_transfer(stream) : nullptr;
        moves.push_back({m, marker});
    }

    void incomplete() { ++dropped_; }

    void cold_doorbell(uint32_t seq, er::Movement m) {
        m.observed_ns = er::now_ns();
        if (!cold_.push(seq, m)) ++dropped_;
    }

    void cold_background(er::Movement m) {
        m.observed_ns = er::now_ns();
        if (!background_.push(0, m)) ++dropped_;
    }

    void finish(int used_passes, int core_start, int core_end, int all_passes) {
        forward_open_ = false;
        if (!current_) return;
        auto& p = *current_;
        const int core = core_end - core_start;
        p.skip_first = core_start + used_passes * core;
        p.skip_end = core_start + all_passes * core;
        const size_t width = size_t(p.n) * top_k_ * sizeof(uint16_t);
        const auto copy = [&](int v, int end, int s) {
            INK_CK(cudaMemcpy2DAsync(p.picks + size_t(v) * p.n * top_k_, width,
                                     dev_[s] + size_t(v) * pitches_, pitches_ * sizeof(uint16_t),
                                     width, end - v, cudaMemcpyDeviceToHost, stages_[s].stream));
            p.stage_used[s] = 1;
        };
        const int visits = static_cast<int>(layers_.size());
        if (p.capture_bells)
            INK_CK(cudaMemcpyAsync(p.bells + 1, doorbell_seq_, sizeof(uint32_t),
                                   cudaMemcpyDeviceToHost, stages_[0].stream));
        if (stages_.size() == 1 && p.skip_first == p.skip_end) {
            copy(0, visits, 0);
            INK_CK(cudaEventRecord(p.events[0], stages_[0].stream));
        } else {
            int original;
            INK_CK(cudaGetDevice(&original));
            for (int v = 0; v < visits; ) {
                if (v == p.skip_first) v = p.skip_end;
                if (v >= visits) break;
                const int s = owners_[v];
                int end = v + 1;
                while (end < visits && end != p.skip_first && owners_[end] == s) ++end;
                INK_CK(cudaSetDevice(stages_[s].gpu));
                copy(v, end, s);
                v = end;
            }
            for (size_t s = 0; s < stages_.size(); ++s) {
                if (!p.stage_used[s]) continue;
                INK_CK(cudaSetDevice(stages_[s].gpu));
                INK_CK(cudaEventRecord(p.events[s], stages_[s].stream));
            }
            INK_CK(cudaSetDevice(original));
        }
        current_ = nullptr;
        offset_ = 0;
        publish();
    }

    void choose(int slot, int keep, const int32_t* path = nullptr) {
        auto& w = pending_[slot];
        if (!w.rows) return;
        if (!w.choose(keep, path)) ++dropped_;
    }

    void resolve(int slot, int keep) {
        const auto w = pending_[slot];
        if (!w.rows) return;
        auto* p = reserve(Kind::commit, true);
        if (!p) return;
        pending_[slot] = {};
        p->slot = slot;
        p->sequence = w.sequence;
        p->n = w.resolve(keep, p->kept.data());
        p->rejected = w.rows - p->n;
        publish();
    }

    void rollback(int slot, int keep_position) {
        if (pending_[slot].rows) resolve(slot, pending_[slot].rollback(keep_position));
    }

    void draft(int slot, int position, int n) {
        if (!requests_[slot]) return;
        auto* p = reserve(Kind::draft, false);
        if (!p) return;
        p->slot = slot; p->position = position; p->n = n;
        publish();
    }

private:
    enum class Kind { forward, begin, end, commit, draft, movements };
    static constexpr int move_capacity = 8192;
    struct Transfer { cudaEvent_t event = nullptr; int device = -1; bool busy = false; };
    struct RecordedMove { er::Movement move; Transfer* transfer; };
    struct Packet {
        Kind kind;
        uint64_t stamp = 0, sequence = 0, participants = 0, chunk = 0, window = 0, submit_bound = 0;
        int slot = 0, n = 0, position = 0, rejected = 0, skip_first = 0, skip_end = 0;
        bool capture_bells = false, round = false, chunk_dispatch = false;
        int step_rows = -1;
        std::vector<int> chunk_ends;
        uint32_t* bells = nullptr;
        char id[256]{};
        uint16_t* picks = nullptr;
        std::vector<cudaEvent_t> events;
        std::vector<uint8_t> stage_used, cpus;
        std::vector<int> counts, tail, kept;
        std::vector<er::Row> rows;
        std::vector<RecordedMove> movements;
        size_t before = 0;
    };
    Transfer* mark_transfer(cudaStream_t stream) {
        std::lock_guard<std::mutex> lock(transfer_mu_);
        auto& marker = transfers_[next_transfer_++ % transfers_.size()];
        if (marker.busy) { ++dropped_; return nullptr; }
        int device = -1;
        if (cudaGetDevice(&device) != cudaSuccess) { ++dropped_; return nullptr; }
        if (marker.event && marker.device != device) {
            (void)cudaSetDevice(marker.device);
            (void)cudaEventDestroy(marker.event);
            marker.event = nullptr;
            (void)cudaSetDevice(device);
        }
        marker.device = device;
        if ((!marker.event && cudaEventCreateWithFlags(&marker.event, cudaEventBlockingSync | cudaEventDisableTiming) != cudaSuccess) ||
            cudaEventRecord(marker.event, stream) != cudaSuccess) {
            ++dropped_;
            return nullptr;
        }
        marker.busy = true;
        return &marker;
    }

    void complete_transfers(Packet& p) {
        for (auto& record : p.movements) {
            auto* marker = record.transfer;
            if (!marker) continue;
            if (cudaSetDevice(marker->device) == cudaSuccess && cudaEventSynchronize(marker->event) == cudaSuccess) {
                record.move.completed_ns = record.move.ready_ns = er::now_ns();
                record.move.completion_upper_bound = record.move.readiness_upper_bound = true;
            } else {
                ++dropped_;
            }
            std::lock_guard<std::mutex> lock(transfer_mu_);
            marker->busy = false;
        }
    }

    Packet* reserve(Kind kind, bool boundary) {
        auto* p = ring_.reserve(boundary);
        if (!p) { ++dropped_; return nullptr; }
        p->kind = kind;
        p->stamp = er::now_ns();
        if (kind == Kind::forward || kind == Kind::movements) {
            p->movements.assign(before_.begin(), before_.end());
            p->before = before_.size();
            before_.clear();
        }
        return p;
    }

    void publish() { ring_.publish(); }

    void flush_movements() {
        if (!before_.empty() && reserve(Kind::movements, true)) publish();
    }

    void drain() {
        while (auto* p = ring_.take()) {
            consume(*p);
            ring_.release();
        }
    }

    void drain_background(uint64_t sequence, uint64_t stamp) {
        er::Movement move;
        uint64_t lost = 0;
        // Bound consumer work even if storage is still prefetching.
        for (int i = 0; i < 1024 && background_.take(0, move, lost); ++i)
            writer_->record_movement(move, 0, sequence, stamp);
    }

    void consume(Packet& p) {
        if (p.kind == Kind::forward || p.kind == Kind::movements) complete_transfers(p);
        switch (p.kind) {
            case Kind::begin: writer_->begin_request(p.slot, p.id, p.n, p.stamp); return;
            case Kind::end: writer_->flush_request(p.slot, p.stamp); return;
            case Kind::commit:
                writer_->record_commit(p.slot, p.sequence, p.n, p.rejected, p.stamp, p.kept.data()); return;
            case Kind::draft: writer_->record_draft(p.slot, p.position, p.n, p.stamp); return;
            case Kind::movements:
                for (const auto& move : p.movements) writer_->record_movement(move.move, 0, 0, p.stamp);
                return;
            case Kind::forward: break;
        }
        for (size_t s = 0; s < stages_.size(); ++s) {
            if (!p.stage_used[s]) continue;
            if (cudaSetDevice(stages_[s].gpu) != cudaSuccess || cudaEventSynchronize(p.events[s]) != cudaSuccess) {
                ++dropped_;
                return;
            }
        }
        const auto ready_bound = detailed_ ? er::now_ns() : 0;
        auto move = [&](const er::Movement& m) {
            writer_->record_movement(m, p.participants, p.sequence, p.stamp);
        };
        drain_background(p.sequence, p.stamp);
        for (size_t i = 0; i < p.before; ++i) move(p.movements[i].move);
        uint32_t bell = p.capture_bells ? p.bells[0] : 0;
        for (int v = 0; v < static_cast<int>(layers_.size()); ++v) {
            if (v >= p.skip_first && v < p.skip_end) continue;
            auto* picks = p.picks + size_t(v) * p.n * top_k_;
            const auto* cpu = p.cpus.data() + v * experts_;
            for (int i = 0; i < p.n * top_k_; ++i)
                if (picks[i] != er::skipped && (picks[i] >> er::lane_shift) == er::staged_ram &&
                    cpu[picks[i] & er::expert_mask])
                    picks[i] = (picks[i] & er::expert_mask) | (er::cpu_ram << er::lane_shift);
            const int s = owners_[v];
            writer_->record_routes(p.sequence, p.stamp, v, s, stages_[s].gpu, p.rows.data(), p.n,
                                   picks, p.counts.data(), p.chunk_ends, p.tail.data(), p.chunk, p.window, p.chunk_dispatch);
            writer_->record_direct_staging(p.rows.data(), p.n, v, picks, p.sequence, p.stamp, p.submit_bound, ready_bound);
            if (p.capture_bells && std::any_of(picks, picks + top_k_, [](uint16_t pick) {
                    const int lane = pick >> er::lane_shift;
                    return lane == er::cpu_ssd || lane == er::cpu_ram;
                })) {
                ++bell;
                er::Movement note;
                uint64_t lost = 0;
                while (cold_.take(bell, note, lost)) {
                    note.visit = v;
                    move(note);
                }
                dropped_ += lost;
            }
            for (size_t i = p.before; i < p.movements.size(); ++i)
                if (p.movements[i].move.visit == v) move(p.movements[i].move);
        }
        if (p.capture_bells && bell != p.bells[1]) ++dropped_;
        writer_->record_rows(p.sequence, p.stamp, p.rows.data(), p.n, p.counts.data(),
                             static_cast<int>(layers_.size()) - (p.skip_end - p.skip_first), p.tail.data());
        writer_->record_policy_step(p.sequence, p.stamp, p.step_rows, p.round);
        for (size_t i = p.before; i < p.movements.size(); ++i)
            if (p.movements[i].move.visit < 0) move(p.movements[i].move);
    }

    int experts_, top_k_;
    std::vector<int> layers_, owners_;
    std::vector<Stage> stages_;
    int rows_;
    size_t pitches_;
    std::vector<uint16_t*> dev_;
    uint8_t* ssd_ = nullptr;
    std::vector<bool> requests_;
    std::vector<int> prompt_ends_;
    std::vector<expert_transport::Verify<kInkMaxTree>> pending_;
    std::vector<RecordedMove> before_;
    std::array<Transfer, move_capacity> transfers_{};
    size_t next_transfer_ = 0;
    std::mutex transfer_mu_;
    bool detailed_ = false;
    Packet* current_ = nullptr;
    int offset_ = 0;
    bool oversize_ = false;
    bool forward_open_ = false;
    uint64_t sequence_ = 0, next_chunk_ = 1, window_ = 0;
    std::atomic<uint64_t> dropped_{0};
    const uint32_t* doorbell_seq_;
    expert_transport::ColdNotes<1024> cold_, background_;

    FILE* file_ = nullptr;
    std::unique_ptr<er::Writer> writer_;
    expert_transport::Ring<Packet, 8> ring_;
    std::thread worker_;
};

}  // namespace strata::ink
