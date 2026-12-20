#pragma once

#include <strata/core/expert_record.hpp>
#include <strata/core/expert_record_ring.hpp>

#include <atomic>
#include <functional>
#include <memory>
#include <numeric>
#include <set>
#include <thread>

namespace strata::core::expert_trace {

namespace er = strata::expert_record;

using er::valid_request_id;

// Only the eager pipeline issues the whole chain before testing its confidence.
// A conditional graph or host loop can stop on cumulative probability alone.
inline int draft_route_rows(bool conditional, bool pipelined_min_p, int max_steps, int produced) {
    return !conditional && pipelined_min_p ? max_steps : produced;
}

struct Visit {
    int stage = -1, device = -1;
    std::vector<uint16_t> picks;
    std::vector<int> dispatch_ends;
    std::vector<er::Movement> moves;
    std::vector<std::pair<int, er::EngineWork>> work;
    uint64_t stamp = 0;
};

struct Forward {
    std::vector<er::Row> rows;
    std::vector<Visit> visits;
    int top_k = 0;
    int first_visit = 0;
    int expected_visits = 0;
    using Deferred = std::function<void(Forward&)>;
    std::mutex observations;
    std::vector<Deferred> deferred;
    std::vector<std::pair<er::Movement, uint64_t>> movements;

    void defer(Deferred task) {
        std::lock_guard lock(observations);
        deferred.push_back(std::move(task));
    }

    void movement(er::Movement m, uint64_t participants) {
        if (!m.observed_ns) m.observed_ns = er::now_ns();
        std::lock_guard lock(observations);
        movements.emplace_back(m, participants);
    }

    uint64_t stamp = er::now_ns();
    uint64_t chunk = 0;
    uint64_t window = 0;

    static constexpr int max_rows = 32768;
    // The widest verify build packs 128 rows from at most 64 distinct slots.
    static constexpr int max_verify_rows = 128;

    template<class Lane>
    void route(int visit, int stage, int device, int first, int n, const int32_t* ids, Lane lane) {
        if (visit < 0 || size_t(visit) >= visits.size() || first < 0 || n <= 0 ||
            size_t(first + n) > rows.size()) {
            bad = true;
            return;
        }
        Visit& v = visits[visit];
        if (v.picks.empty()) {
            v.picks.assign(rows.size() * top_k, er::skipped);
            v.stage = stage;
            v.device = device;
            v.stamp = er::now_ns();
        }
        if (v.stage != stage || v.device != device) bad = true;
        for (int i = 0; i < n * top_k; ++i) {
            uint16_t& pick = v.picks[first * top_k + i];
            if (pick != er::skipped || ids[i] < 0 || ids[i] > er::expert_mask) {
                bad = true;
                continue;
            }
            const int where = lane(i, ids[i]);
            pick = where == er::tail_dropped ? er::tail_dropped : uint16_t(ids[i] | (where << er::lane_shift));
        }
        if (first + n < int(rows.size())) v.dispatch_ends.push_back(first + n);
    }

    bool has(int visit, int row) const {
        return visit >= 0 && size_t(visit) < visits.size() && !visits[visit].picks.empty() &&
               visits[visit].picks[size_t(row) * top_k] != er::skipped;
    }

    er::EngineWork& work(int visit, int slot) {
        auto& ledger = visits[visit].work;
        for (auto& [client, counts] : ledger)
            if (client == slot) return counts;
        ledger.emplace_back(slot, er::EngineWork{});
        return ledger.back().second;
    }

    template<class Assignment>
    void account(int visit, int first, int n, Assignment assignment) {
        for (int row = 0; row < n; ++row) {
            const auto& info = rows[first + row];
            assignment(work(visit, info.slot), row);
        }
    }

    void count_copies(int visit, uint64_t count) {
        if (!count) return;
        uint64_t seen = 0;
        for (const auto& row : rows) {
            const uint64_t bit = uint64_t{1} << row.slot;
            if (!(seen & bit)) work(visit, row.slot)[er::EngineWork::copies] += count;
            seen |= bit;
        }
    }

    std::atomic<bool> bad{false};
};

class Recorder {
public:
    Recorder(FILE* file, bool detailed, int experts, int top_k, int layers, std::vector<size_t> bytes,
             std::vector<er::Pool> pools, const char* model, std::vector<int> stage_ends,
             int draft_layer = -1, const er::StrataPolicyState& policy = {}, int draft_stage = -1)
        : file_(file), layers_(layers), top_k_(top_k), draft_layer_(draft_layer), draft_stage_(draft_stage), stages_(std::move(stage_ends)),
          detailed_(detailed), writer_(file, detailed, experts, top_k, schedule(layers, draft_layer),
                                         std::move(bytes), std::move(pools), Forward::max_verify_rows, draft_layer) {
        writer_.header("strata", model, {}, &policy);
        drain_ = std::thread([this] {
            while (Packet* p = queue_.take()) {
                consume(*p);
                *p = {};
                queue_.release();
            }
            for (size_t slot = 0; slot < requests_.size(); ++slot)
                if (slot != 62 && requests_[slot].active) drop();
            writer_.end(drops_ + pending_moves_.size());
        });
    }

    ~Recorder() {
        queue_.stop();
        drain_.join();
        std::fclose(file_);
    }

    int stage_end(int stage) const {
        if (stage < 0) return 0;
        return size_t(stage) < stages_.size() ? stages_[stage] : layers_;
    }
    int stage(int layer) const { return int(std::upper_bound(stages_.begin(), stages_.end(), layer) - stages_.begin()); }
    bool detailed() const { return detailed_; }
    bool has_draft() const { return draft_layer_ >= 0; }
    int draft_stage() const { return draft_stage_ >= 0 ? draft_stage_ : stage(layers_); }
    void drop() { ++drops_; }
    uint64_t chunk() { return ++chunks_; }
    uint64_t window() { return ++windows_; }

    void begin(int slot, std::string id, int prompt) {
        Packet p{Kind::begin};
        p.slot = slot;
        p.n = prompt;
        p.id = std::move(id);
        prompt_ends_[slot] = std::max(0, prompt - 1);
        send(std::move(p));
    }

    void report(int slot, er::EngineReceipt receipt) {
        Packet p{Kind::report};
        p.slot = slot;
        p.report = receipt;
        send(std::move(p));
    }

    void end(int slot) {
        Packet p{Kind::end};
        p.slot = slot;
        send(std::move(p));
    }

    std::shared_ptr<Forward> forward(int n, int pos, er::Phase phase, int slot, bool speculative = false) {
        if (n <= 0 || n > Forward::max_rows || slot < 0 || slot >= 64) {
            drop();
            return {};
        }
        auto f = std::make_shared<Forward>();
        f->rows.resize(n);
        f->visits.resize(layers_ + (draft_layer_ >= 0));
        f->top_k = top_k_;
        f->first_visit = phase == er::draft ? layers_ : 0;
        f->expected_visits = phase == er::draft ? 1 : layers_;
        f->chunk = phase == er::prompt ? chunk() : 0;
        f->window = speculative ? ++windows_ : 0;
        for (int i = 0; i < n; ++i)
            f->rows[i] = {slot, pos + i, speculative ? i : -1,
                          speculative ? er::verify : phase, speculative ? i - 1 : -1};
        return f;
    }

    void submit(std::shared_ptr<Forward> f) {
        if (!f) return;
        Packet p{Kind::forward};
        p.forward = std::move(f);
        send(std::move(p));
    }

    void submit_verdict(std::shared_ptr<Forward> f, int kept) {
        if (!f) return;
        Packet p{Kind::forward};
        p.slot = f->rows.front().slot;
        p.n = kept;
        p.verdict = true;
        p.forward = std::move(f);
        send(std::move(p));
    }

    void commit(int slot, int n, const int32_t* kept = nullptr) {
        Packet p{Kind::commit};
        p.slot = slot;
        p.n = n;
        if (kept && n > 0) p.path.assign(kept, kept + n);
        send(std::move(p));
    }

    void movement(er::Movement m, uint64_t participants, Forward* causing = nullptr) {
        if (causing) { causing->movement(m, participants); return; }
        Packet p{Kind::move};
        if (!m.observed_ns) m.observed_ns = er::now_ns();
        p.move = m;
        p.participants = participants;
        send(std::move(p));
    }

    void movements(std::vector<er::Movement> moves, uint64_t participants) {
        if (moves.empty()) return;
        Packet p{Kind::moves};
        p.moves = std::move(moves);
        p.participants = participants;
        send(std::move(p));
    }

    // Padding executes real routed work, but belongs to no client request.
    int batch_slot(int slot) {
        if (slot >= 0 && slot < 62 && (participants() & (uint64_t{1} << slot))) return slot;
        bool first = false;
        if (padding_.compare_exchange_strong(first, true)) begin(62, "batch-padding", 0);
        return 62;
    }

    int prompt_end(int slot) const { return prompt_ends_[slot].load(std::memory_order_relaxed); }

    void round(int max_swaps) {
        if (!detailed_) return;
        Packet p{Kind::round};
        p.n = max_swaps;
        send(std::move(p));
    }

    void ready(int pool, int slot, uint64_t stamp = er::now_ns()) {
        Packet p{Kind::ready};
        p.move.pool = pool;
        p.move.slot = slot;
        p.move.ready_ns = stamp;
        send(std::move(p));
    }

    uint64_t participants() const { return active_.load(std::memory_order_relaxed) & ~(uint64_t{1} << 62); }

private:
    enum class Kind { empty, begin, report, end, forward, commit, move, moves, ready, round };
    struct Packet {
        Packet() = default;
        explicit Packet(Kind value) : kind(value) {}
        Kind kind = Kind::empty;
        bool verdict = false;
        int slot = 0, n = 0;
        std::string id;
        std::shared_ptr<Forward> forward;
        std::vector<int32_t> path;
        er::Movement move;
        er::EngineReceipt report;
        std::vector<er::Movement> moves;
        uint64_t participants = 0;
    };
    struct Request {
        bool active = false;
        uint64_t verify_sequence = 0;
        int verify_rows = 0;
    };

    static std::vector<int> schedule(int layers, int draft_layer) {
        std::vector<int> visits(layers + (draft_layer >= 0));
        std::iota(visits.begin(), visits.end(), 0);
        if (draft_layer >= 0) visits.back() = draft_layer;
        return visits;
    }

    void send(Packet p) {
        std::lock_guard lock(producers_);
        if (p.kind == Kind::begin) active_ |= uint64_t{1} << p.slot;
        if (p.kind == Kind::end) active_ &= ~(uint64_t{1} << p.slot);
        Packet* dst = queue_.reserve(false);
        if (!dst) { drop(); return; }
        *dst = std::move(p);
        queue_.publish();
    }

    void resolve(int slot, int n, const int32_t* kept, uint64_t stamp) {
        Request& req = requests_[slot];
        if (!req.verify_sequence) {
            if (kept) drop();
            return;
        }
        if (n < 0 || n > req.verify_rows) { drop(); n = 0; kept = nullptr; }
        writer_.record_commit(slot, req.verify_sequence, n, req.verify_rows - n, stamp, kept);
        er::EngineWork work;
        work[er::EngineWork::offered] = req.verify_rows - 1;
        work[er::EngineWork::accepted] = n > 0 ? n - 1 : 0;
        work[er::EngineWork::rejected] = work[er::EngineWork::offered] - work[er::EngineWork::accepted];
        writer_.record_engine_work(slot, work);
        req.verify_sequence = 0;
        req.verify_rows = 0;
    }

    void consume(const Packet& p) {
        const uint64_t now = er::now_ns();
        Request& req = requests_[p.slot];
        switch (p.kind) {
        case Kind::begin:
            if (req.active) { drop(); break; }
            req.active = true;
            writer_.begin_request(p.slot, p.id.c_str(), p.n, now);
            break;
        case Kind::report:
            writer_.record_engine_receipt(p.slot, p.report);
            break;
        case Kind::end:
            if (!req.active) { drop(); break; }
            resolve(p.slot, 0, nullptr, now);
            writer_.flush_request(p.slot, now);
            req = {};
            break;
        case Kind::forward:
            record(*p.forward, now);
            if (p.verdict) resolve(p.slot, p.n, nullptr, now);
            break;
        case Kind::commit:
            resolve(p.slot, p.n, p.path.empty() ? nullptr : p.path.data(), now);
            break;
        case Kind::move:
            record_movement(p.move, p.participants, 0, now);
            break;
        case Kind::moves:
            for (const auto& m : p.moves) record_movement(m, p.participants, 0, now);
            break;
        case Kind::ready:
            if (!pending_moves_.erase({p.move.pool, p.move.slot})) drop();
            writer_.record_ready(p.move.pool, p.move.slot, now, p.move.ready_ns);
            break;
        case Kind::round:
            writer_.record_observed_round(sequence_, now, p.n);
            break;
        default:
            drop();
        }
    }

    void record_movement(const er::Movement& m, uint64_t participants, uint64_t sequence, uint64_t now) {
        if (m.pending && m.defer_ready && !pending_moves_.emplace(m.pool, m.slot).second) drop();
        writer_.record_movement(m, participants, sequence, now);
    }

    void record(Forward& f, uint64_t now) {
        for (auto& collect : f.deferred) collect(f);
        f.deferred.clear();
        const int n = int(f.rows.size());
        for (const auto& row : f.rows)
            if (row.slot < 0 || row.slot >= 64 || !requests_[row.slot].active) { drop(); return; }
        if (f.bad) drop();
        const uint64_t seq = ++sequence_;
        for (const auto& [move, participants] : f.movements)
            record_movement(move, participants, seq, now);
        for (const auto& row : f.rows) {
            if (row.phase != er::verify) continue;
            Request& req = requests_[row.slot];
            if (req.verify_sequence && req.verify_sequence != seq) {
                // A failed or superseded window kept no rows.
                resolve(row.slot, 0, nullptr, now);
            }
            req.verify_sequence = seq;
            ++req.verify_rows;
        }
        std::vector<int> counts(n), tail(n);
        const int visits = f.expected_visits;
        if (visits <= 0 || f.first_visit + visits > int(f.visits.size())) { drop(); return; }
        for (int v = f.first_visit; v < f.first_visit + visits; ++v) {
            auto& route = f.visits[v];
            for (const auto& [slot, counts] : route.work) writer_.record_engine_work(slot, counts);
            if (route.picks.empty()) { drop(); continue; }
            if (route.stage != (v == layers_ ? draft_stage() : stage(v))) drop();
            if (!route.dispatch_ends.empty()) {
                std::sort(route.dispatch_ends.begin(), route.dispatch_ends.end());
                route.dispatch_ends.push_back(n);
            }
            writer_.record_routes(seq, now, v, route.stage, route.device, f.rows.data(), n,
                                  route.picks.data(), counts.data(), route.dispatch_ends, tail.data(),
                                  f.chunk, f.window, true, route.stamp);
        }
        writer_.record_rows(seq, now, f.rows.data(), n, counts.data(), visits, tail.data());
    }

    FILE* file_;
    int layers_, top_k_, draft_layer_, draft_stage_;
    std::vector<int> stages_;
    bool detailed_;
    er::Writer writer_;
    er::Ring<Packet, 2048> queue_;
    std::mutex producers_;
    std::atomic<uint64_t> drops_{0}, chunks_{0}, windows_{0}, active_{0};
    uint64_t sequence_ = 0;
    std::array<Request, 64> requests_{};
    std::set<std::pair<int, int>> pending_moves_;
    std::array<std::atomic<int>, 64> prompt_ends_{};
    std::atomic<bool> padding_{false};
    std::thread drain_;
};

// Owned by the program. Graph construction needs to know whether recording was
// requested even before the first request opens the file.
inline std::atomic<Recorder*> instance{nullptr};
inline Recorder* get_recorder() { return instance.load(std::memory_order_acquire); }
inline bool requested = false;
inline thread_local int request_slot = -1;

inline uint64_t participants() {
    auto* recorder = get_recorder();
    if (!recorder) return 0;
    if (request_slot >= 0) return uint64_t{1} << request_slot;
    return recorder->participants();
}

inline thread_local std::shared_ptr<Forward> attached_forward;

inline void movement(er::Movement m) {
    if (auto* recorder = get_recorder())
        recorder->movement(m, participants(), m.defer_ready ? nullptr : attached_forward.get());
}

inline void landed(int pool, int slot) {
    if (auto* recorder = get_recorder(); recorder && pool >= 0) recorder->ready(pool, slot);
}

struct AttachForward {
    std::shared_ptr<Forward> previous;
    explicit AttachForward(std::shared_ptr<Forward> f)
        : previous(std::exchange(attached_forward, std::move(f))) {}
    ~AttachForward() { attached_forward = std::move(previous); }
};

struct ForwardScope {
    bool owns;
    std::shared_ptr<Forward> forward;
    AttachForward attach;

    explicit ForwardScope(std::shared_ptr<Forward> f)
        : owns(!attached_forward), forward(owns ? std::move(f) : attached_forward), attach(forward) {}
    ~ForwardScope() { if (owns && forward) get_recorder()->submit(std::move(forward)); }
};

inline std::shared_ptr<Forward> target(int n, int pos, bool tree = false, bool provisional = false) {
    auto* recorder = get_recorder();
    // Nested stages use the forward already owned by the outer scope.
    if (!recorder) return {};
    if (attached_forward) return {};  // the existing forward supplies the request slots
    if (request_slot < 0 || request_slot >= 64) { recorder->drop(); return {}; }
    const int boundary = recorder->prompt_end(request_slot);
    auto f = recorder->forward(n, pos, pos < boundary ? er::prompt : er::decode, request_slot,
                               tree || provisional || (pos >= boundary && n > 1));
    if (f && pos < boundary && pos + n > boundary)
        for (auto& row : f->rows)
            if (row.position >= boundary) row.phase = er::decode;
    return f;
}

struct RequestContext {
    int previous;
    explicit RequestContext(int slot) : previous(std::exchange(request_slot, slot)) {}
    ~RequestContext() { request_slot = previous; }
};

inline std::shared_ptr<Forward> batch(int n, const int* slots, const int64_t* pos) {
    auto* recorder = get_recorder();
    if (!recorder || attached_forward) return {};
    if (n <= 0 || n > Forward::max_verify_rows || !slots || !pos) { recorder->drop(); return {}; }
    auto f = recorder->forward(n, 0, er::decode, get_recorder()->batch_slot(slots[0]));
    if (!f) return {};
    std::array<int, 64> branches{};
    for (int first = 0; first < n;) {
        int end = first + 1;
        while (end < n && slots[end] == slots[first]) ++end;
        const int slot = get_recorder()->batch_slot(slots[first]);
        for (int t = first; t < end; ++t) {
            const bool spec = slot != 62 && end - first > 1 && pos[first] >= get_recorder()->prompt_end(slot);
            const int branch = spec ? branches[slot]++ : -1;
            const auto phase = spec ? er::verify : (pos[t] < get_recorder()->prompt_end(slot) ? er::prompt : er::decode);
            f->rows[t] = {slot, int(pos[t]), branch, phase, branch < 0 ? -1 : branch - 1};
            if (spec && f->window == 0) f->window = get_recorder()->window();
        }
        first = end;
    }
    return f;
}

// Each fused draft step dispatches one row per slot in the same canonical order.
// The pinned IDs are packed by step, with no padding after a short final chunk.
template<class SlotPosition>
void batch_drafts(Recorder& recorder, int device, int rows, int steps, const int32_t* ids, SlotPosition slot_position) {
    if (rows < 1 || !ids || !recorder.has_draft()) { recorder.drop(); return; }
    for (int step = 0; step < steps; ++step) {
        auto f = recorder.forward(rows, 0, er::draft, slot_position(0).first);
        if (!f) return;
        for (int i = 0; i < rows; ++i) {
            const auto [slot, pos] = slot_position(i);
            f->rows[i].slot = slot;
            f->rows[i].position = pos + step;
            ++f->work(f->first_visit, slot)[er::EngineWork::drafts];
        }
        f->route(f->first_visit, recorder.draft_stage(), device, 0, rows, ids + size_t(step) * rows * f->top_k,
                 [](int, int) { return er::card; });
        recorder.submit(std::move(f));
    }
}

// A prompt chunk owns its DMA observations until its issuer has joined.
class PromptCopies {
public:
    explicit PromptCopies(Forward* f) : enabled_(f != nullptr) {}
    bool enabled() const { return enabled_; }
    bool has_notes() const { return !notes_.empty(); }

    void submitted(int key, int visit, size_t bytes, uint64_t stamp, const char* destination = "card") {
        if (!enabled_) return;
        std::lock_guard lock(mutex_);
        if (notes_.size() == 65536) { get_recorder()->drop(); return; }
        er::Movement m{"ram", destination, "prompt-stage", bytes, key};
        m.visit = visit;
        m.submitted_ns = m.observed_ns = stamp;
        m.submission_lower_bound = true;
        notes_.push_back(m);
    }

    void defer(Forward& f, size_t experts, std::function<uint64_t()> wait) {
        if (notes_.empty()) return;
        f.defer([notes = std::move(notes_), experts, wait = std::move(wait)](Forward& forward) mutable {
            const uint64_t ready = wait ? wait() : 0;
            if (wait && !ready) forward.bad = true;
            flush(notes, experts, forward, ready);
        });
    }

private:
    static void flush(std::vector<er::Movement>& notes, size_t experts, Forward& f, uint64_t ready) {
        uint64_t slots = 0;
        for (const auto& row : f.rows) slots |= uint64_t{1} << row.slot;
        std::vector<std::vector<uint8_t>> selected(f.visits.size());
        for (auto& m : notes) {
            m.ready_ns = m.completed_ns = ready;
            m.readiness_upper_bound = m.completion_upper_bound = ready != 0;
            if (m.visit < 0 || size_t(m.visit) >= selected.size() || m.key < 0 || size_t(m.key) / experts != size_t(m.visit)) {
                f.bad = true;
                continue;
            }
            auto& used = selected[m.visit];
            if (used.empty()) {
                used.resize(experts);
                for (uint16_t pick : f.visits[m.visit].picks) {
                    const int expert = pick & er::expert_mask, lane = pick >> er::lane_shift;
                    if (expert < int(experts) && (lane == er::staged_ram || lane == er::staged_ssd || lane == er::staged_direct))
                        used[expert] = 1;
                }
            }
            // A staged body outside the final picks never reached a routed expert.
            if (!used[size_t(m.key) % experts]) {
                m.reason = "prompt-stage-unused";
                m.use = 0;
            }
            f.movement(m, slots);
        }
    }

    bool enabled_;
    std::mutex mutex_;
    std::vector<er::Movement> notes_;
};

struct Dispatch {
    Forward* forward = nullptr;
    int visit = 0, stage = 0, device = 0, first = 0;
};
inline thread_local Dispatch dispatch;

struct DispatchContext {
    Dispatch previous;
    explicit DispatchContext(Dispatch next) : previous(std::exchange(dispatch, next)) {}
    ~DispatchContext() { dispatch = previous; }
};

template<class Lane>
void routed(const int32_t* ids, int n, int k, Lane lane) {
    const auto& d = dispatch;
    if (!d.forward) return;
    if (k != d.forward->top_k) { d.forward->bad = true; return; }
    d.forward->route(d.visit, d.stage, d.device, d.first, n, ids, lane);
}

}  // namespace strata::core::expert_trace
