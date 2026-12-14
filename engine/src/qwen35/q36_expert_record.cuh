#pragma once

#include "q36_expert_observation.hpp"
#include "strata/core/expert_record_ring.hpp"

namespace strata::qwen35::expert_trace {

// Each graph writes to the same device addresses. The main stream copies a
// complete dispatch to one pinned packet before the next dispatch reuses
// those addresses. Only the writer thread waits for that copy or a peer swap.
class Recorder {
    enum class Kind { begin, prompt_done, end, forward, verdict, replacement };
    struct Packet {
        Kind kind;
        cudaEvent_t ready = nullptr, peer_ready = nullptr;
        bool gpu = false, on_peer = false;
        int32_t* ids = nullptr;
        int slot, n, first, visits, kept;
        uint64_t sequence, stamp, participants;
        std::string id;
        std::vector<R::Row> rows;
        std::vector<uint16_t> hybrid;
        std::vector<LayerObservation> layers;
        std::vector<R::Movement> moves;
        Work native;
    };

public:
    Recorder(FILE* file, bool detailed, int experts, int top_k, int n_embd, int tmax, int layers, int draft_visit,
             int primary, int peer, const char* model, std::vector<size_t> body_bytes, std::vector<R::Pool> pools)
        : file_(file), experts_(experts), top_k_(top_k), n_embd_(n_embd), layers_(layers), draft_visit_(draft_visit),
          primary_(primary), peer_(peer), stride_(size_t(tmax) * top_k), bytes_(std::move(body_bytes)),
          move_limit_(size_t(layers) * (experts + 16)),
          writer_(file, detailed, experts, top_k, visits(layers), bytes_, std::move(pools), 8, draft_visit) {
        const size_t id_bytes = stride_ * layers_ * sizeof(int32_t);
        const size_t packets = ring_.storage().size();
        const size_t packet_bytes = stride_ * layers_ * sizeof(uint16_t) +
                                    size_t(layers_) * sizeof(LayerObservation) + size_t(tmax) * sizeof(R::Row);
        std::fprintf(stderr, "strata-q36: expert recorder buffers beyond the placement plan: %zu device bytes, "
                     "%zu pinned host bytes, %zu pageable packet bytes, up to %zu moves per packet (%zu bytes each)\n",
                     id_bytes, packets * id_bytes, packets * packet_bytes, move_limit_, sizeof(R::Movement));
        CK(cudaMalloc(&device_ids_, id_bytes));
        for (auto& p : ring_.storage()) {
            CK(cudaHostAlloc(&p.ids, id_bytes, cudaHostAllocDefault));
            CK(cudaEventCreateWithFlags(&p.ready, cudaEventDisableTiming | cudaEventBlockingSync));
            if (peer_ >= 0) {
                CK(cudaSetDevice(peer_));
                CK(cudaEventCreateWithFlags(&p.peer_ready, cudaEventDisableTiming | cudaEventBlockingSync));
                CK(cudaSetDevice(primary_));
            }
            p.rows.reserve(tmax);
            p.hybrid.resize(stride_ * layers_);
            p.layers.resize(layers_);
        }
        writer_.header("ornith", model, {}, nullptr, n_embd_);
        drain_ = std::thread([this] { drain(); });
    }

    ~Recorder() {
        ring_.stop();
        drain_.join();
        for (auto& p : ring_.storage()) {
            CK(cudaEventDestroy(p.ready));
            CK(cudaFreeHost(p.ids));
            if (p.peer_ready) {
                CK(cudaSetDevice(peer_));
                CK(cudaEventDestroy(p.peer_ready));
                CK(cudaSetDevice(primary_));
            }
        }
        CK(cudaFree(device_ids_));
        std::fclose(file_);
    }

    void baseline(Work work) { baseline_ = work; }
    void close(Work work) { total_ = work.since(baseline_); }

    void request_begin(int slot, std::string_view id, int prompt) {
        if (Packet* p = reserve(Kind::begin)) {
            p->slot = slot;
            if (id.empty()) p->id = "local-" + std::to_string(++local_id_);
            else p->id = id;
            p->n = prompt;
            ring_.publish();
        }
    }

    void prompt_done(int slot, int count) {
        if (Packet* p = reserve(Kind::prompt_done)) {
            p->slot = slot;
            p->n = count;
            ring_.publish();
        }
    }

    void request_end(int slot, uint64_t offered = 0, uint64_t accepted = 0) {
        if (Packet* p = reserve(Kind::end)) {
            p->slot = slot;
            p->native[Work::offered] = offered;
            p->native[Work::accepted] = accepted;
            p->native[Work::rejected] = offered - accepted;
            ring_.publish();
        }
    }

    template<class RowSource>
    void begin_forward(int n, bool draft, Work before, cudaStream_t stream, RowSource rows) {
        current_ = reserve(Kind::forward);
        if (!current_) return;
        Packet& p = *current_;
        p.first = draft ? draft_visit_ : 0;
        p.visits = draft ? 1 : layers_ - (draft_visit_ >= 0);
        p.n = n;
        p.sequence = ++sequence_;
        p.rows.clear();
        p.layers.assign(layers_, {});
        for (int r = 0; r < n; ++r) p.rows.push_back(rows(r));
        p.slot = p.rows.front().slot;
        p.participants = uint64_t{1} << p.slot;
        p.native = before;
        CK(cudaMemset2DAsync(device_ids_ + size_t(p.first) * stride_, stride_ * 4, 0xff,
                             size_t(n) * top_k_ * 4, p.visits, stream));
    }

    // Called even during graph construction in warmup, before a request is
    // open. No ring pointer, row position or transient host address is captured.
    void device_routes(int layer, int n, const int32_t* ids, cudaStream_t stream) {
        if (dropped_) return;
        CK(cudaMemcpyAsync(device_ids_ + size_t(layer) * stride_, ids,
                           size_t(n) * top_k_ * 4, cudaMemcpyDeviceToDevice, stream));
    }

    void path(int layer, Path mode) {
        if (current_) {
            current_->layers[layer].path = mode;
            current_->layers[layer].stamp = R::now_ns();
            if (mode == Path::hybrid)
                std::fill_n(current_->hybrid.data() + size_t(layer) * stride_, current_->n * top_k_, R::skipped);
        }
    }

    void peer_plan(int layer, bool compare, bool cpu_reference) {
        if (current_) {
            current_->layers[layer].peer_planned = true;
            current_->layers[layer].peer_compare = compare;
            current_->layers[layer].cpu_reference = cpu_reference;
        }
    }

    void hybrid_pick(int layer, int entry, int expert, int kind) {
        if (current_)
            current_->hybrid[size_t(layer) * stride_ + entry] = pick(expert, hybrid_lane(kind), experts_);
    }

    void end_forward(Work after, cudaStream_t stream) {
        if (!current_) return;
        Packet& p = *current_;
        p.native = after.since(p.native);
        const size_t width = size_t(p.n) * top_k_ * 4;
        for (int visit = 0; visit < p.visits;) {
            const int layer = p.first + visit;
            if (p.layers[layer].path == Path::hybrid) {
                ++visit;
                continue;
            }
            int next = visit + 1;
            while (next < p.visits && p.layers[p.first + next].path != Path::hybrid) ++next;
            CK(cudaMemcpy2DAsync(p.ids + size_t(visit) * p.n * top_k_, width,
                                 device_ids_ + size_t(layer) * stride_, stride_ * 4,
                                 width, next - visit, cudaMemcpyDeviceToHost, stream));
            p.gpu = true;
            visit = next;
        }
        if (p.gpu) CK(cudaEventRecord(p.ready, stream));
        current_ = nullptr;
        ring_.publish();
    }

    void verdict(int slot, int n, int kept) {
        if (Packet* p = reserve(Kind::verdict)) {
            p->slot = slot;
            p->sequence = sequence_;
            p->n = n;
            p->kept = kept;
            ring_.publish();
        }
    }

    void begin_replacement(int slot, Work before) {
        current_ = reserve(Kind::replacement);
        if (!current_) return;
        current_->slot = slot;
        current_->participants = uint64_t{1} << slot;
        current_->sequence = sequence_;
        current_->native = before;
    }

    void end_replacement(Work after, cudaStream_t peer_stream = nullptr) {
        if (!current_) return;
        current_->native = after.since(current_->native);
        if (peer_stream && !current_->moves.empty()) {
            CK(cudaEventRecord(current_->peer_ready, peer_stream));
            current_->on_peer = true;
        }
        current_ = nullptr;
        ring_.publish();
    }

    void movement(R::Movement move) {
        if (!current_) return;
        if (current_->moves.size() == move_limit_) {
            ++dropped_;
            return;
        }
        move.observed_ns = R::now_ns();
        if (move.submission_lower_bound && !move.submitted_ns) move.submitted_ns = move.observed_ns;
        current_->moves.push_back(move);
    }

private:
    static std::vector<int> visits(int layers) {
        std::vector<int> result(layers);
        for (int i = 0; i < layers; ++i) result[i] = i;
        return result;
    }

    Packet* reserve(Kind kind) {
        if (dropped_) { ++dropped_; return nullptr; }
        Packet* p = ring_.reserve(false);
        if (!p) { ++dropped_; return nullptr; }
        p->kind = kind;
        p->gpu = p->on_peer = false;
        p->moves.clear();
        p->native = {};
        p->stamp = R::now_ns();
        return p;
    }

    void emit_forward(Packet& p, Work& evidence, uint64_t ready) {
        const int entries = p.n * top_k_;
        std::vector<uint16_t> picks(size_t(entries) * p.visits);
        std::vector<uint8_t> peer_seen(experts_);
        std::vector<int> counts(p.n, 0);
        std::vector<uint8_t> stage(size_t(layers_) * experts_, R::unavailable);
        std::vector<uint8_t> used(stage.size(), 0);
        for (const auto& m : p.moves) {
            if (!m.body_count) continue;
            const size_t first = m.key, count = m.body_count;
            if (first >= stage.size() || count > stage.size() - first ||
                first / experts_ != size_t(m.visit) || count > size_t(experts_) - first % experts_) {
                writer_.invalidate();
                return;
            }
            auto begin = stage.begin() + first;
            if (std::any_of(begin, begin + count, [](uint8_t lane) { return lane != R::unavailable; })) {
                writer_.invalidate();
                return;
            }
            std::fill_n(begin, count, std::string_view(m.source) == "card" ? R::card : R::staged_ram);
        }
        bool peer_compare = false;
        for (int v = 0; v < p.visits; ++v) {
            const int layer = p.first + v;
            auto* out = picks.data() + size_t(v) * entries;
            const auto& info = p.layers[layer];
            if (info.path == Path::hybrid) {
                std::copy_n(p.hybrid.data() + size_t(layer) * stride_, entries, out);
            } else {
                if (info.path == Path::streamed &&
                    std::find(stage.data() + size_t(layer) * experts_, stage.data() + size_t(layer + 1) * experts_, R::unavailable) !=
                        stage.data() + size_t(layer + 1) * experts_) writer_.invalidate();
                for (int i = 0; i < entries; ++i) {
                    const int expert = p.ids[size_t(v) * entries + i];
                    auto lane = R::card;
                    if (info.path == Path::streamed && expert >= 0 && expert < experts_) {
                        const int key = layer * experts_ + expert;
                        lane = static_cast<R::Lane>(stage[key]);
                        used[key] = 1;
                    }
                    out[i] = pick(expert, lane, experts_);
                }
            }
            observe_layer(evidence, info, out, entries, bytes_[size_t(layer) * experts_], n_embd_, peer_seen);
            peer_compare |= info.peer_compare;
        }
        uint64_t merge_uploaded = 0;
        for (auto& m : p.moves) {
            if (m.body_count) {
                m.use = std::any_of(used.data() + m.key, used.data() + m.key + m.body_count,
                                    [](uint8_t replayed) { return replayed != 0; });
                m.late_known = false;
                if (m.use) m.consumed_ns = p.layers[m.visit].stamp;
                m.ready_ns = m.completed_ns = ready;
                m.readiness_upper_bound = true;
                m.completion_upper_bound = true;
            }
            writer_.record_movement(m, p.participants, p.sequence, p.stamp);
            observe_movement(evidence, m);
            if (std::string_view(m.reason) == "q36-merge-upload") merge_uploaded += m.bytes;
        }
        if (merge_uploaded != evidence[Work::merge_bytes] ||
            (!peer_compare && evidence[Work::cpu_shadow] != evidence[Work::check_rows]))
            writer_.invalidate();
        for (int v = 0; v < p.visits; ++v) {
            const int layer = p.first + v;
            const auto& info = p.layers[layer];
            const bool verify = std::any_of(p.rows.begin(), p.rows.end(), [](const R::Row& r) {
                return r.phase == R::verify;
            });
            writer_.record_routes(p.sequence, p.stamp, layer, 0, primary_, p.rows.data(), p.n,
                                  picks.data() + size_t(v) * entries, counts.data(), {}, nullptr, p.sequence,
                                  verify ? p.sequence : 0, true, info.stamp, 0, nullptr, nullptr, paths[int(info.path)],
                                  info.peer_planned, info.peer_compare, info.cpu_reference);
        }
        writer_.record_rows(p.sequence, p.stamp, p.rows.data(), p.n, counts.data(), p.visits);
    }

    void drain() {
        CK(cudaSetDevice(primary_));
        while (Packet* p = ring_.take()) {
            if (p->gpu) CK(cudaEventSynchronize(p->ready));
            if (p->on_peer) {
                CK(cudaSetDevice(peer_));
                CK(cudaEventSynchronize(p->peer_ready));
                CK(cudaSetDevice(primary_));
            }
            const uint64_t ready = R::now_ns();
            Work evidence;
            switch (p->kind) {
            case Kind::begin:
                writer_.begin_request(p->slot, p->id.c_str(), p->n, p->stamp);
                break;
            case Kind::prompt_done:
                writer_.record_ornith_prompt(p->slot, p->n);
                break;
            case Kind::end:
                writer_.record_ornith_work(p->slot, p->native, {});
                writer_.flush_request(p->slot, p->stamp);
                break;
            case Kind::forward:
                emit_forward(*p, evidence, ready);
                writer_.record_ornith_work(p->slot, p->native, evidence);
                break;
            case Kind::verdict:
                writer_.record_commit(p->slot, p->sequence, p->kept, p->n - p->kept, p->stamp);
                evidence[Work::offered] = p->n - 1;
                evidence[Work::accepted] = p->kept - 1;
                evidence[Work::rejected] = p->n - p->kept;
                writer_.record_ornith_work(p->slot, {}, evidence);
                break;
            case Kind::replacement:
                for (auto& m : p->moves) {
                    m.completed_ns = ready;
                    m.completion_upper_bound = true;
                    if (m.pending) {
                        m.ready_ns = ready;
                        m.readiness_upper_bound = true;
                    }
                    writer_.record_movement(m, p->participants, p->sequence, p->stamp);
                    observe_movement(evidence, m);
                }
                writer_.record_ornith_work(p->slot, p->native, evidence);
                break;
            }
            ring_.release();
        }
        writer_.end(dropped_, total_);
    }

    FILE* file_;
    const int experts_, top_k_, n_embd_, layers_, draft_visit_, primary_, peer_;
    const size_t stride_;
    const std::vector<size_t> bytes_;
    const size_t move_limit_;
    R::Writer writer_;
    R::Ring<Packet, 24> ring_;
    std::thread drain_;
    int32_t* device_ids_ = nullptr;
    Packet* current_ = nullptr;
    uint64_t sequence_ = 0, dropped_ = 0, local_id_ = 0;
    Work baseline_, total_;
};

}  // namespace strata::qwen35::expert_trace
