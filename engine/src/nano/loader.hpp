// Queued loading of the Nano GGUF with four reported milestones (plan section 2.6, speed-up item 21).
//
//   1. process started: the header and all 1,048 tensor descriptions checked (Model's constructor);
//   2. first safe request: the trunk and the card residents are in their places and their contents checked;
//   3. warm: the host tier is in memory and checked; from here a miss must never wait for the SSD;
//   4. steady: promotion has settled (the hit rate of the last 256 tokens no longer rises).
//
// Reads are queued over several threads, each with its own staging buffer, so the SSD sees several requests at once.
// Card-bound data is read with O_DIRECT by default: it is uploaded and then not needed on the host, so it never
// enters the page cache (fixed slots have no host copy, plan 2.4 point 1). The host tier is a mapped file (2.4
// point 5); warming it is a buffered read whose pages stay in the page cache, where the mapping finds them.
//
// Contents are checked on the bytes that were read, before they are used:
//   * BF16 and F32: no NaN or infinity;
//   * MXFP4: no block scale of 0xFF (E8M0's NaN);
//   * the smallest non-zero magnitude of each BF16 matrix is recorded; for the 32 down matrices of the trunk it is
//     the input of the zero-skipping guard (plan 4.4).
// Each check runs on whole elements or blocks: chunks of an MXFP4 tensor are whole expert matrices, chunks of a BF16
// or F32 tensor are whole elements.
#pragma once

#include "model.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <functional>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include <cerrno>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

namespace strata::nano {

using Clock = std::chrono::steady_clock;

struct Milestones {
    Clock::time_point start = Clock::now();
    double bound_s = -1, trunk_on_card_s = -1, first_safe_s = -1, warm_s = -1, steady_s = -1;
    static double since(Clock::time_point t0) { return std::chrono::duration<double>(Clock::now() - t0).count(); }
    void mark_bound() { bound_s = since(start); }
    // Part of milestone 2 only: the trunk is on the card and its hash matches. The first safe request also needs the
    // placement, validated resident experts and a working cold-miss path (plan 2.5).
    void mark_trunk_on_card() { trunk_on_card_s = since(start); }
    void mark_first_safe() { first_safe_s = since(start); }
    // time spent waiting for something outside the loader (the GPU lock) is taken out of every later mark
    void exclude(double seconds) { start += std::chrono::duration_cast<Clock::duration>(std::chrono::duration<double>(seconds)); }
    void mark_warm() { warm_s = since(start); }
    void mark_steady() { steady_s = since(start); }
    std::string report() const {
        auto f = [](double s) { return s < 0 ? std::string("not reached") : std::to_string(s) + " s"; };
        return "process started (header checked): " + f(bound_s) + "\ntrunk on card: " + f(trunk_on_card_s) + "\nfirst safe request: " + f(first_safe_s) +
               "\nwarm: " + f(warm_s) + "\nsteady: " + f(steady_s) + "\n";
    }
};

// Milestone 4: hits are counted per window of 256 tokens; steady is the first window whose rate does not rise
// above the previous window's.
class SteadyDetector {
public:
    explicit SteadyDetector(uint32_t window = 256) : window_(window) {}
    // returns true once, when the steady point is reached
    bool token(uint64_t hits, uint64_t picks) {
        hits_ += hits;
        picks_ += picks;
        if (++tokens_ < window_) return false;
        const double rate = picks_ ? double(hits_) / double(picks_) : 0.0;
        tokens_ = 0; hits_ = 0; picks_ = 0;
        const bool now = !steady_ && have_previous_ && rate <= previous_;
        previous_ = rate;
        have_previous_ = true;
        if (now) steady_ = true;
        return now;
    }
    bool steady() const { return steady_; }

private:
    uint32_t window_;
    uint32_t tokens_ = 0;
    uint64_t hits_ = 0, picks_ = 0;
    double previous_ = 0;
    bool have_previous_ = false, steady_ = false;
};

// What the content checks found for one tensor.
struct TensorCheck {
    uint64_t bad = 0;                                       // NaN or infinity (BF16, F32) or NaN scales (MXFP4)
    float min_nonzero = std::numeric_limits<float>::infinity();   // smallest non-zero magnitude (BF16 only)
    uint64_t bytes = 0;
};

inline float bf16_to_f32(uint16_t h) {
    const uint32_t u = uint32_t(h) << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

// Check one chunk. `data` starts on an element or block boundary of the tensor.
inline void check_chunk(uint32_t type, const uint8_t* data, uint64_t len, TensorCheck& c) {
    c.bytes += len;
    if (type == kBF16) {
        float mn = c.min_nonzero;
        for (uint64_t i = 0; i + 1 < len; i += 2) {
            uint16_t h;
            std::memcpy(&h, data + i, 2);
            if ((h & 0x7f80) == 0x7f80) { ++c.bad; continue; }
            if (h & 0x7fff) mn = std::min(mn, bf16_to_f32(h & 0x7fff));
        }
        c.min_nonzero = mn;
    } else if (type == kF32) {
        for (uint64_t i = 0; i + 3 < len; i += 4) {
            uint32_t u;
            std::memcpy(&u, data + i, 4);
            if ((u & 0x7f800000u) == 0x7f800000u) ++c.bad;
        }
    } else if (type == kMXFP4) {
        for (uint64_t i = 0; i + 16 < len; i += 17)
            if (data[i] == 0xff) ++c.bad;
    }
}

// One contiguous range of the file to be read and handed to a sink.
struct ReadItem {
    const Tensor* tensor = nullptr;   // for the content check; its type decides the chunk grid
    uint64_t offset = 0;              // absolute file offset
    uint64_t bytes = 0;
    uint64_t dest = 0;                // opaque destination for the sink (a device offset, a slot number)
    uint32_t check = 0;               // index into the caller's TensorCheck table
};

// Receives the bytes of an item, chunk by chunk, possibly from several threads at once. `at` is the offset inside
// the item. The data pointer is valid only during the call.
using Sink = std::function<void(const ReadItem&, uint64_t at, const uint8_t* data, uint64_t len)>;

struct ReadStats {
    uint64_t bytes = 0, requests = 0;
    double seconds = 0;
};

// Reads a list of items with `threads` readers. The chunk grid of an item: whole expert matrices for MXFP4 tensors,
// `chunk` bytes otherwise (a multiple of 4). With `direct`, reads use O_DIRECT on 4096-byte aligned windows.
// The checks table must have one entry per distinct ReadItem::check value; entries are updated under a lock.
class QueuedReader {
public:
    QueuedReader(std::string path, int threads = 4, uint64_t chunk = 8ull << 20, bool direct = true)
        : path_(std::move(path)), threads_(threads), chunk_(chunk), direct_(direct) {
        if (threads_ < 1 || chunk_ == 0 || chunk_ % 4096) throw std::runtime_error("reader: bad thread count or chunk size");
        struct stat st {};
        if (::stat(path_.c_str(), &st) != 0) throw std::runtime_error("reader: cannot stat " + path_);
        dev_ = st.st_dev;
        ino_ = st.st_ino;
    }

    ReadStats run(const std::vector<ReadItem>& items, const Sink& sink, std::vector<TensorCheck>& checks) {
        struct Task { size_t item; uint64_t at, len; };
        std::vector<Task> tasks;
        for (size_t i = 0; i < items.size(); ++i) {
            const ReadItem& it = items[i];
            if (it.check >= checks.size()) throw std::runtime_error("reader: check index out of range");
            const uint64_t step = it.tensor && it.tensor->type == kMXFP4 ? Dims::expert_matrix_bytes : chunk_;
            for (uint64_t at = 0; at < it.bytes; at += step) tasks.push_back({i, at, std::min(step, it.bytes - at)});
        }
        std::atomic<size_t> next{0};
        std::atomic<uint64_t> total{0};
        std::mutex check_lock;
        std::string error;
        std::mutex error_lock;
        const auto t0 = Clock::now();
        auto worker = [&] {
            const int fd = ::open(path_.c_str(), O_RDONLY | (direct_ ? O_DIRECT : 0));
            if (fd < 0) { std::lock_guard g(error_lock); error = "cannot open " + path_; return; }
            struct stat st {};
            if (::fstat(fd, &st) != 0 || st.st_dev != dev_ || st.st_ino != ino_) {   // the file named at construction
                ::close(fd);
                std::lock_guard g(error_lock);
                error = path_ + " is no longer the file the reader was made for";
                return;
            }
            const uint64_t cap = std::max<uint64_t>(chunk_, Dims::expert_matrix_bytes) + 2 * 4096;
            void* raw = nullptr;
            if (posix_memalign(&raw, 4096, cap)) { ::close(fd); std::lock_guard g(error_lock); error = "no memory"; return; }
            auto* buf = static_cast<uint8_t*>(raw);
            for (;;) {
                {
                    std::lock_guard g(error_lock);
                    if (!error.empty()) break;
                }
                const size_t k = next.fetch_add(1);
                if (k >= tasks.size()) break;
                const Task& t = tasks[k];
                const ReadItem& it = items[t.item];
                const uint64_t want = it.offset + t.at;
                const uint64_t lo = direct_ ? want / 4096 * 4096 : want;
                const uint64_t hi = direct_ ? (want + t.len + 4095) / 4096 * 4096 : want + t.len;
                uint64_t got = 0;
                bool ok = true;
                while (lo + got < hi) {
                    const ssize_t n = ::pread(fd, buf + got, hi - lo - got, off_t(lo + got));
                    if (n < 0 && errno == EINTR) continue;
                    if (n <= 0) break;      // end of file inside an aligned window is fine if the wanted bytes are in
                    got += uint64_t(n);
                }
                if (lo + got < want + t.len) ok = false;   // a short read is an error, never zeros
                if (!ok) { std::lock_guard g(error_lock); error = "short read at " + std::to_string(want); break; }
                const uint8_t* data = buf + (want - lo);
                bool clean = true;
                if (it.tensor) {
                    TensorCheck local;
                    check_chunk(it.tensor->type, data, t.len, local);
                    std::lock_guard g(check_lock);
                    TensorCheck& c = checks[it.check];
                    c.bad += local.bad;
                    c.bytes += local.bytes;
                    c.min_nonzero = std::min(c.min_nonzero, local.min_nonzero);
                    clean = local.bad == 0;
                }
                if (!clean) continue;     // a chunk that failed its content check is counted, never handed on
                try {
                    sink(it, t.at, data, t.len);
                } catch (const std::exception& e) {
                    std::lock_guard g(error_lock);
                    error = e.what();
                    break;
                }
                total += t.len;
            }
            std::free(raw);
            ::close(fd);
        };
        std::vector<std::thread> pool;
        for (int i = 0; i < threads_; ++i) pool.emplace_back(worker);
        for (auto& th : pool) th.join();
        if (!error.empty()) throw std::runtime_error("reader: " + error);
        ReadStats s;
        s.bytes = total.load();
        s.requests = tasks.size();
        s.seconds = std::chrono::duration<double>(Clock::now() - t0).count();
        return s;
    }

private:
    std::string path_;
    dev_t dev_ = 0;
    ino_t ino_ = 0;
    int threads_;
    uint64_t chunk_;
    bool direct_;
};

// Read items for whole tensors, one check entry per tensor (in the order given).
inline std::vector<ReadItem> whole_tensors(const std::vector<const Tensor*>& ts) {
    std::vector<ReadItem> v;
    for (uint32_t i = 0; i < ts.size(); ++i) v.push_back(ReadItem{ts[i], ts[i]->offset, ts[i]->bytes, 0, i});
    return v;
}

// The trunk: every tensor with Role::Trunk, in file order.
inline std::vector<const Tensor*> trunk_tensors(const Model& m) {
    std::vector<const Tensor*> v;
    for (const Tensor& t : m.tensors())
        if (t.role == Role::Trunk) v.push_back(&t);
    std::sort(v.begin(), v.end(), [](const Tensor* a, const Tensor* b) { return a->offset < b->offset; });
    return v;
}

// The 32 down matrices of the trunk that follow a squared-relu activation (4 dense, 28 shared experts).
inline std::vector<const Tensor*> trunk_down_matrices(const Model& m) {
    std::vector<const Tensor*> v;
    for (const Block& b : m.blocks()) {
        if (b.ffn_down) v.push_back(b.ffn_down);
        if (b.down_shexp) v.push_back(b.down_shexp);
    }
    return v;
}

// Read items for one expert's up and down matrices (both checked into `check`).
inline void expert_items(const Block& b, int expert, uint32_t check, std::vector<ReadItem>& out, uint64_t dest = 0) {
    out.push_back(ReadItem{b.up_exps, Model::expert_offset(*b.up_exps, expert), Dims::expert_matrix_bytes, dest, check});
    out.push_back(ReadItem{b.down_exps, Model::expert_offset(*b.down_exps, expert), Dims::expert_matrix_bytes,
                           dest + Dims::expert_matrix_bytes, check});
}

}  // namespace strata::nano
