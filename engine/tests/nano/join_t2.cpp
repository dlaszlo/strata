// nano-join-t2: the joined Nano token (join.hpp, plan step 6) against a whole-model oracle recording, by teacher
// forcing: rows `from` .. `to`-1 of the recording's tokens, one ID at a time, through all 40 blocks and the output
// step, with no recorded intermediate value injected after the start.
//
// Every row compares, by the recorder's node hash (oracle_rec.cpp; a 64-bit fingerprint), for every block: the
// output streams l_out-b; for recurrent blocks the new state (new_state-b, expanded with +0 rows to 24 x 128 x 128)
// and convolution history (conv_input-b (view)); for attention blocks the normalised read attn_norm-b and the
// attention output kqv_out-b; for routed blocks the picks (ffn_moe_topk-b), weights (ffn_moe_weights_scaled-b),
// the ten unweighted expert results (ffn_moe_down-b) and their sum (ffn_moe_out-b); then result_output, and the
// logits against logits.tsv (seed 0x6c6f67) and its argmax. On the recording's full rows the same tensors are
// compared byte for byte with the recorded bytes, and the first difference is reported with its bits.
//
// Every row must yield exactly 40 l_out, 8 attn_norm, 8 kqv_out, 8 x 3 history rows, 32 new_state, 32 conv_input,
// 28 x 4 routed, one result_output and one logits.tsv comparison, and on a full row every one of them byte for byte
// as well: a missing recorded hash or full-row node is a failure, never a skip.
//
// Long runs go in segments: the locks are held at most --minutes, counted from their acquisition, so model load,
// upload and the closing checkpoint are inside the bound. A segment ends with a checkpoint of the session state
// (--state FILE) only when every row so far was equal; the next one starts with --from at its position.
//
//   nano-join-t2 --model GGUF --rows DIR --from A --to B [--state FILE] [--minutes 9] [--wait-minutes 120]
//                [--device 0] [--cache-gib 16] [--capacity 4096] [--keep-going]
//
// Locks: nano-model.lock and gpu.lock as a pair, both taken without blocking (on a busy GPU lock the model lock is
// released again and the pair retried every 5 s, at most --wait-minutes). Memory: admission needs the planned
// footprint plus 12 GiB available at the start; the 8 GiB floor is enforced while running (expert cache, row reads).
// Exit 0: rows from..to-1 all evaluated and equal; 1: a difference or a launch count off the ledger; 2: usage or run
// error; 75: a resumable partial run (some rows, all equal, checkpoint written); 76: no row evaluated (locks not
// obtained in time, or the bound ran out before the first row); 77: the watchdog ended a segment that overran
// --minutes (nothing saved). --state is required, so every partial run can be resumed.
#include "join.hpp"
#include "trunk_common.hpp"

#include <fcntl.h>
#include <sys/file.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cinttypes>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <map>
#include <memory>
#include <optional>
#include <sstream>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

using namespace strata::nano;

namespace {

enum Stage { kLout, kXatt, kKqv, kHistK, kHistV, kHistIK, kState, kConv, kTopk, kWeights, kDown, kMoeOut, kStages };
const char* const kStageName[kStages] = {"l_out", "attn_norm", "kqv_out", "cache_k", "cache_v", "cache_idx_k",
                                         "new_state", "conv_input", "ffn_moe_topk", "ffn_moe_weights_scaled",
                                         "ffn_moe_down", "ffn_moe_out"};
// the recorded node's operator: names alone are not unique (VIEW and RESHAPE nodes reuse them)
const char* const kStageOp[kStages] = {"ADD", "MUL", "RESHAPE", "SET_ROWS", "SET_ROWS", "SET_ROWS", "VIEW", "VIEW",
                                       "VIEW", "SCALE", "MUL_MAT_ID", "ADD"};
// comparisons per row and stage, then result_output and logits.tsv
constexpr uint64_t kPerRow[kStages + 2] = {40, 8, 8, 8, 8, 8, 32, 32, 28, 28, 28, 28, 1, 1};
std::string node_name(int stage, int b) {
    if (stage == kHistK || stage == kHistV || stage == kHistIK)   // the whole history plane after the row's append
        return std::string(kStageName[stage]) + "_l" + std::to_string(b) + " (view)";
    std::string n = std::string(kStageName[stage]) + "-" + std::to_string(b);
    if (stage == kConv) n += " (view)";
    return n;
}
std::string node_op(int stage) { return stage == kStages ? "MUL_MAT" : kStageOp[stage]; }
const rows::Node& full_node(const rows::Row& r, const std::string& name, const std::string& op) {
    for (const auto& n : r.nodes())
        if (n.name == name && n.op == op) return n;
    throw std::runtime_error("row " + std::to_string(r.row()) + ": no " + op + " node " + name);
}
constexpr int kSlots = kStages * Dims::blocks + 1;   // + result_output
constexpr int kResult = kStages * Dims::blocks;

[[noreturn]] void usage(const std::string& why) {
    std::fprintf(stderr, "nano-join-t2: %s\n", why.c_str());
    std::exit(2);
}

std::vector<int> read_tokens(const std::string& path) {
    std::ifstream in(path);
    if (!in) usage("cannot read " + path);
    std::vector<int> t;
    long long v;
    while (in >> v) {
        if (v < 0 || v >= Dims::vocab) usage("token outside the vocabulary in " + path);
        t.push_back(int(v));
    }
    return t;
}

struct LogitRow {
    uint64_t hash = 0;
    int best = -1;
    bool have = false;
};

std::vector<LogitRow> read_logits(const std::string& path) {
    std::ifstream in(path);
    if (!in) usage("cannot read " + path);
    std::vector<LogitRow> out;
    std::string line;
    while (std::getline(in, line)) {
        int row = 0, best = 0;
        char hex[32];
        if (std::sscanf(line.c_str(), "%d\t%31s\t%d", &row, hex, &best) != 3 || row < 0) usage("malformed line in " + path);
        if (size_t(row) >= out.size()) out.resize(size_t(row) + 1);
        out[size_t(row)] = LogitRow{std::stoull(hex, nullptr, 16), best, true};
    }
    return out;
}

// node hashes of rows [from, to) from nodes.tsv (row, index, name, op, type, shape, hash), first node of a name
std::vector<std::vector<uint64_t>> read_nodes(const std::string& path, int from, int to) {
    std::unordered_map<std::string, int> slot;   // name + '\t' + op
    for (int s = 0; s < kStages; ++s)
        for (int b = 0; b < Dims::blocks; ++b) slot[node_name(s, b) + "\t" + node_op(s)] = s * Dims::blocks + b;
    slot["result_output\tMUL_MAT"] = kResult;
    std::vector<std::vector<uint64_t>> h(size_t(to - from), std::vector<uint64_t>(kSlots, 0));
    std::ifstream in(path);
    if (!in) usage("cannot read " + path);
    std::string line;
    while (std::getline(in, line)) {
        const size_t t1 = line.find('\t');
        if (t1 == std::string::npos) usage("malformed line in " + path);
        const int row = std::atoi(line.c_str());
        if (row < from) continue;
        if (row >= to) break;
        const size_t t2 = line.find('\t', t1 + 1), t3 = line.find('\t', t2 + 1), t4 = line.find('\t', t3 + 1);
        if (t2 == std::string::npos || t3 == std::string::npos || t4 == std::string::npos) usage("malformed line in " + path);
        auto it = slot.find(line.substr(t2 + 1, t4 - t2 - 1));   // name and operator
        if (it == slot.end()) continue;
        const size_t th = line.rfind('\t');
        uint64_t& dst = h[size_t(row - from)][size_t(it->second)];
        if (!dst) dst = std::stoull(line.substr(th + 1), nullptr, 16);
    }
    return h;
}

std::vector<int> full_rows(const std::string& dir) {
    std::ifstream in(dir + "/meta.txt");
    std::string line;
    std::vector<int> out;
    while (std::getline(in, line))
        if (line.rfind("full_rows\t", 0) == 0) {
            std::stringstream ss(line.substr(10));
            std::string c;
            while (std::getline(ss, c, ',')) out.push_back(std::stoi(c));
        }
    if (out.empty()) {   // a recording still in progress: the rows whose full files exist
        for (int r = 0; r < 1 << 16; ++r)
            if (std::ifstream(dir + "/full/" + std::to_string(r) + ".tsv")) out.push_back(r);
    }
    return out;
}

// nano-model.lock and gpu.lock as a pair, in that order, both without blocking: when the GPU lock is busy the model
// lock is released again, so no other Nano job waits behind a holder that itself waits. Retried every 5 s.
struct LockPair {
    int model = -1, gpu = -1;
    static int open_lock(const char* file) {
        const char* rt = std::getenv("XDG_RUNTIME_DIR");
        const std::string path = (rt && *rt ? std::string(rt) : "/run/user/" + std::to_string(getuid())) + "/" + file;
        const int fd = ::open(path.c_str(), O_WRONLY | O_CREAT | O_APPEND | O_CLOEXEC, 0644);
        if (fd < 0) throw std::runtime_error("cannot open " + path);
        return fd;
    }
    bool take(double wait_minutes) {
        model = open_lock("nano-model.lock");
        gpu = open_lock("gpu.lock");
        const auto until = std::chrono::steady_clock::now() + std::chrono::duration<double>(wait_minutes * 60.0);
        for (bool said = false;; said = true) {
            if (flock(model, LOCK_EX | LOCK_NB) == 0) {
                if (flock(gpu, LOCK_EX | LOCK_NB) == 0) {
                    std::fprintf(stderr, "holding nano-model.lock and gpu.lock\n");
                    return true;
                }
                flock(model, LOCK_UN);
            }
            if (std::chrono::steady_clock::now() > until) return false;
            if (!said) std::fprintf(stderr, "waiting for nano-model.lock and gpu.lock (at most %.0f min)\n", wait_minutes);
            std::this_thread::sleep_for(std::chrono::seconds(5));
        }
    }
    ~LockPair() {   // released in the reverse order
        if (gpu >= 0) ::close(gpu);
        if (model >= 0) ::close(model);
    }
};

struct Tally {
    uint64_t compared = 0, differ = 0, missing = 0, bytes_compared = 0, bytes_differ = 0;
};

}  // namespace

int main(int argc, char** argv) {
    std::string model_path, dir, state;
    int from = -1, to = -1, device = 0, capacity = 4096;
    double minutes = 9.0, cache_gib = 16.0, wait_minutes = 120.0;
    bool keep_going = false;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&]() -> std::string { if (i + 1 >= argc) usage("missing value after " + a); return argv[++i]; };
        if (a == "--model") model_path = next();
        else if (a == "--rows") dir = next();
        else if (a == "--from") from = std::stoi(next());
        else if (a == "--to") to = std::stoi(next());
        else if (a == "--state") state = next();
        else if (a == "--minutes") minutes = std::stod(next());
        else if (a == "--wait-minutes") wait_minutes = std::stod(next());
        else if (a == "--device") device = std::stoi(next());
        else if (a == "--cache-gib") cache_gib = std::stod(next());
        else if (a == "--capacity") capacity = std::stoi(next());
        else if (a == "--keep-going") keep_going = true;
        else usage("unknown argument " + a);
    }
    if (model_path.empty() || dir.empty() || from < 0 || to <= from) usage("needs --model, --rows, --from and --to > --from");
    if (!std::isfinite(minutes) || minutes < 1.0 || minutes > 10.0) usage("--minutes must be in 1..10 (segments of at most ten minutes)");
    if (!std::isfinite(wait_minutes) || wait_minutes < 0.0 || wait_minutes > 24 * 60) usage("--wait-minutes must be in 0..1440");
    if (!std::isfinite(cache_gib) || cache_gib < 1.0 || cache_gib > 64.0) usage("--cache-gib must be in 1..64");
    if (state.empty()) usage("needs --state (the checkpoint a later segment resumes from)");
    try {
        const std::vector<int> tokens = read_tokens(dir + "/tokens.txt");
        const std::vector<LogitRow> lg = read_logits(dir + "/logits.tsv");
        if (to > int(tokens.size())) usage("--to beyond the recording's tokens");
        if (to > capacity) usage("--to beyond --capacity");
        {   // the history planes are compared whole: the session's capacity must be the recording's context
            std::ifstream meta(dir + "/meta.txt");
            std::string line;
            int ctx = -1;
            while (std::getline(meta, line))
                if (line.rfind("ctx\t", 0) == 0) ctx = std::stoi(line.substr(4));
            if (ctx != capacity) usage("--capacity must equal the recording's ctx (" + std::to_string(ctx) + ")");
        }
        std::fprintf(stderr, "reading node hashes of rows %d..%d\n", from, to - 1);
        const auto nodes = read_nodes(dir + "/nodes.tsv", from, to);
        const std::vector<int> fulls = full_rows(dir);
        std::fprintf(stderr, "%zu full rows in the recording\n", fulls.size());

        LockPair locks;
        if (!locks.take(wait_minutes)) {
            std::printf("nano-join-t2: no row evaluated: the lock pair was not free within %.1f minutes\n", wait_minutes);
            return 76;
        }
        // the segment's clock starts at the acquisition: model binding, upload and the closing checkpoint are inside
        const auto t0 = std::chrono::steady_clock::now();
        const auto deadline = t0 + std::chrono::duration<double>(minutes * 60.0 - 30.0);
        // the hard bound, independent of the row loop: a hang anywhere (load, a kernel, a read) ends the process
        std::thread([minutes] {
            std::this_thread::sleep_for(std::chrono::duration<double>(minutes * 60.0));
            std::fprintf(stderr, "nano-join-t2: watchdog: the %.1f-minute bound since the locks ran out\n", minutes);
            std::fflush(stderr);
            std::_Exit(77);
        }).detach();
        Model m(model_path);
        // admission: untouched memory (MemAvailable minus the model file's resident pages, which the mapping can
        // reach) must hold the planned footprint (expert cache, one weight tensor, one full row) and 12 GiB beside it.
        // The expert cache shrinks to fit when it must (at least one routed block's worth).
        const int fd = ::open(model_path.c_str(), O_RDONLY | O_CLOEXEC);
        if (fd < 0) usage("cannot open " + model_path);
        struct Fd { int fd; ~Fd() { ::close(fd); } } fd_guard{fd};
        {
            // the model's clean page cache is dropped first (this process holds the model lock: no other Nano job
            // reads it now), so pages earlier runs left behind do not count against this one
            ::posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
            uint64_t mapped = 0;
            for (const Tensor& t : m.tensors()) mapped += resident_bytes(m.data(t), t.bytes);
            const int64_t q = Guard::quantity(read_meminfo(), mapped);
            const int64_t fixed = int64_t(3 * kGiB), room = q - fixed - int64_t(12 * kGiB);
            const uint64_t want = uint64_t(cache_gib * double(1ull << 30));
            if (room < int64_t(1 * kGiB))
                throw std::runtime_error("admission: " + std::to_string(q >> 20) + " MiB untouched (model pages " +
                                         std::to_string(mapped >> 20) + " MiB counted as used), needs 3 GiB + 1 GiB cache + 12 GiB");
            if (int64_t(want) > room) {
                cache_gib = double(room) / double(1ull << 30);
                std::fprintf(stderr, "admission: expert cache %.2f GiB (asked %.2f)\n", cache_gib, double(want) / double(1ull << 30));
            }
        }
        std::vector<uint8_t> wbuf;
        auto fetch = [&](const std::string& name, uint64_t bytes) -> const uint8_t* {
            const Tensor* t = m.find(name);
            if (!t || t->bytes != bytes) throw std::runtime_error("fetch: " + name);
            wbuf.resize(bytes);
            if (!m.file().pread_at(t->offset, wbuf.data(), bytes)) throw std::runtime_error("short read of " + name);
            ::posix_fadvise(fd, off_t(t->offset), off_t(bytes), POSIX_FADV_DONTNEED);   // no model page stays cached
            return wbuf.data();
        };
        join::Options opt;
        opt.device = device;
        opt.capacity = capacity;
        opt.expert_cache_bytes = uint64_t(cache_gib * double(1ull << 30));
        join::Session s(m, fetch, opt);
        std::vector<uint8_t>().swap(wbuf);
        const auto t_up = std::chrono::steady_clock::now();
        std::fprintf(stderr, "trunk on card %d after %.1f s\n", device, std::chrono::duration<double>(t_up - t0).count());
        if (from > 0) {
            s.load(state, tokens.data(), from);
            if (s.position() != from) usage("the checkpoint is at position " + std::to_string(s.position()));
        }

        Tally tally[kStages + 2];   // + result_output, + logits.tsv
        bool first_reported = false;
        std::string first;
        auto note = [&](const std::string& what) {
            if (!first_reported) { first = what; first_reported = true; std::fprintf(stderr, "FIRST DIFFERENCE %s\n", what.c_str()); }
        };
        std::vector<float> logits(Dims::vocab);
        std::vector<uint8_t> hbuf;
        int p = from;
        unsigned long long launch_bad = 0, count_bad = 0;
        int fulls_done = 0;
        for (; p < to; ++p) {
            if (std::chrono::steady_clock::now() > deadline) break;
            std::unique_ptr<rows::Row> full;
            if (std::find(fulls.begin(), fulls.end(), p) != fulls.end())
                full = std::make_unique<rows::Row>(dir, p, [&](uint64_t n) {
                    if (s.untouched() - int64_t(n) < int64_t(8 * kGiB))
                        throw std::runtime_error("memory floor: a full row would leave less than 8 GiB untouched");
                });
            const auto& want = nodes[size_t(p - from)];
            // compares host bytes with the recorded hash (and the full row's bytes)
            auto cmp = [&](int stage, int b, const void* got, size_t n, uint64_t type) {
                Tally& t = tally[stage];
                const int slot = stage == kStages ? kResult : stage * Dims::blocks + b;
                const uint64_t w = want[size_t(slot)];
                const std::string name = stage == kStages ? "result_output" : node_name(stage, b);
                if (!w) {
                    ++t.missing;
                    note("row " + std::to_string(p) + " block " + std::to_string(b) + " " + name + ": no recorded hash");
                    return;
                }
                ++t.compared;
                const uint64_t h = rows::hash_bytes(got, n, 0x6e616e6f ^ type);
                if (h != w) {
                    ++t.differ;
                    char buf[256];
                    std::snprintf(buf, sizeof buf, "row %d block %d %s: hash %016" PRIx64 " want %016" PRIx64, p, b,
                                  name.c_str(), h, w);
                    note(buf);
                }
                if (full) {
                    const rows::Node& nd = full_node(*full, name, node_op(stage));
                    if (nd.bytes != n) throw std::runtime_error("row " + std::to_string(p) + " " + name + ": size differs");
                    t.bytes_compared += n;
                    const uint8_t* a = static_cast<const uint8_t*>(got);
                    const uint8_t* e = full->bytes(nd);
                    if (std::memcmp(a, e, n) != 0) {
                        size_t k = 0;
                        while (std::memcmp(a + 4 * k, e + 4 * k, 4) == 0) ++k;
                        uint32_t ga, ea;
                        std::memcpy(&ga, a + 4 * k, 4);
                        std::memcpy(&ea, e + 4 * k, 4);
                        size_t nd_ = 0;
                        for (size_t q = 0; q + 4 <= n; q += 4) nd_ += std::memcmp(a + q, e + q, 4) != 0;
                        t.bytes_differ += nd_;
                        char buf[256];
                        std::snprintf(buf, sizeof buf, "row %d block %d %s: %zu of %zu words differ, first at %zu: %08x want %08x",
                                      p, b, name.c_str(), nd_, n / 4, k, ga, ea);
                        note(buf);
                    }
                }
            };
            auto probe = [&](const join::BlockView& v) {
                const int b = v.block;
                std::vector<float> f(9216);
                s.get(f.data(), v.streams, 9216 * 4);
                cmp(kLout, b, f.data(), 9216 * 4, 0);
                if (v.state) {
                    std::vector<float> st(24 * 64 * 128), ex(24 * 128 * 128, 0.0f);
                    s.get(st.data(), v.state, st.size() * 4);
                    for (int h = 0; h < 24; ++h)
                        std::memcpy(ex.data() + size_t(h) * 128 * 128, st.data() + size_t(h) * 64 * 128, 64 * 128 * 4);
                    cmp(kState, b, ex.data(), ex.size() * 4, 0);
                    std::vector<float> cv(16896 * 3);
                    s.get(cv.data(), v.conv, cv.size() * 4);
                    cmp(kConv, b, cv.data(), cv.size() * 4, 0);
                }
                if (v.x_att) {
                    std::vector<float> x(3072), a(4096);
                    s.get(x.data(), v.x_att, 3072 * 4);
                    cmp(kXatt, b, x.data(), 3072 * 4, 0);
                    s.get(a.data(), v.att, 4096 * 4);
                    cmp(kKqv, b, a.data(), 4096 * 4, 0);
                    // the whole F16 planes (the recorder's SET_ROWS views): the new row and every older one
                    const size_t c = size_t(v.hist_capacity);
                    std::vector<uint16_t> hk(c * 256), hv(c * 256), hi(c * 128);
                    s.get(hk.data(), v.hist_k, hk.size() * 2);
                    s.get(hv.data(), v.hist_v, hv.size() * 2);
                    s.get(hi.data(), v.hist_ik, hi.size() * 2);
                    cmp(kHistK, b, hk.data(), hk.size() * 2, 1);
                    cmp(kHistV, b, hv.data(), hv.size() * 2, 1);
                    cmp(kHistIK, b, hi.data(), hi.size() * 2, 1);
                }
                if (v.routed >= 0) {
                    cmp(kTopk, b, v.picks, 40, 26);
                    cmp(kWeights, b, v.weights, 40, 0);
                    cmp(kDown, b, v.expert_out, 10 * 768 * 4, 0);
                    std::vector<float> ms(768);
                    s.get(ms.data(), v.moe_sum, 768 * 4);
                    cmp(kMoeOut, b, ms.data(), 768 * 4, 0);
                }
            };
            uint64_t before[kStages + 2], fb[kStages + 2];
            for (int k = 0; k < kStages + 2; ++k) { before[k] = tally[k].compared; fb[k] = tally[k].bytes_compared; }
            s.step(tokens[size_t(p)], logits.data(), probe);
            cmp(kStages, Dims::blocks - 1, logits.data(), logits.size() * 4, 0);
            Tally& tl = tally[kStages + 1];
            if (size_t(p) < lg.size() && lg[size_t(p)].have) {
                ++tl.compared;
                const uint64_t h = rows::hash_bytes(logits.data(), logits.size() * 4, 0x6c6f67);
                int best = 0;
                for (int i = 1; i < Dims::vocab; ++i) if (logits[size_t(i)] > logits[size_t(best)]) best = i;
                if (h != lg[size_t(p)].hash || best != lg[size_t(p)].best) {
                    ++tl.differ;
                    char buf[160];
                    std::snprintf(buf, sizeof buf, "row %d logits.tsv: hash %016" PRIx64 " argmax %d, want %016" PRIx64 " argmax %d",
                                  p, h, best, lg[size_t(p)].hash, lg[size_t(p)].best);
                    note(buf);
                }
            } else {
                ++tl.missing;
                note("row " + std::to_string(p) + ": no logits.tsv line");
            }
            // the per-row tally: every comparison happened (a missing hash counts as a failure), and on a full row
            // every tensor was compared byte for byte too
            {
                bool ok = true;
                for (int k = 0; k < kStages + 2; ++k) {
                    if (tally[k].compared - before[k] != kPerRow[k]) ok = false;
                    if (full && k <= kStages && tally[k].bytes_compared == fb[k]) ok = false;
                }
                if (!ok) {
                    ++count_bad;
                    note("row " + std::to_string(p) + ": comparisons missing (recorded hash or full-row node)");
                }
                if (full) ++fulls_done;
            }
            const unsigned long long want_launches = 350ull + (p + 1 > Dims::idx_top_k ? 8 : 0);
            if (s.launches() != want_launches) {
                ++launch_bad;
                std::fprintf(stderr, "row %d: %llu card launches, the ledger says %llu\n", p, s.launches(), want_launches);
            }
            if (p % 64 == 0 || full)
                std::fprintf(stderr, "row %d done (%.1f s)%s\n", p,
                             std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(), full ? " full" : "");
            if ((first_reported || launch_bad) && !keep_going) { ++p; break; }
        }
        const int evaluated = p - from;
        const bool clean = !first_reported && !launch_bad && !count_bad;
        // the checkpoint only ever advances over rows that were all equal
        if (clean && evaluated > 0) {
            if (s.untouched() - int64_t(64ull << 20) < int64_t(8 * kGiB))   // the checkpoint's buffer (56 MiB at 2,401 rows)
                throw std::runtime_error("memory floor: no room for the checkpoint");
            s.save(state, tokens.data());
        }
        const join::Session::Stats st = s.stats();
        std::printf("nano-join-t2 rows %d..%d of %s (stopped at %d)\n", from, p - 1, dir.c_str(), p);
        for (int k = 0; k < kStages + 2; ++k) {
            const char* nm = k < kStages ? kStageName[k] : k == kStages ? "result_output" : "logits.tsv";
            std::printf("  %-24s compared %8" PRIu64 "  differ %6" PRIu64 "  missing %6" PRIu64 "  full-row words %10" PRIu64 " differ %" PRIu64 "\n",
                        nm, tally[k].compared, tally[k].differ, tally[k].missing, tally[k].bytes_compared / 4, tally[k].bytes_differ);
        }
        std::printf("  launches per row: 350 + 8 I as the ledger says, %llu rows otherwise\n", launch_bad);
        std::printf("  router ties replayed %" PRIu64 "; experts: %" PRIu64 " hits, %" PRIu64 " misses, %.2f GiB read, %.2f GiB cached\n",
                    st.ties, st.expert_hits, st.expert_misses, double(st.expert_bytes_read) / double(1ull << 30),
                    double(st.expert_cached_bytes) / double(1ull << 30));
        std::printf("  trunk norm redos %" PRIu64 ", down redos %" PRIu64 "\n", st.trunk_norm_redos, st.trunk_down_redos);
        std::printf("  rows with a comparison count off the per-row tally %llu, full rows checked %d\n", count_bad, fulls_done);
        if (first_reported) std::printf("  FIRST DIFFERENCE %s\n", first.c_str());
        if (!clean) { std::printf("  FAIL\n"); return 1; }
        if (evaluated == 0) { std::printf("  NO ROW EVALUATED (the bound ran out before the first row)\n"); return 76; }
        if (p < to) {
            std::printf("  PARTIAL: rows %d..%d equal; continue with --from %d --state %s\n", from, p - 1, p, state.c_str());
            return 75;
        }
        std::printf("  ALL EQUAL (rows %d..%d complete)\n", from, to - 1);
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "nano-join-t2: %s\n", e.what());
        return 2;
    }
}
