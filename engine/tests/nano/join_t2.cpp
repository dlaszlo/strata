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
// Long runs go in segments (the model lock is held at most --minutes): a segment ends with a checkpoint of the
// session state (--state FILE), and the next one starts with --from at the checkpoint's position.
//
//   nano-join-t2 --model GGUF --rows DIR --from A --to B [--state FILE] [--minutes 9] [--device 0]
//                [--cache-gib 16] [--capacity 4096] [--keep-going]
//
// Locks: nano-model.lock, then gpu.lock (both held by this process for the segment). Exit 0: every comparison
// equal; 1: a difference; 2: usage or a run error.
#include "join.hpp"
#include "trunk_common.hpp"

#include <algorithm>
#include <chrono>
#include <cinttypes>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <map>
#include <memory>
#include <optional>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

using namespace strata::nano;

namespace {

enum Stage { kLout, kXatt, kKqv, kState, kConv, kTopk, kWeights, kDown, kMoeOut, kStages };
const char* const kStageName[kStages] = {"l_out", "attn_norm", "kqv_out", "new_state", "conv_input", "ffn_moe_topk",
                                         "ffn_moe_weights_scaled", "ffn_moe_down", "ffn_moe_out"};
std::string node_name(int stage, int b) {
    std::string n = std::string(kStageName[stage]) + "-" + std::to_string(b);
    if (stage == kConv) n += " (view)";
    return n;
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
    std::unordered_map<std::string, int> slot;
    for (int s = 0; s < kStages; ++s)
        for (int b = 0; b < Dims::blocks; ++b) slot[node_name(s, b)] = s * Dims::blocks + b;
    slot["result_output"] = kResult;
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
        const size_t t2 = line.find('\t', t1 + 1), t3 = line.find('\t', t2 + 1);
        if (t2 == std::string::npos || t3 == std::string::npos) usage("malformed line in " + path);
        auto it = slot.find(line.substr(t2 + 1, t3 - t2 - 1));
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

struct Tally {
    uint64_t compared = 0, differ = 0, missing = 0, bytes_compared = 0, bytes_differ = 0;
};

}  // namespace

int main(int argc, char** argv) {
    std::string model_path, dir, state;
    int from = -1, to = -1, device = 0, capacity = 4096;
    double minutes = 9.0, cache_gib = 16.0;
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
        else if (a == "--device") device = std::stoi(next());
        else if (a == "--cache-gib") cache_gib = std::stod(next());
        else if (a == "--capacity") capacity = std::stoi(next());
        else if (a == "--keep-going") keep_going = true;
        else usage("unknown argument " + a);
    }
    if (model_path.empty() || dir.empty() || from < 0 || to <= from) usage("needs --model, --rows, --from and --to > --from");
    if (from > 0 && state.empty()) usage("--from > 0 needs --state (the previous segment's checkpoint)");
    try {
        const std::vector<int> tokens = read_tokens(dir + "/tokens.txt");
        const std::vector<LogitRow> lg = read_logits(dir + "/logits.tsv");
        if (to > int(tokens.size())) usage("--to beyond the recording's tokens");
        if (to > capacity) usage("--to beyond --capacity");
        std::fprintf(stderr, "reading node hashes of rows %d..%d\n", from, to - 1);
        const auto nodes = read_nodes(dir + "/nodes.tsv", from, to);
        const std::vector<int> fulls = full_rows(dir);
        std::fprintf(stderr, "%zu full rows in the recording\n", fulls.size());

        t3::RuntimeLock model_lock("nano-model.lock");
        t3::RuntimeLock gpu_lock("gpu.lock");
        const auto t0 = std::chrono::steady_clock::now();
        t3::require_floor(uint64_t(cache_gib * double(1ull << 30)) + 2 * kGiB, "at start");
        Model m(model_path);
        std::vector<uint8_t> wbuf;
        auto fetch = [&](const std::string& name, uint64_t bytes) -> const uint8_t* {
            const Tensor* t = m.find(name);
            if (!t || t->bytes != bytes) throw std::runtime_error("fetch: " + name);
            wbuf.resize(bytes);
            if (!m.file().pread_at(t->offset, wbuf.data(), bytes)) throw std::runtime_error("short read of " + name);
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
            s.load(state);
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
        unsigned long long launch_bad = 0;
        const auto deadline = t0 + std::chrono::duration<double>(minutes * 60.0);
        for (; p < to; ++p) {
            if (std::chrono::steady_clock::now() > deadline) break;
            std::unique_ptr<rows::Row> full;
            if (std::find(fulls.begin(), fulls.end(), p) != fulls.end())
                full = std::make_unique<rows::Row>(dir, p, [](uint64_t n) { t3::require_floor(n, "before a full row"); });
            const auto& want = nodes[size_t(p - from)];
            // compares host bytes with the recorded hash (and the full row's bytes)
            auto cmp = [&](int stage, int b, const void* got, size_t n, uint64_t type) {
                Tally& t = tally[stage];
                const int slot = stage == kStages ? kResult : stage * Dims::blocks + b;
                const uint64_t w = want[size_t(slot)];
                const std::string name = stage == kStages ? "result_output" : node_name(stage, b);
                if (!w) { ++t.missing; return; }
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
                    const rows::Node& nd = full->named(name);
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
            }
            const unsigned long long want_launches = 350ull + (p + 1 > Dims::idx_top_k ? 8 : 0);
            if (s.launches() != want_launches) {
                ++launch_bad;
                std::fprintf(stderr, "row %d: %llu card launches, the ledger says %llu\n", p, s.launches(), want_launches);
            }
            if (p % 64 == 0 || full)
                std::fprintf(stderr, "row %d done (%.1f s)%s\n", p,
                             std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(), full ? " full" : "");
            if (first_reported && !keep_going) { ++p; break; }
        }
        if (!state.empty() && !(first_reported && !keep_going)) s.save(state);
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
        if (p < to && !first_reported) std::printf("  segment ended by --minutes; continue with --from %d --state %s\n", p, state.c_str());
        if (first_reported) std::printf("  FIRST DIFFERENCE %s\n", first.c_str());
        else std::printf("  ALL EQUAL\n");
        return first_reported || launch_bad ? 1 : 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "nano-join-t2: %s\n", e.what());
        return 2;
    }
}
