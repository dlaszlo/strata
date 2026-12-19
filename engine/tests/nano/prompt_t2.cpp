// nano-prompt-t2: the prompt paths (prompt.hpp, plan step 9) against a whole-model oracle recording (T2) and against
// the token step of the same engine (T4).
//
// T2 (default): rows `from` .. `to`-1 of the recording's tokens are read in calls of at most --batch rows through the
// chosen path (--path short|medium|long|auto); every call ends at a full row of the recording, so each full row is
// the last row of a call. For every row and block the probe's views give the same tensors nano-join-t2 compares, by
// the recorder's node hash and on full rows byte for byte: l_out, attn_norm, kqv_out, the three history planes (the
// rows up to this row, the rest zero, as the token step leaves them), router picks and weights, the ten expert
// results, ffn_moe_out. The recurrent state and convolution history exist only after the last row a view covers, so
// they are compared there (every call's last row at least); result_output and logits.tsv at every call's last row.
// A missing recorded hash or full-row node is a failure, never a skip. The session runs the oracle's plain expert
// arithmetic (the test mode of plan 4.2); the recording's context must be --capacity.
//
// T4 (--t4): the same rows twice from the same start: first through join::Session::step one at a time, keeping at
// every call boundary the logits and a hash of every recurrent state and history plane; then, after reset or load,
// through the prompt path; both must be equal at every boundary. --blocksum runs the session in production
// block-sum arithmetic (T4 only); the medium and long paths then compute the tiles' experts on card 0.
//
// T4 runs per call: the token step over the call's rows from a snapshot, back to the snapshot, then the prompt path
// over the same rows; a call starts only while such a pair still fits the bound, and the last verified boundary is
// saved to --state. A block-sum medium or long run must have computed every expert on card 0.
//
// Inside a call, after every short pass or span, the whole state must equal the token step's at that position.
// --handoff: after every call, the next token on the fused schedule and on the control (both from the prompt path's
// state) must give the same logits and states.
//
// T11 (--t11 N [--t11-at stage|pass|tile|route], with --t4; stage needs --blocksum and a medium or long path): the
// prompt call that reaches the N-th fault point of that kind must fail with exactly the injected reason; the broken session must then
// refuse a prompt call, a step, a checkpoint and a snapshot; after restore() the same call must equal the token step.
//
//   nano-prompt-t2 --model GGUF --rows DIR (--from A | --resume) --to B --state FILE [--path P] [--batch N]
//                  [--tile N] [--span N] [--attn-rows N] [--t4] [--blocksum|--plain-card] [--t11 N] [--t11-at P] [--t11-stop] [--handoff] [--minutes 8] [--wait-minutes 120]
//                  [--device 0] [--cache-gib 16] [--capacity 4096] [--keep-going]
//
// Locks and segments as nano-join-t2: the pair (nano-model.lock, then gpu.lock) without blocking, retried; at most
// --minutes from acquisition, the watchdog included; a clean segment ends with a checkpoint in --state.
// Exit 0 all equal and complete; 1 a difference; 2 usage or run error; 75 partial (resume); 76 nothing evaluated;
// 77 watchdog.
#include "join.hpp"
#include "join_parts.hpp"
#include "locks.hpp"
#include "prompt.hpp"
#include "trunk_common.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cinttypes>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <map>
#include <memory>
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
const char* const kStageOp[kStages] = {"ADD", "MUL", "RESHAPE", "SET_ROWS", "SET_ROWS", "SET_ROWS", "VIEW", "VIEW",
                                       "VIEW", "SCALE", "MUL_MAT_ID", "ADD"};
// comparisons per row and stage (state and conv: per view end), then result_output and logits.tsv (per call end)
constexpr uint64_t kPerRow[kStages] = {40, 8, 8, 8, 8, 8, 0, 0, 28, 28, 28, 28};
std::string node_name(int stage, int b) {
    if (stage == kHistK || stage == kHistV || stage == kHistIK) return std::string(kStageName[stage]) + "_l" + std::to_string(b) + " (view)";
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
constexpr int kSlots = kStages * Dims::blocks + 1;
constexpr int kResult = kStages * Dims::blocks;

[[noreturn]] void usage(const std::string& why) {
    std::fprintf(stderr, "nano-prompt-t2: %s\n", why.c_str());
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
std::vector<std::vector<uint64_t>> read_nodes(const std::string& path, int from, int to) {
    std::unordered_map<std::string, int> slot;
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
        auto it = slot.find(line.substr(t2 + 1, t4 - t2 - 1));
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
    return out;
}

// the recorder's hash (trunk_rows.hpp hash_bytes) of a whole plane whose rows from `rows_used` on are zero, from the
// state after the used part: every remaining 8-byte word is a zero, then the closing word of a length that is a
// multiple of 8
uint64_t hash_zero_tail(uint64_t h, size_t zero_bytes) {
    for (size_t i = 0; i < zero_bytes; i += 8) h = rows::mix(h, 0);
    return rows::mix(h, 0);
}

struct Tally {
    uint64_t compared = 0, differ = 0, missing = 0, bytes_compared = 0, bytes_differ = 0;
};

void dget(void* h, const void* d, size_t n) {
    if (cudaMemcpy(h, d, n, cudaMemcpyDeviceToHost) != cudaSuccess) throw std::runtime_error("copy from card");
}

prompt::Path parse_path(const std::string& s) {
    if (s == "auto") return prompt::Path::Auto;
    if (s == "short") return prompt::Path::Short;
    if (s == "medium") return prompt::Path::Medium;
    if (s == "long") return prompt::Path::Long;
    usage("--path must be auto, short, medium or long");
}

// T4: a fingerprint of everything a step leaves: the 32 recurrent states and convolution histories, and the history
// rows below the position of the 8 attention blocks (read through probes is not possible here: the planes and states
// come from the session's parts)
uint64_t state_hash(join::Session& s) {
    const join::Parts P = s.parts();
    uint64_t h = 0x74345f73;
    std::vector<uint8_t> buf;
    auto add = [&](const void* d, size_t n) {
        buf.resize(n);
        dget(buf.data(), d, n);
        h = rows::hash_bytes(buf.data(), n, h);
    };
    if (cudaDeviceSynchronize() != cudaSuccess) throw std::runtime_error("sync");
    for (int i = 0; i < 32; ++i) {
        add(P.rec[i].conv, 16896ull * 3 * 4);
        add(P.rec[i].state, 24ull * 64 * 128 * 4);
    }
    const size_t pos = size_t(*P.pos);
    for (int a = 0; a < 8; ++a)
        if (pos) {
            add(P.hist[a].k, pos * 256 * 2);
            add(P.hist[a].v, pos * 256 * 2);
            add(P.hist[a].ik, pos * 128 * 2);
        }
    return h;
}

}  // namespace

int main(int argc, char** argv) {
    std::string model_path, dir, state;
    int from = -1, to = -1, device = 0, capacity = 4096, batch = 64, t11 = 0;
    std::string t11_at = "stage";
    bool handoff = false, t11_stop = false;
    double minutes = 8.0, cache_gib = 16.0, wait_minutes = 120.0;
    bool keep_going = false, resume = false, t4 = false, blocksum = false, plain_card = false;
    prompt::Options popt;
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
        else if (a == "--batch") batch = std::stoi(next());
        else if (a == "--path") popt.path = parse_path(next());
        else if (a == "--t11") t11 = std::stoi(next());
        else if (a == "--t11-at") t11_at = next();
        else if (a == "--handoff") handoff = true;
        else if (a == "--t11-stop") t11_stop = true;
        else if (a == "--tile") popt.tile = std::stoi(next());
        else if (a == "--span") popt.span = std::stoi(next());
        else if (a == "--attn-rows") popt.attn_rows = std::stoi(next());
        else if (a == "--short-max") popt.short_max = std::stoi(next());
        else if (a == "--t4") t4 = true;
        else if (a == "--blocksum") blocksum = true;
        else if (a == "--plain-card") plain_card = true;
        else if (a == "--keep-going") keep_going = true;
        else if (a == "--resume") resume = true;
        else usage("unknown argument " + a);
    }
    if (resume) {
        if (from >= 0) usage("--resume takes the position from --state; no --from");
        if (state.empty()) usage("--resume needs --state");
        try { from = join::Session::checkpoint_position(state); } catch (const std::exception& e) { usage(e.what()); }
        std::fprintf(stderr, "resuming at position %d\n", from);
    }
    if (model_path.empty() || dir.empty() || from < 0 || to <= from) usage("needs --model, --rows, --from (or --resume) and --to > --from");
    if (!std::isfinite(minutes) || minutes < 1.0 || minutes > 10.0) usage("--minutes must be in 1..10");
    if (!std::isfinite(wait_minutes) || wait_minutes < 0.0 || wait_minutes > 24 * 60) usage("--wait-minutes must be in 0..1440");
    if (!std::isfinite(cache_gib) || cache_gib < 1.0 || cache_gib > 64.0) usage("--cache-gib must be in 1..64");
    if (batch < 1) usage("--batch must be positive");
    if (blocksum && plain_card) usage("choose one arithmetic");
    if (blocksum && !t4) usage("--blocksum is a T4 setting (the oracle's experts are plain)");
    if (t11 < 0 || (t11 && !t4)) usage("--t11 N needs --t4");
    if (t11_at != "stage" && t11_at != "pass" && t11_at != "tile" && t11_at != "route")
        usage("--t11-at must be stage, pass, tile or route");
    if (t11 && t11_at == "stage" && !blocksum && !plain_card) usage("--t11-at stage needs --blocksum or --plain-card");
    if (plain_card && handoff) usage("--handoff needs a fused schedule, unavailable in plain-card");
    if (handoff && !t4) usage("--handoff is a T4 setting");
    if (t11_stop && !t11) usage("--t11-stop needs --t11 N");
    if (state.empty()) usage("needs --state");
    try {
        const std::vector<int> tokens = read_tokens(dir + "/tokens.txt");
        const std::vector<LogitRow> lg = read_logits(dir + "/logits.tsv");
        if (to > int(tokens.size())) usage("--to beyond the recording's tokens");
        if (to > capacity) usage("--to beyond --capacity");
        if (!t4) {
            std::ifstream meta(dir + "/meta.txt");
            std::string line;
            int ctx = -1;
            while (std::getline(meta, line))
                if (line.rfind("ctx\t", 0) == 0) ctx = std::stoi(line.substr(4));
            if (ctx != capacity) usage("--capacity must equal the recording's ctx (" + std::to_string(ctx) + ")");
        }
        std::vector<std::vector<uint64_t>> nodes;
        std::vector<int> fulls;
        if (!t4) {
            std::fprintf(stderr, "reading node hashes of rows %d..%d\n", from, to - 1);
            nodes = read_nodes(dir + "/nodes.tsv", from, to);
            fulls = full_rows(dir);
            if (fulls.empty()) usage("the recording lists no full rows (meta.txt full_rows)");
        }
        // the call boundaries: at most --batch rows, every full row the last row of its call
        std::vector<int> ends;
        for (int p = from; p < to;) {
            int e = std::min(to, p + batch);
            for (int f : fulls)
                if (f >= p && f < e) { e = f + 1; break; }
            ends.push_back(e);
            p = e;
        }

        locks::Pair locks;
        if (!locks.take(wait_minutes)) {
            std::printf("nano-prompt-t2: no row evaluated: the lock pair was not free within %.1f minutes\n", wait_minutes);
            return 76;
        }
        const auto t0 = std::chrono::steady_clock::now();
        const auto deadline = t0 + std::chrono::duration<double>(minutes * 60.0 - 30.0);
        std::thread([minutes] {
            std::this_thread::sleep_for(std::chrono::duration<double>(minutes * 60.0));
            std::fprintf(stderr, "nano-prompt-t2: watchdog: the %.1f-minute bound since the locks ran out\n", minutes);
            std::fflush(stderr);
            std::_Exit(77);
        }).detach();
        Model m(model_path);
        const uint64_t cache_bytes = join::admit(m, uint64_t(cache_gib * double(1ull << 30)), 3 * kGiB);
        auto fetch = join::pread_fetch(m);
        join::Options opt;
        opt.device = device;
        opt.capacity = capacity;
        opt.expert_cache_bytes = cache_bytes;
        opt.arith = plain_card ? join::kPlainCard : blocksum ? join::kBlockSum : join::kPlain;
        if (plain_card) std::puts("nano-prompt-t2 plain-card");
        join::Session s(m, fetch, opt);
        fetch = {};
        std::fprintf(stderr, "trunk on card %d after %.1f s\n", device,
                     std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
        if (from > 0) {
            s.load(state, tokens.data(), from);
            if (s.position() != from) usage("the checkpoint is at position " + std::to_string(s.position()));
        }
        // T11: the reader's N-th fault point throws (armed only for the injected pass)
        bool armed = false, fault_reached = false;
        int fault_n = 0;
        std::string last_point;
        if (t11) popt.fault = [&](const char* where) {
            last_point = where;
            if (!t11_stop && armed && where == t11_at && ++fault_n == t11) {
                fault_reached = true;
                throw std::runtime_error(std::string("T11 injected fault at ") + where);
            }
        };
        if (t11 && t11_stop) popt.stop = [&] {   // STOP asked at the N-th point of the kind
            if (armed && last_point == t11_at && ++fault_n == t11) {
                fault_reached = true;
                return true;
            }
            return false;
        };
        // T4 boundaries inside a call (after each short pass or span): the token step's state hash there
        std::map<int, uint64_t> want_b;
        int call_end = 0;
        uint64_t boundary_checks = 0, boundary_differ = 0, boundary_failed = 0;
        if (t4) popt.boundary = [&](int pos) {
            if (pos >= call_end) return;   // the call's end is compared after the call
            const auto it = want_b.find(pos);
            if (it == want_b.end()) {
                std::fprintf(stderr, "T4: boundary at %d not expected\n", pos);
                ++boundary_differ;
                return;
            }
            ++boundary_checks;
            if (state_hash(s) != it->second) {
                std::fprintf(stderr, "T4 DIFFERENCE at the inner boundary %d (state)\n", pos);
                ++boundary_differ;
            }
        };
        prompt::Reader reader(s, popt);
        std::vector<float> logits(Dims::vocab);

        if (t4) {
            // Per call, a complete pair: the token step over the call's rows from a snapshot (the logits and state
            // hashes at the call's end), back to the snapshot, then the prompt path over the same rows; both must be
            // equal. A call starts only while a pair like the last one still fits the bound; the last verified
            // boundary is saved as the checkpoint (also when the bound ends the segment).
            prompt::Reader::Stats sum;   // counters of the successful prompt calls only
            auto add_stats = [&](const prompt::Reader::Stats& a, const prompt::Reader::Stats& b) {
                sum.passes += b.passes - a.passes;
                sum.spans += b.spans - a.spans;
                sum.tiles += b.tiles - a.tiles;
                sum.staged_experts += b.staged_experts - a.staged_experts;
                sum.staged_bytes += b.staged_bytes - a.staged_bytes;
                sum.card_expert_pairs += b.card_expert_pairs - a.card_expert_pairs;
                sum.host_expert_pairs += b.host_expert_pairs - a.host_expert_pairs;
            };
            const std::string kReason = t11_stop ? std::string("prompt: stopped") : "T11 injected fault at " + t11_at;
            // restore() brings back the recurrent states and the position only: the token step's history rows
            // [q, end) would stay, so a path that failed to write them would pass. They are poisoned (all bits set)
            // in all three planes of every attention block after every restore; rows [0, q) stay.
            const join::Parts parts = s.parts();
            auto poison = [&](int q0, int q1) {
                for (int a = 0; a < Dims::blocks; ++a) {
                    if (parts.att_of[size_t(a)] < 0) continue;
                    const attn::DevHistory& h = parts.hist[size_t(parts.att_of[size_t(a)])];
                    const size_t kv = size_t(Dims::att_head) * 2, ik = size_t(Dims::idx_head) * 2;
                    const size_t n = size_t(q1 - q0);
                    if (cudaMemset(reinterpret_cast<uint8_t*>(h.k) + size_t(q0) * kv, 0xff, n * kv) != cudaSuccess ||
                        cudaMemset(reinterpret_cast<uint8_t*>(h.v) + size_t(q0) * kv, 0xff, n * kv) != cudaSuccess ||
                        cudaMemset(reinterpret_cast<uint8_t*>(h.ik) + size_t(q0) * ik, 0xff, n * ik) != cudaSuccess ||
                        cudaDeviceSynchronize() != cudaSuccess)
                        throw std::runtime_error("cannot poison the history rows");
                }
            };
            bool injected = false;
            uint64_t differ = 0, handoffs = 0, handoff_wanted = 0;
            int q = from;
            size_t done_calls = 0;
            double last_pair = 0.0;
            armed = t11 > 0;
            for (size_t c = 0; c < ends.size(); ++c) {
                const auto c0 = std::chrono::steady_clock::now();
                if (c0 + std::chrono::duration<double>(1.5 * last_pair) > deadline) break;
                const int n = ends[c] - q;
                const std::vector<uint8_t> snap = s.snapshot();
                const uint64_t prefix = state_hash(s);   // the states and history rows [0, q)
                // the inner boundaries the path will report: every short_max rows (short) or span rows (long)
                const prompt::Path path = popt.path == prompt::Path::Auto ? reader.path_for(n) : popt.path;
                const int stride = path == prompt::Path::Short ? popt.short_max
                                 : path == prompt::Path::Long  ? popt.span : n;
                want_b.clear();
                for (int i = q; i < ends[c]; ++i) {
                    s.step(tokens[size_t(i)], i + 1 == ends[c] ? logits.data() : nullptr);
                    if (i + 1 < ends[c] && (i + 1 - q) % stride == 0) want_b[i + 1] = state_hash(s);
                }
                call_end = ends[c];
                uint64_t b0 = boundary_checks, bd0 = boundary_differ;
                const uint64_t want_l = rows::hash_bytes(logits.data(), logits.size() * 4, 1), want_s = state_hash(s);
                s.restore(snap, q);
                poison(q, ends[c]);
                if (armed) {   // T11: this call may reach the fault point; if it does, it must fail exactly so
                    const auto a = reader.stats();
                    bool thrown = false;
                    try {
                        reader.read(tokens.data() + q, n, logits.data());
                    } catch (const std::exception& e) {
                        thrown = true;
                        if (!fault_reached || e.what() != kReason) {
                            std::printf("nano-prompt-t2 T11: rows %d..%d failed otherwise: %s\n", q, ends[c] - 1, e.what());
                            return 1;
                        }
                    }
                    if (!thrown) add_stats(a, reader.stats());
                    else {
                        armed = false;
                        injected = true;
                        // a broken session refuses every state-changing call and every save until it is recovered
                        auto refuses = [&](const char* what, auto&& f, const char* prefix) {
                            try {
                                f();
                            } catch (const std::exception& e) {
                                if (std::string(e.what()).rfind(prefix, 0) == 0) return true;
                                std::printf("nano-prompt-t2 T11: %s failed otherwise: %s\n", what, e.what());
                                return false;
                            }
                            std::printf("nano-prompt-t2 T11: %s was accepted on a broken session\n", what);
                            return false;
                        };
                        if (!refuses("a prompt call", [&] { reader.read(tokens.data() + q, n, logits.data()); },
                                     "prompt: a step or prompt pass failed") ||
                            !refuses("a step", [&] { s.step(tokens[size_t(q)], nullptr); }, "join: a step failed") ||
                            !refuses("a checkpoint", [&] { s.save(state + ".t11", tokens.data()); }, "join: no checkpoint") ||
                            !refuses("a snapshot", [&] { (void) s.snapshot(); }, "join: no snapshot"))
                            return 1;
                        std::fprintf(stderr, "T11: rows %d..%d failed as injected and the session refused further work\n",
                                     q, ends[c] - 1);
                        s.restore(snap, q);   // recovery
                        if (state_hash(s) != prefix) {
                            std::printf("nano-prompt-t2 T11: the failed call changed the prefix [0, %d)\n", q);
                            return 1;
                        }
                        poison(q, ends[c]);
                        boundary_failed += boundary_checks - b0;   // the boundaries of the failed call do not count
                        b0 = boundary_checks;
                        bd0 = boundary_differ;
                    }
                    if (!thrown) goto compare;
                }
                {
                    const auto a = reader.stats();
                    reader.read(tokens.data() + q, n, logits.data());
                    add_stats(a, reader.stats());
                }
            compare:
                if (s.position() != ends[c]) {
                    std::printf("nano-prompt-t2 T4: position %d after the call ending %d\n", s.position(), ends[c] - 1);
                    return 1;
                }
                {
                    const uint64_t hl = rows::hash_bytes(logits.data(), logits.size() * 4, 1), hs = state_hash(s);
                    if (boundary_checks - b0 != want_b.size()) {
                        std::fprintf(stderr, "T4: %zu inner boundaries expected in rows %d..%d, %" PRIu64 " reported\n",
                                     want_b.size(), q, ends[c] - 1, boundary_checks - b0);
                        ++boundary_differ;
                    }
                    if (hl != want_l || hs != want_s || boundary_differ != bd0) {
                        ++differ;
                        std::fprintf(stderr, "T4 DIFFERENCE at call ending %d (rows %d..%d, path %d): logits %s, state %s\n",
                                     ends[c] - 1, q, ends[c] - 1, int(reader.last_path()), hl == want_l ? "equal" : "DIFFER",
                                     hs == want_s ? "equal" : "DIFFER");
                        if (!keep_going) break;
                    }
                }
                if (handoff) ++handoff_wanted;
                if (handoff && ends[c] < std::min(capacity, int(tokens.size()))) {
                    // the next token after the prompt path, on the fused schedule and on the control: same logits and
                    // states (then back to the call's end, the step's history row poisoned again)
                    const int e = ends[c];
                    const std::vector<uint8_t> snap2 = s.snapshot();
                    poison(e, e + 1);
                    s.set_schedule(join::kFused);
                    s.step(tokens[size_t(e)], logits.data());
                    const uint64_t fl = rows::hash_bytes(logits.data(), logits.size() * 4, 1), fs = state_hash(s);
                    s.restore(snap2, e);
                    poison(e, e + 1);
                    s.set_schedule(join::kControl);
                    s.step(tokens[size_t(e)], logits.data());
                    const uint64_t cl = rows::hash_bytes(logits.data(), logits.size() * 4, 1), cs = state_hash(s);
                    s.restore(snap2, e);
                    poison(e, e + 1);
                    ++handoffs;
                    if (fl != cl || fs != cs) {
                        ++differ;
                        std::fprintf(stderr, "T4 HANDOFF DIFFERENCE after the call ending %d: logits %s, state %s\n", e - 1,
                                     fl == cl ? "equal" : "DIFFER", fs == cs ? "equal" : "DIFFER");
                        if (!keep_going) break;
                    }
                }
                q = ends[c];
                ++done_calls;
                last_pair = std::chrono::duration<double>(std::chrono::steady_clock::now() - c0).count();
            }
            const auto rs = reader.stats();
            std::printf("nano-prompt-t2 T4 rows %d..%d of %s, %zu calls of up to %d rows, blocksum %d\n", from, q - 1,
                        dir.c_str(), done_calls, batch, int(blocksum));
            std::printf("  layout tile %d span %d attn-rows %d arena slots %d; successful calls: passes %" PRIu64
                        " spans %" PRIu64 " tiles %" PRIu64 " staged experts %" PRIu64 " (%.2f GiB) card pairs %" PRIu64
                        " host pairs %" PRIu64 "\n",
                        rs.tile, rs.span, rs.attn_rows, rs.arena_slots, sum.passes, sum.spans, sum.tiles,
                        sum.staged_experts, double(sum.staged_bytes) / double(1ull << 30), sum.card_expert_pairs,
                        sum.host_expert_pairs);
            std::printf("  inner boundaries checked %" PRIu64 " (successful calls only), fused hand-offs %" PRIu64 " of %" PRIu64
                        " calls\n", boundary_checks - boundary_failed, handoffs, handoff_wanted);
            if (differ) { std::printf("  FAIL: %" PRIu64 " calls differ\n", differ); return 1; }
            if (handoff && handoffs == 0) {
                std::printf("  FAIL: --handoff, but no call had a next token inside the capacity and the recording\n");
                return 1;
            }
            if (t11 && !injected) {
                std::printf("  FAIL: T11 fault point %d never reached\n", t11);
                return 1;
            }
            // the arm claimed must be the arm that ran: a block-sum medium or long run computes every expert on card 0
            const bool card_arm = (blocksum || plain_card) && popt.card_experts &&
                                  (popt.path == prompt::Path::Medium || popt.path == prompt::Path::Long);
            if (card_arm && done_calls && (sum.card_expert_pairs == 0 || sum.host_expert_pairs != 0)) {
                std::printf("  FAIL: the card-expert arm did not run alone (card pairs %" PRIu64 ", host pairs %" PRIu64 ")\n",
                            sum.card_expert_pairs, sum.host_expert_pairs);
                return 1;
            }
            if (done_calls) s.save(state, tokens.data());   // the last verified boundary
            if (done_calls < ends.size()) {
                std::printf("  PARTIAL: %zu of %zu calls equal (bound); checkpoint at %d\n", done_calls, ends.size(), q);
                return done_calls ? 75 : 76;
            }
            std::printf("  ALL EQUAL (logits and every state at all %zu call ends)\n", done_calls);
            return 0;
        }

        Tally tally[kStages + 2];
        bool first_reported = false;
        std::string first;
        auto note = [&](const std::string& what) {
            if (!first_reported) { first = what; first_reported = true; std::fprintf(stderr, "FIRST DIFFERENCE %s\n", what.c_str()); }
        };
        std::map<int, std::unique_ptr<rows::Row>> full_cache;
        auto full_of = [&](int p) -> rows::Row* {
            if (std::find(fulls.begin(), fulls.end(), p) == fulls.end()) return nullptr;
            auto it = full_cache.find(p);
            if (it != full_cache.end()) return it->second.get();
            auto r = std::make_unique<rows::Row>(dir, p, [&](uint64_t n) {
                if (s.untouched() - int64_t(n) < int64_t(8 * kGiB))
                    throw std::runtime_error("memory floor: a full row would leave less than 8 GiB untouched");
            });
            return full_cache.emplace(p, std::move(r)).first->second.get();
        };
        std::map<int, std::array<uint64_t, kStages + 2>> per_row;   // comparisons made per row and stage
        auto cmp = [&](int p, int stage, int b, const void* got, size_t n, uint64_t type, uint64_t hash_override = 0,
                       bool use_override = false) {
            Tally& t = tally[stage];
            const int slot = stage == kStages ? kResult : stage * Dims::blocks + b;
            const uint64_t w = nodes[size_t(p - from)][size_t(slot)];
            const std::string name = stage == kStages ? "result_output" : node_name(stage, b);
            ++per_row[p][size_t(stage)];
            if (!w) {
                ++t.missing;
                note("row " + std::to_string(p) + " block " + std::to_string(b) + " " + name + ": no recorded hash");
                return;
            }
            ++t.compared;
            const uint64_t h = use_override ? hash_override : rows::hash_bytes(got, n, 0x6e616e6f ^ type);
            if (h != w) {
                ++t.differ;
                char buf[256];
                std::snprintf(buf, sizeof buf, "row %d block %d %s: hash %016" PRIx64 " want %016" PRIx64, p, b, name.c_str(), h, w);
                note(buf);
            }
            if (rows::Row* full = full_of(p)) {
                const rows::Node& nd = full_node(*full, name, node_op(stage));
                if (nd.bytes != n) throw std::runtime_error("row " + std::to_string(p) + " " + name + ": size differs");
                t.bytes_compared += n;
                const uint8_t* a = static_cast<const uint8_t*>(got);
                const uint8_t* e = full->bytes(nd);
                if (std::memcmp(a, e, n) != 0) {
                    size_t nd_ = 0, k = SIZE_MAX;
                    for (size_t q = 0; q + 4 <= n; q += 4)
                        if (std::memcmp(a + q, e + q, 4) != 0) { ++nd_; if (k == SIZE_MAX) k = q / 4; }
                    t.bytes_differ += nd_;
                    uint32_t ga = 0, ea = 0;
                    std::memcpy(&ga, a + 4 * k, 4);
                    std::memcpy(&ea, e + 4 * k, 4);
                    char buf[256];
                    std::snprintf(buf, sizeof buf, "row %d block %d %s: %zu of %zu words differ, first at %zu: %08x want %08x",
                                  p, b, name.c_str(), nd_, n / 4, k, ga, ea);
                    note(buf);
                }
            }
        };
        // the history planes of a view: rows up to pos0 + i in use, the rest zero
        std::vector<uint16_t> plane;
        auto planes = [&](const prompt::RowsView& v, int stage, const uint16_t* dev, int width) {
            const size_t c = size_t(v.hist_capacity), rowb = size_t(width) * 2;
            const size_t used = size_t(v.pos0 + v.rows);
            plane.assign(c * size_t(width), 0);
            dget(plane.data(), dev, used * rowb);
            std::vector<uint16_t> zeroed;
            uint64_t h = 0x6e616e6f ^ 1;
            size_t hashed = 0;   // bytes of the plane hashed so far (whole 8-byte words)
            const uint8_t* bytes = reinterpret_cast<const uint8_t*>(plane.data());
            for (int i = 0; i < v.rows; ++i) {
                const int p = v.pos0 + i;
                const size_t upto = size_t(p + 1) * rowb;
                for (; hashed < upto; hashed += 8) { uint64_t w; std::memcpy(&w, bytes + hashed, 8); h = rows::mix(h, w); }
                const uint64_t full_h = hash_zero_tail(h, c * rowb - upto);
                const bool is_full = full_of(p) != nullptr;
                if (is_full) {   // the byte comparison needs the plane as it stood after row p
                    zeroed.assign(plane.begin(), plane.begin() + std::ptrdiff_t((p + 1) * size_t(width)));
                    zeroed.resize(c * size_t(width), 0);
                    cmp(p, stage, v.block, zeroed.data(), zeroed.size() * 2, 1, full_h, true);
                } else {
                    cmp(p, stage, v.block, nullptr, c * rowb, 1, full_h, true);
                }
            }
        };
        std::vector<float> fbuf;
        auto probe = [&](const prompt::RowsView& v) {
            const int b = v.block;
            fbuf.resize(size_t(v.rows) * 9216);
            dget(fbuf.data(), v.streams, fbuf.size() * 4);
            for (int i = 0; i < v.rows; ++i) cmp(v.pos0 + i, kLout, b, fbuf.data() + size_t(i) * 9216, 9216 * 4, 0);
            if (v.state) {
                const int p = v.pos0 + v.rows - 1;
                std::vector<float> st(24 * 64 * 128), ex(24 * 128 * 128, 0.0f);
                dget(st.data(), v.state, st.size() * 4);
                for (int h = 0; h < 24; ++h) std::memcpy(ex.data() + size_t(h) * 128 * 128, st.data() + size_t(h) * 64 * 128, 64 * 128 * 4);
                cmp(p, kState, b, ex.data(), ex.size() * 4, 0);
                std::vector<float> cv(16896 * 3);
                dget(cv.data(), v.conv, cv.size() * 4);
                cmp(p, kConv, b, cv.data(), cv.size() * 4, 0);
            }
            if (v.x_att) {
                std::vector<float> x(size_t(v.rows) * 3072), a(size_t(v.rows) * 4096);
                dget(x.data(), v.x_att, x.size() * 4);
                dget(a.data(), v.att, a.size() * 4);
                for (int i = 0; i < v.rows; ++i) {
                    cmp(v.pos0 + i, kXatt, b, x.data() + size_t(i) * 3072, 3072 * 4, 0);
                    cmp(v.pos0 + i, kKqv, b, a.data() + size_t(i) * 4096, 4096 * 4, 0);
                }
                planes(v, kHistK, v.hist_k, 256);
                planes(v, kHistV, v.hist_v, 256);
                planes(v, kHistIK, v.hist_ik, 128);
            }
            if (v.routed >= 0) {
                std::vector<float> ms(size_t(v.rows) * 768), eo;
                dget(ms.data(), v.moe_sum, ms.size() * 4);
                const float* out = v.expert_out;
                if (!out) {
                    eo.resize(size_t(v.rows) * 7680);
                    dget(eo.data(), v.expert_out_dev, eo.size() * 4);
                    out = eo.data();
                }
                for (int i = 0; i < v.rows; ++i) {
                    const int p = v.pos0 + i;
                    cmp(p, kTopk, b, v.picks + size_t(i) * 10, 40, 26);
                    cmp(p, kWeights, b, v.weights + size_t(i) * 10, 40, 0);
                    cmp(p, kDown, b, out + size_t(i) * 7680, 7680 * 4, 0);
                    cmp(p, kMoeOut, b, ms.data() + size_t(i) * 768, 768 * 4, 0);
                }
            }
        };

        int p = from;
        uint64_t count_bad = 0;
        int fulls_done = 0;
        for (size_t c = 0; c < ends.size(); ++c) {
            if (std::chrono::steady_clock::now() > deadline) break;
            const int n = ends[c] - p;
            per_row.clear();
            reader.read(tokens.data() + p, n, logits.data(), probe);
            const int last = ends[c] - 1;
            cmp(last, kStages, Dims::blocks - 1, logits.data(), logits.size() * 4, 0);
            Tally& tl = tally[kStages + 1];
            ++per_row[last][kStages + 1];
            if (size_t(last) < lg.size() && lg[size_t(last)].have) {
                ++tl.compared;
                const uint64_t h = rows::hash_bytes(logits.data(), logits.size() * 4, 0x6c6f67);
                int best = 0;
                for (int i = 1; i < Dims::vocab; ++i) if (logits[size_t(i)] > logits[size_t(best)]) best = i;
                if (h != lg[size_t(last)].hash || best != lg[size_t(last)].best) {
                    ++tl.differ;
                    note("row " + std::to_string(last) + " logits.tsv differs");
                }
            } else {
                ++tl.missing;
                note("row " + std::to_string(last) + ": no logits.tsv line");
            }
            // every row of the call made every per-row comparison; the call's last row also state/conv and logits
            for (int q = p; q < ends[c]; ++q) {
                const auto& got = per_row[q];
                bool ok = true;
                for (int k = 0; k < kStages; ++k)
                    if (k != kState && k != kConv && got[size_t(k)] != kPerRow[k]) ok = false;
                if (q == last && (got[kState] != 32 || got[kConv] != 32 || got[kStages] != 1 || got[kStages + 1] != 1)) ok = false;
                if (!ok) {
                    ++count_bad;
                    note("row " + std::to_string(q) + ": comparisons missing");
                }
                if (full_of(q)) ++fulls_done;
            }
            full_cache.clear();
            p = ends[c];
            std::fprintf(stderr, "rows ..%d done (%.1f s, path %d)\n", p - 1,
                         std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(), int(reader.last_path()));
            if (first_reported && !keep_going) break;
        }
        const int evaluated = p - from;
        const bool clean = !first_reported && !count_bad;
        if (clean && evaluated > 0) s.save(state, tokens.data());
        const auto rs = reader.stats();
        std::printf("nano-prompt-t2 T2 rows %d..%d of %s (stopped at %d), calls of up to %d rows\n", from, p - 1, dir.c_str(), p, batch);
        for (int k = 0; k < kStages + 2; ++k) {
            const char* nm = k < kStages ? kStageName[k] : k == kStages ? "result_output" : "logits.tsv";
            std::printf("  %-24s compared %8" PRIu64 "  differ %6" PRIu64 "  missing %6" PRIu64 "  full-row words %10" PRIu64 " differ %" PRIu64 "\n",
                        nm, tally[k].compared, tally[k].differ, tally[k].missing, tally[k].bytes_compared / 4, tally[k].bytes_differ);
        }
        std::printf("  passes %" PRIu64 " spans %" PRIu64 " tiles %" PRIu64 " host expert pairs %" PRIu64 "\n", rs.passes, rs.spans, rs.tiles,
                    rs.host_expert_pairs);
        std::printf("  rows with a comparison count off the tally %" PRIu64 ", full rows checked %d\n", count_bad, fulls_done);
        if (first_reported) std::printf("  FIRST DIFFERENCE %s\n", first.c_str());
        if (!clean) { std::printf("  FAIL\n"); return 1; }
        if (evaluated == 0) { std::printf("  NO ROW EVALUATED\n"); return 76; }
        if (p < to) {
            std::printf("  PARTIAL: rows %d..%d equal; continue with --resume --state %s\n", from, p - 1, state.c_str());
            return 75;
        }
        std::printf("  ALL EQUAL (rows %d..%d complete)\n", from, to - 1);
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "nano-prompt-t2: %s\n", e.what());
        return 2;
    }
}
