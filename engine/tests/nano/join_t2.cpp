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
//   nano-join-t2 --model GGUF --rows DIR (--from A | --resume) --to B --state FILE [--minutes 9] [--wait-minutes 120]
//                [--device 0] [--cache-gib 16] [--capacity 4096] [--keep-going]
//                [--schedule control|fused] [--twin A..B] [--fault-check] [--l2-preload]
//   nano-join-t2 ... --schedule control|fused [--l2-preload] --bench --warm W   (timing, not a test: see below)
//
// --bench (for a quiet machine): no probe and no comparison with the recording. One arm per process run: the given
// schedule (and L2 pre-load setting) runs rows from .. from+W-1 untimed (expert cache warmed, the graphs of this
// range captured), then rows from+W .. to-1 each timed alone (Session::step with the logits, as a server samples
// them). Prints the median, 10th/90th percentile and mean milliseconds per token, the expert cache's hits, misses and
// bytes over the timed rows only, and a digest of the timed rows' logits: two arms run on the same rows must print the
// same digest. Compare arms by separate runs with the same --from/--warm/--to and --cache-gib. The timed rows must not
// cross the visible length 2048 (a graph capture would fall into the timing); --warm must be at least 1.
// Compare only complete runs with the same rows, --cache-gib and logits digest. A run the --minutes deadline cuts short
// prints no timing, prints INCOMPLETE and exits 1. --state is only read (with --from > 0 or
// --resume), never written. Not with --twin, --fault-check or --keep-going.
//
// --schedule: the joined token's schedule (join.hpp); the run checks per row that this schedule ran (fused: exactly
// one graph launch, kernel nodes counted in the graph itself, at most 8 kernels in every block) and the kernel count
// of the ledger: control 350 + 8 I, fused 230 + 8 I. --twin A..B (fused only): rows A..B also run the control path
// from the same state (snapshot, fused step, restore, control step) and every block's streams, attention read and
// output, experts' sum, picks, weights, expert results, recurrent state and convolution history, this token's history
// row of all three planes (poisoned after each restore) and all logits must be byte-equal between the two. The state
// goes on from the control's step (so a restore is followed by a replay on every twin row). --fault-check (fused
// only): before the first row, from a snapshot, a missing result packet, a result packet with a host error and a
// late one (300 ms) are injected; the first two steps must fail (the card's waits bounded by 20 s) and the third
// must give the row's normal result, each after a restore of the snapshot.
//
// Locks: nano-model.lock and gpu.lock as a pair, both taken without blocking (on a busy GPU lock the model lock is
// released again and the pair retried every 5 s, at most --wait-minutes). Memory: admission needs the planned
// footprint plus 12 GiB available at the start; the 8 GiB floor is enforced while running (expert cache, row reads).
// Exit 0: rows from..to-1 all evaluated and equal; 1: a difference or a launch count off the ledger; 2: usage or run
// error; 75: a resumable partial run (some rows, all equal, checkpoint written); 76: no row evaluated (locks not
// obtained in time, or the bound ran out before the first row); 77: the watchdog ended a segment that overran
// --minutes (the checkpoint may or may not have advanced: restart with --resume, which takes the position the
// checkpoint itself holds). --state is required, so every partial run can be resumed.
#include "join.hpp"
#include "locks.hpp"
#include "trunk_common.hpp"

#include <cuda_runtime.h>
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

struct Tally {
    uint64_t compared = 0, differ = 0, missing = 0, bytes_compared = 0, bytes_differ = 0;
};

}  // namespace

int main(int argc, char** argv) {
    std::string model_path, dir, state;
    int from = -1, to = -1, device = 0, capacity = 4096;
    double minutes = 9.0, cache_gib = 16.0, wait_minutes = 120.0;
    bool keep_going = false, resume = false, fault_check = false, l2_preload = false, bench = false, schedule_given = false;
    int warm = 64;
    int schedule = join::kControl, twin_a = -1, twin_b = -1;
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
        else if (a == "--resume") resume = true;
        else if (a == "--fault-check") fault_check = true;
        else if (a == "--l2-preload") l2_preload = true;
        else if (a == "--bench") bench = true;
        else if (a == "--warm") warm = std::stoi(next());
        else if (a == "--schedule") {
            schedule_given = true;
            const std::string v = next();
            if (v == "control") schedule = join::kControl;
            else if (v == "fused") schedule = join::kFused;
            else usage("--schedule is control or fused");
        } else if (a == "--twin") {
            const std::string v = next();
            if (std::sscanf(v.c_str(), "%d..%d", &twin_a, &twin_b) != 2 || twin_a < 0 || twin_b < twin_a) usage("--twin A..B");
        }
        else usage("unknown argument " + a);
    }
    if (resume) {   // the position comes from the checkpoint itself (its header; load() validates the rest)
        if (from >= 0) usage("--resume takes the position from --state; no --from");
        if (state.empty()) usage("--resume needs --state");
        try { from = join::Session::checkpoint_position(state); } catch (const std::exception& e) { usage(e.what()); }
        std::fprintf(stderr, "resuming at position %d\n", from);
    }
    if (model_path.empty() || dir.empty() || from < 0 || to <= from) usage("needs --model, --rows, --from (or --resume) and --to > --from");
    if (!std::isfinite(minutes) || minutes < 1.0 || minutes > 10.0) usage("--minutes must be in 1..10 (segments of at most ten minutes)");
    if (!std::isfinite(wait_minutes) || wait_minutes < 0.0 || wait_minutes > 24 * 60) usage("--wait-minutes must be in 0..1440");
    if (!std::isfinite(cache_gib) || cache_gib < 1.0 || cache_gib > 64.0) usage("--cache-gib must be in 1..64");
    if (state.empty()) usage("needs --state (the checkpoint a later segment resumes from)");
    if ((twin_a >= 0 || fault_check) && schedule != join::kFused) usage("--twin and --fault-check need --schedule fused");
    if (l2_preload && schedule != join::kFused) usage("--l2-preload needs --schedule fused");
    if (bench && (!schedule_given || twin_a >= 0 || fault_check || keep_going))
        usage("--bench times one arm: needs --schedule, not with --twin, --fault-check or --keep-going");
    if (bench && (warm < 1 || warm >= to - from)) usage("--bench needs 1 <= --warm < --to - --from (rows left to time)");
    if (bench) {   // row p sees p + 1 rows: graph family 1 from p >= 2048; the last warm-up row must share the family
        const auto fam = [](int p) { return p >= Dims::idx_top_k; };
        const int f = from + warm;
        if (fam(f - 1) != fam(f) || fam(f) != fam(to - 1))
            usage("--bench: the warm-up's last row and all timed rows must be on one side of row 2048 (else a graph "
                  "capture is timed)");
    }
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

        locks::Pair locks;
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
        // admission (join::admit): the planned footprint (one weight tensor, one full row: 3 GiB, and the expert
        // cache, shrunk to fit if it must) and 12 GiB beside it, untouched; the model's clean page cache dropped first
        const uint64_t cache_bytes = join::admit(m, uint64_t(cache_gib * double(1ull << 30)), 3 * kGiB);
        auto fetch = join::pread_fetch(m);
        join::Options opt;
        opt.device = device;
        opt.capacity = capacity;
        opt.expert_cache_bytes = cache_bytes;
        opt.schedule = schedule;
        opt.l2_preload = l2_preload;
        if (fault_check) opt.wait_seconds = 20.0;
        join::Session s(m, fetch, opt);
        fetch = {};   // frees the reader's buffer (up to the output matrix, 1.5 GiB)
        const auto t_up = std::chrono::steady_clock::now();
        std::fprintf(stderr, "trunk on card %d after %.1f s\n", device, std::chrono::duration<double>(t_up - t0).count());
        if (from > 0) {
            s.load(state, tokens.data(), from);
            if (s.position() != from) usage("the checkpoint is at position " + std::to_string(s.position()));
        }
        if (bench) {   // timing of probe-free steps on one schedule (see the header)
            std::vector<float> logits(Dims::vocab);
            std::vector<double> ms;
            int p = from;
            for (; p < from + warm && std::chrono::steady_clock::now() < deadline; ++p) s.step(tokens[size_t(p)], logits.data());
            const int warmed = p - from;
            const join::Session::Stats s0 = s.stats();
            uint64_t digest = 0x6c6f67;   // all timed rows' logits, chained: equal digests = equal logits
            for (; p < to && warmed == warm && std::chrono::steady_clock::now() < deadline; ++p) {
                const auto t1 = std::chrono::steady_clock::now();
                s.step(tokens[size_t(p)], logits.data());
                ms.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t1).count());
                const join::Session::StepInfo si = s.step_info();
                if (si.schedule != schedule || (schedule == join::kFused && si.graph_launches != 1))
                    throw std::runtime_error("row " + std::to_string(p) + " did not run the requested schedule");
                digest = rows::hash_bytes(logits.data(), logits.size() * 4, digest);
            }
            const join::Session::Stats s1 = s.stats();
            const size_t want = size_t(to - from - warm);
            const bool complete = warmed == warm && ms.size() == want;
            std::printf("nano-join-t2 --bench rows %d..%d of %s, schedule %s, L2 pre-load %s: warm-up %d of %d rows, "
                        "timed %zu of %zu rows\n", from, p - 1, dir.c_str(), schedule == join::kFused ? "fused" : "control",
                        l2_preload ? "on" : "off", warmed, warm, ms.size(), want);
            if (complete) {   // an incomplete run prints no throughput
                std::vector<double> v = ms;
                std::sort(v.begin(), v.end());
                double sum = 0;
                for (double x : v) sum += x;
                std::printf("  ms/token: median %.3f  p10 %.3f  p90 %.3f  mean %.3f  (%.2f tok/s at the median)\n",
                            v[v.size() / 2], v[v.size() / 10], v[v.size() * 9 / 10], sum / double(v.size()),
                            1000.0 / v[v.size() / 2]);
            }
            std::printf("  timed rows only: experts %" PRIu64 " hits, %" PRIu64 " misses, %.2f GiB read; router ties %" PRIu64 "\n",
                        s1.expert_hits - s0.expert_hits, s1.expert_misses - s0.expert_misses,
                        double(s1.expert_bytes_read - s0.expert_bytes_read) / double(1ull << 30), s1.ties - s0.ties);
            std::printf("  logits digest of the timed rows %016" PRIx64 "\n", digest);
            // nothing is saved: --state is only read here, so a T2 checkpoint is never overwritten by a timing run
            if (!complete) std::printf("  INCOMPLETE: the deadline came first; no timing result (raise --minutes or lower --to)\n");
            else std::printf("  BENCH COMPLETE\n");
            return complete ? 0 : 1;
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
        unsigned long long launch_bad = 0, count_bad = 0, path_bad = 0, twin_rows = 0, twin_bad = 0;
        // the fused path's fault check: each injected step must fail, a restore must make the session usable again
        if (fault_check) {
            if (from >= to) usage("--fault-check needs a row");
            const std::vector<uint8_t> snap = s.snapshot();
            // the reason each fault must give: a missing result ends in the card's timed-out wait (status 1) or the
            // host's own bound on the next route; a host error in the card's error status 4 or the host's report
            struct F { int fault, routed; const char* why[2]; };
            const F faults[2] = {{join::Session::kMissing, 3, {"(status 1,", "no route of routed block 4 in time"}},
                                 {join::Session::kHostError, 5, {"(status 4,", "injected host error at routed block 5"}}};
            for (const F& f : faults) {
                s.inject(f.fault, f.routed);
                std::string why;
                try {
                    s.step(tokens[size_t(from)], logits.data());
                } catch (const std::exception& e) {
                    why = e.what();
                }
                const bool reached = s.fault_reached() == f.fault;
                const bool expected = why.find(f.why[0]) != std::string::npos || why.find(f.why[1]) != std::string::npos;
                std::fprintf(stderr, "fault check: fault %d at routed block %d: reached %d, step failed with: %s\n", f.fault,
                             f.routed, int(reached), why.empty() ? "(no failure)" : why.c_str());
                if (!reached || !expected) {
                    note("fault check: fault " + std::to_string(f.fault) + " not reached or failed for another reason");
                    continue;
                }
                std::string refusal;
                try { s.step(tokens[size_t(from)], logits.data()); } catch (const std::exception& e) { refusal = e.what(); }
                if (refusal.find("a step failed; reset(), load() or restore() first") == std::string::npos)
                    note("fault check: a session whose step failed was not refused (" + refusal + ")");
                s.restore(snap, from);
            }
            s.inject(join::Session::kLate, 0, 300);   // the first row below runs with a late result of routed block 0
            std::fprintf(stderr, "fault check: the first row runs with routed block 0's result 300 ms late\n");
        }
        // twin rows this segment must run: the requested range within the rows it evaluates (checked at the end)
        if (twin_a >= 0 && !resume && (twin_b < from || twin_a >= to)) usage("--twin outside --from .. --to");
        // twin rows: every block's tensors of one schedule, to compare byte for byte with the other's
        struct Twin {
            std::vector<std::vector<uint8_t>> block;
            void take(join::Session& ss, const join::BlockView& v) {
                if (block.empty()) block.resize(Dims::blocks);
                std::vector<uint8_t>& o = block[size_t(v.block)];
                o.clear();
                auto dev = [&](const void* p, size_t n) {
                    const size_t at = o.size();
                    o.resize(at + n);
                    ss.get(o.data() + at, p, n);
                };
                auto host = [&](const void* p, size_t n) {
                    const auto* b = static_cast<const uint8_t*>(p);
                    o.insert(o.end(), b, b + n);
                };
                dev(v.streams, 9216 * 4);
                if (v.state) { dev(v.state, 24 * 64 * 128 * 4); dev(v.conv, 16896 * 3 * 4); }
                if (v.x_att) {
                    dev(v.x_att, 3072 * 4);
                    dev(v.att, 4096 * 4);
                    const size_t q = size_t(v.position);   // this token's history row in all three planes
                    dev(v.hist_k + q * 256, 256 * 2);
                    dev(v.hist_v + q * 256, 256 * 2);
                    dev(v.hist_ik + q * 128, 128 * 2);
                }
                if (v.routed >= 0) {
                    dev(v.moe_sum, 768 * 4);
                    host(v.picks, 40);
                    host(v.weights, 40);
                    host(&v.tie, sizeof v.tie);
                    host(v.expert_out, 10 * 768 * 4);
                }
            }
        };
        std::vector<float> logits_c(Dims::vocab);
        // twin rows: restore() brings back the recurrent states and the position only, so the first pass's history
        // row would stay and a replay that failed to write it would pass; it is poisoned (all bits set) in all three
        // planes of every attention block after each restore (rows before it stay)
        std::vector<const uint16_t*> planes;
        auto poison_row = [&](int q) {
            for (size_t i = 0; i < planes.size(); i += 3)
                for (int k = 0; k < 3; ++k) {
                    const size_t w = k == 2 ? 128 : 256;
                    if (cudaMemset(const_cast<uint16_t*>(planes[i + size_t(k)]) + size_t(q) * w, 0xff, w * 2) != cudaSuccess)
                        throw std::runtime_error("cannot poison a history row");
                }
            if (cudaDeviceSynchronize() != cudaSuccess) throw std::runtime_error("cannot poison a history row");
        };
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
            const bool twin = p >= twin_a && p <= twin_b;
            std::vector<uint8_t> snap;
            Twin tf, tc;
            if (twin) snap = s.snapshot();
            s.step(tokens[size_t(p)], logits.data(), [&](const join::BlockView& v) {
                probe(v);
                if (twin) tf.take(s, v);
                if (twin && v.x_att && planes.size() < 8 * 3) { planes.push_back(v.hist_k); planes.push_back(v.hist_v); planes.push_back(v.hist_ik); }
            });
            if (fault_check && p == from && s.fault_reached() != join::Session::kLate)
                note("fault check: the late result was not injected in the first row");
            {   // the schedule that ran, and its graph
                const join::Session::StepInfo si = s.step_info();
                const bool fused = schedule == join::kFused;
                bool ok = si.schedule == schedule;
                if (fused) ok = ok && si.graph_launches == 1 && si.kernel_nodes == s.launches() && si.per_block_max <= 8 &&
                                si.memcpy_nodes == 1 && si.memset_nodes == 0 && si.other_nodes == 0;
                else ok = ok && si.graph_launches == 0;
                if (!ok) {
                    ++path_bad;
                    char buf[256];
                    std::snprintf(buf, sizeof buf, "row %d: schedule %d ran (asked %d), %llu graph launches, %llu kernel nodes "
                                  "(%llu launches), most in a block %d (block %d), copy %llu, memset %llu, other %llu", p,
                                  si.schedule, schedule, si.graph_launches, si.kernel_nodes, s.launches(), si.per_block_max,
                                  si.per_block_argmax, si.memcpy_nodes, si.memset_nodes, si.other_nodes);
                    note(buf);
                }
                static int shown[2] = {0, 0};
                const int fam = p + 1 > Dims::idx_top_k ? 1 : 0;
                if (fused && !shown[fam]) {
                    shown[fam] = 1;
                    std::string pb;
                    for (int b = 0; b < Dims::blocks; ++b) pb += (b ? "," : "") + std::to_string(si.per_block[size_t(b)]);
                    std::fprintf(stderr, "graph (%s): %llu kernel nodes (entry %d, output %d, blocks %s; most %d in block %d), "
                                 "%llu copy, %llu memset, %llu other nodes\n", fam ? "v > 2048" : "v <= 2048", si.kernel_nodes,
                                 si.entry, si.output, pb.c_str(), si.per_block_max, si.per_block_argmax, si.memcpy_nodes,
                                 si.memset_nodes, si.other_nodes);
                }
            }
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
            const unsigned long long want_launches =
                (schedule == join::kFused ? 230ull : 350ull) + (p + 1 > Dims::idx_top_k ? 8 : 0);
            if (s.launches() != want_launches) {
                ++launch_bad;
                std::fprintf(stderr, "row %d: %llu card launches, the ledger says %llu\n", p, s.launches(), want_launches);
            }
            if (twin) {   // the same row again on the control path, from the same state, byte for byte
                ++twin_rows;
                s.restore(snap, p);
                poison_row(p);
                s.set_schedule(join::kControl);
                s.step(tokens[size_t(p)], logits_c.data(), [&](const join::BlockView& v) { tc.take(s, v); });
                s.set_schedule(join::kFused);
                std::string diff;
                if (s.step_info().schedule != join::kControl || s.step_info().graph_launches != 0) diff = "second pass not control";
                if (std::memcmp(logits.data(), logits_c.data(), logits.size() * 4) != 0) diff = "logits";
                for (int b = 0; b < Dims::blocks && diff.empty(); ++b)
                    if (tf.block.size() != size_t(Dims::blocks) || tc.block.size() != size_t(Dims::blocks) ||
                        tf.block[size_t(b)] != tc.block[size_t(b)])
                        diff = "block " + std::to_string(b);
                // and the fused graph without the output step (its own graph family), from the same state again;
                // the state then goes on from it, so the next row's logits check it too
                if (diff.empty()) {
                    Twin tn;
                    s.restore(snap, p);
                    poison_row(p);
                    s.step(tokens[size_t(p)], nullptr, [&](const join::BlockView& v) { tn.take(s, v); });
                    if (s.step_info().schedule != join::kFused || s.step_info().output != 0 || s.step_info().memcpy_nodes != 0)
                        diff = "no-logits pass not the fused graph without output";
                    for (int b = 0; b < Dims::blocks && diff.empty(); ++b)
                        if (tn.block.size() != size_t(Dims::blocks) || tn.block[size_t(b)] != tc.block[size_t(b)])
                            diff = "no-logits fused block " + std::to_string(b);
                }
                if (!diff.empty()) {
                    ++twin_bad;
                    note("row " + std::to_string(p) + ": fused and control differ (" + diff + ")");
                }
            }
            if (p % 64 == 0 || full)
                std::fprintf(stderr, "row %d done (%.1f s)%s\n", p,
                             std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(), full ? " full" : "");
            if ((first_reported || launch_bad || path_bad) && !keep_going) { ++p; break; }
        }
        const int evaluated = p - from;
        if (twin_a >= 0) {   // every requested twin row among the evaluated ones ran
            const long long want = std::max(0, std::min(twin_b, p - 1) - std::max(twin_a, from) + 1);
            if ((long long) twin_rows != want) {
                ++twin_bad;
                note("twin rows run " + std::to_string(twin_rows) + ", requested within the evaluated rows " + std::to_string(want));
            }
        }
        const bool clean = !first_reported && !launch_bad && !count_bad && !path_bad && !twin_bad;
        // the checkpoint only ever advances over rows that were all equal
        if (clean && evaluated > 0) s.save(state, tokens.data());   // checks the floor for its buffer itself
        const join::Session::Stats st = s.stats();
        std::printf("nano-join-t2 rows %d..%d of %s (stopped at %d)\n", from, p - 1, dir.c_str(), p);
        for (int k = 0; k < kStages + 2; ++k) {
            const char* nm = k < kStages ? kStageName[k] : k == kStages ? "result_output" : "logits.tsv";
            std::printf("  %-24s compared %8" PRIu64 "  differ %6" PRIu64 "  missing %6" PRIu64 "  full-row words %10" PRIu64 " differ %" PRIu64 "\n",
                        nm, tally[k].compared, tally[k].differ, tally[k].missing, tally[k].bytes_compared / 4, tally[k].bytes_differ);
        }
        std::printf("  L2 pre-load %s\n", l2_preload ? "on" : "off");
        std::printf("  schedule %s; launches per row: %s + 8 I as the ledger says, %llu rows otherwise; rows with another "
                    "path or graph shape %llu\n", schedule == join::kFused ? "fused" : "control",
                    schedule == join::kFused ? "230" : "350", launch_bad, path_bad);
        if (twin_a >= 0) std::printf("  twin rows (fused against control, byte for byte) %llu, differing %llu\n", twin_rows, twin_bad);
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
