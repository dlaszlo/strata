// nano-place-bench: timing of one arm of step 7's placement and card settings (plan M9 and 3.7: the 4070 alone, the
// 4060 with output rows only, the 4060 with output rows and experts), for a quiet machine. Not a test: the bytes are
// T3's (nano-join-t3); this prints a digest of the timed rows' logits so arms of one setting can be matched.
//
// One arm per process run: a recording's tokens (teacher forcing, logits every row as in generation) from position 0
// or from a checkpoint at --from (written by this executable: exit 75, then run again), --warm rows untimed (the
// graph capture, the first promotions), then rows from + warm .. to - 1 timed one by one. Every arm starts with an
// empty expert cache of the same --cache-gib, so arms run as independent sequential passes; compare arms only with
// the same rows, --cache-gib and --capacity, in alternating order (A B B A).
//
//   nano-place-bench --model GGUF --rows DIR --to B [--from A --state FILE] --warm W [--capacity 4096]
//                    [--schedule control|fused] [--arith plain|blocksum|plain-card] [--slots0 N] [--slots1 N] [--device1 D]
//                    [--out-rows1 N] [--promote0 N] [--promote1 N] [--lend] [--lend-margin M] [--profile FILE]
//                    [--cache-gib 16] [--minutes 8] [--wait-minutes 120]   (--minutes at most 10, from the lock take)
//
// --out-rows1: the last N rows of the output matrix on --device1 (default 0 here: set it for the split arms).
// The timed rows must lie on one side of the visible length 2,048 (rows below 2,048 and rows from 2,048 use
// different graphs), and a warm row must be on the same side (the capture is never timed).
// Prints ms/token (median, p10, p90, mean), the timed rows' expert counters (host cache hits and misses, card 0 and
// card 1 hits, promotions, uploads and their bytes, file reads, loans taken back) and the logits digest. A run cut
// short by --minutes prints INCOMPLETE and exits 1; nothing is ever written but the start checkpoint.
// Exit 0: complete; 1: incomplete or failed; 2: usage; 75: the start checkpoint was written; 76: no locks.
#include "join.hpp"
#include "locks.hpp"
#include "memory.hpp"

#include <algorithm>
#include <chrono>
#include <cinttypes>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <string>
#include <thread>
#include <vector>

using namespace strata::nano;

namespace {

[[noreturn]] void usage(const std::string& why) {
    std::fprintf(stderr, "nano-place-bench: %s\n", why.c_str());
    std::exit(2);
}

uint64_t digest(const void* p, size_t n, uint64_t h) {
    const auto* b = static_cast<const uint8_t*>(p);
    for (size_t i = 0; i < n; ++i) h = (h ^ b[i]) * 0x100000001b3ull;
    return h;
}

}  // namespace

int main(int argc, char** argv) {
    std::string model_path, dir, state;
    int from = 0, to = -1, warm = -1, capacity = 4096, schedule = join::kFused, arith = join::kPlain, out_rows1 = 0;
    double minutes = 8.0, wait_minutes = 120.0, cache_gib = 16.0;
    join::PoolOptions po;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&]() -> std::string { if (i + 1 >= argc) usage("missing value after " + a); return argv[++i]; };
        if (a == "--model") model_path = next();
        else if (a == "--rows") dir = next();
        else if (a == "--from") from = std::stoi(next());
        else if (a == "--to") to = std::stoi(next());
        else if (a == "--warm") warm = std::stoi(next());
        else if (a == "--state") state = next();
        else if (a == "--capacity") capacity = std::stoi(next());
        else if (a == "--schedule") {
            const std::string v = next();
            schedule = v == "control" ? join::kControl : v == "fused" ? join::kFused : -1;
            if (schedule < 0) usage("--schedule is control or fused");
        } else if (a == "--arith") {
            const std::string v = next();
            arith = v == "plain" ? join::kPlain : v == "blocksum" ? join::kBlockSum :
                    v == "plain-card" ? join::kPlainCard : -1;
            if (arith < 0) usage("--arith is plain, plain-card or blocksum");
        }
        else if (a == "--slots0") po.slots0 = std::stoi(next());
        else if (a == "--slots1") po.slots1 = std::stoi(next());
        else if (a == "--device1") po.device1 = std::stoi(next());
        else if (a == "--out-rows1") out_rows1 = std::stoi(next());
        else if (a == "--promote0") po.promote0 = std::stoi(next());
        else if (a == "--promote1") po.promote1 = std::stoi(next());
        else if (a == "--lend") po.lend = true;
        else if (a == "--lend-margin") po.lend_margin = std::stoi(next());
        else if (a == "--profile") po.profile = next();
        else if (a == "--cache-gib") cache_gib = std::stod(next());
        else if (a == "--minutes") minutes = std::stod(next());
        else if (a == "--wait-minutes") wait_minutes = std::stod(next());
        else usage("unknown argument " + a);
    }
    if (model_path.empty() || dir.empty() || from < 0 || warm < 1 || to <= from || warm >= to - from)
        usage("needs --model, --rows, --to, and --warm W with 1 <= W < to - from");
    if (from > 0 && state.empty()) usage("--from needs --state");
    if (arith == join::kPlainCard && schedule != join::kControl) usage("plain-card needs --schedule control");
    if (to > capacity) usage("--to beyond --capacity");
    if ((po.slots1 || out_rows1) && po.device1 < 0) usage("card 1 slots and output rows need --device1");
    if (out_rows1 < 0 || out_rows1 >= Dims::vocab) usage("--out-rows1 must be in 0..262143");
    if (!std::isfinite(minutes) || minutes < 1.0 || minutes > 10.0) usage("--minutes must be in 1..10 (the shared lock pair)");
    const int t0row = from + warm;
    auto family = [](int p) { return p + 1 > Dims::idx_top_k; };
    if (family(t0row - 1) != family(to - 1))
        usage("the timed rows and the last warm row must lie on one side of the visible length 2,048");
    try {
        std::vector<int> tokens;
        {
            std::ifstream in(dir + "/tokens.txt");
            long long v;
            while (in >> v) tokens.push_back(int(v));
        }
        if (to > int(tokens.size())) usage("--to beyond the recording's tokens");
        locks::Pair locks;
        if (!locks.take(wait_minutes)) {
            std::printf("nano-place-bench: the lock pair was not free within %.1f minutes\n", wait_minutes);
            return 76;
        }
        const auto start = std::chrono::steady_clock::now();
        const auto deadline = start + std::chrono::duration<double>(minutes * 60.0 - 20.0);
        std::thread([minutes] {
            std::this_thread::sleep_for(std::chrono::duration<double>(minutes * 60.0));
            std::fprintf(stderr, "nano-place-bench: watchdog: the %.1f-minute bound ran out\n", minutes);
            std::fflush(stderr);
            std::_Exit(77);
        }).detach();
        Model m(model_path);
        const uint64_t cache = join::admit(m, uint64_t(cache_gib * double(1ull << 30)), 3 * kGiB);
        auto fetch = join::pread_fetch(m);
        join::Options opt;
        opt.capacity = capacity;
        opt.expert_cache_bytes = cache;
        opt.arith = arith;
        opt.pools = po;
        opt.trunk.out_rows_second = out_rows1;
        opt.schedule = schedule;
        join::Session s(m, fetch, opt);
        fetch = {};
        std::vector<float> logits(Dims::vocab);
        if (from > 0) {
            if (!std::ifstream(state)) {   // the start checkpoint (the arm's own settings; its bytes are T3's)
                for (int p = 0; p < from; ++p) {
                    if (std::chrono::steady_clock::now() > deadline) usage("the bound ran out before the start checkpoint");
                    s.step(tokens[size_t(p)], p + 1 == from ? logits.data() : nullptr);
                }
                s.save(state, tokens.data());
                std::printf("nano-place-bench: start checkpoint at %d written to %s; run again\n", from, state.c_str());
                return 75;
            }
            s.load(state, tokens.data(), from);
        }
        std::printf("arm: schedule %s, arith %s, slots %d + %d (device1 %d), out rows on card 1 %d, promote %d/%d, "
                    "lend %d (margin %d), profile %s, capacity %d, cache %.1f GiB; rows %d..%d, timed from %d\n",
                    schedule == join::kFused ? "fused" : "control",
                    arith == join::kPlain ? "plain" : arith == join::kPlainCard ? "plain-card" : "blocksum", po.slots0,
                    po.slots1, po.device1, out_rows1, po.promote0, po.promote1, int(po.lend), po.lend_margin,
                    po.profile.empty() ? "-" : po.profile.c_str(), capacity, double(cache) / double(1ull << 30), from, to - 1, t0row);
        join::Session::Stats s0{};
        std::vector<double> ms;
        uint64_t dg = 0xcbf29ce484222325ull;
        bool complete = true;
        for (int p = from; p < to; ++p) {
            if (std::chrono::steady_clock::now() > deadline) { complete = false; break; }
            if (p == t0row) s0 = s.stats();
            const auto a = std::chrono::steady_clock::now();
            s.step(tokens[size_t(p)], logits.data());
            const auto b = std::chrono::steady_clock::now();
            if (p >= t0row) {
                ms.push_back(std::chrono::duration<double, std::milli>(b - a).count());
                dg = digest(logits.data(), logits.size() * 4, dg);
            }
        }
        if (!complete || int(ms.size()) != to - t0row) {
            std::printf("  INCOMPLETE: %zu of %d timed rows before the deadline; no timing result\n", ms.size(), to - t0row);
            return 1;
        }
        const join::Session::Stats s1 = s.stats();
        std::vector<double> v = ms;
        std::sort(v.begin(), v.end());
        double sum = 0;
        for (double x : v) sum += x;
        std::printf("  ms/token: median %.3f  p10 %.3f  p90 %.3f  mean %.3f  (%.2f tok/s at the median, %.2f at the mean)\n",
                    v[v.size() / 2], v[v.size() / 10], v[v.size() * 9 / 10], sum / double(v.size()), 1000.0 / v[v.size() / 2],
                    1000.0 * double(v.size()) / sum);
        const auto& a = s0.pools;
        const auto& b = s1.pools;
        std::printf("  timed rows: host cache %" PRIu64 " hits, %" PRIu64 " misses (%.2f GiB read); card 0 %" PRIu64
                    " hits, card 1 %" PRIu64 ", half %" PRIu64 ", host %" PRIu64 "; promotions %" PRIu64 ", uploads %" PRIu64
                    " (%.2f GiB), file reads %" PRIu64 ", loans taken back %" PRIu64 ", skipped by the guard %" PRIu64 "\n",
                    s1.expert_hits - s0.expert_hits, s1.expert_misses - s0.expert_misses,
                    double(s1.expert_bytes_read - s0.expert_bytes_read) / double(1ull << 30), b.hits0 - a.hits0, b.hits1 - a.hits1,
                    b.half_hits - a.half_hits, b.misses - a.misses, b.promotions - a.promotions, b.uploads - a.uploads,
                    double(b.upload_bytes - a.upload_bytes) / double(1ull << 30), b.file_reads - a.file_reads,
                    b.loans_taken_back - a.loans_taken_back, b.skipped_by_guard - a.skipped_by_guard);
        std::printf("  logits digest of the timed rows %016" PRIx64 "\n  BENCH COMPLETE\n", dg);
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "nano-place-bench: %s\n", e.what());
        return 1;
    }
}
