// nano-join-t11: T11 of plan R4 (4.8) on whole tokens: the faults the session's own tests did not reach. A failed
// request must fail cleanly or be retried once, and the next good request must equal a fresh engine.
//
// The same token IDs (a recording's tokens.txt, teacher forcing) run twice, each through a newly built session in
// the block-sum arithmetic with the pools (card 0 and card 1 slots, promotion, history slots lent to experts):
//   fresh  rows 0..to-1 without faults: per row one digest of T3's stages (every block's output streams; recurrent
//          blocks' convolution history and whole state; attention blocks' normalised read, attention output, its
//          projection and new K, V and index-key rows; routed blocks' input, latent, picks, weights, tie, every rank's
//          result and their sum) and the logits; on the last row every history row written so far (a late copy into
//          a lent slot shows there).
//   faults a second session over the same rows with the faults below injected (Session::inject); every row that
//          completes must give the fresh run's digest.
// A fault case is armed from its first row and stays armed over its range of rows until it fires (fault_reached()).
// When a step fails, the reason must be the case's own, the position unchanged, and the session must either refuse
// further work (step and snapshot refused until restore(); then restore to the row's snapshot and step again) or
// take the same row again at once (a fault at the token boundary, before the graph started: retried once). Either
// way the row's digest must then equal the fresh run's. Cases:
//   short-read    an expert matrix read from the file comes back short (the cache's miss, or a promotion's read)
//   upload        an upload into a card slot reports a failed transfer
//   card1         a card 1 copy of picks reports a failed transfer (needs --device1)
//   stale-first   (fused) the previous generation's route and result packets of routed block 0, poisoned (error
//                 flag set), are visible for 20 ms before the real ones; the step must succeed
//   stale-last    the same for the last routed block
//   stale-card1   (fused) the same for a routed block that has a rank on card 1 in that step, so card 0 also waits
//                 on card 1's packet under a stale, poisoned one: re-armed each row on the block with the most card 1
//                 ranks in the previous row until a step shows one there (a step without one does not count)
//   take-back     a loan taken back reports a failed transfer after its upload was dropped, before its resident
//                 went home (the first loan row is --capacity - 6528: K and V planes hold 6528 rows a slot)
// The fresh run must compute ranks in lent slots before the first loan row and take loans back after it, or the
// take-back case would not test what it names.
//
//   nano-join-t11 --model GGUF --rows DIR [--to 72] [--schedule fused|control] [--capacity 6592] [--slots0 16]
//                 [--slots1 64] [--device1 1] [--promote0 8] [--promote1 8] [--lend-margin 32] [--minutes 7]
//                 [--wait-minutes 120] [--cache-gib 16]
// --device1 -1: no card 1 (the card1 and stale-card1 cases are not run and the summary says so).
// On the control schedule the stale cases are not run (the coordinator's packets are the fused schedule's).
// Locks: nano-model.lock then gpu.lock (the pair), held at most --minutes from the acquisition.
// Output: one line per case, "T11 <case>: row R failed as injected (<reason>); refused until restore; row R equal to
// the fresh engine" (or "retried once" for a fault before the graph started; stale cases: "row R equal ... with stale
// packets visible"), and at the end "T11 session faults ALL EQUAL (rows 0..to-1 complete, N cases)".
// Exit 0: every case reached and every row equal; 1: a difference, a wrong reason or a case not reached; 2: usage or
// run error (also the time bound); 76: the locks were not obtained; 77: the watchdog.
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
    std::fprintf(stderr, "nano-join-t11: %s\n", why.c_str());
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

uint64_t digest(const void* p, size_t n, uint64_t h = 0x9e3779b97f4a7c15ull) {
    const auto* b = static_cast<const uint8_t*>(p);
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        uint64_t w;
        std::memcpy(&w, b + i, 8);
        h = (h ^ w) * 0x100000001b3ull;
        h ^= h >> 29;
    }
    for (; i < n; ++i) h = (h ^ b[i]) * 0x100000001b3ull;
    return h ^ n;
}

using join::Session;

struct Case {
    std::string name;
    int fault = Session::kNoFault, routed = -1, ms = 0;
    int row = 0, until = 0;           // armed from the first free row at or after `row`, at the latest to `until`
    std::string reason;               // the failed step's message contains it (empty: the step must succeed)
    bool card1 = false;               // stale-card1: counts only where the block has a card 1 rank
    bool done = false, closed = false;   // fired and checked; its range ended (reported either way)
};

// What one row gave: its digest and, per routed block, the ranks card 1 and lent slots computed.
struct Row {
    uint64_t d = 0;
    std::vector<int> card1;           // [routed]
    int lent = 0;
};

}  // namespace

int main(int argc, char** argv) {
    std::string model_path, dir, sched = "fused";
    bool plain_card = false;
    int to = 72, capacity = 6592;
    double minutes = 7.0, wait_minutes = 120.0, cache_gib = 16.0;
    join::PoolOptions po;
    po.slots0 = 16;
    po.slots1 = 64;
    po.device1 = 1;
    po.promote0 = 8;
    po.promote1 = 8;
    po.lend = true;
    po.lend_margin = 32;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&]() -> std::string {
            if (i + 1 >= argc) usage(a + " needs a value");
            return argv[++i];
        };
        if (a == "--model") model_path = next();
        else if (a == "--plain-card") plain_card = true;
        else if (a == "--rows") dir = next();
        else if (a == "--to") to = std::stoi(next());
        else if (a == "--schedule") sched = next();
        else if (a == "--capacity") capacity = std::stoi(next());
        else if (a == "--slots0") po.slots0 = std::stoi(next());
        else if (a == "--slots1") po.slots1 = std::stoi(next());
        else if (a == "--device1") po.device1 = std::stoi(next());
        else if (a == "--promote0") po.promote0 = std::stoi(next());
        else if (a == "--promote1") po.promote1 = std::stoi(next());
        else if (a == "--lend-margin") po.lend_margin = std::stoi(next());
        else if (a == "--minutes") minutes = std::stod(next());
        else if (a == "--wait-minutes") wait_minutes = std::stod(next());
        else if (a == "--cache-gib") cache_gib = std::stod(next());
        else usage("unknown option " + a);
    }
    if (model_path.empty() || dir.empty()) usage("needs --model and --rows");
    if (sched != "fused" && sched != "control") usage("--schedule is fused or control");
    const bool fused = sched == "fused";
    if (!std::isfinite(minutes) || minutes < 1.0 || minutes > 10.0) usage("--minutes must be in 1..10");
    if (po.device1 < 0) {
        po.slots1 = 0;
        po.promote1 = 0;
    }
    if (po.slots0 < 1) usage("--slots0 must be at least 1");
    // the first loan row of the K and V planes (a slot holds 6528 rows of 512 bytes)
    constexpr int kRowsPerSlot = int(xp::kExpertBytes / 512);
    if (capacity <= kRowsPerSlot) usage("--capacity must exceed 6528 (the take-back case needs a loan)");
    const int loan_row = capacity - (capacity / kRowsPerSlot) * kRowsPerSlot;
    if (loan_row < std::max(po.lend_margin + 8, 40) || loan_row + 4 > to)
        usage("the first loan row (--capacity - 6528 k) must lie in max(lend-margin + 8, 40) .. --to - 4");
    if (to > capacity) usage("--to beyond --capacity");
    try {
        const std::vector<int> tokens = read_tokens(dir + "/tokens.txt");
        if (to > int(tokens.size())) usage("--to beyond the recording's tokens");
        locks::Pair locks;
        if (!locks.take(wait_minutes)) {
            std::printf("nano-join-t11: the lock pair was not free within %.1f minutes\n", wait_minutes);
            return 76;
        }
        const auto t0 = std::chrono::steady_clock::now();
        const auto deadline = t0 + std::chrono::duration<double>(minutes * 60.0 - 20.0);
        std::thread([minutes] {
            std::this_thread::sleep_for(std::chrono::duration<double>(minutes * 60.0));
            std::fprintf(stderr, "nano-join-t11: watchdog: the %.1f-minute bound since the locks ran out\n", minutes);
            std::fflush(stderr);
            std::_Exit(77);
        }).detach();
        Model m(model_path);
        const int routed = int(m.routed_blocks().size());
        const uint64_t cache_bytes = join::admit(m, uint64_t(cache_gib * double(1ull << 30)), 3 * kGiB);
        join::Options opt;
        opt.capacity = capacity;
        opt.expert_cache_bytes = cache_bytes;
        opt.arith = plain_card ? join::kPlainCard : join::kBlockSum;
        opt.pools = po;
        opt.schedule = fused ? join::kFused : join::kControl;

        std::vector<float> logits(Dims::vocab);
        std::vector<uint8_t> buf;
        // one step with the probe: its digest and its rank counts
        auto step = [&](Session& s, int p, Row& row) {
            row = Row{};
            row.card1.assign(size_t(routed), 0);
            uint64_t h = 0x243f6a8885a308d3ull;
            auto put = [&](const void* dev, size_t bytes) {
                buf.resize(bytes);
                s.get(buf.data(), dev, bytes);
                h = digest(buf.data(), bytes, h);
            };
            s.step(tokens[size_t(p)], logits.data(), [&](const join::BlockView& v) {
                put(v.streams, size_t(Dims::width) * 3 * 4);
                if (v.conv) put(v.conv, 16896ull * 3 * 4);          // recurrent blocks: convolution history
                if (v.state) put(v.state, 24ull * 64 * 128 * 4);    // and the whole state (as T3)
                if (v.x_att) put(v.x_att, size_t(Dims::width) * 4);
                if (v.att) put(v.att, 4096ull * 4);
                if (v.att_y) put(v.att_y, size_t(Dims::width) * 4);
                if (v.hist_k) {   // the new rows; on the last row every row written so far
                    const size_t lo = p + 1 == to ? 0 : size_t(v.position), n = size_t(v.position) + 1 - lo;
                    put(v.hist_k + lo * Dims::att_head, n * Dims::att_head * 2);
                    put(v.hist_v + lo * Dims::att_head, n * Dims::att_head * 2);
                    put(v.hist_ik + lo * Dims::idx_head, n * Dims::idx_head * 2);
                }
                if (v.routed >= 0) {
                    put(v.x_moe, size_t(Dims::width) * 4);
                    put(v.latent, size_t(xp::kIn) * 4);
                    put(v.moe_sum, size_t(xp::kIn) * 4);
                    h = digest(v.picks, 40, h);
                    h = digest(v.weights, 40, h);
                    h = digest(&v.tie, 4, h);
                    h = digest(v.expert_out, size_t(xp::kUsed) * xp::kIn * 4, h);
                    const xp::Placement& pl = s.placement();
                    for (int k = 0; k < xp::kUsed; ++k) {
                        const int src = v.src ? v.src[k] : 0;
                        if (src == 2) ++row.card1[size_t(v.routed)];
                        const xp::Home hm = pl.at(v.routed, v.picks[k]);
                        if (src == 1 && xp::home_place(hm) == xp::Place::Card0 && xp::home_slot(hm) >= po.slots0) ++row.lent;
                    }
                }
            });
            row.d = digest(logits.data(), logits.size() * 4, h);
        };
        auto in_time = [&](int p) {
            if (std::chrono::steady_clock::now() > deadline) {
                std::printf("nano-join-t11: the time bound ran out at row %d; no result\n", p);
                std::exit(2);
            }
        };

        // ---------------------------------------------------------------------------------------- the fresh run
        std::vector<uint64_t> ref(static_cast<size_t>(to), 0);
        int lent_before = 0;
        uint64_t taken_fresh = 0;
        {
            auto fetch = join::pread_fetch(m);
            Session s(m, fetch, opt);
            fetch = {};
            std::fprintf(stderr, "fresh session ready after %.1f s\n",
                         std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
            Row row;
            for (int p = 0; p < to; ++p) {
                in_time(p);
                step(s, p, row);
                ref[size_t(p)] = row.d;
                if (p < loan_row) lent_before += row.lent;
            }
            taken_fresh = s.stats().pools.loans_taken_back;
        }
        std::printf("fresh: rows 0..%d, %d ranks from lent slots before row %d, %" PRIu64 " loans taken back\n", to - 1,
                    lent_before, loan_row, taken_fresh);
        int failures = 0;
        if (!lent_before || !taken_fresh) {
            std::printf("T11 take-back: the fresh run computed no rank in a lent slot or took no loan back; the case would "
                        "not test a lent slot\n");
            ++failures;
        }

        // ---------------------------------------------------------------------------------------- the faults
        std::vector<Case> cases;
        auto add = [&](const std::string& name, int fault, int r, int ms, int row, int until, const std::string& reason,
                       bool c1 = false) {
            Case c;
            c.name = name;
            c.fault = fault;
            c.routed = r;
            c.ms = ms;
            c.row = row;
            c.until = until;
            c.reason = reason;
            c.card1 = c1;
            cases.push_back(c);
        };
        add("short-read", Session::kShortRead, -1, 0, 2, 9, "short read of an expert matrix");
        add("upload", Session::kUploadFail, -1, 0, 10, 17, "pools: upload: ");
        if (po.device1 >= 0) add("card1", Session::kCard1Fail, -1, 0, 18, 25, "pools: card 1 picks: ");
        if (fused) {
            add("stale-first", Session::kStale, 0, 20, 26, 26, "");
            add("stale-last", Session::kStale, routed - 1, 20, 27, 27, "");
            if (po.device1 >= 0) add("stale-card1", Session::kStale, -1, 20, 28, loan_row - 6, "", true);
        }
        add("take-back", Session::kTakeBackFail, -1, 0, loan_row - 4, to - 1, "pools: upload: ");

        auto fetch = join::pread_fetch(m);
        Session s(m, fetch, opt);
        fetch = {};
        std::fprintf(stderr, "fault session ready after %.1f s\n",
                     std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
        size_t ci = 0;
        Case* armed = nullptr;
        int armed_until = -1;
        Row row, last;
        last.card1.assign(size_t(routed), 0);
        auto equal = [&](int p, const Row& r, const char* what) {
            if (r.d == ref[size_t(p)]) return true;
            std::printf("T11 %s: row %d differs from the fresh engine\n", what, p);
            ++failures;
            return false;
        };
        for (int p = 0; p < to; ++p) {
            in_time(p);
            while (!armed && ci < cases.size() && cases[ci].row <= p) {
                if (p > cases[ci].until) {   // its rows went by while an earlier case was armed (cannot happen: the
                    ++ci;                    // ranges are disjoint; reported as not reached below)
                    continue;
                }
                armed = &cases[ci++];
                armed_until = armed->until;
            }
            int target = armed ? armed->routed : -1;
            if (armed && armed->card1) {   // the block with the most card 1 ranks in the previous row
                target = int(std::max_element(last.card1.begin(), last.card1.end()) - last.card1.begin());
                if (!last.card1[size_t(target)]) target = -1;   // none yet: this row runs unarmed
            }
            const bool arm = armed && (!armed->card1 || target >= 0);
            if (arm) s.inject(armed->fault, target, armed->ms);
            std::vector<uint8_t> snap;
            if (arm && !armed->reason.empty()) snap = s.snapshot();
            std::string err;
            try {
                step(s, p, row);
            } catch (const std::exception& e) {
                err = e.what();
            }
            const int hit = arm ? s.fault_reached() : Session::kNoFault;
            if (arm) s.inject(Session::kNoFault, -1);
            if (err.empty()) {
                equal(p, row, armed ? armed->name.c_str() : "row");
                if (arm && hit == armed->fault) {
                    if (!armed->reason.empty()) {
                        std::printf("T11 %s: the fault fired at row %d but the step completed\n", armed->name.c_str(), p);
                        ++failures;
                        armed->done = true;
                    } else if (!armed->card1 || row.card1[size_t(target)] > 0) {
                        std::printf("T11 %s: row %d equal to the fresh engine with stale packets of routed block %d "
                                    "visible for %d ms%s\n", armed->name.c_str(), p, target, armed->ms,
                                    armed->card1 ? (" (" + std::to_string(row.card1[size_t(target)]) +
                                                    " ranks on card 1)").c_str() : "");
                        armed->done = true;
                    }
                }
            } else {
                if (!arm || hit != armed->fault || armed->reason.empty() || err.find(armed->reason) == std::string::npos) {
                    std::printf("T11 %s: row %d failed unexpectedly: %s\n", armed ? armed->name.c_str() : "row", p, err.c_str());
                    return 1;
                }
                if (s.position() != p) {
                    std::printf("T11 %s: the failed step moved the position to %d\n", armed->name.c_str(), s.position());
                    return 1;
                }
                std::string how;
                try {   // the next request without a restore: refused, or (a boundary fault) the row again
                    step(s, p, row);
                    how = "retried once";
                } catch (const std::exception& e) {
                    if (std::string(e.what()).find("a step failed; reset(), load() or restore() first") == std::string::npos) {
                        std::printf("T11 %s: the retry of row %d failed: %s\n", armed->name.c_str(), p, e.what());
                        return 1;
                    }
                    bool refused = false;
                    try {
                        (void) s.snapshot();
                    } catch (const std::exception&) {
                        refused = true;
                    }
                    if (!refused) {
                        std::printf("T11 %s: a snapshot of the failed session was not refused\n", armed->name.c_str());
                        return 1;
                    }
                    s.restore(snap, p);
                    step(s, p, row);
                    how = "refused until restore";
                }
                if (equal(p, row, armed->name.c_str()))
                    std::printf("T11 %s: row %d failed as injected (%s); %s; row %d equal to the fresh engine\n",
                                armed->name.c_str(), p, err.c_str(), how.c_str(), p);
                armed->done = true;
            }
            last = row;
            if (armed && (armed->done || p >= armed_until)) {
                armed->closed = true;
                if (!armed->done) {
                    std::printf("T11 %s: not reached in rows %d..%d\n", armed->name.c_str(), armed->row, p);
                    ++failures;
                }
                armed = nullptr;
            }
        }
        int reached = 0;
        for (const Case& c : cases) {
            reached += c.done;
            if (!c.done && !c.closed) {
                std::printf("T11 %s: not reached\n", c.name.c_str());
                ++failures;
            }
        }
        const auto st = s.stats().pools;
        std::printf("faults: %" PRIu64 " loans taken back, %" PRIu64 " uploads, %" PRIu64 " card 1 hits\n",
                    st.loans_taken_back, st.uploads, st.hits1);
        if (po.device1 < 0) std::printf("note: no card 1 (--device1 -1): the card1 and stale-card1 cases were not run\n");
        if (!fused) std::printf("note: control schedule: the stale cases (fused coordinator packets) were not run\n");
        if (failures) {
            std::printf("T11 session faults: %d problems\n", failures);
            return 1;
        }
        std::printf("T11 session faults ALL EQUAL (rows 0..%d complete, %d cases)\n", to - 1, reached);
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "nano-join-t11: %s\n", e.what());
        return 2;
    }
}
