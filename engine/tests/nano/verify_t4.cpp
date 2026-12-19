// nano-verify-t4: verify rows and their rollback (verify.hpp, plan step 8) against the token step of the same engine
// (T4), and drafting on the real session against plain decoding (T9 with drafting; draft.hpp).
//
// The session reads the recording's tokens [0, from) through the prompt reader and keeps that point (a host
// snapshot of the recurrent states; the history rows below `from` are never written again). Then:
//
// T4. Reference: tokens [from, to) by join::Session::step one at a time; every position's logits and a hash of every
// recurrent state and conv history and of the history rows below the position are kept. Verify: back at `from`, the
// same tokens in verify windows. Window sizes n run through 1..--max-rows and the kept counts k through 1..n in turn
// (every rejection point, full acceptance, and a cancellation after every row), with single steps between some windows.
// After each pass every row's logits must equal the step's byte for byte; after each keep the whole state must equal
// the step's at the new position. The rows past the new position are then poisoned (all bits set, in the three history
// planes of every attention block), so a later read of a stale row would show. Run it once with a range inside the first
// 2,048 positions and once across 2,048 (the indexed attention: --from 2040).
//
// T9 with drafting (--t9 G): from `from`, G tokens are sampled (--temp, --seed, --top-k, --top-p, --min-p) by Nano's
// sampler on the plain session (a step per token), then again with drafting at --depth through draft::Window, once
// with Strata's suffix lookup as the proposer and once with a proposer that offers the plain run's own continuation
// with one wrong token at a random place (so every acceptance length occurs). The tokens and the final state must be
// equal. History rows from `from` on are poisoned after every restore.
//
//   nano-verify-t4 --model GGUF --rows DIR --from A --to B [--max-rows 4] [--schedule control|fused] [--t9 G]
//                  [--depth 3] [--temp 1] [--seed 1] [--top-k 0] [--top-p 1] [--min-p 0.005] [--minutes 8]
//                  [--wait-minutes 120] [--device 0] [--cache-gib 16] [--capacity 4096]
//
// Locks: the pair (nano-model.lock, then gpu.lock), held from before the model is opened to the end; a watchdog ends
// the run --minutes after the locks were taken. Exit 0 all equal and complete; 1 a difference; 2 usage or run error;
// 3 no difference but incomplete (T4: not every (rows, kept) pair ran, the range was too short; T9: the oracle
// proposer reached no accepted proposal, rollback or fully used window); 76 the locks were not free in time; 77
// watchdog. --to - --from is at most 512.
#include "draft.hpp"
#include "join.hpp"
#include "join_parts.hpp"
#include "locks.hpp"
#include "prompt.hpp"
#include "sampler.hpp"
#include "trunk_common.hpp"
#include "verify.hpp"

#include <strata/spec/suffix_drafter.hpp>

#include <cuda_runtime.h>

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <random>
#include <set>
#include <string>
#include <thread>
#include <type_traits>
#include <vector>

using namespace strata::nano;

namespace {

constexpr int kMaxRows = 512;   // T4 rows of one run (the reference keeps 1 MiB of logits a row)

[[noreturn]] void usage(const std::string& why) {
    std::fprintf(stderr, "nano-verify-t4: %s\n", why.c_str());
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

void dget(void* h, const void* d, size_t n) {
    if (cudaMemcpy(h, d, n, cudaMemcpyDeviceToHost) != cudaSuccess) throw std::runtime_error("copy from card");
}

// everything a step leaves: the 32 recurrent states and conv histories, the history rows below the position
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

// history rows [q0, q1) of every attention block: all bits set
void poison(join::Session& s, int q0, int q1) {
    if (q1 <= q0) return;
    const join::Parts P = s.parts();
    const size_t kv = size_t(Dims::att_head) * 2, ik = size_t(Dims::idx_head) * 2, n = size_t(q1 - q0);
    for (int a = 0; a < 8; ++a) {
        const attn::DevHistory& h = P.hist[size_t(a)];
        if (cudaMemset(reinterpret_cast<uint8_t*>(h.k) + size_t(q0) * kv, 0xff, n * kv) != cudaSuccess ||
            cudaMemset(reinterpret_cast<uint8_t*>(h.v) + size_t(q0) * kv, 0xff, n * kv) != cudaSuccess ||
            cudaMemset(reinterpret_cast<uint8_t*>(h.ik) + size_t(q0) * ik, 0xff, n * ik) != cudaSuccess)
            throw std::runtime_error("cannot poison the history rows");
    }
    if (cudaDeviceSynchronize() != cudaSuccess) throw std::runtime_error("sync");
}

size_t first_diff(const float* a, const float* b, size_t n) {
    for (size_t i = 0; i < n; ++i)
        if (std::memcmp(a + i, b + i, 4) != 0) return i;
    return n;
}

// draft.hpp's Core on the session and its verify rows
struct Core {
    join::Session& s;
    verify::Rows& rows;
    std::vector<float> one = std::vector<float>(size_t(Dims::vocab)), many;
    int position() const { return s.position(); }
    const float* step(int t) {
        s.step(t, one.data());
        return one.data();
    }
    const float* pass(const int* t, int n) {
        many.resize(size_t(n) * Dims::vocab);
        rows.pass(t, n, many.data());
        return many.data();
    }
    void keep(int k) { rows.keep(k); }
};
struct Suffix {
    strata::spec::SuffixDrafter d;
    std::vector<int32_t> buf;
    void reset() { d.reset(); }
    void append(const int* t, int n) {
        buf.assign(t, t + n);
        d.append(buf.data(), buf.size());
    }
    int propose(int k, int* out) {
        buf.resize(size_t(k));
        const int n = d.propose(k, buf.data());
        for (int i = 0; i < n; ++i) out[i] = buf[size_t(i)];
        return n;
    }
};
// offers what really follows in `truth` (the plain run's inputs), with one wrong token at a random place or none
struct Oracle {
    const std::vector<int>* truth = nullptr;
    size_t at = 0;
    std::mt19937 rng{11};
    void reset() { at = 0; }
    void append(const int*, int n) { at += size_t(n); }
    int propose(int k, int* out) {
        const int r = int(rng() % 6);
        if (r == 0) return 0;
        int n = 0;
        for (; n < k && at + size_t(n) < truth->size(); ++n) out[n] = (*truth)[at + size_t(n)];
        if (r >= 3 && n > 0) out[rng() % uint32_t(n)] = int(rng() % 1000) + 1000;
        return n;
    }
};

}  // namespace

int main(int argc, char** argv) {
    std::string model_path, dir;
    int from = -1, to = -1, max_rows = 4, schedule = join::kControl, device = 0, capacity = 4096, t9 = 0, depth = 3;
    double minutes = 8.0, wait_minutes = 120.0, cache_gib = 16.0;
    sampling::Settings ss;
    ss.temperature = 1.0f;
    ss.min_p = 0.005f;
    ss.seed = 1;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&]() -> std::string { if (i + 1 >= argc) usage("missing value after " + a); return argv[++i]; };
        if (a == "--model") model_path = next();
        else if (a == "--rows") dir = next();
        else if (a == "--from") from = std::stoi(next());
        else if (a == "--to") to = std::stoi(next());
        else if (a == "--max-rows") max_rows = std::stoi(next());
        else if (a == "--schedule") {
            const std::string v = next();
            if (v == "control") schedule = join::kControl;
            else if (v == "fused") schedule = join::kFused;
            else usage("--schedule is control or fused");
        }
        else if (a == "--t9") t9 = std::stoi(next());
        else if (a == "--depth") depth = std::stoi(next());
        else if (a == "--temp") ss.temperature = std::stof(next());
        else if (a == "--seed") ss.seed = uint32_t(std::stoul(next()));
        else if (a == "--top-k") ss.top_k = std::stoi(next());
        else if (a == "--top-p") ss.top_p = std::stof(next());
        else if (a == "--min-p") ss.min_p = std::stof(next());
        else if (a == "--minutes") minutes = std::stod(next());
        else if (a == "--wait-minutes") wait_minutes = std::stod(next());
        else if (a == "--device") device = std::stoi(next());
        else if (a == "--cache-gib") cache_gib = std::stod(next());
        else if (a == "--capacity") capacity = std::stoi(next());
        else usage("unknown argument " + a);
    }
    if (model_path.empty() || dir.empty() || from < 1 || to < from) usage("needs --model, --rows, --from >= 1 and --to >= --from");
    if (max_rows < 2 || max_rows > 8) usage("--max-rows must be in 2..8");
    if (depth < 1 || depth > 7) usage("--depth must be in 1..7");
    if (t9 < 0 || (t9 == 0 && to == from)) usage("nothing to do: --to > --from (T4) or --t9 G");
    if (!std::isfinite(minutes) || minutes < 1.0 || minutes > 10.0) usage("--minutes must be in 1..10");
    if (!std::isfinite(wait_minutes) || wait_minutes < 0.0 || wait_minutes > 24 * 60) usage("--wait-minutes must be in 0..1440");
    if (!std::isfinite(cache_gib) || cache_gib < 1.0 || cache_gib > 64.0) usage("--cache-gib must be in 1..64");
    try {
        const std::vector<int> tokens = read_tokens(dir + "/tokens.txt");
        if (to > int(tokens.size())) usage("--to beyond the recording's tokens");
        if (to > capacity || from >= capacity || t9 > capacity - from) usage("the run does not fit --capacity");
        if (to - from > kMaxRows) usage("--to - --from must be at most " + std::to_string(kMaxRows));

        locks::Pair locks;
        if (!locks.take(wait_minutes)) {
            std::printf("nano-verify-t4: nothing evaluated: the lock pair was not free within %.1f minutes\n", wait_minutes);
            return 76;
        }
        const auto t0 = std::chrono::steady_clock::now();
        std::thread([minutes] {
            std::this_thread::sleep_for(std::chrono::duration<double>(minutes * 60.0));
            std::fprintf(stderr, "nano-verify-t4: watchdog: the %.1f-minute bound since the locks ran out\n", minutes);
            std::fflush(stderr);
            std::_Exit(77);
        }).detach();
        auto secs = [&] { return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(); };
        Model m(model_path);
        // host memory besides the expert cache: 3 GiB of buffers and snapshots, and the reference's logits and the
        // verify rows' (1 MiB a row each)
        const uint64_t own = uint64_t(to - from + max_rows + 4) * Dims::vocab * 4;
        const uint64_t cache_bytes = join::admit(m, uint64_t(cache_gib * double(1ull << 30)), 3 * kGiB + own);
        auto fetch = join::pread_fetch(m);
        join::Options opt;
        opt.device = device;
        opt.capacity = capacity;
        opt.expert_cache_bytes = cache_bytes;
        join::Session s(m, fetch, opt);
        fetch = {};
        s.set_schedule(schedule);
        verify::Rows vr(s, std::max(max_rows, depth + 1));
        std::fprintf(stderr, "trunk on card %d after %.1f s\n", device, secs());

        // the common start: tokens [0, from) through the prompt reader
        std::vector<float> start_logits(size_t(Dims::vocab));
        {
            prompt::Reader rd(s);
            rd.read(tokens.data(), from, start_logits.data());
        }
        const std::vector<uint8_t> snap = s.snapshot();
        std::printf("start: %d prompt rows read (%.1f s)\n", from, secs());
        const size_t V = size_t(Dims::vocab);
        uint64_t differ = 0;
        bool incomplete = false;
        std::set<std::pair<int, int>> covered;
        auto fail = [&](const std::string& what) {
            ++differ;
            std::printf("  DIFFER %s\n", what.c_str());
        };

        if (to > from) {
            // T4 reference: single steps
            const int N = to - from;
            if (s.untouched() - int64_t(size_t(N) * V * 4) < int64_t(8 * kGiB))
                throw std::runtime_error("below the owner's 8 GiB memory floor (the reference logits)");
            std::vector<float> ref(size_t(N) * V);
            std::vector<uint64_t> ref_state(size_t(N) + 1);
            ref_state[0] = state_hash(s);
            for (int i = 0; i < N; ++i) {
                s.step(tokens[size_t(from + i)], ref.data() + size_t(i) * V);
                ref_state[size_t(i) + 1] = state_hash(s);
            }
            std::printf("T4 reference: %d steps (%.1f s)\n", N, secs());
            s.restore(snap, from);
            poison(s, from, to);
            if (state_hash(s) != ref_state[0]) fail("the state after restore");
            // verify windows: (n, k) through every pair in turn, a single step after every third window
            // T11: reuse the same Rows object for a full-width call, one row and
            // a full-width call again. Only one row survives the first call.
            // The rejected history is poisoned below before the narrow call.
            std::vector<std::pair<int, int>> pairs = {{max_rows, 1}, {1, 1}, {max_rows, 2}};
            for (int n = 1; n <= max_rows; ++n)
                for (int k = 1; k <= n; ++k)
                    if (n != 1 && !(n == max_rows && k <= 2)) pairs.push_back({n, k});
            std::vector<float> lg(size_t(max_rows) * V);
            uint64_t windows = 0, steps = 0, rows_cmp = 0, keeps_cmp = 0, rollbacks = 0;
            size_t pi = 0;
            int q = from;
            while (q < to) {
                if (windows >= 3 && windows % 3 == 2 && steps < windows / 3) {   // a single step between windows
                    std::vector<float> one(V);
                    s.step(tokens[size_t(q)], one.data());
                    ++steps;
                    const size_t d = first_diff(one.data(), ref.data() + size_t(q - from) * V, V);
                    if (d != V) fail("step at " + std::to_string(q) + ", logit " + std::to_string(d));
                    ++q;
                    if (state_hash(s) != ref_state[size_t(q - from)]) fail("state after the step at " + std::to_string(q - 1));
                    continue;
                }
                auto [n, k] = pairs[pi++ % pairs.size()];
                n = std::min(n, to - q);
                k = std::min(k, n);
                covered.insert({n, k});   // the pair that really ran (after clamping at the range's end)
                if (windows < 3) std::memset(lg.data(), 0xff, lg.size() * sizeof(float));
                vr.pass(tokens.data() + q, n, lg.data());
                ++windows;
                for (int i = 0; i < n; ++i) {
                    const size_t d = first_diff(lg.data() + size_t(i) * V, ref.data() + size_t(q - from + i) * V, V);
                    ++rows_cmp;
                    if (d != V) fail("window at " + std::to_string(q) + " of " + std::to_string(n) + ", row " +
                                     std::to_string(i) + ", logit " + std::to_string(d));
                }
                vr.keep(k);
                rollbacks += k < n;
                ++keeps_cmp;
                if (s.position() != q + k) fail("position after keep " + std::to_string(k) + " of " + std::to_string(n));
                if (state_hash(s) != ref_state[size_t(q - from + k)])
                    fail("state after keep " + std::to_string(k) + " of " + std::to_string(n) + " at " + std::to_string(q));
                poison(s, q + k, q + n);
                if (windows == 3 && n == max_rows && !differ)
                    std::printf("T11 poisoned verify widths %d/1/%d equal\n", max_rows, max_rows);
                q += k;
            }
            std::printf("T4 verify rows: %llu windows (sizes 1..%d, every kept count), %llu single steps between "
                        "them, %llu rows and %llu keeps compared, %llu rollbacks (%.1f s)\n",
                        (unsigned long long) windows, max_rows, (unsigned long long) steps,
                        (unsigned long long) rows_cmp, (unsigned long long) keeps_cmp,
                        (unsigned long long) rollbacks, secs());
            const auto vs = vr.stats();
            if (vs.rollbacks != rollbacks || vs.passes != windows) fail("verify::Rows counters");
            if (covered.size() != pairs.size()) {
                incomplete = true;
                std::printf("  INCOMPLETE: %zu of %zu (rows, kept) pairs ran; widen --to - --from\n", covered.size(),
                            pairs.size());
            }
        }

        if (t9) {
            // plain: a step per token
            auto plain_run = [&](std::vector<int>& out) {
                s.restore(snap, from);
                poison(s, from, std::min(capacity, from + t9 + 8));
                sampling::Chain ch(ss);
                const float* l = start_logits.data();
                std::vector<float> one(V);
                for (int g = 0; g < t9; ++g) {
                    const int t = ch.select(l, Dims::vocab);
                    if (t < 0) throw std::runtime_error("nonfinite logits");
                    out.push_back(t);
                    if (g + 1 == t9) break;
                    s.step(t, one.data());
                    l = one.data();
                }
                return state_hash(s);
            };
            std::vector<int> plain;
            const uint64_t plain_state = plain_run(plain);
            std::printf("T9 plain: %d tokens (%.1f s)\n", t9, secs());
            std::vector<int> truth(tokens.begin(), tokens.begin() + from);   // the plain run's inputs
            truth.insert(truth.end(), plain.begin(), plain.end() - 1);
            truth.resize(truth.size() + 16, 0);
            const std::vector<int> context(tokens.begin(), tokens.begin() + from);
            auto drafted_run = [&](auto& proposer, const char* name, bool exercise) {
                s.restore(snap, from);
                poison(s, from, std::min(capacity, from + t9 + 8));
                Core core{s, vr};
                draft::Window<Core, std::decay_t<decltype(proposer)>> win(core, proposer, depth, Dims::vocab, capacity,
                                                                          8192);
                win.begin(context);
                sampling::Chain ch(ss);
                const float* l = start_logits.data();
                std::vector<int> out;
                for (int g = 0; g < t9; ++g) {
                    const int t = ch.select(l, Dims::vocab);
                    if (t < 0) throw std::runtime_error("nonfinite logits");
                    out.push_back(t);
                    if (g + 1 == t9) break;
                    l = win.advance(t, t9 - g - 1);
                }
                win.settle();
                const uint64_t st = state_hash(s);
                size_t same = 0;
                while (same < out.size() && same < plain.size() && out[same] == plain[same]) ++same;
                const auto& c = win.total();
                std::printf("T9 drafted (%s, depth %d): %zu tokens, first %zu equal to plain; %llu of %llu proposals "
                            "accepted, %llu passes, %llu steps, %llu rollbacks, %llu full windows (%.1f s)\n",
                            name, depth, out.size(), same, (unsigned long long) c.accepted,
                            (unsigned long long) c.offered, (unsigned long long) c.passes,
                            (unsigned long long) c.steps, (unsigned long long) c.rollbacks,
                            (unsigned long long) c.full, secs());
                if (exercise && (c.accepted == 0 || c.rollbacks == 0 || c.full == 0)) {
                    incomplete = true;
                    std::printf("  INCOMPLETE: the %s proposer did not reach accepted proposals, rollbacks and fully "
                                "used windows\n", name);
                }
                if (out != plain) fail(std::string("T9 tokens with the ") + name + " proposer, first difference at " +
                                       std::to_string(same));
                if (st != plain_state) fail(std::string("T9 final state with the ") + name + " proposer");
            };
            Suffix suffix;
            drafted_run(suffix, "suffix", false);   // natural text: proposals may be rare
            Oracle oracle;
            oracle.truth = &truth;
            drafted_run(oracle, "oracle", true);
        }
        const auto st = s.stats();
        std::printf("experts: %llu hits, %llu misses; router ties replayed %llu\n",
                    (unsigned long long) st.expert_hits, (unsigned long long) st.expert_misses,
                    (unsigned long long) st.ties);
        std::printf("%s (%.1f s)\n", differ ? "DIFFER" : incomplete ? "INCOMPLETE (no difference)" : "ALL EQUAL", secs());
        return differ ? 1 : incomplete ? 3 : 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "nano-verify-t4: %s\n", e.what());
        return 2;
    }
}
