// nano-draft-bench: M11 of plan R4 (step 8), drafting from the context against plain decoding on one prompt. One arm
// per process run (the page cache and the expert cache are then the same for every arm that starts the same way).
//
// The prompt (prompt_tokens of a .tok.json fixture, e.g. strata/nano/step0/fixtures/E.tok.json) is read through the
// prompt reader (untimed); then up to --gen tokens are generated with Nano's sampler (--temp, --seed, --top-k,
// --top-p, --min-p; the maker's values by default) until the end token, plainly (--draft 0) or with drafting at the
// fixed depth --draft D (draft.hpp, Strata's suffix lookup). Only the generation is timed. Printed: tokens, seconds,
// tok/s, the drafting counters (proposals offered and accepted, passes, single steps, rollbacks, full windows), the
// expert cache's hits and misses during the generation, and a digest of the generated tokens: every arm of the same
// prompt and sampler settings must print the same digest (drafting never changes the tokens).
//
// --count (not a timing run): every verify pass also reports, per routed block, its rows x 10 picks and the number of
// distinct experts among them (the union of missing experts per verify window: every expert is on the host in this
// session), summed over the run.
//
//   nano-draft-bench --model GGUF --tokens FILE.tok.json [--gen 256] [--draft 0..7] [--schedule control|fused]
//                    [--temp 1] [--seed 1] [--top-k 0] [--top-p 1] [--min-p 0.005] [--count] [--minutes 8]
//                    [--wait-minutes 120] [--device 0] [--cache-gib 16] [--capacity 8192]
//
// Locks: the pair (nano-model.lock, then gpu.lock), held to the end; a watchdog ends the run --minutes after the
// locks were taken. Exit 0 complete; 1 incomplete (the bound ran out: no throughput is printed); 2 usage or run error;
// 76 the locks were not free in time.
#include "draft.hpp"
#include "join.hpp"
#include "join_parts.hpp"
#include "locks.hpp"
#include "memory.hpp"
#include "prompt.hpp"
#include "sampler.hpp"
#include "verify.hpp"

#include <strata/spec/suffix_drafter.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <iterator>
#include <memory>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

using namespace strata::nano;

namespace {

[[noreturn]] void usage(const std::string& why) {
    std::fprintf(stderr, "nano-draft-bench: %s\n", why.c_str());
    std::exit(2);
}

std::vector<int> read_prompt(const std::string& path) {
    std::ifstream in(path);
    if (!in) usage("cannot read " + path);
    const std::string text((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    const size_t key = text.find("\"prompt_tokens\"");
    const size_t open = key == std::string::npos ? key : text.find('[', key);
    const size_t close = open == std::string::npos ? open : text.find(']', open);
    if (close == std::string::npos) usage("no prompt_tokens array in " + path);
    std::string body = text.substr(open + 1, close - open - 1);
    std::replace(body.begin(), body.end(), ',', ' ');
    std::istringstream ss(body);
    std::vector<int> t;
    long long v;
    while (ss >> v) {
        if (v < 0 || v >= Dims::vocab) usage("token outside the vocabulary in " + path);
        t.push_back(int(v));
    }
    if (t.empty()) usage("an empty prompt in " + path);
    return t;
}

struct Union {
    uint64_t picks = 0, distinct = 0, windows = 0, rows = 0;
};

struct Core {
    join::Session& s;
    verify::Rows& rows;
    Union* count = nullptr;
    std::vector<float> one = std::vector<float>(size_t(Dims::vocab)), many;
    int position() const { return s.position(); }
    const float* step(int t) {
        s.step(t, one.data());
        return one.data();
    }
    const float* pass(const int* t, int n) {
        many.resize(size_t(n) * Dims::vocab);
        prompt::Probe probe;
        if (count) {
            ++count->windows;
            count->rows += uint64_t(n);
            probe = [this](const prompt::RowsView& v) {
                if (v.routed < 0 || !v.picks) return;
                std::vector<int32_t> p(v.picks, v.picks + size_t(v.rows) * 10);
                count->picks += p.size();
                std::sort(p.begin(), p.end());
                count->distinct += uint64_t(std::unique(p.begin(), p.end()) - p.begin());
            };
        }
        rows.pass(t, n, many.data(), probe);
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

}  // namespace

int main(int argc, char** argv) {
    std::string model_path, tok_path;
    int gen = 256, depth = 0, schedule = join::kControl, device = 0, capacity = 8192;
    double minutes = 8.0, wait_minutes = 120.0, cache_gib = 16.0;
    bool count = false;
    sampling::Settings ss;
    ss.temperature = 1.0f;
    ss.min_p = 0.005f;
    ss.seed = 1;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&]() -> std::string { if (i + 1 >= argc) usage("missing value after " + a); return argv[++i]; };
        if (a == "--model") model_path = next();
        else if (a == "--tokens") tok_path = next();
        else if (a == "--gen") gen = std::stoi(next());
        else if (a == "--draft") depth = std::stoi(next());
        else if (a == "--schedule") {
            const std::string v = next();
            if (v == "control") schedule = join::kControl;
            else if (v == "fused") schedule = join::kFused;
            else usage("--schedule is control or fused");
        }
        else if (a == "--temp") ss.temperature = std::stof(next());
        else if (a == "--seed") ss.seed = uint32_t(std::stoul(next()));
        else if (a == "--top-k") ss.top_k = std::stoi(next());
        else if (a == "--top-p") ss.top_p = std::stof(next());
        else if (a == "--min-p") ss.min_p = std::stof(next());
        else if (a == "--count") count = true;
        else if (a == "--minutes") minutes = std::stod(next());
        else if (a == "--wait-minutes") wait_minutes = std::stod(next());
        else if (a == "--device") device = std::stoi(next());
        else if (a == "--cache-gib") cache_gib = std::stod(next());
        else if (a == "--capacity") capacity = std::stoi(next());
        else usage("unknown argument " + a);
    }
    if (model_path.empty() || tok_path.empty()) usage("needs --model and --tokens");
    if (gen < 1 || depth < 0 || depth > 7) usage("--gen must be positive and --draft in 0..7");
    if (count && depth == 0) usage("--count needs --draft");
    if (capacity < 1 || capacity > 262144) usage("--capacity must be in 1..262144");
    if (!std::isfinite(minutes) || minutes < 1.0 || minutes > 10.0) usage("--minutes must be in 1..10 (the model lock is shared)");
    if (!std::isfinite(wait_minutes) || wait_minutes < 0.0 || wait_minutes > 24 * 60) usage("--wait-minutes must be in 0..1440");
    if (!std::isfinite(cache_gib) || cache_gib < 1.0 || cache_gib > 64.0) usage("--cache-gib must be in 1..64");
    try {
        const std::vector<int> prompt_tokens = read_prompt(tok_path);
        const int n = int(prompt_tokens.size());
        if (n >= capacity || gen > capacity - n) usage("the prompt and --gen do not fit --capacity");

        locks::Pair locks;
        if (!locks.take(wait_minutes)) {
            std::printf("nano-draft-bench: nothing run: the lock pair was not free within %.1f minutes\n", wait_minutes);
            return 76;
        }
        const auto t0 = std::chrono::steady_clock::now();
        std::thread([minutes] {
            std::this_thread::sleep_for(std::chrono::duration<double>(minutes * 60.0));
            std::printf("INCOMPLETE: the %.1f-minute bound since the locks ran out\n", minutes);
            std::fflush(stdout);
            std::_Exit(1);
        }).detach();
        auto secs = [&](std::chrono::steady_clock::time_point from) {
            return std::chrono::duration<double>(std::chrono::steady_clock::now() - from).count();
        };
        Model m(model_path);
        const uint64_t cache_bytes = join::admit(m, uint64_t(cache_gib * double(1ull << 30)), 3 * kGiB);
        auto fetch = join::pread_fetch(m);
        join::Options opt;
        opt.device = device;
        opt.capacity = capacity;
        opt.expert_cache_bytes = cache_bytes;
        join::Session s(m, fetch, opt);
        fetch = {};
        s.set_schedule(schedule);
        std::unique_ptr<verify::Rows> vr;
        if (depth) vr = std::make_unique<verify::Rows>(s, depth + 1);
        std::printf("arm: draft %d, schedule %s, temperature %g, top_k %d, top_p %g, min_p %g, seed %u; prompt %d "
                    "tokens; load %.1f s\n", depth, schedule == join::kFused ? "fused" : "control", double(ss.temperature),
                    ss.top_k, double(ss.top_p), double(ss.min_p), ss.seed, n, secs(t0));
        std::vector<float> logits(size_t(Dims::vocab));
        {
            const auto tp = std::chrono::steady_clock::now();
            prompt::Reader rd(s);
            rd.read(prompt_tokens.data(), n, logits.data());
            std::printf("prompt read in %.1f s\n", secs(tp));
        }
        Union un;
        Suffix prop;
        std::unique_ptr<Core> core;
        std::unique_ptr<draft::Window<Core, Suffix>> win;
        if (depth) {
            core = std::make_unique<Core>(Core{s, *vr, count ? &un : nullptr});
            win = std::make_unique<draft::Window<Core, Suffix>>(*core, prop, depth, Dims::vocab, capacity, 8192);
            win->begin({});
            win->prompt(prompt_tokens.data(), n);
        }
        const auto st0 = s.stats();
        sampling::Chain ch(ss);
        const float* l = logits.data();
        std::vector<int> out;
        const auto tg = std::chrono::steady_clock::now();
        for (int g = 0; g < gen; ++g) {
            const int t = ch.select(l, Dims::vocab);
            if (t < 0) throw std::runtime_error("nonfinite logits");
            out.push_back(t);
            if (t == 2 || g + 1 == gen) break;
            if (win) l = win->advance(t, gen - g - 1);
            else {
                s.step(t, logits.data());
                l = logits.data();
            }
        }
        if (win) win->settle();
        const double dt = secs(tg);
        const auto st1 = s.stats();
        uint64_t digest = 0xcbf29ce484222325ull;
        for (int t : out) digest = (digest ^ uint64_t(uint32_t(t))) * 0x100000001b3ull;
        std::printf("generated %zu tokens in %.3f s: %.3f tok/s%s; digest %016llx\n", out.size(), dt,
                    double(out.size()) / dt, count ? " (counting run, not a timing)" : "", (unsigned long long) digest);
        std::printf("experts during generation: %llu hits, %llu misses, %.2f GiB read\n",
                    (unsigned long long) (st1.expert_hits - st0.expert_hits),
                    (unsigned long long) (st1.expert_misses - st0.expert_misses),
                    double(st1.expert_bytes_read - st0.expert_bytes_read) / double(1ull << 30));
        if (win) {
            const auto& c = win->total();
            std::printf("drafting depth %d: %llu of %llu proposals accepted (%.3f), %llu passes, %llu steps, %llu "
                        "rollbacks, %llu full windows\n",
                        depth, (unsigned long long) c.accepted, (unsigned long long) c.offered,
                        c.offered ? double(c.accepted) / double(c.offered) : 0.0, (unsigned long long) c.passes,
                        (unsigned long long) c.steps, (unsigned long long) c.rollbacks, (unsigned long long) c.full);
        }
        if (count)
            std::printf("verify windows: %llu, %llu rows; per routed block %llu picks, %llu distinct experts "
                        "(%.3f of the picks)\n",
                        (unsigned long long) un.windows, (unsigned long long) un.rows, (unsigned long long) un.picks,
                        (unsigned long long) un.distinct,
                        un.picks ? double(un.distinct) / double(un.picks) : 0.0);
        std::fflush(stdout);
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "nano-draft-bench: %s\n", e.what());
        return 2;
    }
}
