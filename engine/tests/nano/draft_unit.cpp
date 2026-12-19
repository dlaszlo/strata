// nano-draft-unit: host tests of drafting from the context (engine/src/nano/draft.hpp, plan step 8) on a fake forward
// pass, through serve.hpp's run_request and Nano's real sampler (sampler.hpp).
//
// The fake model's logits at a position are a pseudo-random function of the whole token prefix (so any row evaluated
// for a wrong prefix, or a state that was not rolled back, gives other logits), with one strongly favoured token that
// depends on the last two tokens (so the output repeats itself and proposals from the context are often right).
//
// T9 with drafting: every request runs twice, plain (a step per token) and drafted, from equal committed states with
// the same sampler settings and seed; the written lines (T, finish, generated, prompt, reused) and the committed tokens
// and checkpoints must be equal. Cases: greedy and temperature 1 with top_k / top_p / min_p; depths 1-7; the context's
// suffix proposer (strata::spec::SuffixDrafter) and a proposer that offers the true continuation with a wrong token at
// a random place (accepting every length from none to all); limits, holds, the end token, STOP after every token count,
// checkpoints at a small interval (a window must end at a multiple), a context that fills up, and conversations that
// extend, rewind and fail. The fake core checks that keep() comes once per pass and that the logical position is the
// physical one whenever serve.hpp needs it (checkpoints, the end of a request).
#include "draft.hpp"
#include "sampler.hpp"
#include "serve.hpp"

#include <strata/spec/suffix_drafter.hpp>

#include <cstdint>
#include <cstdio>
#include <map>
#include <memory>
#include <type_traits>
#include <random>
#include <sstream>
#include <string>
#include <vector>

using namespace strata::nano;

static int failures = 0;
static long checks = 0;
#define CHECK(c)                                                                         \
    do {                                                                                 \
        ++checks;                                                                        \
        if (!(c)) {                                                                      \
            std::fprintf(stderr, "FAIL %s:%d %s\n", __FILE__, __LINE__, #c);             \
            ++failures;                                                                  \
        }                                                                                \
    } while (0)

namespace {

constexpr int kV = 96;   // the fake vocabulary (token 2 is the end token, 34 [THINK])

uint64_t mix(uint64_t h, uint64_t v) {
    h ^= v + 0x9e3779b97f4a7c15ull + (h << 6) + (h >> 2);
    h *= 0xff51afd7ed558ccdull;
    return h ^ (h >> 33);
}

// The fake forward pass: a state that is the token prefix itself.
struct FakeCore {
    std::vector<int> fed;                 // physical inputs
    std::vector<float> buf;
    int last_pass_p0 = -1, last_pass_n = 0;
    uint64_t steps = 0, passes = 0, keeps = 0, rollbacks = 0;
    bool bad = false;

    void logits_of(size_t prefix_len, float* out) const {
        uint64_t h = 0x6e616e6f;
        for (size_t i = 0; i < prefix_len; ++i) h = mix(h, uint64_t(fed[i]) + 1);
        const int a = prefix_len ? fed[prefix_len - 1] : 0, b = prefix_len > 1 ? fed[prefix_len - 2] : 0;
        const int fav = 3 + (a * 7 + b * 3) % 11;   // a small set of favoured tokens: the output repeats itself
        for (int t = 0; t < kV; ++t) {
            h = mix(h, uint64_t(t));
            out[t] = float(int(h % 2001) - 1000) / 400.0f;   // -2.5 .. 2.5
        }
        out[fav] += 5.0f;
        out[2] -= 1.0f;   // the end token, less often
    }
    int position() const { return int(fed.size()); }
    const float* step(int token) {
        if (last_pass_n) bad = true;   // a pass was neither kept nor settled
        fed.push_back(token);
        buf.resize(kV);
        logits_of(fed.size(), buf.data());
        ++steps;
        return buf.data();
    }
    const float* pass(const int* rows, int n) {
        if (last_pass_n) bad = true;
        last_pass_p0 = int(fed.size());
        last_pass_n = n;
        fed.insert(fed.end(), rows, rows + n);
        buf.resize(size_t(n) * kV);
        for (int i = 0; i < n; ++i) logits_of(size_t(last_pass_p0 + i + 1), buf.data() + size_t(i) * kV);
        ++passes;
        return buf.data();
    }
    void keep(int k) {
        if (!last_pass_n || k < 1 || k > last_pass_n || int(fed.size()) != last_pass_p0 + last_pass_n) bad = true;
        if (k < last_pass_n) ++rollbacks;
        fed.resize(size_t(last_pass_p0 + k));
        // the stale rows of a real session: poisoned here by forgetting them (a later prefix never sees them)
        last_pass_n = 0;
        ++keeps;
    }
};

// The context's proposer: Strata's suffix lookup.
struct Suffix {
    strata::spec::SuffixDrafter d{3, 32, 1u << 16};
    void reset() { d.reset(); }
    void append(const int* t, int n) {
        std::vector<int32_t> v(t, t + n);
        d.append(v.data(), v.size());
    }
    int propose(int k, int* out) {
        std::vector<int32_t> o(static_cast<size_t>(k));
        const int n = d.propose(k, o.data());
        for (int i = 0; i < n; ++i) out[i] = o[size_t(i)];
        return n;
    }
};

// A proposer that knows the plain run's inputs (`truth`, a whole conversation's) and offers what really follows, with
// one wrong token at a random place (or none), sometimes nothing.
struct Oracle {
    const std::vector<int>* truth = nullptr;
    std::vector<int> hist;
    std::mt19937 rng{7};
    void reset() { hist.clear(); }
    void append(const int* t, int n) { hist.insert(hist.end(), t, t + n); }
    int propose(int k, int* out) {
        const int r = int(rng() % 8);
        if (r == 0) return 0;
        const size_t p = hist.size();
        int n = 0;
        for (; n < k && p + size_t(n) < truth->size(); ++n) out[n] = (*truth)[p + size_t(n)];
        if (r >= 3 && n > 0) {   // a wrong token somewhere (r 1..2: the whole true continuation)
            const int at = int(rng() % uint32_t(n));
            out[at] = (out[at] + 1 + int(rng() % (kV - 1))) % kV;
        }
        return n;
    }
};

// serve.hpp's Session interface on the fake core, as strata-nano's Engine does it on join::Session (serve_main.cpp).
template <class Proposer>
struct Session {
    FakeCore core;
    Proposer prop;
    std::unique_ptr<draft::Window<FakeCore, Proposer>> win;
    std::map<size_t, std::vector<int>> snaps;
    bool broken = false;
    bool bad = false;
    int stop_calls = -1;   // STOP: the request is stopped once this many tokens were generated (-1: never)
    int advances = 0;

    Session(int depth, int capacity, int every) {
        if (depth > 0) win = std::make_unique<draft::Window<FakeCore, Proposer>>(core, prop, depth, kV, capacity, every);
    }
    size_t begin(const serve::Request& r, const serve::ReusePlan& plan) {
        if (broken) {
            core.fed.clear();
            snaps.clear();
            broken = false;
        }
        if (plan.rewind) {
            if (plan.keep == 0) core.fed.clear();
            else core.fed = snaps.at(plan.keep);
        } else if (size_t(core.position()) != plan.keep) {
            bad = true;
        }
        if (win) win->begin(std::vector<int>(r.prompt.begin(), r.prompt.begin() + std::ptrdiff_t(plan.keep)));
        advances = 0;
        return plan.keep;
    }
    int tile_size() const { return 5; }
    const float* prefill(const int* t, int n, bool last) {
        const float* l = nullptr;
        for (int i = 0; i < n; ++i) l = core.step(t[i]);
        if (win) win->prompt(t, n);
        return last ? l : nullptr;
    }
    const float* advance(int token, int left) {
        ++advances;
        return win ? win->advance(token, left) : core.step(token);
    }
    void checkpoint_at(size_t p) {
        if (win) win->settle();
        if (size_t(core.position()) != p) bad = true;
        snaps[p] = core.fed;
    }
    void drop_checkpoint(size_t p) { snaps.erase(p); }
    void finish(bool ok) {
        if (!ok) {
            broken = true;
            if (win) win->abandon();
            return;
        }
        if (win) win->settle();
    }
    draft::Counters drafts() const { return win ? win->request() : draft::Counters{}; }
};

class Sampler {
public:
    explicit Sampler(const serve::Sampling& s) : chain_(settings(s)) {}
    int select(const float* logits) { return chain_.select(logits, kV); }

private:
    static sampling::Settings settings(const serve::Sampling& s) {
        sampling::Settings o;
        o.temperature = float(s.temperature);
        o.top_k = s.top_k;
        o.top_p = float(s.top_p);
        o.min_p = float(s.min_p);
        o.seed = uint32_t(s.seed);
        return o;
    }
    sampling::Chain chain_;
};

// DONE without its two timings and the drafting counts; and the T lines
struct Out {
    std::vector<std::string> tokens;
    std::string done;   // generated prompt finish reused
    uint64_t accepted = 0, offered = 0;
};
Out parse(const std::string& text) {
    Out o;
    std::istringstream in(text);
    for (std::string line; std::getline(in, line);) {
        if (line.rfind("T ", 0) == 0) o.tokens.push_back(line);
        if (line.rfind("DONE ", 0) == 0) {
            std::istringstream f(line);
            std::string w[9];
            for (auto& x : w) f >> x;
            o.done = w[1] + " " + w[2] + " " + w[5] + " " + w[8];
            o.accepted = std::stoull(w[6]);
            o.offered = std::stoull(w[7]);
        }
        if (line.rfind("ERR", 0) == 0) o.done = line;
    }
    return o;
}

template <class S>
Out run(S& s, serve::Committed& c, const serve::Request& r) {
    std::ostringstream out;
    Sampler sampler(r.sampling);
    // run_request polls before every prompt tile and every select; a token is generated before each advance
    auto stopped = [&] { return s.stop_calls >= 0 && s.advances >= s.stop_calls; };
    try {
        serve::run_request(s, sampler, c, r, out, stopped);
    } catch (const std::exception& e) {
        out << "ERR " << e.what() << '\n';
    }
    return parse(out.str());
}

struct Conv {
    std::vector<serve::Request> turns;
};

serve::Request req(std::vector<int> prompt, int limit, double temp, uint64_t seed, int top_k = 0, double top_p = 1.0,
                   double min_p = 0.0) {
    serve::Request r;
    r.prompt = std::move(prompt);
    r.limit = limit;
    r.sampling.temperature = temp;
    r.sampling.seed = seed;
    r.sampling.top_k = top_k;
    r.sampling.top_p = top_p;
    r.sampling.min_p = min_p;
    return r;
}

uint64_t total_accepted = 0, total_offered = 0, total_rollbacks = 0, total_full = 0;
int accept_len_seen[8] = {};

// One conversation, plain and drafted, turn by turn; the next turn's prompt is built from the plain run's committed
// tokens by `next` (extend, edit, ...).
template <class Proposer, class Next>
void conversation(const char* name, int depth, int capacity, int every, std::vector<serve::Request> turns, Next next,
                  int stop_calls = -1, const std::vector<int>* oracle_truth = nullptr) {
    Session<Proposer> plain(0, capacity, every), drafted(depth, capacity, every);
    plain.stop_calls = drafted.stop_calls = stop_calls;
    if constexpr (std::is_same_v<Proposer, Oracle>) drafted.prop.truth = oracle_truth;
    serve::Committed cp(every), cd(every);
    for (size_t t = 0; t < turns.size(); ++t) {
        serve::Request r = turns[t];
        if (t > 0) r.prompt = next(cp.tokens(), t, r.prompt);
        if (int(r.prompt.size()) >= capacity) break;
        if (r.limit > capacity - int(r.prompt.size())) r.limit = capacity - int(r.prompt.size());
        const Out a = run(plain, cp, r);
        const Out b = run(drafted, cd, r);
        const bool same = a.tokens == b.tokens && a.done == b.done;
        CHECK(same);
        CHECK(cp.tokens() == cd.tokens());
        CHECK(cp.checkpoints() == cd.checkpoints());
        CHECK(!plain.bad && !drafted.bad && !plain.core.bad && !drafted.core.bad);
        CHECK(b.accepted <= b.offered);
        CHECK(a.accepted == 0 && a.offered == 0);
        if (!drafted.broken) CHECK(drafted.core.fed == cd.tokens());   // the session stands at the committed state
        if (!same)
            std::fprintf(stderr, "  %s turn %zu: plain [%s] drafted [%s], %zu vs %zu tokens\n", name, t, a.done.c_str(),
                         b.done.c_str(), a.tokens.size(), b.tokens.size());
        total_accepted += b.accepted;
        total_offered += b.offered;
    }
    total_rollbacks += drafted.core.rollbacks;
    if (drafted.win) total_full += drafted.win->total().full;
}

std::vector<int> prompt_of(int n, uint64_t seed) {
    std::mt19937 g{uint32_t(seed)};
    std::vector<int> p{1};
    while (int(p.size()) < n) p.push_back(3 + int(g() % 40));
    return p;
}

// the plain run's whole inputs for an oracle proposer (prompt + generated but the last), from a dry plain run
std::vector<int> truth_of(const serve::Request& r, int capacity, int every) {
    Session<Suffix> s(0, capacity, every);
    serve::Committed c(every);
    run(s, c, r);
    std::vector<int> t = c.tokens();
    t.resize(t.size() + 64, 0);
    return t;
}

}  // namespace

int main() {
    const auto extend = [](const std::vector<int>& committed, size_t t, const std::vector<int>& extra) {
        std::vector<int> p = committed;
        p.push_back(int(9 + t));
        p.insert(p.end(), extra.begin(), extra.end());
        return p;
    };
    const auto edit = [](const std::vector<int>& committed, size_t t, const std::vector<int>& extra) {
        std::vector<int> p = committed;
        if (p.size() > 20) p[p.size() / 2] = int(40 + t);   // an edit in the middle: a rewind
        p.insert(p.end(), extra.begin(), extra.end());
        return p;
    };
    // sampling settings: greedy, the maker's (temperature 1, min_p 0.005), and a narrower chain
    struct Sam { double temp; int top_k; double top_p, min_p; };
    const Sam sams[] = {{0.0, 0, 1.0, 0.0}, {1.0, 0, 1.0, 0.005}, {0.8, 40, 0.95, 0.05}, {1.0, 0, 1.0, 0.0}};
    int convs = 0;
    for (int depth = 1; depth <= 7; ++depth)
        for (const Sam& sm : sams)
            for (uint64_t seed = 1; seed <= 6; ++seed) {
                const int capacity = seed == 3 ? 150 : 4096;   // seed 3: the context fills up
                const int every = seed % 2 ? 16 : 4096;        // a small checkpoint interval: windows end at multiples
                std::vector<serve::Request> turns;
                for (int t = 0; t < 3; ++t)
                    turns.push_back(req(prompt_of(t == 0 ? 30 : 4, seed * 10 + uint64_t(t)), 60 + 20 * t, sm.temp,
                                        seed * 1000 + uint64_t(t), sm.top_k, sm.top_p, sm.min_p));
                conversation<Suffix>("suffix/extend", depth, capacity, every, turns, extend);
                conversation<Suffix>("suffix/edit", depth, capacity, every, turns, edit);
                // the oracle proposer on one-turn conversations (its truth is the plain run's)
                const std::vector<int> truth = truth_of(turns[0], capacity, every);
                conversation<Oracle>("oracle", depth, capacity, every, {turns[0]}, extend, -1, &truth);
                convs += 3;
            }
    // STOP after every token count, with the oracle (windows open at the stop)
    for (int depth : {1, 3, 7})
        for (int stop = 0; stop <= 40; ++stop) {
            const serve::Request r = req(prompt_of(25, 99), 40, 1.0, 4242, 0, 1.0, 0.005);
            const std::vector<int> truth = truth_of(r, 4096, 16);
            conversation<Oracle>("stop", depth, 4096, 16, {r, r}, extend, stop, &truth);
            ++convs;
        }
    std::printf("nano-draft-unit: %d conversations, %ld checks, %d failures; drafted runs: %llu of %llu proposals "
                "accepted, %llu rollbacks, %llu fully used windows\n",
                convs, checks, failures, (unsigned long long) total_accepted, (unsigned long long) total_offered,
                (unsigned long long) total_rollbacks, (unsigned long long) total_full);
    if (total_accepted == 0 || total_rollbacks == 0 || total_full == 0) {
        std::printf("FAIL: the cases did not reach accepted proposals, rollbacks and full windows\n");
        return 1;
    }
    return failures ? 1 : 0;
}
