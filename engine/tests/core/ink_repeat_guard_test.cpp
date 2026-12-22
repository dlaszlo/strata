// The anti-loop guard of the serve loop (engine/src/inkling2/ink_repeat_guard.h): the same decision as the shipped detector for every sequence, plus the pattern it found and its log line.
#include "ink_repeat_guard.h"

#include <cstdio>
#include <random>
#include <string>
#include <vector>

using namespace ink2;

static int g_bad = 0;
static void chk(bool ok, const std::string& what) {
    if (!ok) { std::fprintf(stderr, "FAIL: %s\n", what.c_str()); ++g_bad; }
}

// the detector as it shipped inside ink_serve.h (0.2.36): the reference of every decision below
static bool shipped(const std::vector<int32_t>& gen_ids) {
    const size_t n = gen_ids.size();
    if (n < 96) return false;
    for (size_t period = 1; period <= 32; ++period) {
        const size_t need_reps = (period <= 4) ? 24 : 10;
        if (n < period * need_reps) continue;
        bool match = true;
        for (size_t k = 0; k < period * (need_reps - 1); ++k) {
            if (gen_ids[n - 1 - k] != gen_ids[n - 1 - k - period]) {
                match = false;
                break;
            }
        }
        if (match) return true;
    }
    return false;
}

// a head of `head` distinct tokens, then `len` tokens of a pattern of `period` distinct ones
static std::vector<int32_t> looped(int head, int period, int len) {
    std::vector<int32_t> v;
    for (int i = 0; i < head; ++i) v.push_back(100000 + i);
    for (int i = 0; i < len; ++i) v.push_back(1 + i % period);
    return v;
}

int main() {
    // around every threshold: one token short of the shipped rule, exactly on it, and past it
    for (int period = 1; period <= 40; ++period) {
        const int need = (period <= 4 ? 24 : 10) * period;
        for (const int head : {0, 7, 200}) {
            for (int len = std::max(0, need - 2); len <= need + 2 * period + 1; ++len) {
                const auto v = looped(head, period, len);
                const RepeatLoop r = find_repetition_loop(v);
                const std::string at = "period " + std::to_string(period) + " head " + std::to_string(head) + " length " + std::to_string(len);
                chk((r.period > 0) == shipped(v), "same decision: " + at);
                // (3 tokens 23 times are also 6 tokens 11 times: the longer patterns need fewer repeats, so they can end a reply first)
                if (r.period > 0) chk((r.period == period || (len < need && r.period % period == 0)) && r.repeats == len / r.period, "pattern and count: " + at + ": " + std::to_string(r.period) + " x " + std::to_string(r.repeats));
            }
        }
    }
    chk(find_repetition_loop(looped(200, 32, 319)).period == 0 && find_repetition_loop(looped(200, 32, 320)).period == 32, "32 tokens, 10 times: the longest pattern");
    chk(find_repetition_loop(looped(200, 33, 660)).period == 0, "33 tokens: never");
    chk(find_repetition_loop(looped(0, 1, 95)).period == 0 && find_repetition_loop(looped(0, 1, 96)).repeats == 96, "never before 96 tokens; the count says how far the tail repeats");
    chk(find_repetition_loop(looped(500, 1, 24)).period == 1, "after 96 tokens 24 equal tokens are enough");
    {
        auto v = looped(200, 3, 72);
        v.push_back(9);
        chk(find_repetition_loop(v).period == 0, "only the tail counts");
    }

    // random sequences, token by token as the serve loop asks: small alphabets and copied tails make loops frequent
    std::mt19937 rng(20261221);
    long asked = 0, found = 0;
    for (int run = 0; run < 3000; ++run) {
        std::vector<int32_t> v;
        const int alphabet = 1 + (int)(rng() % 4);
        const int total = 100 + (int)(rng() % 400);
        while ((int)v.size() < total) {
            if (!v.empty() && rng() % 3 == 0) {
                const int period = 1 + (int)(rng() % std::min<size_t>(v.size(), 36));
                for (int i = 0, copy = (int)(rng() % 420); i < copy; ++i) { const int32_t t = v[v.size() - (size_t)period]; v.push_back(t); }
            } else {
                v.push_back((int32_t)(rng() % (unsigned)alphabet));
            }
        }
        std::vector<int32_t> seen;
        for (const int32_t t : v) {
            seen.push_back(t);
            const RepeatLoop r = find_repetition_loop(seen);
            ++asked;
            found += r.period > 0;
            if ((r.period > 0) != shipped(seen)) { chk(false, "random run " + std::to_string(run) + " differs at token " + std::to_string(seen.size())); break; }
            if (r.period > 0 && (r.repeats < (r.period <= 4 ? 24 : 10) || (size_t)r.period * (size_t)r.repeats > seen.size())) { chk(false, "impossible count"); break; }
        }
    }
    chk(found > 1000 && found < asked, "the random sequences hold loops and other text: " + std::to_string(found) + " of " + std::to_string(asked));

    // the log line
    const std::string a = repeat_loop_line(3, "r-17", 412, {2, 24}), b = repeat_loop_line(0, "", 96, {1, 96});
    chk(a == "[ink-serve] slot 3 request r-17: reply ended by the repetition guard after 412 tokens (a pattern of 2 token(s), 24 times in a row); reported as \"stop\"", a);
    chk(b.rfind("[ink-serve] slot 0: reply ended", 0) == 0, b);

    std::printf("ink_repeat_guard_test: %ld sequences, %ld loops, %d failed\n", asked, found, g_bad);
    return g_bad ? 1 : 0;
}
