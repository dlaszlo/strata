// ink_repeat_guard.h - the anti-loop guard of the serve loop, host-only (engine/tests/core/ink_repeat_guard_test.cpp).
//
// After 96 tokens a reply ends when its tail repeats: a pattern of 1-4 tokens 24 times, or of 5-32 tokens 10 times. A table of equal values in a file the model writes can match too.
// The protocol has no finish reason of its own for it: the request ends with "stop", and the last token sent is then NOT one of the model's stop tokens, which is how a client can
// tell it from a normal end. The engine's log has one line for each such end (ink_serve.h, guard_ends).
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace ink2 {

struct RepeatLoop {
    int period = 0;    // tokens of the pattern (the shortest one that repeats often enough); 0 = no loop
    int repeats = 0;   // how many times the tail holds it, back to back
};

// Anti-loop repetition detector: detects pathological n-gram stalling while avoiding false positives on structured YAML/JSON (#6620)
inline RepeatLoop find_repetition_loop(const std::vector<int32_t>& gen_ids) noexcept {
    const size_t n = gen_ids.size();
    if (n < 96) return {};
    for (size_t period = 1; period <= 32; ++period) {
        const size_t need_reps = (period <= 4) ? 24 : 10;
        if (n < period * need_reps) continue;
        const auto same = [&](size_t k) { return gen_ids[n - 1 - k] == gen_ids[n - 1 - k - period]; };
        size_t k = 0;
        while (k < period * (need_reps - 1) && same(k)) ++k;
        if (k < period * (need_reps - 1)) continue;
        while (k + period < n && same(k)) ++k;   // the decision is made: how far back the pattern really goes, for the log
        return {static_cast<int>(period), static_cast<int>(k / period + 1)};
    }
    return {};
}

inline std::string repeat_loop_line(int slot, const std::string& req_id, int generated, const RepeatLoop& r) {
    return "[ink-serve] slot " + std::to_string(slot) + (req_id.empty() ? "" : " request " + req_id) + ": reply ended by the repetition guard after " + std::to_string(generated) +
           " tokens (a pattern of " + std::to_string(r.period) + " token(s), " + std::to_string(r.repeats) + " times in a row); reported as \"stop\"";
}

}  // namespace ink2
