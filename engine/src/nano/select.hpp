// Host forms of the two selections of the Nano graph, with the oracle's tie behaviour (plan 4.6).
//
// Neither selection of the oracle has a rule for equal scores: both use library sorts with a comparator on the score
// alone (ggml-cpu ops.cpp, argsort and top_k). Their result for equal scores is whatever that library code does, so
// the host replays the same library call on the same scores wherever a tie can change the result. The fixtures of
// nano-ties check that this host's library gives the oracle's order.
//
//   router    ten of 512, by a full std::sort in descending order (ggml_argsort_top_k); the rank order decides
//             the order of the final sum, so the order matters, not only the set
//   indexer   2,048 of up to 262,144 by std::partial_sort, with the first two outputs swapped (ggml_top_k); the
//             result is used as a set (a mask), so only membership matters
#pragma once

#include <algorithm>
#include <cstdint>
#include <numeric>
#include <vector>

namespace strata::nano::select {

// The oracle's router order: indices of the k best scores, best first (ggml_argsort, descending, then a view).
inline void router_topk(const float* scores, int n, int k, int32_t* out) {
    std::vector<int32_t> idx(n);
    std::iota(idx.begin(), idx.end(), 0);
    std::sort(idx.begin(), idx.end(), [scores](int32_t a, int32_t b) { return scores[a] > scores[b]; });
    std::copy(idx.begin(), idx.begin() + k, out);
}

// The card's tie flag for one router row: true when any two of the k + 1 best scores are equal, so that membership
// or rank could depend on the library's tie order. The host then replays router_topk.
inline bool router_tie(const float* scores, int n, int k) {
    std::vector<float> best(scores, scores + n);
    std::partial_sort(best.begin(), best.begin() + std::min(n, k + 1), best.end(), std::greater<float>());
    for (int i = 1; i < std::min(n, k + 1); ++i)
        if (best[i] == best[i - 1]) return true;
    return false;
}

// The oracle's indexer selection, element for element (ggml_top_k on the CPU).
inline void indexer_topk_oracle(const float* scores, int n, int k, int32_t* out) {
    std::vector<int32_t> tmp(n);
    std::iota(tmp.begin(), tmp.end(), 0);
    std::partial_sort(tmp.begin(), tmp.begin() + k, tmp.end(), [scores](int32_t a, int32_t b) { return scores[a] > scores[b]; });
    std::copy(tmp.begin(), tmp.begin() + k, out);
    if (k > 1) std::swap(out[0], out[1]);
}

// Strata's own rule for the indexer set: the k best scores, and among equal scores at the cut the lower index (the
// older position). Returns the number of positions whose score equals the score at the cut (the tie counter);
// a count of 1 means the cut is not tied and the set equals the oracle's.
inline int indexer_topk_lower_index(const float* scores, int n, int k, std::vector<uint8_t>& member) {
    member.assign(n, 0);
    std::vector<int32_t> idx(n);
    std::iota(idx.begin(), idx.end(), 0);
    std::nth_element(idx.begin(), idx.begin() + (k - 1), idx.end(),
                     [scores](int32_t a, int32_t b) { return scores[a] > scores[b]; });
    const float cut = scores[idx[k - 1]];
    int above = 0, tied = 0;
    for (int i = 0; i < n; ++i) {
        if (scores[i] > cut) { member[i] = 1; ++above; }
        else if (scores[i] == cut) ++tied;
    }
    for (int i = 0, need = k - above; i < n && need > 0; ++i)
        if (scores[i] == cut) { member[i] = 1; --need; }
    return tied;
}

}  // namespace strata::nano::select
