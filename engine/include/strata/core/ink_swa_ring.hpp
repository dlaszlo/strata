// strata/core/ink_swa_ring.hpp - how many tokens one prompt pass may write into a sliding-window K/V ring.
//
// A window visit keeps its keys in a ring of `cap` slots (key position k sits in slot k % cap). A pass of M tokens at positions p0 .. p0 + M - 1
// writes all M keys before its attention runs, and query p reads the keys p - win + 1 .. p. The key written for p0 + M - 1 lands in the slot of
// key p0 + M - 1 - cap, which query p0 still needs while p0 + M - 1 - cap >= p0 - win + 1, i.e. while M > cap - win + 1. So a pass may write at
// most cap - win + 1 tokens; the rule below allows cap - win (one slot of margin) and never more than the pass buffers hold (max_batch).
// Example of the failure this prevents: win 1024, cap 1056 (the ring of 16 or more slots), p0 1024, M 64: keys 1057..1087 overwrite slots 1..31,
// which query 1024 reads for keys 1..31.
#pragma once

#include <algorithm>
#include <vector>

namespace strata::core {

// A two-stage, one-slot prompt visits the peer one pass at a time. Leave
// room for tree verification and the kernels that round rows up to a warp.
inline int ink_ls_peer_rows(int batch, int pass, int slots, int stages, int tree) {
    if (slots != 1 || stages != 2 || pass <= 0 || pass >= batch) return batch;
    const int rows = std::max(pass, tree);
    return std::min<long long>(batch, (rows + 31LL) & ~31LL);
}

// the most tokens one prompt pass may write into a window ring of cap slots (window win), never more than max_batch and at least 1
inline int ink_swa_pass_rows(int cap, int win, int max_batch) {
    return std::max(1, std::min(max_batch, cap - win));
}

// reference check (tests): after a pass of M tokens at p0 writes its keys into the ring, does every query of the pass still find each key of
// its window in the ring?
inline bool ink_swa_pass_keeps_window(int cap, int win, int p0, int M) {
    std::vector<long> slot(cap, -1);
    for (long k = std::max(0L, (long)p0 - cap); k < (long)p0 + M; ++k) slot[k % cap] = k;   // keys before the pass, then the pass's own
    for (long q = p0; q < (long)p0 + M; ++q) {
        for (long k = std::max(0L, q - win + 1); k <= q; ++k) {
            if (slot[k % cap] != k) return false;
        }
    }
    return true;
}

}  // namespace strata::core
