// Verify rows for drafting (plan R4 step 8, item 19): the chosen token and up to max_rows - 1 proposed tokens go
// through all 40 blocks in one pass, with one logits row per input row, and afterwards the session keeps any number of
// the rows from the front.
//
// The pass is the prompt reader's short path (prompt.hpp, Options::all_logits): the trunk's multi-row launches share
// each weight read among the rows, the attention mixer reads the history once for up to 4 rows, and the host experts
// take the distinct picks of all rows at once. Every row's logits are the bytes join::Session::step gives for the same
// token at the same position (plan 4.1; the multi-row kernels keep the per-row orders, T4).
//
// Schedules: a pass is always this control-style multi-row pass (separate launches on the legacy stream, host syncs at
// the routed blocks), whatever schedule the session's single steps use; there is no multi-row graph yet. On a session
// with the fused schedule the steps between windows stay fused graphs, and the passes and rollbacks are ordered before
// them (the fused stream is blocking). nano-verify-t4 --schedule fused checks this mix.
//
// Rollback (keep): the recurrent kernel also writes the conv history and the state after every row but the last into
// buffers of this class (RecState::conv_rows / state_rows). keep(k) with k < n copies row k - 1's back into the 32 live
// states and sets the position to p + k: the state then equals k single steps bit for bit, without a replay. keep(n),
// a fully accepted pass, is committed as it is (no copy). The attention history rows past the new position are stale
// and are overwritten before anything reads them (the next step or pass writes its row first, and every read stops at
// the row's own position).
//
// Costs on card 0: (max_rows - 1) x 31.65 MB of row copies, plus the reader's scratch for max_rows rows.
#pragma once

#include "join.hpp"
#include "prompt.hpp"

#include <cstdint>
#include <memory>

namespace strata::nano::verify {

class Rows {
public:
    // max_rows: the most rows of one pass (2..8: the chosen token and up to 7 proposals)
    Rows(join::Session& s, int max_rows);
    ~Rows();
    Rows(const Rows&) = delete;
    Rows& operator=(const Rows&) = delete;

    // Evaluates tokens[0..n) (1 <= n <= max_rows) at the session's position p and advances it to p + n. logits: n x
    // 262,144 (host, row-major). A failed pass leaves the session unusable until reset(), load() or restore(), as a
    // failed step does.
    void pass(const int* tokens, int n, float* logits, const prompt::Probe& probe = {});
    // Keeps rows [0, k) of the last pass (1 <= k <= n; once per pass, and only while the session is still where the
    // pass left it).
    void keep(int k);

    int max_rows() const;
    struct Stats {
        uint64_t passes = 0, rows = 0, kept = 0, full = 0, rollbacks = 0;
    };
    Stats stats() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace strata::nano::verify
