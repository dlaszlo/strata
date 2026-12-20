// Prompt reading for Mistral 5 Nano (plan R4 step 9; sections 2.7 and 3.8, item 20): many prompt positions per pass
// through the joined session's weights, states and histories (join_parts.hpp), so that a long prompt does not go
// through the token step one position at a time.
//
// Three paths, chosen by the number of new tokens (Path::Auto) or forced:
//   Short   up to Options::short_max rows: one row-major pass over all 40 blocks with the trunk's multi-row kernels
//           (launches of at most 8 rows), the attention mixer in calls of at most 4 rows, and the session's host
//           experts for all rows at once (grouped by expert).
//   Medium  up to Options::medium_max rows: one span (below), so every block runs once over all rows in inner tiles;
//           the experts of a block are grouped by expert, and in a block-sum session only the experts the rows picked
//           are staged to card 0.
//   Long    layer spans of Options::span positions: block by block over the whole span, in inner tiles of
//           Options::tile rows; the span's three streams stay on the card and are updated in place, everything else
//           lives only for a tile (2.7).
//
// Exactness (plan 4.1, 3.8): every path gives, for every row, the bytes the token step gives for the same tokens:
// products keep the oracle's 32 sums per output and their combination, norms are the same routines, the recurrent
// mixer runs the rows in order with the state in registers, the attention mixer keeps its per-row orders, the expert
// products keep the session's arithmetic (block-sum products are exact integer sums followed by the float steps in
// block order). A pass leaves the states, the histories and the position exactly where the same tokens through
// join::Session::step leave them (T4).
#pragma once

#include "join.hpp"

#include <cstdint>
#include <functional>
#include <memory>
#include <vector>

namespace strata::nano::prompt {

enum class Path : int { Auto = 0, Short = 1, Medium = 2, Long = 3 };

struct Options {
    Path path = Path::Auto;
    int short_max = 96;          // Auto: the short path up to this many new tokens
    int medium_max = 8192;       // Auto: the medium path up to this many, the long path above
    int span = 32768;            // long path: positions of one layer span
    int tile = 0;                // medium and long: rows of one inner tile (at most 6,553), or 0: the largest power of
                                 // two up to 4,096 that fits card 0's free memory (1,024 for the optional prompt split).
                                 // Explicit tiles larger than the split scratch use card 0 alone.
    int attn_rows = 256;         // rows of one indexer selection call at most (its scores are rows x history); halved
                                 // down to 32 when even a 64-row tile does not fit
    bool card_experts = true;    // card-enabled sessions: medium and long tiles compute their experts on card 0
    // The short path's logits for every row of the call (n x 262,144, row-major) instead of the last row's only; the
    // call must then be one short pass (n <= short_max, path Short). A verify pass (verify.hpp, plan step 8) uses it.
    bool all_logits = false;
    bool expert_tensor_cores = true;   // ... with int8 tensor cores, pairs grouped by expert (bit for bit the same
                                       // as step 5's kernels; false: those kernels, one pair per CTA)
    // Tests only (T11): called at the fault points, which may throw: "pass" before each short pass or span, "tile"
    // before each block of a tile (medium and long), "route" after a routed block's router results reached the host,
    // "stage" before each expert lookup, "stage-read" after all parallel disk
    // reads of a batch finish, before their results enter the host cache.
    std::function<void(const char*)> fault;
    // STOP: asked at the same points as `fault`; true ends the pass with "prompt: stopped" (empty: never).
    std::function<bool()> stop;
    // Tests only (T4): called with the session's position after each short pass or span completed (all blocks), the
    // points inside a call where the whole state must equal the token step's.
    std::function<void(int)> boundary;
    vision::Input images;   // projected rows indexed by absolute prompt position

    // Select on the whole unread suffix, before a server splits it at checkpoints.
    Path path_for(int n) const {
        return n <= short_max ? Path::Short : n <= medium_max ? Path::Medium : Path::Long;
    }
};

// What a test sees of a pass: one block for `rows` consecutive positions from `pos0`. Device pointers are row-major
// and stay valid until the probe returns; host arrays as well. Blocks come in order for any one row; the long path
// visits all tiles of a block before the next block.
struct RowsView {
    int block = 0, routed = -1, pos0 = 0, rows = 0;
    const float* streams = nullptr;     // device, rows x 9216: the block's output streams (l_out)
    const float* x_att = nullptr;       // device, rows x 3072: attention blocks' normalised read
    const float* att = nullptr;         // device, rows x 4096: the attention output before its projection
    const float* x_moe = nullptr;       // device, rows x 3072: the routed input
    const float* latent = nullptr;      // device, rows x 768
    const float* moe_sum = nullptr;     // device, rows x 768
    const int32_t* picks = nullptr;     // host, rows x 10 (after any tie replay)
    const float* weights = nullptr;     // host, rows x 10
    const float* expert_out = nullptr;  // host, rows x 10 x 768 (nullptr when the experts ran on the card)
    const float* expert_out_dev = nullptr;   // device, rows x 10 x 768 (when they ran on the card)
    const float* conv = nullptr;        // device: recurrent blocks' convolution history after the last row
    const float* state = nullptr;       // device: recurrent blocks' state after the last row
    const uint16_t *hist_k = nullptr, *hist_v = nullptr, *hist_ik = nullptr;   // device: the whole history planes
    int hist_capacity = 0;
};
using Probe = std::function<void(const RowsView&)>;

class Reader {
public:
    Reader(join::Session& s, const Options& o = {});
    ~Reader();
    Reader(const Reader&) = delete;
    Reader& operator=(const Reader&) = delete;

    // Reads tokens[0..n) at the session's position and advances it by n. logits: the 262,144 logits of the last row
    // (host; with Options::all_logits those of all n rows), or nullptr. A failed call leaves the session unusable until reset() or load(), as a failed step does.
    void read(const int* tokens, int n, float* logits, const Probe& probe = {});

    Path path_for(int n) const;          // the path Auto takes for n new tokens
    Path last_path() const;
    struct Stats {
        uint64_t passes = 0, rows = 0, spans = 0, tiles = 0;
        uint64_t staged_experts = 0, staged_bytes = 0, card_expert_pairs = 0, host_expert_pairs = 0;
        uint64_t launches = 0;           // card-0 kernel launches of the last call
        int tile = 0, span = 0, attn_rows = 0, arena_slots = 0;   // the medium and long paths' allocated layout
    };
    Stats stats() const;
    void reset_stats();                  // counters to zero (the layout fields stay)

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace strata::nano::prompt
