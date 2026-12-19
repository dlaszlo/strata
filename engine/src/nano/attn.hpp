// The attention mixer of Mistral 5 Nano on a card (plan step 4): fused projections, the history with index keys
// written from position zero, the indexer, the exact selection, and attention with the oracle's running softmax.
//
// One call computes the mixer of one attention block for a span of `rows` consecutive positions pos0 .. pos0+rows-1
// (generation is a span of one; a verify window a few rows). Every output equals the oracle's for one position per
// decode (plan 4.1, 4.3): the per-row orders do not depend on the span. Five kernels per call:
//
//   K1 attn_in     the input projections in one kernel. The BF16 products (query 4,096 rows, key and value 256
//                  each, index key 128 rows) read the input x rounded to BF16, as the oracle's MUL_MAT converts it.
//                  The four indexer head weights are an F32 product of the F32 input x itself (no rounding; graph
//                  node MUL_MAT indexer.proj, then SCALE by 1/sqrt(512)); the index query's layer normalisation
//                  also reads the F32 input x, and only its result is rounded to BF16 for attn_q_b (512 rows). The
//                  index key is normalised in the same kernel. Key, value and index key are written to the history at
//                  their positions as F16, from position zero on (the index key too, plan 1.5).
//   K2 attn_index  only for rows that see more than 2,048 positions: the indexer's scores over the history, a key
//                  histogram, and in the last block of each row the selection: the exact 2,048 best scores by a
//                  three-pass radix selection; if the cut falls inside a group of equal scores (or a score is NaN)
//                  the oracle's own std::partial_sort (libstdc++'s heap selection) is replayed on the card for that
//                  row (plan 4.6, decision 8 (b)). The lower-index rule is an option, off by default.
//   K3 attn_score  per selected row (all visible rows below 2,049) and per head, the score in the oracle's order.
//   K4 attn_chain  per head and value index, the running softmax as one chain over the rows in history order
//                  (plan 4.3: maxima and weights in parallel, the accumulation in the oracle's order).
//   K5 attn_out    the output projection (4,096 to 3,072) of the BF16-rounded attention output.
//
// Boundary with the trunk (step 3): this mixer owns everything from the block's normalised stream read x
// ("attn_norm", 3,072 F32) up to and including the output projection attn_output (kqv_out, 4,096, to 3,072). Its
// output y is the mixer's update before the stream write; the stream write (hc_attn_mix, hc_attn_write) belongs to
// the trunk, which must not apply attn_output a second time.
//
// Device memory is the caller's. The weights are the GGUF's tensors as they are in the file (row-major BF16, F32).
#pragma once

#include <cstddef>
#include <cstdint>

namespace strata::nano::attn {

struct DevWeights {
    const uint16_t *wq = nullptr, *wk = nullptr, *wv = nullptr;   // attn_q [4096][3072], attn_k, attn_v [256][3072]
    const uint16_t *wik = nullptr, *wiqb = nullptr;               // indexer.attn_k [128][3072], attn_q_b [512][3072]
    const uint16_t* wo = nullptr;                                 // attn_output [3072][4096]
    const float* wproj = nullptr;                                 // indexer.proj [4][3072] (F32)
    const float *iqn_w = nullptr, *iqn_b = nullptr;               // indexer.q_norm weight and bias [3072]
    const float *ikn_w = nullptr, *ikn_b = nullptr;               // indexer.k_norm weight and bias [128]
    float proj_scale = 0.0f;                                      // the graph's scale of the head weights
    float iq_eps = 0.0f, ik_eps = 0.0f;                           // the two layer normalisations' epsilon
};

// History of one attention block, `capacity` positions: key and value rows of 256 F16 values, index-key rows of 128.
struct DevHistory {
    uint16_t *k = nullptr, *v = nullptr, *ik = nullptr;
    int capacity = 0;
};

// Working memory for spans of up to max_rows rows and a history of `capacity` positions; one allocation, laid out
// by scratch_layout. The selection's counters and histograms must be zero before the first call; every call leaves
// them zero again. The intermediate results stay readable after a call (the tests compare them with the oracle).
struct DevScratch {
    float* q = nullptr;        // rows x 4096   query
    float* iq = nullptr;       // rows x 512    index query
    float* hw_raw = nullptr;   // rows x 4      index head weights before the scale (F32 product of the F32 input)
    float* hw = nullptr;       // rows x 4      index head weights (scaled)
    float* ikraw = nullptr;    // rows x 128    index key before normalisation
    float* ikn = nullptr;      // rows x 128    index key after normalisation, weight and bias (F32, before F16)
    float* scores = nullptr;   // rows x stride indexer scores (-inf after the visible rows, up to the padded length)
    uint32_t* hist = nullptr;  // rows x 2048   key histogram of the scores (zero between calls)
    uint32_t* ticket = nullptr;  // rows x 2    blocks done and NaN scores per row (zero between calls)
    uint32_t* cand = nullptr;  // rows x stride candidate keys of the radix selection
    uint8_t* member = nullptr; // rows x stride replayed membership
    int32_t* sel = nullptr;    // rows x 2048   selected history rows, ascending
    int32_t* info = nullptr;   // rows x 4      [cut tied (straddle), NaN seen, replayed, scores equal to the cut];
                               //               written only for rows that see more than 2,048 positions
    float* sc = nullptr;       // rows x 16 x 2048  attention scores of the selected rows
    float* att = nullptr;      // rows x 4096   attention output (kqv_out)
    int max_rows = 0, capacity = 0;
    int stride = 0;            // per-row length of scores, cand, member: capacity padded to a multiple of 256
};

struct Options {
    // Output-changing switch (plan section 9), off by default: at a tied indexer cut take the lower-index rows
    // instead of replaying the oracle's sort.
    bool lower_index_ties = false;
    // Value-index split of the chain kernel (1, 2, 4 or 8): more blocks, each recomputing its head's weights.
    int chain_split = 4;
};

// Bytes of one scratch allocation, and the pointers inside it (base must be 256-byte aligned).
size_t scratch_bytes(int max_rows, int capacity);
DevScratch scratch_layout(void* base, int max_rows, int capacity);

// Clears the selection's counters and histograms of a fresh allocation (stream order).
void scratch_clear(const DevScratch& s, void* stream);

// The mixer for positions pos0 .. pos0+rows-1 of one attention block. x: rows x 3072 (F32, the block's normalised
// stream read, "attn_norm"); y: rows x 3072 (F32, the mixer's output before the stream write). Positions below pos0
// must already be in the history. Launches only; returns false on a launch error (err filled).
bool forward(const DevWeights& w, const DevHistory& h, const DevScratch& s, const float* x, float* y, int pos0,
             int rows, const Options& opt, void* stream, const char** err);

// The graph form of the call (the joined token, plan step 6). A captured graph replays its launch arguments, so
// the positions are read on the card from `pos` (device memory the graph's first kernel writes) instead of the
// launch's pos0, and the output projection can end in the trunk's stream write (K5 with the write epilogue; the
// trunk's separate stream-write kernel is then not launched). The host's pos0 still decides the launches: the index
// kernel exists iff pos0 + rows > 2,048, with the grid index_grid(pos0 + rows); a graph replayed at another position
// of the same family must update that node's grid (index_kernel() finds it). The score kernel always has its grid for
// 2,048 entries (blocks past the visible rows return before any work), the other kernels have fixed grids. Every
// kernel computes each output exactly as forward() does.
struct StreamWrite {
    const float* s_in = nullptr;      // rows x 3 x 3072: the block's input streams (the mix reads them)
    const float* mix = nullptr;       // hc_attn_mix (3 x 3)
    const float* write_w = nullptr;   // hc_attn_write (3)
    float* s_out = nullptr;           // rows x 3 x 3072
};
struct Live {
    const int* pos = nullptr;         // device: the span's first position
    StreamWrite write;                // K5's epilogue, if write.s_out
};
bool forward_live(const DevWeights& w, const DevHistory& h, const DevScratch& s, const float* x, float* y, int pos0,
                  int rows, const Options& opt, const Live& live, void* stream, const char** err);
const void* index_kernel();             // the index kernel's function (a graph node's func)
unsigned index_grid(int last_visible);  // its grid.x for a span whose last row sees last_visible positions

// The middle of forward() for a prompt tile (prompt.hpp, plan step 9): K2 (for rows that see more than 2,048
// positions), K3 and K4 for `rows` rows at pos0 .. pos0+rows-1 whose query, index query and head weights are already
// in s.q, s.iq and s.hw, and whose key, value and index-key rows are already in the history; the attention output goes
// to s.att. The same kernels and per-row orders as forward(), for any row count up to s.max_rows (the prompt paths
// make the input and output projections with wide products of their own). Launches only.
bool mix_rows(const DevHistory& h, const DevScratch& s, int pos0, int rows, const Options& opt, void* stream,
              const char** err);

// Card replay of the oracle's indexer selection (libstdc++ std::partial_sort's heap selection, first two outputs
// swapped) on n scores: membership bytes. For the tie fixtures; runs one block.
bool replay_partial_sort(const float* scores, int n, int k, uint8_t* member, void* stream, const char** err);

}  // namespace strata::nano::attn
