// Nano's trunk on the card (plan step 3): device copies of one block's trunk weights, and the kernel sequence of a
// block for a span of rows. The kernels are in trunk_kernels.cuh; this header has no CUDA types, so host code can
// include it.
//
// Kernels of one block (the budget of plan 5.1 rule 16 is at most 8 per block; counted by launches()):
//   recurrent mixer   1 the six projections, with the stream read and its norm in the prologue (18,528 rows)
//                     2 the recurrent mixer (convolution, norms, state update, gate, norm)
//                     3 the output projection, with the stream write in the epilogue
//   attention mixer   (step 4, up to and including its output projection), then 1 kernel: the stream write
//   dense part        4 the up product, with the stream read and norm in the prologue and the activation in the
//                       epilogue
//                     5 the down product by column with zero skipping, the stream write in its last block
//   routed part       4 the shared expert's up product (as the dense part)
//                     5 the shared expert's down product (by column, zero skipping)
//                     6 the routed tail: norm of the experts' sum, latent up product, the shared part added, write
//                     + the experts' input: the moe read and norm in the prologue of the latent down product
// So a recurrent block with a dense part takes 5 kernels, a recurrent-only block 3, a routed recurrent block 7 with
// the latent down product, a routed attention block 5 besides step 4's kernels. These are this step's own counts;
// the router, the coding and the experts of step 5 (its launch_router has kernels of its own) and step 4's attention
// kernels come on top, and the budget of 8 per block is checked when step 6 joins the token, not here.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace strata::nano {

class Model;
struct Block;

// The choices T3 compares (every setting must give the same bytes), and the output split.
struct TrunkConfig {
    int form = 0;            // 0: 16-byte loads, four threads per output (default); 1: one lane per position mod 32
    int unroll = 4;          // loads in flight per thread: 2, 4 or 8 (the warp form uses 4)
    int zero_skip = 1;       // the down products skip zero activations (exact; plan item 7)
    int force_seq_norm = 0;  // always redo the norms' sums in the oracle's order (a test of the fast path)
    int threads = 256;       // threads per product block
    int down_threads = 64;   // threads per down-product block (8 outputs each)
    int grid_per_sm = 2;     // product blocks per multiprocessor (grid-stride over the outputs)
    // output matrix rows computed on the second card (the last rows of the matrix); 0 = all on the first card. The
    // share follows the measured rates (plan item 8); 62,976 rows = 24 % rounded to 256 is the plan's default.
    int out_rows_second = 62976;

    // empty when every field holds a supported value, else the reason (nothing is silently replaced)
    std::string invalid(int vocab = 262144) const {
        if (form != 0 && form != 1) return "form must be 0 or 1";
        if (unroll != 2 && unroll != 4 && unroll != 8) return "unroll must be 2, 4 or 8";
        if (form == 1 && unroll != 4) return "the warp form runs with unroll 4 only";
        if (zero_skip != 0 && zero_skip != 1) return "zero_skip must be 0 or 1";
        if (threads < 32 || threads > 256 || threads % 32) return "threads must be a multiple of 32 in 32..256";
        if (down_threads < 32 || down_threads > 128 || down_threads % 32 || 3072 % (8 * down_threads))
            return "down_threads must be 32, 64, 96 or 128";
        if (grid_per_sm < 1 || grid_per_sm > 32) return "grid_per_sm must be in 1..32";
        if (out_rows_second < 0 || out_rows_second >= vocab) return "out_rows_second must be in 0..vocab-1";
        return {};
    }
};

// Device pointers of one block's trunk (all on one card). Row-major BF16 matrices as in the file; the down matrices
// by column (ffn_down / ffn_down_shexp: n_in x 3072).
struct DevBlock {
    int index = -1, mixer = 0, ffn = 0;   // Mixer and Ffn of model.hpp
    // stream constants
    const float *attn_read = nullptr, *attn_mix = nullptr, *attn_write = nullptr, *attn_norm = nullptr;
    const float *ffn_read = nullptr, *ffn_mix = nullptr, *ffn_write = nullptr, *ffn_norm = nullptr;
    const float *moe_read = nullptr, *pre_exp_norm = nullptr;
    // recurrent mixer
    const uint16_t *q = nullptr, *k = nullptr, *v = nullptr, *gate = nullptr, *beta = nullptr, *alpha = nullptr;
    const float *conv_w = nullptr, *dt_bias = nullptr, *ssm_a = nullptr, *ssm_norm = nullptr;
    // both mixers
    const uint16_t* out = nullptr;        // attn_output, 3072 x (1536 | 4096)
    int out_in = 0;
    // feed-forward parts
    const uint16_t *up = nullptr, *down_t = nullptr;   // up row-major (hidden x 3072), down by column (hidden x 3072)
    int hidden = 0;
    const uint16_t *latent_down = nullptr, *latent_up = nullptr;
    const float* routed_norm = nullptr;
    std::vector<void*> allocations;
};

}  // namespace strata::nano
