// Wide card kernels of the prompt paths (prompt.hpp, plan step 9): the same arithmetic per row and output as the
// token step's kernels, for tiles of thousands of rows. No CUDA types here; the kernels are in prompt_dev.cu.
//
//   wide      BF16 product of R rows (BF16 inputs, already rounded as the oracle's MUL_MAT rounds them) and a weight
//             matrix, row-major in up to 6 segments (as the trunk's fused projections) or column-major (the trunk's
//             down matrices): every output keeps the oracle's 32 partial sums by position modulo 32, each a chain of
//             fused multiply-adds in position order, combined 16, 8, 4, 2, 1 (ggml_vec_dot_bf16; trunk_kernels.cuh,
//             attn.cu). Rows and outputs only share weight and input reads. The epilogues are the trunk's
//             (trunk_kernels.cuh: store, relu2 and BF16 coding, the stream write) and the attention mixer's input
//             projection (query, F16 key and value history rows, raw index key).
//   pro_*     the trunk's prologues, one row per block: stream read and RMS norm (the same exact bounded sum, the
//             same redo in the oracle's order), plain RMS norm, or rounding of given rows; BF16 rows out, the F32
//             normalised rows optionally.
//   attn_*    the attention mixer's input projections for R rows (attn.cu's K1: the index key's layer norm into the
//             history, the index query's layer norm and product, the F32 head weights) and its output projection (K5).
//
// All launches go to the legacy stream of the current device; errors throw. Every function returns the number of
// kernels it launched (the prompt reader's launch count is the sum of these, never a hand count).
#pragma once

#include <cstdint>

namespace strata::nano::prompt::dev {

struct Seg {
    const uint16_t* w = nullptr;   // rows x K, row-major
    float* y = nullptr;            // output (Store), row stride ys
    long long ys = 0;
    int rows = 0;
};

enum class Epi : int { Store = 0, Relu2 = 1, Write = 2, AttnIn = 3 };

// The epilogue's targets (trunk_kernels.cuh EpiArgs, and the attention input projection's).
struct EpiTargets {
    // Relu2
    uint16_t* actb = nullptr;      // R x as, BF16 activations
    float* act = nullptr;          // optional F32 activations
    long long as = 0;
    // Write: s_out[r][o*3+q] = dot3(mix[q], s_in[r][o]) + fma(write_w[q], f, 0), f = value (+ add[r][o])
    const float* add = nullptr;
    long long adds = 0;
    const float* s_in = nullptr;
    const float* mix = nullptr;
    const float* write_w = nullptr;
    float* s_out = nullptr;
    float* f_out = nullptr;        // optional: f, R x 3072
    // AttnIn (outputs 0..4095 query, 4096..4351 key, 4352..4607 value, 4608..4735 raw index key)
    float* q = nullptr;            // R x 4096
    uint16_t *hk = nullptr, *hv = nullptr;   // history planes (capacity x 256 F16), rows pos0 + r written
    float* ikraw = nullptr;        // R x 128
    int pos0 = 0;
};

// R rows of BF16 input x (row stride ldx) times W: row-major segments `segs` (n of them, outputs concatenated) or,
// when wt is given, the column-major matrix wt (K x N). K a multiple of 128, N a multiple of 8.
int wide(const uint16_t* x, long long ldx, int R, int K, const Seg* segs, int nseg, const uint16_t* wt, int N, Epi epi,
          const EpiTargets& t);

// The routed experts of R rows on card 0 in block-sum arithmetic (step 5's k_up and k_down, bit for bit the host's):
// every pair whose expert's home (512 homes of one routed block) is a card-0 full slot of `full` (up matrix, then down
// matrix, 3,342,336 bytes a slot). codes: R x 816 bytes (the coded latent); hid: R x 10 x 4,352 bytes of scratch;
// out: R x 10 x 768 floats (pairs of other homes are left as they are).
int experts(const uint8_t* full, const uint16_t* home, const int32_t* picks, const uint8_t* codes, int R, uint8_t* hid,
             float* out);

// The same products with int8 tensor cores (bit for bit equal to `experts`), pairs grouped by expert: plist lists
// the pairs (row * 10 + rank) grouped by expert; chunks (4 ints each: arena slot, first index into plist, pairs <= 64,
// 0) cover it, never crossing experts. codes, hid, out as for `experts`.
int experts_tc(const uint8_t* full, const int32_t* plist, const int* chunks, int nchunks, const uint8_t* codes,
               uint8_t* hid, float* out);

// Embedding rows (BF16, R x 3072) widened and repeated into the three streams (R x 9216).
int embed_rows(const uint16_t* emb, int R, float* streams);

// Prologues (one block per row). xb: R x n_in BF16 out; x_f32 (optional): the F32 normalised rows (R x n_in);
// redo: counter of sums redone in the oracle's order (may be null).
int pro_stream(const float* streams, int R, const float* read_w, const float* norm_w, float eps, uint16_t* xb,
                float* x_f32, unsigned long long* redo);                         // n_in = 3072
int pro_norm(const float* x, long long xs, int R, int n_in, const float* norm_w, float eps, uint16_t* xb,
              unsigned long long* redo);
int pro_vec(const float* x, long long xs, int R, int n_in, uint16_t* xb);     // x rounded to BF16

// The attention mixer's input projections for R rows at positions pos0 .. pos0+R-1 (attn.cu K1). x: R x 3072 F32
// (the block's normalised read); xb: scratch R x 3072 BF16. Writes q (R x 4096), iq (R x 512), hw_raw and hw
// (R x 4 each), ikraw and ikn (R x 128) and the K, V and index-key history rows. iqb: scratch R x 3072 BF16.
struct AttnInArgs {
    const uint16_t *wq, *wk, *wv, *wik, *wiqb;
    const float* wproj;
    const float *iqn_w, *iqn_b, *ikn_w, *ikn_b;
    float proj_scale, iq_eps, ik_eps;
    uint16_t *hk, *hv, *hik;
    float *q, *iq, *hw_raw, *hw, *ikraw, *ikn;
};
int attn_in(const AttnInArgs& a, const float* x, int R, int pos0, uint16_t* xb, uint16_t* iqb);

// The output projection of R rows: y = attn_output x bf16(att) (att R x 4096, y R x 3072). xb: scratch R x 4096.
int attn_out(const uint16_t* wo, const float* att, int R, uint16_t* xb, float* y);

}  // namespace strata::nano::prompt::dev
