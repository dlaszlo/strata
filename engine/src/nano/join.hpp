// The joined Nano token (plan R4 step 6; spec strata/reviews/NANO-STEP6-JOIN-SPEC-ASTRA.md): one decode row through
// all 40 blocks and the output step, from the parts of steps 3 (trunk), 4 (attention mixer) and 5 (router, coding,
// combination, host experts).
//
// This is the countable unfused control path of the spec's section 2: every kernel is a separate launch on card 0's
// legacy stream, in the spec's order, and the routed experts all run on the host in the oracle's plain arithmetic
// (xp::cpu::Options::plain_avx2: the reference's MXFP4 x Q8_0 AVX2 dot, Placement::all_host). Per routed block:
//
//   E   moe_in (stream read, norm, latent down product; the F32 routed input x_moe as a regular output), k_router on
//       x_moe (the original F32 input, never the BF16-rounded copy), k_code_q8 on the latent
//   P   (host) picks, weights, tie flag and the 816 coded bytes come back; a flagged row is replayed on the host
//       (router::replay_ties) and its picks and weights go back to the card before any consumer reads them
//   R|A the mixer: recurrent (proj, recurrent, out_write) or attention (read_norm, attn::forward K1 [K2] K3 K4 K5,
//       stream_write; step 4 owns the output projection, step 3 the one stream write)
//   S   the shared expert's up and down products (d, no stream write)
//   X   (host, overlapping R|A and S on the card) the ten experts' up and down products
//   J   k_combine of the host results by rank, then routed_tail (norm, latent up, + d, the one FFN stream write)
//
// Kernel launches on card 0 per block: recurrent only 3, recurrent dense 5, recurrent routed 10, attention routed
// 13 + I (I = 1 when the row sees more than 2,048 positions); 348 + 8 I over the 40 blocks, 350 + 8 I with the
// embedding expansion and the whole output product. P and X are host steps here (no P/W kernels); the spec's 404
// counts X as two card kernels per routed block. launches() counts enqueues of the last step.
//
// State: the recurrent state and convolution history of the 32 recurrent blocks and the K/V/index-key history of the
// 8 attention blocks live on the card; step() advances them in place for the input token (the control path keeps no
// trial image: a failed step leaves the session unusable until reset() or load()).
#pragma once

#include "model.hpp"
#include "trunk.hpp"

#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace strata::nano::join {

struct Options {
    int device = 0;                     // card 0 (the 4070)
    int capacity = 4096;                // positions the attention history holds
    TrunkConfig trunk;                  // the trunk's kernel forms (T3 choices; all give the same bytes)
    int expert_workers = 5;             // host expert workers besides the calling thread
    uint64_t expert_cache_bytes = 16ull << 30;   // host copies of expert matrices kept (least recently used out)
    int chain_split = 4;                // attention chain kernel's value split (1, 2, 4, 8: the same bytes)
    // the host experts' arithmetic: false = the oracle's plain AVX2 dot (the test mode of plan 4.2, T2); true = the
    // production block-sum kernels (plan item 3; row-major down with zero skipping, the same bytes as every block-sum
    // form). Part of the checkpoint identity.
    bool expert_blocksum = false;
};

struct Parts;   // join_parts.hpp

// What a probe sees after each block. Device pointers stay valid until the next block starts; host arrays now.
struct BlockView {
    int block = 0, routed = -1, position = 0;
    const float* streams = nullptr;     // device, 3072 x 3: the block's output streams (l_out)
    const float* x_att = nullptr;       // device, 3072: attention blocks' normalised read (attn_norm)
    const float* att = nullptr;         // device, 4096: attention output before its projection (kqv_out)
    const float* att_y = nullptr;       // device, 3072: the projected attention output
    const float* x_moe = nullptr;       // device, 3072: routed input
    const float* latent = nullptr;      // device, 768: latent down product
    const float* moe_sum = nullptr;     // device, 768: the weighted sum of the ten experts (ffn_moe_out)
    const int32_t* picks = nullptr;     // host, 10 (after any tie replay)
    const float* weights = nullptr;     // host, 10
    int tie = 0;                        // the card router flagged the row
    const float* expert_out = nullptr;  // host, 10 x 768: unweighted expert results in rank order
    const float* conv = nullptr;        // device, 16,896 x 3: recurrent blocks' new convolution history
    const float* state = nullptr;       // device, 24 x 64 x 128: recurrent blocks' new state (value rows j < 64)
    const uint16_t *hist_k = nullptr, *hist_v = nullptr, *hist_ik = nullptr;   // device: attention blocks' whole
    int hist_capacity = 0;              // F16 history planes (capacity x 256, 256, 128), the new row included
};

class Session {
public:
    // a tensor's bytes on the host, by name (called with the size the binding expects; the pointer is read once)
    using Fetch = std::function<const uint8_t*(const std::string& name, uint64_t bytes)>;
    using Probe = std::function<void(const BlockView&)>;

    // Uploads the whole trunk (every block, the output matrix) to the card. The expert banks stay in the file and
    // are read with pread into a bounded cache when picked.
    Session(const Model& m, const Fetch& fetch, const Options& o);
    ~Session();
    Session(const Session&) = delete;
    Session& operator=(const Session&) = delete;

    void reset();                      // empty history, zero state, position 0
    int position() const;
    int capacity() const;
    // Evaluates `token` at the current position and writes the 262,144 logits (host; nullptr: no output step),
    // then advances.
    void step(int token, float* logits, const Probe& probe = {});

    // Checkpoint of the session state (position, recurrent states, attention histories below the position), with
    // the model's and the arithmetic options' identity, the input tokens of the positions and a payload hash.
    // save: `tokens` holds the position's input tokens. load: refuses another model, other options, a corrupt file
    // or a token prefix that differs from tokens[0..count); returns the position.
    void save(const std::string& path, const int* tokens);
    int load(const std::string& path, const int* tokens, int count);
    // the position a checkpoint's header names (load() validates everything else); both check the memory floor
    // for their buffer (32 recurrent states plus 10,240 bytes a position) first
    static int checkpoint_position(const std::string& path);

    // The recurrent state of all 32 recurrent blocks (30.19 MiB), and its restoration for a position at or below the
    // current one whose attention history rows are still those of the same token prefix (rewind).
    std::vector<uint8_t> snapshot();
    void restore(const std::vector<uint8_t>& snap, int position);

    void get(void* host, const void* dev, uint64_t bytes);   // device to host (synchronous)
    unsigned long long launches() const;                       // card-0 kernel launches of the last step
    // memory nothing touches: MemAvailable minus the model file's resident pages (memory.hpp Guard::quantity);
    // step() refuses to start below the owner's 8 GiB floor
    int64_t untouched();

    struct Stats {
        uint64_t expert_hits = 0, expert_misses = 0, expert_bytes_read = 0, expert_cached_bytes = 0;
        uint64_t ties = 0, trunk_norm_redos = 0, trunk_down_redos = 0;
    };
    Stats stats();

    // The session's weights, states and executors for the prompt paths (prompt.hpp, plan step 9).
    Parts parts();

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

// Admission of a session on this machine (owner rules): drops the model file's clean page cache (the caller holds
// nano-model.lock, so no other Nano job reads it), then needs `fixed` bytes plus the expert cache plus 12 GiB of
// untouched memory (MemAvailable minus the model's resident pages). Returns the expert cache budget: `want`, or
// less when only less fits (at least 1 GiB, else an error).
uint64_t admit(const Model& m, uint64_t want_cache, uint64_t fixed);

// A Fetch that reads each tensor with pread into one reused buffer and drops its page cache afterwards.
Session::Fetch pread_fetch(const Model& m);

}  // namespace strata::nano::join
