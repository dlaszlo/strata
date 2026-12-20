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
// The fused schedule (Options::schedule = kFused; plan items 1, 5, 6; spec section 1, "A concrete fusion target"):
// the whole token is one CUDA graph on card 0, replayed with the token's position and generation read on the card.
// Each block ends in at most one fused kernel of the join's own: a recurrent-only block before an attention block
// with a "seed" (the attention block's normalised read, its routed input, router, latent down product, selection,
// coding and the route's publication in mapped host memory), a routed block with a "boundary" (wait for the host's
// expert results on a flag in mapped host memory, combination in rank order, the routed tail with the FFN stream
// write, and the next routed block's route as in the seed). The attention mixer's output projection ends in the
// stream write. The host coordinator takes each route as soon as it is published (early expert start: the experts
// run while the card does the block's mixer and shared expert), replays a flagged selection, runs the ten experts
// and publishes their results; no host stream synchronisation inside the token. Kernel nodes per token on card 0:
// recurrent only 4, recurrent dense 5, recurrent routed 6, attention routed 7 + I; 228 + 8 I over the 40 blocks,
// 230 + 8 I with the embedding and the output step (one copy node more for the logits). Every output is the
// control's, byte for byte (each fused phase is the same device body on the same inputs). A failed wait (time
// out, host error, abort) makes the step fail and the session refuse further steps until reset() or load().
//
// State: the recurrent state and convolution history of the 32 recurrent blocks and the K/V/index-key history of the
// 8 attention blocks live on the card; step() advances them in place for the input token (the control path keeps no
// trial image: a failed step leaves the session unusable until reset() or load()).
#pragma once

#include "model.hpp"
#include "pools.hpp"
#include "trunk.hpp"
#include "vision.hpp"

#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace strata::nano::sampling { class CardFilter; }

namespace strata::nano::join {

enum Schedule : int { kControl = 0, kFused = 1 };
// The experts' arithmetic. kPlain: the oracle's plain AVX2 dot, every expert on the host (T2 against the whole-model
// oracle). kBlockSum: alternative grouping (plan item 3), the same on the host and on both cards, so the experts may live
// anywhere (step 7: Options::pools); T3 compares placements in it, it is not compared with the plain oracle.
// kPlainCard: AVX2 reduction order on both cards and the host. Full slots only, with either schedule.
enum Arith : int { kPlain = 0, kBlockSum = 1, kPlainCard = 2 };

struct Options {
    bool prompt_device1 = false;      // also run resident full slots on card 1 during prompt tiles
    bool reuse_experts = false;        // share full-slot prompt staging with the bounded host cache
    bool defer_logits = false;           // item 18: copy after the graph only if filtering falls back
    int device = 0;                     // card 0 (the 4070)
    int schedule = kControl;            // kControl: the unfused control path; kFused: one graph per token
    double wait_seconds = 120.0;        // fused: the bound of every wait on a flag (card and host)
    bool l2_preload = false;            // fused: plan item 15, the boundary pre-loads the next weights into L2
    int capacity = 4096;                // positions the attention history holds
    TrunkConfig trunk;                  // the trunk's kernel forms (T3 choices; all give the same bytes)
    int expert_workers = 5;             // host expert workers besides the calling thread
    uint64_t expert_cache_bytes = 16ull << 30;   // host copies of expert matrices kept (least recently used out)
    int chain_split = 4;                // attention chain kernel's value split (1, 2, 4, 8: the same bytes)
    int arith = kPlain;                 // Arith (the checkpoint identity names it)
    PoolOptions pools;                  // step 7, kBlockSum or kPlainCard: card slots, profile, promotion, lending
                                        // (pools.device1 alone, any arithmetic, with trunk.out_rows_second > 0: the
                                        // output step's last rows on card 1 in step(); card 0 keeps the whole matrix)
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
    const float* expert_out = nullptr;  // host, 10 x 768: unweighted expert results in rank order (every rank, from
                                        // the device that computed it)
    const int32_t* src = nullptr;       // host, 10: who computed each rank (0 host, 1 card 0, 2 card 1)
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
    // If filter is given, consume filter->take() first. Only an empty
    // result leaves the full row in logits. A probe always gets normal logits.
    // A vision::placeholder requires the corresponding projected row.
    void step(int token, float* logits, const Probe& probe = {}, sampling::CardFilter* filter = nullptr,
              const vision::Row* image = nullptr);

    // Checkpoint of the session state (position, recurrent states, attention histories below the position), with
    // the model's and the arithmetic options' identity, the input tokens of the positions and a payload hash.
    // Disk checkpoints only support text. Image prefixes use in-memory snapshots bound to serve::Committed.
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
    // card-0 kernels of the last step: the control's launches, or the kernel nodes of the graph the fused step ran
    // (counted in the instantiated graph itself, not by the enqueue calls)
    unsigned long long launches() const;
    // The schedule of the next steps (the state is shared: a session can alternate, as the twin test does).
    void set_schedule(int schedule);
    struct StepInfo {
        int schedule = -1;                          // the schedule the last step ran
        unsigned long long graph_launches = 0;      // graph launches of the last step (fused: 1)
        unsigned long long kernel_nodes = 0, memcpy_nodes = 0, memset_nodes = 0, other_nodes = 0;
        int per_block_max = 0, per_block_argmax = -1;   // the most kernels of one of the 40 blocks (the capture's
        int entry = 0, output = 0;                      // ledger, its sum checked against kernel_nodes); the
        std::vector<int> per_block;                     // embedding and the output step apart
    };
    StepInfo step_info() const;
    // Fault injection for the tests (T11). The fused path's coordinator, for routed block `routed` (ordinal) of the
    // next step: publishes no result (kMissing), publishes it `late_ms` late (kLate), marks it as failed (kHostError),
    // or first shows the previous generation's route, result and card 1 packets of the block, poisoned, for `late_ms`
    // (kStale; the step must give its normal result). Either schedule, the next occasion from now on (`routed` unused):
    // an expert matrix read from the file comes back short (kShortRead), an upload into a card slot (kUploadFail), a
    // card 1 copy of picks (kCard1Fail) or a loan taken back (kTakeBackFail) reports a failed transfer (the last three
    // need the pools; Pools::inject). One fault at a time; kNoFault disarms.
    enum Fault : int { kNoFault = 0, kMissing = 1, kLate = 2, kHostError = 3, kStale = 4, kShortRead = 5,
                       kUploadFail = 6, kCard1Fail = 7, kTakeBackFail = 8 };
    void inject(int fault, int routed, int late_ms = 0);
    // the fault that fired: the coordinator's in the last fused step, the others since inject() (kNoFault: none)
    int fault_reached() const;
    // memory nothing touches: MemAvailable minus the model file's resident pages (memory.hpp Guard::quantity);
    // step() refuses to start below the owner's 8 GiB floor
    int64_t untouched();
    bool reuse_experts() const;

    struct Stats {
        uint64_t expert_hits = 0, expert_misses = 0, expert_bytes_read = 0, expert_cached_bytes = 0;
        uint64_t prompt_host = 0, prompt_device = 0, prompt_disk = 0, prompt_seeded = 0;
        uint64_t ties = 0, trunk_norm_redos = 0, trunk_down_redos = 0;
        Pools::Stats pools;             // step 7 (zero without pools)
    };
    Stats stats();

    // The session's weights, states and executors for the prompt paths (prompt.hpp, plan step 9).
    Parts parts();
    // Step 7. The placement now in force (every expert on the host without pools).
    const xp::Placement& placement() const;
    // Test hook (T3): another placement from the next step on (residents uploaded now; requires pools).
    void set_placement(const xp::Placement& pl);
    // A prompt or verify pass that writes history rows up to `upto` - 1 first takes back the slots lent there. Every
    // multi-row writer (prompt paths, verify passes) must call reserve_history(position() + n) before it writes n rows
    // while lending is on (PoolOptions::lend); a single step() does it itself. reset(), restore() and load() release
    // the reservation.
    void reserve_history(int upto);
    // The picks this session has seen, as a profile for Options::pools.profile.
    void save_profile(const std::string& path) const;
    void set_promotion(int promote0, int promote1);   // run-time switches of the pools (T3 arms)
    void set_lending(bool on);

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
