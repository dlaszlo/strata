// Host declarations of join_dev.cu (no CUDA types): the joined token's own card kernels and the launchers of step
// 5's router, coding and combination on device pointers. `stream` is a cudaStream_t (nullptr: the legacy stream).
#pragma once

#include <cstdint>

namespace strata::nano::join::dev {

void embed(const uint16_t* row, float* streams, int width, void* stream);
void router(const float* W, const float* bias, const float* x, int rows, float* logits, float* probs, float* sel,
            unsigned* done, int32_t* picks, float* weights, int32_t* tie, void* stream);
void code_q8(const float* x, int n, int rows, uint8_t* out, void* stream);
void combine(const uint16_t* home, const int32_t* picks, const float* weights, int rows, const float* r_card0,
             const float* r_card1, const float* r_host, float* out, void* stream);

// Step 7: the card experts of step 5 (k_up then k_down) on any card, for one routed block of `rows` rows. The bank
// names the card's slots by a table of addresses on that card (experts_cuda.cuh Bank); home: the block's 512 homes on
// that card; picks rows x 10 and latent rows x 816 bytes on that card. The current device must be the stream's.
struct ExpertBank {
    const uint8_t* const* full_ptr = nullptr;   // device table: slot -> 3,342,336 bytes (up, then down)
    const uint8_t* const* half_ptr = nullptr;   // device table: half slot -> 1,671,168 bytes (up)
    int card = 0;                               // 0: the 4070 (Place Card0), 1: the 4060 (Place Card1)
};
void experts(const ExpertBank& bank, const uint16_t* home, const int32_t* picks, int rows, const uint8_t* latent,
             uint8_t* hid, uint8_t* half_out, float* out, void* stream, bool plain = false);
// Exactly one weight source, either contiguous prompt staging or a slot table.
int plain_batch(const uint8_t* arena, const ExpertBank& bank, const uint32_t* list, int groups,
                const uint8_t* latent, uint8_t* hid, float* out, void* stream);
int plain_prompt_experts(const uint8_t* arena, const uint16_t* home, const int32_t* picks, int rows,
                         const uint8_t* latent, uint8_t* hid, float* out);
// Card 1's result of one routed block for the fused schedule: copies the ten rows `out` (10 x 768, card memory) into
// the mapped packet, then (after a system-wide fence) its stamp `gen`.
struct Card1Packet {
    volatile uint32_t stamp;
    int32_t pad_[3];
    float out[10 * 768];
};
void publish1(const float* out, Card1Packet* pkt, uint32_t gen, void* stream);

// ----------------------------------------------------------------------------------- the fused schedule (graph)

struct Desc;
// The output step split over both cards (plan item 8): card 0 publishes the output's normalised input (3,072 F32,
// device memory `x`) into a mapped packet stamped with the running token's generation (read from `desc`; a graph
// node), and card 1 computes its rows from it.
struct XPacket {
    volatile uint32_t stamp;
    int32_t pad_[3];
    float x[3072];
};
void publish_x(const float* x, XPacket* pkt, const Desc* desc, void* stream);
// Mapped host memory shared by the card and the host coordinator (plan item 5: the card waits on flags in mapped
// host memory, the host makes no blocking call per block). Every packet carries the token's generation as its
// stamp; a reader accepts a packet only with the current generation, so a late or stale one is never consumed.

// Host to card, written before the graph launch: the token's embedding row and its position and generation (the
// graph's first kernel copies them to the card's descriptor), and the abort word that releases every wait.
struct HostIn {
    uint16_t emb[3072];
    float image[3072];        // used only for the projected row (token == -1)
    int32_t pos;
    uint32_t gen;
    int32_t token;
    volatile int32_t abort;   // the host sets it to end every wait of the running graph (error or cancel)
};
// Card to host, one per routed block (by routed ordinal): the route of that block, published by the kernel that
// ends the preceding block (seed or boundary), before the block's mixer starts.
struct RoutePacket {
    volatile uint32_t stamp;   // written last, after a system-scope fence
    int32_t tie;               // the card's selection is ambiguous: picks and weights are replayed on the host
    int32_t picks[10];
    float weights[10];
    uint8_t codes[816];        // the latent's 24 Q8_0 blocks (34 bytes each)
    uint8_t pad_[8];
    float probs[512];          // only when tie
    float sel[512];
};
// Host to card, one per routed block: the final picks and weights (after any tie replay) and the ten unweighted
// expert results in rank order; the stamp is written last (release).
// src (step 7): who computed each rank's result: 0 the host (out[rank]), 1 card 0 (the boundary's own local experts,
// computed before its wait), 2 card 1 (its Card1Packet of the block, waited for by stamp).
struct ResultPacket {
    volatile uint32_t stamp;
    int32_t error;
    int32_t picks[10];
    float weights[10];
    int32_t src[10];
    int32_t pad_[2];
    float out[10 * 768];
};
// The card's descriptor of the running token (device memory), written by the embedding kernel.
struct Desc {
    int32_t pos;
    uint32_t gen;
    int error;  // sticky per graph launch, tested locally by route CTAs
};
// Status words in mapped host memory, written by the card (sticky): 1 a wait ran out of time, 2 aborted by the host,
// 3 a grid barrier ran out of time, 4 the host's result packet carried an error. After a failure the kernel computes
// and publishes nothing more (it still passes every barrier); the host drains the graph and refuses the step.
struct Status {
    volatile int32_t error;
    volatile int32_t block;    // the physical block of the first failing wait
};

// The embedding expansion of the graph: reads in->emb (mapped), writes the three streams and the descriptor.
void embed_live(const HostIn* in, float* streams, Desc* desc, void* stream);

// One fused kernel that ends a block (spec section 1, "A concrete fusion target"):
//   W, J (r_this >= 0, a routed block): wait for result packet r_this, combine its ten results in rank order into
//        moe_sum, then the routed tail: norm, latent up, + d, the one FFN stream write s_mid -> s_out
//   E, P (r_next >= 0): the following routed block's early route from e_streams (its input streams): moe read and
//        norm (x_moe F32), router on x_moe, latent down, then in the last CTA the selection, the latent's coding and
//        the route packet r_next
//   x_att (if set): the following attention block's normalised read of e_streams
// A boundary has r_this >= 0; a seed (after a block without routed part) has r_this < 0. Grid-wide phases are
// separated by grid barriers, so the kernel is only ever launched cooperative (co-resident grid, also as a captured
// graph node); a launch that cannot be cooperative is refused (the caller keeps the unfused control). Every CTA
// passes every barrier whatever its wait saw: a failed or timed-out wait only sets the sticky status, and the
// barrier's own wait is bounded too (status 3; the barrier words must then be cleared before the next launch).
struct RouteArgs {
    int block = -1;                      // physical block that ends with this kernel (status)
    int r_this = -1;
    const ResultPacket* res = nullptr;   // device pointer of the mapped result packets [28]
    float* moe_sum = nullptr;            // 768 (this block's)
    const uint16_t* latent_up = nullptr;
    const float* routed_norm = nullptr;
    const float* d = nullptr;            // the shared expert's down product
    const float* s_mid = nullptr;
    const float* ffn_mix = nullptr;
    const float* ffn_write = nullptr;
    float* s_out = nullptr;
    int r_next = -1;
    const float* e_streams = nullptr;
    const float* moe_read = nullptr;
    const float* pre_exp_norm = nullptr;
    const uint16_t* latent_down = nullptr;
    const float* router_w = nullptr;
    const float* router_b = nullptr;
    float* x_moe = nullptr;              // 3072 (the next block's)
    float* latent = nullptr;             // 768 (the next block's)
    float* probs = nullptr;              // 512 scratch
    float* sel = nullptr;                // 512 scratch
    int32_t* picks = nullptr;            // 10 scratch
    float* weights = nullptr;            // 10 scratch
    int32_t* tie = nullptr;              // 1 scratch
    uint8_t* codes = nullptr;            // 816 scratch
    RoutePacket* route = nullptr;        // device pointer of the mapped route packets [28]
    const float* att_read = nullptr;     // x_att: the next attention block's hc_attn_read and attn_norm
    const float* att_norm = nullptr;
    float* x_att = nullptr;
    const HostIn* in = nullptr;          // abort word (mapped)
    Status* status = nullptr;            // mapped
    Desc* desc = nullptr;
    unsigned* bar = nullptr;             // grid barrier: 2 words, zero at the start
    unsigned* done = nullptr;            // last-CTA ticket, zero at the start (the last CTA resets it)
    unsigned long long* norm_redo = nullptr;
    int force_seq_norm = 0;
    long long timeout_ns = 0;
    // Plan item 15 (a switch, off by default until timed): before the wait for the host's results, every CTA
    // prefetches its share of these weights into the card's L2 (this block's latent up, the next block's router and
    // latent down: the weights the kernel reads right after the wait). No arithmetic changes.
    const void* preload[3] = {nullptr, nullptr, nullptr};
    unsigned long long preload_bytes[3] = {0, 0, 0};
    // Step 7, card 0's own experts of this block (r_this >= 0, block-sum arithmetic): before the wait, every pair
    // whose home is on card 0 runs k_up's and k_down's bodies over the whole grid (from the route this block was
    // given: picks, tie and codes in the scratch above), into x_out (10 x 768); then x_done[r_this] gets the stamp
    // (mapped: the host may then overwrite card 0's slots). Skipped when the route is flagged (the host computes
    // every rank then). The combination takes each rank from the source the result packet names.
    int x_on = 0;
    bool x_plain = false;  // full slots, AVX2 reduction order on both devices
    ExpertBank x_bank;
    const uint16_t* x_home = nullptr;           // this block's 512 homes (card 0)
    uint8_t* x_hid = nullptr;                   // 10 x 4,352 scratch
    uint8_t* x_half = nullptr;                  // 10 x 4,352 scratch (half codes; the fused schedule has no halves)
    float* x_out = nullptr;                     // 10 x 768
    volatile uint32_t* x_done = nullptr;        // mapped, [28]
    const Card1Packet* c1 = nullptr;            // mapped, [28]: card 1's results
};
// grid: the CTAs to launch (route_grid gives the most that are resident at once); unroll 2, 4 or 8 (the trunk's
// form 0). The launch is cooperative; returns false and fills err when it is refused.
int route_grid(int unroll, int want);
bool route(const RouteArgs& a, int unroll, int grid, void* stream, const char** err);
const void* route_kernel(int unroll);   // the kernel's function (graph node accounting)

}  // namespace strata::nano::join::dev
