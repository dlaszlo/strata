// The parts of a joined session (join.hpp) that the prompt paths (prompt.hpp, plan R4 step 9) drive directly: the
// same weights on the card, the same recurrent states and attention histories, the same router and host experts as
// the token step. Everything stays owned by the session; the pointers are valid while it lives.
//
// A prompt path that advances the state must leave `*pos` at the new position and the states and histories exactly as
// the token step would have left them after the same tokens (plan 4.1, T4).
#pragma once

#include "attn.hpp"
#include "experts.hpp"
#include "model.hpp"
#include "trunk.hpp"
#include "trunk_card.hpp"

#include <cstdint>
#include <functional>
#include <memory>

namespace strata::nano::join {

struct Parts {
    const Model* m = nullptr;
    TrunkCard* card = nullptr;                 // the session's (its scratch holds one row; weights are in blocks)
    const DevBlock* blocks = nullptr;          // 40, by physical index
    const int *rec_of = nullptr, *att_of = nullptr, *routed_of = nullptr;   // 40 each: compact index or -1
    RecState* rec = nullptr;                   // 32
    const attn::DevWeights* aw = nullptr;      // 8
    const attn::DevHistory* hist = nullptr;    // 8
    const float* const* router_w = nullptr;    // 28: ffn_gate_inp (512 x 3072 F32), by routed ordinal
    const float* const* router_b = nullptr;    // 28: the selection bias (512)
    const uint16_t* w_out = nullptr;           // the output matrix on card 0: its first out_rows rows (BF16 x 3072)
    int out_rows = 0;                          // rows of w_out on card 0 (the prompt paths need all 262,144)
    const float *head_read = nullptr, *out_norm = nullptr;
    const uint16_t* home = nullptr;            // the 512 homes of the session's placement (on the card)
    attn::Options aopt;
    int* pos = nullptr;                        // the session's position
    int* first_image = nullptr;                // first projected position, or -1 in text-only state
    bool* broken = nullptr;                    // the session's validity flag (join.cpp Session::Impl::broken): a prompt
                                               // pass refuses a broken session and keeps it broken until it completes
    int capacity = 0, device = 0;
    bool blocksum = false;
    bool plain_card = false;                   // exact AVX2 order for staged experts
    TrunkConfig trunk;
    // The session's host expert executor for routed block r (ordinal) and `rows` rows: picks rows x 10 (after any tie
    // replay), codes rows x 24 coded latent blocks; out gets rows x 10 x 768 unweighted results in rank order. Reads
    // the picked experts through the session's bounded cache (pread, memory floor checked).
    std::function<void(int r, const int32_t* picks, int rows, const xp::BlockQ8* codes, float* out)> host_experts;
    // A hit either copies the resident expert to dst or returns its immutable host buffer.
    // Prompt seeding never evicts. The reader joins all host copies before returning to decode.
    std::function<bool(int r, int e, uint8_t* dst, const uint8_t*& source)> stage_cached;
    // Limit speculative copies to available cache space. The caller publishes
    // them in staging order only after all positional reads have completed.
    std::function<size_t(size_t)> seed_count;
    std::function<void(int r, int e, std::unique_ptr<uint8_t[]>)> seed_cached;
    std::function<const float*(int, int, const int32_t*, const uint8_t*, uint16_t*)> prompt1;
    std::function<void()> wait1;
    std::function<int64_t()> untouched;        // the memory nothing touches (join::Session::untouched)
    std::function<void(uint64_t)> count_ties;  // router rows the host replayed
    // Makes the history hold positions up to the given one before a multi-row write (slot lending can shrink it);
    // empty: the history always holds the session's capacity.
    std::function<void(int)> reserve_history;
};

}  // namespace strata::nano::join
