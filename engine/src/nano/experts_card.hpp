// Host-side driver of the card kernels of experts_cuda.cuh, for tests and tools (no CUDA types in this header).
// Every call copies its inputs to the card, runs the kernels on one stream and copies the outputs back
// synchronously. The engine's own token graph (step 6) launches the same kernels on device pointers instead
// (experts_cuda.cuh, launch_*).
#pragma once

#include "experts.hpp"

#include <cstdint>
#include <memory>

namespace strata::nano::xp::card {

int device_count();

class Card {
public:
    // device: CUDA device; card: the place this card stands for (0: Card0, the 4070; 1: Card1, the 4060).
    // full_slots, half_slots: pool sizes; max_rows: the widest span a call may pass.
    Card(int device, int card, int full_slots, int half_slots, int max_rows);
    ~Card();
    Card(const Card&) = delete;
    Card& operator=(const Card&) = delete;

    void upload_full(int slot, const uint8_t* up, const uint8_t* down);  // row-major matrices; nullptr skips a part
    void upload_half(int slot, const uint8_t* up);
    void set_homes(const Home* homes);                                    // the 512 homes of one routed block

    // F32 rows (n a multiple of 32) to Q8_0 blocks.
    void code(const float* x, int n, int rows, BlockQ8* out);
    // The card's pairs of one block: picks rows x 10, latent rows x 24 blocks. Outputs rows x 10 x ...: hid (codes of
    // the card's full pairs), half_out (codes of its half-resident pairs), out (768 results of its full pairs), dump
    // (optional: 4,096 up sums before the activation, for its up pairs). Pairs the card does not compute are left
    // as a poison pattern (0xA5 bytes).
    void experts(const int32_t* picks, int rows, const BlockQ8* latent, BlockQ8* hid, BlockQ8* half_out, float* out,
                 float* dump = nullptr);
    // Only the down product of the card's full pairs, from given codes (rows x 10 x 128 blocks).
    void down(const int32_t* picks, int rows, const BlockQ8* hid, float* out);
    // The weighted sum in rank order; each pair's row from r_card0, r_card1 or r_host by its down executor.
    void combine(const int32_t* picks, int rows, const float* weights, const float* r_card0, const float* r_card1,
                 const float* r_host, float* out);
    // The router: W 512 x 3072, bias 512, x rows x 3072 F32: the original F32 routed input (router::route), never
    // the latent projection's BF16-rounded copy. Outputs rows x 512 (logits, probs, sel), rows x 10 (picks,
    // weights; valid where tie[row] == 0: router::replay_ties fills the flagged rows from probs and sel).
    void route(const float* W, const float* bias, const float* x, int rows, float* logits, float* probs, float* sel,
               int32_t* picks, float* weights, int32_t* tie);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace strata::nano::xp::card
