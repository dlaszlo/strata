// Host-side runner of experts_plain.cuh for nano-experts-plain (no CUDA types in this header). Every call copies its
// inputs to the card, fills the outputs with the poison byte 0xA5, runs the kernels on one stream and copies the
// outputs back synchronously.
#pragma once

#include <cstdint>
#include <string>

namespace strata::nano::xp::plain_card {

constexpr uint8_t kPoison = 0xA5;

int device_count();

// device: CUDA device; card: the place the run stands for (0: Card0, 1: Card1). full: slots x 3,342,336 bytes (up,
// then down, row-major); home: the 512 homes of the block; picks: rows x 10; latent: rows x 816 bytes. hid: rows x 10
// x 4,352 bytes (an input when down_only); half_out: rows x 10 x 4,352 bytes or null; out: rows x 10 x 768 floats;
// dump: rows x 10 x 4,096 floats or null. Returns an empty string, or the CUDA error.
std::string run(int device, int card, const uint8_t* full, int slots, const uint16_t* home, const int32_t* picks,
                int rows, const uint8_t* latent, uint8_t* hid, uint8_t* half_out, float* out, float* dump,
                bool down_only);

}  // namespace strata::nano::xp::plain_card
