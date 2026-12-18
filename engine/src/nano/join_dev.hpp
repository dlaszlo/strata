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

}  // namespace strata::nano::join::dev
