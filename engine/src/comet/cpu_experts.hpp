#pragma once
#include <cstddef>

namespace strata::comet {

// Gather one bounded group of packed up/down pairs in DMA order.
void stage_experts(const void* up, const void* down, size_t up_bytes, size_t down_bytes,
                   const int* ids, int count, unsigned char* dst);

// Single-token host experts. up and down point at the first of 256 contiguous
// GGUF matrices. up is Q4_K, down_type is Q5_0 (6) or Q8_0 (8).
// For each of count (0..22) ids, emit one unweighted row of 1024 floats
// in selection order. The shared latent input has 1024 floats.
void cpu_experts(const void* up, const void* down, int down_type, const float* latent,
                 const int* ids, int count, float* outputs);

// Token-major tile. ids and outputs have 22 slots per token. A -1 ID
// leaves its output slot untouched for a GPU-resident expert.
inline constexpr int max_expert_tokens = 16;
void cpu_experts_batch(const void* up, const void* down, int down_type, const float* latent,
                       const int* ids, int tokens, float* outputs);

} // namespace strata::comet
