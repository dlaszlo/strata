#pragma once

namespace strata::comet {

// Single-token host experts. up and down point at the first of 256 contiguous
// GGUF matrices. up is Q4_K, down_type is Q5_0 (6) or Q8_0 (8).
// For each of count (0..22) ids, emit one unweighted row of 1024 floats
// in selection order. The shared latent input has 1024 floats.
void cpu_experts(const void* up, const void* down, int down_type, const float* latent,
                 const int* ids, int count, float* outputs);

} // namespace strata::comet
