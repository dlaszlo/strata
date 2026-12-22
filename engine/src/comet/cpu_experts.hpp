#pragma once
#include "sparse_growth.hpp"
#include <cstddef>
#include <cstdint>
#include <memory>

namespace strata::comet {

// Gather one bounded group of packed up/down pairs in DMA order.
void stage_experts(const void* up, const void* down, size_t up_bytes, size_t down_bytes,
                   const int* ids, int count, unsigned char* dst);

// Single-token host experts. up and down point at the first of 256 contiguous
// GGUF matrices. up is Q4_K, down_type is Q5_0 (6) or Q8_0 (8).
// For each of count (0..22) ids, emit one unweighted row of 1024 floats
// in selection order. The shared latent input has 1024 floats.
// touched, if given, grows by the distinct weight bytes the kernels load:
// the whole up matrix of each expert plus its whole down matrix or, from a
// packed copy, only the active column groups and their block scales. Several
// tokens of a tile sharing an expert count its bytes once. This is neither
// the logical size of the experts nor memory traffic. It leaves out repeated
// loads, CPU cache hits, prefetch and the one-time packing.
void cpu_experts(const void* up, const void* down, int down_type, const float* latent,
                 const int* ids, int count, float* outputs, uint64_t* touched = nullptr);

// Token-major tile. ids and outputs have 22 slots per token. A -1 ID
// leaves its output slot untouched for a GPU-resident expert.
inline constexpr int max_expert_tokens = 16;
// Per-placement, single-caller cache. Pointers into the immutable model
// mapping must stay valid for the lifetime of the cache.
class SparseDown {
public:
    explicit SparseDown(size_t file_bytes, int limit_mib = -1, int q5_hits = -1, int recycle = -1,
                        const SparseSystem* system = nullptr);
    ~SparseDown();
    void allow_pack(bool enable);
    // STRATA_COMET_SPARSE_DRAFT=1 lets MTP use the same host cache as
    // verification. Requires STRATA_COMET_SPARSE_MIB > 0. No extra slots.
    bool use_for_draft() const;
    size_t packed() const;
    size_t capacity() const;
    // Called after the GPU stream has published this expert, outside a tile.
    void promoted(const void* down);
private:
    struct Impl;
    std::unique_ptr<Impl> impl;
    friend void cpu_experts_batch(const void*, const void*, int, const float*,
                                  const int*, int, float*, SparseDown*, bool, uint64_t*);
};
void cpu_experts_batch(const void* up, const void* down, int down_type, const float* latent,
                       const int* ids, int tokens, float* outputs, SparseDown* cache = nullptr,
                       bool paired_up = false, uint64_t* touched = nullptr);

} // namespace strata::comet
