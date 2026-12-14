// Hy4 MLA cache geometry shared by the device allocator and the disk cache.
#pragma once
#include <cstddef>
#include <cstdint>

namespace hy4 {

constexpr int MLA_KV_LORA = 512;
constexpr int MLA_ROPE = 64;
constexpr int MLA_ROW = MLA_KV_LORA + MLA_ROPE;  // FP16 latent + FP16 RoPE key
// INT8 latent, one FP16 scale per 64 values, then the FP16 RoPE key.
constexpr int MLA_ROW_Q8_BYTES = MLA_KV_LORA + (MLA_KV_LORA / 64 + MLA_ROPE) * sizeof(uint16_t);
constexpr int MLA_ROW_Q8_HALVES = MLA_ROW_Q8_BYTES / sizeof(uint16_t);

constexpr size_t mla_cache_bytes(int slots, bool kv_q8 = false) {
    return (size_t)slots * (kv_q8 ? MLA_ROW_Q8_BYTES : MLA_ROW * sizeof(uint16_t));
}

}  // namespace hy4
