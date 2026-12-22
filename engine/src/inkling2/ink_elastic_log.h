// What the log says when the global K/V takes memory from the experts and gives it back (cuda/ink_runner.cuh). Two pools share that code:
//   * the table pool (InkElasticSec4Pool with its own expert table: every expert starts on the card): its tail holds the coldest experts, by the pack's load order or the
//     routing heat, and each one is read back into its place when the memory returns;
//   * the slot pool of a load with experts in host memory (InkHybridEngine::tier_shrink / tier_regrow): the slots at the end of the pool are switched off by their address,
//     whatever expert is in them, and they come back empty: the next rounds fill them.
// No GPU here: tested on the CPU (tests/core/ink_elastic_log_test.cpp).
#pragma once

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <string>

namespace ink2 {

struct ElasticExperts {
    size_t on_card = 0;
    size_t on_host = 0;   // experts that are not on the card
};

// The slot pool's experts now: an expert is on the card while it holds a slot. The model's n_vram_experts / n_host_experts stay at the counts of the load on this path, and must:
// the choice of the decode graph and the drafting rule read them, and a kept conversation's identity contains them.
template <class Classes>
ElasticExperts elastic_slot_pool_experts(const Classes& classes, size_t n_total) {
    ElasticExperts x;
    for (const auto& c : classes) x.on_card += static_cast<size_t>(c.pol.n_resident());
    x.on_host = n_total > x.on_card ? n_total - x.on_card : 0;
    return x;
}

// Whose memory the K/V takes, for the start-up line.
inline const char* elastic_pool_gives(bool slot_pool) { return slot_pool ? "the expert slots at the end of the pool" : "the coldest experts"; }

// After the K/V took `chunks` chunks.
inline std::string elastic_taken_line(bool slot_pool, long long chunks, double mib, const ElasticExperts& x, size_t n_total) {
    char b[384];
    std::snprintf(b, sizeof b, "[InkElastic] %lld chunks (%.1f MiB) of %s went to the K/V: %zu of %zu experts stay on the card, %zu on the host",
                  chunks, mib, elastic_pool_gives(slot_pool), x.on_card, n_total, x.on_host);
    return b;
}

// After a context ended and `chunks` chunks came back.
inline std::string elastic_returned_line(bool slot_pool, int kv_tokens, long long chunks, const ElasticExperts& x) {
    char b[384];
    std::snprintf(b, sizeof b, "[InkElastic] context ended: K/V back to %d tokens, %lld chunks went back to the %s (%zu on the card, %zu on the host)",
                  kv_tokens, chunks, slot_pool ? "expert slots, which are empty until the next rounds fill them" : "experts", x.on_card, x.on_host);
    return b;
}

}  // namespace ink2
