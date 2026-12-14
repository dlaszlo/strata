#pragma once

#include "strata/core/expert_record.hpp"

namespace strata::qwen35::expert_trace {
namespace R = strata::expert_record;
using Work = R::OrnithWork;

enum class Path { resident, prompt, streamed, hybrid };
inline constexpr const char* paths[] = {"resident", "prompt", "streamed", "hybrid"};

struct LayerObservation {
    Path path = Path::resident;
    bool peer_planned = false;
    bool peer_compare = false;
    bool cpu_reference = false;
    uint64_t stamp = 0;
};

inline uint16_t pick(int expert, R::Lane lane, int experts) {
    return expert >= 0 && expert < experts ? uint16_t(expert | (lane << R::lane_shift)) : R::skipped;
}

inline R::Lane hybrid_lane(int kind) {
    constexpr R::Lane lanes[] = {R::card, R::cpu_ram, R::peer};
    return kind >= 0 && kind < 3 ? lanes[kind] : R::unavailable;
}

// Accumulate the work visible in the selected picks, independent of the
// engine's cumulative hybrid/peer ledger.
inline void observe_layer(Work& work, const LayerObservation& layer, const uint16_t* picks, int entries,
                          size_t blob_bytes, int n_embd, std::vector<uint8_t>& peer_seen) {
    work[Work::prompt_layers] += layer.path == Path::prompt || layer.path == Path::streamed;
    if (layer.path != Path::hybrid) return;
    std::fill(peer_seen.begin(), peer_seen.end(), 0);
    int peers = 0;
    bool merged = false;
    for (int i = 0; i < entries; ++i) {
        const int lane = picks[i] >> R::lane_shift;
        if (lane == R::card) ++work[Work::hybrid_card];
        if (lane == R::cpu_ram) {
            merged = true;
            ++work[Work::cpu];
            work[Work::tier_misses] += layer.peer_planned;
        }
        if (lane == R::peer) {
            merged = true;
            ++peers;
            const int expert = picks[i] & R::expert_mask;
            if (expert < int(peer_seen.size()) && !peer_seen[expert]) {
                peer_seen[expert] = 1;
                work[Work::tier_blob] += blob_bytes;
            }
        }
    }
    if (merged) work[Work::merge_bytes] += size_t(entries) * (size_t(n_embd) + 1) * 4;
    work[Work::peer] += peers;
    work[Work::tier_hits] += peers;
    work[Work::peer_launches] += peers > 0;
    work[layer.cpu_reference ? Work::cpu_shadow : Work::cpu_skips] += peers;
}

inline void observe_movement(Work& work, const R::Movement& move) {
    const std::string_view reason(move.reason);
    if (reason == "q36-stage-card") {
        ++work[Work::stage_card_copies];
        work[Work::stage_card_bytes] += move.bytes;
    }
    if (reason == "q36-stage-ram") {
        ++work[Work::stage_ram_copies];
        work[Work::stage_ram_bytes] += move.bytes;
    }
    if (reason == "q36-peer-activation-download") work[Work::peer_activation_download_bytes] += move.bytes;
    if (reason == "q36-peer-input") work[Work::tier_in] += move.bytes;
    if (reason == "q36-peer-output") work[Work::tier_out] += move.bytes;
    if (reason == "q36-primary-swap") ++work[Work::primary_swaps];
    if (reason == "q36-peer-swap") {
        ++work[Work::peer_swaps];
        work[Work::peer_swap_bytes] += move.bytes;
    }
    if (reason == "q36-peer-refusal") ++work[Work::peer_prompt_refusals];
    if (reason == "q36-peer-check") work[Work::check_rows] += move.units;
    if (reason == "q36-peer-check-bad") work[Work::check_bad] += move.units;
}

}  // namespace strata::qwen35::expert_trace
