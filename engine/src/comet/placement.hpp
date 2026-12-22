#pragma once

#include <array>
#include <cstddef>
#include <vector>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>

namespace strata::comet {
struct Model;

// Non-owning target K or V allocation. Only its unused suffix can be lent.
struct KvPlane {
    void* data;
    size_t bytes;
};

// Entries 0 and 1 refer to the corresponding CUDA devices, 2 to the host.
// bytes and distinct_bytes are logical: the full GGUF size of the selected
// experts, per use and once per expert and tile. host_touched_bytes counts
// the distinct weight bytes the host kernels load for the same tiles. It
// differs from distinct_bytes[2] when the sparse cache serves an expert and
// stays zero without count_touched_bytes(). None of them is memory traffic.
struct PlacementStats {
    uint64_t prompt_upload_bytes = 0, prompt_slots = 0;
    uint64_t restored_bytes = 0;
    double restore_ms = 0;
    // Durations on overlapping worker streams and the submitting CPU.
    double stage_pack_ms=0, stage_wait_ms=0, stage_copy_ms=0, stage_compute_ms=0;
    uint64_t replacements = 0, replacement_bytes = 0;
    uint64_t adapted_bytes = 0;
    double adapt_ms = 0;
    uint64_t calls = 0, loan_bytes = 0, loan_upload_bytes = 0;
    std::array<uint64_t,3> picks{}, bytes{}, distinct_bytes{}, resident{}, resident_bytes{};
    uint64_t host_touched_bytes = 0;
};

class Placement {
public:
    // The model must outlive the placement. Budgets cover resident weights.
    // The optional profile contains one block number and 22 IDs per line.
    // Optional expert_work supplies 18432 floats per prompt row for the duration of run_prompt.
    Placement(Model&, int cache_mib, int peer_mib, const std::string& profile,
              const std::vector<KvPlane>& planes = {}, int prompt_capacity = 0, bool tensor = false,
              bool timing = false, bool expert_batch = false, float* expert_work = nullptr);
    ~Placement();

    // Reload borrowed slots only when all target rows are disposable.
    void reset_loans();
    void reserve_kv(size_t used_per_plane);
    // The callback may only run wide tiles. Restore the primary arena
    // before returning or propagating an error.
    void with_layers(int rows,const std::function<void(float*)>& fn);
    void require_restored() const;

    // Single caller. Arrays are on the host. Emit 22 unweighted 1024-float
    // rows in selection order and return with device 0 current.
    void run(int block, const float* latent, const int* ids, float* outputs);
    // 1..16 tokens. Per token the layout matches run(). Each token counts
    // as one call in stats, including when several use the same expert.
    void run_batch(int block, int count, const float* latent, const int* ids, float* outputs, bool paired_up = false);
    // Contiguous host IDs in token order. Latent inputs and unweighted
    // output rows stay on device 0, ordered on its default stream.
    void run_prompt(int block, int tokens, const float* latent, int stride,
                    const int* ids, float* outputs);
    // Replace at most limit fixed slots based on the completed prompt tile.
    void retune(int block, int tokens, const int* ids, int limit);
    // Count each target expert at most once per verification window.
    // Replacements run between windows, after both device streams joined.
    void begin_decode(int adapt_limit);
    void before_verify(int remaining);
    void end_decode();
    void count_touched_bytes();
    const PlacementStats& stats() const noexcept;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
} // namespace strata::comet
