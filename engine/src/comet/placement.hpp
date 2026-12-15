#pragma once

#include <array>
#include <cstdint>
#include <memory>
#include <string>

namespace strata::comet {
struct Model;

// Entries 0 and 1 refer to the corresponding CUDA devices, 2 to the host.
// bytes counts requested packed bytes, including repeated uses.
struct PlacementStats {
    uint64_t calls = 0;
    std::array<uint64_t,3> picks{}, bytes{}, distinct_bytes{}, resident{}, resident_bytes{};
};

class Placement {
public:
    // The model must outlive the placement. Budgets cover resident weights.
    // The optional profile contains one block number and 22 IDs per line.
    Placement(Model&, int cache_mib, int peer_mib, const std::string& profile);
    ~Placement();

    // Single caller. Arrays are on the host. Emit 22 unweighted 1024-float
    // rows in selection order and return with device 0 current.
    void run(int block, const float* latent, const int* ids, float* outputs);
    // 1..16 tokens. Per token the layout matches run(). Each token counts
    // as one call in stats, including when several use the same expert.
    void run_batch(int block, int count, const float* latent, const int* ids, float* outputs);
    const PlacementStats& stats() const noexcept;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
} // namespace strata::comet
