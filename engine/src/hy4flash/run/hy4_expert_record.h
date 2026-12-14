#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace hy4 {

struct ColdRead {
    uint64_t offset = 0, bytes = 0, requested = 0, submitted = 0, completed = 0;
    bool ok = false;
};

// One CPU expert body used by one 512-row subblock, including cache hits.
struct ColdUse {
    int key = -1, slot = -1, evicted = -1, subblock = 0, wave = 0;
    uint64_t body_bytes = 0, aligned_bytes = 0, gate_up_bytes = 0, queued = 0;
    uint64_t gate_use = 0, down_use = 0;
    bool hit = false, prefetch = false, gate_late = false, down_late = false;
    int count = 0;
    std::array<ColdRead, 2> reads{};  // contiguous gate+up and down spans
};

struct ColdTrace {
    std::vector<ColdUse> uses;
    size_t limit = 0;
    uint64_t drops = 0;

    void observe_gate(bool gate_ready, bool up_ready) {
        if (!gate_ready || !up_ready) ++drops;
    }

    void add(const ColdUse& use) {
        if (uses.size() == limit) { ++drops; return; }
        uses.push_back(use);
    }
};

}  // namespace hy4
