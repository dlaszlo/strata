#pragma once
#include <algorithm>
#include <cstdint>

namespace hy4 {

inline uint64_t cold_untouched_kib(uint64_t avail, uint64_t cgroup, uint64_t mapped, uint64_t swapped) {
    if (avail == UINT64_MAX) return 0;  // missing MemAvailable
    const uint64_t limit = std::min(avail, cgroup);
    if (mapped >= limit || swapped >= limit - mapped) return 0;
    return limit - mapped - swapped;
}

inline uint64_t cold_start_budget(uint64_t free_b, uint64_t floor_b, uint64_t slot_bytes) {
    const uint64_t reserve = std::max<uint64_t>(12ull << 30, floor_b);
    if (free_b < reserve || slot_bytes > (free_b - reserve) / 2) return 0;
    return free_b - reserve - 2 * slot_bytes;
}

inline bool cold_can_start(uint64_t free_b, uint64_t floor_b, uint64_t slot_bytes) {
    return floor_b >= (8ull << 30) && slot_bytes <= cold_start_budget(free_b, floor_b, 0) / 2 && slot_bytes != 0;
}

// An anonymous reservation costs RAM later, when an SSD read fills it. Count
// bytes already faulted in once, plus headroom. Never add the same headroom
// to the current slot limit again on each idle tick.
inline int cold_slot_target(uint64_t free_b, uint64_t floor_b, uint64_t filled, uint64_t slot_bytes, int active, int cap) {
    const uint64_t reserve = floor_b + (1ull << 30);
    const uint64_t budget = free_b >= reserve ? filled + (free_b - reserve)
                                              : filled - std::min(filled, reserve - free_b);
    const int target = (int)std::min<uint64_t>(cap, budget / slot_bytes);
    // Keep a 64 MiB dead band to avoid churning the last few slots.
    if (target < active && free_b > floor_b && active * slot_bytes - budget <= (64ull << 20)) return active;
    return std::max(2, target);
}

}  // namespace hy4
