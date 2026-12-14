#pragma once

#include <algorithm>
#include <cstdint>

namespace strata::qwen35 {

struct SpecStep {
    int offered;
    int accepted;
};

struct SpecCounts {
    long long offered = 0;
    long long accepted = 0;

    constexpr int add(SpecStep step) {
        offered += step.offered;
        accepted += step.accepted;
        return step.accepted;
    }
};

// Leave room for the anchor row before the next hybrid rebalance.
constexpr int spec_draft_limit(int requested, int64_t position, int rebalance_interval) {
    if (rebalance_interval == 0) return requested;
    const int room = rebalance_interval - 1 - int(position % rebalance_interval);
    return std::min(requested, room);
}

}  // namespace strata::qwen35
