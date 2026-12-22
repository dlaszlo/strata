#pragma once
#include <chrono>
#include <cstdint>

namespace strata::comet {

// Asked once before the sparse cache allocates another packed expert, never
// for a hit or for reused storage. A low reading pauses growth instead of
// ending it. MemAvailable already excludes the experts packed so far, so
// each reading only covers memory the cache does not hold yet.
class SparseGrowth {
public:
    using Clock = std::chrono::steady_clock;
    // 12 GiB stay free and one GiB is left for workspaces.
    static constexpr uint64_t reserve = 13ull<<30;
    // Demand one GiB more before growing again. Neither a value moving
    // around the reserve nor the next few experts can toggle the pause.
    static constexpr uint64_t resume = reserve + (1ull<<30);
    // Wait without another query. Candidates arrive several times per tile.
    static constexpr std::chrono::seconds pause{30};

    // available() returns bytes, zero if they are unknown.
    template<class Available>
    bool allow(Clock::time_point now, Available&& available) {
        if (low && now < retry) return false;
        low = available() < (low ? resume : reserve);
        if (low) retry = now + pause;
        return !low;
    }

private:
    bool low = false;
    Clock::time_point retry{};
};

// The readings behind the rule. A test replaces them.
struct SparseSystem {
    uint64_t (*available)();
    SparseGrowth::Clock::time_point (*now)();
};

} // namespace strata::comet
