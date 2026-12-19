// Host memory accounting for Nano under the owner's rule "8 GiB, amihez a motor nem nyúl" (plan section 2.4).
//
// The engine's footprint is everything it touches: its own allocations, pinned buffers, and every resident page of a
// model file it has mapped. The footprint must leave 8 GiB that it never touches (the ballast of decision D1, which
// stands for the owner's programs) plus D1's 4 GiB of available memory: 12 GiB in all.
//
// Admission (2.4 point 6): before loading, MemAvailable minus the planned footprint must be at least the reserve.
// Each allocation is counted once: the host tier is the expert pages the engine keeps mapped, and nothing else
// contains it. Layouts are tried in order (default, then all slots fixed); if none fits the engine refuses to start
// and says why.
//
// Guard (2.4 point 7): MemAvailable counts the engine's own mapped file pages as available (they are reclaimable),
// so the running guard uses MemAvailable minus the engine's resident mapped pages: memory nobody uses. Below the
// reserve the engine first stops promotion and lending, then releases its adaptive host copies.
#pragma once

#include "model.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <limits>
#include <sstream>
#include <string>
#include <vector>

#include <sys/mman.h>
#include <unistd.h>

namespace strata::nano {

constexpr uint64_t kGiB = 1ull << 30;
constexpr uint64_t kMiB = 1ull << 20;

struct MemInfo {
    uint64_t total = 0, available = 0, swap_total = 0, swap_free = 0;   // bytes
};

// /proc/meminfo text to bytes; a missing MemTotal or MemAvailable is an error, never a zero.
inline MemInfo parse_meminfo(const std::string& text) {
    MemInfo m;
    bool have_total = false, have_available = false;
    std::istringstream in(text);
    std::string key;
    uint64_t kb = 0;
    std::string unit;
    std::string line;
    while (std::getline(in, line)) {
        std::istringstream ls(line);
        if (!(ls >> key >> kb)) continue;
        if (key == "MemTotal:") { m.total = kb * 1024; have_total = true; }
        else if (key == "MemAvailable:") { m.available = kb * 1024; have_available = true; }
        else if (key == "SwapTotal:") m.swap_total = kb * 1024;
        else if (key == "SwapFree:") m.swap_free = kb * 1024;
    }
    if (!have_total || !have_available) throw std::runtime_error("meminfo: MemTotal or MemAvailable missing");
    return m;
}

inline MemInfo read_meminfo(const char* path = "/proc/meminfo") {
    std::ifstream f(path);
    if (!f) throw std::runtime_error(std::string("cannot read ") + path);
    std::stringstream s;
    s << f.rdbuf();
    return parse_meminfo(s.str());
}

// Where the experts live. A fixed slot's expert has no host copy; an adaptive slot's expert also stays in the host tier.
struct Layout {
    std::string name;
    uint32_t fixed_slots = 0;       // experts with no host copy (on any card)
    uint32_t adaptive_slots = 0;    // experts on a card that keep their host copy (counted in the host tier)
};

// The parts of the footprint that are not the host tier. Estimates of plan 2.4 [E]; parameters, not constants.
struct FootprintParts {
    uint64_t embedding = 1610612736ull;     // the mapped input embedding table, counted whole
    uint64_t handoff = 1 * kGiB;            // pinned and mapped hand-off buffers (bounded)
    uint64_t heap = 2 * kGiB;               // engine heap, server, tokenizer, checkpoints
};

struct Footprint {
    uint64_t host_tier = 0, embedding = 0, handoff = 0, heap = 0;
    uint64_t total() const { return host_tier + embedding + handoff + heap; }
};

inline uint64_t total_experts() { return uint64_t(Dims::experts) * 28; }   // 14,336

inline Footprint plan_footprint(const Layout& l, const FootprintParts& p = {}) {
    if (uint64_t(l.fixed_slots) + l.adaptive_slots > total_experts())
        throw std::runtime_error("layout " + l.name + " has more slots than experts");
    Footprint f;
    f.host_tier = (total_experts() - l.fixed_slots) * Dims::expert_bytes;
    f.embedding = p.embedding;
    f.handoff = p.handoff;
    f.heap = p.heap;
    return f;
}

struct Admission {
    bool admitted = false;
    Layout layout;
    Footprint footprint;
    uint64_t available_before = 0, reserve = 0;
    std::string report;             // one line per layout tried, with the numbers
};

constexpr uint64_t kDefaultReserve = 12 * kGiB;   // 8 GiB never touched + D1's 4 GiB of available memory

inline std::string gib(uint64_t bytes) {
    char b[32];
    std::snprintf(b, sizeof b, "%.2f GiB", double(bytes) / double(kGiB));
    return b;
}

// Try the layouts in order; the first whose footprint leaves the reserve is taken.
inline Admission admit(const MemInfo& before, const std::vector<Layout>& layouts, uint64_t reserve = kDefaultReserve,
                       const FootprintParts& parts = {}) {
    Admission a;
    a.available_before = before.available;
    a.reserve = reserve;
    for (const Layout& l : layouts) {
        const Footprint f = plan_footprint(l, parts);
        const bool fits = before.available >= f.total() && before.available - f.total() >= reserve;
        a.report += l.name + ": footprint " + gib(f.total()) + " (host tier " + gib(f.host_tier) + "), available " +
                    gib(before.available) + ", left " +
                    (before.available >= f.total() ? gib(before.available - f.total()) : "-" + gib(f.total() - before.available)) +
                    ", reserve " + gib(reserve) + (fits ? ": admitted\n" : ": does not fit\n");
        if (fits) {
            a.admitted = true;
            a.layout = l;
            a.footprint = f;
            return a;
        }
    }
    a.report += "refused: no layout leaves " + gib(reserve) + " that the engine never touches\n";
    return a;
}

// Plan 2.4's layouts. Slot counts come from the placement (step 7); these are the plan's figures for 262,144 tokens.
struct SlotPlan {
    uint32_t slots_4060 = 2109;     // fixed: the 4060's experts are uploaded once and their file pages released
    uint32_t slots_4070 = 1316;     // adaptive by default
};
inline std::vector<Layout> plan_layouts(const SlotPlan& s = {}) {
    return {Layout{"default (4060 fixed, 4070 adaptive)", s.slots_4060, s.slots_4070},
            Layout{"all slots fixed", s.slots_4060 + s.slots_4070, 0}};
}

// Bytes of [base, base + len) that are resident in the page cache (for a file mapping: whether or not this process
// has faulted them in). The range is widened to whole pages.
inline uint64_t resident_bytes(const void* base, uint64_t len) {
    if (!len) return 0;
    static const uint64_t page = uint64_t(sysconf(_SC_PAGESIZE));
    const uint64_t start = uint64_t(reinterpret_cast<uintptr_t>(base)) / page * page;
    const uint64_t stop = (uint64_t(reinterpret_cast<uintptr_t>(base)) + len + page - 1) / page * page;
    const uint64_t pages = (stop - start) / page;
    std::vector<unsigned char> vec(std::min<uint64_t>(pages, 1u << 20));
    uint64_t resident = 0;
    for (uint64_t done = 0; done < pages; done += vec.size()) {
        const uint64_t n = std::min<uint64_t>(vec.size(), pages - done);
        if (mincore(reinterpret_cast<void*>(start + done * page), n * page, vec.data()) != 0)
            throw std::runtime_error("mincore failed");
        for (uint64_t i = 0; i < n; ++i) resident += vec[i] & 1;
    }
    return resident * page;
}

// The running guard. `engine_mapped_resident` is the resident size of the engine's own mapped ranges (host tier and
// embedding table), from resident_bytes(). The smallest guard value is kept per request (counter of 2.4 point 8).
class Guard {
public:
    enum class Action { None, StopPromotion, ReleaseAdaptive };
    explicit Guard(uint64_t reserve = kDefaultReserve, uint64_t release_margin = 1 * kGiB)
        : reserve_(reserve), release_margin_(release_margin) {}
    static int64_t quantity(const MemInfo& m, uint64_t engine_mapped_resident) {
        return int64_t(m.available) - int64_t(engine_mapped_resident);
    }
    // Below the reserve: stop promotion and lending. Below the reserve minus the margin: release adaptive copies.
    Action sample(const MemInfo& m, uint64_t engine_mapped_resident) {
        const int64_t q = quantity(m, engine_mapped_resident);
        smallest_ = std::min(smallest_, q);
        if (q >= int64_t(reserve_)) return Action::None;
        if (q >= int64_t(reserve_) - int64_t(release_margin_)) return Action::StopPromotion;
        return Action::ReleaseAdaptive;
    }
    int64_t smallest() const { return smallest_; }
    void new_request() { smallest_ = std::numeric_limits<int64_t>::max(); }

private:
    uint64_t reserve_, release_margin_;
    int64_t smallest_ = std::numeric_limits<int64_t>::max();
};

}  // namespace strata::nano
