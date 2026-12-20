// Host packing for the plain-card prompt. Low 16 bits name the original
// (row, rank) pair. High 16 bits name the full expert slot. Each group
// starts with a real pair, followed by up to three more for the same slot.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <stdexcept>

namespace strata::nano::xp::prompt_list {

constexpr int width = 4;
constexpr int experts = 512;
constexpr size_t capacity(size_t pairs) { return pairs + (width - 1) * experts; }

struct Counts {
    int groups;
    int hits;
};

inline Counts pack(const uint16_t* home, int card, const int32_t* picks, size_t pairs, uint32_t* list) {
    if (pairs > 65535 || (card != 0 && card != 1)) throw std::invalid_argument("prompt: invalid expert tile");
    int at[experts]{};
    int hits = 0;
    for (size_t p = 0; p < pairs; ++p) {
        const int e = picks[p];
        if (unsigned(e) >= experts) throw std::out_of_range("prompt: expert outside 0..511");
        if ((home[e] >> 14) == card + 1) {
            ++at[e];
            ++hits;
        }
    }
    int n = 0;
    for (int& offset : at) {
        const int count = offset;
        offset = n;
        n += (count + width - 1) / width * width;
    }
    std::fill_n(list, n, 0xffffu);
    for (size_t p = 0; p < pairs; ++p) {
        const int e = picks[p];
        const uint16_t h = home[e];
        if ((h >> 14) == card + 1) list[at[e]++] = (uint32_t(h & 8191) << 16) | uint32_t(p);
    }
    return {n / width, hits};
}

}  // namespace strata::nano::xp::prompt_list
