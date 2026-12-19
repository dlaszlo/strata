// Upload of the Nano trunk to a card (milestone 2, "first safe request", of plan 2.5): a device arena that the queued
// reader's sink copies into, and a position-keyed hash that the host computes while it reads and the card computes
// over the arena afterwards, so that a chunk that went to the wrong place, twice or not at all is found.
#pragma once

#include <atomic>
#include <cstdint>
#include <cstring>

namespace strata::nano {

// Contribution of one 8-byte word at word index i: zero for a zero word (the arena starts zeroed, so gaps add
// nothing), otherwise a 64-bit mix of the word and its index. The sum over all words (mod 2^64) is the hash.
#if defined(__CUDACC__)
__host__ __device__
#endif
inline uint64_t upload_word_hash(uint64_t i, uint64_t w) {
    if (w == 0) return 0;
    uint64_t z = w ^ (i * 0x9e3779b97f4a7c15ull);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
    return (z ^ (z >> 31)) | 1;
}

// Hash of `len` bytes placed at arena offset `dest` (8-byte aligned). A last partial word counts as zero-padded, which
// is what the zeroed arena holds after it.
inline uint64_t upload_host_hash(uint64_t dest, const uint8_t* p, uint64_t len) {
    uint64_t h = 0, i = dest / 8, k = 0;
    for (; k + 8 <= len; k += 8, ++i) {
        uint64_t w;
        std::memcpy(&w, p + k, 8);
        h += upload_word_hash(i, w);
    }
    if (k < len) {
        uint64_t w = 0;
        std::memcpy(&w, p + k, len - k);
        h += upload_word_hash(i, w);
    }
    return h;
}

class CardArena {
public:
    // Allocates and zeroes `bytes` on `device`; throws when the card has less than bytes + margin free.
    CardArena(int device, uint64_t bytes, uint64_t margin = 512ull << 20);
    ~CardArena();
    CardArena(const CardArena&) = delete;
    CardArena& operator=(const CardArena&) = delete;
    // Copies `len` host bytes to arena offset `dest`; safe from several threads at once. Synchronous.
    void put(uint64_t dest, const uint8_t* data, uint64_t len);
    // The hash of the whole arena, computed on the card.
    uint64_t device_hash();
    uint64_t bytes() const { return bytes_; }

private:
    int device_;
    uint64_t bytes_;
    uint8_t* base_ = nullptr;
};

}  // namespace strata::nano
