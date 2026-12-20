// ink_managed.h - one conversation record in a launcher-managed session slot (STRATA_SESSION_DIR, ../common/managed_slots.hpp), GPU-free and backend-free.
//
// The slot helper owns the file: locks, the private path, the quota, a checksum over the whole record (checked before a read starts), atomic publication and
// consuming the file on read. This record says what the bytes mean: the engine's identity string (model file, engine build, backend layout), the prompt tokens the state belongs
// to, the pictures inside them (ink_pic_reuse.h) and the payload the backend exported (InkBackend::ParkedState::serialize).
//
// A read accepts a record only for the request that continues it: the same identity, a token prefix strictly shorter than the prompt that equals its start,
// and the same pictures at the same positions inside that prefix. The payload length is checked against what the record still holds before anything is
// allocated. Nothing here touches the engine: the caller activates the state only after restore() has returned true.
#pragma once

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <string>
#include <vector>

#include "ink_pic_reuse.h"

namespace ink2 {

inline constexpr char kManagedMagic[8] = {'I', 'N', 'K', 'M', 'S', 'E', 'S', '1'};
inline constexpr uint32_t kManagedMaxTokens = 1u << 26;
inline constexpr uint32_t kManagedMaxPics = 4096;
inline constexpr uint64_t kManagedMaxPayload = 1ull << 40;
inline constexpr size_t kManagedPiece = size_t{64} << 20;
inline constexpr uint64_t kManagedMaxFile = 7680ull << 20;   // the slot helper's cap on one slot file (record plus its 8-byte checksum)
inline constexpr uint64_t kManagedRamKeep = 8ull << 30;      // host RAM that stays available beside a managed save or read

/// The size of the slot file managed_write makes: the record (pictures: those that start inside the prefix) plus the helper's 8-byte checksum.
/// Lets a save be refused before the state is copied out of the GPU.
inline uint64_t managed_file_bytes(uint64_t identity, uint64_t tokens, uint64_t pics_inside, uint64_t payload) {
    return 8 + 4 + identity + 4 + 4 * tokens + 4 + pics_inside * (4 + 4 + sizeof(PicDigest)) + 8 + payload + 8;
}

/// Host RAM the kernel can still hand out (MemAvailable), in bytes; 0 when it cannot be read (the managed slots are Linux-only).
inline uint64_t managed_host_available() {
    FILE* f = std::fopen("/proc/meminfo", "r");
    if (!f) return 0;
    char line[256];
    unsigned long long kib = 0;
    bool got = false;
    while (!got && std::fgets(line, sizeof line, f)) got = std::sscanf(line, "MemAvailable: %llu kB", &kib) == 1;
    std::fclose(f);
    return got && kib < (1ull << 53) ? static_cast<uint64_t>(kib) << 10 : 0;
}

/// Whether `need` more bytes of host RAM leave at least kManagedRamKeep of `available`. An unknown amount (0) refuses.
inline bool managed_ram_admit(uint64_t need, uint64_t available) {
    return available >= kManagedRamKeep && need <= available - kManagedRamKeep;
}

struct ManagedRecord {
    std::vector<int32_t> tokens;
    std::vector<PicSpan> pics;
    std::vector<uint8_t> payload;
};

/// Writes one record. False: nothing worth writing (empty state, out of range) or the stream refused a write (quota, disk).
template <class Io>
bool managed_write(Io& io, const std::string& identity, const std::vector<int32_t>& tokens, const std::vector<PicSpan>& pics,
                   const std::vector<uint8_t>& payload) {
    if (identity.empty() || identity.size() > (1u << 16) || tokens.empty() || tokens.size() > kManagedMaxTokens || pics.size() > kManagedMaxPics ||
        payload.empty() || payload.size() > kManagedMaxPayload)
        return false;
    char magic[8];
    std::memcpy(magic, kManagedMagic, sizeof magic);
    uint32_t idlen = static_cast<uint32_t>(identity.size());
    uint32_t nt = static_cast<uint32_t>(tokens.size());
    std::vector<PicSpan> inside;                       // the pictures that start inside the prefix (pics_match counts exactly these)
    for (const PicSpan& s : pics) if (s.start < static_cast<int>(nt)) inside.push_back(s);
    uint32_t np = static_cast<uint32_t>(inside.size());
    uint64_t pl = payload.size();
    if (!io.bytes(magic, sizeof magic) || !io.pod(idlen) || !io.bytes(const_cast<char*>(identity.data()), idlen) || !io.pod(nt) ||
        !io.bytes(const_cast<int32_t*>(tokens.data()), static_cast<size_t>(nt) * sizeof(int32_t)) || !io.pod(np))
        return false;
    for (const PicSpan& s : inside) {
        int32_t a = s.start, b = s.rows;
        if (!io.pod(a) || !io.pod(b) || !io.bytes(const_cast<uint8_t*>(s.digest.data()), s.digest.size())) return false;
    }
    if (!io.pod(pl)) return false;
    for (size_t off = 0; off < payload.size(); off += kManagedPiece) {
        const size_t n = std::min(kManagedPiece, payload.size() - off);
        if (!io.bytes(const_cast<uint8_t*>(payload.data() + off), n)) return false;
    }
    return true;
}

/// Reads one record for this prompt. False: another engine or layout, a conversation this prompt does not continue, a damaged or short record.
/// `out` is filled only as far as the read went; use it only when the slot helper also accepts the record (its checksum covers everything read here).
/// `admit_payload` (optional) sees the payload length before any of it is allocated; false refuses the record.
template <class Io>
bool managed_read(Io& io, const std::string& identity, const std::vector<int32_t>& prompt, const std::vector<PicSpan>& prompt_pics, ManagedRecord& out,
                  const std::function<bool(uint64_t)>& admit_payload = {}) {
    out = ManagedRecord{};
    char magic[8];
    uint32_t idlen = 0;
    if (identity.empty() || !io.bytes(magic, sizeof magic) || std::memcmp(magic, kManagedMagic, sizeof magic) != 0 || !io.pod(idlen) || idlen != identity.size())
        return false;
    std::string id(idlen, '\0');
    if (!io.bytes(&id[0], idlen) || id != identity) return false;
    uint32_t nt = 0;
    if (!io.pod(nt) || nt == 0 || nt > kManagedMaxTokens || static_cast<size_t>(nt) >= prompt.size()) return false;
    out.tokens.resize(nt);
    if (!io.bytes(out.tokens.data(), static_cast<size_t>(nt) * sizeof(int32_t))) return false;
    if (!std::equal(out.tokens.begin(), out.tokens.end(), prompt.begin())) return false;
    uint32_t np = 0;
    if (!io.pod(np) || np > kManagedMaxPics) return false;
    out.pics.resize(np);
    int prev_end = 0;
    for (PicSpan& s : out.pics) {
        int32_t a = 0, b = 0;
        if (!io.pod(a) || !io.pod(b) || !io.bytes(s.digest.data(), s.digest.size())) return false;
        // ordered, not overlapping, starting inside the prefix (a picture the prefix ends inside of counts, as in pics_match)
        if (a < prev_end || b <= 0 || a >= static_cast<int32_t>(nt) || b > static_cast<int32_t>(kManagedMaxTokens)) return false;
        s.start = a;
        s.rows = b;
        prev_end = a + b;
    }
    const int n = static_cast<int>(nt);
    if (!pics_match(out.pics, n, prompt_pics) || !pics_match(prompt_pics, n, out.pics)) return false;
    uint64_t pl = 0;
    if (!io.pod(pl) || pl == 0 || pl > kManagedMaxPayload || pl > io.remaining()) return false;   // never more than the record still holds
    if (admit_payload && !admit_payload(pl)) return false;
    for (uint64_t off = 0; off < pl;) {
        const size_t piece = static_cast<size_t>(std::min<uint64_t>(kManagedPiece, pl - off));
        out.payload.resize(static_cast<size_t>(off) + piece);
        if (!io.bytes(out.payload.data() + off, piece)) return false;
        off += piece;
    }
    return true;
}

}  // namespace ink2
