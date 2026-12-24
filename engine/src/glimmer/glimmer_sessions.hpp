#pragma once
#include "../common/managed_slots.hpp"
#include <functional>
#include "glimmer_protocol.hpp"
#include "../common/sha256.hpp"
#include <fstream>

namespace strata::glimmer {

// All complete segments before the final text span belong to this key.
// Temporary filenames are deliberately excluded. Bind image order, boundaries,
// the actual bytes and the intervening tokens, including inserted delimiters.
using SegmentKey = std::array<uint8_t, 32>;
inline bool segment_key(const GenCommand& r, const PatchPlan& plan, SegmentKey& key) {
    common::Sha256 hash;
    for (size_t i = 0; i < plan.segments.size(); ++i) {
        const auto& seg = plan.segments[i];
        if (seg.kind == PatchSegmentKind::TextTokens && i + 1 == plan.segments.size()) break;
        const uint64_t count = seg.tokens.size();
        hash.update(reinterpret_cast<const uint8_t*>(&seg.kind), sizeof(seg.kind));
        hash.update(reinterpret_cast<const uint8_t*>(&count), sizeof(count));
        if (seg.kind == PatchSegmentKind::TextTokens) {
            if (count) hash.update(reinterpret_cast<const uint8_t*>(seg.tokens.data()), count * sizeof(int32_t));
        } else {
            std::ifstream in(r.images.at(seg.image_index), std::ios::binary);
            if (!in) return false;
            common::Sha256 picture;
            uint8_t buf[65536];
            while (in.read(reinterpret_cast<char*>(buf), sizeof(buf)) || in.gcount())
                picture.update(buf, in.gcount());
            if (!in.eof() || in.bad()) return false;
            auto digest = picture.finish();
            hash.update(digest.data(), digest.size());
        }
    }
    key = hash.finish();
    return true;
}

template<class Engine>
class ManagedPrompt {
    Engine& engine;
    sessions::Slots slots;
    static constexpr uint64_t version = 0x314d534d494c4747ULL;
    SegmentKey key{};
    std::vector<int32_t> prefix;
    std::vector<uint8_t> rings;
    int pos = 0;
    bool owned = false;
    bool memory_image = false;

public:
    explicit ManagedPrompt(Engine& e) : engine(e) {}
    bool enabled() const { return slots.enabled() && engine.batch_slots() <= 1; }

    void save() {
        if (!owned || !pos) return;
        bool ok = false;
        try {
            ok = slots.save([&](sessions::Stream& io) {
                uint64_t magic = version;
                uint32_t count = static_cast<uint32_t>(prefix.size());
                return io.pod(magic) && io.pod(key) && io.pod(pos) && io.pod(count) &&
                       io.bytes(prefix.data(), count * sizeof(int32_t)) &&
                       engine.checkpoint(pos, rings, &io, false);
            });
        } catch (const std::bad_alloc&) {}
        std::fprintf(stderr, "[glimmer] %s checkpoint at %d tokens\n", ok ? "saved" : "skipped", pos);
        pos = 0;
    }

    // Return the number of already evaluated positions, including expanded images.
    int begin(const GenCommand& r, const PatchPlan& plan, const std::vector<int32_t>& tail,
              int capacity, int& skip) {
        if (!enabled()) return 0;
        SegmentKey next{};
        // Untagged text uses generate()'s native prefix comparison. For
        // pictures retain the same byte-checked ring snapshot as a lease,
        // but never read or write a file for an untagged request.
        const bool plain_text = r.session.empty() && r.images.empty();
        if (plain_text && !memory_image && slots.same_live(r.session)) return 0;
        const bool cacheable = r.cache_prompt && !plain_text && !tail.empty() &&
                               segment_key(r, plan, next);
        const bool same = (owned || memory_image) && cacheable && slots.same_live(r.session);
        if (!same) {
            save();
            pos = 0;
            engine.invalidate_cache();
            owned = slots.select(cacheable ? r.session : std::string{});
            memory_image = cacheable && r.session.empty();
        }
        if (!owned && !memory_image) return 0;
        auto matches = [&]() {
            return pos > 0 && pos >= int(prefix.size()) && pos <= capacity && key == next &&
                   (r.images.empty() ? pos == int(prefix.size()) : pos > int(prefix.size())) &&
                   prefix.size() < tail.size() && tail.size() - prefix.size() + r.max_new <= size_t(capacity - pos) &&
                   std::equal(prefix.begin(), prefix.end(), tail.begin());
        };
        bool hit = false;
        try {
            if (same) {
                hit = matches() && engine.checkpoint(pos, rings, nullptr, false);
            } else if (owned) {
                hit = slots.restore([&](sessions::Stream& io) {
                    uint64_t magic;
                    uint32_t count;
                    if (!io.pod(magic) || magic != version || !io.pod(key) || key != next ||
                        !io.pod(pos) || !io.pod(count) || count >= tail.size()) return false;
                    prefix.resize(count);
                    return io.bytes(prefix.data(), count * sizeof(int32_t)) && matches() &&
                           engine.checkpoint(pos, rings, &io, false);
                });
            }
        } catch (const std::bad_alloc&) {}
        if (!hit) {
            engine.invalidate_cache();
            pos = 0;
        }
        key = next;
        skip = hit ? static_cast<int>(prefix.size()) : 0;
        return pos;
    }

    // Leave the mutable reply opener (and always at least one token for
    // logits) outside the checkpoint. Global K/V below the cut is immutable.
    bool prepare(std::vector<int32_t>& ids, int& base, int& done, int skip,
                 const std::function<bool(int,int)>& progress) {
        if ((!owned && !memory_image) || ids.empty()) return true;
        const int n = static_cast<int>(ids.size());
        const int cut = std::max(skip, n - (n >= 16 ? 8 : 1));
        if (cut > skip) {
            bool cancelled = false;
            engine.prefill_tokens(ids.data() + skip, cut - skip, done,
                [&](int count, int) {
                    cancelled = !progress(done + count, done + n - skip);
                    return !cancelled;
                });
            if (cancelled) return false;
            done += cut - skip;
        }
        if (done > 0 && done != pos) {
            pos = 0;
            try {
                prefix.assign(ids.begin(), ids.begin() + cut);
                if (engine.checkpoint(done, rings, nullptr, true)) pos = done;
            } catch (const std::bad_alloc&) {}
        }
        base = done;
        ids.erase(ids.begin(), ids.begin() + cut);
        return true;
    }
};
}  // namespace strata::glimmer
