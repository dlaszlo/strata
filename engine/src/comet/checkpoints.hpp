#pragma once

#include "../common/managed_slots.hpp"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <string>
#include <vector>

namespace strata::comet {

// The lease selects a single file. Its payload is a Comet prompt boundary,
// never the running decode state or its unverified MTP proposals.
class Checkpoints {
    sessions::Slots slots_;
    bool owned_ = false, complete_ = false;

    template<class Engine>
    static bool transfer(Engine& engine, sessions::Stream& io, const std::vector<int>* incoming) {
        constexpr std::uint64_t version = 0x0154454d4f43ULL; // COMET v1
        auto magic = version;
        int capacity = engine.opts.ctx, depth = engine.opts.mtp;
        auto& ids = engine.saved_prompt;
        auto& logits = engine.saved_logits;
        std::uint32_t count = static_cast<std::uint32_t>(ids.size());
        if (!io.pod(magic) || magic != version ||
            !io.pod(capacity) || capacity != engine.opts.ctx ||
            !io.pod(depth) || depth != engine.opts.mtp ||
            !io.pod(count) || count == 0 || count > static_cast<unsigned>(capacity)) return false;
        if (incoming) {
            if (count > incoming->size()) return false;
            ids.resize(count);
            logits.resize(131072);
        }
        if (ids.size() != count || logits.size() != 131072 ||
            !io.bytes(ids.data(), count * sizeof(int)) ||
            (incoming && !std::equal(ids.begin(), ids.end(), incoming->begin())) ||
            !io.bytes(logits.data(), logits.size() * sizeof(float)) ||
            !std::all_of(logits.begin(), logits.end(), [](float x) { return std::isfinite(x); }))
            return false;
        return engine.transfer_boundary(io, count, io.writing()) && (io.writing() || io.remaining() == 0);
    }

public:
    bool enabled() { return slots_.enabled(); }

    template<class Engine>
    void save(Engine& engine) {
        if (!owned_ || !complete_ || !engine.valid || !engine.boundary_valid) return;
        slots_.save([&](sessions::Stream& io) { return transfer(engine, io, nullptr); });
    }

    template<class Engine>
    void select(Engine& engine, const std::string& tag, const std::vector<int>& prompt) {
        if (!owned_ && tag.empty()) return; // Normal untagged traffic stays in memory.
        if (!owned_ || !slots_.same(tag)) {
            save(engine);
            complete_ = false;
            // Block both the append path and the --hold fallback before any
            // slot change. A missing or retired lease starts from zero.
            engine.valid = engine.boundary_valid = false;
            owned_ = slots_.select(tag);
            if (owned_ && slots_.restore([&](sessions::Stream& io) { return transfer(engine, io, &prompt); })) {
                // Only the helper's final checksum and EOF authorize use.
                // Empty history makes begin() take the recurrent boundary path
                // even for an exact retry, which needs the stored logits.
                engine.history.clear();
                engine.valid = engine.boundary_valid = true;
            }
            // On a miss begin() calls reset(), also reclaiming any KV loans
            // affected by a truncated file or checksum failure.
        }
        complete_ = false;
    }

    bool owned() const { return owned_; }
    void complete(bool ok) { complete_ = ok; }
};

} // namespace strata::comet
