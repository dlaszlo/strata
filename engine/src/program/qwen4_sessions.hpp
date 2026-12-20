#pragma once
// Managed Qwen4 sessions use the single-stage session file format. Only the
// primary owns model state. The peer holds experts and must be idle at capture.
#include "../common/managed_slots.hpp"
#include "strata/core/conversation_file.hpp"
#include "strata/core/conversation_memory.hpp"
#include "strata/core/conversation_snapshot.hpp"
#include "strata/core/progress.hpp"

#include <cuda_runtime.h>
#include <cstdlib>
#include <string>
#include <utility>
#include <vector>

namespace strata::program::qwen4_sessions {

// Bind the file's own identity as well as its managed filename. Renaming two
// complete files must not allow one conversation to load the other's state.
inline bool bind_identity(core::SessionFileIdentity& id, const std::string& tag, int primary, int peer,
                          bool mtp, bool df2, bool block_tap) {
    const char* external = std::getenv("STRATA_SESSION_IDENTITY");
    int runtime = 0, driver = 0;
    if (!external || tag.empty() || cudaRuntimeGetVersion(&runtime) != cudaSuccess ||
        cudaDriverGetVersion(&driver) != cudaSuccess) return false;
    core::SessionIdentityBuilder fp(id.config);
    fp.str("managed-qwen4-v1", external);
    fp.str("session", tag);
    fp.i64("runtime", runtime);
    fp.i64("driver", driver);
    fp.i64("mtp", mtp);
    fp.i64("dflash2", df2);
    fp.i64("block_tap", block_tap);
    for (int dev : {primary, peer}) {
        fp.i64("device", dev);
        if (dev < 0) continue;
        cudaDeviceProp p{};
        if (cudaGetDeviceProperties(&p, dev) != cudaSuccess) return false;
        fp.bytes("gpu", p.uuid.bytes, sizeof p.uuid.bytes);
    }
    id.config = fp.digest();
    return true;
}

struct Storage {
    sessions::Slots slots;
    std::string owner;
    bool publishable = false;
    uint64_t ram_floor = 0, disk_floor = 0;

    static void beat(uint64_t, uint64_t) { core::progress_beat(); }
    auto admission() const {
        return [this](uint64_t need, std::string& why) {
            if (core::conversation_memory_admit(core::available_host_bytes(), need, ram_floor)) return true;
            why = "insufficient RAM for a session";
            return false;
        };
    }

    // As with SAVE, keep the deepest checkpoint as well as the live end, and
    // stream K/V from the primary. No second full host copy of a long turn.
    bool save(const core::SessionFileIdentity& id, const core::ConversationView& view,
              const core::SessionState& ss, const core::ModelGeometry& g, const core::QsaState* draft,
              bool& device_error, std::string& why) {
        core::SessionReadLimits limits;
        if (!core::conversation_session_read_limits(limits, ss, g, draft, view.ids.size(), 1, why)) return false;
        const uint64_t bound = core::session_read_max_file_bytes(limits);
        if (bound > UINT64_MAX - 16) return false;
        core::SessionSaveLive live;
        live.tokens = view.ids.size();
        live.kv_layers = limits.max_kv_layers;
        for (auto bytes : limits.max_state_bytes) {
            if (bytes > UINT64_MAX - live.state_bytes) return false;
            live.state_bytes += bytes;
        }
        std::vector<core::ConversationCheckpoint> kept;
        if (!core::session_save_checkpoints(view.checkpoints, live, admission(), kept, why)) return false;
        const core::ConversationView disk{view.ids, view.images, kept, view.cvec, view.loop_key};
        // Reject inconsistent host metadata before attempting GPU transfers.
        size_t snapshot_bytes = 0;
        if (!core::conversation_snapshot_bytes(disk, ss, g, draft, snapshot_bytes, why)) return false;
        core::SessionWriteOptions opt;
        opt.min_free_bytes = disk_floor;
        opt.progress = beat;
        return slots.save_file([&](const std::string& path) {
            core::SavedConversation meta;
            std::vector<core::SessionKvSource> sources;
            if (!core::conversation_snapshot_sources(meta, sources, disk, ss, g, draft, why)) {
                device_error = true;
                return false;
            }
            for (auto& source : sources) {
                source.read = [read = std::move(source.read), &device_error](size_t part, size_t off, void* dst, size_t n) {
                    if (read(part, off, dst, n)) return true;
                    device_error = true;
                    return false;
                };
            }
            size_t bytes = 0;
            return core::session_file_write(path, meta, sources, id, bytes, why, opt);
        }, bound + 16);  // room for the optional loop-key trailer
    }

    // Parse into host storage only. The regular parked-conversation path
    // validates geometry, grows the K/V, transfers it and mounts the match.
    bool read(const core::SessionFileIdentity& id, const core::SessionState& ss,
              const core::ModelGeometry& g, const core::QsaState* draft, uint64_t max_tokens,
              core::SavedConversation& image, std::string& why) {
        core::SessionReadLimits limits;
        limits.admit = admission();
        limits.progress = beat;
        if (!core::conversation_session_read_limits(limits, ss, g, draft, max_tokens, 1, why)) return false;
        return slots.restore_file([&](const std::string& path) {
            size_t bytes = 0;
            return core::session_file_read(path, id, image, bytes, why, limits) && image.live.imgs.empty();
        });
    }
};

}  // namespace strata::program::qwen4_sessions
