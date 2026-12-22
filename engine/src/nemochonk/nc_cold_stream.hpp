// engine/src/nemochonk/nc_cold_stream.hpp - which cold (host RAM) experts a prefill chunk streams over PCIe to the GPU.
// No CUDA includes: nc_engine.cu and the CPU test (engine/tests/nemochonk/test_nc_cold_stream.cpp) run these same rules.
#pragma once

#include "nc_cpu_mxfp4.hpp"

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <vector>

namespace strata::nemochonk {

// The streaming kernels (tensor cores) take chunks of at least this many tokens.
inline constexpr int NC_COLD_MIN_CHUNK = 32;

// One expert's place in its layer's host arena. An offset of 0 says nothing: the first expert of the arena has it, and so
// has every expert that lives only on a card. `in_host` is the one test for a host copy.
struct HostExpertSlice {
    ExpertFmt fmt = ExpertFmt::MXFP4;
    bool in_host = false;
    size_t w1_off = 0, s1_off = 0, w2_off = 0, s2_off = 0;
    size_t nbytes = 0;
};

// Gives every expert that needs a host copy a 64-byte aligned range of the arena -> the arena's size. The peer card's experts
// never have a copy, the main card's have none when `vram_has_no_host`. `split(slice)` sets the other offsets from w1_off.
template <class Split>
size_t nc_layout_host_arena(std::vector<HostExpertSlice>& slices, const std::vector<bool>& in_vram,
                            const std::vector<bool>& in_peer, bool vram_has_no_host, Split split) {
    size_t end = 0;
    for (size_t e = 0; e < slices.size(); ++e) {
        auto& sl = slices[e];
        sl.in_host = !in_peer[e] && !(in_vram[e] && vram_has_no_host);
        sl.w1_off = sl.s1_off = sl.w2_off = sl.s2_off = 0;
        if (!sl.in_host) continue;
        sl.w1_off = end;
        split(sl);
        end = (end + sl.nbytes + 63u) & ~size_t(63);
    }
    return end;
}

// The first expert that is on no card and has no host copy, -1 when every expert is somewhere. Checked once at load.
inline int nc_homeless_expert(const std::vector<HostExpertSlice>& slices, const std::vector<int>& expert_to_slot,
                              const std::vector<int>& peer_expert_to_slot) {
    for (size_t e = 0; e < slices.size(); ++e) {
        if (!slices[e].in_host && expert_to_slot[e] < 0 && peer_expert_to_slot[e] < 0) return (int)e;
    }
    return -1;
}

inline bool nc_cold_fmt_ok(ExpertFmt fmt) { return fmt == ExpertFmt::MXFP4 || fmt == ExpertFmt::KQUANT; }

// Only an expert with a host copy, in a format the GPU kernels read, may be copied from the arena to the staging buffer.
inline bool nc_cold_streamable(const HostExpertSlice& sl) { return sl.in_host && nc_cold_fmt_ok(sl.fmt); }

inline bool nc_has_streamable(const std::vector<HostExpertSlice>& slices) {
    for (const auto& sl : slices) if (nc_cold_streamable(sl)) return true;
    return false;
}

// STRATA_PCIE_COLD_PREFILL: -1 = unset, automatic; 0 = off; > 0 = on, whatever the PCIe probe or a peer card would say.
inline int nc_cold_prefill_mode(const char* env) { return env ? std::atoi(env) : -1; }

// The smallest chunk that shall stream, 0 = no staging buffers. The automatic choice needs a fast bus (`gbps`, measured at
// load) and no peer card, which computes experts itself.
inline int nc_cold_min_chunk(int mode, bool has_peer, double gbps, int max_chunk, int cpu_threads) {
    if (mode == 0 || max_chunk < NC_COLD_MIN_CHUNK) return 0;
    if (mode > 0) return NC_COLD_MIN_CHUNK;
    if (has_peer) return 0;
    if (gbps >= 36.0) return NC_COLD_MIN_CHUNK;
    return gbps >= 22.0 && max_chunk >= 512 && cpu_threads <= 12 ? 512 : 0;
}

// The staging buffers of one GPU, decided at load.
struct NcColdStage {
    int  slots = 0;                   // experts per staging buffer; 0 = no buffers, nothing streams
    int  min_t = 512;                 // the smallest chunk that streams
    bool forced = false;              // STRATA_PCIE_COLD_PREFILL=1, not the automatic choice

    // `fixed`: the layer's experts never move between host and card (--promote 0, which --deterministic requires). Only the
    // explicit setting streams there: the GPU rounds differently from the CPU, so it is never switched on by itself.
    bool streams(int T, bool fixed, size_t host_arena_bytes) const {
        return slots > 0 && T >= min_t && host_arena_bytes > 0 && (forced || !fixed);
    }

    // For the identity of parked states, which exist only with fixed placement: 0 = cold experts are computed on the CPU.
    uint64_t fixed_identity() const {
        return streams(min_t, true, 1) ? ((uint64_t)min_t << 32) | (uint64_t)slots : 0;
    }
};

// Why this GPU streams nothing, for the start line. nullptr = `streaming_layers` layers do stream.
inline const char* nc_cold_off_reason(int mode, bool tensor_cores, int max_chunk, int cold_layers, int streaming_layers,
                                      const NcColdStage& stage) {
    if (streaming_layers > 0) return nullptr;
    if (mode == 0) return "STRATA_PCIE_COLD_PREFILL=0";
    if (cold_layers == 0) return "no MXFP4 or K-quant expert is in host RAM";
    if (!tensor_cores) return "this GPU has no tensor cores the kernels can use";
    if (max_chunk < NC_COLD_MIN_CHUNK) return "--chunk is below 32 tokens";
    if (stage.slots == 0) return mode > 0 ? "the staging buffers could not be allocated" : "not chosen automatically";
    if (!stage.forced) return "fixed placement streams only with STRATA_PCIE_COLD_PREFILL=1";
    return "these layers start with a Strata S_K expert";
}

// May results computed from streamed copies count? Every call of a batch (the copies and the events that order them) reports
// its error code here, 0 = success. The first error ends the batch before its computation, which would read old weights, and
// stays until the engine is loaded again. A streamed pass is open until confirm(), called once the GPU has finished without
// an error: until then nothing may be answered from it, saved or continued.
class NcColdGuard {
public:
    // -> may the batch go on?
    bool step(int error) {
        open_ = true;
        if (error_ == 0) error_ = error;
        return error_ == 0;
    }
    void confirm() { if (error_ == 0) open_ = false; }

    bool open() const { return open_; }
    bool failed() const { return error_ != 0; }
    bool usable() const { return !open_ && error_ == 0; }
    int error() const { return error_; }

private:
    bool open_ = false;
    int error_ = 0;
};

// Batches whose copies were all accepted, not planned ones.
struct NcColdStreamCount {
    uint64_t experts = 0;             // experts copied to the GPU (one expert counts once per layer and chunk)
    uint64_t lookups = 0;             // token-expert pairs computed from those copies

    void add(int n_experts, int n_lookups) {
        experts += (uint64_t)n_experts;
        lookups += (uint64_t)n_lookups;
    }
};

}  // namespace strata::nemochonk
