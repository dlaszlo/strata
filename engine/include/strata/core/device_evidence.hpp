// include/strata/core/device_evidence.hpp - which physical cards an engine runs on, in the keys a measured run checks.
//
// A measured run (the server sets STRATA_MANIFEST, server_parts/measurement.py) must show at READY which cards the
// engine uses.  The main engine writes device_pci_<n> / device_stage_<n> into its startup manifest
// (program/generate.cpp).  An engine without that manifest (strata-inkling, the qwen35moe engine) prints the same keys
// in INFO lines before READY; the server merges INFO and manifest keys into one record (measurement.verify_runtime ->
// buildcheck.runtime_devices).  <n> is the engine's own CUDA ordinal, after CUDA_VISIBLE_DEVICES; the PCI bus id is
// what the CUDA runtime reports for that ordinal ("0000:01:00.0"), which the harness maps to the physical card.
//
//   device_pci_<n>=<bus id>     every visible card, an unused one too, as the main engine does
//   device_stage_<n>=<s>        a card the engine gave work: 0 the primary (the first layers, the trunk), 1.. the later
//                               layer stages or an expert tier on another card
//   device_layers_<n>=<a>-<b>   the layers that card runs, inclusive (absent for a card that runs experts only)
//   device_experts_<n>=<k>      the routed experts the card computes from at READY; 0 for a card that was asked for and
//                               got none, or whose share could not start, so a card with no work reads as zero
//
// Nothing is printed unless STRATA_MANIFEST is set (measurement off: the protocol is unchanged).  Header-only and
// without CUDA: the engines fill a Report from the runtime (the bus ids) and from their placement fields (place_inkling,
// place_q36 below decide which card counts); tests/core/device_evidence_test.cpp pins the text and every branch of both.
#pragma once

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

namespace strata::core::device_evidence {

struct Card {
    int ordinal = -1;          ///< the engine's CUDA ordinal
    std::string pci;           ///< the runtime's PCI bus id; empty: not known (not printed)
    int stage = -1;            ///< < 0: the engine gave this card no work
    int layer_first = -1;      ///< < 0: no layers on this card
    int layer_last = -1;
    long long experts = -1;    ///< < 0: not reported
};

struct Report {
    std::vector<Card> cards;
    int cuda_compile_version = 0;   ///< CUDART_VERSION of the build; 0: not printed
    int cuda_runtime_version = 0;   ///< cudaRuntimeGetVersion; 0: not printed
};

/// A measured run: the server named a manifest file (the same test the main engine's manifest makes).
inline bool measuring() {
    const char* v = std::getenv("STRATA_MANIFEST");
    return v != nullptr && v[0] != '\0';
}

/// The entry for `ordinal`, added when it is not there yet.
inline Card& card(Report& r, int ordinal) {
    for (Card& c : r.cards)
        if (c.ordinal == ordinal) return c;
    r.cards.push_back(Card{});
    r.cards.back().ordinal = ordinal;
    return r.cards.back();
}

/// A bus id goes into a key=value token as it is only when it is one (hex digits, ':' and '.'); anything else is dropped.
inline bool plain_bus_id(const std::string& s) {
    if (s.empty() || s.size() > 31) return false;
    return std::all_of(s.begin(), s.end(), [](unsigned char c) { return std::isxdigit(c) || c == ':' || c == '.'; });
}

/// Every visible card's bus id.  count(): how many ordinals the runtime shows (< 0: it could not say); pci(ordinal,
/// buffer, size): true when the runtime wrote that card's bus id into buffer.
template <class Count, class Pci>
void add_visible(Report& r, Count count, Pci pci) {
    const int n = count();
    for (int d = 0; d < n; ++d) {
        char bdf[32] = {};
        if (pci(d, bdf, (int) sizeof bdf) && plain_bus_id(bdf)) card(r, d).pci = bdf;
    }
}

/// A card that was asked for but given no work: experts 0, so a check that wants experts on every selected card sees it.
inline void asked_for(Report& r, int ordinal) {
    Card& c = card(r, ordinal);
    if (c.stage < 0) c.experts = 0;
}

/// The INFO lines, one per card in ordinal order (a card with nothing known prints none), then the CUDA versions.
inline std::string info_lines(const Report& r) {
    std::vector<Card> cards = r.cards;
    std::sort(cards.begin(), cards.end(), [](const Card& a, const Card& b) { return a.ordinal < b.ordinal; });
    std::string out;
    char b[96];
    for (const Card& c : cards) {
        if (c.ordinal < 0) continue;
        std::string line;
        if (plain_bus_id(c.pci)) line += " device_pci_" + std::to_string(c.ordinal) + "=" + c.pci;
        if (c.stage >= 0) line += " device_stage_" + std::to_string(c.ordinal) + "=" + std::to_string(c.stage);
        if (c.layer_first >= 0 && c.layer_last >= c.layer_first) {
            std::snprintf(b, sizeof b, " device_layers_%d=%d-%d", c.ordinal, c.layer_first, c.layer_last);
            line += b;
        }
        if (c.experts >= 0) line += " device_experts_" + std::to_string(c.ordinal) + "=" + std::to_string(c.experts);
        if (!line.empty()) out += "INFO" + line + "\n";
    }
    if (r.cuda_compile_version > 0) {
        out += "INFO cuda_compile_version=" + std::to_string(r.cuda_compile_version);
        if (r.cuda_runtime_version > 0) out += " cuda_runtime_version=" + std::to_string(r.cuda_runtime_version);
        out += "\n";
    }
    return out;
}

// ---- the placement decisions of the two engines, on plain fields (the engines copy them from their load state at READY)

/// strata-inkling's CUDA load (cuda/ink_runner.cuh InkCudaModel), the fields that say which card does what.
struct InklingPlacement {
    bool layer_split = false;            ///< ls_active: the layers are split over the stages below
    std::vector<int> stage_gpu;          ///< per stage (n_stages of them): its CUDA ordinal
    std::vector<int> stage_l0, stage_l1; ///< per stage: its layers, [l0, l1)
    std::vector<long long> stage_experts;   ///< per stage: the routed experts in that card's VRAM (stage_n_experts; the elastic pool
                                            ///< that moves experts off a card later is a one-card mode, never armed in a split)
    int primary_gpu = 0;                 ///< one card (or the EP2 pair's first): the card of every layer
    int n_layers = 0;                    ///< the physical layers (man.c.n_phys)
    long long vram_experts = 0;          ///< one card: the routed experts in its VRAM at READY (n_vram_experts)
    bool ep2 = false;                    ///< ep2_active: a second card holds part of every layer's experts
    int peer_gpu = -1;                   ///< that card (set to the second --gpus entry even when EP2 is off: read only with ep2)
    long long peer_experts = 0;          ///< its routed experts (n_peer_experts)
    std::vector<int> requested;          ///< the --gpus ordinals init() was given, primary first
};

/// The cards of an Inkling load.  A layer split: each stage's card with its stage, layers and VRAM experts (the host
/// experts of a hybrid stage 0 run on the CPU and are not counted: a stage 0 with none in VRAM reads 0).  Otherwise the
/// primary card runs every layer, and the EP2 peer (only while EP2 is on) is stage 1 with its experts and no layers.  Any
/// card of --gpus the plan left out (the split planner drops a card with no room for a layer) reads 0 experts.
inline void place_inkling(Report& r, const InklingPlacement& p) {
    if (p.layer_split) {
        const size_t n = std::min({p.stage_gpu.size(), p.stage_l0.size(), p.stage_l1.size(), p.stage_experts.size()});
        for (size_t s = 0; s < n; ++s) {
            Card& c = card(r, p.stage_gpu[s]);
            c.stage = (int) s;
            c.layer_first = p.stage_l0[s];
            c.layer_last = p.stage_l1[s] - 1;
            c.experts = p.stage_experts[s];
        }
    } else {
        Card& c = card(r, p.primary_gpu);
        c.stage = 0;
        c.layer_first = 0;
        c.layer_last = p.n_layers - 1;
        c.experts = p.vram_experts;
        if (p.ep2 && p.peer_gpu >= 0) {
            Card& q = card(r, p.peer_gpu);
            q.stage = 1;
            q.experts = p.peer_experts;
        }
    }
    for (int g : p.requested) asked_for(r, g);
}

/// The qwen35moe engine's placement (qwen35/q36_engine.cu Engine), the fields that say which card does what.
struct Q36Placement {
    int primary = 0;               ///< the current device: the trunk, every main layer and the VRAM expert slots
    int n_layers = 0;              ///< the main layers (the MTP block is not counted)
    long long vram_slots = 0;      ///< the main layers' routed experts in VRAM (ExpertInfo::slots)
    int peer_flag = -1;            ///< --peer-device (< 1: off)
    int peer_device = -1;          ///< PeerTier::device: the tier's card once it opened (< 0: not open)
    bool peer_compute = false;     ///< PeerTier::comp != nullptr: its compute buffers fitted
    long long peer_resident = 0;   ///< PeerTier::resident: the (layer, expert) pairs it holds
    bool main_hybrid = false;      ///< Engine::main_hybrid: some main layer is hybrid, the only kind of layer whose batch reaches the tier
};

/// Does the --peer-device card compute anything?  Only an open tier whose compute buffers fitted, that holds experts, in a
/// placement with a hybrid main layer: the tier serves only a hybrid main layer's decode batch (peer_share), so a tier
/// beside whole main layers (only the MTP block hybrid) or one with no buffers holds experts and computes none.
inline bool q36_peer_works(const Q36Placement& p) {
    return p.peer_flag >= 1 && p.peer_device >= 0 && p.peer_compute && p.peer_resident > 0 && p.main_hybrid;
}

/// The cards of a qwen35moe load: the primary with every main layer and its VRAM slots; the --peer-device card as stage 1
/// with its resident experts when it computes, otherwise as an asked-for card with 0 experts.
inline void place_q36(Report& r, const Q36Placement& p) {
    Card& c = card(r, p.primary);
    c.stage = 0;
    c.layer_first = 0;
    c.layer_last = p.n_layers - 1;
    c.experts = p.vram_slots;
    if (p.peer_flag < 1) return;
    if (q36_peer_works(p)) {
        Card& q = card(r, p.peer_device);
        q.stage = 1;
        q.experts = p.peer_resident;
    } else {
        asked_for(r, p.peer_flag);
    }
}

}  // namespace strata::core::device_evidence
