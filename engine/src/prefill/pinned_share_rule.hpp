// The page-locked share of the experts a prompt streams from host memory, and the two decisions it feeds: the depth of the
// prompt path's copy ring (prefill.cpp ring_slots) and the part of the expert cache --prefill auto may lend (generate.cpp).
// Header-only and without CUDA, so pinned_share_rule_test runs the code the engine runs.
#pragma once

#include <cstdint>

namespace strata::prefill::pinned_rule {

/// From this share on the copies are DMA from page-locked RAM; below it the host copies are the limit.
constexpr double kDirectShare = 0.9;
constexpr bool direct(double share) { return share >= kDirectShare; }

/// The bytes a prompt streams from host memory, and how many of them are page-locked.
struct StreamedBytes {
    uint64_t streamed = 0, locked = 0;
    int64_t experts = 0;

    /// `slot`: the expert's slot on the card that reads the prompt (negative: none, also when only a second card holds it).
    /// `first_lent`: the first cache slot the prompt path borrows (negative: none).  A borrowed slot holds the prompt path's
    /// buffers, so its expert is streamed although the table still names the slot.
    constexpr void add(int32_t slot, int64_t first_lent, uint64_t bytes, bool is_locked) {
        const bool on_card = slot >= 0 && (first_lent < 0 || slot < first_lent);
        if (on_card) return;
        ++experts;
        streamed += bytes;
        if (is_locked) locked += bytes;
    }
    /// 1 when nothing is streamed: no host copy limits the ring.
    constexpr double share() const { return streamed > 0 ? (double) locked / (double) streamed : 1.0; }
};

/// The share the loan is planned with, before the RAM copy of --resident-experts exists.  `over_all`: over every expert, the
/// default.  `corrected` (STRATA_PREFILL_STREAMED_SHARE=1) takes the streamed experts' share; `copy_locks_all`: the RAM copy
/// is still to be built and is asked to page-lock every one of them, so nothing is locked yet and the plan counts on it.
constexpr double planned(bool corrected, double over_all, double over_streamed, bool copy_locks_all) {
    if (!corrected) return over_all;
    return copy_locks_all ? 1.0 : over_streamed;
}

/// ...and once the RAM is locked: only ever lowered.  The RAM copy keeps the experts of the loan as planned, and a deeper ring
/// afterwards would borrow slots whose experts it does not hold (read from the model file on every chunk, #669).
constexpr double settled(double plan, double measured) { return measured < plan ? measured : plan; }

/// The ring the share asks for: 1024 slots fused / 384 not, 96 when a large share goes through host copies.
constexpr int ring_wanted(double share, bool fused_deep) { return direct(share) ? (fused_deep ? 1024 : 384) : 96; }

/// The largest ring: 512 slots; 1024 with the Q2_0 pack's fused experts (a native pack's fused layers were measured at 512).
constexpr int ring_cap(bool fused_deep, bool native_pack) { return fused_deep && !native_pack ? 1024 : 512; }

constexpr int ring_clamped(int asked, int cap) { return asked < 16 ? 16 : asked > cap ? cap : asked; }

/// The most of the expert cache --prefill auto lends, in percent.
constexpr int64_t lend_pct(double share) { return direct(share) ? 90 : 85; }

}  // namespace strata::prefill::pinned_rule
