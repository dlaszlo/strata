// ink_df2_ctx_rule.h - what the context costs a verify row of the DFlash 2 drafter, host-only (engine/tests/core/ink_df2_ctx_rule_test.cpp).
//
// Every verify row reads the K/V of the 8 global visits over the whole context. When that K/V is in host memory the read crosses the bus, and a row is priced at about 2.2e-5 plain
// steps per context token (RTX 5060 Ti: 32K -> 0.7, 128K -> 1.3 measured); at 0.5 (24,776 tokens) the step is a plain step. With the K/V in VRAM the price is 0; what the read
// costs there is much less and was not measured.
// The shipped rule asks where the drafter's CODEBOOKS are instead of the K/V: host memory on every card below 24 GB. The two agree on a small card that keeps its K/V on the host
// and disagree on a layer split or an elastic pool, whose K/V stays on the cards: there it ends drafting at 24,776 tokens for a K/V that is in VRAM.
// STRATA_INK_DF2_KV_COST=1 asks for the K/V itself, at every step (it can grow into host memory during a conversation). Off by default: what drafting gains or loses at long context
// with the K/V on the card was not measured, so the shipped decisions stay until it is. Drafting is exact: only the speed depends on this rule.
#pragma once

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

namespace ink2 {

inline constexpr bool kDf2KvCostDefault = false;
inline constexpr double kDf2PlainRowCost = 0.5;   // from this price of a verify row on (in plain steps) the step is a plain step

/// STRATA_INK_DF2_KV_COST: "1" on, "0" off, anything else the default.
inline bool df2_kv_cost_on() {
    const char* e = std::getenv("STRATA_INK_DF2_KV_COST");
    if (e && std::strcmp(e, "1") == 0) return true;
    if (e && std::strcmp(e, "0") == 0) return false;
    return kDf2KvCostDefault;
}

/// Where the global K/V that a step at position `pos` reads (positions 0 .. pos-1) is.
enum class Df2KvPlace { Card, Part, Host };

/// `kv` = the runner's per-visit descriptors (InkKvVisitDesc): a global visit holds positions 0 .. dev_cap-1 on its card, the rest in host memory (or on the SSD tier behind it).
/// They follow every growth, host tail and trim, and on a layer split each visit's entry is the one of the card that owns it.
template <class Desc>
Df2KvPlace df2_kv_place(const Desc* kv, int n_visits, int pos) {
    long long read = 0, off_card = 0;
    for (int v = 0; v < n_visits; ++v) {
        if (kv[v].is_swa) continue;
        read += std::max(0, pos);
        off_card += std::max(0, pos - std::max(0, kv[v].dev_cap));
    }
    if (off_card == 0) return Df2KvPlace::Card;
    return off_card == read ? Df2KvPlace::Host : Df2KvPlace::Part;
}

struct Df2CtxIn {
    bool drafter = false;          // DFlash 2 is loaded; without it nothing is priced and nothing is logged
    bool by_kv = false;            // STRATA_INK_DF2_KV_COST=1
    bool host_codebooks = false;   // the drafter's codebooks are in host memory: what the shipped rule asks
    Df2KvPlace kv = Df2KvPlace::Card;
};

/// Price of a verify row whose K/V is read from host memory, in plain steps.
inline double df2_host_row_cost(int pos) { return std::min(3.0, 2.2e-5 * (double)std::max(0, pos - 2048)); }

/// Price of one more verify row at context position `pos`, in plain steps. By the K/V: any part of it off the card has the full host price (that is how it was measured).
inline double df2_ctx_row_cost(const Df2CtxIn& in, int pos) {
    if (!in.drafter) return 0.0;
    const bool host = in.by_kv ? in.kv != Df2KvPlace::Card : in.host_codebooks;
    return host ? df2_host_row_cost(pos) : 0.0;
}
inline bool df2_ctx_plain(const Df2CtxIn& in, int pos) { return df2_ctx_row_cost(in, pos) >= kDf2PlainRowCost; }

/// The rule's log: one line at the first step it makes plain, one at the first step that drafts again after that, or that drafts where the host price would have ended it.
struct Df2CtxLog {
    bool said_off = false, said_on = false;

    std::string line(const Df2CtxIn& in, int pos) {
        if (!in.drafter) return std::string();
        const bool plain = df2_ctx_plain(in, pos);
        if (plain ? said_off : (said_on || !(said_off || df2_host_row_cost(pos) >= kDf2PlainRowCost))) return std::string();
        (plain ? said_off : said_on) = true;
        static const char* const place[] = {"on the card", "partly in host memory", "in host memory"};
        const char* const kv = place[(int)in.kv];
        char b[512];
        if (plain && !in.by_kv && in.kv == Df2KvPlace::Card) {
            std::snprintf(b, sizeof(b), "[InkDFlash2] context %d: drafting off (plain steps): the rule takes the K/V for host memory because the drafter's codebooks are there, but the K/V is %s. "
                          "STRATA_INK_DF2_KV_COST=1 asks for the K/V itself (off by default: speed not measured)", pos, kv);
        } else {
            std::snprintf(b, sizeof(b), "[InkDFlash2] context %d: drafting %s: the K/V is %s, a verify row is priced at %.2f plain steps (%s)", pos, plain ? "off (plain steps)" : "on", kv,
                          df2_ctx_row_cost(in, pos), in.by_kv ? "STRATA_INK_DF2_KV_COST=1" : "by the place of the drafter's codebooks");
        }
        return b;
    }
};

}  // namespace ink2
