// The context price of a DFlash 2 verify row (engine/src/inkling2/ink_df2_ctx_rule.h) without a GPU: where the K/V is, the switch, the one-time log lines.
#include "ink_df2_ctx_rule.h"

#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#ifdef _WIN32
#define SETENV(k, v) _putenv_s(k, v)
#define UNSETENV(k) _putenv_s(k, "")
#else
#define SETENV(k, v) setenv(k, v, 1)
#define UNSETENV(k) unsetenv(k)
#endif

using namespace ink2;

static int g_bad = 0;
static void chk(bool ok, const std::string& what) {
    if (!ok) { std::fprintf(stderr, "FAIL: %s\n", what.c_str()); ++g_bad; }
}

// the fields of InkKvVisitDesc (cuda/ink_attn.cuh) the rule reads, and the one it must not trust alone
struct Desc { int dev_cap; int host_cap; bool is_swa; };

// 48 visits, 8 of them global; the last global visit is the one on the second card of a split
struct Kv {
    std::vector<Desc> d;
    explicit Kv(int dev, int host, int dev_last = -1, int host_last = 0) {
        for (int v = 0; v < 48; ++v) d.push_back(v % 6 == 5 ? Desc{dev, host, false} : Desc{1536, 0, true});
        if (dev_last >= 0) d[47] = Desc{dev_last, host_last, false};
    }
    Df2KvPlace at(int pos) const { return df2_kv_place(d.data(), (int)d.size(), pos); }
};

static Df2CtxIn in(bool by_kv, bool codebooks, Df2KvPlace p) { return {true, by_kv, codebooks, p}; }

// the rule as it shipped (ink_dspark.cuh before the switch), for the sweep
static double shipped_cost(bool df2, bool host_codebooks, int apos) {
    return (df2 && host_codebooks) ? std::min(3.0, 2.2e-5 * (double)std::max(0, apos - 2048)) : 0.0;
}

int main() {
    // the switch: only "1" turns it on
    UNSETENV("STRATA_INK_DF2_KV_COST");
    chk(!df2_kv_cost_on(), "no setting: off");
    SETENV("STRATA_INK_DF2_KV_COST", "1");
    chk(df2_kv_cost_on(), "1: on");
    SETENV("STRATA_INK_DF2_KV_COST", "0");
    chk(!df2_kv_cost_on(), "0: off");
    SETENV("STRATA_INK_DF2_KV_COST", "yes");
    chk(!df2_kv_cost_on(), "anything else: the default, off");
    UNSETENV("STRATA_INK_DF2_KV_COST");

    // where the K/V is
    const Kv card(262144, 0);
    const Kv split(65536, 0, 262144);           // STRATA_INK_LS_KV_GROW=1: the first card has grown to 65,536, the second holds the whole context
    const Kv tail(24576, 237568);               // --kv-offload auto on a small card: a device part and a host tail
    const Kv host(0, 262144);                   // --kv-offload on
    const Kv split_tail(131072, 131072, 262144);   // the first card's K/V has gone on into host memory, the second card's has not
    chk(card.at(0) == Df2KvPlace::Card && card.at(262144) == Df2KvPlace::Card, "whole K/V on the card");
    chk(split.at(65536) == Df2KvPlace::Card, "split: both cards hold what the step reads, whatever their capacities");
    chk(tail.at(24576) == Df2KvPlace::Card, "a host tail that is not read yet is not a cost");
    chk(tail.at(24577) == Df2KvPlace::Part && tail.at(200000) == Df2KvPlace::Part, "past the device part: partly in host memory");
    chk(host.at(1) == Df2KvPlace::Host && host.at(100000) == Df2KvPlace::Host, "--kv-offload on: all of it in host memory");
    chk(split_tail.at(131072) == Df2KvPlace::Card && split_tail.at(131073) == Df2KvPlace::Part, "split: one card's tail counts");
    const Kv second_tail(262144, 0, 8192, 253952);
    chk(second_tail.at(8193) == Df2KvPlace::Part, "split: the second card's tail counts too");
    Kv rings(262144, 0);
    for (auto& x : rings.d) if (x.is_swa) x.dev_cap = 0;
    chk(rings.at(100000) == Df2KvPlace::Card, "the sliding-window rings are not part of the price: they do not grow with the context");

    // switch off: exactly the shipped decisions, wherever the K/V is
    for (int pos = -1; pos <= 262144; ++pos) {
        for (const bool cb : {false, true}) {
            for (const Df2KvPlace p : {Df2KvPlace::Card, Df2KvPlace::Part, Df2KvPlace::Host}) {
                const double want = shipped_cost(true, cb, pos);
                if (df2_ctx_row_cost(in(false, cb, p), pos) != want || df2_ctx_plain(in(false, cb, p), pos) != (want >= 0.5)) {
                    chk(false, "switch off differs from the shipped rule at " + std::to_string(pos));
                    pos = 262144;
                }
            }
        }
    }
    chk(!df2_ctx_plain(in(false, true, Df2KvPlace::Card), 24775) && df2_ctx_plain(in(false, true, Df2KvPlace::Card), 24776), "the shipped cut-off: 24,776 tokens");

    // the defect: codebooks in host memory, K/V on the card. The switch asks for the K/V
    for (const int pos : {2049, 10000, 24776, 60000, 131072, 262143}) {
        const std::string at = " at " + std::to_string(pos);
        chk(df2_ctx_row_cost(in(true, true, card.at(pos)), pos) == 0.0, "switch on, K/V on the card, host codebooks: no price" + at);
        chk(df2_ctx_row_cost(in(true, false, host.at(pos)), pos) == shipped_cost(true, true, pos), "switch on, K/V in host memory, codebooks on the card: the host price" + at);
        chk(df2_ctx_row_cost(in(true, true, host.at(pos)), pos) == shipped_cost(true, true, pos), "switch on, both in host memory: as shipped" + at);
        if (pos > 24576) chk(df2_ctx_row_cost(in(true, true, tail.at(pos)), pos) == shipped_cost(true, true, pos), "switch on, K/V partly in host memory: as shipped" + at);
    }

    // the K/V moves during a conversation: it grows on the card, goes on into host memory, and a new conversation is short again
    {
        Kv kv(8192, 0, 262144);
        auto plain = [&](int pos) { return df2_ctx_plain(in(true, true, kv.at(pos)), pos); };
        chk(!plain(8000), "grown to 8,192: drafting");
        for (auto& x : kv.d) if (!x.is_swa && x.dev_cap < 65536) x.dev_cap = 65536;
        chk(!plain(60000), "grown to 65,536 on the card: still drafting at 60,000");
        for (auto& x : kv.d) if (!x.is_swa && x.dev_cap == 65536) x.host_cap = 262144 - 65536;
        chk(!plain(65536), "the host tail exists, nothing of it is read yet");
        chk(plain(65537), "the first position in host memory: plain steps");
        chk(!plain(3000), "the next conversation is short and on the card: drafting again");
    }

    // no drafter (Tess, --draft off): no price, no plain step, no line
    for (const int pos : {100, 24776, 262143}) {
        for (const bool by_kv : {false, true}) {
            const Df2CtxIn none{false, by_kv, true, Df2KvPlace::Host};
            Df2CtxLog lg;
            chk(df2_ctx_row_cost(none, pos) == 0.0 && !df2_ctx_plain(none, pos) && lg.line(none, pos).empty(), "no drafter: the rule does nothing");
        }
    }

    // the log: one line when drafting first goes off, one when it first comes back
    auto has = [](const std::string& s, const char* t) { return s.find(t) != std::string::npos; };
    {
        Df2CtxLog lg;
        chk(lg.line(in(false, true, Df2KvPlace::Card), 24775).empty(), "shipped rule, below the cut-off: silent");
        const std::string off = lg.line(in(false, true, Df2KvPlace::Card), 24776);
        chk(has(off, "context 24776: drafting off") && has(off, "the K/V is on the card") && has(off, "STRATA_INK_DF2_KV_COST=1"), "shipped rule on a K/V in VRAM: says so and names the switch: " + off);
        chk(lg.line(in(false, true, Df2KvPlace::Card), 24777).empty(), "off: said once");
        const std::string on = lg.line(in(false, true, Df2KvPlace::Card), 500);
        chk(has(on, "context 500: drafting on") && has(on, "on the card"), "drafting again in the next conversation: " + on);
        chk(lg.line(in(false, true, Df2KvPlace::Card), 30000).empty() && lg.line(in(false, true, Df2KvPlace::Card), 500).empty(), "each side once");
    }
    {
        Df2CtxLog lg;
        chk(lg.line(in(true, true, Df2KvPlace::Card), 20000).empty(), "switch on, below the old cut-off: silent");
        const std::string on = lg.line(in(true, true, Df2KvPlace::Card), 24776);
        chk(has(on, "context 24776: drafting on") && has(on, "on the card") && has(on, "0.00 plain steps"), "switch on: drafting goes on past the old cut-off: " + on);
        const std::string off = lg.line(in(true, true, Df2KvPlace::Part), 70000);
        chk(has(off, "context 70000: drafting off") && has(off, "partly in host memory"), "then the K/V reaches host memory: " + off);
        Df2CtxLog h;
        chk(has(h.line(in(true, false, Df2KvPlace::Host), 30000), "the K/V is in host memory"), "K/V in host memory");
    }

    std::printf(g_bad ? "ink_df2_ctx_rule_test: %d FAILED\n" : "ink_df2_ctx_rule_test: OK\n", g_bad);
    return g_bad ? 1 : 0;
}
