// CPU test of nc_cold_stream.hpp, the rules nc_engine.cu uses to stream cold experts over PCIe: when a chunk streams, which
// experts have a host copy (an offset of 0 can be one), the identity of parked states and the counter. No GPU, no model.
#include "nc_cold_stream.hpp"

#include <cstdio>
#include <string>
#include <vector>

using namespace strata::nemochonk;

#define CHECK(c) do { if (!(c)) { std::fprintf(stderr, "FAIL line %d: %s\n", __LINE__, #c); return 1; } } while (0)

namespace {

constexpr size_t EXPERT_BYTES = 100;   // not a multiple of 64: the ranges are rounded up

std::vector<HostExpertSlice> experts(size_t n, ExpertFmt fmt = ExpertFmt::MXFP4) {
    std::vector<HostExpertSlice> s(n);
    for (auto& sl : s) { sl.fmt = fmt; sl.nbytes = EXPERT_BYTES; }
    return s;
}

void split(HostExpertSlice& sl) {
    sl.s1_off = sl.w1_off + 40;
    sl.w2_off = sl.s1_off + 10;
    sl.s2_off = sl.w2_off + 40;
}

constexpr bool PEER = true, ALONE = false;

// load() with STRATA_PCIE_COLD_PREFILL = `env` on a card with a fast bus, when the staging buffers fit.
NcColdStage stage(const char* env, bool has_peer, int max_chunk = 256) {
    const int mode = nc_cold_prefill_mode(env);
    const int min_t = nc_cold_min_chunk(mode, has_peer, 50.0, max_chunk, 6);
    return min_t > 0 ? NcColdStage{32, min_t, mode > 0} : NcColdStage{};
}

int test_selection() {
    const bool fixed = true, moving = false;
    const size_t arena = 4096;
    for (bool peer : {PEER, ALONE}) {
        // fixed placement (daily): only the explicit setting streams
        CHECK(stage("1", peer).streams(256, fixed, arena));
        CHECK(stage("1", peer).streams(NC_COLD_MIN_CHUNK, fixed, arena));
        CHECK(!stage("1", peer).streams(NC_COLD_MIN_CHUNK - 1, fixed, arena));
        CHECK(!stage("0", peer).streams(256, fixed, arena));
        CHECK(!stage(nullptr, peer).streams(256, fixed, arena));
        CHECK(!stage("1", peer).streams(256, fixed, 0));          // every expert is on a card
        CHECK(stage("1", peer, 16).slots == 0);                   // --chunk 16
        // moving placement (--promote > 0), as before
        CHECK(stage("1", peer).streams(256, moving, arena));
        CHECK(!stage("0", peer).streams(256, moving, arena));
        CHECK(stage(nullptr, peer).streams(256, moving, arena) == (peer == ALONE));
    }
    CHECK(!NcColdStage{}.streams(4096, moving, arena));           // the buffers could not be allocated
    // the explicit setting needs no fast bus; the automatic choice does, and longer chunks on a middling one
    CHECK(nc_cold_min_chunk(1, PEER, 0.0, 256, 0) == NC_COLD_MIN_CHUNK);
    CHECK(nc_cold_min_chunk(-1, ALONE, 24.6, 256, 6) == 0);
    CHECK(nc_cold_min_chunk(-1, ALONE, 24.6, 512, 6) == 512);
    CHECK(nc_cold_min_chunk(-1, ALONE, 24.6, 512, 16) == 0);
    CHECK(nc_cold_min_chunk(-1, ALONE, 12.0, 4096, 6) == 0);
    return 0;
}

int test_host_copies() {
    // expert 0 cold, 1 main card, 2 peer card, 3 cold, 4 main card, 5 peer card
    const std::vector<bool> in_vram{false, true, false, false, true, false};
    const std::vector<bool> in_peer{false, false, true, false, false, true};
    const std::vector<int> slot{-1, 0, -1, -1, 1, -1}, peer_slot{-1, -1, 0, -1, -1, 1};

    auto s = experts(6);
    CHECK(nc_layout_host_arena(s, in_vram, in_peer, true, split) == 256);
    CHECK(s[0].w1_off == 0 && nc_cold_streamable(s[0]));          // offset 0 with a host copy
    CHECK(s[1].w1_off == 0 && !nc_cold_streamable(s[1]));         // offset 0 without one: main card
    CHECK(s[2].w1_off == 0 && !nc_cold_streamable(s[2]));         // and the peer card
    CHECK(s[3].w1_off == 128 && nc_cold_streamable(s[3]));
    CHECK(s[3].s1_off == 168 && s[3].w2_off == 178 && s[3].s2_off == 218);
    CHECK(!nc_cold_streamable(s[4]) && !nc_cold_streamable(s[5]));
    CHECK(nc_has_streamable(s));
    CHECK(nc_homeless_expert(s, slot, peer_slot) == -1);
    CHECK(nc_homeless_expert(s, {-1, -1, -1, -1, 1, -1}, peer_slot) == 1);    // a slot table that lost expert 1

    // promotion keeps a host copy of the main card's experts, never of the peer card's
    s = experts(6);
    CHECK(nc_layout_host_arena(s, in_vram, in_peer, false, split) == 512);
    CHECK(s[1].in_host && s[4].in_host && !s[2].in_host && !s[5].in_host);
    CHECK(s[1].w1_off == 128 && s[3].w1_off == 256 && s[4].w1_off == 384);
    CHECK(s[2].w1_off == 0 && !nc_cold_streamable(s[2]));
    for (const auto& sl : s) if (sl.in_host) CHECK(sl.w1_off + sl.nbytes <= 512);   // the whole copy lies in the arena

    // the first cold expert is not always expert 0; a second layout clears what the first one left
    CHECK(nc_layout_host_arena(s, {true, true, true, false, true, true}, std::vector<bool>(6, false), true, split) == 128);
    CHECK(!s[0].in_host && !s[4].in_host && s[4].w1_off == 0 && s[4].s2_off == 0);
    CHECK(s[3].in_host && s[3].w1_off == 0);

    // all on the cards: no arena, nothing to stream
    CHECK(nc_layout_host_arena(s, std::vector<bool>(6, true), std::vector<bool>(6, false), true, split) == 0);
    CHECK(!nc_has_streamable(s));

    // the kernels read MXFP4 and K-quant, not Strata S_K
    for (ExpertFmt f : {ExpertFmt::KQUANT, ExpertFmt::S4_K, ExpertFmt::S2_K}) {
        auto one = experts(1, f);
        nc_layout_host_arena(one, {false}, {false}, true, split);
        CHECK(one[0].in_host && nc_cold_streamable(one[0]) == (f == ExpertFmt::KQUANT));
    }
    return 0;
}

int test_identity() {
    const uint64_t on = stage("1", PEER).fixed_identity();
    CHECK(on != 0);
    CHECK(on == stage("1", PEER).fixed_identity());
    CHECK(stage("0", PEER).fixed_identity() == 0);
    CHECK(stage(nullptr, PEER).fixed_identity() == 0);
    CHECK(stage(nullptr, ALONE).slots > 0 && stage(nullptr, ALONE).fixed_identity() == 0);   // buffers, but nothing streams
    CHECK(NcColdStage{}.fixed_identity() == 0);            // asked for, but without buffers: the CPU's states
    CHECK((NcColdStage{32, 512, true}.fixed_identity() != on));   // chunks of 32 to 511 tokens are computed elsewhere
    return 0;
}

int test_start_line() {
    auto why = [](const char* env, bool tc, int chunk, int cold, int streaming, NcColdStage st) {
        const char* r = nc_cold_off_reason(nc_cold_prefill_mode(env), tc, chunk, cold, streaming, st);
        return std::string(r ? r : "ON");
    };
    const NcColdStage on = stage("1", PEER), chosen = stage(nullptr, ALONE), none{};
    CHECK(why("1", true, 256, 40, 40, on) == "ON");
    CHECK(why("0", true, 256, 40, 0, none).find("=0") != std::string::npos);
    CHECK(why("1", false, 256, 40, 0, none).find("tensor cores") != std::string::npos);
    CHECK(why("1", true, 16, 40, 0, none).find("--chunk") != std::string::npos);
    CHECK(why("1", true, 256, 0, 0, on).find("host RAM") != std::string::npos);
    CHECK(why("1", true, 256, 40, 0, none).find("allocated") != std::string::npos);
    CHECK(why("1", true, 256, 40, 0, on).find("S_K") != std::string::npos);
    CHECK(why(nullptr, true, 256, 40, 0, chosen).find("fixed placement") != std::string::npos);
    CHECK(why(nullptr, true, 256, 40, 0, none) == "not chosen automatically");
    return 0;
}

int test_counter() {
    NcColdStreamCount c;
    CHECK(c.experts == 0 && c.lookups == 0);
    c.add(32, 410);
    c.add(7, 7);
    CHECK(c.experts == 39 && c.lookups == 417);
    return 0;
}

// One pass with one streamed batch, its calls in the engine's order: wait for the buffer, 4 copies, record the copy event, make
// the computation wait for it, compute, record the compute event; then the two waits at the end of the chunk.
struct Pass { bool computed = false, answered = false; };

Pass run_pass(NcColdGuard& g, int failing_call, int error) {
    int call = 0;
    auto cuda = [&]() { return call++ == failing_call ? error : 0; };
    Pass p;
    bool ok = true;
    for (int i = 0; ok && i < 7; ++i) ok = g.step(cuda());
    if (ok) {
        p.computed = true;
        ok = g.step(cuda());
    }
    for (int i = 0; ok && i < 2; ++i) ok = g.step(cuda());
    if (ok) g.confirm();
    p.answered = g.usable();
    return p;
}

int test_errors() {
    NcColdGuard good;
    CHECK(good.usable() && !good.open());                  // nothing streamed: no wait, no refusal
    for (int pass = 0; pass < 2; ++pass) {
        const Pass p = run_pass(good, -1, 0);
        CHECK(p.computed && p.answered && good.usable());
    }
    for (int call = 0; call < 10; ++call) {
        NcColdGuard g;
        const Pass p = run_pass(g, call, 999);
        CHECK(p.computed == (call >= 7));                  // copy or ordering event failed: no computation from old weights
        CHECK(!p.answered && g.failed() && g.error() == 999);
        CHECK(!run_pass(g, -1, 0).computed && !g.usable());       // a later pass does not clear it
        g.confirm();
        CHECK(!g.usable() && g.error() == 999);
    }
    // a pass that ended early for another reason: not confirmed, so not usable either
    NcColdGuard left;
    CHECK(left.step(0) && !left.usable() && !left.failed());
    return 0;
}

}  // namespace

int main() {
    if (test_selection() || test_host_copies() || test_identity() || test_start_line() || test_counter() || test_errors()) return 1;
    std::puts("nc_cold_stream: OK");
    return 0;
}
