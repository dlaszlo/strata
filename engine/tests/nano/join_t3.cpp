// nano-join-t3: T3 of plan R4 (4.8) on whole tokens, for step 7: the placement of the experts, its changes during the
// run (promotion) and the history slots lent to experts must never change a byte. The same token IDs (a recording's
// tokens.txt, teacher forcing) run through the joined token in the block-sum arithmetic (join::kBlockSum) once per
// arm, each pass from the same start (an empty state, or a checkpoint at --from written by this executable), and
// every arm's per-row digests must equal the first arm's:
//
//   for each of the 40 blocks: the output streams; recurrent blocks the convolution history and the state (whole);
//   attention blocks the normalised read, the attention output and the new K, V and index-key rows; routed blocks
//   the routed input, the latent, picks, weights, tie flag, every rank's unweighted result (from the device that
//   computed it) and their weighted sum; then all 262,144 logits.
//
// A difference names the first row, block and stage. Each arm reports where its ranks were computed (host, card 0,
// card 1, half) and the pools' counters, so an arm that silently ran everything on the host shows as such: an arm
// that names cards but computed no rank there fails.
//
// Arms (--arms, comma separated; the first is the reference):
//   host[-fused]     every expert on the host (promotion and lending off)
//   profile[-fused]  the placement the session started with (--profile), with --promote0/1 and --lend as given
//   mixed[-fused]    a fixed placement from --seed over every slot of both cards: expert numbers 0, 255, 256, 511 in
//                    some blocks, the first and the last slot of each pool; promotion off, lending as given
//   half             mixed plus half-resident experts in the half pools (control schedule only)
//   promote[-fused]  every expert on the host at the start, promotion with --promote0/1 (default 8 and 4)
//   lend[-fused]     only the profile's residents of history slots lent to experts (--lend, --profile); must
//                    compute ranks in lent slots
//
//   nano-join-t3 --model GGUF --rows DIR --to B [--from A --state FILE] [--capacity 4096] [--arms LIST]
//                [--slots0 N] [--slots1 N --device1 1] [--half0 N] [--half1 N] [--profile FILE]
//                [--promote0 N] [--promote1 N] [--lend] [--lend-margin M] [--seed S] [--save-profile FILE]
//                [--out-rows1 N] [--digests FILE] [--minutes 8] [--wait-minutes 120] [--cache-gib 16]
//                [--trunk form1|noskip|seqnorm|unroll2|unroll8] [--check-slots]
//
// --check-slots: the slot coverage the placement arms claim. A host arm must run before any mixed arm; it counts how
// often each (block, expert) pair is picked. The mixed arms' placement then puts the most picked pairs into the first
// and the last slot of each card's pool (slot 0 and slots-1, homes swapped with their former occupants), and every
// arm counts the ranks computed from those slots. A mixed arm must compute ranks from the first and the last slot of
// each card with slots; a promote arm must show promotions, evictions (a slot reused), uploads and ranks on the cards.
// Lines: "T3 check-slots: card C slot S <- routed R expert E (N rows of the host pass)" for each forced slot, per arm
// "  slots: card 0 first N last N, card 1 first N last N" and, for promote arms, "  promote: promotions N evictions N
// uploads N card ranks N"; the final line ends in ", slots checked".
//
// --trunk V: every arm runs the trunk in another of its kernel forms (T1's trunk forms on whole tokens): form1 the
// warp form (one lane per position mod 32; control schedule only: the fused schedule's trunk is form 0, so a fused
// arm is refused), noskip the down products without zero skipping, seqnorm every norm's sum redone in the oracle's
// order, unroll2 / unroll8 two or eight loads in flight (the fused boundary kernel too). All forms give the same
// bytes, so the reference is the default trunk's: --trunk needs an existing --digests file (written by a run without
// --trunk over the same rows and tokens) and compares every arm with it. What ran is reported, not assumed: a line
// "T3 config: trunk V form=.. unroll=.. zero_skip=.. force_seq_norm=.. ..." read back from the session's card executor
// (a mismatch with the request fails), and per arm the schedule its last step ran and the trunk's redo counters
// (seqnorm must redo norms; noskip must redo no down product). A --from run with --trunk needs a --state of its own:
// the checkpoint's identity names the trunk form.
//
// --spec-rows N (default 2): on each arm's first N rows every rank's result, from whichever device computed it, is
// also compared with the scalar specification of the expert arithmetic (experts.hpp expert_ref, which step 5's T1
// showed equal to the reference library's block-sum answer on the oracle recordings), from the session's own latent
// and the expert's bytes read from the file: a check of every placement against the oracle's arithmetic that does not
// lean on the reference arm.
// --out-rows1 N: the last N rows of the output matrix on card 1 (--device1; plan item 8; default 0, all on card 0).
// --digests FILE: if FILE exists, it is the reference (every arm, the first included, is compared with it; written by
// an earlier run over the same tokens and rows, e.g. without the output split); otherwise the first arm's digests
// are written to it.
//
// --from A with --state FILE: the passes start from a checkpoint at A (the indexed attention path past 2,048 rows);
// if FILE does not exist the run writes it first (host arm, fused, rows 0..A-1) and exits 75 (the next segment uses
// it). Locks: nano-model.lock then gpu.lock (the pair), held at most --minutes from the acquisition.
// Exit 0: every arm equal to the reference on every row; 1: a difference or an arm that missed its cards;
// 3: a reference written, nothing compared;
// 2: usage or run error; 75: the start checkpoint was written; 76: the locks were not obtained; 77: the watchdog.
#include "expert_plain_ref.hpp"
#include "join.hpp"
#include "join_parts.hpp"
#include "locks.hpp"
#include "memory.hpp"

#include <algorithm>
#include <chrono>
#include <cinttypes>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <random>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

using namespace strata::nano;

namespace {

[[noreturn]] void usage(const std::string& why) {
    std::fprintf(stderr, "nano-join-t3: %s\n", why.c_str());
    std::exit(2);
}

std::vector<int> read_tokens(const std::string& path) {
    std::ifstream in(path);
    if (!in) usage("cannot read " + path);
    std::vector<int> t;
    long long v;
    while (in >> v) {
        if (v < 0 || v >= Dims::vocab) usage("token outside the vocabulary in " + path);
        t.push_back(int(v));
    }
    return t;
}

uint64_t digest(const void* p, size_t n, uint64_t h = 0x9e3779b97f4a7c15ull) {
    const auto* b = static_cast<const uint8_t*>(p);
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        uint64_t w;
        std::memcpy(&w, b + i, 8);
        h = (h ^ w) * 0x100000001b3ull;
        h ^= h >> 29;
    }
    for (; i < n; ++i) h = (h ^ b[i]) * 0x100000001b3ull;
    return h ^ n;
}

enum Stage { kStreams, kConv, kState, kXatt, kAtt, kAttY, kRowK, kRowV, kRowIK, kXmoe, kLatent, kPicks, kWeights, kTie, kOut,
             kSum, kStages };
const char* const kName[kStages] = {"streams", "conv", "state", "attn_norm", "kqv_out", "attn_out", "k_row", "v_row", "ik_row",
                                    "x_moe", "latent", "picks", "weights", "tie", "expert_out", "moe_sum"};
constexpr int kSlots = kStages * Dims::blocks + 1;   // + logits

struct Arm {
    std::string name;
    std::string kind;   // host, profile, mixed, half, promote
    bool fused = false;
};

// A fixed placement over every slot of both pools (and the half pools for `half`): blocks and experts drawn from
// `seed`, with expert numbers 0, 255, 256 and 511 in the first blocks and the first and last slot of each pool used.
xp::Placement crafted(int routed, int full0, int full1, int half0, int half1, bool halves, uint32_t seed) {
    xp::Placement pl(routed);
    std::mt19937 rng(seed);
    std::vector<int> keys(size_t(routed) * xp::kExperts);
    for (size_t i = 0; i < keys.size(); ++i) keys[i] = int(i);
    std::shuffle(keys.begin(), keys.end(), rng);
    const int edge[] = {0, 255, 256, 511};
    std::vector<int> order;
    for (int b = 0; b < 4 && b < routed; ++b)
        for (int e : edge) order.push_back(b * xp::kExperts + e);
    for (int k : keys)
        if (std::find(order.begin(), order.end(), k) == order.end()) order.push_back(k);
    size_t next = 0;
    auto put = [&](xp::Place place, int n, int card) {
        for (int s = 0; s < n && next < order.size(); ++s, ++next) {
            const int k = order[next];
            pl.set(k / xp::kExperts, k % xp::kExperts, xp::make_home(place, s, place == xp::Place::Half ? card : 0));
        }
    };
    put(xp::Place::Card0, full0, 0);
    put(xp::Place::Card1, full1, 1);
    if (halves) {
        put(xp::Place::Half, half0, 0);
        put(xp::Place::Half, half1, 1);
    }
    return pl;
}

// --check-slots: the most picked (block, expert) pairs of the host pass into slot 0 and the last slot of each card's
// pool; each one's former home goes to the slot's former occupant (a swap: every slot keeps one owner).
void force_edge_slots(xp::Placement& pl, int routed, const std::vector<uint32_t>& picks, int slots0, int slots1) {
    std::vector<int> keys;
    for (size_t i = 0; i < picks.size(); ++i)
        if (picks[i]) keys.push_back(int(i));
    std::stable_sort(keys.begin(), keys.end(), [&](int a, int b) { return picks[size_t(a)] > picks[size_t(b)]; });
    std::vector<std::pair<xp::Place, int>> targets;
    for (int c = 0; c < 2; ++c) {
        const int n = c == 0 ? slots0 : slots1;
        if (n <= 0) continue;
        targets.emplace_back(c == 0 ? xp::Place::Card0 : xp::Place::Card1, 0);
        if (n > 1) targets.emplace_back(c == 0 ? xp::Place::Card0 : xp::Place::Card1, n - 1);
    }
    if (keys.size() < targets.size()) usage("--check-slots: the host pass picked fewer pairs than there are edge slots");
    size_t next = 0;
    for (const auto& [place, slot] : targets) {
        const int k = keys[next++];
        const xp::Home want = xp::make_home(place, slot), had = pl.at(k / xp::kExperts, k % xp::kExperts);
        for (int r = 0; r < routed; ++r)   // the slot's former occupant takes the key's former home
            for (int e = 0; e < xp::kExperts; ++e)
                if (pl.at(r, e) == want) pl.set(r, e, had);
        pl.set(k / xp::kExperts, k % xp::kExperts, want);
        std::printf("T3 check-slots: card %d slot %d <- routed %d expert %d (%u rows of the host pass)\n",
                    place == xp::Place::Card0 ? 0 : 1, slot, k / xp::kExperts, k % xp::kExperts, picks[size_t(k)]);
    }
}

}  // namespace

int main(int argc, char** argv) {
    std::string model_path, dir, state, arms_s = "host,mixed", save_prof;
    int from = 0, to = -1, capacity = 4096, seed = 7;
    double minutes = 8.0, wait_minutes = 120.0, cache_gib = 16.0;
    join::PoolOptions po;
    int promote0 = -1, promote1 = -1, out_rows1 = 0, spec_rows = 2;
    std::string digests, trunk_s;
    bool check_slots = false, plain_card = false;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&]() -> std::string { if (i + 1 >= argc) usage("missing value after " + a); return argv[++i]; };
        if (a == "--model") model_path = next();
        else if (a == "--rows") dir = next();
        else if (a == "--from") from = std::stoi(next());
        else if (a == "--to") to = std::stoi(next());
        else if (a == "--state") state = next();
        else if (a == "--capacity") capacity = std::stoi(next());
        else if (a == "--arms") arms_s = next();
        else if (a == "--slots0") po.slots0 = std::stoi(next());
        else if (a == "--slots1") po.slots1 = std::stoi(next());
        else if (a == "--half0") po.half0 = std::stoi(next());
        else if (a == "--half1") po.half1 = std::stoi(next());
        else if (a == "--device1") po.device1 = std::stoi(next());
        else if (a == "--profile") po.profile = next();
        else if (a == "--promote0") promote0 = std::stoi(next());
        else if (a == "--promote1") promote1 = std::stoi(next());
        else if (a == "--lend") po.lend = true;
        else if (a == "--lend-margin") po.lend_margin = std::stoi(next());
        else if (a == "--seed") seed = std::stoi(next());
        else if (a == "--out-rows1") out_rows1 = std::stoi(next());
        else if (a == "--spec-rows") spec_rows = std::stoi(next());
        else if (a == "--digests") digests = next();
        else if (a == "--trunk") trunk_s = next();
        else if (a == "--plain-card") plain_card = true;
        else if (a == "--check-slots") check_slots = true;
        else if (a == "--save-profile") save_prof = next();
        else if (a == "--minutes") minutes = std::stod(next());
        else if (a == "--wait-minutes") wait_minutes = std::stod(next());
        else if (a == "--cache-gib") cache_gib = std::stod(next());
        else usage("unknown argument " + a);
    }
    if (model_path.empty() || dir.empty() || to <= from || from < 0) usage("needs --model, --rows and --to > --from >= 0");
    if (from > 0 && state.empty()) usage("--from needs --state");
    if (!std::isfinite(minutes) || minutes < 1.0 || minutes > 10.0) usage("--minutes must be in 1..10");
    if (to > capacity) usage("--to beyond --capacity");
    if ((po.slots1 || po.half1 || out_rows1) && po.device1 < 0) usage("card 1 slots and output rows need --device1");
    if (out_rows1 < 0 || out_rows1 >= Dims::vocab) usage("--out-rows1 must be in 0..262143");
    std::vector<Arm> arms;
    {
        std::stringstream ss(arms_s);
        std::string t;
        while (std::getline(ss, t, ',')) {
            if (t.empty()) usage("an empty arm name in --arms");
            Arm a;
            a.name = t;
            a.fused = t.size() > 6 && t.compare(t.size() - 6, 6, "-fused") == 0;
            a.kind = a.fused ? t.substr(0, t.size() - 6) : t;
            if (a.kind != "host" && a.kind != "profile" && a.kind != "mixed" && a.kind != "half" && a.kind != "promote" &&
                a.kind != "lend")
                usage("unknown arm " + t);
            if (plain_card && (po.half0 || po.half1 || a.fused)) usage("--plain-card requires control and full slots");
            if (a.kind == "half" && a.fused) usage("the fused schedule has no half-resident experts");
            if (a.kind == "half" && !po.half0 && !po.half1) usage("the half arm needs --half0 or --half1");
            if (a.kind == "profile" && po.profile.empty()) usage("the profile arm needs --profile");
            if (a.kind == "lend" && (!po.lend || po.profile.empty())) usage("the lend arm needs --lend and --profile");
            arms.push_back(a);
        }
    }
    if (arms.empty()) usage("--arms names no arm");
    if (check_slots) {   // the mixed arms take their first and last slots' experts from a host pass before them
        bool host_seen = false;
        for (const Arm& a : arms) {
            if (a.kind == "host") host_seen = true;
            if (a.kind == "mixed" && !host_seen) usage("--check-slots needs a host arm before the mixed arms");
        }
    }
    TrunkConfig trunk;   // the default trunk, or one of T1's trunk forms (--trunk)
    if (!trunk_s.empty()) {
        if (trunk_s == "form1") trunk.form = 1;
        else if (trunk_s == "noskip") trunk.zero_skip = 0;
        else if (trunk_s == "seqnorm") trunk.force_seq_norm = 1;
        else if (trunk_s == "unroll2") trunk.unroll = 2;
        else if (trunk_s == "unroll8") trunk.unroll = 8;
        else usage("--trunk is form1, noskip, seqnorm, unroll2 or unroll8");
        if (digests.empty() || !std::ifstream(digests))
            usage("--trunk compares with the default trunk: it needs an existing --digests file (from a run without --trunk)");
        if (trunk.form == 1)
            for (const Arm& a : arms)
                if (a.fused) usage("--trunk form1 runs the control schedule only (the fused schedule's trunk is form 0): arm " + a.name);
    }
    trunk.out_rows_second = out_rows1;
    if (const std::string why = trunk.invalid(); !why.empty()) usage("trunk: " + why);
    const char* const trunk_name = trunk_s.empty() ? "default" : trunk_s.c_str();
    if (arms.size() < 2 && digests.empty()) usage("--arms needs a reference and at least one more arm (or --digests)");
    po.promote0 = 0;   // the arms switch promotion on where they want it
    po.promote1 = 0;
    const int p0 = promote0 >= 0 ? promote0 : 8, p1 = promote1 >= 0 ? promote1 : (po.device1 >= 0 && po.slots1 ? 4 : 0);
    try {
        const std::vector<int> tokens = read_tokens(dir + "/tokens.txt");
        if (to > int(tokens.size())) usage("--to beyond the recording's tokens");
        locks::Pair locks;
        if (!locks.take(wait_minutes)) {
            std::printf("nano-join-t3: the lock pair was not free within %.1f minutes\n", wait_minutes);
            return 76;
        }
        const auto t0 = std::chrono::steady_clock::now();
        const auto deadline = t0 + std::chrono::duration<double>(minutes * 60.0 - 30.0);
        std::thread([minutes] {
            std::this_thread::sleep_for(std::chrono::duration<double>(minutes * 60.0));
            std::fprintf(stderr, "nano-join-t3: watchdog: the %.1f-minute bound since the locks ran out\n", minutes);
            std::fflush(stderr);
            std::_Exit(77);
        }).detach();
        Model m(model_path);
        const uint64_t cache_bytes = join::admit(m, uint64_t(cache_gib * double(1ull << 30)), 3 * kGiB);
        auto fetch = join::pread_fetch(m);
        join::Options opt;
        opt.capacity = capacity;
        opt.expert_cache_bytes = cache_bytes;
        opt.arith = plain_card ? join::kPlainCard : join::kBlockSum;
        if (plain_card) std::puts("T3 arithmetic plain-card");
        opt.pools = po;
        opt.trunk = trunk;
        join::Session s(m, fetch, opt);
        fetch = {};
        const int routed = int(m.routed_blocks().size());
        {   // the trunk the session's card executor runs (read back, not the request)
            const TrunkConfig& t = s.parts().card->config();
            std::printf("T3 config: trunk %s form=%d unroll=%d zero_skip=%d force_seq_norm=%d threads=%d down_threads=%d "
                        "grid_per_sm=%d out_rows1=%d\n", trunk_name, t.form, t.unroll, t.zero_skip, t.force_seq_norm, t.threads,
                        t.down_threads, t.grid_per_sm, t.out_rows_second);
            if (t.form != trunk.form || t.unroll != trunk.unroll || t.zero_skip != trunk.zero_skip ||
                t.force_seq_norm != trunk.force_seq_norm) {
                std::printf("T3 config: the session runs another trunk than asked\n");
                return 1;
            }
        }
        std::fprintf(stderr, "session ready after %.1f s\n", std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
        const xp::Placement start = s.placement();
        const bool pools = po.slots0 || po.slots1 || po.half0 || po.half1 || po.lend || !po.profile.empty();
        if (from > 0 && !std::ifstream(state)) {   // the start checkpoint, written by this executable
            if (pools) s.set_placement(xp::Placement::all_host(routed));
            s.set_schedule((trunk.form || plain_card) ? join::kControl : join::kFused);   // (the fused trunk is form 0)
            std::vector<float> lg(Dims::vocab);
            for (int p = 0; p < from; ++p) {
                if (std::chrono::steady_clock::now() > deadline) usage("the bound ran out before the start checkpoint");
                s.step(tokens[size_t(p)], p + 1 == from ? lg.data() : nullptr);
            }
            s.save(state, tokens.data());
            std::printf("nano-join-t3: start checkpoint at %d written to %s; run again for the arms\n", from, state.c_str());
            return 75;
        }
        // a mixed placement uses the arenas (the lent slots come and go with the position: profile and promote fill them)
        std::vector<std::vector<uint64_t>> ref;   // per row
        // a digest file: from, to, slots, a digest of the tokens, then the rows' digests
        const uint64_t tok_digest = digest(tokens.data(), size_t(to) * sizeof(int));   // rows 0..to-1 (the start state's too)
        bool ref_file = false;
        if (!digests.empty()) {
            if (std::ifstream in{digests, std::ios::binary}) {
                uint64_t h[4];
                in.read(reinterpret_cast<char*>(h), sizeof h);
                if (!in || h[0] != uint64_t(from) || h[1] != uint64_t(to) || h[2] != uint64_t(kSlots) || h[3] != tok_digest)
                    usage(digests + " was written for other rows or tokens");
                ref.assign(size_t(to - from), std::vector<uint64_t>(kSlots));
                for (auto& r : ref) in.read(reinterpret_cast<char*>(r.data()), kSlots * 8);
                if (!in) usage(digests + " is short");
                ref_file = true;
                std::printf("reference: %s\n", digests.c_str());
            }
        }
        std::vector<float> logits(Dims::vocab);
        std::vector<uint8_t> buf, wbuf(xp::kExpertBytes);
        int failures = 0;
        // --check-slots: picks per (block, expert) of the first host pass
        std::vector<uint32_t> host_picks(size_t(routed) * xp::kExperts, 0);
        bool host_counted = false;
        for (size_t ai = 0; ai < arms.size(); ++ai) {
            const Arm& arm = arms[ai];
            const bool count_picks = check_slots && arm.kind == "host" && !host_counted;
            // the pass's start state
            s.set_schedule(join::kControl);
            if (from > 0) s.load(state, tokens.data(), from);
            else s.reset();
            if (pools) {
                s.set_lending(po.lend && arm.kind != "host");
                s.set_promotion(0, 0);
                if (arm.kind == "host" || arm.kind == "promote") s.set_placement(xp::Placement::all_host(routed));
                else if (arm.kind == "profile") s.set_placement(start);
                else if (arm.kind == "lend") {   // the profile's residents of the lent slots alone
                    xp::Placement pl(routed);
                    for (int r = 0; r < routed; ++r)
                        for (int e = 0; e < xp::kExperts; ++e) {
                            const xp::Home h = start.at(r, e);
                            if (xp::home_place(h) == xp::Place::Card0 && xp::home_slot(h) >= po.slots0) pl.set(r, e, h);
                        }
                    s.set_placement(pl);
                }
                else {
                    xp::Placement pl = crafted(routed, po.slots0, po.slots1, po.half0, po.half1, arm.kind == "half", uint32_t(seed));
                    if (check_slots && arm.kind == "mixed") force_edge_slots(pl, routed, host_picks, po.slots0, po.slots1);
                    s.set_placement(pl);
                }
                if (arm.kind == "profile" || arm.kind == "promote") s.set_promotion(p0, p1);
            } else if (arm.kind != "host") {
                usage("arm " + arm.name + " needs card slots (--slots0, --slots1, --lend or --profile)");
            }
            s.set_schedule(arm.fused ? join::kFused : join::kControl);
            const join::Session::Stats tbefore = s.stats();
            const join::Pools::Stats before = tbefore.pools;
            uint64_t ranks[4] = {0, 0, 0, 0};   // host, card 0, card 1, half (down on the host from a card's codes)
            uint64_t lent_ranks = 0;            // card 0 ranks from a slot lent by the history
            uint64_t edge_hits[2][2] = {{0, 0}, {0, 0}};   // card 0/1 ranks from the pool's first / last slot
            uint64_t not_captured = 0;          // attn_out digests one side did not capture (fused: none)
            uint64_t spec_checked[3] = {0, 0, 0}, spec_bad = 0;   // ranks against expert_ref, by source
            int first_bad = -1;
            std::string where;
            const auto ta = std::chrono::steady_clock::now();
            for (int p = from; p < to; ++p) {
                if (std::chrono::steady_clock::now() > deadline) {
                    std::printf("nano-join-t3: the bound ran out in arm %s at row %d\n", arm.name.c_str(), p);
                    return 2;
                }
                std::vector<uint64_t> d(kSlots, 0);
                s.step(tokens[size_t(p)], logits.data(), [&](const join::BlockView& v) {
                    auto put = [&](int stage, const void* dev, size_t bytes) {
                        buf.resize(bytes);
                        s.get(buf.data(), dev, bytes);
                        d[size_t(stage * Dims::blocks + v.block)] = digest(buf.data(), bytes);
                    };
                    put(kStreams, v.streams, size_t(Dims::width) * 3 * 4);
                    if (v.conv) put(kConv, v.conv, 16896ull * 3 * 4);
                    if (v.state) put(kState, v.state, 24ull * 64 * 128 * 4);
                    if (v.x_att) put(kXatt, v.x_att, size_t(Dims::width) * 4);
                    if (v.att) put(kAtt, v.att, 4096ull * 4);
                    if (v.att_y) put(kAttY, v.att_y, size_t(Dims::width) * 4);
                    if (v.hist_k) {   // the new rows; on the last row every row written so far (lent rows untouched)
                        const size_t lo = p + 1 == to ? 0 : size_t(v.position), n = size_t(v.position) + 1 - lo;
                        put(kRowK, v.hist_k + lo * Dims::att_head, n * Dims::att_head * 2);
                        put(kRowV, v.hist_v + lo * Dims::att_head, n * Dims::att_head * 2);
                        put(kRowIK, v.hist_ik + lo * Dims::idx_head, n * Dims::idx_head * 2);
                    }
                    if (v.routed >= 0) {
                        put(kXmoe, v.x_moe, size_t(Dims::width) * 4);
                        put(kLatent, v.latent, size_t(xp::kIn) * 4);
                        put(kSum, v.moe_sum, size_t(xp::kIn) * 4);
                        d[size_t(kPicks * Dims::blocks + v.block)] = digest(v.picks, 40);
                        d[size_t(kWeights * Dims::blocks + v.block)] = digest(v.weights, 40);
                        d[size_t(kTie * Dims::blocks + v.block)] = digest(&v.tie, 4);
                        d[size_t(kOut * Dims::blocks + v.block)] = digest(v.expert_out, size_t(xp::kUsed) * xp::kIn * 4);
                        const xp::Placement& pl = s.placement();
                        for (int k = 0; k < xp::kUsed; ++k) {
                            const int sk = v.src ? v.src[k] : 0;
                            const bool half = xp::home_place(pl.at(v.routed, v.picks[k])) == xp::Place::Half;
                            ++ranks[half ? 3 : sk];
                            const xp::Home h = pl.at(v.routed, v.picks[k]);
                            if (sk == 1 && xp::home_place(h) == xp::Place::Card0 && xp::home_slot(h) >= po.slots0) ++lent_ranks;
                            if (count_picks) ++host_picks[size_t(v.routed) * xp::kExperts + size_t(v.picks[k])];
                            const int c = sk == 1 && xp::home_place(h) == xp::Place::Card0   ? 0
                                        : sk == 2 && xp::home_place(h) == xp::Place::Card1 ? 1 : -1;
                            const int n = c == 0 ? po.slots0 : c == 1 ? po.slots1 : 0;
                            if (c >= 0 && n > 0) {
                                if (xp::home_slot(h) == 0) ++edge_hits[c][0];
                                if (xp::home_slot(h) == n - 1) ++edge_hits[c][1];
                            }
                        }
                        if (p < from + spec_rows) {   // every rank against the scalar specification
                            std::vector<float> lat(xp::kIn), want(xp::kIn);
                            s.get(lat.data(), v.latent, lat.size() * 4);
                            std::vector<xp::BlockQ8> codes(xp::kInBlocks);
                            xp::quantize_q8_0_ref(lat.data(), codes.data(), xp::kInBlocks);
                            const Block& blk = m.blocks()[size_t(v.block)];
                            for (int k = 0; k < xp::kUsed; ++k) {
                                for (int mtx = 0; mtx < 2; ++mtx) {
                                    const Tensor& t = mtx == 0 ? *blk.up_exps : *blk.down_exps;
                                    if (!m.file().pread_at(Model::expert_offset(t, v.picks[k]), wbuf.data() + size_t(mtx) * xp::kMatrixBytes,
                                                           xp::kMatrixBytes))
                                        throw std::runtime_error("short read of an expert matrix");
                                }
                                if (plain_card)
                                    xp::expert_plain_ref(wbuf.data(), wbuf.data() + xp::kMatrixBytes, codes.data(), want.data());
                                else
                                    xp::expert_ref(wbuf.data(), wbuf.data() + xp::kMatrixBytes, codes.data(), want.data());
                                const int sk = v.src ? v.src[k] : 0;
                                ++spec_checked[sk];
                                if (std::memcmp(want.data(), v.expert_out + size_t(k) * xp::kIn, xp::kIn * 4) != 0) {
                                    if (!spec_bad)
                                        std::printf("  row %d block %d rank %d (expert %d, source %d) differs from the specification\n", p,
                                                    v.block, k, v.picks[k], sk);
                                    ++spec_bad;
                                }
                            }
                        }
                    }
                });
                d[kSlots - 1] = digest(logits.data(), logits.size() * 4);
                if (ai == 0 && !ref_file) {
                    ref.push_back(std::move(d));
                    continue;
                }
                const auto& r = ref[size_t(p - from)];
                // a digest of 0: the stage was not captured. The fused schedule writes the attention projection
                // straight into the streams (no separate attn_out buffer; its effect is in the streams digest): that
                // one absence is counted, every other one is a failure ("missing")
                for (int k = 0; k < kSlots; ++k) {
                    const bool a = d[size_t(k)] != 0, b = r[size_t(k)] != 0;
                    if (a && b && d[size_t(k)] == r[size_t(k)]) continue;
                    if (!a && !b) continue;
                    if (a != b && k < kSlots - 1 && k / Dims::blocks == kAttY) { ++not_captured; continue; }
                    if (first_bad < 0) {
                        first_bad = p;
                        where = (k == kSlots - 1 ? std::string("logits")
                                                 : std::string("block ") + std::to_string(k % Dims::blocks) + " " + kName[k / Dims::blocks]) +
                                (a == b ? "" : a ? " (missing in the reference)" : " (missing)");
                    }
                }
            }
            const join::Pools::Stats st = s.stats().pools;
            const double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - ta).count();
            std::printf("arm %-14s rows %d..%d  ranks host %" PRIu64 " card0 %" PRIu64 " card1 %" PRIu64 " half %" PRIu64
                        "  promotions %" PRIu64 " uploads %" PRIu64 " evictions %" PRIu64 " loans active %" PRIu64
                        " taken back %" PRIu64 " file reads %" PRIu64 " lent ranks %" PRIu64 "  (%.0f s)  %s\n",
                        arm.name.c_str(), from, to - 1, ranks[0], ranks[1], ranks[2], ranks[3], st.promotions - before.promotions,
                        st.uploads - before.uploads, st.evictions - before.evictions, st.loans_active,
                        st.loans_taken_back - before.loans_taken_back, st.file_reads - before.file_reads, lent_ranks, secs,
                        ai == 0 && !ref_file ? "REFERENCE" : first_bad < 0 ? "EQUAL" : ("DIFFER at row " + std::to_string(first_bad) + ", " + where).c_str());
            if ((ai > 0 || ref_file) && first_bad >= 0) ++failures;
            {   // what ran: the last step's schedule and the trunk's redo counters over the arm's rows
                const join::Session::Stats ts = s.stats();
                const int ran = s.step_info().schedule;
                const uint64_t norms = ts.trunk_norm_redos - tbefore.trunk_norm_redos,
                               downs = ts.trunk_down_redos - tbefore.trunk_down_redos;
                std::printf("  trunk %s: schedule ran %s, norm redos %" PRIu64 ", dense down redos %" PRIu64 "\n", trunk_name,
                            ran == join::kFused ? "fused" : ran == join::kControl ? "control" : "none", norms, downs);
                if (ran != (arm.fused ? join::kFused : join::kControl) || (trunk.force_seq_norm && !norms) ||
                    (!trunk.zero_skip && downs)) {
                    std::printf("  arm %s did not run the schedule or trunk form it names (coverage failure)\n", arm.name.c_str());
                    ++failures;
                }
            }
            if (not_captured)
                std::printf("  attn_out not compared on %" PRIu64 " block rows (captured on one schedule only; the streams carry it)\n",
                            not_captured);
            std::printf("  ranks against the specification (rows %d..%d): host %" PRIu64 ", card 0 %" PRIu64 ", card 1 %" PRIu64
                        ", %" PRIu64 " differ\n", from, std::min(to, from + spec_rows) - 1, spec_checked[0], spec_checked[1],
                        spec_checked[2], spec_bad);
            if (spec_bad) ++failures;
            if (ai == 0 && !ref_file && !digests.empty()) {
                std::ofstream o(digests, std::ios::binary);
                const uint64_t h[4] = {uint64_t(from), uint64_t(to), uint64_t(kSlots), tok_digest};
                o.write(reinterpret_cast<const char*>(h), sizeof h);
                for (const auto& r : ref) o.write(reinterpret_cast<const char*>(r.data()), kSlots * 8);
                if (!o) usage("cannot write " + digests);
            }
            if (count_picks) host_counted = true;
            if (check_slots) {
                std::printf("  slots: card 0 first %" PRIu64 " last %" PRIu64 ", card 1 first %" PRIu64 " last %" PRIu64 "\n",
                            edge_hits[0][0], edge_hits[0][1], edge_hits[1][0], edge_hits[1][1]);
                const bool miss0 = po.slots0 && (!edge_hits[0][0] || !edge_hits[0][1]);
                const bool miss1 = po.slots1 && (!edge_hits[1][0] || !edge_hits[1][1]);
                if (arm.kind == "mixed" && (miss0 || miss1)) {
                    std::printf("  arm %s computed no rank from a forced first or last slot (coverage failure)\n", arm.name.c_str());
                    ++failures;
                }
                if (arm.kind == "promote") {
                    const uint64_t pr = st.promotions - before.promotions, ev = st.evictions - before.evictions,
                                   up = st.uploads - before.uploads;
                    std::printf("  promote: promotions %" PRIu64 " evictions %" PRIu64 " uploads %" PRIu64 " card ranks %" PRIu64 "\n",
                                pr, ev, up, ranks[1] + ranks[2]);
                    if (!pr || !ev || !up || !(ranks[1] + ranks[2])) {
                        std::printf("  arm %s reused no slot or promoted nothing (coverage failure)\n", arm.name.c_str());
                        ++failures;
                    }
                }
            }
            // an arm that names cards must have computed ranks there
            const bool fixed = arm.kind == "mixed" || arm.kind == "half";
            if ((fixed && po.slots0 && !ranks[1]) || (fixed && po.slots1 && !ranks[2]) || (arm.kind == "half" && !ranks[3]) ||
                (arm.kind == "host" && (ranks[1] || ranks[2] || ranks[3])) ||
                (arm.kind == "promote" && (p0 || p1) && (st.promotions == before.promotions || !(ranks[1] + ranks[2]))) ||
                (arm.kind == "profile" && !(ranks[1] + ranks[2])) || (arm.kind == "lend" && !lent_ranks)) {
                std::printf("  arm %s did not exercise what it names (coverage failure)\n", arm.name.c_str());
                ++failures;
            }
            std::fflush(stdout);
        }
        if (!save_prof.empty()) s.save_profile(save_prof);
        const size_t compared = arms.size() - (ref_file ? 0 : 1);
        if (!compared) {
            std::printf("T3 REFERENCE ONLY: the digests of arm %s written to %s; nothing compared (not a pass)\n",
                        arms[0].name.c_str(), digests.c_str());
            return failures ? 1 : 3;
        }
        std::printf("T3 %s: %zu arms, rows %d..%d, reference %s, output rows on card 1: %d%s%s%s\n", failures ? "FAIL" : "ALL EQUAL",
                    arms.size(), from, to - 1, ref_file ? digests.c_str() : arms[0].name.c_str(), out_rows1,
                    trunk_s.empty() ? "" : ", trunk ", trunk_s.c_str(), check_slots ? ", slots checked" : "");
        return failures ? 1 : 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "nano-join-t3: %s\n", e.what());
        return 2;
    }
}
