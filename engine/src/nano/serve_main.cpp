// strata-nano: the Nano engine program behind the server kind terminal/serve/nano_kind.py (plan step 10's pipe,
// engine/src/nano/serve.hpp), on the joined token of step 6 (join.hpp: the unfused control path, all experts on the
// host in the oracle's plain arithmetic).
//
//   strata-nano --serve --model M.gguf --ctx N --conversation-key HEX [--device 0] [--cache-gib 16]
//               [--lock-wait-minutes 60] [--schedule control|fused] [--l2-preload]
//
// --schedule: the joined token's unfused control path (the default) or the fused schedule, one CUDA graph per token
// (join.hpp; the same bytes, checked by nano-join-t2 --schedule fused). --l2-preload: the fused schedule's L2
// pre-load (plan item 15; off until timed).
//
// The experts' places (plan step 7; every option off by default, all experts then on the host):
//   [--arith plain|blocksum] [--slots0 N] [--slots1 N --device1 D] [--lend [--lend-margin M]] [--profile FILE]
//   [--promote0 N] [--promote1 N] [--save-profile FILE] [--device1 D [--out-rows1 N]]
// --device1 alone (any arithmetic) splits the output step: card 1 computes the last N rows of the output matrix
// (default 62,976, the plan's 24 %; 0: none) from card 0's normalised input (plan item 8).
// --arith blocksum: the block-sum arithmetic, the same bytes on the host and both cards (nano-join-t3; plain is the
// oracle's, host only). Slots: card 0's and card 1's expert arenas; --lend: also the attention history's free tail,
// taken back before the context reaches it (M positions ahead). --profile: a recorded pick count (--save-profile
// writes one at QUIT) fills the slots at start; --promote0/1: experts moved to card 0 or 1 per token. None of them
// changes an output byte (nano-join-t3).
//
// The process holds nano-model.lock and gpu.lock (taken as a pair, locks.hpp) from start to QUIT: a running server
// owns the model and both cards.
//
// Reuse and rewind (serve.hpp's Session interface): the live state continues a prompt that extends the committed
// tokens; a shorter shared prefix restores the recurrent state from a host snapshot taken at a checkpoint position
// (30.19 MiB each; serve.hpp bounds their number) and cuts the attention history there. A failed request leaves
// nothing committed and the next one starts from position 0.
//
// Sampling (Sampler below): the reference's chain, ported in sampler.hpp (top_k, top_p, min_p, temperature, then dist,
// or greedy at temperature 0.0f), checked against the reference library by nano-sampler-t9 (every selection equal).
//
// Locks: --model-lock-fd FD --lock-fd FD adopt descriptors a launcher already holds (both, model lock first, each
// checked to hold its lock); without them the engine takes the pair itself.
#include "join.hpp"
#include "locks.hpp"
#include "memory.hpp"
#include "sampler.hpp"
#include "serve.hpp"

#include <algorithm>
#include <cinttypes>
#include <cmath>
#include <cstdio>
#include <iostream>
#include <map>
#include <random>
#include <string>
#include <vector>

using namespace strata::nano;

namespace {

class Sampler {
public:
    explicit Sampler(const serve::Sampling& s) : chain_(settings(s)) {}

    int select(const float* logits) {
        for (int i = 0; i < serve::vocabulary; ++i)
            if (!std::isfinite(logits[i])) return -1;
        return chain_.select(logits, serve::vocabulary);
    }

private:
    // the reference's types: float settings, int32 top_k, a 32-bit seed (sampler.hpp)
    static sampling::Settings settings(const serve::Sampling& s) {
        sampling::Settings o;
        o.temperature = float(s.temperature);
        o.top_k = s.top_k;
        o.top_p = float(s.top_p);
        o.min_p = float(s.min_p);
        o.seed = uint32_t(s.seed);
        return o;
    }
    sampling::Chain chain_;
};

// serve.hpp's Session interface on join::Session.
class Engine {
public:
    explicit Engine(join::Session& s) : s_(s), logits_(size_t(serve::vocabulary)) {}

    std::size_t begin(const serve::Request&, const serve::ReusePlan& plan) {
        if (broken_) {   // a failed request leaves no committed state: the plan then starts at 0
            s_.reset();
            snaps_.clear();
            broken_ = false;
        }
        if (plan.rewind) {
            if (plan.keep == 0) s_.reset();
            else s_.restore(snaps_.at(plan.keep), int(plan.keep));
        } else if (std::size_t(s_.position()) != plan.keep) {
            throw std::logic_error("the live state is not at the committed position");
        }
        return plan.keep;
    }
    int tile_size() const { return 64; }   // positions per prefill call (STOP is read between them)
    const float* prefill(const int* tokens, int n, bool last) {
        for (int i = 0; i < n; ++i) s_.step(tokens[i], last && i + 1 == n ? logits_.data() : nullptr);
        return last ? logits_.data() : nullptr;
    }
    const float* advance(int token, int) {
        s_.step(token, logits_.data());
        return logits_.data();
    }
    void checkpoint_at(std::size_t position) {
        if (std::size_t(s_.position()) != position) throw std::logic_error("checkpoint away from the live position");
        snaps_[position] = s_.snapshot();
    }
    void drop_checkpoint(std::size_t position) { snaps_.erase(position); }
    void finish(bool ok) {
        if (!ok) broken_ = true;
    }

private:
    join::Session& s_;
    std::vector<float> logits_;
    std::map<std::size_t, std::vector<uint8_t>> snaps_;
    bool broken_ = false;
};

[[noreturn]] void usage(const std::string& why) {
    std::fprintf(stderr, "strata-nano: %s\n", why.c_str());
    std::exit(2);
}

}  // namespace

int main(int argc, char** argv) {
    std::string model_path, key;
    int ctx = 0, device = 0;
    double cache_gib = 16.0, wait = 60.0;
    bool serve_mode = false, l2_preload = false;
    int model_fd = -1, gpu_fd = -1, schedule = join::kControl, arith = join::kPlain;
    join::PoolOptions pools;   // step 7: the experts' places (all off: every expert on the host)
    std::string save_profile;
    bool pool_flags = false;
    int out_rows1 = -1;   // output rows on card 1; -1: the trunk's default share (62,976) when --device1 is given
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&]() -> std::string { if (i + 1 >= argc) usage("missing value after " + a); return argv[++i]; };
        if (a == "--serve") serve_mode = true;
        else if (a == "--model") model_path = next();
        else if (a == "--ctx") ctx = std::stoi(next());
        else if (a == "--conversation-key") key = next();
        else if (a == "--device") device = std::stoi(next());
        else if (a == "--cache-gib") cache_gib = std::stod(next());
        else if (a == "--lock-wait-minutes") wait = std::stod(next());
        else if (a == "--model-lock-fd") model_fd = std::stoi(next());
        else if (a == "--lock-fd") gpu_fd = std::stoi(next());
        else if (a == "--l2-preload") l2_preload = true;
        else if (a == "--schedule") {
            const std::string v = next();
            if (v == "control") schedule = join::kControl;
            else if (v == "fused") schedule = join::kFused;
            else usage("--schedule is control or fused");
        }
        else if (a == "--arith") {
            const std::string v = next();
            if (v == "plain") arith = join::kPlain;
            else if (v == "blocksum") arith = join::kBlockSum;
            else usage("--arith is plain or blocksum");
        }
        else if (a == "--slots0") { pools.slots0 = std::stoi(next()); pool_flags = true; }
        else if (a == "--slots1") { pools.slots1 = std::stoi(next()); pool_flags = true; }
        else if (a == "--device1") pools.device1 = std::stoi(next());
        else if (a == "--out-rows1") out_rows1 = std::stoi(next());
        else if (a == "--promote0") { pools.promote0 = std::stoi(next()); pool_flags = true; }
        else if (a == "--promote1") { pools.promote1 = std::stoi(next()); pool_flags = true; }
        else if (a == "--lend") { pools.lend = true; pool_flags = true; }
        else if (a == "--lend-margin") { pools.lend_margin = std::stoi(next()); pool_flags = true; }
        else if (a == "--profile") { pools.profile = next(); pool_flags = true; }
        else if (a == "--save-profile") { save_profile = next(); pool_flags = true; }
        else usage("unknown argument " + a);
    }
    if (pool_flags && arith != join::kBlockSum) usage("experts on the cards and profiles need --arith blocksum");
    if (!save_profile.empty() && !pools.slots0 && !pools.slots1 && !pools.lend && !pools.promote0 && !pools.promote1 &&
        pools.profile.empty())
        usage("--save-profile needs the expert pools (--slots0, --slots1, --lend, --promote0/1 or --profile)");
    if (pools.slots0 < 0 || pools.slots1 < 0 || pools.promote0 < 0 || pools.promote1 < 0 || pools.lend_margin < 0)
        usage("slot, promotion and margin counts must not be negative");
    if (pools.slots1 > 0 && pools.device1 < 0) usage("--slots1 needs --device1");
    if (out_rows1 >= 0 && pools.device1 < 0) usage("--out-rows1 needs --device1");
    if (out_rows1 >= 262144) usage("--out-rows1 must be below 262,144");
    if (pools.device1 >= 0 && pools.device1 == device) usage("--device1 must differ from --device");
    if (!serve_mode) usage("only --serve is supported");
    if (model_path.empty() || ctx < 1 || ctx > 262144) usage("needs --model and --ctx in 1..262144");
    if (key.empty()) usage("needs --conversation-key");
    if (!std::isfinite(cache_gib) || cache_gib < 1 || cache_gib > 64) usage("--cache-gib must be in 1..64");
    if (!std::isfinite(wait) || wait < 0 || wait > 24 * 60) usage("--lock-wait-minutes must be in 0..1440");
    if (l2_preload && schedule != join::kFused) usage("--l2-preload needs --schedule fused");
    try {
        locks::Pair locks;
        if ((model_fd >= 0) != (gpu_fd >= 0)) usage("--model-lock-fd and --lock-fd go together");
        if (model_fd >= 0) locks.adopt(model_fd, gpu_fd);
        else if (!locks.take(wait)) usage("the lock pair (nano-model.lock, gpu.lock) was not free in time");
        Model m(model_path);
        // fixed host footprint: the upload buffer (up to the 1.5 GiB output matrix), the snapshots serve.hpp may hold
        const uint64_t cache = join::admit(m, uint64_t(cache_gib * double(1ull << 30)),
                                           2 * kGiB + serve::max_checkpoint_bytes(size_t(ctx)));
        join::Options opt;
        opt.device = device;
        opt.capacity = ctx;
        opt.expert_cache_bytes = cache;
        opt.schedule = schedule;
        opt.l2_preload = l2_preload;
        opt.arith = arith;
        opt.pools = pools;
        if (out_rows1 >= 0) opt.trunk.out_rows_second = out_rows1;
        std::fprintf(stderr, "strata-nano: uploading the trunk\n");
        auto fetch = join::pread_fetch(m);
        join::Session session(m, fetch, opt);
        fetch = {};
        Engine engine(session);
        serve::serve(engine, [](const serve::Sampling& s) { return Sampler(s); }, ctx, key, std::cin, std::cout);
        if (!save_profile.empty()) session.save_profile(save_profile);
        {   // the session's expert counters at QUIT (plan M8 reads them)
            const join::Session::Stats st = session.stats();
            const auto& q = st.pools;
            std::fprintf(stderr, "strata-nano: experts: host cache %" PRIu64 " hits, %" PRIu64 " misses, %" PRIu64
                         " bytes read; card 0 %" PRIu64 " hits, card 1 %" PRIu64 ", half %" PRIu64 ", host %" PRIu64
                         "; promotions %" PRIu64 ", uploads %" PRIu64 ", file reads %" PRIu64 ", loans taken back %" PRIu64
                         " (%" PRIu64 " lent now), promotions skipped by the memory guard %" PRIu64 "\n",
                         st.expert_hits, st.expert_misses, st.expert_bytes_read, q.hits0, q.hits1, q.half_hits, q.misses,
                         q.promotions, q.uploads, q.file_reads, q.loans_taken_back, q.loans_active, q.skipped_by_guard);
        }
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "strata-nano: %s\n", e.what());
        return 1;
    }
}
