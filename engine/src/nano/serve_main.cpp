// strata-nano: the Nano engine program behind the server kind terminal/serve/nano_kind.py (plan step 10's pipe,
// engine/src/nano/serve.hpp), on the joined token of step 6 (join.hpp: the unfused control path, all experts on the
// host in the oracle's plain arithmetic).
//
//   strata-nano --serve --model M.gguf --ctx N --conversation-key HEX [--device 0] [--cache-gib 16]
//               [--lock-wait-minutes 60]
//
// The process holds nano-model.lock and gpu.lock (taken as a pair, locks.hpp) from start to QUIT: a running server
// owns the model and both cards.
//
// Reuse and rewind (serve.hpp's Session interface): the live state continues a prompt that extends the committed
// tokens; a shorter shared prefix restores the recurrent state from a host snapshot taken at a checkpoint position
// (30.19 MiB each; serve.hpp bounds their number) and cuts the attention history there. A failed request leaves
// nothing committed and the next one starts from position 0.
//
// Sampling (Sampler below): temperature 0 is the first maximum (the oracle recorder's argmax rule). Anything else is
// a sketch that does NOT yet follow the reference's sampler (T9 open: the reference normalises and accumulates top_p
// in F32 with expf, draws with expf of the F32 difference, an F64 sum and a >= target, and its candidate order on
// ties matters), so it is refused unless the engine starts with --unverified-sampling: by default a request with
// temperature > 0 gets ERR.
//
// Locks: --model-lock-fd FD --lock-fd FD adopt descriptors a launcher already holds (both, model lock first, each
// checked to hold its lock); without them the engine takes the pair itself.
#include "join.hpp"
#include "locks.hpp"
#include "memory.hpp"
#include "serve.hpp"

#include <algorithm>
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
    explicit Sampler(const serve::Sampling& s, bool allowed) : s_(s), rng_(uint32_t(s.seed)) {
        if (s.temperature > 0 && !allowed)
            throw std::invalid_argument("sampling with temperature > 0 is not verified yet (T9); this engine answers "
                                        "temperature=0 only unless started with --unverified-sampling");
    }

    int select(const float* logits) {
        const int n = serve::vocabulary;
        for (int i = 0; i < n; ++i)
            if (!std::isfinite(logits[i])) return -1;
        if (!(s_.temperature > 0)) {
            int best = 0;
            for (int i = 1; i < n; ++i)
                if (logits[i] > logits[best]) best = i;
            return best;
        }
        std::vector<std::pair<float, int>> c(static_cast<size_t>(n));
        for (int i = 0; i < n; ++i) c[size_t(i)] = {logits[i], i};
        auto desc = [](const std::pair<float, int>& a, const std::pair<float, int>& b) {
            return a.first > b.first || (a.first == b.first && a.second < b.second);
        };
        bool sorted = false;
        if (s_.top_k > 0 && s_.top_k < n) {
            std::partial_sort(c.begin(), c.begin() + s_.top_k, c.end(), desc);
            c.resize(size_t(s_.top_k));
            sorted = true;
        }
        if (s_.top_p < 1.0) {
            if (!sorted) std::sort(c.begin(), c.end(), desc);
            const float mx = c[0].first;
            double sum = 0;
            for (const auto& e : c) sum += std::exp(double(e.first) - double(mx));
            double cum = 0;
            size_t keep = c.size();
            for (size_t i = 0; i < c.size(); ++i) {
                cum += std::exp(double(c[i].first) - double(mx)) / sum;
                if (cum >= s_.top_p) { keep = i + 1; break; }
            }
            c.resize(std::max<size_t>(keep, 1));
        }
        if (s_.min_p > 0.0) {
            float mx = c[0].first;
            for (const auto& e : c) mx = std::max(mx, e.first);
            const float cut = mx + std::log(float(s_.min_p));
            std::vector<std::pair<float, int>> kept;
            for (const auto& e : c)
                if (e.first >= cut) kept.push_back(e);
            if (!kept.empty()) c.swap(kept);
        }
        // temperature in double: a tiny positive value must not turn into a float zero
        std::vector<double> l(c.size());
        double mx = -INFINITY;
        for (size_t i = 0; i < c.size(); ++i) mx = std::max(mx, l[i] = double(c[i].first) / s_.temperature);
        if (!std::isfinite(mx)) return -1;
        std::vector<double> p(c.size());
        double sum = 0;
        for (size_t i = 0; i < c.size(); ++i) sum += p[i] = std::exp(l[i] - mx);
        if (!std::isfinite(sum) || !(sum > 0)) return -1;
        const double r = std::uniform_real_distribution<double>(0.0, 1.0)(rng_) * sum;
        double cum = 0;
        for (size_t i = 0; i < c.size(); ++i) {
            cum += p[i];
            if (r < cum) return c[i].second;
        }
        return c.back().second;
    }

private:
    serve::Sampling s_;
    std::mt19937 rng_;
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
    bool serve_mode = false, sampling = false;
    int model_fd = -1, gpu_fd = -1;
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
        else if (a == "--unverified-sampling") sampling = true;
        else if (a == "--model-lock-fd") model_fd = std::stoi(next());
        else if (a == "--lock-fd") gpu_fd = std::stoi(next());
        else usage("unknown argument " + a);
    }
    if (!serve_mode) usage("only --serve is supported");
    if (model_path.empty() || ctx < 1 || ctx > 262144) usage("needs --model and --ctx in 1..262144");
    if (key.empty()) usage("needs --conversation-key");
    if (!std::isfinite(cache_gib) || cache_gib < 1 || cache_gib > 64) usage("--cache-gib must be in 1..64");
    if (!std::isfinite(wait) || wait < 0 || wait > 24 * 60) usage("--lock-wait-minutes must be in 0..1440");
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
        std::fprintf(stderr, "strata-nano: uploading the trunk\n");
        auto fetch = join::pread_fetch(m);
        join::Session session(m, fetch, opt);
        fetch = {};
        Engine engine(session);
        serve::serve(engine, [sampling](const serve::Sampling& s) { return Sampler(s, sampling); }, ctx, key, std::cin, std::cout);
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "strata-nano: %s\n", e.what());
        return 1;
    }
}
