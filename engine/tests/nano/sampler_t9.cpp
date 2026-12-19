// T9: Nano's sampler (engine/src/nano/sampler.hpp) against the reference's sampler, on recorded logits.
//
//   nano-sampler-t9 --reference LIBLLAMA.so --rows DIR [--rows DIR ...] [--synthetic N]
//
// The reference library (a CPU build of strata/nano/llama.cpp, given by path) is loaded with dlopen. The logit rows are
// the recorded result_output of every full row of each recording DIR (its meta.txt full_rows; each row's bytes are
// checked against the recorded hashes when read), plus N synthetic rows (wide, many exact ties, narrow, a few above the
// partial sort's bucket range, ten-way ties).
//
// Checks, every one against the reference:
//   filters    for a grid of top_k, top_p, min_p, min_keep and temperature, the candidates left before the draw: the same
//              count, the same order, the same ids and the same logit bits (the reference chain without its last sampler);
//   selections for a grid of settings and seeds, one request per setting running through every row in turn (one random
//              state carried through, one draw per token): every selected id equal;
//   draws      one request of 300 draws on a recorded row: every selection equal, and more than one distinct id (the
//              random state advances); reset and retry: a request run again from a new Chain repeats its draws, equal to
//              the reference's before and after llama_sampler_reset;
//   fixed      the ten-way top_p case (ten equal top logits, all others -1000, top_k 10, top_p 0.9: the F32 running sum
//              after nine is 0.90000010 >= 0.9f, so nine are kept), the exact min_p boundary (a logit equal to
//              max + logf(p) is kept, the next float below it is not, sorted and unsorted), min_keep overriding min_p,
//              a positive temperature below the smallest float being greedy, and a mass that is not finite
//              (temperature 1e-40 with two logits above 1) selecting nothing where the reference has NaN probabilities.
//
// Exit 0 PASS (all equal, with the reference and at least one recorded row), 1 a difference, 2 an error, 4 incomplete
// (no reference, no recorded row or nothing compared: no PASS).
// Not covered (not implemented in this engine): the reference's other samplers (penalties, DRY, XTC, typical, top-n-sigma,
// dynamic temperature, grammar, logit bias) and backend (graph) sampling.
#ifdef NANO_FILTER_T9
#include "card_filter.hpp"
#include "locks.hpp"
#include "memory.hpp"
#include <cuda_runtime.h>
#include <thread>
#endif
#include "sampler.hpp"
#include "trunk_rows.hpp"

#include <dlfcn.h>

#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace sp = strata::nano::sampling;

namespace {

constexpr int kVocab = 262144;

struct Ref {
    struct Sampler;
    struct ChainParams { bool no_perf; };
    ChainParams (*chain_default_params)();
    Sampler* (*chain_init)(ChainParams);
    void (*chain_add)(Sampler*, Sampler*);
    Sampler* (*init_top_k)(int32_t);
    Sampler* (*init_top_p)(float, size_t);
    Sampler* (*init_min_p)(float, size_t);
    Sampler* (*init_temp_ext)(float, float, float);
    Sampler* (*init_dist)(uint32_t);
    Sampler* (*init_greedy)();
    void (*apply)(Sampler*, sp::Candidates*);
    void (*free_)(Sampler*);
    void (*reset)(Sampler*);

    explicit Ref(const std::string& path) {
        void* h = dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL);
        if (!h) throw std::runtime_error(std::string("dlopen: ") + dlerror());
        auto sym = [&](const char* name) {
            void* p = dlsym(h, name);
            if (!p) throw std::runtime_error(std::string("missing symbol ") + name);
            return p;
        };
        chain_default_params = reinterpret_cast<decltype(chain_default_params)>(sym("llama_sampler_chain_default_params"));
        chain_init = reinterpret_cast<decltype(chain_init)>(sym("llama_sampler_chain_init"));
        chain_add = reinterpret_cast<decltype(chain_add)>(sym("llama_sampler_chain_add"));
        init_top_k = reinterpret_cast<decltype(init_top_k)>(sym("llama_sampler_init_top_k"));
        init_top_p = reinterpret_cast<decltype(init_top_p)>(sym("llama_sampler_init_top_p"));
        init_min_p = reinterpret_cast<decltype(init_min_p)>(sym("llama_sampler_init_min_p"));
        init_temp_ext = reinterpret_cast<decltype(init_temp_ext)>(sym("llama_sampler_init_temp_ext"));
        init_dist = reinterpret_cast<decltype(init_dist)>(sym("llama_sampler_init_dist"));
        init_greedy = reinterpret_cast<decltype(init_greedy)>(sym("llama_sampler_init_greedy"));
        apply = reinterpret_cast<decltype(apply)>(sym("llama_sampler_apply"));
        free_ = reinterpret_cast<decltype(free_)>(sym("llama_sampler_free"));
        reset = reinterpret_cast<decltype(reset)>(sym("llama_sampler_reset"));
    }
    // common_sampler_init's chain for these settings (the other default samplers are no-ops at their neutral values);
    // without the last sampler when `draw` is false
    Sampler* chain(const sp::Settings& s, bool draw = true) const {
        Sampler* c = chain_init(chain_default_params());
        chain_add(c, init_top_k(s.top_k));
        chain_add(c, init_top_p(s.top_p, s.min_keep));
        chain_add(c, init_min_p(s.min_p, s.min_keep));
        chain_add(c, init_temp_ext(s.temperature, 0.0f, 1.0f));
        if (draw) chain_add(c, s.temperature == 0.0f ? init_greedy() : init_dist(s.seed));
        return c;
    }
    sp::Candidates run(Sampler* c, const float* logits, std::vector<sp::TokenData>& cur) const {
        cur.resize(kVocab);
        for (int32_t t = 0; t < kVocab; ++t) cur[size_t(t)] = sp::TokenData{t, logits[t], 0.0f};
        sp::Candidates a{cur.data(), cur.size(), -1, false};
        apply(c, &a);
        return a;
    }
};

struct Lcg {   // a fixed generator for the synthetic rows (not the sampler's)
    uint64_t s;
    uint32_t next() { s = s * 6364136223846793005ull + 1442695040888963407ull; return uint32_t(s >> 33); }
    float uniform() { return float(next() & 0xffffff) / float(0x1000000); }
};

int failures = 0;
void expect(bool ok, const std::string& what) {
    if (!ok) { ++failures; std::printf("FAIL %s\n", what.c_str()); }
}

std::string describe(const sp::Settings& s) {
    char b[160];
    std::snprintf(b, sizeof b, "t=%g k=%d p=%g min_p=%g min_keep=%zu seed=%u", double(s.temperature), s.top_k,
                  double(s.top_p), double(s.min_p), s.min_keep, s.seed);
    return b;
}

bool same_candidates(const sp::Candidates& a, const sp::Candidates& b) {
    if (a.size != b.size || a.sorted != b.sorted) return false;
    for (size_t i = 0; i < a.size; ++i)
        if (a.data[i].id != b.data[i].id || std::memcmp(&a.data[i].logit, &b.data[i].logit, 4) != 0) return false;
    return true;
}

// the engine's selection against the reference's: equal ids, or the engine selects nothing (-1) exactly where the
// reference's probabilities are not finite
bool same_selection(int32_t mine, const sp::Candidates& ref) {
    bool finite = true;
    for (size_t i = 0; i < ref.size; ++i) finite = finite && std::isfinite(ref.data[i].p);
    if (mine < 0) return !finite;
    return finite && ref.selected >= 0 && ref.data[ref.selected].id == mine;
}

std::vector<int> full_rows(const std::string& dir) {
    std::ifstream in(dir + "/meta.txt");
    std::string line;
    while (std::getline(in, line))
        if (line.rfind("full_rows\t", 0) == 0) {
            std::vector<int> out;
            std::stringstream ss(line.substr(10));
            std::string c;
            while (std::getline(ss, c, ',')) out.push_back(std::stoi(c));
            return out;
        }
    throw std::runtime_error("no full_rows in " + dir + "/meta.txt");
}

std::vector<std::vector<float>> recorded(const std::vector<std::string>& dirs) {
    std::vector<std::vector<float>> out;
    for (const auto& dir : dirs)
        for (int r : full_rows(dir)) {
            const strata::nano::rows::Row row(dir, r);
            const auto& n = row.named("result_output");
            if (n.type != "f32" || n.bytes != uint64_t(kVocab) * 4)
                throw std::runtime_error("result_output of row " + std::to_string(r) + " in " + dir + " is not 262144 F32");
            const float* f = row.f32(n);
            out.emplace_back(f, f + kVocab);
        }
    return out;
}

std::vector<std::vector<float>> synthetic(int count) {
    std::vector<std::vector<float>> out;
    Lcg g{12345};
    for (int r = 0; r < count; ++r) {
        std::vector<float> l(kVocab);
        const int kind = r % 5;
        for (int t = 0; t < kVocab; ++t) {
            const float u = g.uniform();
            switch (kind) {
                case 0: l[size_t(t)] = (u - 0.5f) * 30.0f; break;                           // wide, across all buckets
                case 1: l[size_t(t)] = float(int(u * 8.0f)) * 0.5f - 2.0f; break;            // many exact ties
                case 2: l[size_t(t)] = (u - 0.5f) * 4.0f; break;                             // narrow, inside the buckets
                case 3: l[size_t(t)] = u < 0.999f ? -30.0f + u : 12.0f + 3.0f * u; break;    // a few high, above the range
                default: l[size_t(t)] = -1000.0f; break;                                     // filled below
            }
        }
        if (kind == 4)
            for (int i = 0; i < 10; ++i) l[size_t(g.next() % kVocab)] = 5.0f;              // ten-way ties, random places
        out.push_back(std::move(l));
    }
    return out;
}

long filters_compared = 0, selections_compared = 0;

void check_filter(const Ref& ref, const sp::Settings& s, const std::vector<float>& l, std::vector<sp::TokenData>& cur,
                  const std::string& what) {
    sp::Chain mine(s);
    const sp::Candidates a = mine.filter(l.data(), kVocab);
    Ref::Sampler* c = ref.chain(s, false);
    const sp::Candidates b = ref.run(c, l.data(), cur);
    ++filters_compared;
    expect(same_candidates(a, b), "filter " + describe(s) + " " + what + ": engine " + std::to_string(a.size) +
                                      " candidates, reference " + std::to_string(b.size));
    ref.free_(c);
}

void fixed_cases(const Ref& ref) {
    std::vector<sp::TokenData> cur;
    // the ten-way top_p case
    {
        std::vector<float> l(kVocab, -1000.0f);
        for (int i = 0; i < 10; ++i) l[size_t(1000 + 7 * i)] = 5.0f;
        sp::Settings s; s.temperature = 1.0f; s.top_k = 10; s.top_p = 0.9f;
        sp::Chain ch(s);
        expect(ch.filter(l.data(), kVocab).size == 9, "ten-way: top_k 10, top_p 0.9 keeps 9");
        check_filter(ref, s, l, cur, "ten-way");
    }
    // the exact min_p boundary, unsorted (no top_k) and sorted (top_k 100) paths
    {
        std::vector<float> l(kVocab, -100.0f);
        const float p = 0.05f, mx = 2.0f;
        const float b = mx + logf(p);
        l[10] = mx; l[20] = b; l[30] = std::nextafter(b, -INFINITY); l[40] = std::nextafter(b, INFINITY);
        for (int k : {0, 100}) {
            sp::Settings s; s.temperature = 1.0f; s.top_k = k; s.min_p = p;
            sp::Chain ch(s);
            const sp::Candidates c = ch.filter(l.data(), kVocab);
            std::set<int> ids;
            for (size_t i = 0; i < c.size; ++i) ids.insert(c.data[i].id);
            expect(ids == std::set<int>{10, 20, 40}, "min_p boundary (top_k " + std::to_string(k) +
                                                         "): max + logf(p) kept, the float below it dropped");
            check_filter(ref, s, l, cur, "min_p boundary");
        }
    }
    // min_keep: min_p alone leaves one, min_keep 3 keeps three (the sorted path)
    {
        std::vector<float> l(kVocab, -100.0f);
        l[5] = 4.0f; l[6] = 1.0f; l[7] = 0.5f; l[8] = 0.25f;
        sp::Settings s; s.temperature = 1.0f; s.min_p = 0.5f; s.min_keep = 3;
        sp::Chain ch(s);
        expect(ch.filter(l.data(), kVocab).size == 3, "min_keep 3 overrides min_p 0.5");
        check_filter(ref, s, l, cur, "min_keep");
        s.top_p = 0.5f;
        check_filter(ref, s, l, cur, "min_keep with top_p");
    }
    // greedy: a positive temperature below the float range is 0.0f, the first maximum is taken
    {
        std::vector<float> l(kVocab, 0.0f);
        l[77] = 3.0f; l[99] = 3.0f;
        sp::Settings s; s.temperature = float(1e-60);
        sp::Chain ch(s);
        expect(ch.greedy(), "temperature 1e-60 converts to 0.0f and is greedy");
        expect(ch.select(l.data(), kVocab) == 77, "greedy takes the first maximum");
    }
    // a mass that is not finite: temperature 1e-40 and two logits above 1
    {
        std::vector<float> l(kVocab, -5.0f);
        l[3] = 2.0f; l[4] = 1.5f;
        sp::Settings s; s.temperature = 1e-40f; s.seed = 3;
        sp::Chain ch(s);
        const int32_t a = ch.select(l.data(), kVocab);
        Ref::Sampler* c = ref.chain(s);
        const sp::Candidates b = ref.run(c, l.data(), cur);
        expect(a == -1, "temperature 1e-40: the engine selects nothing");
        expect(same_selection(a, b), "temperature 1e-40: the reference's probabilities are not finite");
        ref.free_(c);
    }
}

void filters(const Ref& ref, const std::vector<std::vector<float>>& data) {
    std::vector<sp::TokenData> cur;
    for (float t : {0.0f, 1.0f})
        for (int k : {0, 1, 10, 40, 200, 2000})
            for (float p : {1.0f, 0.95f, 0.9f, 0.5f, 0.1f})
                for (float m : {0.0f, 0.005f, 0.05f, 0.5f})
                    for (size_t keep : {size_t(0), size_t(1), size_t(5), size_t(50), size_t(300)}) {
                        if (p >= 1.0f && m <= 0.0f && keep) continue;   // min_keep acts only in top_p and min_p
                        sp::Settings s; s.temperature = t; s.top_k = k; s.top_p = p; s.min_p = m; s.min_keep = keep;
                        for (size_t r = 0; r < data.size(); ++r) check_filter(ref, s, data[r], cur, "row " + std::to_string(r));
                    }
}

void request(const Ref& ref, const sp::Settings& s, const std::vector<std::vector<float>>& data, int repeat, long& differ,
             std::set<int32_t>* ids = nullptr) {
    std::vector<sp::TokenData> cur;
    sp::Chain mine(s);
    Ref::Sampler* theirs = ref.chain(s);
    bool ended = false;
    for (int i = 0; i < repeat && !ended; ++i)
        for (const auto& l : data) {   // one request: every row in turn, one random state carried through
            const int32_t a = mine.select(l.data(), kVocab);
            const sp::Candidates b = ref.run(theirs, l.data(), cur);
            ++selections_compared;
            if (ids) ids->insert(a);
            if (!same_selection(a, b) && ++differ <= 20)
                std::printf("DIFFER %s draw %ld: engine %d, reference %d\n", describe(s).c_str(), selections_compared, a,
                            b.selected < 0 ? -1 : b.data[b.selected].id);
            if (a < 0) {   // the engine ends the reply here (nonfinite, serve.hpp); the reference has drawn, the engine not
                ended = true;
                break;
            }
        }
    ref.free_(theirs);
}

void selections(const Ref& ref, const std::vector<std::vector<float>>& data) {
    long differ = 0;
    for (float t : {0.0f, 1e-40f, 0.3f, 0.7f, 1.0f, 1.5f})
        for (int k : {0, 1, 10, 40, 200, 2000})
            for (float p : {1.0f, 0.95f, 0.9f, 0.5f, 0.1f})
                for (float m : {0.0f, 0.005f, 0.05f, 0.5f})
                    for (uint32_t seed : {0u, 42u}) {
                        if (t == 0.0f && seed) continue;   // greedy has no random state
                        sp::Settings s; s.temperature = t; s.top_k = k; s.top_p = p; s.min_p = m; s.seed = seed;
                        request(ref, s, data, 1, differ);
                    }
    for (size_t keep : {size_t(5), size_t(300)})
        for (int k : {0, 40})
            for (float p : {0.5f, 0.1f})
                for (float m : {0.05f, 0.5f}) {
                    sp::Settings s; s.temperature = 1.0f; s.top_k = k; s.top_p = p; s.min_p = m; s.min_keep = keep; s.seed = 7;
                    request(ref, s, data, 1, differ);
                }
    // the random state's progression: 300 draws on the first recorded row, every one equal to the reference's; and 300 on
    // a controlled five-way row (five equal top logits), which must select more than one id
    {
        sp::Settings s; s.temperature = 1.5f; s.seed = 0xFFFFFFFEu;
        request(ref, s, {data.front()}, 300, differ);
        std::vector<float> five(kVocab, -1000.0f);
        for (int i = 0; i < 5; ++i) five[size_t(100 + 1000 * i)] = 3.0f;
        std::set<int32_t> ids;
        request(ref, s, {five}, 300, differ, &ids);
        expect(ids.size() > 1, "300 draws on a five-way row select more than one id (" + std::to_string(ids.size()) + ")");
    }
    // reset and retry: a request started again (a rewind or a retried reply gets a new Chain) repeats its draws, as the
    // reference's chain does after llama_sampler_reset
    {
        sp::Settings s; s.temperature = 1.0f; s.top_k = 200; s.min_p = 0.005f; s.seed = 9;
        std::vector<sp::TokenData> cur;
        auto engine_run = [&] {
            sp::Chain ch(s);
            std::vector<int32_t> out;
            for (int i = 0; i < 3; ++i)
                for (const auto& l : data) out.push_back(ch.select(l.data(), kVocab));
            return out;
        };
        Ref::Sampler* c = ref.chain(s);
        auto ref_run = [&] {
            std::vector<int32_t> out;
            for (int i = 0; i < 3; ++i)
                for (const auto& l : data) {
                    const sp::Candidates b = ref.run(c, l.data(), cur);
                    out.push_back(b.selected < 0 ? -1 : b.data[b.selected].id);
                }
            return out;
        };
        const auto first = engine_run(), again = engine_run(), theirs = ref_run();
        ref.reset(c);
        const auto theirs_again = ref_run();
        ref.free_(c);
        selections_compared += long(first.size() + theirs.size());
        expect(first == again, "reset: a new request repeats its draws");
        expect(first == theirs && theirs == theirs_again, "reset: equal to the reference before and after llama_sampler_reset");
    }
    std::printf("selections: %ld compared, %ld differ\n", selections_compared, differ);
    if (differ) ++failures;
}

}  // namespace

#ifdef NANO_FILTER_T9
#include "filter_cases.hpp"
#endif
int main(int argc, char** argv) {
    try {
        std::string lib;
        std::vector<std::string> dirs;
        int nsynthetic = 10;
        for (int i = 1; i < argc; ++i) {
            const std::string a = argv[i];
            if (a == "--reference" && i + 1 < argc) lib = argv[++i];
            else if (a == "--rows" && i + 1 < argc) dirs.push_back(argv[++i]);
            else if (a == "--synthetic" && i + 1 < argc) nsynthetic = std::stoi(argv[++i]);
            else {
                std::fprintf(stderr, "usage: nano-sampler-t9 --reference LIBLLAMA.so --rows DIR [--rows DIR ...] [--synthetic N]\n");
                return 2;
            }
        }
        if (lib.empty() || dirs.empty()) {
            std::printf("T9 INCOMPLETE: needs --reference and at least one --rows recording\n");
            return 4;
        }
#ifdef NANO_FILTER_T9
        strata::nano::locks::Pair pair;
        if (!pair.take(30)) return 76;
        using Clock = std::chrono::steady_clock;
        const auto limit = Clock::now() + std::chrono::seconds(450);
        auto untouched = []() -> int64_t {
            std::ifstream in("/proc/self/status");
            std::string line;
            while (std::getline(in, line))
                if (line.starts_with("RssFile:"))
                    return int64_t(strata::nano::read_meminfo().available) - std::stoll(line.substr(8)) * 1024;
            throw std::runtime_error("T9: cannot measure resident mappings");
        };
        if (untouched() < (16ll << 30))
            throw std::runtime_error("T9 admission: need 4 GiB plus 12 GiB free");
        std::jthread guard([=](std::stop_token stop) {
            while (!stop.stop_requested()) {
                try {
                    if (Clock::now() >= limit || untouched() < (8ll << 30)) {
                        std::fprintf(stderr, "T9 card INCOMPLETE: memory floor or segment limit\n");
                        std::_Exit(77);
                    }
                } catch (...) { std::_Exit(77); }
                std::this_thread::sleep_for(std::chrono::milliseconds(100));
            }
        });
#endif
        const Ref ref(lib);
        std::vector<std::vector<float>> data = recorded(dirs);
        const size_t nrecorded = data.size();
        if (nrecorded == 0) {
            std::printf("T9 INCOMPLETE: the recordings have no full row\n");
            return 4;
        }
        for (auto& r : synthetic(nsynthetic)) data.push_back(std::move(r));
        std::printf("rows: %zu recorded result_output, %d synthetic\n", nrecorded, nsynthetic);
#ifdef NANO_FILTER_T9
        filter_cases(ref, data);
        std::puts(failures ? "T9 card FAIL" : "T9 card PASS");
        return failures ? 1 : 0;
#endif
        fixed_cases(ref);
        filters(ref, data);
        std::printf("filters: %ld compared\n", filters_compared);
        selections(ref, data);
        if (filters_compared == 0 || selections_compared == 0) {
            std::printf("T9 INCOMPLETE: nothing recorded compared\n");
            return 4;
        }
        std::printf(failures ? "T9 FAIL (%d)\n" : "T9 PASS\n", failures);
        return failures ? 1 : 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "nano-sampler-t9: %s\n", e.what());
        return 2;
    }
}
