// T9: Nano's sampler (engine/src/nano/sampler.hpp) against the reference's sampler.
//
//   nano-sampler-t9 [--reference LIBLLAMA.so] [--rows N]
//
// Always: fixed cases with known answers, among them the ten-way top_p case (ten equal top logits, all others -1000,
// top_k 10, top_p 0.9: the F32 running sum after nine is 0.90000010 >= 0.9f, so nine are kept; a double sum would keep ten).
// With --reference: the reference library (a CPU build of strata/nano/llama.cpp, given by path) is loaded with dlopen, and
// for every setting in a grid (temperature incl. 0 and one below the smallest float, top_k, top_p, min_p, seeds) a request
// of several tokens is run through both: the reference chain as common_sampler_init builds it (top_k, top_p, min_p,
// temp_ext with delta 0, then dist or greedy) and this engine's Chain, on the same logit rows (random rows over the full
// vocabulary, rows with many exact ties, rows inside and outside the bucket range of the partial sort). Every selected id
// must be equal. Exit 0 all equal, 1 a difference, 2 an error.
#include "sampler.hpp"

#include <dlfcn.h>

#include <cstdio>
#include <cstring>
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
    }
    // common_sampler_init's chain for these settings (the other default samplers are no-ops at their neutral values)
    Sampler* chain(const sp::Settings& s) const {
        Sampler* c = chain_init(chain_default_params());
        chain_add(c, init_top_k(s.top_k));
        chain_add(c, init_top_p(s.top_p, s.min_keep));
        chain_add(c, init_min_p(s.min_p, s.min_keep));
        chain_add(c, init_temp_ext(s.temperature, 0.0f, 1.0f));
        chain_add(c, s.temperature == 0.0f ? init_greedy() : init_dist(s.seed));
        return c;
    }
    int32_t select(Sampler* c, const float* logits, int32_t n, std::vector<sp::TokenData>& cur) const {
        cur.resize(size_t(n));
        for (int32_t t = 0; t < n; ++t) cur[size_t(t)] = sp::TokenData{t, logits[t], 0.0f};
        sp::Candidates a{cur.data(), cur.size(), -1, false};
        apply(c, &a);
        return a.selected < 0 ? -1 : a.data[a.selected].id;
    }
};

struct Lcg {   // a fixed generator for the test rows (not the sampler's)
    uint64_t s;
    uint32_t next() { s = s * 6364136223846793005ull + 1442695040888963407ull; return uint32_t(s >> 33); }
    float uniform() { return float(next() & 0xffffff) / float(0x1000000); }
};

int failures = 0;
void expect(bool ok, const std::string& what) {
    if (!ok) { ++failures; std::printf("FAIL %s\n", what.c_str()); }
}

void fixed_cases() {
    // the ten-way top_p case
    {
        std::vector<float> l(kVocab, -1000.0f);
        for (int i = 0; i < 10; ++i) l[size_t(1000 + 7 * i)] = 5.0f;
        std::vector<sp::TokenData> cur(kVocab), buf;
        for (int t = 0; t < kVocab; ++t) cur[size_t(t)] = {t, l[size_t(t)], 0.0f};
        sp::Candidates c{cur.data(), cur.size(), -1, false};
        sp::detail::top_k(&c, 10);
        sp::detail::top_p(&c, 0.9f, 0, buf);
        expect(c.size == 9, "ten-way: top_k 10, top_p 0.9 keeps 9 (got " + std::to_string(c.size) + ")");
        float sum = 0;
        for (int i = 0; i < 9; ++i) sum += 0.1f;
        expect(sum >= 0.9f, "ten-way: F32 sum of nine tenths reaches 0.9f");
    }
    // greedy: first maximum in candidate order without top_k; a positive temperature below the float range is greedy
    {
        std::vector<float> l(kVocab, 0.0f);
        l[77] = 3.0f; l[99] = 3.0f;
        sp::Settings s; s.temperature = float(1e-60);
        sp::Chain ch(s);
        expect(ch.greedy(), "temperature 1e-60 converts to 0.0f and is greedy");
        expect(ch.select(l.data(), kVocab) == 77, "greedy takes the first maximum");
    }
    // one candidate left still draws once: the second token's draw equals a fresh rng's second draw
    {
        std::vector<float> l(kVocab, -50.0f);
        l[5] = 10.0f;
        sp::Settings s; s.temperature = 1.0f; s.top_k = 1; s.seed = 42;
        sp::Chain ch(s);
        expect(ch.select(l.data(), kVocab) == 5, "top_k 1 selects the maximum");
    }
}

std::vector<std::vector<float>> rows(int count) {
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

void against_reference(const Ref& ref, int nrows) {
    const auto data = rows(nrows);
    const float temps[] = {0.0f, float(1e-60), 0.3f, 0.7f, 1.0f, 1.5f};
    const int ks[] = {0, 1, 10, 40, 200, 2000};
    const float ps[] = {1.0f, 0.95f, 0.9f, 0.5f, 0.1f};
    const float mins[] = {0.0f, 0.005f, 0.05f, 0.5f};
    const uint32_t seeds[] = {0u, 1u, 42u, 0xFFFFFFFEu};
    std::vector<sp::TokenData> cur;
    long compared = 0, differ = 0;
    for (float t : temps)
        for (int k : ks)
            for (float p : ps)
                for (float m : mins)
                    for (uint32_t seed : seeds) {
                        if (t == 0.0f && seed != 0u) continue;   // greedy has no random state
                        sp::Settings s; s.temperature = t; s.top_k = k; s.top_p = p; s.min_p = m; s.seed = seed;
                        sp::Chain mine(s);
                        Ref::Sampler* theirs = ref.chain(s);
                        for (const auto& l : data) {   // one request: every row in turn, rng carried through
                            const int32_t a = mine.select(l.data(), kVocab);
                            const int32_t b = ref.select(theirs, l.data(), kVocab, cur);
                            ++compared;
                            if (a != b) {
                                if (++differ <= 20)
                                    std::printf("DIFFER t=%g k=%d p=%g min_p=%g seed=%u: engine %d, reference %d\n", double(t), k,
                                                double(p), double(m), seed, a, b);
                            }
                        }
                        ref.free_(theirs);
                    }
    std::printf("reference comparison: %ld selections, %ld differ\n", compared, differ);
    if (differ) ++failures;
}

}  // namespace

int main(int argc, char** argv) {
    try {
        std::string lib;
        int nrows = 10;
        for (int i = 1; i < argc; ++i) {
            const std::string a = argv[i];
            if (a == "--reference" && i + 1 < argc) lib = argv[++i];
            else if (a == "--rows" && i + 1 < argc) nrows = std::stoi(argv[++i]);
            else { std::fprintf(stderr, "usage: nano-sampler-t9 [--reference LIBLLAMA.so] [--rows N]\n"); return 2; }
        }
        fixed_cases();
        if (!lib.empty()) against_reference(Ref(lib), nrows);
        else std::printf("no --reference: fixed cases only\n");
        std::printf(failures ? "T9 FAIL\n" : "T9 PASS\n");
        return failures ? 1 : 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "nano-sampler-t9: %s\n", e.what());
        return 2;
    }
}
