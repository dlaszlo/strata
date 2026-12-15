// ink_expert_profile.h - the learned expert profile of the Inkling hot-expert tier, host-only.
//
// The adaptive tier (InkHybridEngine::tier_plan / tier_round) learns which experts the router picks only while the engine runs: it starts from the
// pack's load order and spends its first rounds swapping (SQ-20 on a 4070 Ti Super: 1,953 swaps in 170 rounds, near the cap the whole time). A
// profile keeps what it learned: --expert-profile-save P writes the routed count of every (layer, expert) pair at exit (the decode and verify
// steps, the same counts the tier rounds use), --expert-profile P places the experts by those counts at load (most picked first, ties in the
// pack's order) and gives the tier's usage a start that matches them. Placement only: with the copy-in lane (STRATA_INK_EXACT=1, or the launch
// probe's choice) the tokens are the same bits wherever an expert lives; the CPU lane computes the cold experts on the CPU and can differ in rounding.
//
// File: "INKPROF1", uint32 layers, uint32 experts per layer, uint64 the model file's size (a profile of another file is ignored), then one
// float64 count per pair, layer by layer. Saving with the same path as --expert-profile adds this run's counts to the loaded ones.
#pragma once

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace ink2 {

struct InkExpertProfile {
    static constexpr char kMagic[8] = {'I', 'N', 'K', 'P', 'R', 'O', 'F', '1'};
    uint32_t layers = 0, experts = 0;
    uint64_t model_bytes = 0;
    std::vector<double> cnt;   // [layers * experts], key = layer * experts + expert id

    bool empty() const { return cnt.empty(); }
    double total() const {
        double t = 0.0;
        for (double c : cnt) t += c;
        return t;
    }
    bool matches(uint32_t l, uint32_t e, uint64_t bytes) const { return !cnt.empty() && layers == l && experts == e && model_bytes == bytes; }

    bool load(const std::string& path, std::string& err) {
        cnt.clear();
        FILE* f = std::fopen(path.c_str(), "rb");
        if (!f) { err = "cannot open"; return false; }
        char magic[8] = {};
        uint32_t hdr[2] = {};
        uint64_t mb = 0;
        bool ok = std::fread(magic, 1, 8, f) == 8 && std::memcmp(magic, kMagic, 8) == 0 && std::fread(hdr, 4, 2, f) == 2 && std::fread(&mb, 8, 1, f) == 1 &&
                  hdr[0] > 0 && hdr[0] <= 512 && hdr[1] > 0 && hdr[1] <= 4096;
        if (ok) {
            std::vector<double> c((size_t)hdr[0] * hdr[1]);
            ok = std::fread(c.data(), sizeof(double), c.size(), f) == c.size();
            for (double v : c) ok = ok && v >= 0.0 && v < 1e18;
            if (ok) { layers = hdr[0]; experts = hdr[1]; model_bytes = mb; cnt.swap(c); }
        }
        std::fclose(f);
        if (!ok) err = "not an Inkling expert profile (INKPROF1), or a damaged one";
        return ok;
    }

    // Written to PATH.tmp and renamed, so a reader never sees half a file.
    bool save(const std::string& path, std::string& err) const {
        const std::string tmp = path + ".tmp";
        FILE* f = std::fopen(tmp.c_str(), "wb");
        if (!f) { err = "cannot create " + tmp; return false; }
        const uint32_t hdr[2] = {layers, experts};
        bool ok = std::fwrite(kMagic, 1, 8, f) == 8 && std::fwrite(hdr, 4, 2, f) == 2 && std::fwrite(&model_bytes, 8, 1, f) == 1 &&
                  std::fwrite(cnt.data(), sizeof(double), cnt.size(), f) == cnt.size();
        ok = (std::fclose(f) == 0) && ok;
        if (ok && std::rename(tmp.c_str(), path.c_str()) != 0) { ok = false; std::remove(tmp.c_str()); }
        if (!ok) err = "cannot write " + path;
        return ok;
    }
};

// Reorder a load order (entries = directory indices) by the profile's counts, most picked first; the stable sort keeps the pack's order between
// equal counts (the experts a profile never saw stay in the pack's order, behind the ones it saw).
template <class Idx, class KeyOf>
inline void ink_profile_reorder(std::vector<Idx>& order, const std::vector<double>& cnt, KeyOf key_of) {
    std::stable_sort(order.begin(), order.end(), [&](Idx a, Idx b) {
        const size_t ka = (size_t)key_of(a), kb = (size_t)key_of(b);
        const double ca = ka < cnt.size() ? cnt[ka] : 0.0, cb = kb < cnt.size() ? cnt[kb] : 0.0;
        return ca > cb;
    });
}

// The tier's usage an expert would have in steady state if the router picked it as often as the profile says: per visit of its layer the expert
// is picked cnt / (picks of the layer / top_k) of the time, the layer runs visits_of(layer) times a token, a round adds `rows` tokens and then
// multiplies the usage by `decay`, so the usage just before a round settles at rate * rows / (1 - decay).
template <class VisitsOf>
inline std::vector<float> ink_profile_usage(const InkExpertProfile& p, int top_k, int rows, float decay, VisitsOf visits_of) {
    std::vector<float> u(p.cnt.size(), 0.0f);
    if (p.empty() || top_k <= 0 || rows <= 0 || !(decay < 1.0f)) return u;
    for (uint32_t l = 0; l < p.layers; ++l) {
        double layer_picks = 0.0;
        for (uint32_t e = 0; e < p.experts; ++e) layer_picks += p.cnt[(size_t)l * p.experts + e];
        if (layer_picks <= 0.0) continue;
        const double visits = layer_picks / (double)top_k;
        for (uint32_t e = 0; e < p.experts; ++e) {
            const size_t k = (size_t)l * p.experts + e;
            const double per_token = p.cnt[k] / visits * (double)visits_of((int)l);
            u[k] = (float)(per_token * (double)rows / (1.0 - (double)decay));
        }
    }
    return u;
}

}  // namespace ink2
