// hy4_placement.h - the order in which Hy4 experts claim the fast tiers (primary VRAM, peer VRAM, adaptive VRAM slots, host RAM; the rest
// stays on the SSD), and the learned profile that can replace it.
//
// Default order (no profile): the pack's directory order, rank-major: rank 0 of every MoE layer, then rank 1 of every layer, and so on. Every
// layer gets the same number of ranks in every tier.
//
// --expert-profile P: P is a Strata expert profile (the STRP format of tools/make_profile.py and the Strata engine's --expert-profile-save):
// (layer, expert) pairs ranked best first. Its pairs go first, in its order; pairs it does not name follow in the default order. The tiers fill
// in that order, so a layer whose experts the work uses more gets more of the fast tiers. The CPU and the GPU expert kernels round
// differently, so a placement other than the default changes greedy output (opt-in, off by default).
//
// --expert-profile-save P: decode steps count, per (layer, expert), the steps that routed at least one row to the expert (an expert's body
// is read once per step however many rows of the step use it, so this counts the reads a fast tier saves). The saved ranking is by that
// count, ties by the loaded profile's order (or the default). Only the layers whose routing comes back to the host are counted (every layer
// with experts outside the cards); when a layer had none, no profile is written, as its experts would rank last.
#pragma once

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <string>
#include <system_error>
#include <utility>
#include <vector>

namespace hy4 {

// pairs (layer, expert) in rank order. false + err when the file is not a version 1 STRP profile of nl x ne.
inline bool read_strp_profile(const std::string& path, int nl, int ne, std::vector<std::pair<int, int>>& ranked, std::string& err) {
    std::FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) { err = "cannot open expert profile " + path; return false; }
    char magic[4] = {};
    uint32_t hdr[5] = {};
    const bool head = std::fread(magic, 1, 4, f) == 4 && std::fread(hdr, 4, 5, f) == 5;
    if (!head || std::memcmp(magic, "STRP", 4) != 0) { std::fclose(f); err = path + " is not a Strata expert profile (STRP)"; return false; }
    if (hdr[0] != 1) { std::fclose(f); err = path + " is a version " + std::to_string(hdr[0]) + " profile; this engine reads version 1"; return false; }
    if ((int)hdr[1] != nl || (int)hdr[2] != ne) {
        std::fclose(f);
        err = path + " is a " + std::to_string(hdr[1]) + "x" + std::to_string(hdr[2]) + " profile; this model has " + std::to_string(nl) + "x" + std::to_string(ne);
        return false;
    }
    if (hdr[4] > hdr[3] || hdr[4] > (uint32_t)nl * (uint32_t)ne) { std::fclose(f); err = path + ": more ranked pairs than slots"; return false; }
    std::vector<uint16_t> raw((size_t)hdr[4] * 2);
    const bool body = raw.empty() || std::fread(raw.data(), 2, raw.size(), f) == raw.size();
    std::fclose(f);
    if (!body) { err = path + ": the ranked list is truncated"; return false; }
    ranked.clear();
    ranked.reserve(hdr[4]);
    for (size_t i = 0; i < hdr[4]; ++i) {
        const int l = raw[2 * i], e = raw[2 * i + 1];
        if (l >= nl || e >= ne) { err = path + ": pair " + std::to_string(i) + " is out of range"; return false; }
        ranked.push_back({l, e});
    }
    return true;
}

// the same format as write_expert_profile of the Strata engine: header, the pairs, then a per-layer table of each pair's rank (-1: unranked);
// written to P.tmp and renamed over P
inline bool write_strp_profile(const std::string& path, int nl, int ne, const std::vector<std::pair<int, int>>& ranked, std::string& err) {
    std::vector<int32_t> table((size_t)nl * ne, -1);
    std::vector<uint16_t> pairs;
    pairs.reserve(ranked.size() * 2);
    for (size_t r = 0; r < ranked.size(); ++r) {
        const int l = ranked[r].first, e = ranked[r].second;
        if (l < 0 || l >= nl || e < 0 || e >= ne) { err = "a ranked pair is out of range"; return false; }
        table[(size_t)l * ne + e] = (int32_t)r;
        pairs.push_back((uint16_t)l);
        pairs.push_back((uint16_t)e);
    }
    const uint32_t hdr[5] = {1u, (uint32_t)nl, (uint32_t)ne, (uint32_t)ranked.size(), (uint32_t)ranked.size()};
    const std::string tmp = path + ".tmp";
    std::FILE* f = std::fopen(tmp.c_str(), "wb");
    if (!f) { err = "cannot create " + tmp; return false; }
    bool ok = std::fwrite("STRP", 1, 4, f) == 4 && std::fwrite(hdr, 4, 5, f) == 5 &&
              (pairs.empty() || std::fwrite(pairs.data(), 2, pairs.size(), f) == pairs.size()) &&
              std::fwrite(table.data(), 4, table.size(), f) == table.size();
    ok = (std::fclose(f) == 0) && ok;
    std::error_code ec;
    if (ok) std::filesystem::rename(tmp, path, ec);
    if (!ok || ec) {
        std::filesystem::remove(tmp, ec);
        err = "cannot write " + path;
        return false;
    }
    return true;
}

// The placement order as directory indices (layer * 512 + rank within the layer, the pack's order). rank_of_expert[l * ne + e] is the
// directory rank of expert e in layer l. Default: rank-major. With profile pairs: those first, then the rest in the default order.
inline std::vector<uint32_t> placement_order(int nl, int ne, const std::vector<int>& rank_of_expert, const std::vector<std::pair<int, int>>* profile) {
    const size_t n = (size_t)nl * ne;
    std::vector<uint32_t> order;
    order.reserve(n);
    std::vector<uint8_t> taken(n, 0);
    if (profile)
        for (const auto& pe : *profile) {
            const size_t gi = (size_t)pe.first * ne + pe.second;
            const int r = rank_of_expert[gi];
            if (r < 0 || r >= ne) continue;
            const uint32_t di = (uint32_t)(pe.first * ne + r);
            if (taken[di]) continue;
            taken[di] = 1;
            order.push_back(di);
        }
    for (int r = 0; r < ne; ++r)
        for (int l = 0; l < nl; ++l) {
            const uint32_t di = (uint32_t)(l * ne + r);
            if (!taken[di]) order.push_back(di);
        }
    return order;
}

// The ranking to save: by heat (decode steps that used the pair) descending, ties by prior_pos (the place in the order the run started from).
inline std::vector<std::pair<int, int>> rank_by_heat(int nl, int ne, const std::vector<uint64_t>& heat, const std::vector<int>& prior_pos) {
    std::vector<int> idx((size_t)nl * ne);
    for (size_t i = 0; i < idx.size(); ++i) idx[i] = (int)i;
    std::stable_sort(idx.begin(), idx.end(), [&](int a, int b) {
        if (heat[a] != heat[b]) return heat[a] > heat[b];
        return prior_pos[a] < prior_pos[b];
    });
    std::vector<std::pair<int, int>> ranked;
    ranked.reserve(idx.size());
    for (int i : idx) ranked.push_back({i / ne, i % ne});
    return ranked;
}

}  // namespace hy4
