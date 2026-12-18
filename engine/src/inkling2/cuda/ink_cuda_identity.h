#pragma once

#include "ink_tail_skip.cuh"

namespace strata::ink {

// Hash resolved entries in expert-id order, never offsets, pointers or an
// on-disk path. Equal host counts can put different experts on the CPU.
template<class Entry>
inline uint64_t ink_placement_hash(const std::vector<Entry>& table, const std::vector<double>& profile) {
    uint64_t h = 1469598103934665603ull;
    auto add = [&](uint64_t x) { h = (h ^ x) * 1099511628211ull; };
    add(table.size());
    for (const auto& e : table) {
        add(e.tier);
        add(e.gu_code);
        add(e.dn_code);
    }
    // Counts can seed later tier swaps even at identical initial placement.
    add(profile.size());
    for (double count : profile) {
        uint64_t bits;
        static_assert(sizeof bits == sizeof count);
        std::memcpy(&bits, &count, sizeof bits);
        add(bits);
    }
    return h ? h : 1;
}

// Host only. A disk entry can survive a restart with the same model and KV layout
// but different rounding, attention kernels, or router. Use the resolved modes
// where the engine chooses them (including --turbo and the cold expert probe).
inline std::string ink_cuda_math_id(bool pf_fa, bool exact_lane, const InkTailCfg& tail) {
    std::string id = pf_fa ? ";pf_fa=1" : ";pf_fa=0";
    id += exact_lane ? ";cold_exact=1" : ";cold_exact=0";
    if (tail.on) {
        // A path cannot identify mutable calibration tables. Refuse disk reuse.
        if (!tail.comp_path.empty() || !tail.hot_path.empty() || !tail.fb_path.empty()) return {};
        char t[192];
        std::snprintf(t, sizeof t, ";tail=%d,%a,%a,%d,%llx,%d,%d,%a,%d", tail.first_rank, tail.thr, tail.cap,
                      tail.renorm, static_cast<unsigned long long>(tail.visit_mask), tail.mode_fb, tail.cold_only, tail.comp_scale, tail.calib);
        id += t;
    }
    // Independent kernel overrides outside the SM120 parts mask. Preserve explicit
    // values with lengths so even a value containing a separator is unambiguous.
    for (const char* name : {
             "STRATA_INK_PROFILE_SEED", "STRATA_INK_Q80_TC", "STRATA_INK_IQ4NL_TC", "STRATA_INK_IQ_TC", "STRATA_INK_IQ_TC_MASK", "STRATA_INK_IQ_TG",
             "STRATA_INK_MOE_V1", "STRATA_INK_5090_PF_ATOMIC", "STRATA_INK_SM120_M1_TC", "STRATA_INK_SM120_MX8_TO_SF4",
             "STRATA_INK_SM120_MACRO_BF16", "STRATA_INK_5060TI_MACRO_BF16", "STRATA_INK_SM120_MOE_FORCE", "STRATA_INK_VIT_PREC"}) {
        if (const char* v = std::getenv(name)) {
            id += ';';
            id += name;
            id += '=' + std::to_string(std::strlen(v)) + ':' + v;
        }
    }
    return id;
}

}  // namespace strata::ink
