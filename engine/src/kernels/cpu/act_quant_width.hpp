#pragma once

#include "strata/kernels/cpu/expert.hpp"

#include <cstdio>
#include <cstdlib>

namespace strata::kernels::cpu {

inline void check_act_quant_width(int n) {
    // The unsigned comparison also rejects negative widths.
    if (static_cast<unsigned>(n) > H || n % QKA != 0) [[unlikely]] {
        std::fprintf(stderr, "strata: invalid activation quantizer width %d; expected a multiple of %d in [0, %d]\n",
                     n, QKA, H);
        std::abort();
    }
}

}  // namespace strata::kernels::cpu
