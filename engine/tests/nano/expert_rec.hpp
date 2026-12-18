// Expert records of the whole-model oracle (nano-oracle-rec) and their replay (nano-expert-oracle).
//
// DIR/experts.bin is a sequence of records, little-endian, one per MUL_MAT_ID node of a recorded full row:
//   ExpertHeader, then f32 input[in_ne], i32 picks[ids_ne], f32 output[out_ne] (the oracle's plain arithmetic).
// The shapes are the reference's: input [K, 1 or picks, rows], picks [used, rows], output [M, used, rows].
#pragma once

#include <cstdint>

namespace strata::nano {

#pragma pack(push, 1)
struct ExpertHeader {
    char weight[64];          // name of the expert bank, e.g. blk.3.ffn_up_exps.weight
    int32_t row;              // first position of the decode
    int32_t rows;             // positions in the decode (1, or a span's length)
    int64_t in_ne[4];
    int64_t ids_ne[4];
    int64_t out_ne[4];
};
#pragma pack(pop)
static_assert(sizeof(ExpertHeader) == 168);

inline int64_t ne_count(const int64_t ne[4]) { return ne[0] * ne[1] * ne[2] * ne[3]; }

}  // namespace strata::nano
