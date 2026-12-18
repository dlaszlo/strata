// Routed experts of Mistral 5 Nano: geometry, the scalar specification of the oracle's arithmetic, and the placement
// interface (plan R4, step 5; 4.2-4.4 and 5.1 rule 6).
//
// One routed expert is two MXFP4 matrices: up [4096 rows x 768] and down [768 rows x 4096], 1,671,168 bytes each
// (rows of 32-wide blocks, 17 bytes a block: one E8M0 scale, then 16 bytes holding codes j and j + 16 in the low and
// high nibble of byte j). Between them sits the activation relu(16 tanh(x / 16))^2 and its Q8_0 coding.
//
// Production arithmetic (plan item 3) is the reference's block-sum kernel (ggml-cpu/arch/x86/repack.cpp:522-634,
// mxfp4_8x8_q8_0, chosen by the repack buffer): per output, blocks in order,
//     sum = fma(float(isum_b), e8m0_half(w.e_b) * f16(a.d_b), sum)
// where isum_b is the exact integer sum of the block's 32 products. The input is coded once per row with
// quantize_row_q8_0 (ggml-cpu/arch/x86/quants.c:301-353): d = max|x| / 127 stored as F16 (nearest even), codes =
// round-to-nearest-even of x * (127 / max), converted with cvtps_epi32 and packed with signed saturation. A block with
// max below about 3.7e-37 has 127 / max = inf: every code is then the conversion's "integer indefinite" (-128) and d
// is 0, which the scalar specification reproduces (q8_code). Its products are multiplied by a zero scale, so those
// codes never change a sum, but they are part of the codes every device must produce bit for bit.
//
// The scalar *_ref functions are the specification every kernel (AVX2 in experts_cpu.hpp, CUDA in
// experts_cuda.cuh) is tested against; T1 ties them to the expert oracle (nano-expert-oracle) on recorded inputs.
// Compile without fast-math and with -ffp-contract=off (nano-host does both).
#pragma once

#include "fn.hpp"

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace strata::nano::xp {

// ---------------------------------------------------------------- geometry

constexpr int kQK = 32;
constexpr int kIn = 768;                // expert input width (the latent)
constexpr int kHid = 4096;              // expert hidden width
constexpr int kInBlocks = kIn / kQK;    // 24
constexpr int kHidBlocks = kHid / kQK;  // 128
constexpr int kMxBlock = 17;            // bytes of one MXFP4 block
constexpr int kExperts = 512;
constexpr int kUsed = 10;               // experts per token
constexpr size_t kUpRowBytes = size_t(kInBlocks) * kMxBlock;       // 408
constexpr size_t kDownRowBytes = size_t(kHidBlocks) * kMxBlock;    // 2,176
constexpr size_t kMatrixBytes = size_t(kHid) * kUpRowBytes;        // 1,671,168 (up and down alike)
constexpr size_t kExpertBytes = 2 * kMatrixBytes;                  // one full slot: up, then down
static_assert(kMatrixBytes == size_t(kIn) * kDownRowBytes, "up and down matrices have the same size");

struct BlockQ8 {
    uint16_t d;  // F16 bits
    int8_t qs[kQK];
};
static_assert(sizeof(BlockQ8) == 34, "block_q8_0 layout");
constexpr size_t kInCodeBytes = size_t(kInBlocks) * sizeof(BlockQ8);    // 816: the coded latent of one row
constexpr size_t kHidCodeBytes = size_t(kHidBlocks) * sizeof(BlockQ8);  // 4,352: the coded hidden of one expert

// ---------------------------------------------------------------- scalar specification

inline float e8m0_half_ref(uint8_t x) {  // ggml-impl.h ggml_e8m0_to_fp32_half
    const uint32_t bits = x < 2 ? (0x00200000u << x) : (uint32_t(x - 1) << 23);
    float r;
    std::memcpy(&r, &bits, 4);
    return r;
}

inline float f16_to_f32_ref(uint16_t h) {
    const uint32_t sign = uint32_t(h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1f, man = h & 0x3ffu, bits;
    if (exp == 0) {
        if (man == 0) {
            bits = sign;
        } else {  // subnormal: normalise
            int e = -1;
            do { ++e; man <<= 1; } while (!(man & 0x400u));
            bits = sign | uint32_t(127 - 15 - e) << 23 | (man & 0x3ffu) << 13;
        }
    } else if (exp == 31) {
        bits = sign | 0x7f800000u | man << 13;
    } else {
        bits = sign | (exp + 127 - 15) << 23 | man << 13;
    }
    float f;
    std::memcpy(&f, &bits, 4);
    return f;
}

inline uint16_t f32_to_f16_ref(float f) {  // round to nearest even, no hardware help
    uint32_t x;
    std::memcpy(&x, &f, 4);
    const uint16_t sign = uint16_t((x >> 16) & 0x8000u);
    const uint32_t ax = x & 0x7fffffffu;
    if (ax >= 0x7f800000u) return uint16_t(sign | 0x7c00u | (ax > 0x7f800000u ? 0x200u : 0u));
    if (ax >= 0x477ff000u) return uint16_t(sign | 0x7c00u);  // rounds to infinity
    if (ax < 0x38800000u) {                                    // below the smallest normal half: subnormal or zero
        if (ax < 0x33000000u) return sign;                     // below half of the smallest subnormal
        const uint32_t e = ax >> 23, m = (ax & 0x7fffffu) | 0x800000u;
        const int shift = 126 - int(e);
        uint32_t q = m >> shift;
        const uint32_t rem = m & ((1u << shift) - 1), halfway = 1u << (shift - 1);
        if (rem > halfway || (rem == halfway && (q & 1))) ++q;
        return uint16_t(sign | q);
    }
    uint32_t h = ((ax >> 23) - 112) << 10 | (ax >> 13 & 0x3ffu);
    const uint32_t rem = ax & 0x1fffu;
    if (rem > 0x1000u || (rem == 0x1000u && (h & 1))) ++h;  // a carry into the exponent is the right result
    return uint16_t(sign | h);
}

// One code as the reference makes it: _mm256_round_ps(nearest even), _mm256_cvtps_epi32 (NaN or out of range gives
// INT32_MIN), then packs_epi32 and packs_epi16 (signed saturation).
inline int8_t q8_code(float q) {
    int32_t v;
    if (!(std::fabs(q) < 2147483648.0f)) {
        v = INT32_MIN;
    } else {
        v = int32_t(std::nearbyint(q));  // the default rounding mode, nearest even
    }
    v = v < -32768 ? -32768 : (v > 32767 ? 32767 : v);
    return int8_t(v < -128 ? -128 : (v > 127 ? 127 : v));
}

// quantize_row_q8_0 of the reference (nb blocks of 32), for finite inputs (the order in which the vector code
// propagates a NaN through its maximum is not reproduced).
inline void quantize_q8_0_ref(const float* x, BlockQ8* y, int nb) {
    for (int i = 0; i < nb; ++i) {
        float amax = 0.f;
        for (int j = 0; j < kQK; ++j) amax = std::fmax(amax, std::fabs(x[i * kQK + j]));
        y[i].d = f32_to_f16_ref(amax / 127.f);
        const float id = amax != 0.f ? 127.f / amax : 0.f;
        for (int j = 0; j < kQK; ++j) y[i].qs[j] = q8_code(x[i * kQK + j] * id);
    }
}

inline int mx_code(const uint8_t* blk, int j) {  // element j (0..31) of an MXFP4 block (blk[0] = scale)
    static constexpr int8_t kValues[16] = {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12};
    return kValues[j < 16 ? (blk[1 + j] & 0xf) : (blk[1 + j - 16] >> 4)];
}

// Block-sum dot product of one MXFP4 row (nb blocks) with Q8_0 codes.
inline float dot_bs_ref(const uint8_t* row, const BlockQ8* a, int nb) {
    float sum = 0.f;
    for (int b = 0; b < nb; ++b) {
        const uint8_t* blk = row + size_t(b) * kMxBlock;
        int isum = 0;
        for (int j = 0; j < kQK; ++j) isum += mx_code(blk, j) * a[b].qs[j];
        const float scale = e8m0_half_ref(blk[0]) * f16_to_f32_ref(a[b].d);
        sum = std::fma(float(isum), scale, sum);
    }
    return sum;
}

// The activation as the graph builds it (fn::relu2). Skipping tanh for inputs that are not above zero is exact: the
// result is +0 for every such input, NaN included (relu's comparison is false for NaN).
inline float act_ref(float y) { return fn::relu2(y); }

// One expert, the whole chain: up (block-sum), activation, coding, down (block-sum). `up` and `down` are the
// row-major matrices; out gets 768 floats; hid (optional) the 128 coded hidden blocks.
inline void expert_ref(const uint8_t* up, const uint8_t* down, const BlockQ8* latent, float* out, BlockQ8* hid = nullptr) {
    std::vector<float> h(kHid);
    for (int r = 0; r < kHid; ++r) h[r] = act_ref(dot_bs_ref(up + size_t(r) * kUpRowBytes, latent, kInBlocks));
    std::vector<BlockQ8> codes(kHidBlocks);
    quantize_q8_0_ref(h.data(), codes.data(), kHidBlocks);
    for (int r = 0; r < kIn; ++r) out[r] = dot_bs_ref(down + size_t(r) * kDownRowBytes, codes.data(), kHidBlocks);
    if (hid) std::memcpy(hid, codes.data(), kHidCodeBytes);
}

// ---------------------------------------------------------------- placement (plan 5.1 rule 6)

// Expert numbers are 16 bits wide everywhere (Comet's one-byte slot tables would turn 256-511 into 0-255). Every
// expert of a routed block has one of four places:
//   Host   both matrices are computed by the CPU from host memory (a miss)
//   Card0  both matrices on the 4070 (CUDA device 0), in a full slot
//   Card1  both matrices on the 4060 (CUDA device 1), in a full slot
//   Half   half-resident: the up matrix (with the activation and its coding) on a card, in a half slot; the sparse
//          down matrix on the CPU, from the codes the card sends
// A home is one 16-bit word, the same table on every device: bits 15-14 the place, bit 13 the card of a Half
// expert, bits 12-0 the slot (full slots of Card0/Card1, half slots of the Half card). "Everything on the host" is
// the table of zeros.
enum class Place : uint8_t { Host = 0, Card0 = 1, Card1 = 2, Half = 3 };
enum class Exec : uint8_t { Host = 0, Card0 = 1, Card1 = 2 };  // who computes one matrix
using Home = uint16_t;
constexpr int kSlotLimit = 1 << 13;  // slots per pool a home can name

// Throws for a slot outside 0..8191, a card other than 0 or 1, a half-card bit on a non-Half place, or a host home
// with a slot: no index is ever masked into another one.
constexpr Home make_home(Place p, int slot = 0, int half_card = 0) {
    if (slot < 0 || slot >= kSlotLimit) throw std::out_of_range("home: slot " + std::to_string(slot) + " outside 0..8191");
    if (half_card != 0 && half_card != 1) throw std::out_of_range("home: card must be 0 or 1");
    if (half_card && p != Place::Half) throw std::invalid_argument("home: a card bit on a place other than Half");
    if (p == Place::Host && slot != 0) throw std::invalid_argument("home: a host expert has no slot");
    return Home(uint16_t(p) << 14 | uint16_t(half_card) << 13 | uint16_t(slot));
}
constexpr Place home_place(Home h) { return Place(h >> 14); }
constexpr int home_slot(Home h) { return h & (kSlotLimit - 1); }
constexpr int home_half_card(Home h) { return (h >> 13) & 1; }
constexpr Exec up_exec(Home h) {
    return home_place(h) == Place::Card0 ? Exec::Card0
         : home_place(h) == Place::Card1 ? Exec::Card1
         : home_place(h) == Place::Half ? (home_half_card(h) ? Exec::Card1 : Exec::Card0)
                                        : Exec::Host;
}
constexpr Exec down_exec(Home h) {
    return home_place(h) == Place::Card0 ? Exec::Card0 : home_place(h) == Place::Card1 ? Exec::Card1 : Exec::Host;
}

// Homes of every expert of every routed block (index 0..27 in routed order).
class Placement {
public:
    explicit Placement(int blocks) : blocks_(blocks), table_(size_t(blocks) * kExperts, make_home(Place::Host)) {}
    static Placement all_host(int blocks) { return Placement(blocks); }

    int blocks() const { return blocks_; }
    Home at(int b, int e) const { return table_[index(b, e)]; }
    void set(int b, int e, Home h) { table_[index(b, e)] = h; }
    const Home* block(int b) const { return table_.data() + size_t(check_block(b)) * kExperts; }
    const std::vector<Home>& table() const { return table_; }

    // Slots must be unique per pool (full slots per card, half slots per card) and inside the pool's size.
    void validate(int full0, int full1, int half0, int half1) const {
        const int size[4] = {full0, full1, half0, half1};
        std::vector<uint8_t> used[4];
        for (int p = 0; p < 4; ++p) used[p].assign(size_t(size[p] > 0 ? size[p] : 0), 0);
        for (int b = 0; b < blocks_; ++b)
            for (int e = 0; e < kExperts; ++e) {
                const Home h = at(b, e);
                const Place p = home_place(h);
                if (p == Place::Host) {
                    if (h != make_home(Place::Host)) fail("host expert with slot bits", b, e);
                    continue;
                }
                const int pool = p == Place::Card0 ? 0 : p == Place::Card1 ? 1 : 2 + home_half_card(h);
                if (p != Place::Half && home_half_card(h)) fail("full slot with a half-card bit", b, e);
                const int s = home_slot(h);
                if (s >= size[pool]) fail("slot outside its pool", b, e);
                if (used[pool][size_t(s)]++) fail("slot used twice", b, e);
            }
    }

private:
    size_t index(int b, int e) const {
        if (e < 0 || e >= kExperts) throw std::out_of_range("expert number " + std::to_string(e) + " outside 0..511");
        return size_t(check_block(b)) * kExperts + size_t(e);
    }
    int check_block(int b) const {
        if (b < 0 || b >= blocks_) throw std::out_of_range("routed block " + std::to_string(b));
        return b;
    }
    [[noreturn]] static void fail(const char* what, int b, int e) {
        throw std::runtime_error(std::string("placement: ") + what + " (routed block " + std::to_string(b) +
                                 ", expert " + std::to_string(e) + ")");
    }
    int blocks_;
    std::vector<Home> table_;
};

// The work of one routed block for a span of rows: for each executor and each matrix, the (row, rank) pairs it
// computes. Every pair has exactly one executor per matrix; assign() checks that the sets are disjoint and complete.
struct Work {
    struct Item {
        uint16_t row;
        uint8_t rank;
        uint16_t expert;
        Home home;
    };
    std::vector<Item> up[3], down[3];  // index: Exec
};

// picks: rows x 10 expert numbers (the router's order, best first), as the reference's int32 ids.
inline Work assign(const Placement& pl, int b, const int32_t* picks, int rows) {
    Work w;
    std::vector<uint8_t> up_seen(size_t(rows) * kUsed, 0), down_seen(size_t(rows) * kUsed, 0);
    for (int r = 0; r < rows; ++r)
        for (int k = 0; k < kUsed; ++k) {
            const int32_t e = picks[size_t(r) * kUsed + size_t(k)];
            if (e < 0 || e >= kExperts) throw std::out_of_range("pick " + std::to_string(e) + " outside 0..511");
            const Home h = pl.at(b, e);
            const Work::Item it{uint16_t(r), uint8_t(k), uint16_t(e), h};
            w.up[int(up_exec(h))].push_back(it);
            w.down[int(down_exec(h))].push_back(it);
        }
    for (int x = 0; x < 3; ++x) {
        for (const auto& it : w.up[x]) ++up_seen[size_t(it.row) * kUsed + it.rank];
        for (const auto& it : w.down[x]) ++down_seen[size_t(it.row) * kUsed + it.rank];
    }
    for (size_t i = 0; i < up_seen.size(); ++i)
        if (up_seen[i] != 1 || down_seen[i] != 1) throw std::logic_error("assign: a (row, rank) pair without exactly one executor");
    return w;
}

// Host memory of the expert banks: per routed block and expert, the up matrix (row-major) and the down matrix
// (column-major, experts_cpu.hpp; the production form) or row-major (test arms). nullptr where the host holds no
// copy (a fixed slot's expert).
struct HostTier {
    explicit HostTier(int blocks)
        : blocks(blocks), up(size_t(blocks) * kExperts, nullptr), down_cm(size_t(blocks) * kExperts, nullptr),
          down_rm(size_t(blocks) * kExperts, nullptr) {}
    int blocks;
    std::vector<const uint8_t*> up, down_cm, down_rm;
    size_t at(int b, int e) const { return size_t(b) * kExperts + size_t(e); }
};

}  // namespace strata::nano::xp
