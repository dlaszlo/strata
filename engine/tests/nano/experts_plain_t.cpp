// nano-experts-plain: the plain card experts (experts_plain.cuh, launch_plain_experts / launch_plain_down) against the
// CPU control's plain arithmetic (xp::cpu::Options::plain_avx2, the AVX2 MXFP4 x Q8_0 dot), bit for bit, on
// synthetic banks. Not registered with ctest: it needs a card. It takes the shared GPU lock gpu.lock first (or
// --lock-fd FD, a descriptor the caller holds on it), never the model.
//
//   nano-experts-plain [--device D] [--lock-fd FD]
//
// Cases, each run for card role 0 and card role 1 on the one device:
//   mixed     a block with host, Card0, Card1 and Half homes (both half cards): the card's own full pairs equal the
//             host's plain run (raw up sums, hidden codes, results); every other pair keeps the poison bytes; a half
//             pair of this card gets the NaN scale marker in half_out; the same with half_out null
//   moderate  scales 2^-28 .. 2^-5 only (no infinity anywhere), so every value is compared as a number
//   extreme   E8M0 bytes 0, 1, 2, 254, 255 and F16 input scales 0, subnormal, 65504 and infinity (NaN only equal to
//             NaN)
//   wrap      input codes of -128 against negative weights (_mm256_sign_epi8 keeps -128: -128 |v|, not +128 |v|)
//   down      the down product alone from given codes (with -128 codes and extreme scales) against the dot directly
//
// Exit 0: all equal; 1: a difference or a CUDA error; 2: usage; 77: no CUDA device.
#include "experts.hpp"
#include "experts_cpu.hpp"
#include "experts_plain_card.hpp"
#include "run_guard.hpp"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <map>
#include <random>
#include <string>
#include <vector>

using namespace strata::nano;
using namespace strata::nano::xp;

namespace {

int failures = 0;
#define CHECK(c, ...)                                                    \
    do {                                                                 \
        if (!(c)) {                                                      \
            ++failures;                                                  \
            std::printf("FAIL %s:%d: ", __FILE__, __LINE__);             \
            std::printf(__VA_ARGS__);                                    \
            std::printf("\n");                                           \
        }                                                                \
    } while (0)

int device = 0;
constexpr int kBlock = 27;

bool same_floats(const float* a, const float* b, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        uint32_t x, y;
        std::memcpy(&x, a + i, 4);
        std::memcpy(&y, b + i, 4);
        if (x != y && !(std::isnan(a[i]) && std::isnan(b[i]))) return false;
    }
    return true;
}
bool all_poison(const void* p, size_t n) {
    const auto* b = static_cast<const uint8_t*>(p);
    for (size_t i = 0; i < n; ++i)
        if (b[i] != plain_card::kPoison) return false;
    return true;
}

enum class Scales { Moderate, Extreme };

std::vector<uint8_t> matrix(uint64_t seed, Scales s) {
    std::mt19937_64 g(seed);
    std::vector<uint8_t> m(kMatrixBytes);
    for (auto& x : m) x = uint8_t(g());
    for (size_t b = 0; b < m.size(); b += kMxBlock) {
        const uint64_t r = g() % 100;
        if (s == Scales::Extreme && r < 5) m[b] = uint8_t(r == 0 ? 0 : r == 1 ? 1 : r == 2 ? 2 : r == 3 ? 254 : 255);
        else m[b] = uint8_t(100 + g() % 24);
    }
    return m;
}

std::vector<BlockQ8> coded(int blocks, uint64_t seed, Scales s, bool wrap) {
    std::mt19937_64 g(seed);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<float> x(size_t(blocks) * kQK);
    for (auto& v : x) v = nd(g);
    std::vector<BlockQ8> out(static_cast<size_t>(blocks));
    quantize_q8_0_ref(x.data(), out.data(), blocks);
    for (int b = 0; b < blocks; ++b) {
        BlockQ8& q = out[size_t(b)];
        const uint64_t r = g() % 100;
        if (s == Scales::Extreme && r < 8) {
            static const uint16_t d[] = {0x0000, 0x0001, 0x03FF, 0x7BFF, 0x7C00, 0x8001, 0xFBFF, 0x0400};
            q.d = d[r];
        }
        if (wrap && (b % 3 == 0 || r < 20))
            for (int j = 0; j < kQK; ++j)
                if (g() % 2) q.qs[j] = -128;
    }
    return out;
}

struct Fixture {
    int rows = 4;
    std::vector<int32_t> picks;
    Placement pl{28};
    std::map<int, std::vector<uint8_t>> up, down;
    std::vector<BlockQ8> latent;
};

Fixture make(Scales s, bool wrap, uint64_t seed) {
    Fixture f;
    f.picks = {3, 9, 0, 17, 1, 2, 4, 5, 6, 7,
               17, 1, 3, 8, 9, 10, 11, 12, 13, 0,
               9, 8, 7, 6, 5, 4, 3, 2, 1, 14,
               15, 14, 13, 12, 11, 10, 2, 0, 16, 17};
    // homes: 1, 3, 5, 7, 9, 11 Card0; 2, 4, 6, 8, 10, 12 Card1; 13 half on card 0, 14 half on card 1; the rest host
    for (int e = 1; e <= 12; ++e) f.pl.set(kBlock, e, make_home(e % 2 ? Place::Card0 : Place::Card1, 12 - e));
    f.pl.set(kBlock, 13, make_home(Place::Half, 0, 0));
    f.pl.set(kBlock, 14, make_home(Place::Half, 1, 1));
    for (int e = 0; e <= 17; ++e) {
        f.up[e] = matrix(seed + 2 * e, s);
        f.down[e] = matrix(seed + 2 * e + 1, s);
    }
    f.latent = coded(f.rows * kInBlocks, seed + 1000, s, wrap);
    return f;
}

// The CPU control's plain run with every pair on the host: raw up sums, hidden codes and results of all pairs.
struct Reference {
    std::vector<float> raw, out;
    std::vector<BlockQ8> hid;
};
Reference reference(const Fixture& f) {
    HostTier tier(28);
    for (const auto& [e, m] : f.up) tier.up[tier.at(kBlock, e)] = m.data();
    for (const auto& [e, m] : f.down) tier.down_rm[tier.at(kBlock, e)] = m.data();
    const size_t pairs = size_t(f.rows) * kUsed;
    Reference r;
    r.raw.assign(pairs * kHid, 0.f);
    r.out.assign(pairs * kIn, 0.f);
    r.hid.assign(pairs * kHidBlocks, BlockQ8{});
    const Placement all = Placement::all_host(28);
    const Work work = assign(all, kBlock, f.picks.data(), f.rows);
    cpu::CpuExperts host(2);
    host.run(work, tier, kBlock, f.rows, f.latent.data(), nullptr, r.out.data(), r.hid.data(), cpu::Options::plain_avx2(),
             r.raw.data());
    return r;
}

// The bank of one card role: slot s of Place Card<card> holds that expert's up and down matrices.
std::vector<uint8_t> bank(const Fixture& f, int card, int& slots) {
    slots = 1;
    for (int e = 0; e < kExperts; ++e) {
        const Home h = f.pl.at(kBlock, e);
        if (int(home_place(h)) == 1 + card) slots = std::max(slots, home_slot(h) + 1);
    }
    std::vector<uint8_t> b(size_t(slots) * kExpertBytes, 0);
    for (int e = 0; e < kExperts; ++e) {
        const Home h = f.pl.at(kBlock, e);
        if (int(home_place(h)) != 1 + card) continue;
        uint8_t* slot = b.data() + size_t(home_slot(h)) * kExpertBytes;
        std::memcpy(slot, f.up.at(e).data(), kMatrixBytes);
        std::memcpy(slot + kMatrixBytes, f.down.at(e).data(), kMatrixBytes);
    }
    return b;
}

void compare(const char* name, const Fixture& f, const Reference& ref, int card, bool with_half) {
    int slots = 0;
    const auto full = bank(f, card, slots);
    const size_t pairs = size_t(f.rows) * kUsed;
    std::vector<BlockQ8> hid(pairs * kHidBlocks), half(pairs * kHidBlocks);
    std::vector<float> out(pairs * kIn), dump(pairs * kHid);
    const std::string err = plain_card::run(device, card, full.data(), slots, f.pl.block(kBlock), f.picks.data(), f.rows,
                                            reinterpret_cast<const uint8_t*>(f.latent.data()),
                                            reinterpret_cast<uint8_t*>(hid.data()),
                                            with_half ? reinterpret_cast<uint8_t*>(half.data()) : nullptr, out.data(),
                                            dump.data(), false);
    CHECK(err.empty(), "%s card %d: %s", name, card, err.c_str());
    if (!err.empty()) return;
    int own = 0, marked = 0;
    for (size_t p = 0; p < pairs; ++p) {
        const Home h = f.pl.at(kBlock, f.picks[p]);
        const bool mine = int(home_place(h)) == 1 + card;
        const bool half_mine = home_place(h) == Place::Half && home_half_card(h) == card;
        const float* d = dump.data() + p * kHid;
        const BlockQ8* c = hid.data() + p * kHidBlocks;
        const float* o = out.data() + p * kIn;
        if (mine) {
            ++own;
            CHECK(same_floats(d, ref.raw.data() + p * kHid, kHid), "%s card %d pair %zu: raw up sums", name, card, p);
            CHECK(std::memcmp(c, ref.hid.data() + p * kHidBlocks, kHidCodeBytes) == 0, "%s card %d pair %zu: hidden codes",
                  name, card, p);
            CHECK(same_floats(o, ref.out.data() + p * kIn, kIn), "%s card %d pair %zu: results", name, card, p);
        } else {
            CHECK(all_poison(d, kHid * 4) && all_poison(c, kHidCodeBytes) && all_poison(o, kIn * 4),
                  "%s card %d pair %zu: a pair of another executor was written", name, card, p);
        }
        if (!with_half) continue;
        const BlockQ8* hb = half.data() + p * kHidBlocks;
        bool ok = true;
        for (int b = 0; b < kHidBlocks; ++b) {
            if (half_mine) ok &= hb[b].d == 0x7E00 && all_poison(hb[b].qs, kQK);
            else ok &= all_poison(&hb[b], sizeof(BlockQ8));
        }
        marked += half_mine;
        CHECK(ok, "%s card %d pair %zu: half_out %s", name, card, p, half_mine ? "marker missing" : "written");
    }
    CHECK(own > 0 && (!with_half || marked > 0), "%s card %d: the fixture must give the card full and half pairs", name, card);
}

void run_case(const char* name, Scales s, bool wrap, uint64_t seed) {
    const Fixture f = make(s, wrap, seed);
    const Reference ref = reference(f);
    for (int card = 0; card < 2; ++card) {
        compare(name, f, ref, card, true);
        compare(name, f, ref, card, false);
    }
}

// The down product alone from given codes, against the AVX2 dot itself (codes with -128 and extreme scales).
// Compare the single-input CPU path to independent AVX2 dots. Exercise a nonzero
// starting row and partial groups as well as exceptional codes and scales.
template <int Width>
void check_cpu_rows() {
    constexpr int nb = Width / kQK, stride = nb * kMxBlock;
    std::mt19937 rng(Width);
    const auto dot = cpu::Options::plain_avx2().plain_dot;
    std::vector<uint8_t> weights(20 * stride);
    BlockQ8 a[nb];
    for (int test = 0; test < 128; ++test) {
        for (auto& b : weights) b = uint8_t(rng());
        for (auto& b : a) {
            b.d = uint16_t(rng() % 0x7c00);
            for (auto& y : b.qs) y = int8_t(int(rng() % (Width == kIn ? 255 : 128)) - (Width == kIn ? 127 : 0));
        }
        constexpr uint16_t scales[] = {0, 1, 0x8000, 0x7bff, 0x7c00, 0x7e01};
        if (test < 6) a[0].d = scales[test];
        if (test == 6) a[0].qs[1] = -128;
        if (test == 7) a[0].qs[1] = -1;
        const int n = (test % 9 == 8 ? 15 : 16);
        float got[16], ref[16];
        cpu::plain_eight<Width>(dot, weights.data(), 3, 3 + n, a, got);
        for (int i = 0; i < n; ++i) dot(Width, ref + i, weights.data() + (3 + i) * stride, a);
        CHECK(!std::memcmp(ref, got, n * sizeof(float)), "CPU width %d test %d", Width, test);
    }
}

void down_case(uint64_t seed) {
    Fixture f = make(Scales::Extreme, false, seed);
    const size_t pairs = size_t(f.rows) * kUsed;
    const auto codes = coded(int(pairs) * kHidBlocks, seed + 7, Scales::Extreme, true);
    const auto dot = cpu::Options::plain_avx2().plain_dot;
    for (int card = 0; card < 2; ++card) {
        int slots = 0;
        const auto full = bank(f, card, slots);
        std::vector<BlockQ8> hid = codes;
        std::vector<float> out(pairs * kIn);
        const std::string err = plain_card::run(device, card, full.data(), slots, f.pl.block(kBlock), f.picks.data(),
                                                f.rows, reinterpret_cast<const uint8_t*>(f.latent.data()),
                                                reinterpret_cast<uint8_t*>(hid.data()), nullptr, out.data(), nullptr, true);
        CHECK(err.empty(), "down card %d: %s", card, err.c_str());
        if (!err.empty()) continue;
        for (size_t p = 0; p < pairs; ++p) {
            const int e = f.picks[p];
            const float* o = out.data() + p * kIn;
            if (int(home_place(f.pl.at(kBlock, e))) != 1 + card) {
                CHECK(all_poison(o, kIn * 4), "down card %d pair %zu: written", card, p);
                continue;
            }
            std::vector<float> want(kIn);
            for (int r = 0; r < kIn; ++r) dot(kHid, &want[size_t(r)], f.down.at(e).data() + size_t(r) * kDownRowBytes, codes.data() + p * kHidBlocks);
            CHECK(same_floats(o, want.data(), kIn), "down card %d pair %zu: results", card, p);
        }
    }
}

}  // namespace

int main(int argc, char** argv) {
    const char* lock_fd = nullptr;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--device" && i + 1 < argc) device = std::atoi(argv[++i]);
        else if (a == "--lock-fd" && i + 1 < argc) lock_fd = argv[++i];
        else {
            std::fprintf(stderr, "usage: nano-experts-plain [--device D] [--lock-fd FD]\n");
            return 2;
        }
    }
    try {
        testing::RuntimeLock gpu("gpu.lock", lock_fd);
        if (device < 0 || device >= plain_card::device_count()) {
            std::printf("nano-experts-plain: no CUDA device %d\n", device);
            return 77;
        }
        check_cpu_rows<kIn>();
        check_cpu_rows<kHid>();
        run_case("mixed", Scales::Extreme, false, 100);
        run_case("moderate", Scales::Moderate, false, 200);
        run_case("extreme", Scales::Extreme, false, 300);
        run_case("wrap", Scales::Moderate, true, 400);
        down_case(500);
    } catch (const std::exception& e) {
        std::printf("nano-experts-plain: %s\n", e.what());
        return 1;
    }
    std::printf("nano-experts-plain: %d failures\n", failures);
    return failures ? 1 : 0;
}
