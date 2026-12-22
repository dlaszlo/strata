// Adapted from llama.cpp ggml/src/{ggml-quants.c,ggml-cpu/arch/x86/quants.c}.
/*
MIT License

Copyright (c) 2023-2026 The ggml authors

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
*/
#include "cpu_experts.hpp"

#include <algorithm>
#include <bitset>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <immintrin.h>
#include <memory>
#include <stdexcept>
#include <unordered_map>
#include <vector>

namespace strata::comet {
namespace {

constexpr int width = 1024;
constexpr int hidden = 2432;
constexpr int blocks = hidden / 32;
constexpr int selected = 22;
constexpr int up_stride = (width / 256) * 144;
constexpr int q5_0 = 6, q8_0 = 8;
constexpr uint64_t up_bytes = uint64_t(hidden)*up_stride;
using Byte = unsigned char;

constexpr uint64_t down_bytes(int type) {
    return uint64_t(width)*blocks*(type == q5_0 ? 22 : 34);
}

inline float half(const Byte* p) {
    uint16_t bits;
    std::memcpy(&bits, p, sizeof(bits));
    return _cvtsh_ss(bits);
}

inline __m256i load(const void* p) {
    return _mm256_loadu_si256(static_cast<const __m256i*>(p));
}

inline float sum4(__m128 x) {
    x = _mm_add_ps(x, _mm_movehl_ps(x, x));
    return _mm_cvtss_f32(_mm_add_ss(x, _mm_movehdup_ps(x)));
}

inline float sum8(__m256 x) {
    return sum4(_mm_add_ps(_mm256_extractf128_ps(x, 1), _mm256_castps256_ps128(x)));
}

// Expanded activation layouts are local to the executor. Keep sums over
// 32 elements and preconvert Q8_0 scales once per expert.
struct LatentBlock {
    __m256i q[8];
    int16_t sums[8];
    float scale;
};

struct HiddenRow {
    __m256i q[blocks];
    float scales[blocks];
};

inline __m256i pack32(const float* x, float mul) {
    auto convert = [mul](const float* p) {
        const auto v = _mm256_mul_ps(_mm256_loadu_ps(p), _mm256_set1_ps(mul));
        return _mm256_cvtps_epi32(_mm256_round_ps(v, _MM_FROUND_TO_NEAREST_INT));
    };
    const auto lo = _mm256_packs_epi32(convert(x), convert(x + 8));
    const auto hi = _mm256_packs_epi32(convert(x + 16), convert(x + 24));
    return _mm256_permutevar8x32_epi32(_mm256_packs_epi16(lo, hi),
                                        _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7));
}

void quantize_latent(const float* x, LatentBlock& y) {
    // Q8_K uses the sign of the first largest-magnitude element.
    float peak = 0;
    for (int i = 0; i < 256; ++i)
        if (std::abs(x[i]) > std::abs(peak)) peak = x[i];
    const float mul = peak ? -127.f / peak : 0;
    y.scale = peak ? 1.f / mul : 0;
    for (int i = 0; i < 8; ++i) {
        y.q[i] = pack32(x + 32*i, mul);
        const auto pairs = _mm256_maddubs_epi16(_mm256_set1_epi8(1), y.q[i]);
        auto s = _mm_add_epi16(_mm256_castsi256_si128(pairs), _mm256_extracti128_si256(pairs, 1));
        s = _mm_hadd_epi16(s, s);
        s = _mm_hadd_epi16(s, s);
        y.sums[i] = _mm_extract_epi16(_mm_hadd_epi16(s, s), 0);
    }
}

inline __m256i add_scaled(__m256i sum, __m256i pairs, __m256i scales, int idx) {
    const auto scale = _mm256_shuffle_epi8(scales, _mm256_set1_epi16(0x0100 + 0x0202*idx));
#if defined(__AVXVNNI__)
    return _mm256_dpwssd_avx_epi32(sum, pairs, scale);
#else
    return _mm256_add_epi32(sum, _mm256_madd_epi16(pairs, scale));
#endif
}

// Decode each Q4_K block once for one or two tokens assigned to the
// same expert. Keep separate FMA chains and the scalar reduction tree.
template<int N>
inline void up_dots(const Byte* row, const LatentBlock* const (&y)[N], float (&out)[N]) {
    __m256 acc[N]{};
    __m128 mins[N]{};
    const auto mask = _mm256_set1_epi8(15);
    for (int b = 0; b < width / 256; ++b, row += 144) {
        // Q4_K stores eight 6-bit scales and eight 6-bit minima in 12 bytes.
        uint32_t u[3];
        std::memcpy(u, row + 4, sizeof(u));
        const auto unpack = [](uint32_t a, uint32_t tail) {
            return _mm_set_epi32(0, 0, (tail & 0x0f0f0f0f) | ((a >> 2) & 0x30303030), a & 0x3f3f3f3f);
        };
        const auto scales = _mm256_broadcastsi128_si256(_mm_cvtepu8_epi16(unpack(u[0], u[2])));
        const auto m = _mm_cvtepu8_epi16(unpack(u[1], u[2] >> 4));
        const float minimum = half(row + 2);
        for (int k = 0; k < N; ++k) {
            const auto sums = _mm_loadu_si128(reinterpret_cast<const __m128i*>(y[k][b].sums));
            mins[k] = _mm_fmadd_ps(_mm_set1_ps(-y[k][b].scale * minimum),
                                   _mm_cvtepi32_ps(_mm_madd_epi16(m, sums)), mins[k]);
        }
        __m256i sum[N]{};
        for (int j = 0; j < 4; ++j) {
            const auto v = load(row + 16 + 32*j);
            const auto lo = _mm256_and_si256(v, mask);
            const auto hi = _mm256_and_si256(_mm256_srli_epi16(v, 4), mask);
            for (int k = 0; k < N; ++k) {
                sum[k] = add_scaled(sum[k], _mm256_maddubs_epi16(lo, y[k][b].q[2*j]), scales, 2*j);
                sum[k] = add_scaled(sum[k], _mm256_maddubs_epi16(hi, y[k][b].q[2*j+1]), scales, 2*j+1);
            }
        }
        const float factor = half(row);
        for (int k = 0; k < N; ++k)
            acc[k] = _mm256_fmadd_ps(_mm256_set1_ps(y[k][b].scale * factor), _mm256_cvtepi32_ps(sum[k]), acc[k]);
    }
    for (int k = 0; k < N; ++k) out[k] = sum8(acc[k]) + sum4(mins[k]);
}

inline float up_dot(const Byte* row, const LatentBlock* y) {
    const LatentBlock* input[] = {y};
    float out[1];
    up_dots(row, input, out);
    return out[0];
}

inline __m256i unpack_q5(const Byte* p) {
    const auto packed = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p + 6));
    const auto both = _mm256_set_m128i(_mm_srli_epi16(packed, 4), packed);
    const auto low = _mm256_and_si256(both, _mm256_set1_epi8(15));
    int bits;
    std::memcpy(&bits, p + 2, sizeof(bits));
    const auto bytes = _mm256_shuffle_epi8(_mm256_set1_epi32(bits),
        _mm256_set_epi64x(0x0303030303030303, 0x0202020202020202, 0x0101010101010101, 0));
    const auto high = _mm256_and_si256(bytes, _mm256_set1_epi64x(0x8040201008040201ULL));
    const auto neg = _mm256_cmpeq_epi8(high, _mm256_setzero_si256());
    return _mm256_or_si256(low, _mm256_and_si256(neg, _mm256_set1_epi8(-16)));
}

inline void store_hidden(HiddenRow& y, int block, const float* values) {
    float peak = 0;
    for (int i = 0; i < 32; ++i) peak = std::max(peak, values[i]);
    y.scales[block] = _cvtsh_ss(_cvtss_sh(peak / 127.f, _MM_FROUND_TO_NEAREST_INT));
    y.q[block] = pack32(values, peak ? 127.f / peak : 0);
}

// A tile contains at most one occurrence per token for each routed expert.
// Split repeated IDs into additional groups if the caller supplies duplicates.
struct Group {
    int id, count;
    int slot[max_expert_tokens];
};

// Diagnostic only. One set of counters per calling thread, outside the
// OpenMP region. Count a column once per distinct expert in a tile, even
// when several tokens selected it. Never retain or print activation data.
struct ColumnStats {
    struct Bin {
        unsigned long long groups{}, zeros{}, pairs{}, quads{}, empty_blocks{};
    } bins[2][2][max_expert_tokens+1]{};

    void add(bool batch, int type, const HiddenRow* rows, int n, const int* slots) {
        auto& b = bins[batch][type == q8_0][n];
        ++b.groups;
        for (int j = 0; j < blocks; ++j) {
            __m256i active = rows[slots[0]].q[j];
            for (int k = 1; k < n; ++k)
                active = _mm256_or_si256(active, rows[slots[k]].q[j]);
            const uint32_t z = _mm256_movemask_epi8(_mm256_cmpeq_epi8(active, _mm256_setzero_si256()));
            const uint32_t pairs = z & (z >> 1);
            b.zeros += __builtin_popcount(z);
            b.pairs += __builtin_popcount(pairs & 0x55555555u);
            b.quads += __builtin_popcount(pairs & (pairs >> 2) & 0x11111111u);
            b.empty_blocks += z == UINT32_MAX;
        }
    }

    ~ColumnStats() {
        for (int batch = 0; batch < 2; ++batch)
            for (int fmt = 0; fmt < 2; ++fmt)
                for (int n = 1; n <= max_expert_tokens; ++n) {
                    const auto& b = bins[batch][fmt][n];
                    if (b.groups)
                        std::fprintf(stderr, "comet_columns batch=%d type=%d rows=%d groups=%llu zeros=%llu pairs=%llu quads=%llu empty_blocks=%llu\n",
                                     batch, fmt ? q8_0 : q5_0, n, b.groups, b.zeros, b.pairs, b.quads, b.empty_blocks);
                }
    }
};

ColumnStats* column_stats() {
    static const bool enabled = [] {
        const char* s = std::getenv("STRATA_COMET_COUNT_COLUMNS");
        return s && std::strcmp(s, "1") == 0;
    }();
    if (!enabled) return nullptr;
    thread_local ColumnStats stats;
    return &stats;
}

template<bool Q5, int Capacity = 1>
void down_rows(const Byte* matrix, const HiddenRow* rows, float* out, const Group* group = nullptr) {
    constexpr int stride = Q5 ? 22 : 34;
    // The usual MTP windows are short. A constant count lets the
    // compiler keep every FMA chain in a register across the block loop.
    const int count = Capacity == max_expert_tokens ? group->count : Capacity;
    for (int i = 0; i < 16; ++i) {
        __m256 acc[Capacity]{};
        for (int j = 0; j < blocks; ++j, matrix += stride) {
            // Unpack each block once, applying it to every selected token
            // while keeping the per-token FMA chains in block order.
            const auto w = Q5 ? unpack_q5(matrix) : load(matrix + 2);
            const float d = half(matrix);
            for (int k = 0; k < count; ++k) {
                const auto& y = rows[Capacity == 1 ? 0 : group->slot[k]];
                // Squared ReLU makes all activation bytes nonnegative.
#if defined(__AVXVNNI__)
                const auto dot = _mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), y.q[j], w);
#else
                const auto pairs = _mm256_maddubs_epi16(y.q[j], w);
                const auto dot = _mm256_madd_epi16(pairs, _mm256_set1_epi16(1));
#endif
                const auto scale = _mm256_set1_ps(d * y.scales[j]);
                acc[k] = _mm256_fmadd_ps(scale, _mm256_cvtepi32_ps(dot), acc[k]);
            }
        }
        for (int k = 0; k < count; ++k)
            out[(Capacity == 1 ? 0 : group->slot[k])*width + i] = sum8(acc[k]);
    }
}

template<bool Q5>
void down_group(const Byte* matrix, const HiddenRow* rows, float* out, const Group& group) {
    switch (group.count) {
    case 1:
        down_rows<Q5>(matrix, rows + group.slot[0], out + group.slot[0]*width);
        break;
    case 2: down_rows<Q5, 2>(matrix, rows, out, &group); break;
    case 3: down_rows<Q5, 3>(matrix, rows, out, &group); break;
    case 4: down_rows<Q5, 4>(matrix, rows, out, &group); break;
    // The target verifies the seed and up to eight proposals.
    // An expert shared across the window still fits a fixed-size reduction.
    case 5: down_rows<Q5, 5>(matrix, rows, out, &group); break;
    case 6: down_rows<Q5, 6>(matrix, rows, out, &group); break;
    case 7: down_rows<Q5, 7>(matrix, rows, out, &group); break;
    case 8: down_rows<Q5, 8>(matrix, rows, out, &group); break;
    case 9: down_rows<Q5, 9>(matrix, rows, out, &group); break;
    default: down_rows<Q5, max_expert_tokens>(matrix, rows, out, &group);
    }
}

// Group four adjacent hidden units. Decode Q5_0 to its exact signed bytes
// once at admission. Both formats keep the original FP16 block scales and
// charge the same number of bytes to the single shared cache.
struct alignas(64) PackedDown {
    uint16_t scale[blocks][width];
    int32_t q[hidden/4][width];
};
static_assert(sizeof(PackedDown) == width*blocks*34);

struct ActiveQuads {
    struct Entry { int index, bytes; };
    Entry items[hidden/4];
    int n;
    bool scan(const HiddenRow& row) {
        n = 0;
        for (int j = 0; j < blocks; ++j) {
            if (!std::isfinite(row.scales[j])) return false;
            const auto x = row.q[j];
            unsigned mask = 255u ^ unsigned(_mm256_movemask_ps(_mm256_castsi256_ps(
                _mm256_cmpeq_epi32(x, _mm256_setzero_si256()))));
            int32_t v[8];
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(v), x);
            for (; mask; mask &= mask-1) {
                const int k = __builtin_ctz(mask);
                items[n++] = {8*j+k, v[k]};
            }
        }
        return true;
    }
};

// Distinct weight bytes sparse_down loads from one packed expert. Column
// groups and block scales shared by several tokens count once.
uint64_t packed_touched(const ActiveQuads* active, const Group& group) {
    std::bitset<hidden/4> quads;
    std::bitset<blocks> scales;
    for (int k = 0; k < group.count; ++k) {
        const auto& list = active[group.slot[k]];
        for (int i = 0; i < list.n; ++i) {
            quads.set(list.items[i].index);
            scales.set(list.items[i].index/8);
        }
    }
    return quads.count()*sizeof(PackedDown::q[0]) + scales.count()*sizeof(PackedDown::scale[0]);
}

constexpr int stripe = 128;
void sparse_down(const PackedDown& p, const HiddenRow& row, const ActiveQuads& list, int off, float* out) {
    constexpr int m = stripe/8;
    alignas(64) __m256 acc[8][m]{};
    for (int i = 0; i < list.n; ++i) {
        const auto [index, bytes] = list.items[i];
        const int j = index/8, k = index%8;
        const auto x = _mm256_set1_epi32(bytes);
        const auto scale = _mm256_set1_ps(row.scales[j]);
        for (int v = 0; v < m; ++v) {
            const auto w = load(p.q[index]+off+8*v);
            const auto d = _mm256_cvtph_ps(_mm_loadu_si128(
                reinterpret_cast<const __m128i*>(p.scale[j]+off+8*v)));
#if defined(__AVXVNNI__)
            const auto dot = _mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), x, w);
#else
            const auto dot = _mm256_madd_epi16(_mm256_maddubs_epi16(x, w), _mm256_set1_epi16(1));
#endif
            acc[k][v] = _mm256_fmadd_ps(_mm256_mul_ps(d, scale), _mm256_cvtepi32_ps(dot), acc[k][v]);
        }
    }
    // Same addition tree as sum8. Each lane now holds eight outputs.
    for (int v = 0; v < m; ++v) {
        auto u = [&](int k){ return _mm256_add_ps(acc[k+4][v], acc[k][v]); };
        const auto result = _mm256_add_ps(_mm256_add_ps(u(0),u(2)), _mm256_add_ps(u(1),u(3)));
        _mm256_storeu_ps(out+off+8*v, result);
    }
}

uint64_t available_ram() {
    std::ifstream mem("/proc/meminfo");
    std::string key, unit;
    uint64_t kib;
    while (mem >> key >> kib >> unit)
        if (key == "MemAvailable:") return kib*1024;
    return 0;
}

int sparse_setting(const char* key) {
    const char* text = std::getenv(key);
    if (!text) return 0;
    int value;
    const char* end = text + std::strlen(text);
    const auto result = std::from_chars(text, end, value);
    if (result.ec != std::errc{} || result.ptr != end)
        throw std::invalid_argument(std::string("invalid ") + key);
    return value;
}

template<bool Q5>
bool pack_expert(PackedDown& p, const Byte* data) {
    constexpr int stride = Q5 ? 22 : 34;
    int invalid = 0;
#pragma omp parallel for schedule(static) reduction(|:invalid)
    for (int j = 0; j < blocks; ++j) {
        for (int i = 0; i < width; ++i) {
            const Byte* w = data + (i*blocks+j)*stride;
            std::memcpy(&p.scale[j][i], w, 2);
            invalid |= (p.scale[j][i] & 0x7c00) == 0x7c00;
            if constexpr (Q5) {
                int32_t values[8];
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(values), unpack_q5(w));
                for (int k = 0; k < 8; ++k) p.q[8*j+k][i] = values[k];
            } else {
                for (int k = 0; k < 8; ++k)
                    std::memcpy(&p.q[8*j+k][i], w+2+4*k, 4);
            }
        }
    }
    return !invalid;
}

} // namespace

struct SparseDown::Impl {
    struct Slot {
        unsigned uses = 0;
        std::unique_ptr<PackedDown> data;
    };
    std::unordered_map<const Byte*, Slot> slots;
    std::vector<std::unique_ptr<PackedDown>> spare;
    bool recycle = false;
    uint64_t released = 0, reused = 0;
    size_t count = 0, limit = 0;
    SparseGrowth growth;
    SparseSystem system{available_ram, SparseGrowth::Clock::now};
    bool admit = true;
    bool draft = false;
    uint64_t hits = 0, requests = 0;
    unsigned q5_threshold = 0;
    uint64_t q5_packed = 0, q5_hits = 0, q5_requests = 0;
    double pack_ms = 0;
    using Clock = std::chrono::steady_clock;

    const PackedDown* lookup(const Byte* data, bool q5) {
        ++requests;
        q5_requests += q5;
        auto& slot = slots[data];
        if (slot.data) {
            ++hits;
            q5_hits += q5;
            return slot.data.get();
        }
        // Q5 costs less to read directly. A higher threshold leaves
        // more slots available for Q8 without increasing the RAM cap.
        if (!admit || count >= limit || ++slot.uses != (q5 ? q5_threshold : 8u)) return nullptr;
        if (spare.empty() && !growth.allow(system.now(), system.available)) {
            // Keep the expert eligible for its next use after the pause.
            --slot.uses;
            return nullptr;
        }
        const auto start = Clock::now();
        std::unique_ptr<PackedDown> p;
        if (spare.empty()) {
            p.reset(new (std::nothrow) PackedDown);
        } else {
            p = std::move(spare.back());
            spare.pop_back();
            ++reused;
        }
        if (!p) {
            limit = count;
            return nullptr;
        }
        const bool ok = q5 ? pack_expert<true>(*p,data) : pack_expert<false>(*p,data);
        pack_ms += std::chrono::duration<double,std::milli>(Clock::now()-start).count();
        if (!ok) return nullptr;
        ++count;
        q5_packed += q5;
        slot.data = std::move(p);
        return slot.data.get();
    }
};

SparseDown::SparseDown(size_t file_bytes, int limit_mib, int q5_hits, int recycle, const SparseSystem* system) {
    if (limit_mib == -1) limit_mib = sparse_setting("STRATA_COMET_SPARSE_MIB");
    if (q5_hits == -1) q5_hits = sparse_setting("STRATA_COMET_SPARSE_Q5_HITS");
    if (recycle == -1) recycle = sparse_setting("STRATA_COMET_SPARSE_RECYCLE");
    const int draft = sparse_setting("STRATA_COMET_SPARSE_DRAFT");
    if (draft < 0 || draft > 1 || (draft && !limit_mib))
        throw std::invalid_argument("STRATA_COMET_SPARSE_DRAFT needs 0 or 1 and an enabled sparse cache");
    if (recycle < 0 || recycle > 1 || (recycle && !limit_mib))
        throw std::invalid_argument("STRATA_COMET_SPARSE_RECYCLE needs 0 or 1 and an enabled sparse cache");
    if (q5_hits < 0 || q5_hits > 65535 || (q5_hits && !limit_mib))
        throw std::invalid_argument("STRATA_COMET_SPARSE_Q5_HITS needs 0..65535 and an enabled sparse cache");
    if (limit_mib < 0 || limit_mib > 8192)
        throw std::invalid_argument("STRATA_COMET_SPARSE_MIB needs 0..8192");
    if (!limit_mib) return;
    impl = std::make_unique<Impl>();
    if (system) impl->system = *system;
    // MemAvailable includes reclaimable pages. Reserve the entire GGUF,
    // 12 GiB free and one GiB for workspaces before admitting any copies.
    const uint64_t available = impl->system.available();
    const uint64_t reserve = file_bytes + SparseGrowth::reserve;
    const uint64_t budget = available > reserve ? available-reserve : 0;
    impl->draft = draft;
    impl->q5_threshold = unsigned(q5_hits);
    impl->limit = std::min<uint64_t>(budget, uint64_t(limit_mib)<<20)/sizeof(PackedDown);
    impl->recycle = recycle;
    if (recycle) impl->spare.reserve(impl->limit);
    std::fprintf(stderr, "comet_sparse limit=%zu expert_bytes=%zu\n", impl->limit, sizeof(PackedDown));
}

size_t SparseDown::packed() const { return impl ? impl->count : 0; }
size_t SparseDown::capacity() const { return impl ? impl->limit : 0; }
bool SparseDown::use_for_draft() const {
    return impl && impl->draft && impl->limit && (impl->admit || impl->count);
}
void SparseDown::promoted(const void* down) {
    if (!impl || !impl->recycle) return;
    const auto it = impl->slots.find(static_cast<const Byte*>(down));
    if (it == impl->slots.end()) return;
    if (it->second.data) {
        impl->spare.push_back(std::move(it->second.data));
        --impl->count;
        ++impl->released;
    }
    // If evicted from the GPU later, start its admission history afresh.
    impl->slots.erase(it);
}
void SparseDown::allow_pack(bool enable) { if (impl) impl->admit = enable; }
SparseDown::~SparseDown() {
    if (impl)
        std::fprintf(stderr, "comet_sparse packed=%zu hits=%llu requests=%llu pack_ms=%.3f\n",
                     impl->count, (unsigned long long)impl->hits, (unsigned long long)impl->requests, impl->pack_ms);
    if (impl && impl->q5_threshold)
        std::fprintf(stderr, "comet_sparse_q5 threshold=%u packed=%llu hits=%llu requests=%llu\n",
                     impl->q5_threshold, (unsigned long long)impl->q5_packed,
                     (unsigned long long)impl->q5_hits, (unsigned long long)impl->q5_requests);
    if (impl && impl->recycle)
        std::fprintf(stderr, "comet_sparse_recycle released=%llu reused=%llu spare=%zu allocated=%zu\n",
                     (unsigned long long)impl->released, (unsigned long long)impl->reused,
                     impl->spare.size(), impl->count + impl->spare.size());
}

void stage_experts(const void* up, const void* down, size_t up_bytes, size_t down_bytes,
                   const int* ids, int count, unsigned char* dst) {
    // Both GGUF matrices are packed. Each worker writes entire pairs,
    // with an implicit barrier before the caller queues the DMA.
#pragma omp parallel for schedule(static)
    for (int j = 0; j < count; ++j) {
        auto* p = dst + j*(up_bytes+down_bytes);
        std::memcpy(p, static_cast<const Byte*>(up) + ids[j]*up_bytes, up_bytes);
        std::memcpy(p+up_bytes, static_cast<const Byte*>(down) + ids[j]*down_bytes, down_bytes);
    }
}

void cpu_experts(const void* up, const void* down, int down_type, const float* latent,
                 const int* ids, int count, float* outputs, uint64_t* touched) {
    if (count == 0) return;
    if (count < 0 || count > selected || (down_type != q5_0 && down_type != q8_0) ||
        !up || !down || !latent || !ids || !outputs)
        throw std::invalid_argument("invalid Comet CPU expert arguments");
    for (int i = 0; i < count; ++i)
        if (ids[i] < 0 || ids[i] >= 256) throw std::out_of_range("invalid Comet expert id");

    LatentBlock input[width / 256];
    for (int i = 0; i < width / 256; ++i) quantize_latent(latent + i*256, input[i]);
    HiddenRow rows[selected];

    // Split each projection by row tiles even for small host complements.
    // The implicit barrier makes every quantized hidden row available to down.
#pragma omp parallel
    {
#pragma omp for schedule(static)
        for (int tile = 0; tile < count*blocks; ++tile) {
            const int rank = tile / blocks, block = tile % blocks;
            const auto* p = static_cast<const Byte*>(up) + (ids[rank]*hidden + block*32)*up_stride;
            float values[32];
            for (float& v : values) {
                const float a = std::max(0.f, up_dot(p, input));
                v = a*a;
                p += up_stride;
            }
            store_hidden(rows[rank], block, values);
        }
#pragma omp for schedule(static) nowait
        for (int i = 0; i < count*width; i += 16) {
            const int rank = i / width;
            const int offset = (ids[rank]*width + i % width)*blocks;
            const auto* p = static_cast<const Byte*>(down);
            if (down_type == q5_0) down_rows<true>(p + offset*22, rows + rank, outputs + i);
            else down_rows<false>(p + offset*34, rows + rank, outputs + i);
        }
    }
    if (auto* stats = column_stats())
        for (int i = 0; i < count; ++i) stats->add(false, down_type, rows, 1, &i);
    if (touched) *touched += count*(up_bytes + down_bytes(down_type));
}

void cpu_experts_batch(const void* up, const void* down, int down_type, const float* latent,
                       const int* ids, int tokens, float* outputs, SparseDown* cache, bool paired_up,
                       uint64_t* touched) {
    if (tokens < 1 || tokens > max_expert_tokens || (down_type != q5_0 && down_type != q8_0) ||
        !up || !down || !latent || !ids || !outputs)
        throw std::invalid_argument("invalid Comet CPU expert tile");

    Group groups[max_expert_tokens*selected];
    int lookup[256]{}, count = 0;
    LatentBlock inputs[max_expert_tokens][width / 256];
    for (int t = 0; t < tokens; ++t) {
        bool needed = false;
        for (int slot = t*selected; slot < (t+1)*selected; ++slot) {
            const int id = ids[slot];
            if (id == -1) continue;
            if (id < 0 || id >= 256) throw std::out_of_range("invalid Comet expert id");
            if (!lookup[id] || groups[lookup[id]-1].count == max_expert_tokens) {
                groups[count] = {id, 0, {}};
                lookup[id] = ++count;
            }
            Group& g = groups[lookup[id]-1];
            g.slot[g.count++] = slot;
            needed = true;
        }
        if (needed)
            for (int b = 0; b < width / 256; ++b)
                quantize_latent(latent + t*width + b*256, inputs[t][b]);
    }
    if (!count) return;
    // Keep the 16-token hidden workspace off worker stacks. Reuse it for
    // later layers and tiles on the same calling thread.
    thread_local std::unique_ptr<HiddenRow[]> storage(new HiddenRow[max_expert_tokens*selected]);
    HiddenRow* rows = storage.get();
    const PackedDown* packed[max_expert_tokens*selected];
    bool sparse = false;
    ActiveQuads* active = nullptr;
    if (cache && cache->impl && (cache->impl->admit || cache->impl->count) &&
        (down_type == q8_0 || cache->impl->q5_threshold)) {
        const int stride = down_type == q5_0 ? 22 : 34;
        for (int i = 0; i < count; ++i) {
            const auto* p = static_cast<const Byte*>(down) + groups[i].id*width*blocks*stride;
            packed[i] = cache->impl->lookup(p, down_type == q5_0);
            sparse |= packed[i] != nullptr;
        }
        if (sparse) {
            thread_local std::unique_ptr<ActiveQuads[]> scratch(new ActiveQuads[max_expert_tokens*selected]);
            active = scratch.get();
        }
    }
#pragma omp parallel
    {
#pragma omp for schedule(dynamic, 8)
        for (int tile = 0; tile < count*blocks; ++tile) {
            const Group& g = groups[tile / blocks];
            const int block = tile % blocks;
            const auto* p = static_cast<const Byte*>(up) + (g.id*hidden + block*32)*up_stride;
            float values[max_expert_tokens][32];
            // Reuse each 576-byte Q4_K row in L1 before advancing through
            // the matrix. Each token keeps its own exact reduction order.
            for (int i = 0; i < 32; ++i, p += up_stride) {
                int k = 0;
                if (paired_up) for (; k+1 < g.count; k += 2) {
                    const LatentBlock* input[] = {inputs[g.slot[k] / selected], inputs[g.slot[k+1] / selected]};
                    float out[2];
                    up_dots(p, input, out);
                    for (int j = 0; j < 2; ++j) {
                        const float a = std::max(0.f, out[j]);
                        values[k+j][i] = a*a;
                    }
                }
                for (; k < g.count; ++k) {
                    const float a = std::max(0.f, up_dot(p, inputs[g.slot[k] / selected]));
                    values[k][i] = a*a;
                }
            }
            for (int k = 0; k < g.count; ++k)
                store_hidden(rows[g.slot[k]], block, values[k]);
        }
        if (sparse) {
#pragma omp for schedule(static)
            for (int i = 0; i < count; ++i) {
                if (!packed[i]) continue;
                const auto& g = groups[i];
                for (int k = 0; k < g.count; ++k)
                    if (!active[g.slot[k]].scan(rows[g.slot[k]])) packed[i] = nullptr;
            }
#pragma omp for schedule(dynamic, 1) nowait
            for (int i = 0; i < count*width; i += stripe) {
                const int idx = i/width, off = i%width;
                const auto& g = groups[idx];
                if (packed[idx]) {
                    for (int k = 0; k < g.count; ++k) {
                        const int s = g.slot[k];
                        sparse_down(*packed[idx], rows[s], active[s], off, outputs+s*width);
                    }
                } else if (down_type == q5_0) {
                    const auto* p = static_cast<const Byte*>(down) + (g.id*width+off)*blocks*22;
                    for (int j = 0; j < stripe; j += 16)
                        down_group<true>(p+j*blocks*22, rows, outputs+off+j, g);
                } else {
                    const auto* p = static_cast<const Byte*>(down) + (g.id*width+off)*blocks*34;
                    for (int j = 0; j < stripe; j += 16)
                        down_group<false>(p+j*blocks*34, rows, outputs+off+j, g);
                }
            }
        } else {
#pragma omp for schedule(dynamic, 8) nowait
            for (int i = 0; i < count*width; i += 16) {
                const Group& g = groups[i / width];
                const int offset = (g.id*width + i % width)*blocks;
                const auto* p = static_cast<const Byte*>(down);
                if (down_type == q5_0) down_group<true>(p + offset*22, rows, outputs + i%width, g);
                else down_group<false>(p + offset*34, rows, outputs + i%width, g);
            }
        }
    }
    if (auto* stats = column_stats())
        for (int i = 0; i < count; ++i)
            stats->add(true, down_type, rows, groups[i].count, groups[i].slot);
    // packed is null again for an expert that fell back to its dense matrix.
    if (touched)
        for (int i = 0; i < count; ++i)
            *touched += up_bytes + (sparse && packed[i] ? packed_touched(active, groups[i]) : down_bytes(down_type));
}

} // namespace strata::comet
