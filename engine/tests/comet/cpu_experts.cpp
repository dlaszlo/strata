// Standalone CPU parity test. Compile with src/comet/cpu_experts.cpp and
// -O3 -march=native -fopenmp. Define COMET_TEST_GGML and link libggml-cpu
// to compare every output directly with llama.cpp's x86 CPU implementation.
#include "../../src/comet/cpu_experts.hpp"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <vector>

#ifdef COMET_TEST_GGML
extern "C" {
void ggml_cpu_init();
void quantize_row_q8_K(const float*, void*, int64_t);
void quantize_row_q8_0(const float*, void*, int64_t);
void ggml_vec_dot_q4_K_q8_K(int, float*, size_t, const void*, size_t, const void*, size_t, int);
void ggml_vec_dot_q5_0_q8_0(int, float*, size_t, const void*, size_t, const void*, size_t, int);
void ggml_vec_dot_q8_0_q8_0(int, float*, size_t, const void*, size_t, const void*, size_t, int);
}
#endif

namespace {
uint32_t seed = 123;
uint32_t random_bits() {
    seed ^= seed << 13;
    seed ^= seed >> 17;
    seed ^= seed << 5;
    return seed;
}

using Bytes = std::vector<unsigned char>;
Bytes matrix(int stride, int scales) {
    Bytes data(22 * 1024 * 2432 / (stride == 144 ? 256 : 32) * stride);
    for (size_t p = 0; p < data.size(); p += stride) {
        for (int j = 0; j < stride; ++j) data[p+j] = random_bits();
        // Keep half scales finite and small, including negative Q5_0 scales.
        for (int j = 1; j < scales*2; j += 2)
            data[p+j] = (stride == 22 ? data[p+j] & 128 : 0) | (0x14 + random_bits()%8);
    }
    return data;
}

bool grouped(const Bytes& up, const Bytes& down, int type, const float* latent, int q5_hits) {
    constexpr int n = strata::comet::max_expert_tokens;
    std::vector<float> x(n*1024), actual(n*22*1024), reference(actual.size());
    int ids[n*22];
    // At most six packed experts. Exercise mixed cached, uncached
    // and GPU-owned slots, including the all-zero activation row.
    strata::comet::SparseDown cache(0, 16, q5_hits, 1);
    const bool draft = std::getenv("STRATA_COMET_SPARSE_DRAFT") &&
                       std::atoi(std::getenv("STRATA_COMET_SPARSE_DRAFT")) == 1;
    if (cache.use_for_draft() != (draft && cache.capacity())) return false;
    for (int t = 0; t < n; ++t) {
        for (int j = 0; j < 1024; ++j)
            x[t*1024+j] = t == 5 ? 0.f : latent[(j + 173*t)%1024];
        for (int i = 0; i < 22; ++i) ids[t*22+i] = (21 + i*7 + t)%22;
        strata::comet::cpu_experts(up.data(), down.data(), type, x.data() + t*1024,
                                   ids + t*22, 22, reference.data() + t*22*1024);
    }
    cache.allow_pack(false);
    if (cache.use_for_draft()) return false;
    int step = 0;
    bool tested_five = false;
    for (int count : {1, 1, 1, 1, 1, 1, 1, 1, 1, 4, n, 4, 3, 2, 9, 8, 7, 6, 5, 5, 1}) {
        if (step == 2) cache.allow_pack(true);
        if (step == 10) cache.allow_pack(false);
        ++step;
        // Preserve GPU-owned slots, including a token with no CPU work.
        // Check all verification widths before masking any IDs.
        if (count == 5 && tested_five) {
            for (int i = 0; i < count*22; ++i)
                if (i/22 == 2 || i%3 == 0) ids[i] = -1;
        }
        if (count == 5) tested_five = true;
        std::fill(actual.begin(), actual.end(), -1.f);
        strata::comet::cpu_experts_batch(up.data(), down.data(), type, x.data(), ids, count, actual.data(), &cache);
        if (step <= 9 && cache.packed()) return false;
        if (count > 1) {
            std::vector<float> paired(actual.size(), -1.f);
            strata::comet::cpu_experts_batch(up.data(), down.data(), type, x.data(), ids, count,
                                             paired.data(), nullptr, true);
            if (std::memcmp(paired.data(), actual.data(), actual.size()*sizeof(float))) {
                std::printf("paired Q4_K mismatch type %d count %d\n", type, count);
                return false;
            }
        }
        for (int i = 0; i < n*22*1024; ++i) {
            float expected = i/1024 >= count*22 || ids[i/1024] == -1 ? -1.f : reference[i];
            if (std::memcmp(&actual[i], &expected, sizeof(float))) {
                std::printf("tile mismatch type %d count %d offset %d %a vs %a\n",
                            type, count, i, actual[i], expected);
                return false;
            }
        }
    }
    const bool enabled = type == 8 || q5_hits == 8;
    if (cache.use_for_draft() != (draft && cache.packed())) return false;
    if (cache.capacity() > 6 || cache.packed() != (enabled ? cache.capacity() : 0)) return false;
    std::printf("type %d sparse packed %zu\n", type, cache.packed());
    if (cache.packed()) {
        const int stride = type == 6 ? 22 : 34;
        // First admitted expert is 21. A GPU promotion releases its slot.
        // A second notification must be harmless. Refill with the expert
        // selected by slot 6, which was previously outside the cache.
        const auto* source = down.data()+21*1024*76*stride;
        const auto old = cache.packed();
        cache.promoted(source);
        cache.promoted(source);
        if (cache.packed()+1 != old) return false;
        std::fill_n(ids, 22, -1);
        ids[6] = (21+6*7)%22;
        cache.allow_pack(true);
        for (int j=0; j<8; ++j) {
            std::fill_n(actual.data(), 22*1024, -1.f);
            strata::comet::cpu_experts_batch(up.data(), down.data(), type, x.data(), ids, 1, actual.data(), &cache);
            if (std::memcmp(actual.data()+6*1024, reference.data()+6*1024, 1024*sizeof(float))) return false;
        }
        if (cache.packed() != old) return false;
    }
    return true;
}

bool check(int type, uint64_t expected) {
    const int stride = type == 6 ? 22 : 34;
    const auto up = matrix(144, 2);
    const auto down = matrix(stride, 1);
    float latent[1024] = {};
    for (int i = 256; i < 1024; ++i) latent[i] = (int(random_bits()%1024)-512)/512.f;
    latent[256] = 1;
    latent[257] = -1;
    int ids[22];
    for (int i = 0; i < 22; ++i) ids[i] = (21 + i*7)%22;
    float out[22*1024];
    strata::comet::cpu_experts(up.data(), down.data(), type, latent, ids, 22, out);
#ifdef COMET_TEST_GGML
    alignas(32) unsigned char x[4*292] = {}, y[76*34];
    quantize_row_q8_K(latent, x, 1024);
    for (int i = 0; i < 22; ++i) {
        float a[2432];
        for (int j = 0; j < 2432; ++j) {
            const auto* p = up.data() + (ids[i]*2432+j)*576;
            ggml_vec_dot_q4_K_q8_K(1024, a+j, 0, p, 0, x, 0, 1);
            a[j] = a[j] > 0 ? a[j]*a[j] : 0;
        }
        quantize_row_q8_0(a, y, 2432);
        for (int j = 0; j < 1024; ++j) {
            const auto* p = down.data() + (ids[i]*1024+j)*76*stride;
            float reference;
            (type == 6 ? ggml_vec_dot_q5_0_q8_0 : ggml_vec_dot_q8_0_q8_0)(
                2432, &reference, 0, p, 0, y, 0, 1);
            if (std::memcmp(&reference, &out[i*1024+j], sizeof(float))) {
                std::printf("mismatch at rank %d row %d, %a vs %a\n", i, j, out[i*1024+j], reference);
                return false;
            }
        }
    }
#endif
    uint64_t hash = 14695981039346656037ULL;
    for (float v : out) {
        uint32_t bits;
        std::memcpy(&bits, &v, sizeof(bits));
        hash = (hash ^ bits)*1099511628211ULL;
    }
    std::printf("type %d hash %016llx\n", type, static_cast<unsigned long long>(hash));
    if (!grouped(up, down, type, latent, 0)) return false;
    if (type == 6 && (!grouped(up, down, type, latent, 8) ||
                      !grouped(up, down, type, latent, 9))) return false;
    std::fill_n(latent, 1024, 0.f);
    strata::comet::cpu_experts(up.data(), down.data(), type, latent, ids, 1, out);
    for (int i = 0; i < 1024; ++i) if (out[i] != 0.f) return false;
    return hash == expected;
}

#define REQUIRE(x) do { if (!(x)) { std::printf("line %d: %s\n", __LINE__, #x); return false; } } while (0)
using Growth = strata::comet::SparseGrowth;
constexpr uint64_t gib = 1ull<<30;

// Replaces /proc/meminfo and the clock, and counts the memory queries.
uint64_t ram = 0;
int queries = 0;
Growth::Clock::time_point now{};
uint64_t fake_ram() { ++queries; return ram; }
Growth::Clock::time_point fake_now() { return now; }

// 10 ms between candidates, for the given time.
int allowed(Growth& growth, std::chrono::seconds time) {
    int n = 0;
    for (const auto end = now + time; now < end; now += std::chrono::milliseconds(10))
        n += growth.allow(now, fake_ram);
    return n;
}

bool growth_rule() {
    using std::chrono::seconds;
    {   // The reserve itself is enough. Every new expert is checked.
        Growth growth;
        queries = 0;
        ram = Growth::reserve;
        REQUIRE(allowed(growth, seconds(1)) == 100 && queries == 100);
    }
    {   // One low reading, then plenty. No query and no growth in the pause.
        Growth growth;
        ram = 40*gib;
        REQUIRE(growth.allow(now, fake_ram));
        ram = Growth::reserve-1;
        REQUIRE(!growth.allow(now, fake_ram));
        ram = 40*gib;
        queries = 0;
        REQUIRE(allowed(growth, Growth::pause) == 0 && queries == 0);
        REQUIRE(allowed(growth, seconds(1)) == 100);
    }
    {   // Low from the first reading on. An unknown value counts as low.
        for (uint64_t value : {uint64_t(0), 8*gib, Growth::reserve-1}) {
            Growth growth;
            queries = 0;
            ram = value;
            REQUIRE(allowed(growth, seconds(3600)) == 0);
            REQUIRE(queries == seconds(3600)/Growth::pause);
            // The last pause has just ended. Recovery needs the margin.
            ram = Growth::resume;
            REQUIRE(allowed(growth, seconds(1)) == 100);
        }
    }
    {   // Moving around the reserve must not restart growth each time.
        Growth growth;
        queries = 0;
        for (int i = 0; i < 120; ++i) {
            ram = i%2 ? Growth::resume-1 : Growth::reserve-1;
            REQUIRE(allowed(growth, seconds(31)) == 0);
        }
        REQUIRE(queries <= 120*31/30 + 1);
    }
    return true;
}

// The same rule inside the cache. Experts refused during a pause must still
// be admitted later, and results never depend on what is packed.
bool growth_cache() {
    constexpr int mib = 64, capacity = mib*1048576/2646016;
    static_assert(capacity >= 22);
    const auto up = matrix(144, 2), down = matrix(34, 1);
    float latent[1024];
    for (float& v : latent) v = (int(random_bits()%1024)-512)/512.f;
    const strata::comet::SparseSystem system{fake_ram, fake_now};
    std::vector<float> reference(22*1024), actual(22*1024);
    int all[22];
    for (int i = 0; i < 22; ++i) all[i] = i;
    strata::comet::cpu_experts(up.data(), down.data(), 8, latent, all, 22, reference.data());
    // Run one token that keeps the first n experts on the host.
    auto run = [&](strata::comet::SparseDown& cache, int n, int times) {
        int ids[22];
        for (int i = 0; i < 22; ++i) ids[i] = i < n ? i : -1;
        for (int k = 0; k < times; ++k) {
            std::fill(actual.begin(), actual.end(), -1.f);
            strata::comet::cpu_experts_batch(up.data(), down.data(), 8, latent, ids, 1, actual.data(), &cache);
            if (std::memcmp(actual.data(), reference.data(), size_t(n)*1024*sizeof(float))) return false;
        }
        return true;
    };
    {   // Low at the first admission.
        ram = 40*gib;
        strata::comet::SparseDown cache(0, mib, 0, 0, &system);
        REQUIRE(cache.capacity() == capacity);
        REQUIRE(run(cache, 22, 7) && cache.packed() == 0);
        ram = Growth::reserve-1;
        queries = 0;
        REQUIRE(run(cache, 22, 3) && cache.packed() == 0 && queries == 1);
        ram = 40*gib;
        REQUIRE(run(cache, 22, 1) && cache.packed() == 0 && queries == 1);
        now += Growth::pause;
        REQUIRE(run(cache, 22, 1) && cache.packed() == 22 && queries == 23);
        REQUIRE(run(cache, 22, 1) && queries == 23);
    }
    {   // Low with some experts packed. They stay in use and none is added.
        ram = 40*gib;
        strata::comet::SparseDown cache(0, mib, 0, 0, &system);
        REQUIRE(run(cache, 3, 8) && cache.packed() == 3);
        ram = Growth::reserve-1;
        REQUIRE(run(cache, 22, 12) && cache.packed() == 3);
        ram = 40*gib;
        now += Growth::pause;
        REQUIRE(run(cache, 22, 1) && cache.packed() == 22);
    }
    {   // RAM now leaves less room than the cache holds. A full cache asks no
        // more. Storage released by a promotion is reused without growing.
        ram = Growth::reserve + 16*1048576;
        strata::comet::SparseDown cache(0, 16, 0, 1, &system);
        REQUIRE(cache.capacity() == 6);
        REQUIRE(run(cache, 6, 8) && cache.packed() == 6);
        ram = 8*gib;
        queries = 0;
        REQUIRE(run(cache, 22, 12) && cache.packed() == 6);
        cache.promoted(down.data());
        REQUIRE(cache.packed() == 5);
        REQUIRE(run(cache, 22, 8) && cache.packed() == 6 && queries == 0);
    }
    return true;
}

// Hidden unit u of expert id becomes one if latent[source] is one.
void activate(Bytes& up, int id, int u, int source) {
    auto* p = up.data() + (size_t(id)*2432+u)*576;
    p[1] = 0x3c;           // block scale 1.0
    p[4] = 1;              // first of the eight 6-bit scales
    p[16+source] |= 1;     // low nibble
}

// Distinct weight bytes the kernels load, checked against activations with
// known positions.
bool touched_bytes(int type) {
    constexpr uint64_t up_size = 2432*576, quad = 4*1024, scales = 2*1024;
    const int stride = type == 6 ? 22 : 34;
    const uint64_t down_size = 1024*76*stride, whole = up_size+down_size;
    Bytes up(2*up_size);
    const auto down = matrix(stride, 1);
    // Expert 0. Units 0 and 1 share a group, 4 is in the same block and 40
    // in the next one. Expert 1 has one unit that overflows its scale.
    for (int source : {0, 1}) activate(up, 0, 0, source);
    activate(up, 0, 1, 0);
    activate(up, 0, 4, 0);
    activate(up, 0, 40, 1);
    activate(up, 1, 7, 2);
    std::vector<float> latent(3*1024), out(3*22*1024), dense(out.size());
    latent[0] = 1;             // token 0, units 0, 1, 4
    latent[1024+1] = 1;        // token 1, units 0, 40
    latent[2*1024+2] = 1e4f;   // token 2, only expert 1
    int ids[3*22];
    auto call = [&](std::vector<int> first, strata::comet::SparseDown* cache, std::vector<float>& to) {
        const int tokens = int(first.size());
        std::fill_n(ids, 3*22, -1);
        for (int t = 0; t < tokens; ++t) ids[t*22] = first[t];
        std::fill(to.begin(), to.end(), 0.f);
        uint64_t bytes = 5; // the counter accumulates
        strata::comet::cpu_experts_batch(up.data(), down.data(), type, latent.data(), ids, tokens,
                                         to.data(), cache, false, &bytes);
        return bytes-5;
    };
    // Dense reads. An expert used by several tokens is read once.
    uint64_t bytes = 0;
    const int both[] = {0, 1};
    strata::comet::cpu_experts(up.data(), down.data(), type, latent.data(), both, 2, out.data(), &bytes);
    REQUIRE(bytes == 2*whole);
    strata::comet::cpu_experts(up.data(), down.data(), type, latent.data(), both, 0, out.data(), &bytes);
    REQUIRE(bytes == 2*whole);
    REQUIRE(call({0}, nullptr, dense) == whole);
    REQUIRE(call({0, 0}, nullptr, dense) == whole);
    REQUIRE(call({0, 0, 1}, nullptr, dense) == 2*whole);
    REQUIRE(call({-1, -1}, nullptr, out) == 0);

    ram = 40*gib;
    const strata::comet::SparseSystem system{fake_ram, fake_now};
    strata::comet::SparseDown cache(0, 16, 8, 0, &system);
    REQUIRE(call({0, 0, 1}, &cache, out) == 2*whole);
    REQUIRE(cache.packed() == 0);
    for (int i = 0; i < 7; ++i) call({0, 0, 1}, &cache, out);
    REQUIRE(cache.packed() == 2);
    // Packed. Only active groups of four columns and the scales of their
    // blocks, once for both tokens.
    REQUIRE(call({0}, &cache, out) == up_size + 2*quad + scales);
    REQUIRE(call({-1, 0}, &cache, out) == up_size + 2*quad + 2*scales);
    REQUIRE(call({0, 0}, &cache, out) == up_size + 3*quad + 2*scales);
    // An expert without any active unit loads no down weights.
    REQUIRE(call({1}, &cache, out) == up_size);
    // The infinite scale of token 2 sends expert 1 back to its dense matrix.
    REQUIRE(call({0, 0, 1}, &cache, out) == up_size + 3*quad + 2*scales + whole);
    call({0, 0, 1}, nullptr, dense);
    REQUIRE(!std::memcmp(out.data(), dense.data(), 2*22*1024*sizeof(float)));
    REQUIRE(call({-1, -1, -1}, &cache, out) == 0);
    return true;
}
} // namespace

int main() {
#ifdef COMET_TEST_GGML
    ggml_cpu_init();
#endif
    const bool q5 = check(6, 0x375f55e691fcaab8ULL);
    const bool q8 = check(8, 0x6596260ab88b377aULL);
    const bool growth = growth_rule() && growth_cache();
    const bool touched = touched_bytes(6) && touched_bytes(8);
    // Exercise invalid settings last so the caller's environment covers
    // the full numerical comparisons above.
    for (const char* value : {"1", "2", "invalid"}) {
        if (setenv("STRATA_COMET_SPARSE_DRAFT", value, 1)) return 1;
        try {
            strata::comet::SparseDown invalid(0, value[0] == '1' ? 0 : 16, 0, 0);
            return 1;
        } catch (const std::invalid_argument&) {}
    }
    return q5 && q8 && growth && touched ? 0 : 1;
}
