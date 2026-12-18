// Standalone CPU parity test. Compile with src/comet/cpu_experts.cpp and
// -O3 -march=native -fopenmp. Define COMET_TEST_GGML and link libggml-cpu
// to compare every output directly with llama.cpp's x86 CPU implementation.
#include "../../src/comet/cpu_experts.hpp"

#include <algorithm>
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
} // namespace

int main() {
#ifdef COMET_TEST_GGML
    ggml_cpu_init();
#endif
    const bool q5 = check(6, 0x375f55e691fcaab8ULL);
    const bool q8 = check(8, 0x6596260ab88b377aULL);
    // Exercise invalid settings last so the caller's environment covers
    // the full numerical comparisons above.
    for (const char* value : {"1", "2", "invalid"}) {
        if (setenv("STRATA_COMET_SPARSE_DRAFT", value, 1)) return 1;
        try {
            strata::comet::SparseDown invalid(0, value[0] == '1' ? 0 : 16, 0, 0);
            return 1;
        } catch (const std::invalid_argument&) {}
    }
    return q5 && q8 ? 0 : 1;
}
