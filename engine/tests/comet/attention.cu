/*
Optional CUDA parity test for the Q8_0 and F16 attention readers on the RTX 4070 Ti Super.
The reference library is a test dependency only. Run from the engine directory
with LLAMA pointing at the local 2026-12-10 llama.cpp tree.

    lib="$LLAMA/build-cuda13/bin"
    nice -n 19 nvcc -ccbin g++-13 -arch=sm_89 -std=c++20 -O3 --use_fast_math \
        -Isrc/comet -I"$LLAMA/ggml/include" tests/comet/attention.cu \
        -L"$lib" -lggml-cuda -lggml-base -Xlinker=-rpath-link,"$CUDA_HOME/lib64" -o /tmp/comet-attention-test
    export LD_LIBRARY_PATH="$lib:$CUDA_HOME/lib64:$LD_LIBRARY_PATH"
    flock "$LOCK" /tmp/comet-attention-test
    flock "$LOCK" /tmp/comet-attention-test --draft

The target inputs are already rotated and packed. Its reference output
includes a CPU FWHT after Flash Attention. The draft uses plain F16 K/V.
*/
#include "attention.cuh"
#include <ggml.h>
#include <ggml-alloc.h>
#include <ggml-backend.h>
#include <ggml-cuda.h>

#include <cmath>
#include <iostream>
#include <random>
#include <vector>

using strata::comet::attention_detail::Q8;

static void check(cudaError_t status) {
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}

static void inverse(float *x) {
    for (int i = 0; i < 64; ++i) x[i] *= 0.125f;
    for (int bit = 1; bit < 64; bit *= 2) {
        for (int i = 0; i < 64; ++i) {
            if (i & bit) continue;
            const float a = x[i], b = x[i + bit];
            x[i] = a + b;
            x[i + bit] = a - b;
        }
    }
}

static int compare(ggml_backend_t backend, int len, std::mt19937 &rng, bool draft, void *scratch) {
    const int n = (len + 255) / 256 * 256;
    auto c = ggml_init({8 << 20, nullptr, true});
    auto q = ggml_new_tensor_3d(c, GGML_TYPE_F32, 128, 1, 32);
    const auto type = draft ? GGML_TYPE_F16 : GGML_TYPE_Q8_0;
    auto k = ggml_new_tensor_3d(c, type, 128, 2, n);
    auto v = ggml_new_tensor_3d(c, type, 128, 2, n);
    auto mask = ggml_new_tensor_2d(c, GGML_TYPE_F16, n, 1);
    auto y = ggml_flash_attn_ext(c, q, ggml_permute(c, k, 0, 2, 1, 3),
                                 ggml_permute(c, v, 0, 2, 1, 3), mask,
                                 1.f / std::sqrt(128.f), 0.f, 0.f);
    auto g = ggml_new_graph(c);
    ggml_build_forward_expand(g, y);
    auto buf = ggml_backend_alloc_ctx_tensors(c, backend);
    if (!buf) throw std::runtime_error("reference tensor allocation failed");

    std::vector<__half> halves(draft ? n * 512 : 0);
    for (auto &x : halves) x = __float2half(static_cast<int>(rng()) * 1e-9f);
    std::vector<Q8> data(draft ? 0 : n * 16);
    for (auto &b : data) {
        b.d = __float2half(0.005f + (rng() % 2000) * .00001f);
        for (auto &x : b.code) x = int(rng() % 255) - 127;
    }
    std::vector<float> query(4096);
    for (auto &z : query) z = static_cast<int>(rng()) * 1e-9f;
    std::vector<__half> maskvec(n);
    for (int j = 0; j < n; ++j) maskvec[j] = __float2half(j < len ? 0 : -INFINITY);
    ggml_backend_tensor_set(q, query.data(), 0, ggml_nbytes(q));
    auto packed = draft ? reinterpret_cast<const char *>(halves.data())
                        : reinterpret_cast<const char *>(data.data());
    ggml_backend_tensor_set(k, packed, 0, ggml_nbytes(k));
    ggml_backend_tensor_set(v, packed + ggml_nbytes(k), 0, ggml_nbytes(v));
    ggml_backend_tensor_set(mask, maskvec.data(), 0, ggml_nbytes(mask));
    if (ggml_backend_graph_compute(backend, g) != GGML_STATUS_SUCCESS)
        throw std::runtime_error("reference graph failed");
    ggml_backend_synchronize(backend);

    void *cache;
    float *out;
    const auto bytes = ggml_nbytes(k) + ggml_nbytes(v);
    check(cudaMalloc(&cache, bytes));
    // The oracle keeps its standard block layout. Only rearrange the
    // identical Q8_0 bytes for the native reader, without requantizing.
    std::vector<strata::comet::attention_detail::Q8Row> rows(draft ? 0 : 2 * n);
    if (!draft) {
        for (int i = 0; i < 2 * n; ++i) for (int h = 0; h < 2; ++h) {
            auto *dst = reinterpret_cast<int8_t *>(rows[i].codes[h]);
            for (int j = 0; j < 4; ++j) {
                const auto &b = data[8 * i + 4 * h + j];
                rows[i].d[h][j] = b.d;
                for (int k = 0; k < 32; ++k)
                    dst[i < n ? 16 * (k / 4) + 4 * j + k % 4 : 32 * j + k] = b.code[k];
            }
        }
        packed = reinterpret_cast<const char *>(rows.data());
    }
    check(cudaMemcpy(cache, packed, bytes, cudaMemcpyHostToDevice));
    check(cudaMalloc(&out, ggml_nbytes(y)));
    const auto *input = static_cast<const float *>(q->data);
    if (draft)
        strata::comet::attention_detail::decode_draft(
            static_cast<const __half *>(cache), n, len - 1, input, out, nullptr, scratch);
    else
        strata::comet::attention_detail::decode_target(
            static_cast<const strata::comet::attention_detail::Q8Row *>(cache), n, len - 1, input, out, nullptr);
    check(cudaGetLastError());
    std::vector<float> got(4096), ref(4096);
    ggml_backend_tensor_get(y, ref.data(), 0, ggml_nbytes(y));
    check(cudaMemcpy(got.data(), out, ggml_nbytes(y), cudaMemcpyDeviceToHost));
    if (!draft) {
        for (int i = 0; i < 4096; i += 64) inverse(ref.data() + i);
    }
    int misses = 0;
    float err = 0;
    for (int i = 0; i < 4096; ++i) {
        if (!std::isfinite(got[i]) || std::memcmp(&ref[i], &got[i], sizeof(float))) {
            ++misses;
            err = std::fmax(err, std::fabs(ref[i] - got[i]));
        }
    }
    std::cout << len << " " << misses << " " << err << std::endl;
    check(cudaFree(out));
    check(cudaFree(cache));
    ggml_backend_buffer_free(buf);
    ggml_free(c);
    return misses;
}

int main(int argc, char **argv) try {
    const bool draft = argc == 2 && std::strcmp(argv[1], "--draft") == 0;
    if (argc != 1 && !draft) throw std::runtime_error("usage: comet-attention-test [--draft]");
    auto backend = ggml_backend_cuda_init(0);
    if (!backend) throw std::runtime_error("CUDA backend initialization failed");
    void *scratch;
    check(cudaMalloc(&scratch, 1 << 20));
    std::mt19937 rng(123);
    int misses = 0;
    std::cout << (draft ? "F16 draft" : "Q8_0 target") << "\n";
    std::cout << "tokens differing_values max_abs_error\n";
    for (int len : {1, 2, 5, 17, 31, 32, 33, 64, 127, 128, 129, 255, 256, 257,
                    511, 512, 513, 743, 1024, 4097, 8193, 32768, 65537, 131071, 131072,
                    131073, 196608, 262143, 262144})
        misses += compare(backend, len, rng, draft, scratch);
    if (draft) {
        for (int len : {768, 769, 7935, 7936, 7937, 8192, 8448, 12289})
            misses += compare(backend, len, rng, draft, scratch);
    }
    check(cudaFree(scratch));
    ggml_backend_free(backend);
    return misses != 0;
} catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 2;
}
