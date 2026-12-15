/*
Optional CUDA parity test for the Q8_0 attention reader on the RTX 4070 Ti Super.
The reference library is a test dependency only. Run from the engine directory
with LLAMA pointing at the local 2026-12-10 llama.cpp tree.

    lib="$LLAMA/build-cuda13/bin"
    nice -n 19 nvcc -ccbin g++-13 -arch=sm_89 -std=c++20 -O3 --use_fast_math \
        -Isrc/comet -I"$LLAMA/ggml/include" tests/comet/attention.cu \
        -L"$lib" -lggml-cuda -lggml-base -Xlinker=-rpath-link,"$CUDA_HOME/lib64" -o /tmp/comet-attention-test
    LD_LIBRARY_PATH="$lib:$CUDA_HOME/lib64:$LD_LIBRARY_PATH" /tmp/comet-attention-test

The inputs are already rotated and packed. Compare the output, including
the inverse value rotation, against Flash Attention followed by a CPU FWHT.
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

static int compare(ggml_backend_t backend, int len, std::mt19937 &rng) {
    const int n = (len + 255) / 256 * 256;
    auto c = ggml_init({8 << 20, nullptr, true});
    auto q = ggml_new_tensor_3d(c, GGML_TYPE_F32, 128, 1, 32);
    auto k = ggml_new_tensor_3d(c, GGML_TYPE_Q8_0, 128, 2, n);
    auto v = ggml_new_tensor_3d(c, GGML_TYPE_Q8_0, 128, 2, n);
    auto mask = ggml_new_tensor_2d(c, GGML_TYPE_F16, n, 1);
    auto y = ggml_flash_attn_ext(c, q, ggml_permute(c, k, 0, 2, 1, 3),
                                 ggml_permute(c, v, 0, 2, 1, 3), mask,
                                 1.f / std::sqrt(128.f), 0.f, 0.f);
    auto g = ggml_new_graph(c);
    ggml_build_forward_expand(g, y);
    auto buf = ggml_backend_alloc_ctx_tensors(c, backend);
    if (!buf) throw std::runtime_error("reference tensor allocation failed");

    std::vector<Q8> data(n * 16);
    for (auto &b : data) {
        b.d = __float2half(0.005f + (rng() % 2000) * .00001f);
        for (auto &x : b.code) x = int(rng() % 255) - 127;
    }
    std::vector<float> query(4096);
    for (auto &z : query) z = static_cast<int>(rng()) * 1e-9f;
    std::vector<__half> maskvec(n);
    for (int j = 0; j < n; ++j) maskvec[j] = __float2half(j < len ? 0 : -INFINITY);
    ggml_backend_tensor_set(q, query.data(), 0, ggml_nbytes(q));
    ggml_backend_tensor_set(k, data.data(), 0, ggml_nbytes(k));
    ggml_backend_tensor_set(v, data.data() + n * 8, 0, ggml_nbytes(v));
    ggml_backend_tensor_set(mask, maskvec.data(), 0, ggml_nbytes(mask));
    if (ggml_backend_graph_compute(backend, g) != GGML_STATUS_SUCCESS)
        throw std::runtime_error("reference graph failed");
    ggml_backend_synchronize(backend);

    Q8 *cache;
    float *out;
    const auto bytes = data.size() * sizeof(Q8);
    check(cudaMalloc(&cache, bytes));
    check(cudaMemcpy(cache, data.data(), bytes, cudaMemcpyHostToDevice));
    check(cudaMalloc(&out, ggml_nbytes(y)));
    strata::comet::attention_detail::decode_target(
        cache, n, len - 1, static_cast<const float *>(q->data), out, nullptr);
    check(cudaGetLastError());
    std::vector<float> got(4096), ref(4096);
    ggml_backend_tensor_get(y, ref.data(), 0, ggml_nbytes(y));
    check(cudaMemcpy(got.data(), out, ggml_nbytes(y), cudaMemcpyDeviceToHost));
    for (int i = 0; i < 4096; i += 64) inverse(ref.data() + i);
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

int main() try {
    auto backend = ggml_backend_cuda_init(0);
    if (!backend) throw std::runtime_error("CUDA backend initialization failed");
    std::mt19937 rng(123);
    int misses = 0;
    std::cout << "tokens differing_values max_abs_error\n";
    for (int len : {1, 2, 5, 17, 31, 32, 33, 64, 127, 128, 129, 255, 256, 257,
                    511, 512, 513, 743, 1024, 4097, 8193, 32768, 65537, 131071, 131072})
        misses += compare(backend, len, rng);
    ggml_backend_free(backend);
    return misses != 0;
} catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 2;
}
