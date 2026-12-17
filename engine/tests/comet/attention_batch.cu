/*
Optional CUDA test, from engine/ with CUDA_HOME, B and LOCK set.

    nice -n 19 "$CUDA_HOME/bin/nvcc" -ccbin g++-13 -arch=sm_89 -std=c++20 \
      -O3 --use_fast_math -Isrc/comet tests/comet/attention_batch.cu -o "$B/comet-attention-batch"
    flock "$LOCK" nice -n 19 "$B/comet-attention-batch"

Compare with scalar append and attend, including Q rotation, output
padding and both entire K/V planes. attention.cu checks the scalar path
against the external reference.
*/
#include "attention.cuh"

#include <algorithm>
#include <cmath>
#include <iostream>
#include <random>
#include <vector>

namespace {

void check(cudaError_t status) {
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}

template<typename T>
struct Device {
    T *p;
    explicit Device(size_t n) { check(cudaMalloc(&p, n * sizeof(T))); }
    Device(const Device &) = delete;
    Device &operator=(const Device &) = delete;
    ~Device() { cudaFree(p); }
};

template<typename T>
void equal(const T *a, const T *b, size_t count, const char *what) {
    // Keep host scratch bounded even when the cache is full.
    constexpr size_t chunk = 1 << 20;
    std::vector<T> x(std::min(count, chunk)), y(x.size());
    for (size_t off = 0; off < count; off += chunk) {
        const auto bytes = std::min(chunk, count - off) * sizeof(T);
        check(cudaMemcpy(x.data(), a + off, bytes, cudaMemcpyDeviceToHost));
        check(cudaMemcpy(y.data(), b + off, bytes, cudaMemcpyDeviceToHost));
        if (std::memcmp(x.data(), y.data(), bytes)) throw std::runtime_error(what);
    }
}

void compare(int start, int n, int capacity, bool padded, cudaStream_t stream) {
    constexpr int width = 4096;
    const int qs = width + (padded ? 13 : 0), os = width + (padded ? 1 : 0);
    const int ks = padded ? 271 : 256, vs = padded ? 294 : 256;
    const size_t bytes = strata::comet::kv_bytes(capacity, false);
    Device<unsigned char> first(bytes), second(bytes);
    Device<float> q(n * qs), rotated(n * qs), k(n * ks), v(n * vs);
    Device<float> scalar(n * os), batch(n * os);
    // A finite pre-existing prefix and nonzero sentinels in unused space.
    check(cudaMemsetAsync(first.p, 0x24, bytes, stream));
    check(cudaMemsetAsync(second.p, 0x24, bytes, stream));
    check(cudaMemsetAsync(scalar.p, 0x55, n * os * sizeof(float), stream));
    check(cudaMemsetAsync(batch.p, 0x55, n * os * sizeof(float), stream));
    std::mt19937 rng(123);
    std::vector<float> input(n * (qs + ks + vs));
    for (auto &x : input) x = static_cast<int>(rng()) * 1e-9f;
    std::fill_n(input.begin(), 128, 0.f);
    check(cudaMemcpyAsync(q.p, input.data(), n * qs * sizeof(float), cudaMemcpyHostToDevice, stream));
    check(cudaMemcpyAsync(rotated.p, q.p, n * qs * sizeof(float), cudaMemcpyDeviceToDevice, stream));
    check(cudaMemcpyAsync(k.p, input.data() + n * qs, n * ks * sizeof(float), cudaMemcpyHostToDevice, stream));
    check(cudaMemcpyAsync(v.p, input.data() + n * (qs + ks), n * vs * sizeof(float), cudaMemcpyHostToDevice, stream));
    for (int i = 0; i < n; ++i)
        strata::comet::attend(first.p, capacity, start + i, false, q.p + i * qs,
                              k.p + i * ks, v.p + i * vs, scalar.p + i * os, stream);
    strata::comet::attend_batch(second.p, capacity, start, n, rotated.p, k.p, v.p,
                                batch.p, qs, ks, vs, os, stream);
    check(cudaGetLastError());
    check(cudaStreamSynchronize(stream));
    equal(q.p, rotated.p, n * qs, "Q differs");
    equal(first.p, second.p, bytes, "K/V differs");
    equal(scalar.p, batch.p, n * os, "attention differs");
    std::cout << "start=" << start << " rows=" << n << " capacity=" << capacity << " exact\n";
}

} // namespace

int main() try {
    cudaStream_t stream;
    check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    compare(0, 1, 1, false, stream);
    compare(30, 4, 67, false, stream);
    compare(127, 3, 137, true, stream);
    compare(255, 7, 262, true, stream);
    compare(0, 485, 512, true, stream);
    compare(0, 2048, 2048, false, stream);
    compare(262140, 4, 262144, true, stream);
    check(cudaStreamDestroy(stream));
} catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
}
