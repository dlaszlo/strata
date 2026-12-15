// Standalone parity test. Link with cpu_experts.cpp compiled separately
// with -march=native -O3 -fopenmp. Run once per CUDA_VISIBLE_DEVICES.
#include "../../src/comet/cpu_experts.hpp"
#include "../../src/comet/cuda_experts.cuh"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace {

void check(cudaError_t result) {
    if (result != cudaSuccess) {
        std::fprintf(stderr, "CUDA failure: %s\n", cudaGetErrorString(result));
        std::exit(1);
    }
}

template<typename T>
struct Device {
    T* p = nullptr;
    explicit Device(size_t n, const T* src = nullptr) {
        check(cudaMalloc(&p, n*sizeof(T)));
        if (src) check(cudaMemcpy(p, src, n*sizeof(T), cudaMemcpyHostToDevice));
    }
    ~Device() { check(cudaFree(p)); }
    Device(const Device&) = delete;
    Device& operator=(const Device&) = delete;
};

constexpr int n = 22;
using Byte = unsigned char;
std::vector<Byte> weights(int stride, std::mt19937& random) {
    std::vector<Byte> data(n * 1024 * 2432 / (stride == 144 ? 256 : 32) * stride);
    for (size_t offset = 0; offset < data.size(); offset += stride) {
        for (int j = 0; j < stride; ++j) data[offset + j] = Byte(random());
        data[offset + 1] = Byte(0x14 + random()%8 + (stride == 22 ? random()%2 * 128 : 0));
        if (stride == 144) data[offset + 3] = Byte(0x14 + random()%8);
    }
    return data;
}

bool compare(int type) {
    std::mt19937 random(123);
    const auto up = weights(144, random);
    const auto down = weights(type == 6 ? 22 : 34, random);
    Device<Byte> u(up.size(), up.data()), d(down.size(), down.data()), scratch(1 << 20);
    const void* up_table[256] = {};
    const void* down_table[256] = {};
    int ids[n], gpu_ids[n];
    for (int i = 0; i < n; ++i) {
        ids[i] = (7*i + 21)%n;
        gpu_ids[i] = (255 - i*17) & 255;
        up_table[gpu_ids[i]] = u.p + ids[i]*(up.size()/n);
        down_table[gpu_ids[i]] = d.p + ids[i]*(down.size()/n);
    }
    Device<const void*> u_table(256, up_table), d_table(256, down_table);
    Device<int> indices(n, gpu_ids);
    Device<float> output(n*1024);
    float latent[1024] = {};
    for (int i = 256; i < 1024; ++i) latent[i] = (int(random()%1024)-512)/512.f;
    latent[283] = 1.f;
    latent[288] = -1.f;
    latent[767] = 1.234567f;
    latent[1023] = -1.234567f;
    for (int count : {n, 3, 1}) {
        if (count == 1) std::memset(latent, 0, sizeof(latent));
        Device<float> x(1024, latent);
        float cpu[n*1024], gpu[n*1024];
        strata::comet::cpu_experts(up.data(), down.data(), type, latent, ids, count, cpu);
        strata::comet::gpu_experts(u_table.p, d_table.p, type, x.p, indices.p, count,
                                   output.p, scratch.p, nullptr);
        check(cudaGetLastError());
        check(cudaMemcpy(gpu, output.p, count*1024*sizeof(float), cudaMemcpyDeviceToHost));
        for (int j = 0; j < count*1024; ++j) {
            if (std::memcmp(cpu+j, gpu+j, sizeof(float))) {
                std::fprintf(stderr, "type %d count %d rank %d row %d CPU %a GPU %a\n",
                             type, count, j/1024, j%1024, cpu[j], gpu[j]);
                return false;
            }
        }
        std::printf("type %d count %d matches CPU bitwise\n", type, count);
    }
    return true;
}

} // namespace

int main() {
    return compare(6) && compare(8) ? 0 : 1;
}
