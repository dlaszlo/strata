#include "upload.hpp"

#include <cuda_runtime.h>

#include <stdexcept>
#include <string>

namespace strata::nano {
namespace {

void check(cudaError_t e, const char* what) {
    if (e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}

__global__ void hash_words(const uint64_t* w, uint64_t n, unsigned long long* out) {
    uint64_t h = 0;
    for (uint64_t i = blockIdx.x * uint64_t(blockDim.x) + threadIdx.x; i < n; i += uint64_t(gridDim.x) * blockDim.x)
        h += upload_word_hash(i, w[i]);
    atomicAdd(out, (unsigned long long) h);
}

}  // namespace

CardArena::CardArena(int device, uint64_t bytes, uint64_t margin) : device_(device), bytes_((bytes + 7) & ~7ull) {
    check(cudaSetDevice(device_), "cudaSetDevice");
    size_t free = 0, total = 0;
    check(cudaMemGetInfo(&free, &total), "cudaMemGetInfo");
    if (free < bytes_ + margin)
        throw std::runtime_error("card " + std::to_string(device_) + " has " + std::to_string(free >> 20) + " MiB free, " +
                                 std::to_string((bytes_ + margin) >> 20) + " MiB needed; refused");
    check(cudaMalloc(&base_, bytes_), "cudaMalloc");
    check(cudaMemset(base_, 0, bytes_), "cudaMemset");
    check(cudaDeviceSynchronize(), "cudaDeviceSynchronize");
}

CardArena::~CardArena() {
    if (base_) {
        cudaSetDevice(device_);
        cudaFree(base_);
    }
}

void CardArena::put(uint64_t dest, const uint8_t* data, uint64_t len) {
    if (dest + len > bytes_) throw std::runtime_error("upload past the end of the arena");
    check(cudaSetDevice(device_), "cudaSetDevice");
    check(cudaMemcpy(base_ + dest, data, len, cudaMemcpyHostToDevice), "cudaMemcpy");
}

uint64_t CardArena::device_hash() {
    check(cudaSetDevice(device_), "cudaSetDevice");
    unsigned long long* out = nullptr;
    check(cudaMalloc(&out, sizeof *out), "cudaMalloc");
    check(cudaMemset(out, 0, sizeof *out), "cudaMemset");
    hash_words<<<1024, 256>>>(reinterpret_cast<const uint64_t*>(base_), bytes_ / 8, out);
    check(cudaGetLastError(), "hash kernel");
    unsigned long long h = 0;
    check(cudaMemcpy(&h, out, sizeof h, cudaMemcpyDeviceToHost), "cudaMemcpy");
    cudaFree(out);
    return h;
}

}  // namespace strata::nano
