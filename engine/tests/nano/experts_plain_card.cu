// The runner of nano-experts-plain (experts_plain_card.hpp): owns the kernel definitions of experts_plain.cuh and
// experts_cuda.cuh for that executable.
#include "experts_plain_card.hpp"

#include "expert_list.hpp"
#include "experts_batch.cuh"

#include <cstring>

#include <cuda_runtime.h>

#include <vector>

namespace strata::nano::xp::plain_card {
using namespace cuda;  // the card's constants (kUsed, kHidBlocks, ...): this unit does not include experts.hpp
namespace {

struct Buffers {
    std::vector<void*> ptrs;
    ~Buffers() {
        for (void* p : ptrs) cudaFree(p);
    }
    template <typename T>
    T* alloc(size_t bytes) {
        void* p = nullptr;
        if (bytes && cudaMalloc(&p, bytes) == cudaSuccess) ptrs.push_back(p);
        return static_cast<T*>(p);
    }
};

}  // namespace

int device_count() {
    int n = 0;
    return cudaGetDeviceCount(&n) == cudaSuccess ? n : 0;
}

std::string run(int device, int card, const uint8_t* full, int slots, const uint16_t* home, const int32_t* picks,
                int rows, const uint8_t* latent, uint8_t* hid, uint8_t* half_out, float* out, float* dump,
                bool down_only) {
    cudaError_t err = cudaSetDevice(device);
    if (err != cudaSuccess) return cudaGetErrorString(err);
    const size_t pairs = size_t(rows) * kUsed;
    const size_t full_bytes = size_t(slots) * kExpertBytes, hid_bytes = pairs * kHidBlocks * kQ8Bytes;
    Buffers b;
    auto* d_full = b.alloc<uint8_t>(full_bytes);
    auto* d_home = b.alloc<uint16_t>(kExperts * sizeof(uint16_t));
    auto* d_picks = b.alloc<int32_t>(pairs * sizeof(int32_t));
    auto* d_latent = b.alloc<uint8_t>(size_t(rows) * kInBlocks * kQ8Bytes);
    auto* d_hid = b.alloc<uint8_t>(hid_bytes);
    auto* d_half = half_out ? b.alloc<uint8_t>(hid_bytes) : nullptr;
    auto* d_out = b.alloc<float>(pairs * kIn * sizeof(float));
    auto* d_dump = dump ? b.alloc<float>(pairs * kHid * sizeof(float)) : nullptr;
    if (!d_full || !d_home || !d_picks || !d_latent || !d_hid || (half_out && !d_half) || !d_out || (dump && !d_dump))
        return "cudaMalloc failed";
    cudaMemcpy(d_full, full, full_bytes, cudaMemcpyHostToDevice);
    cudaMemcpy(d_home, home, kExperts * sizeof(uint16_t), cudaMemcpyHostToDevice);
    cudaMemcpy(d_picks, picks, pairs * sizeof(int32_t), cudaMemcpyHostToDevice);
    cudaMemcpy(d_latent, latent, size_t(rows) * kInBlocks * kQ8Bytes, cudaMemcpyHostToDevice);
    if (down_only) cudaMemcpy(d_hid, hid, hid_bytes, cudaMemcpyHostToDevice);
    else cudaMemset(d_hid, kPoison, hid_bytes);
    if (d_half) cudaMemset(d_half, kPoison, hid_bytes);
    cudaMemset(d_out, kPoison, pairs * kIn * sizeof(float));
    if (d_dump) cudaMemset(d_dump, kPoison, pairs * kHid * sizeof(float));
    if ((err = cudaGetLastError()) != cudaSuccess) return cudaGetErrorString(err);
    const cuda::Bank bank{d_full, nullptr, card};
    if (down_only) cuda::launch_plain_down(bank, d_home, d_picks, rows, d_hid, d_out, nullptr);
    else cuda::launch_plain_experts(bank, d_home, d_picks, rows, d_latent, d_hid, d_half, d_out, d_dump, nullptr);
    if ((err = cudaDeviceSynchronize()) != cudaSuccess) return cudaGetErrorString(err);
    if ((err = cudaGetLastError()) != cudaSuccess) return cudaGetErrorString(err);
    cudaMemcpy(hid, d_hid, hid_bytes, cudaMemcpyDeviceToHost);
    if (half_out) cudaMemcpy(half_out, d_half, hid_bytes, cudaMemcpyDeviceToHost);
    cudaMemcpy(out, d_out, pairs * kIn * sizeof(float), cudaMemcpyDeviceToHost);
    if (dump) cudaMemcpy(dump, d_dump, pairs * kHid * sizeof(float), cudaMemcpyDeviceToHost);
    if ((err = cudaGetLastError()) != cudaSuccess) return cudaGetErrorString(err);
    if (!down_only) {
        std::vector<uint32_t> list(prompt_list::capacity(pairs));
        const auto batch = prompt_list::pack(home, card, picks, pairs, list.data());
        const size_t bytes = list.size() * sizeof(uint32_t);
        auto* d_list = b.alloc<uint32_t>(bytes);
        if (!d_list) return "cudaMalloc list failed";
        cudaMemcpy(d_list, list.data(), bytes, cudaMemcpyHostToDevice);
        cudaMemset(d_hid, kPoison, hid_bytes);
        cudaMemset(d_out, kPoison, pairs * kIn * sizeof(float));
        if ((err = cudaGetLastError()) != cudaSuccess) return cudaGetErrorString(err);
        cuda::launch_plain_batch(bank, d_list, batch.groups, d_latent, d_hid, d_out, nullptr);
        if ((err = cudaDeviceSynchronize()) != cudaSuccess) return cudaGetErrorString(err);
        std::vector<uint8_t> batch_hid(hid_bytes);
        std::vector<float> batch_out(pairs * kIn);
        cudaMemcpy(batch_hid.data(), d_hid, hid_bytes, cudaMemcpyDeviceToHost);
        cudaMemcpy(batch_out.data(), d_out, pairs * kIn * sizeof(float), cudaMemcpyDeviceToHost);
        if ((err = cudaGetLastError()) != cudaSuccess) return cudaGetErrorString(err);
        if (std::memcmp(batch_hid.data(), hid, hid_bytes)) return "batched hidden codes differ";
        if (std::memcmp(batch_out.data(), out, pairs * kIn * sizeof(float))) return "batched outputs differ";
    }
    err = cudaGetLastError();
    return err == cudaSuccess ? std::string() : cudaGetErrorString(err);
}

}  // namespace strata::nano::xp::plain_card
