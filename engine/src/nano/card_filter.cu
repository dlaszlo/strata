#include "card_filter.hpp"
#include <cuda_runtime.h>
#include <math_constants.h>
#include <stdexcept>
#include <string>

namespace strata::nano::sampling {
namespace {
constexpr int kBlocks = 128, kThreads = 256;
struct Item { int id; float logit; };

void check(cudaError_t rc) {
    if (rc != cudaSuccess) throw std::runtime_error(std::string("card filter: ") + cudaGetErrorString(rc));
}

struct Restore {
    int device;
    Restore() { check(cudaGetDevice(&device)); }
    ~Restore() { cudaSetDevice(device); }
};

__device__ float warp_max(float x) {
    for (int d = 16; d; d >>= 1) x = fmaxf(x, __shfl_down_sync(0xffffffffu, x, d));
    return x;
}

// +inf marks any nonfinite input, including a NaN on a discarded rank.
// Copy just the block maxima first. logf and the inclusive cut are host F32,
// exactly as in detail::min_p, even when the maximum is on the other card.
__global__ void maxima(const float* x, int n, float* out, unsigned* count) {
    __shared__ float sm[kThreads / 32];
    int tid = int(threadIdx.x);
    float m = -FLT_MAX;
    for (int i = int(blockIdx.x) * kThreads + tid; i < n; i += kThreads * kBlocks)
        m = isfinite(x[i]) ? fmaxf(m, x[i]) : CUDART_INF_F;
    m = warp_max(m);
    if ((tid & 31) == 0) sm[tid >> 5] = m;
    __syncthreads();
    if (tid < 32) {
        float v = warp_max(tid < kThreads / 32 ? sm[tid] : -FLT_MAX);
        if (!tid) {
            out[blockIdx.x] = v;
            if (!blockIdx.x) *count = 0;
        }
    }
}

__global__ void gather(const float* x, int n, int base, float cut, Item* out, unsigned* count) {
    int i = int(blockIdx.x) * kThreads + int(threadIdx.x);
    const int lane = threadIdx.x & 31;
    const float v = i < n ? x[i] : -FLT_MAX;
    const unsigned mask = __ballot_sync(0xffffffffu, i < n && v >= cut);
    if (!mask) return;
    unsigned start = 0;
    if (!lane) start = atomicAdd(count, unsigned(__popc(mask)));
    start = __shfl_sync(0xffffffffu, start, 0);
    if ((mask >> lane) & 1u) out[start + __popc(mask & ((1u << lane) - 1u))] = {base + i, v};
}
} // namespace

struct CardFilter::Part {
    int device;
    float* max_d = nullptr;
    unsigned* count_d = nullptr;
    Item* data = nullptr;
    float max_h[kBlocks];
    unsigned count = 0;
    std::vector<Item> items;
    explicit Part(int d) : device(d) {}
    void allocate() {
        check(cudaSetDevice(device));
        check(cudaMalloc(&max_d, kBlocks * sizeof(float)));
        check(cudaMalloc(&count_d, sizeof(unsigned)));
        check(cudaMalloc(&data, 262144 * sizeof(Item)));
    }
    ~Part() {
        int saved = 0;
        if (cudaGetDevice(&saved) == cudaSuccess && cudaSetDevice(device) == cudaSuccess) {
            cudaFree(data);
            cudaFree(count_d);
            cudaFree(max_d);
            cudaSetDevice(saved);
        }
    }
};

CardFilter::CardFilter() = default;
CardFilter::~CardFilter() = default;

bool CardFilter::begin(const Settings& s) {
    settings_ = s;
    pending_ = false;
    return active_ = s.top_k <= 0 && s.top_p >= 1.f && s.min_p > 0.f && s.min_p <= 1.f;
}

bool CardFilter::collect(LogitPart first, LogitPart second) {
    pending_ = false;
    if (!active_) return false;
    if (!first.logits || first.size <= 0 || first.size > 262144 || second.size < 0 ||
        second.size > 262144 - first.size || (second.size && !second.logits))
        throw std::invalid_argument("card filter: invalid output parts");
    Restore restore;
    const LogitPart src[] = {first, second};
    const int n = second.size ? 2 : 1;
    for (int i = 0; i < n; ++i) {
        if (!parts_[i] || parts_[i]->device != src[i].device) {
            auto next = std::make_unique<Part>(src[i].device);
            next->allocate();
            parts_[i] = std::move(next);
        }
        auto& p = *parts_[i];
        check(cudaSetDevice(p.device));
        maxima<<<kBlocks, kThreads>>>(src[i].logits, src[i].size, p.max_d, p.count_d);
        check(cudaGetLastError());
    }
    float maximum = -FLT_MAX;
    for (int i = 0; i < n; ++i) {
        auto& p = *parts_[i];
        check(cudaSetDevice(p.device));
        check(cudaMemcpy(p.max_h, p.max_d, sizeof p.max_h, cudaMemcpyDeviceToHost));
        maximum = std::max(maximum, *std::max_element(p.max_h, p.max_h + kBlocks));
    }
    if (!std::isfinite(maximum)) return false;
    const float threshold = maximum + logf(settings_.min_p);
    for (int i = 0; i < n; ++i) {
        auto& p = *parts_[i];
        check(cudaSetDevice(p.device));
        gather<<<(src[i].size + kThreads - 1) / kThreads, kThreads>>>(
            src[i].logits, src[i].size, i ? first.size : 0, threshold, p.data, p.count_d);
        check(cudaGetLastError());
    }
    tokens_.clear();
    for (int i = 0; i < n; ++i) {
        auto& p = *parts_[i];
        check(cudaSetDevice(p.device));
        check(cudaMemcpy(&p.count, p.count_d, sizeof p.count, cudaMemcpyDeviceToHost));
        if (p.count > unsigned(src[i].size)) throw std::runtime_error("card filter: count overflow");
        if (!p.count) continue;
        p.items.resize(p.count);
        check(cudaMemcpy(p.items.data(), p.data, sizeof(Item) * p.count, cudaMemcpyDeviceToHost));
        // Warp reservation order is unspecified. The reference keeps input ID
        // order even for ties, which fixes the host cumulative sums and draws.
        std::sort(p.items.begin(), p.items.end(), [](Item a, Item b) { return a.id < b.id; });
        for (auto v : p.items) tokens_.push_back({v.id, v.logit, 0.f});
    }
    if (tokens_.empty() || tokens_.size() < settings_.min_keep) return false;
    ++rows_;
    pending_ = true;
    return true;
}

Candidates CardFilter::take() {
    if (!pending_) return {nullptr, 0, -1, false};
    pending_ = false;
    return {tokens_.data(), tokens_.size(), -1, false};
}
} // namespace strata::nano::sampling
