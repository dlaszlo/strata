#pragma once
#include <cuda_runtime.h>

namespace strata::comet::draft_top {
using Key = unsigned long long;
constexpr int vocab = 131072, threads = 256, blocks = vocab/threads;

// Ordered integer keys preserve subnormals under CUDA fast math. Negating
// the token index in the low word gives the earliest maximum on ties.
// As in std::max_element, a leading NaN wins (and is then rejected),
// while a later NaN never replaces an existing value.
__device__ inline Key key(unsigned bits, unsigned token) {
    const unsigned magnitude = bits & 0x7fffffffu;
    if (magnitude > 0x7f800000u) return token ? 0 : ~Key{0};
    if (!magnitude) bits = 0;
    const unsigned ordered = bits & 0x80000000u ? ~bits : bits ^ 0x80000000u;
    return (Key(ordered) << 32) | ~token;
}

__device__ inline Key warp_max(Key x) {
#pragma unroll
    for (int d = 16; d; d >>= 1) {
        const Key y = __shfl_xor_sync(0xffffffffu, x, d);
        x = x > y ? x : y;
    }
    return x;
}

template<bool Final>
static __global__ void reduce(const float* logits, Key* partial) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    const Key best = warp_max(Final ? partial[i] : key(__float_as_uint(logits[i]), i));
    __shared__ Key warps[blocks/32];
    if (threadIdx.x % 32 == 0) warps[threadIdx.x / 32] = best;
    __syncthreads();
    if (threadIdx.x < 32) {
        const Key winner = warp_max(threadIdx.x < blockDim.x / 32 ? warps[threadIdx.x] : Key{0});
        if (!threadIdx.x) partial[Final ? blocks : blockIdx.x] = winner;
    }
}

// The vocabulary projection's scratch is dead before this reduction.
inline Key* launch(const float* scores, void* scratch) {
    static_assert((blocks+1)*sizeof(Key) <= (1<<20));
    auto* partial = static_cast<Key*>(scratch);
    reduce<false><<<blocks, threads>>>(scores, partial);
    reduce<true><<<1, blocks>>>(nullptr, partial);
    return partial + blocks;
}

inline int token(Key winner) {
    const auto ordered = static_cast<unsigned>(winner >> 32);
    if (ordered <= 0x007fffffu || ordered >= 0xff800000u) return -1;
    return int(~static_cast<unsigned>(winner));
}
} // namespace strata::comet::draft_top
