#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdexcept>

namespace strata::comet {
namespace expert_detail {

constexpr unsigned mask = 0xffffffffu;
constexpr int width = 1024, hidden = 2432, blocks = hidden / 32;
using Byte = unsigned char;

struct Q8K {
    int q[8][8]; // groups of 32 packed into eight dp4a operands
    int sums[8];
    float scale;
};

struct Q8 {
    int q[8];
    float scale; // already rounded to fp16
};

struct Scratch {
    Q8K input[4];
    Q8 activation[22][blocks];
};
static_assert(sizeof(Scratch) <= 1024 * 1024);

__device__ inline float read_half(const Byte* p) {
    return __half2float(*reinterpret_cast<const __half*>(p));
}

__device__ inline float warp_max(float x) {
#pragma unroll
    for (int d = 16; d; d >>= 1)
        x = fmaxf(x, __shfl_xor_sync(mask, x, d));
    return x;
}

// Preserve the CPU's eight independent FMA chains and horizontal add order.
// Lanes 0..3 perform the separate four-lane Q4_K minimum correction.
template<int First>
__device__ inline float reduce(float x) {
#pragma unroll
    for (int d = First; d; d >>= 1)
        x = __fadd_rn(x, __shfl_down_sync(mask, x, d, 8));
    return x;
}

__device__ inline int quantize(float v, float mul) {
    return __float2int_rn(__fmul_rn(v, mul)) & 255;
}

static __global__ void quantize_input(const float* latent, Scratch* work, int stride) {
    latent += blockIdx.y * stride;
    work += blockIdx.y;
    const int lane = threadIdx.x;
    const auto* x = latent + blockIdx.x * 256;
    auto& dst = work->input[blockIdx.x];
    // Ties in absolute magnitude are broken by the first index, including
    // ties between opposite signs. The sign determines the Q8_K scale.
    float peak = 0;
    int index = lane;
#pragma unroll
    for (int i = lane; i < 256; i += 32) {
        const float a = fabsf(x[i]);
        if (a > peak) { peak = a; index = i; }
    }
    const float max_abs = warp_max(peak);
    if (peak != max_abs) index = 256;
    index = __reduce_min_sync(mask, index);
    const float mul = max_abs ? __fdiv_rn(-127.f, x[index]) : 0.f;
    if (!lane) dst.scale = max_abs ? __fdiv_rn(1.f, mul) : 0.f;
#pragma unroll
    for (int g = 0; g < 8; ++g) {
        const int q = quantize(x[32*g + lane], mul);
        const int pair = q | (__shfl_down_sync(mask, q, 1) << 8);
        const unsigned int packed = pair | (unsigned(__shfl_down_sync(mask, pair, 2)) << 16);
        if (lane % 4 == 0) dst.q[g][lane/4] = int(packed);
        const int sum = __reduce_add_sync(mask, int(static_cast<signed char>(q)));
        if (!lane) dst.sums[g] = sum;
    }
}

__device__ inline int scale6(const Byte* s, int group, bool minimum) {
    const int hi = s[(group & 3) + (minimum ? 4 : 0)];
    if (group < 4) return hi & 63;
    const int lo = s[8 + (group & 3)] >> (minimum ? 4 : 0);
    return ((hi >> 2) & 48) | (lo & 15);
}

// One 256-thread block computes 32 up rows, then quantizes their
// squared ReLU results together. Each group of eight lanes owns one row.
struct Job {
    const Byte* up;
    const Byte* down;
    static constexpr int batch = 4;
    int slots[batch];
};

template<bool Grouped, bool Packed = false>
static __global__ void up_kernel(const void* const* matrices, const int* ids, Scratch* work,
                                 const Job* jobs) {
    constexpr int n = Grouped ? Job::batch : 1;
    __shared__ float values[n][32];
    const int lane = threadIdx.x % 8;
    const int row = threadIdx.x / 8;
    const int rank = blockIdx.y;
    static_assert(!(Packed && Grouped));
    const int id = Grouped ? 0 : ids[rank];
    const auto* base = Grouped ? jobs[rank].up : static_cast<const Byte*>(matrices[Packed ? id & 255 : id]);
    const auto* p = base + (blockIdx.x * 32 + row) * 576;
    float acc[n]{}, mins[n]{};
    int slot[n];
#pragma unroll
    for (int k=0;k<n;k++) slot[k]=Grouped ? jobs[rank].slots[k] : (Packed ? id >> 8 : rank);
#pragma unroll
    for (int b = 0; b < 4; ++b, p += 144) {
        const auto* s = p + 4;
        const int g = 2 * (lane & 3);
        int dot[n]{};
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const unsigned v = reinterpret_cast<const unsigned*>(p + 16)[8*j + lane];
            const int lo = int(v & 0x0f0f0f0f);
            const int hi = int((v >> 4) & 0x0f0f0f0f);
            const int sl=scale6(s,2*j,false), sh=scale6(s,2*j+1,false);
#pragma unroll
            for (int k=0;k<n;k++) {
                const auto& y = work[max(0,slot[k])/22].input[b];
                dot[k] += sl * __dp4a(lo, y.q[2*j][lane], 0);
                dot[k] += sh * __dp4a(hi, y.q[2*j+1][lane], 0);
            }
        }
#pragma unroll
        for (int k=0;k<n;k++) {
            const auto& y = work[max(0,slot[k])/22].input[b];
            const int correction = scale6(s,g,true)*y.sums[g] + scale6(s,g+1,true)*y.sums[g+1];
            mins[k] = __fmaf_rn(__fmul_rn(-y.scale, read_half(p + 2)), float(correction), mins[k]);
            acc[k] = __fmaf_rn(__fmul_rn(y.scale, read_half(p)), float(dot[k]), acc[k]);
        }
    }
#pragma unroll
    for (int k=0;k<n;k++) {
        const float a = fmaxf(0.f, __fadd_rn(reduce<4>(acc[k]), reduce<2>(mins[k])));
        if (!lane) values[k][row] = __fmul_rn(a, a);
    }
    __syncthreads();
    const int k=threadIdx.x/32, t=threadIdx.x%32;
    if (k<n && slot[k]>=0) {
        auto& dst = work[slot[k]/22].activation[slot[k]%22][blockIdx.x];
        const float v = values[k][t];
        const float peak = warp_max(v);
        if (!t) dst.scale = __half2float(__float2half_rn(__fdiv_rn(peak,127.f)));
        const int q = quantize(v, peak ? __fdiv_rn(127.f,peak) : 0.f);
        const int pair = q | (__shfl_down_sync(mask,q,1) << 8);
        const int packed = pair | (__shfl_down_sync(mask,pair,2) << 16);
        if (t%4==0) dst.q[t/4]=packed;
    }
}

// Q5_0 and Q8_0 blocks have only two-byte alignment. Each lane needs
// four consecutive signed weights, packed into one dp4a operand.
template<bool Q5>
__device__ inline int weights(const Byte* p, int lane) {
    const auto* words = reinterpret_cast<const unsigned short*>(p);
    if constexpr (!Q5)
        return int(words[1 + 2*lane] | (unsigned(words[2 + 2*lane]) << 16));
    const int j = 3 + 2*(lane & 3);
    const unsigned packed = words[j] | (unsigned(words[j + 1]) << 16);
    const unsigned lo = (packed >> (lane < 4 ? 0 : 4)) & 0x0f0f0f0f;
    const unsigned high = (p[2 + lane/2] >> (4*(lane & 1))) & 15;
    // Spread four bits into byte sign masks. A cleared fifth bit means -16.
    const unsigned bits = (high * 0x00204081u) & 0x01010101u;
    return int(lo | ((bits ^ 0x01010101u) * 0xf0u));
}

template<bool Q5, bool Grouped = false, bool Packed = false>
static __global__ void down_kernel(const void* const* matrices, const int* ids,
                                  const Scratch* work, float* out, const Job* jobs) {
    constexpr int stride = Q5 ? 22 : 34;
    constexpr int n = Grouped ? Job::batch : 1;
    const int rank = blockIdx.y;
    const int row = blockIdx.x * 16 + threadIdx.x / 8;
    const int lane = threadIdx.x % 8;
    static_assert(!(Packed && Grouped));
    const int id = Grouped ? 0 : ids[rank];
    const auto* base = Grouped ? jobs[rank].down : static_cast<const Byte*>(matrices[Packed ? id & 255 : id]);
    const auto* p = base + row*blocks*stride;
    float acc[n]{};
    int slot[n];
#pragma unroll
    for (int k=0;k<n;k++) slot[k]=Grouped ? jobs[rank].slots[k] : (Packed ? id >> 8 : rank);
#pragma unroll 4
    for (int j = 0; j < blocks; ++j, p += stride) {
        const int w=weights<Q5>(p,lane);
        const float d=read_half(p);
#pragma unroll
        for (int k=0;k<n;k++) {
            const int i=slot[k]<0 ? slot[0] : slot[k];
            const auto& y = work[i/22].activation[i%22][j];
            const int dot = __dp4a(w,y.q[lane],0);
            acc[k] = __fmaf_rn(__fmul_rn(d,y.scale),float(dot),acc[k]);
        }
    }
#pragma unroll
    for (int k=0;k<n;k++) {
        const float result = reduce<4>(acc[k]);
        if (!lane && slot[k]>=0) out[(Packed ? rank : slot[k])*width+row] = result;
    }
}

// One launch per operation for all rows resident on this card. The low
// byte selects the device's weight slot. The remaining bits select a
// unique scratch row (token * 22 + local rank). Only outputs are packed.
inline void packed_launch(const void* const* up, const void* const* down, int type,
                          const float* latent, const int* ids, int tokens, int count,
                          float* out, Scratch* work, cudaStream_t stream) {
    if (tokens < 1 || count < 1 || count > 22*tokens || (type != 6 && type != 8))
        throw std::invalid_argument("invalid Comet packed experts");
    quantize_input<<<dim3(4,tokens),32,0,stream>>>(latent,work,width);
    up_kernel<false,true><<<dim3(blocks,count),256,0,stream>>>(up,ids,work,nullptr);
    const dim3 grid(width/16,count);
    if (type == 6) down_kernel<true,false,true><<<grid,128,0,stream>>>(down,ids,work,out,nullptr);
    else down_kernel<false,false,true><<<grid,128,0,stream>>>(down,ids,work,out,nullptr);
}

} // namespace expert_detail

// Device tables contain one GGUF matrix address per expert id. Every
// requested id must be resident on this device. The caller owns scratch
// (1 MiB, cudaMalloc alignment) until stream completion and checks errors.
// Results are unweighted in the supplied selection order, as in cpu_experts.
inline void gpu_experts(const void* const* up, const void* const* down, int down_type,
                        const float* latent, const int* ids, int count, float* outputs,
                        void* scratch, cudaStream_t stream) {
    namespace ed = expert_detail;
    if (!count) return;
    if (count < 0 || count > 22 || (down_type != 6 && down_type != 8) ||
        !up || !down || !latent || !ids || !outputs || !scratch)
        throw std::invalid_argument("invalid Comet CUDA expert arguments");
    auto* work = static_cast<ed::Scratch*>(scratch);
    ed::quantize_input<<<4, 32, 0, stream>>>(latent, work, 1024);
    ed::up_kernel<false><<<dim3(ed::blocks, count), 256, 0, stream>>>(up, ids, work, nullptr);
    const dim3 grid(ed::width / 16, count);
    if (down_type == 6) ed::down_kernel<true><<<grid, 128, 0, stream>>>(down, ids, work, outputs, nullptr);
    else ed::down_kernel<false><<<grid, 128, 0, stream>>>(down, ids, work, outputs, nullptr);
}

} // namespace strata::comet
