#pragma once
#include "dense.cuh"

namespace strata::comet {
constexpr int state_size = 8192*128 + 3*10240;

// Match the reference vectorized reduction. A block covers a single RMS group.
__global__ void rms(const float* x, const float* w, float* out) {
    const int tid=threadIdx.x, i=blockDim.x*blockIdx.x+tid;
    float4 v=reinterpret_cast<const float4*>(x)[i];
    float sum=dense_detail::warp_sum(v.x*v.x+v.y*v.y+v.z*v.z+v.w*v.w);
    __shared__ float partial[32];
    if (!(tid%32)) partial[tid/32]=sum;
    __syncthreads();
    sum=dense_detail::warp_sum(tid%32<blockDim.x/32 ? partial[tid%32] : 0.f);
    float s=rsqrtf(sum/(4*blockDim.x)+1e-5f);
    float4 g=reinterpret_cast<const float4*>(w)[i];
    reinterpret_cast<float4*>(out)[i]={s*v.x*g.x,s*v.y*g.y,s*v.z*g.z,s*v.w*g.w};
}

__device__ inline float silu(float v) { return v/(1.f+expf(-v)); }

// Store raw xBC in three channel-major planes, oldest first.
__global__ void convolve(float* history, const float* input, const float* w,
                         const float* bias, float* xbc) {
    int i=blockIdx.x*256+threadIdx.x;
    float v=0;
#pragma unroll
    for (int j=0;j<3;j++) v+=history[j*10240+i]*w[4*i+j];
    v+=input[i]*w[4*i+3];
    history[i]=history[i+10240];
    history[i+10240]=history[i+20480];
    history[i+20480]=input[i];
    xbc[i]=silu(v+bias[i]);
}

// One warp owns the 128 F32 states of a single channel. Sixteen
// consecutive heads use the same pair of B and C vectors.
__global__ void scan(float* state, const float* z, const float* xbc, const float* dt_bias,
                     const float* a, const float* d, float* y) {
    int i=blockIdx.x*8+threadIdx.x/32, lane=threadIdx.x%32;
    int head=i/64;
    float t=z[18432+head]+dt_bias[head];
    float dt=t<=20.f ? log1pf(expf(t)) : t;
    float decay=expf(dt*a[head]), value=xbc[i]*dt, sum=0;
    const float* b=xbc+8192+(head/16)*128;
#pragma unroll
    for (int k=lane;k<128;k+=32) {
        // Round the decay product before the injection FMA, as in the Ada scan.
        float s=__fmaf_rn(b[k],value,__fmul_rn(state[128*i+k],decay));
        state[128*i+k]=s;
        sum+=s*b[k+1024];
    }
    sum=dense_detail::warp_sum(sum);
    if (!lane) y[i]=sum+__fmul_rn(xbc[i],d[head]);
}

__global__ void gate(const float* z,float* y) {
    int i=blockIdx.x*256+threadIdx.x;
    y[i]*=silu(z[i]);
}

__global__ void add(float* x,const float* y) {
    int i=blockIdx.x*256+threadIdx.x;
    x[i]+=y[i];
}
} // namespace strata::comet
