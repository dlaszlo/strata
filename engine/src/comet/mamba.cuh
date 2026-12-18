#pragma once
#include "dense.cuh"

namespace strata::comet {
constexpr int state_size = 8192*128 + 3*10240;
constexpr int mamba_projection = 18560;

// A rejection can follow at most depth-1 accepted proposals. Keep the
// state after the seed plus the projected inputs of that prefix.
constexpr size_t replay_floats(int depth) {
    return state_size + size_t(depth-1)*mamba_projection;
}

// Match the reference vectorized reduction. A block covers a single RMS group.
__global__ void rms(const float* x, const float* w, float* out, int stride=0) {
    const int tid=threadIdx.x, i=blockDim.x*blockIdx.x+tid;
    const int row=blockIdx.y*gridDim.x*blockDim.x;
    float4 v=reinterpret_cast<const float4*>(x)[row+i];
    float sum=dense_detail::warp_sum(v.x*v.x+v.y*v.y+v.z*v.z+v.w*v.w);
    __shared__ float partial[32];
    if (!(tid%32)) partial[tid/32]=sum;
    __syncthreads();
    sum=dense_detail::warp_sum(tid%32<blockDim.x/32 ? partial[tid%32] : 0.f);
    float s=rsqrtf(sum/(4*blockDim.x)+1e-5f);
    float4 g=reinterpret_cast<const float4*>(w)[i];
    reinterpret_cast<float4*>(out)[(stride ? blockIdx.y*(stride/4) : row)+i]={s*v.x*g.x,s*v.y*g.y,s*v.z*g.z,s*v.w*g.w};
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
    y[blockIdx.y*8192+i]*=silu(z[blockIdx.y*18560+i]);
}

__global__ void add(float* x,const float* y) {
    int i=blockIdx.x*256+threadIdx.x;
    x[i]+=y[i];
}

namespace mamba_detail {

// Each short time slice has direct access to its three preceding raw rows.
// The incoming convolution history stays immutable until every slice is done.
constexpr int slice=8;
static __global__ void convolve_rows(const float* history, const float* z, const float* w,
                                     const float* bias, float* xbc, int n) {
    const int i=blockIdx.x*256+threadIdx.x, first=blockIdx.y*slice;
    const float4 weights=reinterpret_cast<const float4*>(w)[i];
    const float* prev=first ? z+(first-3)*18560+8192 : history;
    const int stride=first ? 18560 : 10240;
    float x0=prev[i], x1=prev[stride+i], x2=prev[2*stride+i];
    const float offset=bias[i];
#pragma unroll
    for (int j=0;j<slice;j++) {
        const int t=first+j;
        if (t>=n) break;
        const float x3=z[t*18560+8192+i];
        float v=0;
        v+=x0*weights.x;
        v+=x1*weights.y;
        v+=x2*weights.z;
        v+=x3*weights.w;
        xbc[t*10240+i]=silu(v+offset);
        x0=x1;
        x1=x2;
        x2=x3;
    }
}

// Compute the time step and decay just once per head per row. The first
// 40 blocks also update the history, including tiles shorter than three.
static __global__ void prepare(float* history, const float* z, const float* dt_bias,
                               const float* a, float2* steps, int n, float* snapshots, int keep,
                               const float* prior) {
    const int i=blockIdx.x*256+threadIdx.x;
    if (i<10240) {
        // Keep the original three convolution rows available until the
        // earlier speculative boundaries have been materialized.
        for (int end=1;end<=keep;end++) {
            auto* dst=snapshots+(end-1)*state_size+8192*128;
#pragma unroll
            for (int j=0;j<3;j++) {
                const int t=end-3+j;
                dst[j*10240+i]=t<0 ? prior[(t+3)*10240+i] : z[t*18560+8192+i];
            }
        }
#pragma unroll
        for (int j=0;j<3;j++) {
            const int t=n-3+j;
            history[j*10240+i]=t<0 ? prior[(t+3)*10240+i] : z[t*18560+8192+i];
        }
    }
    if (i<n*128) {
        const int row=i/128, head=i%128;
        const float t=z[row*18560+18432+head]+dt_bias[head];
        const float dt=t<=20.f ? log1pf(expf(t)) : t;
        steps[i]=make_float2(dt,expf(dt*a[head]));
    }
}

// Two adjacent channels in one warp share B, C and decay. Keep both
// 128-element state vectors distributed across lanes for the entire tile.
// Only the first and last states cross device memory. Time order and the
// four-term lane reductions stay identical to the single-token scan.
template<bool Restore=false>
static __global__ void scan_rows(float* __restrict__ state, const float2* __restrict__ steps,
                                 const float* __restrict__ xbc, const float* d,
                                 float* __restrict__ y, int n, float* __restrict__ snapshots, int keep,
                                 const float* seed) {
    const int i=2*(blockIdx.x*8+threadIdx.x/32), lane=threadIdx.x%32;
    const int head=i/64;
    const float skip=Restore ? 0.f : d[head];
    const float* input=Restore ? seed : state;
    float u[4], v[4];
#pragma unroll
    for (int j=0;j<4;j++) {
        u[j]=input[128*i+lane+32*j];
        v[j]=input[128*(i+1)+lane+32*j];
    }
    for (int t=0;t<n;t++) {
        const float2 step=steps[t*128+head];
        const float* row=xbc+t*10240;
        const float2 x=reinterpret_cast<const float2*>(row)[i/2];
        const float du=x.x*step.x, dv=x.y*step.x;
        const float* b=row+8192+(head/16)*128;
        float su=0, sv=0;
#pragma unroll
        for (int j=0;j<4;j++) {
            const int k=lane+32*j;
            u[j]=__fmaf_rn(b[k],du,__fmul_rn(u[j],step.y));
            v[j]=__fmaf_rn(b[k],dv,__fmul_rn(v[j],step.y));
            if constexpr (Restore) continue;
            if (t<keep) {
                snapshots[t*state_size+128*i+k]=u[j];
                snapshots[t*state_size+128*(i+1)+k]=v[j];
            }
            su+=u[j]*b[k+1024];
            sv+=v[j]*b[k+1024];
        }
        if constexpr (Restore) continue;
        su=dense_detail::warp_sum(su);
        sv=dense_detail::warp_sum(sv);
        if (!lane) reinterpret_cast<float2*>(y+t*8192)[i/2]=
            make_float2(su+__fmul_rn(x.x,skip),sv+__fmul_rn(x.y,skip));
    }
#pragma unroll
    for (int j=0;j<4;j++) {
        state[128*i+lane+32*j]=u[j];
        state[128*(i+1)+lane+32*j]=v[j];
    }
}
} // namespace mamba_detail

// Read the saved boundary in place and write the committed state once.
// Replay needs neither output reductions nor the gate and RMS kernels.
inline void replay_mamba(float* state,const float* seed,const float* conv,const float* bias,
                         const float* dt_bias,const float* a,float* xbc,float* scratch,
                         int n,cudaStream_t stream) {
    if (n<1 || n>mamba_detail::slice) throw std::invalid_argument("invalid Comet replay prefix");
    const auto* z=seed+state_size;
    const auto* prior=seed+8192*128;
    auto* steps=reinterpret_cast<float2*>(scratch);
    mamba_detail::convolve_rows<<<40,256,0,stream>>>(prior,z,conv,bias,xbc,n);
    mamba_detail::prepare<<<40,256,0,stream>>>(state+8192*128,z,dt_bias,a,steps,n,nullptr,0,prior);
    mamba_detail::scan_rows<true><<<512,256,0,stream>>>(state,steps,xbc,nullptr,nullptr,n,nullptr,0,seed);
}

// The caller supplies contiguous z, xbc, y and
// normalized matrices with respectively 18560, 10240, 8192 and 8192
// columns. The beginning of normalized holds steps until scan_rows returns.
inline void mamba_batch(float* state,const float* z,const float* conv,const float* bias,
                        const float* dt_bias,const float* a,const float* d,const float* group_norm,
                        float* xbc,float* y,float* normalized,int n,cudaStream_t stream,float* snapshots=nullptr,
                        bool replay=false) {
    if (n<1 || n>2048) throw std::invalid_argument("invalid Comet Mamba batch");
    float* history=state+8192*128;
    auto* steps=reinterpret_cast<float2*>(normalized);
    const int keep=snapshots ? (replay && n>1 ? 1 : n-1) : 0;
    if (snapshots && replay && n>2) {
        // The last proposal never needs a rollback snapshot. Copy before
        // reusing z for the output projection, in the same stream.
        const auto err=cudaMemcpyAsync(snapshots+state_size,z+mamba_projection,
            size_t(n-2)*mamba_projection*sizeof(float),cudaMemcpyDeviceToDevice,stream);
        if (err!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(err));
    }
    constexpr int slice=mamba_detail::slice;
    mamba_detail::convolve_rows<<<dim3(40,(n+slice-1)/slice),256,0,stream>>>(
        history,z,conv,bias,xbc,n);
    mamba_detail::prepare<<<n<80 ? 40 : (n+1)/2,256,0,stream>>>(history,z,dt_bias,a,steps,n,snapshots,keep,history);
    mamba_detail::scan_rows<<<512,256,0,stream>>>(state,steps,xbc,d,y,n,snapshots,keep,nullptr);
    gate<<<dim3(32,n),256,0,stream>>>(z,y);
    rms<<<dim3(8,n),256,0,stream>>>(y,group_norm,normalized);
}
} // namespace strata::comet
