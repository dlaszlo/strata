#pragma once
#include "mamba.cuh"
#include <cublas_v2.h>
#include <stdexcept>
#include <algorithm>
#include <string>

namespace strata::comet::ssd_detail {
// Mamba-2 state space duality. For a head and a chunk, let P[t] be the
// inclusive sum of dt within this chunk, Xd[t]=X[t]*dt[t]. Then
//   Y[t] = S_in^T C[t] exp(A P[t]) + D X[t]
//        + sum_{i<=t} Xd[i] (B[i]^T C[t]) exp(A (P[t]-P[i]))
//   S_out = S_in exp(A P[last]) + sum_i B[i] Xd[i]^T exp(A (P[last]-P[i])).
// Only S crosses chunks. Its storage is the regular F32 decode state.
constexpr int chunk=128, heads=128, channels=64, rank=128, groups=8;
struct Workspace {
    float prefix[chunk][heads];
    float cb[groups][chunk][chunk];
    float scaled_c[heads][chunk][rank];
    __half end_b[heads][chunk][rank];
    __half xd[heads][chunk][channels];
    __half causal[heads][chunk][chunk];
};
static_assert(sizeof(Workspace)<=256ull*22*1024*sizeof(float));

inline void check_blas(cublasStatus_t status) {
    if (status!=CUBLAS_STATUS_SUCCESS)
        throw std::runtime_error(std::string("Comet SSD cuBLAS: ")+cublasGetStatusString(status));
}
struct Handle {
    cublasHandle_t blas=nullptr;
    Handle() { check_blas(cublasCreate(&blas)); }
    Handle(const Handle&)=delete;
    Handle& operator=(const Handle&)=delete;
    ~Handle() { if (blas) cublasDestroy(blas); }
};

static __global__ void sum_steps(const float2* steps,int n,Workspace* w) {
    const int h=threadIdx.x;
    float p=0;
    for (int t=0;t<n;t++) {
        p+=steps[t*heads+h].x;
        w->prefix[t][h]=p;
    }
}

static __global__ void prepare_chunk(const float* xbc,const float2* steps,const float* a,
                                     int n,Workspace* w) {
    const int h=blockIdx.x, t=blockIdx.y, j=threadIdx.x;
    const int group=h/16;
    const float* row=xbc+t*10240;
    const float p=w->prefix[t][h], last=w->prefix[n-1][h], rate=a[h];
    const float* b=row+8192+group*rank;
    w->scaled_c[h][t][j]=b[1024+j]*expf(rate*p);
    w->end_b[h][t][j]=__float2half_rn(b[j]*expf(rate*(last-p)));
    if (j<channels) w->xd[h][t][j]=__float2half_rn(row[h*channels+j]*steps[t*heads+h].x);
    if (j<n) {
        const float coef=j<=t ? w->cb[group][t][j]*expf(rate*(p-w->prefix[j][h])) : 0.f;
        w->causal[h][t][j]=__float2half_rn(coef);
    }
}

static __global__ void decay(float* state,const float* a,int n,const Workspace* w) {
    const int h=blockIdx.y;
    state[h*channels*rank+blockIdx.x*256+threadIdx.x]*=expf(a[h]*w->prefix[n-1][h]);
}

static __global__ void skip(float* y,const float* xbc,const float* d) {
    const int i=blockIdx.x*256+threadIdx.x;
    y[blockIdx.y*8192+i]+=xbc[blockIdx.y*10240+i]*d[i/channels];
}

inline void run(Handle& handle,Workspace* w,float* state,const float* z,const float* conv,
                const float* bias,const float* dt_bias,const float* a,const float* d,
                const float* group_norm,float* xbc,float* y,float* normalized,int n,cudaStream_t stream) {
    if (n<256 || n>2048 || !w) throw std::invalid_argument("invalid Comet SSD tile");
    check_blas(cublasSetStream(handle.blas,stream));
    float* history=state+8192*128;
    auto* all_steps=reinterpret_cast<float2*>(normalized);
    constexpr int slice=mamba_detail::slice;
    mamba_detail::convolve_rows<<<dim3(40,(n+slice-1)/slice),256,0,stream>>>(
        history,z,conv,bias,xbc,n);
    mamba_detail::prepare<<<(n+1)/2,256,0,stream>>>(history,z,dt_bias,a,all_steps,n,nullptr,0,history);

    // Every matrix below uses column-major BLAS layout. Batch strides
    // are in elements. Only the linear activation products use FP16 inputs.
    const float one=1.f,zero=0.f;
    for (int begin=0;begin<n;begin+=chunk) {
        const int len=std::min(chunk,n-begin);
        const float* x=xbc+begin*10240;
        float* output=y+begin*8192;
        const float2* dt=all_steps+begin*heads;
        sum_steps<<<1,heads,0,stream>>>(dt,len,w);
        check_blas(cublasSgemmStridedBatched(handle.blas,CUBLAS_OP_T,CUBLAS_OP_N,
            len,len,rank,&one,x+8192,10240,rank,x+9216,10240,rank,
            &zero,&w->cb[0][0][0],chunk,chunk*chunk,groups));
        prepare_chunk<<<dim3(heads,len),rank,0,stream>>>(x,dt,a,len,w);
        check_blas(cublasSgemmStridedBatched(handle.blas,CUBLAS_OP_T,CUBLAS_OP_N,
            channels,len,rank,&one,state,rank,channels*rank,
            &w->scaled_c[0][0][0],rank,chunk*rank,&zero,output,8192,channels,heads));
        check_blas(cublasGemmStridedBatchedEx(handle.blas,CUBLAS_OP_N,CUBLAS_OP_N,
            channels,len,len,&one,w->xd,CUDA_R_16F,channels,chunk*channels,
            w->causal,CUDA_R_16F,chunk,chunk*chunk,&one,output,CUDA_R_32F,8192,channels,heads,
            CUBLAS_COMPUTE_32F,CUBLAS_GEMM_DEFAULT));
        decay<<<dim3(channels*rank/256,heads),256,0,stream>>>(state,a,len,w);
        check_blas(cublasGemmStridedBatchedEx(handle.blas,CUBLAS_OP_N,CUBLAS_OP_T,
            rank,channels,len,&one,w->end_b,CUDA_R_16F,rank,chunk*rank,
            w->xd,CUDA_R_16F,channels,chunk*channels,&one,state,CUDA_R_32F,rank,rank*channels,heads,
            CUBLAS_COMPUTE_32F,CUBLAS_GEMM_DEFAULT));
    }
    skip<<<dim3(32,n),256,0,stream>>>(y,xbc,d);
    gate<<<dim3(32,n),256,0,stream>>>(z,y);
    rms<<<dim3(8,n),256,0,stream>>>(y,group_norm,normalized);
}
} // namespace strata::comet::ssd_detail
