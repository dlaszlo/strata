#pragma once
#include "dense.cuh"

namespace strata::comet {
struct Routing {
    float latent[1024];
    int ids[22];
    float weights[22];
};

// Bias changes the selected set only. The sigmoid probabilities, without
// bias, are normalized in the same lane order as the CUDA top-k operation.
__global__ void route(const float* logits,const float* bias,Routing* out) {
    logits+=256*blockIdx.x;
    out+=blockIdx.x;
    constexpr unsigned mask=0xffffffff;
    int lane=threadIdx.x;
    float p[8], score[8];
#pragma unroll
    for (int j=0;j<8;j++) {
        int id=j*32+lane;
        p[j]=1.f/(1.f+expf(-logits[id]));
        score[j]=p[j]+bias[id];
    }
    float total=0, weight=0;
    for (int rank=0;rank<22;rank++) {
        float best=score[0], prob=p[0];
        int id=lane;
#pragma unroll
        for (int j=1;j<8;j++) {
            if (score[j]>best) {
                best=score[j];
                prob=p[j];
                id=j*32+lane;
            }
        }
#pragma unroll
        for (int bit=16;bit;bit/=2) {
            float other=__shfl_xor_sync(mask,best,bit);
            int expert=__shfl_xor_sync(mask,id,bit);
            float value=__shfl_xor_sync(mask,prob,bit);
            if (other>best || (other==best && expert<id)) {
                best=other;
                id=expert;
                prob=value;
            }
        }
        if (lane==rank) {
            weight=prob;
            out->ids[rank]=id;
        }
        if (lane==id%32) {
            total+=prob;
            score[id/32]=-CUDART_INF_F;
        }
    }
    float inv=1.f/fmaxf(dense_detail::warp_sum(total),6.103515625e-5f);
    if (lane<22) out->weights[lane]=weight*inv*5.f;
}

__global__ void relu_squared(float* x) {
    int i=blockIdx.x*256+threadIdx.x;
    float v=fmaxf(x[i],0.f);
    x[i]=v*v;
}

__global__ void combine(const float* experts,const Routing* r,float* result) {
    int i=blockIdx.x*256+threadIdx.x;
    experts+=22*1024*blockIdx.y;
    r+=blockIdx.y;
    result+=1024*blockIdx.y;
    float sum=0;
#pragma unroll
    for (int j=0;j<22;j++) sum+=__fmul_rn(experts[j*1024+i],r->weights[j]);
    result[i]=sum;
}
} // namespace strata::comet
