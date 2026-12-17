#pragma once
#include "dense.cuh"

namespace strata::comet {
// Only the draft head uses centered LayerNorm. The target and fusion
// projections use weighted RMS, including the input to this block.
__global__ void head_norm(const float* x,const float* w,float* out) {
    int t=threadIdx.x;
    float sum=0,squares=0;
    for (int j=t;j<4096;j+=1024) {
        float v=x[j];
        sum+=v;
        squares+=v*v;
    }
    sum=dense_detail::warp_sum(sum);
    squares=dense_detail::warp_sum(squares);
    __shared__ float2 partial[32];
    if (t%32==0) partial[t/32]={sum,squares};
    __syncthreads();
    auto pair=partial[t%32];
    float mean=dense_detail::warp_sum(pair.x)/4096;
    float var=dense_detail::warp_sum(pair.y)/4096-mean*mean;
    float scale=rsqrtf(var+1e-5f);
    for (int j=t;j<4096;j+=1024) out[j]=(x[j]-mean)*scale*w[j];
}
} // namespace strata::comet
