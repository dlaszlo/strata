#pragma once
#include "cuda_experts.cuh"

namespace strata::comet::expert_detail {

// A warp computes a 32-output by 16-token tile of one expert. Positions
// index the original token/rank order. Padded columns read a valid token,
// take part in warp collectives, and never write to the output.
struct TensorJob {
    const Byte *up, *down;
    static constexpr int batch=16;
    int slots[batch];
};

namespace tc {
constexpr int warps=4;

__device__ __forceinline__ void mma(int (&v)[4],int a0,int a1,int a2,int a3,int b0,int b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                 "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%10,%10,%10,%10};"
                 : "=r"(v[0]),"=r"(v[1]),"=r"(v[2]),"=r"(v[3])
                 : "r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(b0),"r"(b1),"r"(0));
#else
    asm volatile("trap;");
#endif
}

__device__ __forceinline__ int valid(const TensorJob& job,int column) {
    return job.slots[column]<0 ? job.slots[0] : job.slots[column];
}

static __global__ void up(const TensorJob* jobs,Scratch* work) {
    const int warp=threadIdx.x/32, lane=threadIdx.x%32, r=lane/4, k=lane%4;
    const TensorJob& job=jobs[blockIdx.y];
    const int block=blockIdx.x*warps+warp;
    float accum[4][4]={};
    // Keep integer partial sums for each Q4_K block. Every 32 codes have
    // their own 6-bit scale and minimum. Apply the two FP16 factors once.
#pragma unroll 1
    for (int b=0;b<4;b++) {
        int dots[4][4]={}, corrections[4][4]={};
#pragma unroll 2
        for (int g=0;g<8;g++) {
            int a[4][2], sc[4], mn[4];
#pragma unroll
            for (int i=0;i<4;i++) {
                const Byte* w=job.up+(block*32+r+8*i)*576+144*b;
                sc[i]=scale6(w+4,g,false);
                mn[i]=scale6(w+4,g,true);
                const auto* packed=reinterpret_cast<const unsigned*>(w+16)+8*(g/2)+k;
#pragma unroll
                for (int h=0;h<2;h++) a[i][h]=(packed[4*h]>>(4*(g%2)))&0x0f0f0f0f;
            }
#pragma unroll
            for (int j=0;j<2;j++) {
                const auto& input=work[valid(job,8*j+r)/22].input[b];
                const int s0=work[valid(job,8*j+2*k)/22].input[b].sums[g];
                const int s1=work[valid(job,8*j+2*k+1)/22].input[b].sums[g];
#pragma unroll
                for (int i=0;i<4;i+=2) {
                    int v[4];
                    mma(v,a[i][0],a[i+1][0],a[i][1],a[i+1][1],input.q[g][k],input.q[g][k+4]);
#pragma unroll
                    for (int h=0;h<4;h++) {
                        dots[i+h/2][2*j+h%2]+=v[h]*sc[i+h/2];
                        corrections[i+h/2][2*j+h%2]+=(h%2 ? s1 : s0)*mn[i+h/2];
                    }
                }
            }
        }
#pragma unroll
        for (int i=0;i<4;i++) {
            const Byte* p=job.up+(block*32+r+8*i)*576+144*b;
            const float d=read_half(p), m=read_half(p+2);
#pragma unroll
            for (int j=0;j<4;j++) {
                const float s=work[valid(job,8*(j/2)+2*k+j%2)/22].input[b].scale;
                accum[i][j]=__fmaf_rn(d*s,float(dots[i][j]),accum[i][j]);
                accum[i][j]=__fmaf_rn(-m*s,float(corrections[i][j]),accum[i][j]);
            }
        }
    }

    // Transpose MMA fragments into contiguous 32-channel groups for the
    // squared ReLU and Q8_0 quantizer shared with the scalar expert path.
    __shared__ float values[warps][16][36];
#pragma unroll
    for (int i=0;i<4;i++) {
#pragma unroll
        for (int j=0;j<4;j++) {
            const float v=fmaxf(accum[i][j],0.f);
            values[warp][8*(j/2)+2*k+j%2][r+8*i]=v*v;
        }
    }
    __syncwarp();
    for (int col=0;col<16;col++) {
        const int slot=job.slots[col];
        if (slot<0) break;
        auto& dst=work[slot/22].activation[slot%22][block];
        const float v=values[warp][col][lane];
        const float peak=warp_max(v);
        if (!lane) dst.scale=__half2float(__float2half_rn(__fdiv_rn(peak,127.f)));
        const int q=quantize(v,peak ? __fdiv_rn(127.f,peak) : 0.f);
        const unsigned int pair=q | (unsigned(__shfl_down_sync(mask,q,1))<<8);
        const unsigned int packed=pair | (__shfl_down_sync(mask,pair,2)<<16);
        if (lane%4==0) dst.q[lane/4]=int(packed);
    }
}

template<bool Q5>
static __global__ void down(const TensorJob* jobs,const Scratch* work,float* out) {
    const int warp=threadIdx.x/32, lane=threadIdx.x%32, r=lane/4, k=lane%4;
    const TensorJob& job=jobs[blockIdx.y];
    const int first=(blockIdx.x*warps+warp)*32;
    constexpr int stride=Q5 ? 22 : 34;
    float accum[4][4]={};
#pragma unroll 2
    for (int g=0;g<blocks;g++) {
        int a[4][2];
        float d[4];
#pragma unroll
        for (int i=0;i<4;i++) {
            const auto* w=job.down+((first+r+8*i)*blocks+g)*stride;
            d[i]=read_half(w);
            a[i][0]=weights<Q5>(w,k);
            a[i][1]=weights<Q5>(w,k+4);
        }
#pragma unroll
        for (int j=0;j<2;j++) {
            const int s=valid(job,8*j+r);
            const auto& input=work[s/22].activation[s%22][g];
            // MMA column r is supplied by lane group r. Its scale is
            // needed by every lane computing that column's output.
            const float scale=input.scale;
            const float s0=__shfl_sync(mask,scale,8*k);
            const float s1=__shfl_sync(mask,scale,8*k+4);
#pragma unroll
            for (int i=0;i<4;i+=2) {
                int v[4];
                mma(v,a[i][0],a[i+1][0],a[i][1],a[i+1][1],input.q[k],input.q[k+4]);
#pragma unroll
                for (int h=0;h<4;h++) {
                    float& f=accum[i+h/2][2*j+h%2];
                    f=__fmaf_rn(d[i+h/2]*(h%2 ? s1 : s0),float(v[h]),f);
                }
            }
        }
    }
#pragma unroll
    for (int j=0;j<4;j++) {
        const int s=job.slots[8*(j/2)+2*k+j%2];
        if (s>=0) {
#pragma unroll
            for (int i=0;i<4;i++) out[s*width+first+r+8*i]=accum[i][j];
        }
    }
}

inline void launch(int type,const TensorJob* jobs,int n,Scratch* work,float* out,cudaStream_t stream) {
    static_assert(blocks%warps==0 && width%(32*warps)==0);
    up<<<dim3(blocks/warps,n),32*warps,0,stream>>>(jobs,work);
    const dim3 grid(width/(32*warps),n);
    if (type==6) down<true><<<grid,32*warps,0,stream>>>(jobs,work,out);
    else down<false><<<grid,32*warps,0,stream>>>(jobs,work,out);
}
} // namespace tc
} // namespace strata::comet::expert_detail
