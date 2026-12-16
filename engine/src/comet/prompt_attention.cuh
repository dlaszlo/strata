#pragma once
#include "attention.cuh"

namespace strata::comet::attention_detail {
namespace flash {
constexpr int warps=4, queries=warps*16, keys=32, pitch=136;
struct Tile {
    __half k[keys][pitch], v[keys][pitch];
};
union Storage {
    Tile tile;
    float result[warps][8][128];
};

__device__ __forceinline__ void product(float (&c)[4],unsigned a0,unsigned a1,
                                       unsigned a2,unsigned a3,unsigned b0,unsigned b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                 "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
                 : "+f"(c[0]),"+f"(c[1]),"+f"(c[2]),"+f"(c[3])
                 : "r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(b0),"r"(b1));
#else
    asm volatile("trap;");
#endif
}

// One block shares a 32-key window across 64 queries for one head.
// Work directly from the packed cache. Never unpack the uncommitted tail
// (it may contain expert weights). Every query has its own causal mask.
static __global__ void attention(const Q8Row* cache,int cap,int start,int n,
                                 const float* q,int qs,float* out,int os) {
    __shared__ Storage storage;
    const int lane=threadIdx.x, warp=threadIdx.y, row=lane/4, pair=2*(lane%4);
    const int head=blockIdx.x, kv=head/16;
    const int first=blockIdx.y*queries+warp*16;
    const int end=start+min(n,int(blockIdx.y+1)*queries);
    unsigned query[8][4];
#pragma unroll
    for (int d=0;d<8;d++) {
#pragma unroll
        for (int j=0;j<4;j++) {
            const int pos=min(n-1,first+row+8*(j%2));
            const float* x=q+pos*qs+head*128+16*d+pair+8*(j/2);
            query[d][j]=pack(__float2half_rn(x[0]*scale),__float2half_rn(x[1]*scale));
        }
    }
    float high[2]={-CUDART_INF_F,-CUDART_INF_F}, sum[2]={};
    float acc[16][4]={};
    for (int base=0;base<end;base+=keys) {
        for (int i=warp;i<keys;i+=warps) {
            const int t=base+i;
            // Each lane loads one aligned packet. The K packets are
            // interleaved by 32-code subgroup, V is in natural order.
            const int group=lane/8;
            const int kc=t<end ? cache[t].codes[kv][(lane%8)*4+group] : 0;
            const int vc=t<end ? cache[cap+t].codes[kv][lane] : 0;
            const float kd=t<end ? __half2float(cache[t].d[kv][group]) : 0.f;
            const float vd=t<end ? __half2float(cache[cap+t].d[kv][group]) : 0.f;
#pragma unroll
            for (int j=0;j<4;j++) {
                storage.tile.k[i][4*lane+j]=__float2half_rn(kd*int8_t(kc>>(8*j)));
                storage.tile.v[i][4*lane+j]=__float2half_rn(vd*int8_t(vc>>(8*j)));
            }
        }
        __syncthreads();
        float s[4][4]={};
#pragma unroll
        for (int d=0;d<8;d++) {
#pragma unroll
            for (int j=0;j<4;j++) {
                const auto* key=storage.tile.k[8*j+row]+16*d+pair;
                product(s[j],query[d][0],query[d][1],query[d][2],query[d][3],
                        pack(key[0],key[1]),pack(key[8],key[9]));
            }
        }
        // Each group of four adjacent lanes owns two independent queries.
        // Carry the softmax normalization and output accumulator in F32.
#pragma unroll
        for (int h=0;h<2;h++) {
            const int pos=start+first+row+8*h;
            float peak=high[h];
#pragma unroll
            for (int j=0;j<4;j++) {
#pragma unroll
                for (int u=0;u<2;u++) {
                    float& f=s[j][2*h+u];
                    const int col=base+8*j+pair+u;
                    if (col>pos || col>=end) f=-CUDART_INF_F;
                    peak=fmaxf(peak,f);
                }
            }
            peak=fmaxf(peak,__shfl_xor_sync(mask,peak,1));
            peak=fmaxf(peak,__shfl_xor_sync(mask,peak,2));
            const float keep=expf(high[h]-peak);
            float add=0;
#pragma unroll
            for (int j=0;j<4;j++) {
#pragma unroll
                for (int u=0;u<2;u++) {
                    float& f=s[j][2*h+u];
                    f=expf(f-peak);
                    add+=f;
                }
            }
            add+=__shfl_xor_sync(mask,add,1);
            add+=__shfl_xor_sync(mask,add,2);
            sum[h]=sum[h]*keep+add;
            high[h]=peak;
#pragma unroll
            for (int d=0;d<16;d++) {
                acc[d][2*h]*=keep;
                acc[d][2*h+1]*=keep;
            }
        }
#pragma unroll
        for (int j=0;j<4;j+=2) {
            unsigned prob[4];
#pragma unroll
            for (int i=0;i<4;i++) {
                const float* p=s[j+i/2]+2*(i%2);
                prob[i]=pack(__float2half_rn(p[0]),__float2half_rn(p[1]));
            }
#pragma unroll
            for (int d=0;d<16;d++) {
                const int t=8*j+pair, col=8*d+row;
                const auto& v=storage.tile.v;
                product(acc[d],prob[0],prob[1],prob[2],prob[3],
                        pack(v[t][col],v[t+1][col]),pack(v[t+8][col],v[t+9][col]));
            }
        }
        __syncthreads();
    }
    // K/V storage is now free. Reorder the accumulator fragments for
    // the same two independent inverse Hadamard transforms as decode.
#pragma unroll
    for (int h=0;h<2;h++) {
#pragma unroll
        for (int d=0;d<16;d++) {
            storage.result[warp][row][8*d+pair]=acc[d][2*h]/sum[h];
            storage.result[warp][row][8*d+pair+1]=acc[d][2*h+1]/sum[h];
        }
        __syncwarp();
        for (int r=0;r<8 && first+8*h+r<n;r++) {
            float x[4];
#pragma unroll
            for (int j=0;j<4;j++) x[j]=storage.result[warp][r][32*j+lane];
            rotate<true>(x);
#pragma unroll
            for (int j=0;j<4;j++) out[(first+8*h+r)*os+128*head+32*j+lane]=x[j];
        }
        __syncwarp();
    }
}
} // namespace flash

inline void attend_flash(void* cache,int capacity,int start,int n,
                         float* q,float* k,float* v,float* out,
                         int qs,int ks,int vs,int os,cudaStream_t stream) {
    if (start<0 || n<1 || n>2048 || start>capacity-n || qs<4096 || ks<256 || vs<256 || os<4096)
        throw std::invalid_argument("invalid Comet Flash Attention tile");
    append_target_batch<<<dim3(36,n),32,0,stream>>>(cache,capacity,start,q,k,v,qs,ks,vs);
    flash::attention<<<dim3(32,(n+flash::queries-1)/flash::queries),dim3(32,flash::warps),0,stream>>>(
        static_cast<const Q8Row*>(cache),capacity,start,n,q,qs,out,os);
}
} // namespace strata::comet::attention_detail
