// Standalone prefill parity check, from the engine directory:
// nice -n 19 nvcc -ccbin g++-13 -arch=sm_89 -std=c++20 -O3 --use_fast_math \
//   -Isrc/comet tests/comet/mamba_batch.cu -o "$B/comet-mamba-batch"
// flock "$LOCK" "$B/comet-mamba-batch"
#include "mamba.cuh"

#include <cstdio>
#include <stdexcept>
#include <string>

namespace {
using namespace strata::comet;

void check(cudaError_t status) {
    if (status!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}

// Give all channels independent values and keep the recurrence stable.
// Exercise the linear and exponential branches of the time step.
static __global__ void init(float* values, int n, unsigned seed) {
    const unsigned i=blockIdx.x*256+threadIdx.x;
    if (i>=n) return;
    unsigned v=i+seed*0x9e3779b9u;
    v=(v^(v>>16))*0x7feb352du;
    v=(v^(v>>15))*0x846ca68bu;
    v^=v>>16;
    float x=(v>>8)*0x1p-23f-1.f;
    if (seed==5 && i%4==0) x=24.f;
    if (seed==5 && i%4==1) x=-90.f;
    if (seed==6) x=-fabsf(x);
    values[i]=x;
}

struct Buffer {
    float* p;
    Buffer(int n, int seed=0) {
        check(cudaMalloc(&p,size_t(n)*sizeof(float)));
        if (seed) init<<<(n+255)/256,256>>>(p,n,seed);
    }
    Buffer(const Buffer&)=delete;
    Buffer& operator=(const Buffer&)=delete;
    ~Buffer() { cudaFree(p); }
};

static __global__ void compare(const float* scalar,const float* batched,int n,int* first) {
    const int i=blockIdx.x*256+threadIdx.x;
    if (i<n && (!isfinite(scalar[i]) || __float_as_uint(scalar[i])!=__float_as_uint(batched[i])))
        atomicMin(first,i);
}

void exact(const char* label,const Buffer& ref,const Buffer& got,int n) {
    int* first=nullptr;
    check(cudaMalloc(&first,sizeof(int)));
    check(cudaMemcpy(first,&n,sizeof(int),cudaMemcpyHostToDevice));
    compare<<<(n+255)/256,256>>>(ref.p,got.p,n,first);
    int i;
    check(cudaMemcpy(&i,first,sizeof(int),cudaMemcpyDeviceToHost));
    check(cudaFree(first));
    if (i!=n) throw std::runtime_error(std::string(label)+" differs at "+std::to_string(i));
}

void run() {
    constexpr int max_n=2048;
    Buffer state(state_size,1), batched(state_size,1), z(18560*max_n,2);
    Buffer conv(4*10240,3), bias(10240,4), dt_bias(128,5), a(128,6), d(128,7), group(1024,8);
    Buffer xbc(10240*max_n), y(8192*max_n), norm(8192*max_n);
    Buffer saved(3*state_size), snapshots(3*state_size);
    Buffer bx(10240*max_n), by(8192*max_n), bn(8192*max_n);
    check(cudaDeviceSynchronize());
    cudaStream_t stream;
    check(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking));
    // Carry both histories across tile boundaries rather than resetting to BOS.
    for (int n : {1,2,3,4,7,8,9,16,31,32,33,485,max_n}) {
        for (int t=0;t<n;t++) {
            const float* p=z.p+18560*t;
            float* x=xbc.p+10240*t;
            float* out=y.p+8192*t;
            convolve<<<40,256,0,stream>>>(state.p+8192*128,p+8192,conv.p,bias.p,x);
            scan<<<1024,256,0,stream>>>(state.p,p,x,dt_bias.p,a.p,d.p,out);
            if (n<=4 && t+1<n)
                check(cudaMemcpyAsync(saved.p+t*state_size,state.p,state_size*sizeof(float),
                                      cudaMemcpyDeviceToDevice,stream));
            gate<<<32,256,0,stream>>>(p,out);
            rms<<<8,256,0,stream>>>(out,group.p,norm.p+8192*t);
        }
        mamba_batch(batched.p,z.p,conv.p,bias.p,dt_bias.p,a.p,d.p,group.p,
                    bx.p,by.p,bn.p,n,stream,n<=4 ? snapshots.p : nullptr);
        check(cudaGetLastError());
        check(cudaStreamSynchronize(stream));
        exact("convolution",xbc,bx,n*10240);
        exact("state and history",state,batched,state_size);
        if (n>1 && n<=4) exact("rollback",saved,snapshots,(n-1)*state_size);
        exact("gate",y,by,n*8192);
        exact("normalized",norm,bn,n*8192);
        std::printf("Mamba %d rows exact\n",n);
    }
    check(cudaStreamDestroy(stream));
}
} // namespace

int main() try {
    run();
} catch (const std::exception& e) {
    std::fprintf(stderr,"%s\n",e.what());
    return 1;
}
