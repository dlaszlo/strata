#pragma once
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

} // namespace
