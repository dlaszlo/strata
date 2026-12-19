// Card part of nano-fn-oracle: evaluates the fn_cuda.cuh routines on one card. Compiled without fast-math and with
// -fmad=false (src/nano/CMakeLists.txt).
#include "fn_cuda.cuh"

#include <cuda_runtime.h>
#include <string>

namespace {
template <float (*F)(float)>
__global__ void apply(const float* in, float* out, size_t n) {
    for (size_t i = blockIdx.x * size_t(blockDim.x) + threadIdx.x; i < n; i += size_t(gridDim.x) * blockDim.x)
        out[i] = F(in[i]);
}
__device__ float d_tanh(float x) { return strata::nano::fn_cuda::tanh(x); }
__device__ float d_exp(float x) { return strata::nano::fn_cuda::exp(x); }
__device__ float d_sigmoid(float x) { return strata::nano::fn_cuda::sigmoid(x); }
__device__ float d_softplus(float x) { return strata::nano::fn_cuda::softplus(x); }
__device__ float d_silu_poly(float x) { return strata::nano::fn_cuda::silu_poly(x); }
__device__ float d_silu_tail(float x) { return strata::nano::fn_cuda::silu_tail(x); }
__device__ float d_relu2(float x) { return strata::nano::fn_cuda::relu2(x); }

struct Buffers {
    float* in = nullptr;
    float* out = nullptr;
    size_t cap = 0;
    int device = -1;
};
Buffers buffers;
}  // namespace

bool nano_fn_device_eval(const std::string& name, const float* in, float* out, size_t n, int device, std::string& err) {
    auto ok = [&](cudaError_t e) {
        if (e == cudaSuccess) return true;
        err = cudaGetErrorString(e);
        return false;
    };
    if (buffers.device != device || buffers.cap < n) {
        if (buffers.in) { cudaFree(buffers.in); cudaFree(buffers.out); }
        if (!ok(cudaSetDevice(device)) || !ok(cudaMalloc(&buffers.in, n * 4)) || !ok(cudaMalloc(&buffers.out, n * 4)))
            return false;
        buffers.cap = n;
        buffers.device = device;
    }
    if (!ok(cudaMemcpy(buffers.in, in, n * 4, cudaMemcpyHostToDevice))) return false;
    const int blocks = 1024, threads = 256;
    if (name == "tanh") apply<d_tanh><<<blocks, threads>>>(buffers.in, buffers.out, n);
    else if (name == "exp") apply<d_exp><<<blocks, threads>>>(buffers.in, buffers.out, n);
    else if (name == "sigmoid") apply<d_sigmoid><<<blocks, threads>>>(buffers.in, buffers.out, n);
    else if (name == "softplus") apply<d_softplus><<<blocks, threads>>>(buffers.in, buffers.out, n);
    else if (name == "silu_poly") apply<d_silu_poly><<<blocks, threads>>>(buffers.in, buffers.out, n);
    else if (name == "silu_tail") apply<d_silu_tail><<<blocks, threads>>>(buffers.in, buffers.out, n);
    else if (name == "relu2") apply<d_relu2><<<blocks, threads>>>(buffers.in, buffers.out, n);
    else { err = "no card routine " + name; return false; }
    return ok(cudaGetLastError()) && ok(cudaMemcpy(out, buffers.out, n * 4, cudaMemcpyDeviceToHost));
}
