// The card kernels of the joined Nano token (plan step 6) that are not the trunk's (trunk_card.cu) or the attention
// mixer's (attn.cu): the embedding expansion, and the launchers of step 5's router, latent coding and combination
// (experts_cuda.cuh, whose kernel definitions this translation unit owns for the join target; nano-experts-card is
// not linked with it). Compiled with -fmad=false, without fast math.
#include "join_dev.hpp"

#include "experts_cuda.cuh"

#include <cuda_runtime.h>

#include <stdexcept>
#include <string>

namespace strata::nano::join::dev {
namespace {

void check(cudaError_t e, const char* what) {
    if (e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}
cudaStream_t st(void* s) { return static_cast<cudaStream_t>(s); }

// One BF16 embedding row widened exactly and repeated into the three streams: s[j * 3 + q] = f32(e[j]) (the
// oracle's embd -> REPEAT, strata/nano/oracle/t1/rows/full/0.tsv nodes 0-5).
__global__ void k_embed(const uint16_t* __restrict__ e, float* __restrict__ s, int width) {
    for (int j = blockIdx.x * blockDim.x + threadIdx.x; j < width; j += gridDim.x * blockDim.x) {
        const float v = __uint_as_float(uint32_t(e[j]) << 16);
        s[j * 3] = v;
        s[j * 3 + 1] = v;
        s[j * 3 + 2] = v;
    }
}

}  // namespace

void embed(const uint16_t* row, float* streams, int width, void* stream) {
    k_embed<<<(width + 255) / 256, 256, 0, st(stream)>>>(row, streams, width);
    check(cudaGetLastError(), "embedding launch");
}

void router(const float* W, const float* bias, const float* x, int rows, float* logits, float* probs, float* sel,
            unsigned* done, int32_t* picks, float* weights, int32_t* tie, void* stream) {
    xp::cuda::launch_router(W, bias, x, rows, logits, probs, sel, done, picks, weights, tie, st(stream));
    check(cudaGetLastError(), "router launch");
}

void code_q8(const float* x, int n, int rows, uint8_t* out, void* stream) {
    xp::cuda::launch_code_q8(x, n, rows, out, st(stream));
    check(cudaGetLastError(), "coding launch");
}

void combine(const uint16_t* home, const int32_t* picks, const float* weights, int rows, const float* r_card0,
             const float* r_card1, const float* r_host, float* out, void* stream) {
    xp::cuda::launch_combine(home, picks, weights, rows, r_card0, r_card1, r_host, out, st(stream));
    check(cudaGetLastError(), "combine launch");
}

}  // namespace strata::nano::join::dev
