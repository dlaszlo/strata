#pragma once
#include "../hy4flash_gguf/pgemm/prompt_gemm.hpp"
#include <cuda_runtime.h>
#include <stdexcept>

namespace strata::comet {
namespace prompt_detail {
namespace pg = strata::hy4_flash::pgemm;

// Single dense group in token order. Keep the two device bounds alive for
// all layer projections, including strided Q/K/V and latent destinations.
static __global__ void set_bounds(int* bounds,int n) {
    bounds[0]=0;
    bounds[1]=n;
}

inline void project_tc(const void* weights,int type,int cols,int rows,
                       const float* input,float* output,int xs,int ys,int n,
                       int* bounds,void* scratch,cudaStream_t stream) {
    pg::Product p;
    p.w=weights;
    p.type=type;
    p.w_rows=rows;
    p.w_cols=cols;
    p.xq=scratch;
    p.bounds=bounds;
    p.max_rows=p.total_rows=n;
    // 64 x 64 occupies <=40 KiB for both K-quants, avoiding the
    // architecture-dependent opt-in for large dynamic shared memory.
    p.opt_rows=64;
    p.dst=output;
    p.ld_dst=ys;
    pg::Context context;
    if (cols>8192 || xs<cols || ys<rows || n<1 || n>2048 || !context.can_run(p))
        throw std::invalid_argument("unsupported Comet prompt projection");
    pg::quantize(input,nullptr,scratch,type,cols,xs,n,stream);
    context.run(p,stream);
}
} // namespace prompt_detail
} // namespace strata::comet
