// Diagnostic for the chunked scan. Reuse the scalar suite's data generator
// and buffer helpers, but keep the exact suite and its entry point intact.
#include "prompt_ssd.cuh"
#include "mamba_test.cuh"
#include <cmath>
#include <vector>

namespace {
void error(const char* label,const float* ref,const float* got,int n) {
    std::vector<float> x(n),y(n);
    check(cudaMemcpy(x.data(),ref,n*sizeof(float),cudaMemcpyDeviceToHost));
    check(cudaMemcpy(y.data(),got,n*sizeof(float),cudaMemcpyDeviceToHost));
    double err=0,norm=0;
    for (int i=0;i<n;i++) {
        const double delta=double(x[i])-y[i];
        err+=delta*delta;
        norm+=double(x[i])*x[i];
    }
    const double ratio=std::sqrt(err/std::max(norm,1e-30));
    std::printf("SSD %s relative L2 %.8g\n",label,ratio);
    if (!std::isfinite(ratio) || ratio>0.01)
        throw std::runtime_error(std::string("SSD numerical smoke failure in ")+label);
}
}

int main() try {
    using namespace strata::comet;
    constexpr int max_n=2048;
    Buffer state(state_size,1), fast(state_size,1), z(18560*max_n,2);
    Buffer conv(4*10240,3), bias(10240,4), dt_bias(128,5), a(128,6), d(128,7), group(1024,8);
    Buffer xbc(10240*max_n), y(8192*max_n), norm(8192*max_n);
    Buffer bx(10240*max_n), by(8192*max_n), bn(8192*max_n);
    Buffer work((sizeof(ssd_detail::Workspace)+3)/4);
    ssd_detail::Handle handle;
    check(cudaDeviceSynchronize());
    cudaStream_t stream;
    check(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking));
    for (int n : {256,257,485,max_n,3}) {
        mamba_batch(state.p,z.p,conv.p,bias.p,dt_bias.p,a.p,d.p,group.p,
                    xbc.p,y.p,norm.p,n,stream);
        if (n>=256)
            ssd_detail::run(handle,reinterpret_cast<ssd_detail::Workspace*>(work.p),fast.p,
                z.p,conv.p,bias.p,dt_bias.p,a.p,d.p,group.p,bx.p,by.p,bn.p,n,stream);
        else
            mamba_batch(fast.p,z.p,conv.p,bias.p,dt_bias.p,a.p,d.p,group.p,
                        bx.p,by.p,bn.p,n,stream);
        check(cudaGetLastError());
        check(cudaStreamSynchronize(stream));
        std::printf("rows %d\n",n);
        exact("SSD convolution",xbc,bx,n*10240);
        error("state",state.p,fast.p,state_size);
        error("gate",y.p,by.p,n*8192);
        error("normalized",norm.p,bn.p,n*8192);
    }
    check(cudaStreamDestroy(stream));
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr,"%s\n",e.what());
    return 1;
}
