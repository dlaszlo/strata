// Standalone prefill parity check, from the engine directory:
// nice -n 19 nvcc -ccbin g++-13 -arch=sm_89 -std=c++20 -O3 --use_fast_math \
//   -Isrc/comet tests/comet/mamba_batch.cu -o "$B/comet-mamba-batch"
// flock "$LOCK" "$B/comet-mamba-batch"
#include "mamba_test.cuh"

namespace {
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
    // Start from a nonzero history. Every possible rejection must produce
    // the same scan and three convolution rows as full snapshot storage.
    Buffer full(8*state_size), compact(replay_floats(8)), restored(state_size);
    for (int depth=1;depth<=8;++depth) {
        const int n=depth+1;
        mamba_batch(state.p,z.p,conv.p,bias.p,dt_bias.p,a.p,d.p,group.p,
                    xbc.p,y.p,norm.p,n,stream,full.p);
        mamba_batch(batched.p,z.p,conv.p,bias.p,dt_bias.p,a.p,d.p,group.p,
                    bx.p,by.p,bn.p,n,stream,compact.p,true);
        check(cudaStreamSynchronize(stream));
        exact("all accepted",state,batched,state_size);
        exact("verification output",norm,bn,n*8192);
        for (int used=0;used<depth;++used) {
            if (used) replay_mamba(restored.p,compact.p,conv.p,bias.p,dt_bias.p,a.p,bx.p,bn.p,used,stream);
            else check(cudaMemcpyAsync(restored.p,compact.p,state_size*sizeof(float),cudaMemcpyDeviceToDevice,stream));
            check(cudaMemcpyAsync(saved.p,full.p+used*state_size,state_size*sizeof(float),cudaMemcpyDeviceToDevice,stream));
            check(cudaStreamSynchronize(stream));
            exact("replayed boundary",saved,restored,state_size);
        }
        std::printf("Mamba replay depth %d exact\n",depth);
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
