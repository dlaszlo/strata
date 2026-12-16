// CPU oracle over the actual rotated Q and Q8_0 planes. Includes a prefix,
// incomplete tiles and poisoned storage beyond the last committed token.
#include "prompt_attention.cuh"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

using namespace strata::comet::attention_detail;

static void check(cudaError_t s) {
    if (s!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(s));
}
template<class T> struct Buffer {
    T* p=nullptr;
    explicit Buffer(size_t n) { check(cudaMalloc(&p,n*sizeof(T))); }
    ~Buffer() { cudaFree(p); }
};

int main() try {
    constexpr int n=197, cap=207, qs=4608, os=4100;
    std::mt19937 gen(741);
    std::normal_distribution<float> normal;
    std::vector<float> q(n*qs), out(n*os);
    for (auto& f:q) f=normal(gen);
    std::vector<Q8Row> host(2*cap);
    Buffer<Q8Row> cache(2*cap);
    Buffer<float> input(q.size()), result(out.size());
    check(cudaMemcpy(input.p,q.data(),q.size()*4,cudaMemcpyHostToDevice));
    check(cudaMemset(cache.p,0xff,host.size()*sizeof(Q8Row)));
    check(cudaMemset(result.p,0,out.size()*4));
    for (int first : {0,33}) {
        float* p=input.p+first*qs;
        attend_flash(cache.p,cap,first,first ? n-first : 33,p,p+4096,p+4352,
                     result.p+first*os,qs,qs,qs,os,nullptr);
    }
    check(cudaGetLastError());
    check(cudaMemcpy(q.data(),input.p,q.size()*4,cudaMemcpyDeviceToHost));
    check(cudaMemcpy(out.data(),result.p,out.size()*4,cudaMemcpyDeviceToHost));
    check(cudaMemcpy(host.data(),cache.p,host.size()*sizeof(Q8Row),cudaMemcpyDeviceToHost));
    for (int p : {0,cap}) for (int t=n;t<cap;t++) {
        const auto* bytes=reinterpret_cast<const unsigned char*>(&host[t+p]);
        for (size_t j=0;j<sizeof(Q8Row);j++) if (bytes[j]!=255) return 2;
    }
    double worst=0;
    for (int t=0;t<n;t++) {
        for (int j=4096;j<os;j++) if (out[t*os+j]!=0.f) return 3;
        for (int head : {0,7,15,16,31}) {
            const int kv=head/16;
            double den=0,y[128]={};
            for (int i=0;i<=t;i++) {
                const auto& k=host[i];
                const auto& v=host[cap+i];
                double dot=0;
                for (int j=0;j<128;j++) {
                    const int packet=(j%32)/4*4+j/32;
                    const int8_t c=int8_t(k.codes[kv][packet]>>(8*(j%4)));
                    dot+=q[t*qs+128*head+j]*__half2float(k.d[kv][j/32])*c;
                }
                const double weight=std::exp(dot/std::sqrt(128.0));
                den+=weight;
                for (int j=0;j<128;j++) {
                    const int8_t c=int8_t(v.codes[kv][j/4]>>(8*(j%4)));
                    y[j]+=weight*__half2float(v.d[kv][j/32])*c;
                }
            }
            for (int d=1;d<64;d*=2) for (int j=0;j<128;j++) if (!(j&d)) {
                const auto a=y[j],b=y[j+d];
                y[j]=a+b;
                y[j+d]=a-b;
            }
            double err=0,norm=0;
            for (int j=0;j<128;j++) {
                const auto ref=y[j]/(8*den),diff=out[t*os+128*head+j]-ref;
                if (!std::isfinite(diff)) return 4;
                err+=diff*diff;
                norm+=ref*ref;
            }
            worst=std::max(worst,std::sqrt(err/norm));
        }
    }
    std::printf("causal Q8 MMA attention worst relative L2 %.8g\n",worst);
    return worst<0.005 ? 0 : 1;
} catch (const std::exception& e) {
    std::fprintf(stderr,"%s\n",e.what());
    return 1;
}
