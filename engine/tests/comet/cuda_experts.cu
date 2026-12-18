// Standalone parity test. Link with cpu_experts.cpp compiled separately
// with -march=native -O3 -fopenmp. Run once per CUDA_VISIBLE_DEVICES.
#include "../../src/comet/cpu_experts.hpp"
#include "../../src/comet/cuda_experts.cuh"

#include "../../src/comet/prompt_experts.cuh"
#include "../../src/comet/draft_top.cuh"
#include <cmath>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace {

void check(cudaError_t result) {
    if (result != cudaSuccess) {
        std::fprintf(stderr, "CUDA failure: %s\n", cudaGetErrorString(result));
        std::exit(1);
    }
}

template<typename T>
struct Device {
    T* p = nullptr;
    explicit Device(size_t n, const T* src = nullptr) {
        check(cudaMalloc(&p, n*sizeof(T)));
        if (src) check(cudaMemcpy(p, src, n*sizeof(T), cudaMemcpyHostToDevice));
    }
    ~Device() { check(cudaFree(p)); }
    Device(const Device&) = delete;
    Device& operator=(const Device&) = delete;
};

constexpr int n = 22;
using Byte = unsigned char;
std::vector<Byte> weights(int stride, std::mt19937& random) {
    std::vector<Byte> data(n * 1024 * 2432 / (stride == 144 ? 256 : 32) * stride);
    for (size_t offset = 0; offset < data.size(); offset += stride) {
        for (int j = 0; j < stride; ++j) data[offset + j] = Byte(random());
        data[offset + 1] = Byte(0x14 + random()%8 + (stride == 22 ? random()%2 * 128 : 0));
        if (stride == 144) data[offset + 3] = Byte(0x14 + random()%8);
    }
    return data;
}

bool tensor_groups(int type,const std::vector<Byte>& up,const std::vector<Byte>& down,
                   const Byte* u,const Byte* d,std::mt19937& random) {
    namespace ed = strata::comet::expert_detail;
    constexpr int tokens=17, stride=1024+44;
    std::vector<float> x(tokens*stride), actual(tokens*n*1024,-777.f), expected(actual);
    for (auto& f:x) f=(int(random()%2048)-1024)/512.f;
    std::vector<ed::TensorJob> jobs;
    for (int id=0;id<3;id++) {
        const int count=id==0 ? 17 : id==1 ? 9 : 1;
        for (int first=0;first<count;first+=16) {
            ed::TensorJob job{u+id*(up.size()/n),d+id*(down.size()/n),{}};
            std::fill_n(job.slots,16,-1);
            for (int col=0;col<16 && first+col<count;col++) {
                const int t=(7*(first+col)+3)%tokens;
                const int rank=(id+5*t)%n;
                const int slot=t*n+rank;
                job.slots[col]=slot;
                strata::comet::cpu_experts(up.data(),down.data(),type,x.data()+t*stride,
                                            &id,1,expected.data()+slot*1024);
            }
            jobs.push_back(job);
        }
    }
    Device<float> in(x.size(),x.data()),out(actual.size(),actual.data());
    Device<ed::TensorJob> list(jobs.size(),jobs.data());
    Device<ed::Scratch> scratch(tokens);
    ed::quantize_input<<<dim3(4,tokens),32>>>(in.p,scratch.p,stride);
    ed::tc::launch(type,list.p,int(jobs.size()),scratch.p,out.p,nullptr);
    check(cudaGetLastError());
    check(cudaMemcpy(actual.data(),out.p,actual.size()*sizeof(float),cudaMemcpyDeviceToHost));
    double worst=0;
    for (int slot=0;slot<n*tokens;slot++) {
        double err=0,norm=0;
        for (int j=0;j<1024;j++) {
            const int pos=slot*1024+j;
            const double a=actual[pos],b=expected[pos];
            if (!std::isfinite(a) || (b==-777. && a!=b)) return false;
            err+=(a-b)*(a-b);
            norm+=b*b;
        }
        worst=std::max(worst,std::sqrt(err/std::max(norm,1e-30)));
    }
    std::printf("type %d grouped tensor path worst relative L2 %.8g\n",type,worst);
    return worst<0.02; // kernel smoke threshold only, never a quality verdict
}

bool draft_maxima() {
    namespace top = strata::comet::draft_top;
    std::vector<unsigned> scores(top::vocab, 0xbf800000u);
    Device<unsigned> gpu(scores.size());
    Device<top::Key> scratch(top::blocks+1);
    auto test = [&](int expected) {
        check(cudaMemcpy(gpu.p, scores.data(), scores.size()*sizeof(unsigned), cudaMemcpyHostToDevice));
        top::Key result;
        auto* p = top::launch(reinterpret_cast<const float*>(gpu.p), scratch.p);
        check(cudaGetLastError());
        check(cudaMemcpy(&result, p, sizeof(result), cudaMemcpyDeviceToHost));
        return top::token(result) == expected;
    };
    if (!test(0)) return false;
    scores.back() = 0x80000001u;
    if (!test(top::vocab-1)) return false;
    scores[255] = 0x80000000u;
    scores[256] = 0;
    if (!test(255)) return false;
    scores[29] = 0x7fc00000u;
    scores[319] = 1;
    scores.back() = 1;
    if (!test(319)) return false;
    scores[0] = 0x7fc00000u;
    if (!test(-1)) return false;
    scores[0] = 0;
    scores.back() = 0x7f800000u;
    if (!test(-1)) return false;
    std::fill(scores.begin(), scores.end(), 0xff800000u);
    if (!test(-1)) return false;
    std::puts("draft argmax ties, subnormals and nonfinite scores passed");
    return true;
}

bool compare(int type) {
    std::mt19937 random(123);
    const auto up = weights(144, random);
    const auto down = weights(type == 6 ? 22 : 34, random);
    Device<Byte> u(up.size(), up.data()), d(down.size(), down.data()), scratch(1 << 20);
    const void* up_table[256] = {};
    const void* down_table[256] = {};
    int ids[n], gpu_ids[n];
    for (int i = 0; i < n; ++i) {
        ids[i] = (7*i + 21)%n;
        gpu_ids[i] = (255 - i*17) & 255;
        up_table[gpu_ids[i]] = u.p + ids[i]*(up.size()/n);
        down_table[gpu_ids[i]] = d.p + ids[i]*(down.size()/n);
    }
    Device<const void*> u_table(256, up_table), d_table(256, down_table);
    Device<int> indices(n, gpu_ids);
    Device<float> output(n*1024);
    float latent[1024] = {};
    for (int i = 256; i < 1024; ++i) latent[i] = (int(random()%1024)-512)/512.f;
    latent[283] = 1.f;
    latent[288] = -1.f;
    latent[767] = 1.234567f;
    latent[1023] = -1.234567f;
    for (int count : {n, 3, 1}) {
        if (count == 1) std::memset(latent, 0, sizeof(latent));
        Device<float> x(1024, latent);
        float cpu[n*1024], gpu[n*1024];
        strata::comet::cpu_experts(up.data(), down.data(), type, latent, ids, count, cpu);
        strata::comet::gpu_experts(u_table.p, d_table.p, type, x.p, indices.p, count,
                                   output.p, scratch.p, nullptr);
        check(cudaGetLastError());
        check(cudaMemcpy(gpu, output.p, count*1024*sizeof(float), cudaMemcpyDeviceToHost));
        for (int j = 0; j < count*1024; ++j) {
            if (std::memcmp(cpu+j, gpu+j, sizeof(float))) {
                std::fprintf(stderr, "type %d count %d rank %d row %d CPU %a GPU %a\n",
                             type, count, j/1024, j%1024, cpu[j], gpu[j]);
                return false;
            }
        }
        std::printf("type %d count %d matches CPU bitwise\n", type, count);
    }
    // Also cover empty rows on one card, a sparse last row, repeated
    // weights at different token offsets and the largest full tile.
    for (int tokens : {2, 6, 9, 16}) {
        std::vector<float> rows(tokens*1024), expected(tokens*n*1024), actual(expected.size());
        for (auto& f : rows) f = (int(random()%2048)-1024)/512.f;
        std::vector<int> packed;
        for (int t = 0; t < tokens; ++t) {
            const int count = tokens == 16 || t == 0 ? n : (t == 1 ? 0 : (t*3)%n);
            if (!count) continue;
            strata::comet::cpu_experts(up.data(), down.data(), type, rows.data()+t*1024, ids, count,
                                        expected.data()+packed.size()*1024);
            for (int i = 0; i < count; ++i) packed.push_back(((t*n+i) << 8) | gpu_ids[i]);
        }
        Device<float> x(rows.size(), rows.data()), out(actual.size());
        Device<int> list(packed.size(), packed.data());
        Device<strata::comet::expert_detail::Scratch> work(tokens);
        strata::comet::expert_detail::packed_launch(u_table.p, d_table.p, type, x.p, list.p, tokens,
                                                   int(packed.size()), out.p, work.p, nullptr);
        check(cudaGetLastError());
        const size_t bytes = packed.size()*1024*sizeof(float);
        check(cudaMemcpy(actual.data(), out.p, bytes, cudaMemcpyDeviceToHost));
        if (std::memcmp(expected.data(), actual.data(), bytes)) {
            std::fprintf(stderr, "type %d packed tile %d mismatch\n", type, tokens);
            return false;
        }
    }
    std::printf("type %d packed tiles match CPU bitwise\n", type);
    return tensor_groups(type,up,down,u.p,d.p,random);
}

} // namespace

int main() {
    return draft_maxima() && compare(6) && compare(8) ? 0 : 1;
}
