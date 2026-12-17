// Optional scalar vs batched projection parity on synthetic inputs.
// From engine/, with CUDA_HOME, B and LOCK set as in README.md:
// nice -n 19 "$CUDA_HOME/bin/nvcc" -ccbin g++-13 -arch=sm_89 -std=c++20 -O3 --use_fast_math -Isrc/comet tests/comet/dense_batch.cu -o "$B/comet-dense-batch"
// flock "$LOCK" "$B/comet-dense-batch"
#include "dense.cuh"
#ifdef COMET_TEST_TC_DENSE
#include "prompt_dense.cuh"
#endif

#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

namespace {
using namespace strata::comet;

void check(cudaError_t result) {
    if (result != cudaSuccess) throw std::runtime_error(cudaGetErrorString(result));
}

template<class T>
struct Device {
    T *p = nullptr;
    explicit Device(size_t n) { check(cudaMalloc(&p, n * sizeof(T))); }
    ~Device() { cudaFree(p); }
    Device(const Device &) = delete;
    Device &operator=(const Device &) = delete;
};

std::vector<uint8_t> weights(int type, int cols, int rows, std::mt19937 &rng) {
    const int stride = type == 12 ? 144 : type == 14 ? 210 : type == 30 ? 2 : 4;
    const int block = type == 12 || type == 14 ? 256 : 1;
    std::vector<uint8_t> bytes(size_t(rows) * cols / block * stride);
    for (auto &v : bytes) v = uint8_t(rng());
    for (size_t i = 0; i < bytes.size(); i += stride) {
        const float v = (int(rng() % 8192) - 4096) / 16384.f;
        if (type == 0) std::memcpy(&bytes[i], &v, 4);
        else if (type == 30) {
            const auto b = __float2bfloat16(v);
            std::memcpy(&bytes[i], &b, 2);
        } else if (type == 12) {
            const __half d = __float2half(std::abs(v));
            const __half min = __float2half((rng() % 65536) * 1.0e-5f);
            std::memcpy(&bytes[i], &d, 2);
            std::memcpy(&bytes[i + 2], &min, 2);
        } else {
            const __half d = __float2half(v);
            std::memcpy(&bytes[i + 208], &d, 2);
        }
    }
    return bytes;
}

void compare(int type, int cols, int n, int padding, cudaStream_t stream) {
    constexpr int rows = 37;
    const int xs = cols + padding, ys = rows + padding;
    std::mt19937 rng(123 + n);
    const auto w = weights(type, cols, rows, rng);
    std::vector<float> x(n * xs), ref(n * ys), got(n * ys);
    for (int t = 0; t < n; ++t)
        for (int j = 0; j < cols; ++j)
            if (t != 1 && j >= 32) x[t * xs + j] = (int(rng() % 8192) - 4096) * 0.0003f;
    Device<uint8_t> device_w(w.size());
    Device<float> device_x(x.size()), scalar(ref.size()), batch(got.size());
    Device<uint8_t> work(type == 12 || type == 14 ? size_t(n) * (cols / 32) * 36 : 1);
    check(cudaMemcpyAsync(device_w.p, w.data(), w.size(), cudaMemcpyHostToDevice, stream));
    check(cudaMemcpyAsync(device_x.p, x.data(), x.size() * sizeof(float), cudaMemcpyHostToDevice, stream));
    // Include output padding in the byte comparison.
    check(cudaMemsetAsync(scalar.p, 0x5a, ref.size() * sizeof(float), stream));
    check(cudaMemsetAsync(batch.p, 0x5a, got.size() * sizeof(float), stream));
    for (int t = 0; t < n; ++t)
        matvec(device_w.p, type, cols, rows, device_x.p + t * xs, scalar.p + t * ys, work.p, stream);
    matvec_batch(device_w.p, type, cols, rows, device_x.p, batch.p, work.p, stream, n, xs, ys);
    check(cudaGetLastError());
    check(cudaMemcpyAsync(ref.data(), scalar.p, ref.size() * sizeof(float), cudaMemcpyDeviceToHost, stream));
    check(cudaMemcpyAsync(got.data(), batch.p, got.size() * sizeof(float), cudaMemcpyDeviceToHost, stream));
    check(cudaStreamSynchronize(stream));
    for (size_t i = 0; i < ref.size(); ++i) {
        if (!std::isfinite(ref[i]) || std::memcmp(&ref[i], &got[i], sizeof(float))) {
            std::fprintf(stderr, "type %d cols %d n %d token %zu row %zu scalar %a batch %a\n",
                         type, cols, n, i / ys, i % ys, ref[i], got[i]);
            throw std::runtime_error("dense batch mismatch");
        }
    }
#ifdef COMET_TEST_TC_DENSE
    if (n>=96 && (type==12 || type==14)) {
        Device<int> bounds(2);
        Device<uint8_t> image(prompt_detail::pg::q8_bytes(n,cols));
        check(cudaMemsetAsync(batch.p,0x5a,got.size()*sizeof(float),stream));
        prompt_detail::set_bounds<<<1,1,0,stream>>>(bounds.p,n);
        prompt_detail::project_tc(device_w.p,type,cols,rows,device_x.p,batch.p,
                                  xs,ys,n,bounds.p,image.p,stream);
        check(cudaGetLastError());
        check(cudaMemcpyAsync(got.data(),batch.p,got.size()*sizeof(float),cudaMemcpyDeviceToHost,stream));
        check(cudaStreamSynchronize(stream));
        double err=0,norm=0;
        for (size_t i=0;i<ref.size();i++) {
            if (i%ys>=rows) {
                if (got[i]!=ref[i]) throw std::runtime_error("MMA output stride mismatch");
                continue;
            }
            const double delta=double(got[i])-ref[i];
            err+=delta*delta;
            norm+=double(ref[i])*ref[i];
        }
        const double ratio=std::sqrt(err/norm);
        std::printf("type %d cols %d n %d dense MMA relative L2 %.8g\n",type,cols,n,ratio);
        if (!std::isfinite(ratio) || ratio>0.01) throw std::runtime_error("MMA projection smoke failure");
    }
#endif
}
} // namespace

int main() try {
    cudaStream_t stream = nullptr;
    check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    for (int type : {12, 14, 0, 30}) {
        for (int n : {1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 485})
            compare(type, 4096, n, n % 2 ? 3 : 0, stream);
        for (int cols : {1024, 5376, 8192}) compare(type, cols, 13, 5, stream);
        compare(type, 256, 2048, 1, stream);
#ifdef COMET_TEST_TC_DENSE
        if (type==12 || type==14) {
            compare(type,5376,96,7,stream);
            compare(type,8192,129,9,stream);
        }
#endif
        std::printf("type %d scalar vs original batch exact\n", type);
    }
    check(cudaStreamDestroy(stream));
} catch (const std::exception &e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
}
