// Host-side driver of the card kernels (experts_card.hpp). Compiled with -fmad=false, without fast-math.
#include "experts_card.hpp"
#include "experts_cuda.cuh"

#include <cuda_runtime.h>

#include <stdexcept>
#include <string>

namespace strata::nano::xp::card {

namespace {
void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) throw std::runtime_error(std::string("card experts: ") + what + ": " + cudaGetErrorString(e));
}
template <class T> T* dalloc(size_t n, const char* what) {
    void* p = nullptr;
    ck(cudaMalloc(&p, n * sizeof(T) ? n * sizeof(T) : 1), what);
    return static_cast<T*>(p);
}
}  // namespace

int device_count() {
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess) return 0;
    return n;
}

struct Card::Impl {
    int device = 0, card = 0, full_slots = 0, half_slots = 0, max_rows = 0;
    cudaStream_t st = nullptr;
    uint8_t *full = nullptr, *half = nullptr;
    uint16_t* home = nullptr;
    int32_t* picks = nullptr;
    uint8_t *latent = nullptr, *hid = nullptr, *half_out = nullptr;
    float *out = nullptr, *dump = nullptr, *x = nullptr, *res[3] = {}, *w = nullptr;
    float *W = nullptr, *bias = nullptr, *xr = nullptr, *logits = nullptr, *probs = nullptr, *sel = nullptr;
    int32_t* tie = nullptr;
    unsigned* done = nullptr;
    size_t x_cap = 0;

    void use() const { ck(cudaSetDevice(device), "set device"); }
    void sync() const { ck(cudaStreamSynchronize(st), "kernels"); ck(cudaGetLastError(), "launch"); }
};

Card::Card(int device, int card, int full_slots, int half_slots, int max_rows) : impl_(new Impl) {
    Impl& m = *impl_;
    if (card != 0 && card != 1) throw std::invalid_argument("card must be 0 or 1");
    if (full_slots < 0 || half_slots < 0 || full_slots > kSlotLimit || half_slots > kSlotLimit || max_rows < 1)
        throw std::invalid_argument("card experts: pool sizes");
    m.device = device;
    m.card = card;
    m.full_slots = full_slots;
    m.half_slots = half_slots;
    m.max_rows = max_rows;
    m.use();
    ck(cudaStreamCreateWithFlags(&m.st, cudaStreamNonBlocking), "stream");
    const size_t pairs = size_t(max_rows) * kUsed;
    m.full = dalloc<uint8_t>(size_t(full_slots) * kExpertBytes, "full slots");
    m.half = dalloc<uint8_t>(size_t(half_slots) * kMatrixBytes, "half slots");
    m.home = dalloc<uint16_t>(kExperts, "homes");
    m.picks = dalloc<int32_t>(pairs, "picks");
    m.latent = dalloc<uint8_t>(size_t(max_rows) * kInCodeBytes, "latent codes");
    m.hid = dalloc<uint8_t>(pairs * kHidCodeBytes, "hidden codes");
    m.half_out = dalloc<uint8_t>(pairs * kHidCodeBytes, "half codes");
    m.out = dalloc<float>(pairs * kIn, "results");
    m.dump = dalloc<float>(pairs * kHid, "up sums");
    for (auto& r : m.res) r = dalloc<float>(pairs * kIn, "combine inputs");
    m.w = dalloc<float>(pairs, "weights");
    m.W = dalloc<float>(size_t(kExperts) * cuda::kRouterWidth, "router matrix");
    m.bias = dalloc<float>(kExperts, "router bias");
    m.xr = dalloc<float>(size_t(max_rows) * cuda::kRouterWidth, "router input");
    m.logits = dalloc<float>(size_t(max_rows) * kExperts, "logits");
    m.probs = dalloc<float>(size_t(max_rows) * kExperts, "probs");
    m.sel = dalloc<float>(size_t(max_rows) * kExperts, "selection");
    m.tie = dalloc<int32_t>(max_rows, "tie flags");
    m.done = dalloc<unsigned>(max_rows, "router counters");
    ck(cudaMemset(m.done, 0, size_t(max_rows) * sizeof(unsigned)), "router counters");
    ck(cudaMemset(m.home, 0, kExperts * sizeof(uint16_t)), "homes");
}

Card::~Card() {
    Impl& m = *impl_;
    cudaSetDevice(m.device);
    void* ps[] = {m.full, m.half, m.home, m.picks, m.latent, m.hid, m.half_out, m.out, m.dump, m.x, m.res[0], m.res[1],
                  m.res[2], m.w, m.W, m.bias, m.xr, m.logits, m.probs, m.sel, m.tie, m.done};
    for (void* p : ps)
        if (p) cudaFree(p);
    if (m.st) cudaStreamDestroy(m.st);
}

void Card::upload_full(int slot, const uint8_t* up, const uint8_t* down) {
    Impl& m = *impl_;
    if (slot < 0 || slot >= m.full_slots) throw std::out_of_range("full slot");
    m.use();
    if (up) ck(cudaMemcpy(m.full + size_t(slot) * kExpertBytes, up, kMatrixBytes, cudaMemcpyHostToDevice), "upload up");
    if (down)
        ck(cudaMemcpy(m.full + size_t(slot) * kExpertBytes + kMatrixBytes, down, kMatrixBytes, cudaMemcpyHostToDevice), "upload down");
}

void Card::upload_half(int slot, const uint8_t* up) {
    Impl& m = *impl_;
    if (slot < 0 || slot >= m.half_slots) throw std::out_of_range("half slot");
    m.use();
    ck(cudaMemcpy(m.half + size_t(slot) * kMatrixBytes, up, kMatrixBytes, cudaMemcpyHostToDevice), "upload half");
}

void Card::set_homes(const Home* homes) {
    Impl& m = *impl_;
    for (int e = 0; e < kExperts; ++e) {
        const Home h = homes[e];
        const Place p = home_place(h);
        const bool mine_full = (p == Place::Card0 && m.card == 0) || (p == Place::Card1 && m.card == 1);
        const bool mine_half = p == Place::Half && home_half_card(h) == m.card;
        if (mine_full && home_slot(h) >= m.full_slots) throw std::out_of_range("home names a full slot outside the pool");
        if (mine_half && home_slot(h) >= m.half_slots) throw std::out_of_range("home names a half slot outside the pool");
    }
    m.use();
    ck(cudaMemcpy(m.home, homes, kExperts * sizeof(uint16_t), cudaMemcpyHostToDevice), "homes");
}

void Card::code(const float* x, int n, int rows, BlockQ8* out) {
    Impl& m = *impl_;
    if (n % 32 || rows < 1) throw std::invalid_argument("code: n must be a multiple of 32");
    m.use();
    const size_t nx = size_t(n) * rows;
    if (nx > m.x_cap) {
        if (m.x) cudaFree(m.x);
        m.x = dalloc<float>(nx, "coding input");
        m.x_cap = nx;
    }
    uint8_t* d_out = dalloc<uint8_t>(nx / 32 * sizeof(BlockQ8), "codes");
    ck(cudaMemcpyAsync(m.x, x, nx * 4, cudaMemcpyHostToDevice, m.st), "coding input");
    cuda::launch_code_q8(m.x, n, rows, d_out, m.st);
    ck(cudaMemcpyAsync(out, d_out, nx / 32 * sizeof(BlockQ8), cudaMemcpyDeviceToHost, m.st), "codes");
    m.sync();
    cudaFree(d_out);
}

void Card::experts(const int32_t* picks, int rows, const BlockQ8* latent, BlockQ8* hid, BlockQ8* half_out, float* out,
                   float* dump) {
    Impl& m = *impl_;
    if (rows < 1 || rows > m.max_rows) throw std::invalid_argument("experts: rows");
    m.use();
    const size_t pairs = size_t(rows) * kUsed;
    ck(cudaMemcpyAsync(m.picks, picks, pairs * 4, cudaMemcpyHostToDevice, m.st), "picks");
    ck(cudaMemcpyAsync(m.latent, latent, size_t(rows) * kInCodeBytes, cudaMemcpyHostToDevice, m.st), "latent");
    ck(cudaMemsetAsync(m.hid, 0xA5, pairs * kHidCodeBytes, m.st), "poison");
    ck(cudaMemsetAsync(m.half_out, 0xA5, pairs * kHidCodeBytes, m.st), "poison");
    ck(cudaMemsetAsync(m.out, 0xA5, pairs * kIn * 4, m.st), "poison");
    if (dump) ck(cudaMemsetAsync(m.dump, 0xA5, pairs * kHid * 4, m.st), "poison");
    const cuda::Bank bank{m.full, m.half, m.card};
    cuda::launch_experts(bank, m.home, m.picks, rows, m.latent, m.hid, m.half_out, m.out, dump ? m.dump : nullptr, m.st);
    ck(cudaGetLastError(), "launch");
    if (hid) ck(cudaMemcpyAsync(hid, m.hid, pairs * kHidCodeBytes, cudaMemcpyDeviceToHost, m.st), "hid");
    if (half_out) ck(cudaMemcpyAsync(half_out, m.half_out, pairs * kHidCodeBytes, cudaMemcpyDeviceToHost, m.st), "half");
    if (out) ck(cudaMemcpyAsync(out, m.out, pairs * kIn * 4, cudaMemcpyDeviceToHost, m.st), "out");
    if (dump) ck(cudaMemcpyAsync(dump, m.dump, pairs * kHid * 4, cudaMemcpyDeviceToHost, m.st), "dump");
    m.sync();
}

void Card::down(const int32_t* picks, int rows, const BlockQ8* hid, float* out) {
    Impl& m = *impl_;
    if (rows < 1 || rows > m.max_rows) throw std::invalid_argument("down: rows");
    m.use();
    const size_t pairs = size_t(rows) * kUsed;
    ck(cudaMemcpyAsync(m.picks, picks, pairs * 4, cudaMemcpyHostToDevice, m.st), "picks");
    ck(cudaMemcpyAsync(m.hid, hid, pairs * kHidCodeBytes, cudaMemcpyHostToDevice, m.st), "codes");
    ck(cudaMemsetAsync(m.out, 0xA5, pairs * kIn * 4, m.st), "poison");
    const cuda::Bank bank{m.full, m.half, m.card};
    cuda::k_down<<<dim3(kIn / 8, rows * kUsed), 256, 0, m.st>>>(bank, m.home, m.picks, m.hid, m.out);
    ck(cudaGetLastError(), "launch");
    ck(cudaMemcpyAsync(out, m.out, pairs * kIn * 4, cudaMemcpyDeviceToHost, m.st), "out");
    m.sync();
}

void Card::combine(const int32_t* picks, int rows, const float* weights, const float* r_card0, const float* r_card1,
                   const float* r_host, float* out) {
    Impl& m = *impl_;
    if (rows < 1 || rows > m.max_rows) throw std::invalid_argument("combine: rows");
    m.use();
    const size_t pairs = size_t(rows) * kUsed;
    ck(cudaMemcpyAsync(m.picks, picks, pairs * 4, cudaMemcpyHostToDevice, m.st), "picks");
    ck(cudaMemcpyAsync(m.w, weights, pairs * 4, cudaMemcpyHostToDevice, m.st), "weights");
    const float* src[3] = {r_card0, r_card1, r_host};
    for (int i = 0; i < 3; ++i) ck(cudaMemcpyAsync(m.res[i], src[i], pairs * kIn * 4, cudaMemcpyHostToDevice, m.st), "rows");
    cuda::launch_combine(m.home, m.picks, m.w, rows, m.res[0], m.res[1], m.res[2], m.out, m.st);
    ck(cudaGetLastError(), "launch");
    ck(cudaMemcpyAsync(out, m.out, size_t(rows) * kIn * 4, cudaMemcpyDeviceToHost, m.st), "combined");
    m.sync();
}

void Card::route(const float* W, const float* bias, const float* x, int rows, float* logits, float* probs, float* sel,
                 int32_t* picks, float* weights, int32_t* tie) {
    Impl& m = *impl_;
    if (rows < 1 || rows > m.max_rows) throw std::invalid_argument("route: rows");
    m.use();
    ck(cudaMemcpyAsync(m.W, W, size_t(kExperts) * cuda::kRouterWidth * 4, cudaMemcpyHostToDevice, m.st), "router matrix");
    ck(cudaMemcpyAsync(m.bias, bias, kExperts * 4, cudaMemcpyHostToDevice, m.st), "bias");
    ck(cudaMemcpyAsync(m.xr, x, size_t(rows) * cuda::kRouterWidth * 4, cudaMemcpyHostToDevice, m.st), "router input");
    ck(cudaMemsetAsync(m.picks, 0xFF, size_t(rows) * kUsed * 4, m.st), "poison");
    cuda::launch_router(m.W, m.bias, m.xr, rows, m.logits, m.probs, m.sel, m.done, m.picks, m.w, m.tie, m.st);
    ck(cudaGetLastError(), "launch");
    const size_t n = size_t(rows) * kExperts;
    ck(cudaMemcpyAsync(logits, m.logits, n * 4, cudaMemcpyDeviceToHost, m.st), "logits");
    ck(cudaMemcpyAsync(probs, m.probs, n * 4, cudaMemcpyDeviceToHost, m.st), "probs");
    ck(cudaMemcpyAsync(sel, m.sel, n * 4, cudaMemcpyDeviceToHost, m.st), "sel");
    ck(cudaMemcpyAsync(picks, m.picks, size_t(rows) * kUsed * 4, cudaMemcpyDeviceToHost, m.st), "picks");
    ck(cudaMemcpyAsync(weights, m.w, size_t(rows) * kUsed * 4, cudaMemcpyDeviceToHost, m.st), "weights");
    ck(cudaMemcpyAsync(tie, m.tie, size_t(rows) * 4, cudaMemcpyDeviceToHost, m.st), "ties");
    m.sync();
}

}  // namespace strata::nano::xp::card
