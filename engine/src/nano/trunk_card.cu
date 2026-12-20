// Launches of Nano's trunk kernels (trunk_card.hpp). Compiled with -fmad=false and without fast-math.
#include "trunk_card.hpp"
#include "trunk_kernels.cuh"
#include "model.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <mutex>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>

namespace strata::nano {
namespace {

void check(cudaError_t e, const char* what) {
    if (e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}

constexpr int kStreams = 3 * kern::kW;   // floats of one row's three streams

// raise the dynamic shared memory limit of a kernel once per device
void allow_smem(const void* f, size_t bytes, int dev) {
    static std::mutex mu;
    static std::set<std::pair<const void*, int>> done;
    if (bytes <= 48 * 1024) return;
    std::lock_guard<std::mutex> lk(mu);
    if (done.count({f, dev})) return;
    check(cudaFuncSetAttribute(f, cudaFuncAttributeMaxDynamicSharedMemorySize, int(bytes)), "smem attribute");
    done.insert({f, dev});
}

// Single-row, width-3072 form of k_prod. Keep the four 16-byte loads of the next group in flight while
// consuming the current four. A lane still updates its eight position sums in increasing K order.
template <int PRO, int EPI>
__global__ void __launch_bounds__(256, 2) k_prod_3072(kern::Segs g, int, kern::ProArgs pa, kern::EpiArgs ea) {
    using namespace kern;
    constexpr int groups = kW / 32, U = 4;
    static_assert(groups % (2 * U) == 0);
    extern __shared__ __align__(16) unsigned char smem[];
    __shared__ double red[33];
    auto* xsm = reinterpret_cast<uint16_t*>(smem);
    auto* tmp = reinterpret_cast<float*>(xsm + kW);
    prologue<PRO>(pa, 1, kW, xsm, tmp, red);
    const int t = threadIdx.x & 3, per_block = blockDim.x / 4;
    const auto* x = reinterpret_cast<const uint4*>(xsm) + t;
    for (int base = blockIdx.x * per_block; base < g.total; base += gridDim.x * per_block) {
        const int o = base + int(threadIdx.x / 4);
        // Keep all lanes in combine4 even on a partial final warp.
        int oo = o < g.total ? o : 0;
        const int seg = seg_of(g, oo);
        const Seg& sg = g.s[seg];
        const auto* w = reinterpret_cast<const uint4*>(sg.w + size_t(oo) * kW) + t;
        float s[8] = {};
        uint4 a[U], b[U];
#pragma unroll
        for (int u = 0; u < U; ++u) a[u] = __ldg(w + 4 * u);
#pragma unroll 1
        for (int k = 0; k < groups; k += 2 * U) {
#pragma unroll
            for (int u = 0; u < U; ++u) b[u] = __ldg(w + 4 * (k + U + u));
#pragma unroll
            for (int u = 0; u < U; ++u) fma8(s, a[u], x[4 * (k + u)]);
            if (k + 2 * U < groups) {
#pragma unroll
                for (int u = 0; u < U; ++u) a[u] = __ldg(w + 4 * (k + 2 * U + u));
            }
#pragma unroll
            for (int u = 0; u < U; ++u) fma8(s, b[u], x[4 * (k + U + u)]);
        }
        const float val = combine4(s, t);
        if (o < g.total && t == 0) epilogue<EPI>(ea, sg.y, sg.ys, 0, oo, val);
    }
}

template <int R, int PRO, int EPI>
const void* pick_prod(int form, int unroll) {
    using namespace kern;
    if (form == kFormWarp) return reinterpret_cast<const void*>(&k_prod<R, 4, kFormWarp, PRO, EPI>);
    switch (unroll) {
    case 2: return reinterpret_cast<const void*>(&k_prod<R, 2, kForm16, PRO, EPI>);
    case 8: return reinterpret_cast<const void*>(&k_prod<R, 8, kForm16, PRO, EPI>);
    default: return reinterpret_cast<const void*>(&k_prod<R, 4, kForm16, PRO, EPI>);
    }
}
template <int R, int EPI>
const void* pick_down(int unroll) {
    using namespace kern;
    switch (unroll) {
    case 2: return reinterpret_cast<const void*>(&k_down<R, 2, EPI>);
    case 8: return reinterpret_cast<const void*>(&k_down<R, 8, EPI>);
    default: return reinterpret_cast<const void*>(&k_down<R, 4, EPI>);
    }
}
int chunk_of(int left) { return left >= 8 ? 8 : left >= 4 ? 4 : left >= 2 ? 2 : 1; }

template <typename T>
T* at(T* p, long long off) { return p ? p + off : p; }

}  // namespace

// The launchers, a friend of TrunkCard. A span is cut into launches of 8, 4, 2 and 1 rows; rows never interact.
struct TrunkLaunch {
    template <int PRO, int EPI>
    static void prod(TrunkCard& c, kern::Segs g, int n_in, int R, kern::ProArgs pa, kern::EpiArgs ea) {
        using namespace kern;
        if (n_in % 32) throw std::runtime_error("product input width not a multiple of 32");
        check(cudaSetDevice(c.dev_), "cudaSetDevice");
        g.total = 0;
        for (int k = 0; k < g.n; ++k) g.total += g.s[k].rows;
        pa.st.seq = c.counters_;
        pa.st.force_seq = c.cfg_.force_seq_norm;
        for (int r0 = 0; r0 < R;) {
            const int n = chunk_of(R - r0);
            Segs gs = g;
            for (int k = 0; k < gs.n; ++k) gs.s[k].y = at(gs.s[k].y, r0 * gs.s[k].ys);
            ProArgs p = pa;
            p.x = at(p.x, r0 * p.xs);
            p.streams = at(p.streams, (long long) r0 * kStreams);
            p.dbg_a = at(p.dbg_a, (long long) r0 * n_in);
            p.dbg_x = at(p.dbg_x, (long long) r0 * n_in);
            EpiArgs e = ea;
            e.act = at(e.act, r0 * e.as);
            e.actb = at(e.actb, r0 * e.as);
            e.add = at(e.add, r0 * e.adds);
            e.s_in = at(e.s_in, (long long) r0 * kStreams);
            e.s_out = at(e.s_out, (long long) r0 * kStreams);
            e.dbg_mixed = at(e.dbg_mixed, (long long) r0 * kStreams);
            e.dbg_written = at(e.dbg_written, (long long) r0 * kStreams);
            e.dbg_f = at(e.dbg_f, (long long) r0 * kW);
            const bool pipeline = n == 1 && n_in == kW && c.cfg_.form == kForm16 && c.cfg_.unroll == 4;
            const void* f = pipeline ? reinterpret_cast<const void*>(&k_prod_3072<PRO, EPI>)
                          : n == 8 ? pick_prod<8, PRO, EPI>(c.cfg_.form, c.cfg_.unroll)
                          : n == 4 ? pick_prod<4, PRO, EPI>(c.cfg_.form, c.cfg_.unroll)
                          : n == 2 ? pick_prod<2, PRO, EPI>(c.cfg_.form, c.cfg_.unroll)
                                   : pick_prod<1, PRO, EPI>(c.cfg_.form, c.cfg_.unroll);
            const size_t smem = ((size_t(n) * n_in * 2 + 15) & ~size_t(15)) + (PRO != kProVec ? size_t(n_in) * 4 : 0);
            allow_smem(f, smem, c.dev_);
            const int threads = c.cfg_.threads;
            const int per_block = c.cfg_.form == kFormWarp ? threads / 32 : threads / 4;
            const int tiles = (gs.total + per_block - 1) / per_block;
            const int grid = std::max(1, std::min(tiles, c.cfg_.grid_per_sm * c.sms_));
            void* args[] = {&gs, &n_in, &p, &e};
            check(cudaLaunchKernel(f, dim3(grid), dim3(threads), args, smem, static_cast<cudaStream_t>(c.stream_)),
                  "product launch");
            ++c.launches_;
            r0 += n;
        }
    }

    template <int EPI>
    static void down(TrunkCard& c, kern::DownArgs d, int R, kern::EpiArgs ea) {
        using namespace kern;
        check(cudaSetDevice(c.dev_), "cudaSetDevice");
        const int threads = c.cfg_.down_threads;
        if (d.n_out % (8 * threads) || d.n_in % 32 || d.n_out / (8 * threads) > 256)
            throw std::runtime_error("down product shape does not tile");
        d.skip = c.cfg_.zero_skip;
        d.part = c.part_;
        d.tickets = c.tickets_;
        d.redo = c.counters_ + 1;
        for (int r0 = 0; r0 < R;) {
            const int n = chunk_of(R - r0);
            DownArgs dd = d;
            dd.actb = d.actb + r0 * d.as;
            dd.y = at(d.y, r0 * d.ys);
            EpiArgs e = ea;
            e.add = at(e.add, r0 * e.adds);
            e.s_in = at(e.s_in, (long long) r0 * kStreams);
            e.s_out = at(e.s_out, (long long) r0 * kStreams);
            e.dbg_mixed = at(e.dbg_mixed, (long long) r0 * kStreams);
            e.dbg_written = at(e.dbg_written, (long long) r0 * kStreams);
            e.dbg_f = at(e.dbg_f, (long long) r0 * kW);
            const void* f = n == 8 ? pick_down<8, EPI>(c.cfg_.unroll)
                          : n == 4 ? pick_down<4, EPI>(c.cfg_.unroll)
                          : n == 2 ? pick_down<2, EPI>(c.cfg_.unroll)
                                   : pick_down<1, EPI>(c.cfg_.unroll);
            const size_t smem = size_t(d.n_in / 32) * 2;
            void* args[] = {&dd, &e};
            check(cudaLaunchKernel(f, dim3(d.n_out / (8 * threads), 32), dim3(threads), args, smem,
                                   static_cast<cudaStream_t>(c.stream_)), "down launch");
            ++c.launches_;
            r0 += n;
        }
    }
};

TrunkCard::TrunkCard(int device, const TrunkConfig& cfg, int max_rows) : dev_(device), cfg_(cfg), max_rows_(max_rows) {
    if (const std::string why = cfg.invalid(); !why.empty()) throw std::runtime_error("trunk config: " + why);
    if (max_rows < 1) throw std::runtime_error("trunk config: max_rows must be at least 1");
    check(cudaSetDevice(dev_), "cudaSetDevice");
    check(cudaDeviceGetAttribute(&sms_, cudaDevAttrMultiProcessorCount, dev_), "SM count");
    const uint64_t R = uint64_t(max_rows);
    proj_ = static_cast<float*>(alloc(R * kern::kProj * 4));
    y_ = static_cast<float*>(alloc(R * 4096 * 4));
    mid_ = static_cast<float*>(alloc(R * kStreams * 4));
    d_ = static_cast<float*>(alloc(R * kern::kW * 4));
    actb_ = static_cast<uint16_t*>(alloc(R * Dims::dense_hidden * 2));
    part_ = static_cast<float*>(alloc(uint64_t(kern::kMaxR) * 32 * kern::kW * 4));
    tickets_ = static_cast<unsigned*>(alloc(256 * sizeof(unsigned)));
    counters_ = static_cast<unsigned long long*>(alloc(2 * sizeof(unsigned long long)));
    check(cudaMemset(tickets_, 0, 256 * sizeof(unsigned)), "cudaMemset");
    check(cudaMemset(counters_, 0, 2 * sizeof(unsigned long long)), "cudaMemset");
}

TrunkCard::~TrunkCard() {
    cudaSetDevice(dev_);
    cudaDeviceSynchronize();
    for (void* p : {static_cast<void*>(proj_), static_cast<void*>(y_), static_cast<void*>(mid_), static_cast<void*>(d_),
                    static_cast<void*>(actb_), static_cast<void*>(part_), static_cast<void*>(tickets_),
                    static_cast<void*>(counters_)})
        if (p) cudaFree(p);
}

void* TrunkCard::alloc(uint64_t bytes) {
    check(cudaSetDevice(dev_), "cudaSetDevice");
    size_t free = 0, total = 0;
    check(cudaMemGetInfo(&free, &total), "cudaMemGetInfo");
    if (free < bytes + (256ull << 20))
        throw std::runtime_error("card " + std::to_string(dev_) + ": " + std::to_string(free >> 20) + " MiB free, " +
                                 std::to_string((bytes >> 20) + 256) + " MiB needed");
    void* p = nullptr;
    check(cudaMalloc(&p, bytes ? bytes : 1), "cudaMalloc");
    return p;
}
void TrunkCard::free(void* p) {
    if (p) { cudaSetDevice(dev_); cudaFree(p); }
}
void TrunkCard::put(void* dst, const void* src, uint64_t bytes) {
    check(cudaSetDevice(dev_), "cudaSetDevice");
    check(cudaMemcpy(dst, src, bytes, cudaMemcpyHostToDevice), "cudaMemcpy to card");
}
void TrunkCard::get(void* dst, const void* src, uint64_t bytes) {
    check(cudaSetDevice(dev_), "cudaSetDevice");
    check(cudaMemcpy(dst, src, bytes, cudaMemcpyDeviceToHost), "cudaMemcpy from card");
}
void TrunkCard::sync() {
    check(cudaSetDevice(dev_), "cudaSetDevice");
    check(cudaGetLastError(), "kernel launch");
    check(cudaDeviceSynchronize(), "cudaDeviceSynchronize");
}
unsigned long long TrunkCard::norm_redos() {
    unsigned long long v = 0;
    sync();
    get(&v, counters_, sizeof v);
    return v;
}
unsigned long long TrunkCard::down_redos() {
    unsigned long long v = 0;
    sync();
    get(&v, counters_ + 1, sizeof v);
    return v;
}

DevBlock TrunkCard::upload(const Model& m, int index, const Fetch& fetch) {
    check(cudaSetDevice(dev_), "cudaSetDevice");
    const Block& blk = m.blocks().at(index);
    DevBlock b;
    b.allocations.reserve(32);
    void* tmp_live = nullptr;   // a transpose's temporary copy while it exists
    try {   // a failed upload frees everything it took
    b.index = index;
    b.mixer = int(blk.mixer);
    b.ffn = int(blk.ffn);
    auto copy = [&](const Tensor* t) -> void* {
        if (!t) return nullptr;
        void* p = alloc(t->bytes);
        b.allocations.push_back(p);
        put(p, fetch(t->name, t->bytes), t->bytes);
        return p;
    };
    auto f32 = [&](const Tensor* t) { return static_cast<const float*>(copy(t)); };
    auto b16 = [&](const Tensor* t) { return static_cast<const uint16_t*>(copy(t)); };
    // a down matrix (3072 rows of n_in) stored by column: n_in rows of 3072
    auto by_column = [&](const Tensor* t) -> const uint16_t* {
        const int n_in = int(t->shape[0]), rows = int(t->shape[1]);
        void* tmp = tmp_live = alloc(t->bytes);
        put(tmp, fetch(t->name, t->bytes), t->bytes);
        void* p = alloc(t->bytes);
        b.allocations.push_back(p);
        kern::k_transpose<<<dim3(n_in / 32, rows / 32), dim3(32, 8)>>>(static_cast<const uint16_t*>(tmp),
                                                                        static_cast<uint16_t*>(p), rows, n_in);
        sync();
        free(tmp);
        tmp_live = nullptr;
        return static_cast<const uint16_t*>(p);
    };
    b.attn_read = f32(blk.hc_attn_read);
    b.attn_mix = f32(blk.hc_attn_mix);
    b.attn_write = f32(blk.hc_attn_write);
    b.attn_norm = f32(blk.attn_norm);
    if (blk.mixer == Mixer::Recurrent) {
        b.out = b16(blk.attn_output);
        b.out_in = int(blk.attn_output->shape[0]);
        b.q = b16(blk.attn_q);
        b.k = b16(blk.attn_k);
        b.v = b16(blk.attn_v);
        b.gate = b16(blk.attn_gate);
        b.beta = b16(blk.ssm_beta);
        b.alpha = b16(blk.ssm_alpha);
        b.conv_w = f32(blk.ssm_conv1d);
        b.dt_bias = f32(blk.ssm_dt_b);
        b.ssm_a = f32(blk.ssm_a);
        b.ssm_norm = f32(blk.ssm_norm);
    }
    if (blk.ffn != Ffn::None) {
        b.ffn_read = f32(blk.hc_ffn_read);
        b.ffn_mix = f32(blk.hc_ffn_mix);
        b.ffn_write = f32(blk.hc_ffn_write);
        b.ffn_norm = f32(blk.ffn_norm);
        const bool dense = blk.ffn == Ffn::Dense;
        b.up = b16(dense ? blk.ffn_up : blk.up_shexp);
        b.down_t = by_column(dense ? blk.ffn_down : blk.down_shexp);
        b.hidden = dense ? Dims::dense_hidden : Dims::shared_hidden;
        if (!dense) {
            b.moe_read = f32(blk.hc_moe_read);
            b.pre_exp_norm = f32(blk.ffn_pre_exp_norm);
            b.latent_down = b16(blk.latent_down);
            b.latent_up = b16(blk.latent_up);
            b.routed_norm = f32(blk.routed_norm);
        }
    }
    } catch (...) {
        free(tmp_live);
        release(b);
        throw;
    }
    return b;
}

void TrunkCard::release(DevBlock& b) {
    for (void* p : b.allocations) free(p);
    b = DevBlock{};
}

RecState TrunkCard::new_state() {
    RecState s;
    s.conv = static_cast<float*>(alloc(16896ull * 3 * 4));
    try {
        s.state = static_cast<float*>(alloc(24ull * 64 * 128 * 4));
        check(cudaMemset(s.conv, 0, 16896ull * 3 * 4), "cudaMemset");
        check(cudaMemset(s.state, 0, 24ull * 64 * 128 * 4), "cudaMemset");
    } catch (...) {
        release(s);   // frees what was taken (free of a null pointer does nothing)
        throw;
    }
    return s;
}
void TrunkCard::release(RecState& s) {
    free(s.conv);
    free(s.state);
    s = RecState{};
}

void TrunkCard::proj(const DevBlock& b, const float* s_in, float* proj, int R, BlockDebug* dbg) {
    using namespace kern;
    Segs g;
    const uint16_t* w[6] = {b.q, b.k, b.v, b.gate, b.beta, b.alpha};
    const int rows[6] = {3072, 9216, 4608, 1536, 72, 24};
    const int offs[6] = {kQ0, kK0, kV0, kG0, kB0, kA0};
    g.n = 6;
    for (int k = 0; k < 6; ++k) g.s[k] = Seg{w[k], proj + offs[k], kProj, rows[k]};
    ProArgs pa;
    pa.streams = s_in;
    pa.read_w = b.attn_read;
    pa.norm_w = b.attn_norm;
    pa.eps = 1e-5f;
    pa.dbg_a = dbg ? dbg->a : nullptr;
    pa.dbg_x = dbg ? dbg->x : nullptr;
    TrunkLaunch::prod<kProStream, kEpiStore>(*this, g, kW, R, pa, EpiArgs{});
}

void TrunkCard::recurrent(const DevBlock& b, RecState& st, const float* proj, float* y, int R, BlockDebug* dbg) {
    using namespace kern;
    RecArgs a;
    a.proj = proj;
    a.conv = st.conv;
    a.state = st.state;
    a.conv_rows = st.conv_rows;
    a.state_rows = st.state_rows;
    a.conv_w = b.conv_w;
    a.dt_bias = b.dt_bias;
    a.ssm_a = b.ssm_a;
    a.ssm_norm = b.ssm_norm;
    a.y = y;
    a.st.seq = counters_;
    a.st.force_seq = cfg_.force_seq_norm;
    if (dbg) {
        a.dbg_conv = dbg->conv;
        a.dbg_silu = dbg->silu;
        a.dbg_attn = dbg->attn;
        a.dbg_gated = dbg->gated;
    }
    check(cudaSetDevice(dev_), "cudaSetDevice");
    k_rec<<<24, 256, 0, static_cast<cudaStream_t>(stream_)>>>(a, R);
    check(cudaGetLastError(), "recurrent launch");
    ++launches_;
}

void TrunkCard::out_write(const DevBlock& b, const float* in, const float* s_in, float* s_out, int R, BlockDebug* dbg) {
    using namespace kern;
    Segs g;
    g.n = 1;
    g.s[0] = Seg{b.out, dbg ? dbg->out : nullptr, kW, kW};
    ProArgs pa;
    pa.x = in;
    pa.xs = b.out_in;
    EpiArgs ea;
    ea.s_in = s_in;
    ea.mix = b.attn_mix;
    ea.write_w = b.attn_write;
    ea.s_out = s_out;
    ea.dbg_mixed = dbg ? dbg->mixed : nullptr;
    ea.dbg_written = dbg ? dbg->written : nullptr;
    TrunkLaunch::prod<kProVec, kEpiWrite>(*this, g, b.out_in, R, pa, ea);
}

void TrunkCard::stream_write(const DevBlock& b, const float* f, const float* s_in, float* s_out, int R, BlockDebug* dbg) {
    using namespace kern;
    EpiArgs ea;
    ea.s_in = s_in;
    ea.mix = b.attn_mix;
    ea.write_w = b.attn_write;
    ea.s_out = s_out;
    ea.dbg_mixed = dbg ? dbg->mixed : nullptr;
    ea.dbg_written = dbg ? dbg->written : nullptr;
    check(cudaSetDevice(dev_), "cudaSetDevice");
    k_write<<<std::max(1, std::min(sms_ * 4, (R * kW + 255) / 256)), 256, 0, static_cast<cudaStream_t>(stream_)>>>(ea, f, R);
    check(cudaGetLastError(), "write launch");
    ++launches_;
}

void TrunkCard::ffn_up(const DevBlock& b, const float* s_mid, int R, BlockDebug* dbg) {
    using namespace kern;
    Segs g;
    g.n = 1;
    g.s[0] = Seg{b.up, dbg ? dbg->up : nullptr, b.hidden, b.hidden};
    ProArgs pa;
    pa.streams = s_mid;
    pa.read_w = b.ffn_read;
    pa.norm_w = b.ffn_norm;
    pa.eps = 1e-5f;
    pa.dbg_a = dbg ? dbg->f_a : nullptr;
    pa.dbg_x = dbg ? dbg->f_x : nullptr;
    EpiArgs ea;
    ea.act = dbg ? dbg->act : nullptr;
    ea.actb = actb_;
    ea.as = b.hidden;
    TrunkLaunch::prod<kProStream, kEpiRelu2>(*this, g, kW, R, pa, ea);
}

void TrunkCard::ffn_down(const DevBlock& b, const float* s_mid, float* s_out, float* d, int R, BlockDebug* dbg) {
    using namespace kern;
    DownArgs da;
    da.wt = b.down_t;
    da.actb = actb_;
    da.as = b.hidden;
    da.n_in = b.hidden;
    da.n_out = kW;
    da.ys = kW;
    if (s_out) {
        da.y = dbg ? dbg->down : nullptr;
        EpiArgs ea;
        ea.s_in = s_mid;
        ea.mix = b.ffn_mix;
        ea.write_w = b.ffn_write;
        ea.s_out = s_out;
        ea.dbg_mixed = dbg ? dbg->f_mixed : nullptr;
        ea.dbg_written = dbg ? dbg->f_written : nullptr;
        ea.dbg_f = dbg ? dbg->f : nullptr;
        TrunkLaunch::down<kEpiWrite>(*this, da, R, ea);
    } else {
        da.y = d;
        TrunkLaunch::down<kEpiStore>(*this, da, R, EpiArgs{});
    }
}

void TrunkCard::routed_tail(const DevBlock& b, const float* moe_sum, const float* d, const float* s_mid, float* s_out,
                            int R, BlockDebug* dbg) {
    using namespace kern;
    Segs g;
    g.n = 1;
    g.s[0] = Seg{b.latent_up, dbg ? dbg->lat_up : nullptr, kW, kW};
    ProArgs pa;
    pa.x = moe_sum;
    pa.xs = Dims::latent;
    pa.norm_w = b.routed_norm;
    pa.eps = 1e-5f;
    pa.dbg_x = dbg ? dbg->r_x : nullptr;
    EpiArgs ea;
    ea.add = d;
    ea.adds = kW;
    ea.s_in = s_mid;
    ea.mix = b.ffn_mix;
    ea.write_w = b.ffn_write;
    ea.s_out = s_out;
    ea.dbg_mixed = dbg ? dbg->f_mixed : nullptr;
    ea.dbg_written = dbg ? dbg->f_written : nullptr;
    ea.dbg_f = dbg ? dbg->f : nullptr;
    TrunkLaunch::prod<kProNorm, kEpiWrite>(*this, g, Dims::latent, R, pa, ea);
}

void TrunkCard::moe_in(const DevBlock& b, const float* s_in, float* latent, int R, BlockDebug* dbg) {
    using namespace kern;
    Segs g;
    g.n = 1;
    g.s[0] = Seg{b.latent_down, latent, Dims::latent, Dims::latent};
    ProArgs pa;
    pa.streams = s_in;
    pa.read_w = b.moe_read;
    pa.norm_w = b.pre_exp_norm;
    pa.eps = 1e-5f;
    pa.dbg_a = dbg ? dbg->m_a : nullptr;
    pa.dbg_x = dbg ? dbg->m_x : nullptr;
    TrunkLaunch::prod<kProStream, kEpiStore>(*this, g, kW, R, pa, EpiArgs{});
}

void TrunkCard::moe_in(const DevBlock& b, const float* s_in, float* latent, float* x_moe, int R) {
    BlockDebug d;
    d.m_x = x_moe;
    moe_in(b, s_in, latent, R, &d);
}

void TrunkCard::read_norm(const DevBlock& b, const float* s_in, float* x, int R) {
    using namespace kern;
    Segs g;   // no output rows: one block runs the prologue, which stores the normalised F32 input
    g.n = 1;
    g.s[0] = Seg{nullptr, nullptr, 0, 0};
    ProArgs pa;
    pa.streams = s_in;
    pa.read_w = b.attn_read;
    pa.norm_w = b.attn_norm;
    pa.eps = 1e-5f;
    pa.dbg_x = x;
    TrunkLaunch::prod<kProStream, kEpiStore>(*this, g, kW, R, pa, EpiArgs{});
}

void TrunkCard::block(const DevBlock& b, RecState* st, const float* s_in, float* s_out, int R, const float* moe_sum,
                      const float* att, float* latent, BlockDebug* dbg) {
    if (R > max_rows_) throw std::runtime_error("span longer than the card's scratch");
    const bool routed = b.ffn == int(Ffn::Routed);
    if (routed && latent) moe_in(b, s_in, latent, R, dbg);
    float* mid = b.ffn == int(Ffn::None) ? s_out : mid_;
    if (b.mixer == int(Mixer::Recurrent)) {
        if (!st) throw std::runtime_error("a recurrent block needs its state");
        proj(b, s_in, proj_, R, dbg);
        recurrent(b, *st, proj_, y_, R, dbg);
        out_write(b, y_, s_in, mid, R, dbg);
    } else {
        if (!att) throw std::runtime_error("an attention block needs the attention mixer's output");
        stream_write(b, att, s_in, mid, R, dbg);
    }
    if (b.ffn == int(Ffn::None)) return;
    ffn_up(b, mid_, R, dbg);
    if (!routed) {
        ffn_down(b, mid_, s_out, nullptr, R, dbg);
        return;
    }
    if (!moe_sum) throw std::runtime_error("a routed block needs the experts' sum");
    ffn_down(b, mid_, nullptr, d_, R, dbg);
    if (dbg && dbg->down)
        check(cudaMemcpyAsync(dbg->down, d_, size_t(R) * kern::kW * 4, cudaMemcpyDeviceToDevice, static_cast<cudaStream_t>(stream_)),
              "copy");
    routed_tail(b, moe_sum, d_, mid_, s_out, R, dbg);
}

void TrunkCard::output_from_streams(const float* head_read, const float* out_norm, const float* l_out, const uint16_t* w,
                                    int rows, float* logits, long long ls, int R, float* x_out) {
    using namespace kern;
    Segs g;
    g.n = 1;
    g.s[0] = Seg{w, logits, ls, rows};
    ProArgs pa;
    pa.streams = l_out;
    pa.read_w = head_read;
    pa.norm_w = out_norm;
    pa.eps = 1e-5f;
    pa.dbg_x = x_out;
    TrunkLaunch::prod<kProStream, kEpiStore>(*this, g, kW, R, pa, EpiArgs{});
}

void TrunkCard::output_from_x(const float* x, const uint16_t* w, int rows, float* logits, long long ls, int R) {
    using namespace kern;
    Segs g;
    g.n = 1;
    g.s[0] = Seg{w, logits, ls, rows};
    ProArgs pa;
    pa.x = x;
    pa.xs = kW;
    TrunkLaunch::prod<kProVec, kEpiStore>(*this, g, kW, R, pa, EpiArgs{});
}

}  // namespace strata::nano
