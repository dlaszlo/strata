// The card kernels of the joined Nano token (plan step 6) that are not the trunk's (trunk_card.cu) or the attention
// mixer's (attn.cu): the embedding expansion, the launchers of step 5's router, latent coding and combination
// (experts_cuda.cuh, whose kernel definitions this translation unit owns for the join target; nano-experts-card is
// not linked with it), and the fused schedule's own kernels (the live embedding, the seed and boundary kernel), made
// of the trunk's and step 5's device bodies. Compiled with -fmad=false, without fast math.
#include "join_dev.hpp"

#include "experts_batch.cuh"
#define STRATA_NANO_TRUNK_BODIES_ONLY
#include "trunk_kernels.cuh"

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

namespace {
__host__ __device__ inline xp::cuda::Bank bank_of(const ExpertBank& b) {
    xp::cuda::Bank k{nullptr, nullptr, b.card};
    k.full_ptr = b.full_ptr;
    k.half_ptr = b.half_ptr;
    return k;
}
__global__ void k_publish1(const float* __restrict__ out, Card1Packet* pkt, uint32_t gen) {
    for (int i = threadIdx.x; i < 10 * 768; i += blockDim.x) ((volatile float*) pkt->out)[i] = out[i];
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0) {
        pkt->stamp = gen;
        __threadfence_system();
    }
}
}  // namespace

void experts(const ExpertBank& bank, const uint16_t* home, const int32_t* picks, int rows, const uint8_t* latent,
             uint8_t* hid, uint8_t* half_out, float* out, void* stream, bool plain) {
    if (!bank.full_ptr || !bank.half_ptr) throw std::invalid_argument("experts: the bank needs both slot tables");
    if (plain)
        xp::cuda::launch_plain_experts(bank_of(bank), home, picks, rows, latent, hid, nullptr, out, nullptr, st(stream));
    else
        xp::cuda::launch_experts(bank_of(bank), home, picks, rows, latent, hid, half_out, out, nullptr, st(stream));
    check(cudaGetLastError(), "experts launch");
}

int plain_batch(const uint8_t* arena, const ExpertBank& bank, const uint32_t* list, int groups,
                const uint8_t* latent, uint8_t* hid, float* out, void* stream) {
    if (!groups) return 0;
    const auto b = arena ? xp::cuda::Bank{arena, nullptr, 0} : bank_of(bank);
    xp::cuda::launch_plain_batch(b, list, groups, latent, hid, out, st(stream));
    check(cudaGetLastError(), "plain prompt batch");
    return 2;
}

int plain_prompt_experts(const uint8_t* arena, const uint16_t* home, const int32_t* picks, int rows,
                         const uint8_t* latent, uint8_t* hid, float* out) {
    if (rows < 1 || rows > 65535 / xp::cuda::kUsed) throw std::invalid_argument("plain prompt: invalid tile size");
    xp::cuda::launch_plain_experts({arena, nullptr, 0}, home, picks, rows, latent, hid, nullptr, out, nullptr, nullptr);
    check(cudaGetLastError(), "plain prompt experts launch");
    return 2;
}

void publish1(const float* out, Card1Packet* pkt, uint32_t gen, void* stream) {
    k_publish1<<<1, 256, 0, st(stream)>>>(out, pkt, gen);
    check(cudaGetLastError(), "card 1 publish launch");
}

namespace {
__global__ void k_publish_x(const float* __restrict__ x, XPacket* pkt, const Desc* desc) {
    for (int i = threadIdx.x; i < 3072; i += blockDim.x) ((volatile float*) pkt->x)[i] = x[i];
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0) {
        pkt->stamp = desc->gen;
        __threadfence_system();
    }
}
}  // namespace

void publish_x(const float* x, XPacket* pkt, const Desc* desc, void* stream) {
    k_publish_x<<<1, 256, 0, st(stream)>>>(x, pkt, desc);
    check(cudaGetLastError(), "output input publish launch");
}

// ------------------------------------------------------------------------------------------ the fused schedule
namespace {

static_assert(sizeof(RoutePacket) % 4 == 0 && sizeof(ResultPacket) % 4 == 0, "packet layout");
constexpr int kW = 3072, kLat = 768, kExp = 512, kUsed = 10, kCodeBytes = 816;
constexpr int kRouterTiles = kExp / 8;   // 8 experts (one per warp) a tile
constexpr int kLatTiles = kLat / 64;     // 64 outputs (four threads each) a tile

__device__ __forceinline__ unsigned long long now_ns() {
    unsigned long long t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    return t;
}

__global__ void k_embed_live(const HostIn* __restrict__ in, float* __restrict__ s, Desc* __restrict__ desc) {
    const volatile uint16_t* e = in->emb;
    const volatile float* image = in->image;
    const bool projected = *(const volatile int32_t*) &in->token == -1;
    for (int j = blockIdx.x * blockDim.x + threadIdx.x; j < kW; j += gridDim.x * blockDim.x) {
        const float v = projected ? image[j] : __uint_as_float(uint32_t(e[j]) << 16);
        s[j * 3] = v;
        s[j * 3 + 1] = v;
        s[j * 3 + 2] = v;
    }
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        desc->error = 0;
        desc->pos = *(const volatile int32_t*) &in->pos;
        desc->gen = *(const volatile uint32_t*) &in->gen;
    }
}

// Keep the frequent status checks on the device. Only the first failing
// CTA publishes the error to the host. No atomic operation crosses PCIe.
__device__ __forceinline__ bool failed(const RouteArgs& a) { return atomicAdd(&a.desc->error, 0) != 0; }
__device__ void fail(const RouteArgs& a, int code) {
    if (atomicCAS(&a.desc->error, 0, code) == 0) {
        a.status->block = a.block;
        a.status->error = code;
    }
    __threadfence_system();
}

// Grid-wide barrier of the co-resident (cooperative) grid: a counter and a generation word. Each CTA's writes before
// the barrier are fenced (device scope) before it arrives; the last CTA resets the counter and advances the
// generation. The wait is bounded: on time out the status is set and the CTA goes on (the words are then stale and
// cleared by the host before the next launch).
__device__ __forceinline__ void grid_barrier(const RouteArgs& a, long long slack_ns = 0) {
    __syncthreads();
    if (threadIdx.x == 0) {
        unsigned* bar = a.bar;
        volatile unsigned* gen = bar + 1;
        const unsigned g = *gen;
        __threadfence();
        if (atomicAdd(bar, 1u) == gridDim.x - 1) {
            atomicExch(bar, 0u);
            __threadfence();
            atomicAdd(bar + 1, 1u);
        } else {
            const unsigned long long t0 = now_ns();
            while (*gen == g) {   // bounded: on time out the status is set and no later phase does work
                if ((long long) (now_ns() - t0) > a.timeout_ns + slack_ns) { fail(a, 3); break; }
                __nanosleep(64);
            }
        }
        __threadfence();
    }
    __syncthreads();
}

template <int U>
__global__ void __launch_bounds__(256) k_route(RouteArgs a) {
    using namespace strata::nano::kern;
    // the trunk bodies' buffers, and the same bytes for the experts' bodies (each at most kSmem)
    constexpr int kSmem = kW * 2 + kW * 4 + kW * 4;
    static_assert(xp::cuda::kUpSmem <= kSmem && xp::cuda::kDownSmem <= kSmem, "expert tiles fit the route kernel's buffers");
    __shared__ __align__(16) unsigned char smraw[kSmem];
    uint16_t* xsm = reinterpret_cast<uint16_t*>(smraw);
    float* tmp = reinterpret_cast<float*>(smraw + kW * 2);
    float* xf = reinterpret_cast<float*>(smraw + kW * 6);
    __shared__ double red[33];
    __shared__ float wsh[kUsed];
    __shared__ int srcsh[kUsed];
    __shared__ bool last;
    __shared__ int go;   // this CTA may do the next phase's work: every wait so far succeeded (status clear)
    const int cta = blockIdx.x, ncta = gridDim.x;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const uint32_t gen = a.desc->gen;
    NormStats st;
    st.seq = a.norm_redo;
    st.force_seq = a.force_seq_norm;

    if (a.r_this >= 0) {
        // W: the host's results of this block (every CTA waits for the stamp itself; bounded; a failed wait sets the
        // sticky status and the CTA goes on through every later barrier, so no peer is stranded)
        const ResultPacket* rp = a.res + a.r_this;
        for (int k = 0; k < 3; ++k)   // L2 pre-load (item 15): fire and forget, while the host still works
            if (a.preload[k])
                for (unsigned long long off = (unsigned long long) (cta * blockDim.x + threadIdx.x) * 128; off < a.preload_bytes[k];
                     off += (unsigned long long) ncta * blockDim.x * 128)
                    asm volatile("prefetch.global.L2 [%0];" ::"l"(static_cast<const char*>(a.preload[k]) + off));
        // X (step 7): card 0's own experts of this block, over the whole grid, before the wait. The barriers are
        // uniform (x_on is an argument); a CTA whose status shows a failure, or a flagged route (the host then
        // computes every rank), does no work.
        if (a.x_on) {
            if (threadIdx.x == 0) go = !failed(a) && *(const volatile int32_t*) a.tie == 0;
            __syncthreads();
            const xp::cuda::Bank bank = bank_of(a.x_bank);
            static_assert(xp::cuda::kPlainUpSmem <= kSmem && xp::cuda::kPlainDownSmem <= kSmem);
            // Both grid barriers also run on replayed ties and aborted steps. Each
            // plain CTA must finish its epilogue before the next tile stages codes.
            if (go) {
                for (int t = cta; t < kUsed * 128; t += ncta) {
                    if (a.x_plain) {
                        xp::cuda::plain_up_tile(bank, a.x_home, a.picks, a.codes, a.x_hid, nullptr, nullptr, t / 128, t % 128, smraw);
                        __syncthreads();
                    } else {
                        xp::cuda::up_tile(bank, a.x_home, a.picks, a.codes, a.x_hid, a.x_half, nullptr, t / 128, t % 128, smraw);
                    }
                }
            }
            grid_barrier(a);
            if (go && a.x_plain) {
                constexpr int tiles = xp::cuda::kIn / xp::cuda::kPlainDownRows;
                for (int t = cta; t < kUsed * tiles; t += ncta) {
                    xp::cuda::plain_down_tile(bank, a.x_home, a.picks, a.x_hid, a.x_out, t / tiles, t % tiles, smraw);
                    __syncthreads();
                }
            } else if (go) {
                for (int t = cta; t < kUsed * 96; t += ncta)
                    xp::cuda::down_tile(bank, a.x_home, a.picks, a.x_hid, a.x_out, t / 96, t % 96, smraw);
            }
            grid_barrier(a);
            if (cta == 0 && threadIdx.x == 0) {   // card 0 reads none of its slots after this in the token's block
                __threadfence_system();
                a.x_done[a.r_this] = gen;
                __threadfence_system();
            }
        }
        // Only CTAs that own a slice of the 768-element sum poll the
        // mapped packets. The rest still participate in every grid barrier.
        const bool combine = !a.x_plain || cta * blockDim.x < kLat;
        if (threadIdx.x == 0 && !combine) go = 0;
        unsigned long long packet_start = 0;
        if (threadIdx.x == 0 && combine) {
            packet_start = now_ns();
            const auto t0 = packet_start;
            unsigned ns = 32;
            int good = 0;
            for (;;) {
                if (rp->stamp == gen) { good = 1; break; }
                if (failed(a)) break;   // an earlier wait of this token failed: no result will come
                if (*(const volatile int32_t*) &a.in->abort) { fail(a, 2); break; }
                if ((long long) (now_ns() - t0) > a.timeout_ns) { fail(a, 1); break; }
                __nanosleep(ns);
                if (ns < 1024) ns *= 2;
            }
            __threadfence_system();
            if (good && *(const volatile int32_t*) &rp->error) { fail(a, 4); good = 0; }
            go = good;
        }
        // Only fetch from the mapped packet once the generation and error
        // checks pass. Read adjacent sources and weights together per warp.
        __syncthreads();
        if (go && threadIdx.x < kUsed) {
            srcsh[threadIdx.x] = __ldcv(&rp->src[threadIdx.x]);
            wsh[threadIdx.x] = __ldcv(&rp->weights[threadIdx.x]);
        }
        __syncthreads();
        if (threadIdx.x == 0 && go) {
            const auto t0 = packet_start;
            unsigned ns;
            int good = 1;
            // the sources of the ten ranks: a card 0 rank needs this kernel's own results (never on a flagged
            // route), a card 1 rank its packet of this generation (a bounded wait)
            bool need1 = false;
            for (int k = 0; good && k < kUsed; ++k) {
                const int sk = srcsh[k];
                if (sk < 0 || sk > 2 || (sk == 1 && (!a.x_on || *(const volatile int32_t*) a.tie)) || (sk == 2 && !a.c1)) {
                    fail(a, 5);
                    good = 0;
                }
                need1 |= sk == 2;
            }
            if (good && need1) {
                const Card1Packet* c1 = a.c1 + a.r_this;
                ns = 32;
                for (;;) {
                    if (c1->stamp == gen) break;
                    if (failed(a)) { good = 0; break; }
                    if (*(const volatile int32_t*) &a.in->abort) { fail(a, 2); good = 0; break; }
                    if ((long long) (now_ns() - t0) > a.timeout_ns) { fail(a, 1); good = 0; break; }
                    __nanosleep(ns);
                    if (ns < 1024) ns *= 2;
                }
                __threadfence_system();
            }
            go = good && !failed(a);
        }
        __syncthreads();
        // J: rank 0's weighted result, then the nine others in rank order (k_combine's order; all host results). The
        // packet is read only after its stamp matched and its error is clear; a failed CTA writes nothing.
        if (go) {
            for (int i = cta * blockDim.x + threadIdx.x; i < kLat; i += ncta * blockDim.x) {
                float v[kUsed];
#pragma unroll
                for (int k = 0; k < kUsed; ++k)
                    v[k] = srcsh[k] == 1   ? __ldcg(a.x_out + k * kLat + i)
                         : srcsh[k] == 2 ? __ldcv(&a.c1[a.r_this].out[k * kLat + i])
                                         : __ldcv(&rp->out[k * kLat + i]);
                a.moe_sum[i] = xp::cuda::combine_vals(v, wsh);
            }
        }
        // Idle CTAs can arrive before packet polling starts. Let a missing
        // packet trip its own timeout before considering the barrier broken.
        grid_barrier(a, a.x_plain ? 1000000000LL : 0);
        if (threadIdx.x == 0) go = !failed(a);
        __syncthreads();
        // the routed tail: norm of the sum, latent up, + d, the FFN stream write
        if (go) {
            ProArgs pa;
            pa.x = a.moe_sum;
            pa.xs = kLat;
            pa.norm_w = a.routed_norm;
            pa.eps = 1e-5f;
            pa.st = st;
            prologue<kProNorm>(pa, 1, kLat, xsm, tmp, red, cta);
            Segs g;
            g.n = 1;
            g.s[0] = Seg{a.latent_up, nullptr, kW, kW};
            g.total = kW;
            EpiArgs ea;
            ea.add = a.d;
            ea.adds = kW;
            ea.s_in = a.s_mid;
            ea.mix = a.ffn_mix;
            ea.write_w = a.ffn_write;
            ea.s_out = a.s_out;
            prod_tiles<1, U, kForm16, kEpiWrite>(g, kLat, xsm, ea, cta, ncta);
        }
        if (a.r_next < 0 && !a.x_att) return;   // uniform over the grid (arguments only)
        grid_barrier(a);
    }
    // after a failed wait or barrier nothing more is computed or published (every barrier was still passed)
    if (threadIdx.x == 0) go = !failed(a);
    __syncthreads();
    if (!go) return;
    // the next attention block's normalised read (one CTA; the control's read_norm stores it from its block 0)
    if (a.x_att && cta == ncta - 1) {
        ProArgs pa;
        pa.streams = a.e_streams;
        pa.read_w = a.att_read;
        pa.norm_w = a.att_norm;
        pa.eps = 1e-5f;
        pa.dbg_x = a.x_att;
        pa.st = st;
        prologue<kProStream>(pa, 1, kW, xsm, tmp, red, 0);
    }
    if (a.r_next < 0) return;
    // E: the next routed block's input x_moe (F32 for the router, BF16 for the latent down product)
    {
        ProArgs pa;
        pa.streams = a.e_streams;
        pa.read_w = a.moe_read;
        pa.norm_w = a.pre_exp_norm;
        pa.eps = 1e-5f;
        pa.dbg_x = a.x_moe;
        pa.st = st;
        prologue<kProStream>(pa, 1, kW, xsm, tmp, red, cta, xf);
    }
    Segs g;
    g.n = 1;
    g.s[0] = Seg{a.latent_down, a.latent, kLat, kLat};
    g.total = kLat;
    for (int tile = cta; tile < kRouterTiles + kLatTiles; tile += ncta) {
        if (tile < kRouterTiles) xp::cuda::router_expert(a.router_w, a.router_b, xf, tile * 8 + warp, lane, nullptr, a.probs, a.sel);
        else prod_tiles<1, U, kForm16, kEpiStore>(g, kW, xsm, EpiArgs{}, tile - kRouterTiles, 1 << 24);
    }
    // P: the last CTA selects, codes the latent and publishes the route
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) {
        last = atomicAdd(a.done, 1u) == unsigned(ncta) - 1;
        if (last) *a.done = 0u;
    }
    __syncthreads();
    if (!last) return;
    __threadfence();
    if (failed(a)) return;   // the host sees the status; no route of this generation is published
    xp::cuda::router_select_row(0, a.probs, a.sel, a.picks, a.weights, a.tie);
    for (int b = warp; b < kCodeBytes / 34; b += blockDim.x / 32)
        xp::cuda::code_block_warp(__ldcg(a.latent + b * 32 + lane), a.codes + b * 34, lane);
    __syncthreads();
    RoutePacket* rp = a.route + a.r_next;
    const int tie = *(volatile int32_t*) a.tie;
    for (int i = threadIdx.x; i < kCodeBytes / 2; i += blockDim.x)   // 16-bit words (the codes' scale words are)
        reinterpret_cast<volatile uint16_t*>(rp->codes)[i] = reinterpret_cast<const volatile uint16_t*>(a.codes)[i];
    if (threadIdx.x < kUsed) {
        ((volatile int32_t*) rp->picks)[threadIdx.x] = ((volatile int32_t*) a.picks)[threadIdx.x];
        ((volatile float*) rp->weights)[threadIdx.x] = ((volatile float*) a.weights)[threadIdx.x];
    }
    if (tie)
        for (int i = threadIdx.x; i < kExp; i += blockDim.x) {
            ((volatile float*) rp->probs)[i] = __ldcg(a.probs + i);
            ((volatile float*) rp->sel)[i] = __ldcg(a.sel + i);
        }
    if (threadIdx.x == 0) *(volatile int32_t*) &rp->tie = tie;
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0) {
        rp->stamp = gen;
        __threadfence_system();
    }
}

template <int U>
const void* route_fn() { return reinterpret_cast<const void*>(&k_route<U>); }

}  // namespace

void embed_live(const HostIn* in, float* streams, Desc* desc, void* stream) {
    k_embed_live<<<12, 256, 0, st(stream)>>>(in, streams, desc);
    check(cudaGetLastError(), "live embedding launch");
}

const void* route_kernel(int unroll) { return unroll == 2 ? route_fn<2>() : unroll == 8 ? route_fn<8>() : route_fn<4>(); }

int route_grid(int unroll, int want) {
    int dev = 0, sms = 0, per = 0, coop = 0;
    check(cudaGetDevice(&dev), "cudaGetDevice");
    check(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev), "SM count");
    check(cudaDeviceGetAttribute(&coop, cudaDevAttrCooperativeLaunch, dev), "cooperative attribute");
    if (!coop) throw std::runtime_error("the card has no cooperative launch (the fused schedule needs it)");
    check(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per, route_kernel(unroll), 256, 0), "occupancy");
    const int most = per * sms;
    if (most < 1) throw std::runtime_error("the route kernel does not fit a multiprocessor");
    return want < most ? want : most;
}

bool route(const RouteArgs& a, int unroll, int grid, void* stream, const char** err) {
    if (unroll != 2 && unroll != 4 && unroll != 8) {
        if (err) *err = "route: unroll must be 2, 4 or 8";
        return false;
    }
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3(unsigned(grid));
    cfg.blockDim = dim3(256);
    cfg.stream = st(stream);
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeCooperative;
    attr[0].val.cooperative = 1;
    cfg.attrs = attr;
    cfg.numAttrs = 1;
    RouteArgs copy = a;
    void* args[] = {&copy};
    const cudaError_t e = cudaLaunchKernelExC(&cfg, route_kernel(unroll), args);
    if (e != cudaSuccess) {
        if (err) *err = cudaGetErrorString(e);
        return false;
    }
    return true;
}

}  // namespace strata::nano::join::dev
