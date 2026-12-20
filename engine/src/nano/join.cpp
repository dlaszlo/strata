// The joined Nano token (join.hpp): the unfused control path and the fused schedule (one graph per token). Host
// scheduler and coordinator; the kernels are the trunk's (trunk_card.cu), the attention mixer's (attn.cu) and
// join_dev.cu's.
#include "join.hpp"
#include "card_filter.hpp"

#include "attn.hpp"
#include "experts.hpp"
#include "experts_cpu.hpp"
#include "join_dev.hpp"
#include "join_parts.hpp"
#include "memory.hpp"
#include "router.hpp"
#include "trunk_card.hpp"

#include <cuda_runtime_api.h>
#include <fcntl.h>
#include <immintrin.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <tuple>
#include <array>
#include <atomic>
#include <thread>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstring>
#include <future>
#include <list>
#include <memory>
#include <stdexcept>
#include <unordered_map>
#include <vector>

namespace strata::nano::join {
namespace {

constexpr int kW = Dims::width;
static_assert(kW == vision::width);
constexpr int kS = 3 * kW;   // floats of one row's three streams
constexpr uint32_t kCkptMagic = 0x4e4a434bu;   // "NJCK"
constexpr uint32_t kCkptVersion = 1;
constexpr uint64_t kRecBytes = (16896ull * 3 + 24ull * 64 * 128) * 4;   // one recurrent block's state

// Memory the engine never touches (memory.hpp Guard::quantity): MemAvailable minus the model's resident mapped pages
// (the GGUF is mapped; its header and stream constants are read through the mapping). The mapped count is a mincore
// walk. During prompt reuse, start the next walk a second early to keep
// the full model scan off the token path. At five seconds we still wait
// for a fresh count. Every call reads current system memory.
class Untouched {
public:
    Untouched(const Model& m, bool background) : m_(m), background_(background) {}
    int64_t now() {
        using namespace std::chrono;
        const auto t = steady_clock::now();
        if (next_.valid() && (t - at_ >= seconds(5) || next_.wait_for(seconds(0)) == std::future_status::ready)) {
            mapped_ = next_.get();
            at_ = started_;
        }
        // A completed background scan may itself be stale after user input.
        if (!have_ || t - at_ >= seconds(5)) {
            mapped_ = scan(m_);
            at_ = t;
            have_ = true;
        } else if (background_ && !next_.valid() && t - at_ >= seconds(4)) {
            started_ = t;
            next_ = std::async(std::launch::async | std::launch::deferred, &Untouched::scan, std::cref(m_));
        }
        return Guard::quantity(read_meminfo(), mapped_);
    }

private:
    static uint64_t scan(const Model& m) {
        uint64_t bytes = 0;
        for (const Tensor& tt : m.tensors()) bytes += resident_bytes(m.data(tt), tt.bytes);
        return bytes;
    }
    const Model& m_;
    bool background_;
    uint64_t mapped_ = 0;
    bool have_ = false;
    std::chrono::steady_clock::time_point at_{}, started_{};
    std::future<uint64_t> next_;  // joins before the model can be released
};

// Host copies of expert matrices (up then down, row-major, as in the file), read with pread on demand and kept
// least-recently-used within a byte budget. The page cache of the reads is dropped (POSIX_FADV_DONTNEED), and no
// weight page is mapped. Growth stops while the untouched memory (Untouched) would fall below the 12 GiB admission
// line, and a read that would cross the owner's 8 GiB floor is an error.
// The cache cannot hold every expert one call needs at once (its budget, or the admission line, is smaller).
struct CacheFull : std::runtime_error {
    CacheFull() : std::runtime_error("expert cache: nothing to evict") {}
};

class ExpertCache {
public:
    ExpertCache(const Model& m, uint64_t budget, bool background) : m_(m), mem_(m, background), budget_(budget), parallel_(background) {
        fd_ = ::open(m.file().path().c_str(), O_RDONLY | O_CLOEXEC);
        if (fd_ < 0) throw std::runtime_error("cannot open " + m.file().path() + " for expert reads");
        if (budget_ < uint64_t(xp::kUsed) * xp::kExpertBytes) throw std::runtime_error("expert cache below ten experts");
    }
    ~ExpertCache() { if (fd_ >= 0) ::close(fd_); }

    // Makes the picked experts of routed block r (ordinal) resident and points the tier at them. A miss is read into
    // a new buffer that joins the cache only when both matrices were read whole: a failed (short) read leaves the
    // cache as it was, with no partly read expert, and the tier pointers this call set before it are cleared again
    // (the caller's forget_tier does not run after an error; nothing may keep pointing at an entry evicted later).
    void need(int r, const int32_t* picks, int n, xp::HostTier& tier) {
        const int b = m_.routed_blocks().at(size_t(r));
        const Block& blk = m_.blocks()[size_t(b)];
        int k = 0;
        try {
            need_from(r, picks, n, tier, blk, k);
        } catch (...) {
            forget_tier(r, picks, k, tier);
            throw;
        }
    }
    void need_from(int r, const int32_t* picks, int n, xp::HostTier& tier, const Block& blk, int& k) {
        for (; k < n; ++k) {
            const int e = picks[k];
            if (e < 0 || e >= xp::kExperts) throw std::out_of_range("expert pick outside 0..511");
            const uint32_t key = uint32_t(r) * xp::kExperts + uint32_t(e);
            auto it = map_.find(key);
            if (it != map_.end()) {
                ++hits_;
                lru_.splice(lru_.begin(), lru_, it->second.pos);
            } else {
                ++misses_;
                Entry en;
                en.buf = make_room(r, picks, n);
                if (!en.buf) en.buf.reset(new uint8_t[xp::kExpertBytes]);
                read_pair(blk, e, en.buf.get());
                lru_.push_front(key);
                en.pos = lru_.begin();
                try {
                    it = map_.emplace(key, std::move(en)).first;
                } catch (...) {
                    lru_.pop_front();
                    throw;
                }
                bytes_ += xp::kExpertBytes;
            }
            tier.up[tier.at(r, e)] = it->second.buf.get();
            tier.down_rm[tier.at(r, e)] = it->second.buf.get() + xp::kMatrixBytes;
        }
    }
    void forget_tier(int r, const int32_t* picks, int n, xp::HostTier& tier) {
        for (int k = 0; k < n; ++k) {
            tier.up[tier.at(r, picks[k])] = nullptr;
            tier.down_rm[tier.at(r, picks[k])] = nullptr;
        }
    }
    int64_t untouched() { return mem_.now(); }
    int slots() const { return int(budget_ / xp::kExpertBytes); }   // experts the cache can hold at once (now)
    // step 7: the host copy of an expert if the cache holds it (no use counted), and a read of one from the file into
    // dst (3,342,336 bytes: up, then down; counted apart from the misses' reads)
    const uint8_t* peek(int r, int e) const {
        auto it = map_.find(uint32_t(r) * xp::kExperts + uint32_t(e));
        return it == map_.end() ? nullptr : it->second.buf.get();
    }
    // Prompt order is a scan, not a measure of decode recency. Never evict or
    // refresh existing entries for that scan. Prefer these copies as victims.
    uint64_t prompt_host = 0, prompt_device = 0, prompt_disk = 0, prompt_seeded = 0;
    size_t seed_count(size_t n) {
        if (bytes_ >= budget_) return 0;
        const size_t slots = (budget_ - bytes_) / xp::kExpertBytes;
        if (!slots) return 0;
        const int64_t room = mem_.now() - int64_t(12 * kGiB);
        return room <= 0 ? 0 : std::min({n, slots, size_t(room) / xp::kExpertBytes});
    }
    void seed(int r, int e, std::unique_ptr<uint8_t[]> buf) {
        if (!buf || bytes_ + xp::kExpertBytes > budget_ || peek(r, e) || mem_.now() < int64_t(12 * kGiB)) return;
        Entry en;
        en.buf = std::move(buf);
        const uint32_t key = uint32_t(r) * xp::kExperts + uint32_t(e);
        en.pos = lru_.insert(lru_.end(), key);
        try {
            map_.emplace(key, std::move(en));
        } catch (...) {
            lru_.pop_back();
            throw;
        }
        bytes_ += xp::kExpertBytes;
        ++prompt_seeded;
    }
    void read_expert(int r, int e, uint8_t* dst) {
        if (mem_.now() < int64_t(8 * kGiB)) throw std::runtime_error("expert read: below the owner's 8 GiB memory floor");
        const Block& blk = m_.blocks()[size_t(m_.routed_blocks().at(size_t(r)))];
        const uint64_t before = read_;
        read_pair(blk, e, dst);
        read_ = before;
    }
    // T11 (Session::inject kShortRead; tests only): the next expert matrix read comes back short
    void arm_short_read(bool on) {
        short_ = on;
        short_hit_ = false;
    }
    bool short_read_hit() const { return short_hit_; }
    uint64_t hits() const { return hits_; }
    uint64_t misses() const { return misses_; }
    uint64_t bytes_read() const { return read_; }
    uint64_t bytes() const { return bytes_; }

private:
    struct Entry {
        std::unique_ptr<uint8_t[]> buf;
        std::list<uint32_t>::iterator pos;
    };
    void read_pair(const Block& blk, int e, uint8_t* dst) {
        const auto up = Model::expert_offset(*blk.up_exps, e);
        const auto down = Model::expert_offset(*blk.down_exps, e);
        // Keep fault injection and counters on the coordinator. The future
        // joins before the caller can recycle dst, including on an exception.
        if (parallel_ && !short_) {
            auto other = std::async(std::launch::async | std::launch::deferred,
                                    [this, down, dst] { read_matrix(down, dst + xp::kMatrixBytes); });
            read_matrix(up, dst);
            other.get();
        } else {
            read_matrix(up, dst);
            read_matrix(down, dst + xp::kMatrixBytes);
        }
        read_ += xp::kExpertBytes;
    }
    void read_matrix(uint64_t off, uint8_t* dst) {
        if (short_) {   // T11: half the bytes arrive, then the read stops (the loop below's error)
            short_ = false;
            short_hit_ = true;
            m_.file().pread_at(off, dst, xp::kMatrixBytes / 2);
            throw std::runtime_error("short read of an expert matrix (injected)");
        }
        if (!m_.file().pread_at(off, dst, xp::kMatrixBytes)) {
            // the mapping's own descriptor failed: read through ours
            for (size_t got = 0; got < xp::kMatrixBytes;) {
                const ssize_t k = ::pread(fd_, dst + got, xp::kMatrixBytes - got, off_t(off + got));
                if (k <= 0) throw std::runtime_error("short read of an expert matrix");
                got += size_t(k);
            }
        }
        ::posix_fadvise(fd_, off_t(off), off_t(xp::kMatrixBytes), POSIX_FADV_DONTNEED);
    }
    bool current(uint32_t key, int r, const int32_t* picks, int n) const {
        for (int k = 0; k < n; ++k)
            if (key == uint32_t(r) * xp::kExperts + uint32_t(picks[k])) return true;
        return false;
    }
    std::unique_ptr<uint8_t[]> evict_one(int r, const int32_t* picks, int n) {
        for (auto it = lru_.end(); it != lru_.begin();) {
            --it;
            if (current(*it, r, picks, n)) continue;
            auto buffer = std::move(map_.at(*it).buf);
            map_.erase(*it);
            lru_.erase(it);
            bytes_ -= xp::kExpertBytes;
            return buffer;
        }
        throw CacheFull();
    }
    std::unique_ptr<uint8_t[]> make_room(int r, const int32_t* picks, int n) {
        // Reuse the victim's already faulted pages only after detaching it
        // from the LRU. A failed read cannot publish a partially filled slot.
        std::unique_ptr<uint8_t[]> spare;
        while (bytes_ + xp::kExpertBytes > budget_) spare = evict_one(r, picks, n);
        const int64_t need = int64_t(xp::kExpertBytes);
        if (mem_.now() < int64_t(12 * kGiB) + need && map_.size() > size_t(xp::kUsed)) {
            budget_ = bytes_;   // stop growing: the admission line
            spare = evict_one(r, picks, n);
        }
        if (mem_.now() < int64_t(8 * kGiB) + need)
            throw std::runtime_error("expert cache: a read would cross the owner's 8 GiB memory floor");
        return spare;
    }

    const Model& m_;
    Untouched mem_;
    uint64_t budget_;
    bool parallel_;
    int fd_ = -1;
    std::unordered_map<uint32_t, Entry> map_;
    std::list<uint32_t> lru_;
    uint64_t bytes_ = 0, hits_ = 0, misses_ = 0, read_ = 0;
    bool short_ = false, short_hit_ = false;
};

// The host experts' options for an arithmetic (Options::arith).
xp::cpu::Options expert_options(int arith) {
    if (arith == kPlain || arith == kPlainCard) {
        auto opt = xp::cpu::Options::plain_avx2();
        opt.fast_plain = arith == kPlainCard && xp::cpu::kHaveVnni;
        return opt;
    }
    if (arith != kBlockSum) throw std::invalid_argument("join: invalid expert arithmetic");
    xp::cpu::Options o;                 // block-sum (plan item 3): AVX-VNNI where the CPU has it, tanh only above zero
    o.down = xp::cpu::Down::RmSkip;     // the host keeps the file's row-major down matrices (column-major copies wait
    return o;                           // for owner decision 2); every block-sum form gives the same bytes
}

// A flagged route on the fused schedule: card 0 skipped its experts, so the host computes card 0's pairs too.
void card0_to_host(xp::Work& w) {
    for (int m = 0; m < 2; ++m) {
        auto& from = m == 0 ? w.up[int(xp::Exec::Card0)] : w.down[int(xp::Exec::Card0)];
        auto& to = m == 0 ? w.up[int(xp::Exec::Host)] : w.down[int(xp::Exec::Host)];
        to.insert(to.end(), from.begin(), from.end());
        from.clear();
    }
}

// the experts whose host copy a block's host work reads (up or down on the host), each once
std::vector<int32_t> host_needs(const xp::Work& w) {
    std::vector<int32_t> v;
    for (const auto* l : {&w.up[int(xp::Exec::Host)], &w.down[int(xp::Exec::Host)]})
        for (const auto& it : *l)
            if (std::find(v.begin(), v.end(), int32_t(it.expert)) == v.end()) v.push_back(int32_t(it.expert));
    return v;
}

}  // namespace

struct Session::Impl {
    const Model& m;
    Options opt;
    TrunkCard card;
    std::array<DevBlock, Dims::blocks> blocks;
    std::array<int, Dims::blocks> rec_of{}, att_of{}, routed_of{};   // physical block -> compact index or -1
    std::vector<RecState> rec;
    std::vector<attn::DevWeights> aw;
    std::vector<attn::DevHistory> hist;
    attn::DevScratch scratch;
    void* scratch_base = nullptr;
    attn::Options aopt;
    std::vector<const float*> router_w, router_b;
    std::vector<void*> own;   // allocations of this class (weights besides the trunk's DevBlocks, buffers)
    const uint16_t* w_out = nullptr;
    const float *head_read = nullptr, *out_norm = nullptr;
    // buffers (one row)
    float *s_a = nullptr, *s_b = nullptr, *s_mid = nullptr, *proj = nullptr, *y = nullptr, *x_att = nullptr,
          *att_y = nullptr, *x_moe = nullptr, *latent = nullptr, *d = nullptr, *moe_sum = nullptr, *r_host = nullptr,
          *probs = nullptr, *sel = nullptr, *rw = nullptr, *logits = nullptr;
    uint16_t *emb = nullptr, *home = nullptr;
    uint8_t* codes = nullptr;
    int32_t *picks = nullptr, *tie = nullptr;
    unsigned* done = nullptr;
    // host side of the experts
    ExpertCache cache;
    xp::cpu::CpuExperts cpu;
    xp::cpu::Options xopt;
    xp::Placement placement;            // all host (the placement without pools)
    xp::HostTier tier;
    // step 7
    std::unique_ptr<Pools> pools;       // card slots, profile, promotion, lending
    float* r_c1 = nullptr;              // card 1's results of a block on card 0 (control schedule)
    std::vector<float> out_all;         // 28 x 10 x 768: every rank's result (probes)
    std::vector<std::array<int32_t, xp::kUsed>> src_r;
    std::vector<float> out1_h;
    std::vector<xp::BlockQ8> half_h;
    const xp::Placement& pl() const { return pools ? pools->placement() : placement; }
    bool x_on() const { return pools && (pools->options().slots0 > 0 || pools->options().lend); }
    void x_control(int r, const int32_t* pk, float* all, int32_t* src);
    // the output step split over both cards (plan item 8): card 1 (pools.device1) computes the last out1 rows of the
    // output matrix from card 0's normalised input
    int out1 = 0;
    std::unique_ptr<TrunkCard> card1;
    uint16_t* w_out1 = nullptr;         // card 1: the last out1 rows of the output matrix
    float *x0 = nullptr, *x1 = nullptr, *lg1 = nullptr;   // card 0: the input; card 1: the input, its logits
    cudaStream_t stream1 = nullptr;     // card 1's output stream
    dev::XPacket* xpkt = nullptr;       // mapped (fused): the input, stamped
    std::vector<float> x_h;
    int first_rows() const { return Dims::vocab - out1; }
    void out1_launch(const float* x_host, float* logits_tail);   // card 1's rows into logits_tail (pinned host)
    void out1_wait();
    std::vector<float> out_h, probs_h, sel_h;
    std::vector<xp::BlockQ8> codes_h;
    int pos = 0;
    int first_image = -1;
    unsigned long long launches = 0;
    uint64_t ties = 0;

    // ---------------------------------------------------------------------------------------- fused schedule
    int schedule = kControl;
    cudaStream_t stream = nullptr;   // blocking: ordered after every legacy-stream upload (reset, load, restore)
    std::vector<void*> pinned;       // cudaHostAlloc'ed (mapped) host memory of this session
    dev::HostIn *in_h = nullptr, *in_d = nullptr;
    dev::RoutePacket *route_h = nullptr, *route_d = nullptr;
    dev::ResultPacket *res_h = nullptr, *res_d = nullptr;
    dev::Status *status_h = nullptr, *status_d = nullptr;
    float* logits_h = nullptr;       // pinned (not mapped): the graph's copy node writes it
    dev::Desc* desc = nullptr;
    unsigned *bar = nullptr, *rdone = nullptr;
    float *rprobs = nullptr, *rsel = nullptr, *rweights = nullptr;
    int32_t *rpicks = nullptr, *rtie = nullptr;
    uint8_t* rcodes = nullptr;
    std::vector<float*> S;           // 41 stream buffers: S[b] is block b's input, S[b + 1] its output
    std::vector<float*> xm_r, lat_r, ms_r;   // per routed ordinal: x_moe, latent, the experts' sum
    std::vector<float*> xatt_a;      // per attention block: its normalised read
    std::vector<attn::DevScratch> scr_a;     // per attention block: its own scratch (kqv_out stays readable)
    struct Graph {
        cudaGraph_t g = nullptr;
        cudaGraphExec_t x = nullptr;
        std::vector<cudaGraphNode_t> index_nodes;
        std::vector<cudaKernelNodeParams> index_params;
        unsigned index_grid = 0;
        Session::StepInfo info;
    };
    Graph graphs[2][2];              // [indexed][with logits]
    uint32_t gen = 0;
    int route_ctas = 0;
    bool broken = false;
    std::vector<std::array<int32_t, xp::kUsed>> picks_r;
    std::vector<std::array<float, xp::kUsed>> weights_r;
    std::vector<int> tie_r;
    std::vector<float> out_r;        // 28 x 10 x 768
    Session::StepInfo info;          // of the last step
    int fault = 0, fault_r = -1, fault_ms = 0;

    void destroy_graphs() {
        for (auto& f : graphs)
            for (Graph& g : f) {
                if (g.x) cudaGraphExecDestroy(g.x);
                if (g.g) cudaGraphDestroy(g.g);
                g = Graph{};
            }
    }

    Impl(const Model& model, const Options& o)
        : m(model), opt(o), card(o.device, o.trunk, 1), cache(model, o.expert_cache_bytes, o.reuse_experts),
          cpu(o.expert_workers, true), xopt(expert_options(o.arith)),
          placement(xp::Placement::all_host(int(model.routed_blocks().size()))),
          tier(int(model.routed_blocks().size())), out_h(size_t(xp::kUsed) * xp::kIn),
          probs_h(xp::kExperts), sel_h(xp::kExperts), codes_h(xp::kInBlocks) {
        own.reserve(512);   // push_back after an allocation never throws (about 330 with the fused buffers)
        rec.reserve(Dims::blocks);
        aw.reserve(Dims::blocks);
        hist.reserve(Dims::blocks);
        router_w.reserve(Dims::blocks);
        router_b.reserve(Dims::blocks);
        model_id = identity_of(model);
        arith_id = arithmetic_of(o);
    }
    // Everything this session took on the card, also after a constructor that failed half way.
    ~Impl() {
        try { card.sync(); } catch (...) {}
        if (card1) {
            if (stream1) { cudaSetDevice(card1->device()); cudaStreamSynchronize(stream1); cudaStreamDestroy(stream1); }
            for (void* p : {static_cast<void*>(w_out1), static_cast<void*>(x1), static_cast<void*>(lg1)}) card1->free(p);
            cudaSetDevice(opt.device);
        }
        destroy_graphs();
        if (stream) cudaStreamDestroy(stream);
        for (void* p : pinned) cudaFreeHost(p);
        for (auto& b : blocks) card.release(b);
        for (auto& r : rec) card.release(r);
        for (void* p : own) card.free(p);
    }
    Impl(const Impl&) = delete;
    Impl& operator=(const Impl&) = delete;
    void fused_init(const Options& o);
    // after a failed step: the route kernel's barrier and ticket words back to zero (reset, load and restore call
    // it first; each marks the session usable only when its own copies have all succeeded)
    void clear_sync_words() {
        broken = true;
        if (stream) cuda_ok_(cudaStreamSynchronize(stream), "stream");
        if (pools) pools->card1_wait();   // before reusing a dispatch packet after an exception
        if (bar) cuda_ok_(cudaMemset(bar, 0, 2 * sizeof(unsigned)), "cudaMemset");
        if (rdone) cuda_ok_(cudaMemset(rdone, 0, sizeof(unsigned)), "cudaMemset");
        card.sync();
    }
    int fault_hit = 0;   // the injected fault was reached in the last step
    bool fused_ready = false, fused_failed = false;
    static void cuda_ok_(cudaError_t e, const char* what) {
        if (e != cudaSuccess) throw std::runtime_error(std::string("join: ") + what + ": " + cudaGetErrorString(e));
    }
    void capture(Graph& G, bool indexed, bool with_logits, int p);
    void count_and_instantiate(Graph& G, bool indexed, int p);
    void step_fused(int token, float* logits, const Probe& probe, sampling::CardFilter* filter, const vision::Row* image);
    void coordinate(int nr, bool logits);
    // T11 (inject kStale, tests only): the previous generation's packets of routed block r, poisoned, visible while
    // the card and the host wait for this one's. The route (before the launch): its picks, weights, codes and tie
    // poisoned under the previous stamp, until the card publishes the real one. The result (by the coordinator, before
    // the real result): poisoned output, weights, sources and an error flag under the previous stamp, and the same for
    // card 1's packet of the block, then `fault_ms` of waiting before the real result goes out. Nothing may read them.
    void stale_route(int r) {
        dev::RoutePacket& rp = route_h[r];
        std::memset(rp.picks, 0x7f, sizeof rp.picks);
        std::memset(rp.weights, 0xff, sizeof rp.weights);
        std::memset(rp.codes, 0xff, sizeof rp.codes);
        std::memset(rp.probs, 0xff, sizeof rp.probs);
        std::memset(rp.sel, 0xff, sizeof rp.sel);
        rp.tie = 1;
        std::atomic_thread_fence(std::memory_order_release);
        rp.stamp = gen - 1;
        std::atomic_thread_fence(std::memory_order_seq_cst);
    }
    void stale_packets(int r, dev::ResultPacket& out) {
        std::memset(out.picks, 0x7f, sizeof out.picks);
        std::memset(out.weights, 0xff, sizeof out.weights);
        std::memset(out.src, 0x7f, sizeof out.src);
        std::memset(out.out, 0xff, sizeof out.out);
        out.error = 1;
        if (pools && pools->card1()) {   // card 1 has not been dispatched for this block yet
            auto& c = const_cast<dev::Card1Packet&>(*pools->c1_host(r));   // mapped, its host address
            std::memset(c.out, 0xff, sizeof c.out);
            std::atomic_thread_fence(std::memory_order_release);
            c.stamp = gen - 1;
        }
        std::atomic_thread_fence(std::memory_order_release);
        out.stamp = gen - 1;
        std::atomic_thread_fence(std::memory_order_seq_cst);
        std::this_thread::sleep_for(std::chrono::milliseconds(fault_ms));
    }

    // what a checkpoint is valid for: the model file's tensor table, and every option that could change arithmetic
    // the file (device, inode, size, modification time), 16 samples of 64 KiB of its content, and its tensor table
    static uint64_t identity_of(const Model& model) {
        uint64_t h = 0x6a6f696e;
        auto mixs = [&](const void* p, size_t n) { h = fnv(h, p, n); };
        struct stat st{};
        if (::stat(model.file().path().c_str(), &st) != 0) throw std::runtime_error("cannot stat the model file");
        const uint64_t f[5] = {uint64_t(st.st_dev), uint64_t(st.st_ino), uint64_t(st.st_size),
                               uint64_t(st.st_mtim.tv_sec), uint64_t(st.st_mtim.tv_nsec)};
        mixs(f, sizeof f);
        std::vector<uint8_t> sample(64 << 10);
        for (int k = 0; k < 16; ++k) {
            const uint64_t off = (uint64_t(st.st_size) - sample.size()) / 15 * uint64_t(k);
            if (!model.file().pread_at(off, sample.data(), sample.size())) throw std::runtime_error("cannot sample the model file");
            mixs(sample.data(), sample.size());
        }
        for (const Tensor& t : model.tensors()) {
            mixs(t.name.data(), t.name.size());
            mixs(&t.type, sizeof t.type);
            mixs(&t.offset, sizeof t.offset);
            mixs(&t.bytes, sizeof t.bytes);
        }
        return h;
    }
    static uint64_t arithmetic_of(const Options& o) {
        // (the schedule is not part of it: both give the same bytes, which T2 checks, and the executable is bound)
        const std::string a = std::string(o.arith == kPlain ? "join-control-1 plain_avx2 all_host" :
                                          o.arith == kPlainCard ? "join-control-1 plain_avx2 full_slots" :
                                                                  "join-control-1 blocksum") +
                              " lower_index_ties=0 form=" + std::to_string(o.trunk.form) +
                              " unroll=" + std::to_string(o.trunk.unroll) + " zero_skip=" + std::to_string(o.trunk.zero_skip) +
                              " force_seq_norm=" + std::to_string(o.trunk.force_seq_norm) +
                              " threads=" + std::to_string(o.trunk.threads) + " down_threads=" + std::to_string(o.trunk.down_threads) +
                              " grid_per_sm=" + std::to_string(o.trunk.grid_per_sm) + " chain_split=" + std::to_string(o.chain_split);
        // the running program's bytes too: a checkpoint is resumed only by the executable that wrote it
        return fnv(fnv(0x61726974, a.data(), a.size()) ^ executable_digest(), "", 0);
    }
    static uint64_t executable_digest() {
        std::FILE* f = std::fopen("/proc/self/exe", "rb");
        if (!f) throw std::runtime_error("cannot read the running executable for the checkpoint identity");
        uint64_t h = 0x65786521;
        std::vector<uint8_t> buf(1 << 20);
        for (size_t n; (n = std::fread(buf.data(), 1, buf.size(), f)) > 0;) h = fnv(h, buf.data(), n);
        const bool bad = std::ferror(f) != 0;
        std::fclose(f);
        if (bad) throw std::runtime_error("cannot read the running executable for the checkpoint identity");
        return h;
    }
    static uint64_t fnv(uint64_t h, const void* p, size_t n) {
        const auto* b = static_cast<const uint8_t*>(p);
        for (size_t i = 0; i < n; ++i) { h ^= b[i]; h *= 0x100000001b3ull; }
        return h;
    }
    uint64_t model_id = 0, arith_id = 0;

    template <typename T>
    T* buf(uint64_t count) {
        void* p = card.alloc(count * sizeof(T));
        own.push_back(p);
        return static_cast<T*>(p);
    }
    template <typename T>
    const T* upload(const Fetch& fetch, const Tensor* t, uint32_t type) {
        if (!t) throw std::runtime_error("join: a tensor the block needs is missing");
        if (t->type != type) throw std::runtime_error("join: " + t->name + " has an unexpected type");
        void* p = card.alloc(t->bytes);
        own.push_back(p);
        card.put(p, fetch(t->name, t->bytes), t->bytes);
        return static_cast<const T*>(p);
    }
};

Session::Session(const Model& m, const Fetch& fetch, const Options& o) : impl_(new Impl(m, o)) {
    Impl& s = *impl_;
    if (o.arith == kPlainCard && (o.l2_preload || o.pools.half0 || o.pools.half1))
        throw std::invalid_argument("join: plain-card requires full slots and no preload");
    if (o.prompt_device1 && (o.arith != kPlainCard || o.pools.slots1 <= 0))
        throw std::invalid_argument("join: prompt card 1 requires plain-card with slots1");
    if (o.reuse_experts && o.arith != kPlainCard)
        throw std::invalid_argument("join: expert reuse needs plain-card");
    if (o.capacity < 1) throw std::runtime_error("join: capacity must be positive");
    const auto& routed = m.routed_blocks();
    s.rec_of.fill(-1);
    s.att_of.fill(-1);
    s.routed_of.fill(-1);
    for (size_t r = 0; r < routed.size(); ++r) s.routed_of[size_t(routed[r])] = int(r);
    for (const Block& blk : m.blocks()) {
        const int b = blk.index;
        s.blocks[size_t(b)] = s.card.upload(m, b, fetch);
        if (blk.mixer == Mixer::Recurrent) {
            s.rec_of[size_t(b)] = int(s.rec.size());
            s.rec.push_back(s.card.new_state());
        } else {
            s.att_of[size_t(b)] = int(s.aw.size());
            attn::DevWeights w;
            w.wq = s.upload<uint16_t>(fetch, blk.attn_q, kBF16);
            w.wk = s.upload<uint16_t>(fetch, blk.attn_k, kBF16);
            w.wv = s.upload<uint16_t>(fetch, blk.attn_v, kBF16);
            w.wik = s.upload<uint16_t>(fetch, blk.idx_attn_k, kBF16);
            w.wiqb = s.upload<uint16_t>(fetch, blk.idx_attn_q_b, kBF16);
            w.wo = s.upload<uint16_t>(fetch, blk.attn_output, kBF16);   // the attention block's one output projection
            w.wproj = s.upload<float>(fetch, blk.idx_proj, kF32);
            w.iqn_w = s.upload<float>(fetch, blk.idx_q_norm, kF32);
            w.iqn_b = s.upload<float>(fetch, blk.idx_q_norm_b, kF32);
            w.ikn_w = s.upload<float>(fetch, blk.idx_k_norm, kF32);
            w.ikn_b = s.upload<float>(fetch, blk.idx_k_norm_b, kF32);
            w.proj_scale = 1.0f / std::sqrt(512.0f);
            w.iq_eps = 1e-6f;
            w.ik_eps = 1e-6f;
            s.aw.push_back(w);
            attn::DevHistory h;
            h.capacity = o.capacity;
            h.k = s.buf<uint16_t>(uint64_t(o.capacity) * Dims::att_head);
            h.v = s.buf<uint16_t>(uint64_t(o.capacity) * Dims::att_head);
            h.ik = s.buf<uint16_t>(uint64_t(o.capacity) * Dims::idx_head);
            s.hist.push_back(h);
        }
        if (blk.ffn == Ffn::Routed) {
            if (blk.router->shape.size() < 2 || blk.router->shape[0] != uint64_t(kW) || blk.router->shape[1] != uint64_t(xp::kExperts))
                throw std::runtime_error("join: unexpected router shape in block " + std::to_string(b));
            s.router_w.push_back(s.upload<float>(fetch, blk.router, kF32));
            s.router_b.push_back(s.upload<float>(fetch, blk.router_bias, kF32));
        }
    }
    if (s.rec.size() != 32 || s.aw.size() != 8 || routed.size() != 28)
        throw std::runtime_error("join: the model's block kinds are not 32 recurrent, 8 attention, 28 routed");
    if (o.pools.device1 >= 0 && o.trunk.out_rows_second > 0) {   // the output step split over both cards
        if (o.pools.device1 == o.device) throw std::runtime_error("join: card 1 must be another device");
        const Tensor& t = m.output();
        if (t.type != kBF16 || t.bytes != uint64_t(Dims::vocab) * kW * 2) throw std::runtime_error("join: output matrix shape");
        s.out1 = o.trunk.out_rows_second;
        const uint8_t* w = fetch(t.name, t.bytes);
        const uint64_t b0 = uint64_t(s.first_rows()) * kW * 2, b1 = uint64_t(s.out1) * kW * 2;
        // card 0 keeps the whole matrix: the prompt and verify passes (steps 8, 9) compute every row of it there
        void* p0 = s.card.alloc(t.bytes);
        s.own.push_back(p0);
        s.card.put(p0, w, t.bytes);
        s.w_out = static_cast<const uint16_t*>(p0);
        s.card1.reset(new TrunkCard(o.pools.device1, o.trunk, 1));
        s.w_out1 = static_cast<uint16_t*>(s.card1->alloc(b1));
        s.card1->put(s.w_out1, w + b0, b1);
        s.x1 = static_cast<float*>(s.card1->alloc(uint64_t(kW) * 4));
        s.lg1 = static_cast<float*>(s.card1->alloc(uint64_t(s.out1) * 4));
        Impl::cuda_ok_(cudaSetDevice(o.pools.device1), "cudaSetDevice");
        Impl::cuda_ok_(cudaStreamCreateWithFlags(&s.stream1, cudaStreamNonBlocking), "card 1 output stream");
        Impl::cuda_ok_(cudaSetDevice(o.device), "cudaSetDevice");
        s.x0 = s.buf<float>(kW);
        s.x_h.assign(size_t(kW), 0.f);
    } else {
        s.w_out = s.upload<uint16_t>(fetch, &m.output(), kBF16);
    }
    s.head_read = s.upload<float>(fetch, &m.hc_head_read(), kF32);
    s.out_norm = s.upload<float>(fetch, &m.output_norm(), kF32);
    // attention scratch (256-byte aligned base)
    const size_t sb = attn::scratch_bytes(1, o.capacity);
    s.scratch_base = s.card.alloc(sb + 256);
    s.own.push_back(s.scratch_base);
    void* base = reinterpret_cast<void*>((reinterpret_cast<uintptr_t>(s.scratch_base) + 255) & ~uintptr_t(255));
    s.scratch = attn::scratch_layout(base, 1, o.capacity);
    attn::scratch_clear(s.scratch, nullptr);
    s.aopt.lower_index_ties = false;
    s.aopt.chain_split = o.chain_split;
    // row buffers
    s.s_a = s.buf<float>(kS);
    s.s_b = s.buf<float>(kS);
    s.s_mid = s.buf<float>(kS);
    s.proj = s.buf<float>(18528);
    s.y = s.buf<float>(Dims::rec_inner);
    s.x_att = s.buf<float>(kW);
    s.att_y = s.buf<float>(kW);
    s.x_moe = s.buf<float>(kW);
    s.latent = s.buf<float>(xp::kIn);
    s.d = s.buf<float>(kW);
    s.moe_sum = s.buf<float>(xp::kIn);
    s.r_host = s.buf<float>(uint64_t(xp::kUsed) * xp::kIn);
    s.probs = s.buf<float>(xp::kExperts);
    s.sel = s.buf<float>(xp::kExperts);
    s.rw = s.buf<float>(xp::kUsed);
    s.logits = s.buf<float>(Dims::vocab);
    s.emb = s.buf<uint16_t>(kW);
    s.home = s.buf<uint16_t>(xp::kExperts);
    s.codes = s.buf<uint8_t>(xp::kInCodeBytes);
    s.picks = s.buf<int32_t>(xp::kUsed);
    s.tie = s.buf<int32_t>(1);
    s.done = s.buf<unsigned>(1);
    const std::vector<uint16_t> home0(xp::kExperts, xp::make_home(xp::Place::Host));   // every expert on the host
    s.card.put(s.home, home0.data(), home0.size() * 2);
    const unsigned zero = 0;
    s.card.put(s.done, &zero, sizeof zero);
    // step 7: the experts' places
    s.r_c1 = s.buf<float>(uint64_t(xp::kUsed) * xp::kIn);
    s.out_all.assign(routed.size() * xp::kUsed * xp::kIn, 0.f);
    s.src_r.assign(routed.size(), {});
    s.out1_h.assign(size_t(xp::kUsed) * xp::kIn, 0.f);
    s.half_h.resize(size_t(xp::kUsed) * xp::kHidBlocks);
    const PoolOptions& po = o.pools;
    if (po.slots0 || po.slots1 || po.half0 || po.half1 || po.lend || po.promote0 || po.promote1 || !po.profile.empty()) {
        if (o.arith == kPlain) throw std::runtime_error("join: experts on the cards need blocksum or plain-card");
        PoolOptions p2 = po;
        p2.plain = o.arith == kPlainCard;
        p2.device0 = o.device;
        Impl* ip = &s;
        s.pools.reset(new Pools(int(routed.size()), p2, [ip](int r, int e) { return ip->cache.peek(r, e); },
                                [ip](int r, int e, uint8_t* d) { ip->cache.read_expert(r, e, d); }));
        s.pools->set_guard([ip] { return ip->cache.untouched() >= int64_t(12 * kGiB); });
        if (po.lend) {
            std::vector<uint8_t*> base;
            for (auto& h : s.hist) {
                base.push_back(reinterpret_cast<uint8_t*>(h.k));
                base.push_back(reinterpret_cast<uint8_t*>(h.v));
                base.push_back(reinterpret_cast<uint8_t*>(h.ik));
            }
            s.pools->add_loans(plan_loans(o.capacity, int(s.hist.size())), base);
        }
        if (o.prompt_device1) s.pools->enable_prompt1();
        if (!po.profile.empty()) s.pools->initial(Profile::load(po.profile, int(routed.size())), 0);
    }
    set_schedule(o.schedule);   // the fused schedule's buffers only when it is chosen
    reset();
}

namespace {
void cuda_ok(cudaError_t e, const char* what) {
    if (e != cudaSuccess) throw std::runtime_error(std::string("join: ") + what + ": " + cudaGetErrorString(e));
}
}  // namespace

// The fused schedule's buffers: per-block streams and per-block intermediate buffers (no buffer is shared by two
// blocks of one token, so every block's results stay readable after the graph), the mapped packets, the stream.
void Session::Impl::fused_init(const Options& o) {
    if (fused_ready) return;
    if (fused_failed) throw std::runtime_error("join: the fused schedule's buffers failed earlier in this session");
    fused_failed = true;   // until the last allocation below succeeded (a partial set is never used)
    cuda_ok(cudaSetDevice(o.device), "cudaSetDevice");
    cuda_ok(cudaStreamCreate(&stream), "stream");
    auto host = [&](size_t bytes, bool mapped) -> void* {
        void* p = nullptr;
        cuda_ok(cudaHostAlloc(&p, bytes, mapped ? cudaHostAllocMapped : cudaHostAllocDefault), "cudaHostAlloc");
        pinned.push_back(p);
        std::memset(p, 0, bytes);
        return p;
    };
    auto devp = [](void* h) {
        void* d = nullptr;
        cuda_ok(cudaHostGetDevicePointer(&d, h, 0), "cudaHostGetDevicePointer");
        return d;
    };
    const int nr = int(m.routed_blocks().size());
    in_h = static_cast<dev::HostIn*>(host(sizeof(dev::HostIn), true));
    in_d = static_cast<dev::HostIn*>(devp(in_h));
    route_h = static_cast<dev::RoutePacket*>(host(sizeof(dev::RoutePacket) * size_t(nr), true));
    route_d = static_cast<dev::RoutePacket*>(devp(route_h));
    res_h = static_cast<dev::ResultPacket*>(host(sizeof(dev::ResultPacket) * size_t(nr), true));
    res_d = static_cast<dev::ResultPacket*>(devp(res_h));
    status_h = static_cast<dev::Status*>(host(sizeof(dev::Status), true));
    status_d = static_cast<dev::Status*>(devp(status_h));
    logits_h = static_cast<float*>(host(size_t(Dims::vocab) * 4, false));
    if (out1) {
        xpkt = static_cast<dev::XPacket*>(host(sizeof(dev::XPacket), true));
        if (devp(xpkt) != xpkt) throw std::runtime_error("join: mapped host memory without unified addressing");
    }
    desc = buf<dev::Desc>(1);
    bar = buf<unsigned>(2);
    rdone = buf<unsigned>(1);
    cuda_ok(cudaMemset(bar, 0, 2 * sizeof(unsigned)), "cudaMemset");
    cuda_ok(cudaMemset(rdone, 0, sizeof(unsigned)), "cudaMemset");
    rprobs = buf<float>(xp::kExperts);
    rsel = buf<float>(xp::kExperts);
    rweights = buf<float>(xp::kUsed);
    rpicks = buf<int32_t>(xp::kUsed);
    rtie = buf<int32_t>(1);
    rcodes = buf<uint8_t>(xp::kInCodeBytes);
    for (int b = 0; b <= Dims::blocks; ++b) S.push_back(buf<float>(kS));
    for (int r = 0; r < nr; ++r) {
        xm_r.push_back(buf<float>(kW));
        lat_r.push_back(buf<float>(xp::kIn));
        ms_r.push_back(buf<float>(xp::kIn));
    }
    const size_t sb = attn::scratch_bytes(1, o.capacity);
    for (size_t a = 0; a < aw.size(); ++a) {
        xatt_a.push_back(buf<float>(kW));
        void* raw = card.alloc(sb + 256);
        own.push_back(raw);
        void* base = reinterpret_cast<void*>((reinterpret_cast<uintptr_t>(raw) + 255) & ~uintptr_t(255));
        scr_a.push_back(attn::scratch_layout(base, 1, o.capacity));
        attn::scratch_clear(scr_a.back(), nullptr);
    }
    picks_r.resize(size_t(nr));
    weights_r.resize(size_t(nr));
    tie_r.resize(size_t(nr));
    out_r.resize(size_t(nr) * xp::kUsed * xp::kIn);
    card.sync();
    fused_failed = false;
    fused_ready = true;
}

// Captures the fused token for the family (indexed: the rows see more than 2,048 positions) and the logits choice.
// p: a position of the family (the index kernels' first grid). The ledger counts the kernels each block enqueues;
// the graph's own kernel nodes are counted after the capture and must equal the ledger's sum.
void Session::Impl::capture(Graph& G, bool indexed, bool with_logits, int p) {
    if (opt.trunk.form != 0) throw std::runtime_error("join: the fused schedule runs the trunk's form 0 only");
    if (!route_ctas) route_ctas = dev::route_grid(opt.trunk.unroll, opt.trunk.grid_per_sm * card.sms());
    if (G.x) cudaGraphExecDestroy(G.x);
    if (G.g) cudaGraphDestroy(G.g);
    G = Graph{};
    Session::StepInfo& I = G.info;
    I.schedule = kFused;
    I.per_block.assign(Dims::blocks, 0);
    const auto& blks = m.blocks();
    auto routed = [&](int b) { return b >= 0 && b < Dims::blocks && routed_of[size_t(b)] >= 0; };
    auto attention = [&](int b) { return b >= 0 && b < Dims::blocks && blks[size_t(b)].mixer == Mixer::Attention; };
    // the geometry this schedule is written for: a routed block's route comes from its predecessor's boundary (a
    // routed predecessor) or from a seed after it (any other predecessor), and so does an attention block's read
    for (int b = 0; b < Dims::blocks; ++b)
        if ((routed(b) || attention(b)) && b == 0) throw std::runtime_error("join: block 0 routed or attention");
    card.reset_launches();
    cuda_ok(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal), "begin capture");
    card.set_stream(stream);
    try {
        dev::embed_live(in_d, S[0], desc, stream);
        I.entry = 1;
        for (const Block& blk : blks) {
            const int b = blk.index;
            const DevBlock& db = blocks[size_t(b)];
            const int r = routed_of[size_t(b)];
            const unsigned long long before = card.launches();
            int own_k = 0;
            float* s_in = S[size_t(b)];
            float* s_out = S[size_t(b) + 1];
            float* dst = blk.ffn == Ffn::None ? s_out : s_mid;
            if (blk.mixer == Mixer::Recurrent) {
                const RecState& st = rec[size_t(rec_of[size_t(b)])];
                card.proj(db, s_in, proj, 1, nullptr);
                card.recurrent(db, const_cast<RecState&>(st), proj, y, 1, nullptr);
                card.out_write(db, y, s_in, dst, 1, nullptr);
            } else {
                const int a = att_of[size_t(b)];
                attn::Live lv;
                lv.pos = &desc->pos;
                lv.write = attn::StreamWrite{s_in, db.attn_mix, db.attn_write, dst};
                const char* err = nullptr;
                if (!attn::forward_live(aw[size_t(a)], hist[size_t(a)], scr_a[size_t(a)], xatt_a[size_t(a)], nullptr, p, 1,
                                        aopt, lv, stream, &err))
                    throw std::runtime_error(std::string("join: ") + (err ? err : "attention launch failed"));
                own_k += indexed ? 5 : 4;
            }
            if (blk.ffn == Ffn::Dense) {
                card.ffn_up(db, s_mid, 1, nullptr);
                card.ffn_down(db, s_mid, s_out, nullptr, 1, nullptr);
            } else if (blk.ffn == Ffn::Routed) {
                card.ffn_up(db, s_mid, 1, nullptr);
                card.ffn_down(db, s_mid, nullptr, d, 1, nullptr);
            }
            // the kernel that ends the block: a boundary (routed), or a seed for a following routed or attention
            // block; a boundary looks ahead only into a routed successor
            const int nb = b + 1;
            const bool look = routed(nb) || attention(nb);
            if (blk.ffn == Ffn::Routed || look) {
                dev::RouteArgs ra;
                ra.block = b;
                ra.res = res_d;
                ra.route = route_d;
                ra.in = in_d;
                ra.status = status_d;
                ra.desc = desc;
                ra.bar = bar;
                ra.done = rdone;
                ra.norm_redo = card.norm_counter();
                ra.force_seq_norm = opt.trunk.force_seq_norm;
                ra.timeout_ns = (long long) (opt.wait_seconds * 1e9);
                ra.probs = rprobs;
                ra.sel = rsel;
                ra.picks = rpicks;
                ra.weights = rweights;
                ra.tie = rtie;
                ra.codes = rcodes;
                if (blk.ffn == Ffn::Routed) {
                    if (opt.l2_preload) {
                        ra.preload[0] = db.latent_up;
                        ra.preload_bytes[0] = uint64_t(kW) * xp::kIn * 2;
                        if (routed(nb)) {
                            const int rn = routed_of[size_t(nb)];
                            ra.preload[1] = router_w[size_t(rn)];
                            ra.preload_bytes[1] = uint64_t(kW) * xp::kExperts * 4;
                            ra.preload[2] = blocks[size_t(nb)].latent_down;
                            ra.preload_bytes[2] = uint64_t(kW) * xp::kIn * 2;
                        }
                    }
                    ra.r_this = r;
                    if (x_on()) {   // card 0's own experts of this block, inside the boundary (no kernel node more)
                        ra.x_on = 1;
                        ra.x_plain = opt.arith == kPlainCard;
                        ra.x_bank = pools->bank(0);
                        ra.x_home = pools->homes(0, r);
                        ra.x_hid = pools->x_hid();
                        ra.x_half = pools->x_half();
                        ra.x_out = pools->x_out(r);
                        ra.x_done = pools->x_done();
                    }
                    if (pools && pools->card1()) ra.c1 = pools->c1_packets();
                    ra.moe_sum = ms_r[size_t(r)];
                    ra.latent_up = db.latent_up;
                    ra.routed_norm = db.routed_norm;
                    ra.d = d;
                    ra.s_mid = s_mid;
                    ra.ffn_mix = db.ffn_mix;
                    ra.ffn_write = db.ffn_write;
                    ra.s_out = s_out;
                }
                if (look) {
                    ra.e_streams = s_out;
                    if (routed(nb)) {
                        const int rn = routed_of[size_t(nb)];
                        const DevBlock& dn = blocks[size_t(nb)];
                        ra.r_next = rn;
                        ra.moe_read = dn.moe_read;
                        ra.pre_exp_norm = dn.pre_exp_norm;
                        ra.latent_down = dn.latent_down;
                        ra.router_w = router_w[size_t(rn)];
                        ra.router_b = router_b[size_t(rn)];
                        ra.x_moe = xm_r[size_t(rn)];
                        ra.latent = lat_r[size_t(rn)];
                    }
                    if (attention(nb)) {
                        const DevBlock& dn = blocks[size_t(nb)];
                        ra.att_read = dn.attn_read;
                        ra.att_norm = dn.attn_norm;
                        ra.x_att = xatt_a[size_t(att_of[size_t(nb)])];
                    }
                }
                const char* err = nullptr;
                if (!dev::route(ra, opt.trunk.unroll, route_ctas, stream, &err))
                    throw std::runtime_error(std::string("join: the fused route kernel was refused (cooperative launch in a "
                                                         "graph): ") + (err ? err : "?"));
                ++own_k;
            }
            I.per_block[size_t(b)] = int(card.launches() - before) + own_k;
        }
        if (with_logits && out1) {
            // split: the input alone first (the product's prologue, no rows), published for card 1, then card 0's rows
            card.output_from_streams(head_read, out_norm, S[Dims::blocks], w_out, 0, logits, Dims::vocab, 1, x0);
            dev::publish_x(x0, xpkt, desc, stream);
            card.output_from_x(x0, w_out, first_rows(), logits, Dims::vocab, 1);
            I.output = 3;
            if (!opt.defer_logits) cuda_ok(cudaMemcpyAsync(logits_h, logits, size_t(first_rows()) * 4, cudaMemcpyDeviceToHost, stream), "logits copy");
        } else if (with_logits) {
            card.output_from_streams(head_read, out_norm, S[Dims::blocks], w_out, Dims::vocab, logits, Dims::vocab, 1, nullptr);
            I.output = 1;
            if (!opt.defer_logits) cuda_ok(cudaMemcpyAsync(logits_h, logits, size_t(Dims::vocab) * 4, cudaMemcpyDeviceToHost, stream), "logits copy");
        }
    } catch (...) {
        cudaGraph_t g = nullptr;
        cudaStreamEndCapture(stream, &g);
        if (g) cudaGraphDestroy(g);
        (void) cudaGetLastError();
        card.set_stream(nullptr);
        throw;
    }
    card.set_stream(nullptr);
    cuda_ok(cudaStreamEndCapture(stream, &G.g), "end capture");
    try {
        count_and_instantiate(G, indexed, p);
    } catch (...) {   // no half-made graph stays (a retry captures afresh)
        if (G.x) cudaGraphExecDestroy(G.x);
        if (G.g) cudaGraphDestroy(G.g);
        G = Graph{};
        throw;
    }
}

void Session::Impl::count_and_instantiate(Graph& G, bool indexed, int p) {
    Session::StepInfo& I = G.info;
    // the graph's own nodes
    size_t n = 0;
    cuda_ok(cudaGraphGetNodes(G.g, nullptr, &n), "graph nodes");
    std::vector<cudaGraphNode_t> nodes(n);
    cuda_ok(cudaGraphGetNodes(G.g, nodes.data(), &n), "graph nodes");
    for (cudaGraphNode_t nd : nodes) {
        cudaGraphNodeType t;
        cuda_ok(cudaGraphNodeGetType(nd, &t), "node type");
        if (t == cudaGraphNodeTypeKernel) {
            ++I.kernel_nodes;
            cudaKernelNodeParams kp{};
            cuda_ok(cudaGraphKernelNodeGetParams(nd, &kp), "kernel node");
            if (kp.func == attn::index_kernel()) {
                G.index_nodes.push_back(nd);
                G.index_params.push_back(kp);
            }
        } else if (t == cudaGraphNodeTypeMemcpy) ++I.memcpy_nodes;
        else if (t == cudaGraphNodeTypeMemset) ++I.memset_nodes;
        else ++I.other_nodes;
    }
    unsigned long long sum = I.entry + I.output;
    for (int b = 0; b < Dims::blocks; ++b) {
        sum += unsigned(I.per_block[size_t(b)]);
        if (I.per_block[size_t(b)] > I.per_block_max) { I.per_block_max = I.per_block[size_t(b)]; I.per_block_argmax = b; }
    }
    if (sum != I.kernel_nodes)
        throw std::runtime_error("join: the graph has " + std::to_string(I.kernel_nodes) + " kernel nodes, the ledger " +
                                 std::to_string(sum));
    if (G.index_nodes.size() != (indexed ? aw.size() : 0)) throw std::runtime_error("join: index kernel nodes miscounted");
    cuda_ok(cudaGraphInstantiate(&G.x, G.g, 0), "graph instantiate");
    G.index_grid = indexed ? attn::index_grid(p + 1) : 0;
}

// The host coordinator of one fused token: each routed block's route as soon as the card publishes it (stamp = this
// token's generation), a flagged selection replayed, the ten experts on the host, their results published (stamp
// last). Bounded waits; the card's sticky status and the stream's own errors end the wait at once.
void Session::Impl::coordinate(int nr, bool logits) {
    using clock = std::chrono::steady_clock;
    const auto bound = std::chrono::duration<double>(opt.wait_seconds);
    for (int r = 0; r < nr; ++r) {
        const dev::RoutePacket& rp = route_h[r];
        const auto t0 = clock::now();
        for (unsigned spin = 0;; ++spin) {
            if (rp.stamp == gen) break;
            // the idle window before the token's first route (blocks 0-2): queued promotions are uploaded
            if (r == 0 && pools && !pools->idle()) pools->pump([&] { return rp.stamp != gen; });
            _mm_pause();
            if ((spin & 1023) == 1023) {
                if (status_h->error) throw std::runtime_error("join: the card's wait failed (status " + std::to_string(status_h->error) +
                                                              ", block " + std::to_string(status_h->block) + ")");
                const cudaError_t q = cudaStreamQuery(stream);
                if (q == cudaSuccess) throw std::runtime_error("join: the graph ended without the route of routed block " + std::to_string(r));
                if (q != cudaErrorNotReady) throw std::runtime_error(std::string("join: graph: ") + cudaGetErrorString(q));
                if (clock::now() - t0 > bound) throw std::runtime_error("join: no route of routed block " + std::to_string(r) + " in time");
            }
        }
        std::atomic_thread_fence(std::memory_order_acquire);
        auto& pk = picks_r[size_t(r)];
        auto& wt = weights_r[size_t(r)];
        std::memcpy(pk.data(), const_cast<const int32_t*>(rp.picks), sizeof pk);
        std::memcpy(wt.data(), const_cast<const float*>(rp.weights), sizeof wt);
        std::memcpy(codes_h.data(), const_cast<const uint8_t*>(rp.codes), xp::kInCodeBytes);
        int32_t tie = rp.tie;
        tie_r[size_t(r)] = tie;
        if (tie) {
            std::memcpy(probs_h.data(), const_cast<const float*>(rp.probs), xp::kExperts * 4);
            std::memcpy(sel_h.data(), const_cast<const float*>(rp.sel), xp::kExperts * 4);
            router::replay_ties(1, probs_h.data(), sel_h.data(), pk.data(), wt.data(), &tie);
            ++ties;
        }
        dev::ResultPacket& out = res_h[r];
        float* res = out_r.data() + size_t(r) * xp::kUsed * xp::kIn;
        int32_t err = 0;
        if (fault != kNoFault && fault_r == r) {
            fault_hit = fault;
            if (fault == kStale) stale_packets(r, out);
        }
        auto& src = src_r[size_t(r)];
        src.fill(0);
        if (fault == kHostError && fault_r == r) err = 1;
        else {
            xp::Work work = xp::assign(pl(), r, pk.data(), 1);
            if (tie) card0_to_host(work);   // card 0 skipped its experts on a flagged route
            for (int x = 0; x < 3; ++x)
                for (const auto& it : work.down[x]) {
                    if (xp::home_place(it.home) == xp::Place::Half)
                        throw std::runtime_error("join: the fused schedule has no half-resident experts");
                    src[it.rank] = x;
                }
            if (!work.up[int(xp::Exec::Card1)].empty())   // card 1 first: it runs while the host works
                pools->dispatch1(r, pk.data(), reinterpret_cast<const uint8_t*>(codes_h.data()), gen);
            const std::vector<int32_t> need = host_needs(work);
            if (!need.empty()) {
                cache.need(r, need.data(), int(need.size()), tier);
                cpu.run(work, tier, r, 1, codes_h.data(), nullptr, res, nullptr, xopt);
                cache.forget_tier(r, need.data(), int(need.size()), tier);
            }
        }
        if (pools) pools->observe(r, pk.data(), xp::kUsed);
        std::memcpy(out.picks, pk.data(), sizeof pk);
        std::memcpy(out.weights, wt.data(), sizeof wt);
        std::memcpy(out.src, src.data(), sizeof out.src);
        std::memcpy(out.out, res, size_t(xp::kUsed) * xp::kIn * 4);
        out.error = err;
        if (fault == kMissing && fault_r == r) continue;   // the injected fault: this result never comes
        if (fault == kLate && fault_r == r) std::this_thread::sleep_for(std::chrono::milliseconds(fault_ms));
        std::atomic_thread_fence(std::memory_order_release);
        out.stamp = gen;
        if (err) throw std::runtime_error("join: injected host error at routed block " + std::to_string(r));
    }
    const bool split = out1 && logits;
    if (!pools && !split) return;
    const auto t0 = clock::now();
    auto running = [&] { return cudaStreamQuery(stream) == cudaErrorNotReady; };
    // The idle window at the token's end (blocks 38, 39, the output step): once card 0 is past its last own experts
    // and card 1 is done, the token's promotions are chosen (victims go home to the host; committed with the next
    // step's home tables) and their uploads begin, as long as the graph still runs.
    for (unsigned spin = 0; pools && ((x_on() && pools->x_done()[nr - 1] != gen) || !pools->card1_idle()); ++spin) {
        _mm_pause();
        if ((spin & 1023) == 1023) {
            if (status_h->error) throw std::runtime_error("join: the card's wait failed (status " + std::to_string(status_h->error) + ")");
            const cudaError_t q = cudaStreamQuery(stream);
            if (q != cudaErrorNotReady && q != cudaSuccess) throw std::runtime_error(std::string("join: graph: ") + cudaGetErrorString(q));
            if (q == cudaSuccess && x_on() && pools->x_done()[nr - 1] != gen)
                throw std::runtime_error("join: the graph ended without card 0's last experts");
            if (clock::now() - t0 > bound) throw std::runtime_error("join: card 1 or card 0's experts not done in time");
        }
    }
    if (pools) pools->select();
    if (split) {   // card 1's share of the output step, as soon as card 0 has published the input
        if (pools) pools->pump([&] { return xpkt->stamp != gen && running(); });
        for (unsigned spin = 0; xpkt->stamp != gen; ++spin) {
            _mm_pause();
            if ((spin & 1023) == 1023) {
                if (status_h->error) throw std::runtime_error("join: the card's wait failed (status " + std::to_string(status_h->error) + ")");
                const cudaError_t q = cudaStreamQuery(stream);
                if (q != cudaErrorNotReady && q != cudaSuccess) throw std::runtime_error(std::string("join: graph: ") + cudaGetErrorString(q));
                if (q == cudaSuccess && xpkt->stamp != gen) throw std::runtime_error("join: the graph ended without the output's input");
                if (clock::now() - t0 > bound) throw std::runtime_error("join: the output's input not published in time");
            }
        }
        std::atomic_thread_fence(std::memory_order_acquire);
        out1_launch(xpkt->x, logits_h + first_rows());
    }
    if (pools) pools->pump(running);
}

// Card 1's rows of the output step from the input x_host (host memory) into logits_tail (host), on its own stream.
void Session::Impl::out1_launch(const float* x_host, float* logits_tail) {
    cuda_ok(cudaSetDevice(card1->device()), "cudaSetDevice");
    cuda_ok(cudaMemcpyAsync(x1, x_host, size_t(kW) * 4, cudaMemcpyHostToDevice, stream1), "card 1 input");
    card1->set_stream(stream1);
    try {
        card1->output_from_x(x1, w_out1, out1, lg1, out1, 1);
    } catch (...) {
        card1->set_stream(nullptr);
        cudaSetDevice(opt.device);
        throw;
    }
    card1->set_stream(nullptr);
    cuda_ok(cudaMemcpyAsync(logits_tail, lg1, size_t(out1) * 4, cudaMemcpyDeviceToHost, stream1), "card 1 logits");
    cuda_ok(cudaSetDevice(opt.device), "cudaSetDevice");
}

void Session::Impl::out1_wait() { cuda_ok(cudaStreamSynchronize(stream1), "card 1 output"); }

// The control schedule's experts of routed block r (picks after any tie replay, on the card in `picks` and on the
// host in pk; codes in `codes` and codes_h): card 0's pairs on the legacy stream into the pools' x_out(r), card 1's
// synchronously into r_c1, the host's (and the down products of half-resident pairs, from their card's codes) into
// r_host. Every rank's result goes to `all` too, and its source to `src`.
void Session::Impl::x_control(int r, const int32_t* pk, float* all, int32_t* src) {
    const xp::Work w = xp::assign(pl(), r, pk, 1);
    const bool on0 = !w.up[int(xp::Exec::Card0)].empty() || !w.down[int(xp::Exec::Card0)].empty();
    const bool on1 = !w.up[int(xp::Exec::Card1)].empty() || !w.down[int(xp::Exec::Card1)].empty();
    if (on0) pools->run0(r, picks, codes, nullptr);
    std::vector<xp::BlockQ8> half1;
    const bool overlap = on1 && opt.arith == kPlainCard;
    if (overlap) {
        // Full slots have no half-pair dependency on card 1. Its pinned
        // packet is consumed after the CPU work, with an explicit stream wait.
        pools->dispatch1(r, pk, reinterpret_cast<const uint8_t*>(codes_h.data()), 0);
    } else if (on1) {
        half1.resize(size_t(xp::kUsed) * xp::kHidBlocks);
        pools->run1(r, pk, reinterpret_cast<const uint8_t*>(codes_h.data()), out1_h.data(), reinterpret_cast<uint8_t*>(half1.data()));
        card.put(r_c1, out1_h.data(), out1_h.size() * 4);
    }
    bool halves = false;
    for (const auto& it : w.down[int(xp::Exec::Host)]) halves |= xp::home_place(it.home) == xp::Place::Half;
    if (halves) {
        std::vector<xp::BlockQ8> half0(size_t(xp::kUsed) * xp::kHidBlocks);
        if (on0) {
            card.sync();
            card.get(half0.data(), pools->x_half(), half0.size() * sizeof(xp::BlockQ8));
        }
        for (const auto& it : w.down[int(xp::Exec::Host)]) {
            if (xp::home_place(it.home) != xp::Place::Half) continue;
            const auto& from = xp::home_half_card(it.home) ? half1 : half0;
            if (from.empty()) throw std::logic_error("join: a half-resident pair without its card's codes");
            std::memcpy(half_h.data() + size_t(it.rank) * xp::kHidBlocks, from.data() + size_t(it.rank) * xp::kHidBlocks,
                        xp::kHidCodeBytes);
        }
    }
    const std::vector<int32_t> need = host_needs(w);
    if (!need.empty()) {
        cache.need(r, need.data(), int(need.size()), tier);
        cpu.run(w, tier, r, 1, codes_h.data(), halves ? half_h.data() : nullptr, out_h.data(), nullptr, xopt);
        cache.forget_tier(r, need.data(), int(need.size()), tier);
    }
    if (overlap) {
        pools->card1_wait();
        const auto* packet = pools->c1_host(r);
        card.put(r_c1, packet->out, sizeof packet->out);
        if (all) std::memcpy(out1_h.data(), packet->out, sizeof packet->out);
    }
    if (!need.empty()) card.put(r_host, out_h.data(), out_h.size() * 4);
    if (!all) return;  // combine reads card 0's buffer directly. Only probes need a host copy.
    std::vector<float> o0;
    if (on0) {
        o0.resize(size_t(xp::kUsed) * xp::kIn);
        card.sync();
        card.get(o0.data(), pools->x_out(r), o0.size() * 4);
    }
    for (int x = 0; x < 3; ++x)
        for (const auto& it : w.down[x]) {
            src[it.rank] = x;
            const float* from = x == 0 ? out_h.data() : x == 1 ? o0.data() : out1_h.data();
            std::memcpy(all + size_t(it.rank) * xp::kIn, from + size_t(it.rank) * xp::kIn, xp::kIn * 4);
        }
}

void Session::Impl::step_fused(int token, float* logits_out, const Probe& probe, sampling::CardFilter* filter,
                               const vision::Row* image) {
    const int p = pos;
    const bool indexed = p + 1 > Dims::idx_top_k;
    Graph& G = graphs[indexed ? 1 : 0][logits_out ? 1 : 0];
    if (!G.x) capture(G, indexed, logits_out != nullptr, p);
    if (indexed && G.index_grid != attn::index_grid(p + 1)) {   // the index kernels' grid follows the history length
        const unsigned want = attn::index_grid(p + 1);
        for (size_t k = 0; k < G.index_nodes.size(); ++k) {
            cudaKernelNodeParams kp = G.index_params[k];
            kp.gridDim.x = want;
            const cudaError_t e = cudaGraphExecKernelNodeSetParams(G.x, G.index_nodes[k], &kp);
            if (e != cudaSuccess) {   // a partly updated graph is never replayed: captured again next time
                cudaGraphExecDestroy(G.x);
                cudaGraphDestroy(G.g);
                G = Graph{};
                cuda_ok(e, "index grid update");
            }
        }
        G.index_grid = want;
    }
    // the token's input: embedding row, position, generation (mapped; the graph's first kernel reads them)
    if (image)
        std::memcpy(in_h->image, image->data(), sizeof(*image));
    else if (!m.file().pread_at(m.embedding().offset + uint64_t(token) * kW * 2, in_h->emb, size_t(kW) * 2))
        throw std::runtime_error("join: short read of the embedding row");
    ++gen;
    if (gen == 0) ++gen;   // 0 is the packets' initial stamp
    in_h->pos = p;
    in_h->gen = gen;
    in_h->token = token;
    in_h->abort = 0;
    fault_hit = 0;
    status_h->error = 0;
    status_h->block = -1;
    const int nr = int(m.routed_blocks().size());
    if (fault == kStale && fault_r >= 0 && fault_r < nr) stale_route(fault_r);   // T11
    std::atomic_thread_fence(std::memory_order_seq_cst);
    if (pools) pools->commit(p, stream);   // the token boundary: loans, finished uploads, home tables (on the stream)
    info = G.info;   // (allocates: before the launch, so nothing between launch and drain can throw but the wait)
    info.graph_launches = 1;
    broken = true;   // until the step completes and the position advanced
    cuda_ok(cudaGraphLaunch(G.x, stream), "graph launch");
    try {
        coordinate(nr, logits_out != nullptr);
    } catch (...) {
        in_h->abort = 1;   // every wait of the running graph returns; nothing more is published
        std::atomic_thread_fence(std::memory_order_seq_cst);
        cudaStreamSynchronize(stream);
        if (stream1) cudaStreamSynchronize(stream1);
        fault = kNoFault;
        throw;
    }
    fault = kNoFault;
    cuda_ok(cudaStreamSynchronize(stream), "graph");
    if (status_h->error)
        throw std::runtime_error("join: the card's wait failed (status " + std::to_string(status_h->error) + ", block " +
                                 std::to_string(status_h->block) + ")");
    launches = info.kernel_nodes;
    if (logits_out && out1) out1_wait();
    if (logits_out && !(filter && filter->collect({logits, first_rows(), opt.device}, {lg1, out1, opt.pools.device1}))) {
        if (opt.defer_logits) {
            card.get(logits_out, logits, size_t(first_rows()) * 4);
            if (out1) std::memcpy(logits_out + first_rows(), logits_h + first_rows(), size_t(out1) * 4);
        }
        else std::memcpy(logits_out, logits_h, size_t(Dims::vocab) * 4);
    }
    pos = p + 1;
    if (image && first_image < 0) first_image = p;
    broken = false;
    if (probe) {   // after the commit: the probe reads this token's per-block buffers (a probe error is the caller's)
        for (const Block& blk : m.blocks()) {
            const int b = blk.index;
            const int r = routed_of[size_t(b)];
            BlockView v;
            v.block = b;
            v.routed = r;
            v.position = p;
            v.streams = S[size_t(b) + 1];
            if (blk.mixer == Mixer::Recurrent) {
                const RecState& st = rec[size_t(rec_of[size_t(b)])];
                v.conv = st.conv;
                v.state = st.state;
            } else {
                const int a = att_of[size_t(b)];
                v.x_att = xatt_a[size_t(a)];
                v.hist_k = hist[size_t(a)].k;
                v.hist_v = hist[size_t(a)].v;
                v.hist_ik = hist[size_t(a)].ik;
                v.hist_capacity = hist[size_t(a)].capacity;
                v.att = scr_a[size_t(a)].att;
            }
            if (r >= 0) {
                v.x_moe = xm_r[size_t(r)];
                v.latent = lat_r[size_t(r)];
                v.moe_sum = ms_r[size_t(r)];
                v.picks = picks_r[size_t(r)].data();
                v.weights = weights_r[size_t(r)].data();
                v.tie = tie_r[size_t(r)];
                // every rank's result from where it was computed: the host's packet, card 0's own buffer, card 1's packet
                float* all = out_all.data() + size_t(r) * xp::kUsed * xp::kIn;
                std::vector<float> o0;
                for (int k = 0; k < xp::kUsed; ++k) {
                    const int sk = src_r[size_t(r)][size_t(k)];
                    const float* from = out_r.data() + size_t(r) * xp::kUsed * xp::kIn;
                    if (sk == 1) {
                        if (o0.empty()) {
                            o0.resize(size_t(xp::kUsed) * xp::kIn);
                            card.get(o0.data(), pools->x_out(r), o0.size() * 4);
                        }
                        from = o0.data();
                    } else if (sk == 2) {
                        from = const_cast<const float*>(pools->c1_host(r)->out);
                    }
                    std::memcpy(all + size_t(k) * xp::kIn, from + size_t(k) * xp::kIn, xp::kIn * 4);
                }
                v.expert_out = all;
                v.src = src_r[size_t(r)].data();
            }
            probe(v);
        }
    }
}

Session::~Session() = default;

int Session::position() const { return impl_->pos; }
int Session::capacity() const { return impl_->opt.capacity; }
unsigned long long Session::launches() const { return impl_->launches; }
void Session::set_schedule(int schedule) {
    if (schedule != kControl && schedule != kFused) throw std::invalid_argument("join: schedule must be control or fused");
    if (schedule == kFused) impl_->fused_init(impl_->opt);   // its own buffers (about 25 MiB of card memory at 262,144)
    impl_->schedule = schedule;
}
Session::StepInfo Session::step_info() const { return impl_->info; }
int Session::fault_reached() const {
    const Impl& s = *impl_;
    if (s.fault_hit) return s.fault_hit;
    if (s.cache.short_read_hit()) return kShortRead;
    if (s.pools) {
        const int f = s.pools->fault_reached();
        if (f) return f == Pools::kUploadFail ? kUploadFail : f == Pools::kCard1Fail ? kCard1Fail : kTakeBackFail;
    }
    return kNoFault;
}
void Session::inject(int fault, int routed, int late_ms) {
    Impl& s = *impl_;
    if (fault < kNoFault || fault > kTakeBackFail || late_ms < 0) throw std::invalid_argument("join: fault");
    const bool pooled = fault == kUploadFail || fault == kCard1Fail || fault == kTakeBackFail;
    if (pooled && (!s.pools || (fault == kCard1Fail && !s.pools->card1())))
        throw std::invalid_argument("join: this fault needs the pools (and card 1 for a card 1 transfer)");
    s.cache.arm_short_read(fault == kShortRead);
    if (s.pools)
        s.pools->inject(fault == kUploadFail ? Pools::kUploadFail : fault == kCard1Fail ? Pools::kCard1Fail
                        : fault == kTakeBackFail ? Pools::kTakeBackFail : Pools::kNoFault);
    s.fault_hit = 0;
    const bool coord = fault != kShortRead && !pooled;   // the coordinator's faults (kNoFault disarms them)
    s.fault = coord ? fault : kNoFault;
    s.fault_r = coord ? routed : -1;
    s.fault_ms = coord ? late_ms : 0;
}
int64_t Session::untouched() { return impl_->cache.untouched(); }
void Session::get(void* host, const void* dev, uint64_t bytes) { impl_->card.sync(); impl_->card.get(host, dev, bytes); }

void Session::reset() {
    Impl& s = *impl_;
    s.card.sync();
    s.clear_sync_words();
    const std::vector<uint8_t> z(std::max<uint64_t>(24ull * 64 * 128 * 4, uint64_t(s.opt.capacity) * Dims::att_head * 2), 0);
    for (auto& r : s.rec) {
        s.card.put(r.conv, z.data(), 16896ull * 3 * 4);
        s.card.put(r.state, z.data(), 24ull * 64 * 128 * 4);
    }
    // future rows are never read; zero them anyway so a stale history cannot leak (all but the rows lent to experts)
    for (size_t a = 0; a < s.hist.size(); ++a) {
        const auto& h = s.hist[a];
        auto rows = [&](int plane) { return uint64_t(s.pools ? s.pools->lent_floor(int(a), plane, h.capacity) : h.capacity); };
        s.card.put(h.k, z.data(), rows(0) * Dims::att_head * 2);
        s.card.put(h.v, z.data(), rows(1) * Dims::att_head * 2);
        s.card.put(h.ik, z.data(), rows(2) * Dims::idx_head * 2);
    }
    if (s.pools) s.pools->unreserve();
    s.card.sync();
    s.pos = 0;
    s.first_image = -1;
    s.broken = false;
}

void Session::step(int token, float* logits, const Probe& probe, sampling::CardFilter* filter, const vision::Row* image) {
    if (filter && (probe || !logits)) throw std::invalid_argument("card filter needs a sampling row without probe");
    Impl& s = *impl_;
    if (image ? token != vision::placeholder : token < 0 || token >= Dims::vocab)
        throw std::out_of_range("join: invalid token or image row");
    if (image)
        for (float x : *image)
            if (!std::isfinite(x)) throw std::invalid_argument("join: nonfinite image row");
    const int p = s.pos;
    if (p >= s.opt.capacity) throw std::runtime_error("join: the history is full");
    if (s.cache.untouched() < int64_t(8 * kGiB)) throw std::runtime_error("join: below the owner's 8 GiB memory floor");
    if (s.broken) throw std::runtime_error("join: a step failed; reset(), load() or restore() first");
    if (s.schedule == kFused) {
        s.step_fused(token, logits, probe, filter, image);
        return;
    }
    s.broken = true;   // until the control step completes (a throwing probe included)
    if (s.pools) s.pools->commit(p, nullptr);   // the token boundary: loans, finished uploads, home tables
    s.card.reset_launches();
    unsigned long long own = 0;
    // Token entry: repeat the projected F32 row or the widened BF16 text row.
    if (image) {
        std::array<float, kS> streams;
        vision::expand(*image, streams.data());
        s.card.put(s.s_a, streams.data(), sizeof(streams));
        if (s.first_image < 0) s.first_image = p;
    } else {
        std::vector<uint16_t> row(kW);
        const Tensor& e = s.m.embedding();
        if (!s.m.file().pread_at(e.offset + uint64_t(token) * kW * 2, row.data(), size_t(kW) * 2))
            throw std::runtime_error("join: short read of the embedding row");
        s.card.put(s.emb, row.data(), size_t(kW) * 2);
        dev::embed(s.emb, s.s_a, kW, nullptr);
        ++own;
    }
    float* s_in = s.s_a;
    float* s_out = s.s_b;
    const int visible = p + 1;
    for (const Block& blk : s.m.blocks()) {
        const int b = blk.index;
        const DevBlock& db = s.blocks[size_t(b)];
        const int r = s.routed_of[size_t(b)];
        BlockView v;
        v.block = b;
        v.routed = r;
        v.position = p;
        int32_t picks_h[xp::kUsed];
        float weights_h[xp::kUsed];
        int32_t tie_h = 0;
        if (r >= 0) {
            // E: routed input, latent, router on the F32 input, latent codes
            s.card.moe_in(db, s_in, s.latent, s.x_moe, 1);
            dev::router(s.router_w[size_t(r)], s.router_b[size_t(r)], s.x_moe, 1, nullptr, s.probs, s.sel, s.done,
                        s.picks, s.rw, s.tie, nullptr);
            dev::code_q8(s.latent, xp::kIn, 1, s.codes, nullptr);
            own += 2;
            // P (host): the route and the codes; a flagged row is replayed before any consumer reads it
            s.card.sync();
            s.card.get(&tie_h, s.tie, sizeof tie_h);
            s.card.get(picks_h, s.picks, sizeof picks_h);
            s.card.get(weights_h, s.rw, sizeof weights_h);
            s.card.get(s.codes_h.data(), s.codes, xp::kInCodeBytes);
            if (tie_h) {
                s.card.get(s.probs_h.data(), s.probs, xp::kExperts * 4);
                s.card.get(s.sel_h.data(), s.sel, xp::kExperts * 4);
                router::replay_ties(1, s.probs_h.data(), s.sel_h.data(), picks_h, weights_h, &tie_h);
                s.card.put(s.picks, picks_h, sizeof picks_h);
                s.card.put(s.rw, weights_h, sizeof weights_h);
                ++s.ties;
            }
        }
        float* dst = blk.ffn == Ffn::None ? s_out : s.s_mid;
        if (blk.mixer == Mixer::Recurrent) {
            s.card.proj(db, s_in, s.proj, 1, nullptr);
            const RecState& st = s.rec[size_t(s.rec_of[size_t(b)])];
            s.card.recurrent(db, const_cast<RecState&>(st), s.proj, s.y, 1, nullptr);
            s.card.out_write(db, s.y, s_in, dst, 1, nullptr);
            v.conv = st.conv;
            v.state = st.state;
        } else {
            const int a = s.att_of[size_t(b)];
            s.card.read_norm(db, s_in, s.x_att, 1);
            const char* err = nullptr;
            if (!attn::forward(s.aw[size_t(a)], s.hist[size_t(a)], s.scratch, s.x_att, s.att_y, p, 1, s.aopt, nullptr, &err))
                throw std::runtime_error(std::string("join: ") + (err ? err : "attention launch failed"));
            own += visible > Dims::idx_top_k ? 5 : 4;
            s.card.stream_write(db, s.att_y, s_in, dst, 1, nullptr);
            v.x_att = s.x_att;
            v.hist_k = s.hist[size_t(a)].k;
            v.hist_v = s.hist[size_t(a)].v;
            v.hist_ik = s.hist[size_t(a)].ik;
            v.hist_capacity = s.hist[size_t(a)].capacity;
            v.att = s.scratch.att;
            v.att_y = s.att_y;
        }
        if (blk.ffn == Ffn::Dense) {
            s.card.ffn_up(db, s.s_mid, 1, nullptr);
            s.card.ffn_down(db, s.s_mid, s_out, nullptr, 1, nullptr);
        } else if (blk.ffn == Ffn::Routed) {
            s.card.ffn_up(db, s.s_mid, 1, nullptr);
            s.card.ffn_down(db, s.s_mid, nullptr, s.d, 1, nullptr);
            // X (while the card runs the mixer and the shared expert): the ten experts where their homes are (all on
            // the host in plain arithmetic)
            float* all = s.out_all.data() + size_t(r) * xp::kUsed * xp::kIn;
            s.x_control(r, picks_h, probe ? all : nullptr, s.src_r[size_t(r)].data());
            if (s.pools) s.pools->observe(r, picks_h, xp::kUsed);
            // J: the results by rank, each from the device that computed it, then the routed tail with the one FFN
            // stream write
            dev::combine(s.pools ? s.pools->homes(0, r) : s.home, s.picks, s.rw, 1, s.pools ? s.pools->x_out(r) : nullptr,
                         s.r_c1, s.r_host, s.moe_sum, nullptr);
            ++own;
            s.card.routed_tail(db, s.moe_sum, s.d, s.s_mid, s_out, 1, nullptr);
            v.x_moe = s.x_moe;
            v.latent = s.latent;
            v.moe_sum = s.moe_sum;
            v.picks = picks_h;
            v.weights = weights_h;
            v.tie = tie_h;
            v.expert_out = all;
            v.src = s.src_r[size_t(r)].data();
        }
        v.streams = s_out;
        if (probe) probe(v);
        std::swap(s_in, s_out);
    }
    const bool promote_during_output = s.pools && logits && s.out1 && s.opt.arith == kPlainCard;
    if (logits && s.out1) {
        const int first = s.first_rows();
        // Like capture(), publish the normalized input before the two independent
        // projections. Queue card 0 first as card 1 may copy to pageable memory.
        const bool overlap = s.opt.arith == kPlainCard;
        s.card.output_from_streams(s.head_read, s.out_norm, s_in, s.w_out, overlap ? 0 : first, s.logits, Dims::vocab, 1, s.x0);
        s.card.sync();
        s.card.get(s.x_h.data(), s.x0, uint64_t(kW) * 4);
        if (overlap) s.card.output_from_x(s.x0, s.w_out, first, s.logits, Dims::vocab, 1);
        try {
            s.out1_launch(s.x_h.data(), logits + first);
            // All routed blocks are finished. Start transfers while the two
            // projections run, after queuing the input on card 1. Select once
            // per token and still drain before the next placement commit.
            if (promote_during_output) {
                s.pools->select();
                s.pools->pump([] { return true; });
            }
            if (overlap) s.card.sync();
            if (!filter) s.card.get(logits, s.logits, uint64_t(first) * 4);
            s.out1_wait();
        } catch (...) {
            // The tail copy targets the caller's memory. Finish it even if
            // the other device failed before we reached out1_wait().
            cudaStreamSynchronize(s.stream1);
            cudaSetDevice(s.opt.device);
            throw;
        }
        if (filter && !filter->collect({s.logits, first, s.opt.device}, {s.lg1, s.out1, s.opt.pools.device1}))
            s.card.get(logits, s.logits, uint64_t(first) * 4);
    } else if (logits) {   // the output step only when the logits are wanted (a prompt row before the last needs none)
        s.card.output_from_streams(s.head_read, s.out_norm, s_in, s.w_out, Dims::vocab, s.logits, Dims::vocab, 1, nullptr);
        s.card.sync();
        if (!(filter && filter->collect({s.logits, Dims::vocab, s.opt.device})))
            s.card.get(logits, s.logits, uint64_t(Dims::vocab) * 4);
    } else {
        s.card.sync();
    }
    s.launches = s.card.launches() + own;
    if (s.pools) {
        if (!promote_during_output) s.pools->select();
        s.pools->drain();
    }
    s.info = Session::StepInfo{};
    s.info.schedule = kControl;
    s.pos = p + 1;
    s.broken = false;
}

bool Session::reuse_experts() const { return impl_->opt.reuse_experts; }

Session::Stats Session::stats() {
    Impl& s = *impl_;
    Stats st;
    st.prompt_host = s.cache.prompt_host;
    st.prompt_device = s.cache.prompt_device;
    st.prompt_disk = s.cache.prompt_disk;
    st.prompt_seeded = s.cache.prompt_seeded;
    st.expert_hits = s.cache.hits();
    st.expert_misses = s.cache.misses();
    st.expert_bytes_read = s.cache.bytes_read();
    st.expert_cached_bytes = s.cache.bytes();
    st.ties = s.ties;
    st.trunk_norm_redos = s.card.norm_redos();
    st.trunk_down_redos = s.card.down_redos();
    if (s.pools) st.pools = s.pools->stats();
    return st;
}

const xp::Placement& Session::placement() const { return impl_->pl(); }

void Session::set_placement(const xp::Placement& pl) {
    Impl& s = *impl_;
    if (!s.pools) throw std::runtime_error("join: set_placement needs pools (block-sum arithmetic with card slots)");
    s.card.sync();
    s.pools->card1_wait();
    if (s.schedule == kFused) {   // a placement with card 0 slots must find them in the captured graphs
        bool c0 = false;
        for (xp::Home h : pl.table()) c0 |= xp::home_place(h) == xp::Place::Card0;
        if (c0 && !s.x_on()) throw std::runtime_error("join: card 0 residents but the graphs have no card 0 experts");
    }
    s.pools->commit(s.pos, nullptr);   // the loans of the current position first (a placement may name them)
    s.pools->set_placement(pl);
}

void Session::set_promotion(int p0, int p1) {
    if (!impl_->pools) throw std::runtime_error("join: no pools");
    impl_->pools->set_promotion(p0, p1);
}
void Session::set_lending(bool on) {
    Impl& s = *impl_;
    if (!s.pools) throw std::runtime_error("join: no pools");
    s.card.sync();
    s.pools->set_lending(on);
    s.pools->commit(s.pos, nullptr);
    s.card.sync();
}

void Session::reserve_history(int upto) {
    Impl& s = *impl_;
    if (!s.pools || upto <= s.pos) return;
    s.card.sync();
    s.pools->reclaim(upto);
    s.pools->commit(s.pos, nullptr);
    s.card.sync();
}

void Session::save_profile(const std::string& path) const {
    if (!impl_->pools) throw std::runtime_error("join: no profile without pools");
    impl_->pools->save_profile(path);
}

uint64_t admit(const Model& m, uint64_t want, uint64_t fixed) {
    const int fd = ::open(m.file().path().c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) throw std::runtime_error("admission: cannot open " + m.file().path());
    ::posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
    ::close(fd);
    uint64_t mapped = 0;
    for (const Tensor& t : m.tensors()) mapped += resident_bytes(m.data(t), t.bytes);
    const int64_t q = Guard::quantity(read_meminfo(), mapped);
    const int64_t room = q - int64_t(fixed) - int64_t(12 * kGiB);
    if (room < int64_t(1 * kGiB))
        throw std::runtime_error("admission: " + std::to_string(q >> 20) + " MiB untouched (model pages " +
                                 std::to_string(mapped >> 20) + " MiB counted as used), needs " +
                                 std::to_string((fixed >> 20) + 1024 + 12 * 1024) + " MiB");
    if (int64_t(want) > room) {
        std::fprintf(stderr, "admission: expert cache %.2f GiB (asked %.2f)\n", double(room) / double(kGiB), double(want) / double(kGiB));
        return uint64_t(room);
    }
    return want;
}

Session::Fetch pread_fetch(const Model& m) {
    struct State {
        int fd = -1;
        std::vector<uint8_t> buf;
        ~State() { if (fd >= 0) ::close(fd); }
    };
    auto st = std::make_shared<State>();
    st->fd = ::open(m.file().path().c_str(), O_RDONLY | O_CLOEXEC);
    if (st->fd < 0) throw std::runtime_error("cannot open " + m.file().path());
    return [st, &m](const std::string& name, uint64_t bytes) -> const uint8_t* {
        const Tensor* t = m.find(name);
        if (!t || t->bytes != bytes) throw std::runtime_error("fetch: " + name);
        st->buf.resize(bytes);
        if (!m.file().pread_at(t->offset, st->buf.data(), bytes)) throw std::runtime_error("short read of " + name);
        ::posix_fadvise(st->fd, off_t(t->offset), off_t(bytes), POSIX_FADV_DONTNEED);   // no model page stays cached
        return st->buf.data();
    };
}

std::vector<uint8_t> Session::snapshot() {
    Impl& s = *impl_;
    if (s.broken) throw std::runtime_error("join: no snapshot of a session whose step failed");
    if (s.cache.untouched() - int64_t(32 * kRecBytes) < int64_t(8 * kGiB))
        throw std::runtime_error("memory floor: no room for a state snapshot");
    s.card.sync();
    std::vector<uint8_t> out(32 * ((16896ull * 3 + 24ull * 64 * 128) * 4));
    uint8_t* w = out.data();
    for (auto& r : s.rec) {
        s.card.get(w, r.conv, 16896ull * 3 * 4);
        w += 16896ull * 3 * 4;
        s.card.get(w, r.state, 24ull * 64 * 128 * 4);
        w += 24ull * 64 * 128 * 4;
    }
    return out;
}

void Session::restore(const std::vector<uint8_t>& snap, int position) {
    Impl& s = *impl_;
    if (snap.size() != 32 * ((16896ull * 3 + 24ull * 64 * 128) * 4)) throw std::invalid_argument("join: not a state snapshot");
    if (position < 0 || position > s.pos) throw std::invalid_argument("join: a snapshot restores only a position already evaluated");
    s.card.sync();
    s.clear_sync_words();
    const uint8_t* r = snap.data();
    for (auto& st : s.rec) {
        s.card.put(st.conv, r, 16896ull * 3 * 4);
        r += 16896ull * 3 * 4;
        s.card.put(st.state, r, 24ull * 64 * 128 * 4);
        r += 24ull * 64 * 128 * 4;
    }
    s.card.sync();
    if (s.pools) s.pools->unreserve();
    s.pos = position;   // history rows past it are cut: the next step overwrites them, nothing reads them before
    if (s.first_image >= position) s.first_image = -1;
    s.broken = false;
}

// Checkpoint layout (little endian): magic, version, position, capacity (u32 each), model identity, arithmetic
// identity, payload bytes, payload hash (u64 each), the position's input tokens (i32), then the payload: per recurrent
// block conv (16,896 x 3 F32) and state (24 x 64 x 128 F32), per attention block K, V (position x 256 F16) and index
// keys (position x 128 F16). The hash (FNV-1a 64) covers the header fields before it, the tokens and the payload.
namespace {
uint64_t payload_bytes(uint64_t pos) { return 32 * kRecBytes + 8 * pos * (2 * Dims::att_head + Dims::idx_head) * 2; }
struct CkptHead {
    uint32_t magic, version, pos, capacity;
    uint64_t model, arith, payload, hash;
};
static_assert(sizeof(CkptHead) == 48, "checkpoint header layout");
}  // namespace

void Session::save(const std::string& path, const int* tokens) {
    Impl& s = *impl_;
    if (s.broken) throw std::runtime_error("join: no checkpoint of a session whose step failed");
    if (s.first_image >= 0) throw std::runtime_error("join: disk checkpoints require text-only state");
    s.card.sync();
    const uint64_t pos = uint64_t(s.pos);
    if (s.cache.untouched() - int64_t(payload_bytes(pos)) < int64_t(8 * kGiB))
        throw std::runtime_error("memory floor: no room for the checkpoint buffer");
    std::vector<uint8_t> pay(payload_bytes(pos));
    uint8_t* w = pay.data();
    for (auto& r : s.rec) {
        s.card.get(w, r.conv, 16896ull * 3 * 4);
        w += 16896ull * 3 * 4;
        s.card.get(w, r.state, 24ull * 64 * 128 * 4);
        w += 24ull * 64 * 128 * 4;
    }
    for (auto& a : s.hist) {
        const uint64_t kv = pos * Dims::att_head * 2, ik = pos * Dims::idx_head * 2;
        if (kv) { s.card.get(w, a.k, kv); w += kv; s.card.get(w, a.v, kv); w += kv; }
        if (ik) { s.card.get(w, a.ik, ik); w += ik; }
    }
    if (w != pay.data() + pay.size()) throw std::logic_error("checkpoint payload size");
    CkptHead h{kCkptMagic, kCkptVersion, uint32_t(pos), uint32_t(s.opt.capacity), s.model_id, s.arith_id, pay.size(), 0};
    uint64_t x = Impl::fnv(0xcbf29ce484222325ull, &h, offsetof(CkptHead, hash));
    x = Impl::fnv(x, tokens, pos * 4);
    h.hash = Impl::fnv(x, pay.data(), pay.size());
    const std::string tmp = path + ".tmp";
    FILE* f = std::fopen(tmp.c_str(), "wb");
    if (!f) throw std::runtime_error("cannot write " + tmp);
    const bool ok = std::fwrite(&h, sizeof h, 1, f) == 1 && (pos == 0 || std::fwrite(tokens, 4, pos, f) == pos) &&
                    std::fwrite(pay.data(), 1, pay.size(), f) == pay.size() && std::fflush(f) == 0 && fsync(fileno(f)) == 0;
    if (std::fclose(f) != 0 || !ok) { std::remove(tmp.c_str()); throw std::runtime_error("cannot write " + tmp); }
    if (std::rename(tmp.c_str(), path.c_str()) != 0) throw std::runtime_error("cannot rename " + tmp);
}

int Session::checkpoint_position(const std::string& path) {
    FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) throw std::runtime_error("cannot read " + path);
    CkptHead h;
    const bool got = std::fread(&h, sizeof h, 1, f) == 1;
    std::fclose(f);
    if (!got || h.magic != kCkptMagic || h.version != kCkptVersion || h.pos > h.capacity)
        throw std::runtime_error("not a join checkpoint: " + path);
    return int(h.pos);
}

int Session::load(const std::string& path, const int* tokens, int count) {
    Impl& s = *impl_;
    FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) throw std::runtime_error("cannot read " + path);
    struct Closer { FILE* f; ~Closer() { std::fclose(f); } } closer{f};
    CkptHead h;
    if (std::fread(&h, sizeof h, 1, f) != 1) throw std::runtime_error("checkpoint without a header: " + path);
    if (h.magic != kCkptMagic || h.version != kCkptVersion) throw std::runtime_error("not a join checkpoint: " + path);
    // every bound before any allocation or state change
    if (h.capacity != uint32_t(s.opt.capacity) || h.pos > h.capacity || h.pos > uint32_t(count))
        throw std::runtime_error("checkpoint position or capacity does not fit this session: " + path);
    if (h.model != s.model_id) throw std::runtime_error("checkpoint of another model file: " + path);
    if (h.arith != s.arith_id) throw std::runtime_error("checkpoint made with other arithmetic options: " + path);
    const uint64_t pos = h.pos;
    if (h.payload != payload_bytes(pos)) throw std::runtime_error("checkpoint payload size wrong: " + path);
    if (std::fseek(f, 0, SEEK_END) != 0) throw std::runtime_error("cannot seek " + path);
    const long size = std::ftell(f);
    if (size < 0 || uint64_t(size) != sizeof h + pos * 4 + h.payload) throw std::runtime_error("checkpoint length wrong: " + path);
    std::fseek(f, long(sizeof h), SEEK_SET);
    if (s.cache.untouched() - int64_t(h.payload + pos * 4) < int64_t(8 * kGiB))
        throw std::runtime_error("memory floor: no room for the checkpoint buffer");
    std::vector<int32_t> tok(pos);
    std::vector<uint8_t> pay(h.payload);
    if ((pos && std::fread(tok.data(), 4, pos, f) != pos) || std::fread(pay.data(), 1, pay.size(), f) != pay.size())
        throw std::runtime_error("short checkpoint " + path);
    uint64_t x = Impl::fnv(0xcbf29ce484222325ull, &h, offsetof(CkptHead, hash));
    x = Impl::fnv(x, tok.data(), pos * 4);
    if (Impl::fnv(x, pay.data(), pay.size()) != h.hash) throw std::runtime_error("checkpoint corrupt (hash): " + path);
    for (uint64_t i = 0; i < pos; ++i)
        if (tok[i] < 0 || tok[i] != tokens[i]) throw std::runtime_error("checkpoint of another token prefix (position " + std::to_string(i) + "): " + path);
    reset();
    s.broken = true;   // until every copy below succeeded
    if (s.pools) s.pools->commit(int(pos), nullptr);   // rows below pos are written now: their loans come back first
    const uint8_t* r = pay.data();
    for (auto& st : s.rec) {
        s.card.put(st.conv, r, 16896ull * 3 * 4);
        r += 16896ull * 3 * 4;
        s.card.put(st.state, r, 24ull * 64 * 128 * 4);
        r += 24ull * 64 * 128 * 4;
    }
    for (auto& a : s.hist) {
        const uint64_t kv = pos * Dims::att_head * 2, ik = pos * Dims::idx_head * 2;
        if (kv) { s.card.put(a.k, r, kv); r += kv; s.card.put(a.v, r, kv); r += kv; }
        if (ik) { s.card.put(a.ik, r, ik); r += ik; }
    }
    s.card.sync();
    s.pos = int(pos);
    s.broken = false;
    return s.pos;
}


// The parts the prompt paths drive (join_parts.hpp). The host experts take the distinct picks of all rows at once, so
// the cache sees each expert once however many rows picked it.
namespace {
constexpr int kHostGroup = 512;
constexpr uint64_t kHostScratchRow = uint64_t(xp::kUsed) * xp::kHidBlocks * (sizeof(xp::BlockQ8) + sizeof(uint32_t));
}  // namespace

Parts Session::parts() {
    Impl& s = *impl_;
    Parts p;
    p.m = &s.m;
    p.card = &s.card;
    p.blocks = s.blocks.data();
    p.rec_of = s.rec_of.data();
    p.att_of = s.att_of.data();
    p.routed_of = s.routed_of.data();
    p.rec = s.rec.data();
    p.aw = s.aw.data();
    p.hist = s.hist.data();
    p.router_w = s.router_w.data();
    p.router_b = s.router_b.data();
    p.w_out = s.w_out;
    p.out_rows = Dims::vocab;   // the whole output matrix is on card 0 (a split output must set its rows here)
    p.head_read = s.head_read;
    p.out_norm = s.out_norm;
    p.home = s.home;
    p.aopt = s.aopt;
    p.pos = &s.pos;
    p.first_image = &s.first_image;
    p.broken = &s.broken;
    p.capacity = s.opt.capacity;
    p.device = s.opt.device;
    p.blocksum = s.opt.arith == kBlockSum;
    p.plain_card = s.opt.arith == kPlainCard;
    if (s.opt.prompt_device1) {
        p.prompt1 = [&s](int r, int rows, const int32_t* picks, const uint8_t* codes, uint16_t* homes) {
            return s.pools->prompt1(r, rows, picks, codes, homes);
        };
        p.wait1 = [&s] { s.pools->card1_wait(); };
    }
    if (s.opt.reuse_experts) {
        p.stage_cached = [&s](int r, int e, uint8_t* dst, const uint8_t*& source) {
            if ((source = s.cache.peek(r, e))) {
                ++s.cache.prompt_host;
                return true;
            }
            if (s.pools && s.pools->stage_resident(r, e, dst)) {
                ++s.cache.prompt_device;
                // Card 0 evicts its profile entries during promotions and
                // gives loans back to history. Keep a copy while space permits.
                if (xp::home_place(s.pools->placement().at(r, e)) == xp::Place::Card0 && s.cache.seed_count(1)) {
                    std::unique_ptr<uint8_t[]> buf(new uint8_t[xp::kExpertBytes]);
                    std::memcpy(buf.get(), dst, xp::kExpertBytes);
                    s.cache.seed(r, e, std::move(buf));
                }
                return true;
            }
            return false;
        };
        p.seed_count = [&s](size_t n) { return s.cache.seed_count(n); };
        p.seed_cached = [&s](int r, int e, std::unique_ptr<uint8_t[]> buf) {
            ++s.cache.prompt_disk;
            s.cache.seed(r, e, std::move(buf));
        };
    }
    p.reserve_history = [this](int n) { reserve_history(n); };
    p.trunk = s.opt.trunk;
    // Rows go in groups of at most 512 whose distinct experts the cache holds at once; a group that still does not fit
    // (the admission line can lower the budget meanwhile) is redone one row at a time. A row's results do not depend
    // on its group. The executor's scratch (hidden codes and their masks, 10 x 128 x 38 bytes a row) grows to the
    // largest group and stays: 512 rows keep it under 25 MiB, checked against the floor before it grows.
    p.host_experts = [&s](int r, const int32_t* picks, int rows, const xp::BlockQ8* codes, float* out) {
        auto group = [&s, r](const int32_t* pk, int n, const xp::BlockQ8* cd, float* o) {
            const xp::Work work = xp::assign(s.placement, r, pk, n);
            std::vector<int32_t> distinct(pk, pk + size_t(n) * xp::kUsed);
            std::sort(distinct.begin(), distinct.end());
            distinct.erase(std::unique(distinct.begin(), distinct.end()), distinct.end());
            try {
                s.cache.need(r, distinct.data(), int(distinct.size()), s.tier);
                s.cpu.run(work, s.tier, r, n, cd, nullptr, o, nullptr, s.xopt);
            } catch (...) {
                s.cache.forget_tier(r, distinct.data(), int(distinct.size()), s.tier);
                throw;
            }
            s.cache.forget_tier(r, distinct.data(), int(distinct.size()), s.tier);
        };
        auto at = [&](int i) {
            return std::make_tuple(picks + size_t(i) * xp::kUsed, codes + size_t(i) * xp::kInBlocks,
                                   out + size_t(i) * xp::kUsed * xp::kIn);
        };
        for (int i = 0; i < rows;) {
            const int cap = std::max(s.cache.slots(), int(xp::kUsed));
            std::vector<char> seen(xp::kExperts, 0);
            int distinct = 0, j = i;
            for (; j < rows && j - i < kHostGroup; ++j) {
                int add = 0;
                for (int k = 0; k < xp::kUsed; ++k) {
                    const int e = picks[size_t(j) * xp::kUsed + size_t(k)];
                    if (e >= 0 && e < xp::kExperts && !seen[size_t(e)]) {
                        seen[size_t(e)] = 1;
                        ++add;
                    }
                }
                if (j > i && distinct + add > cap) break;
                distinct += add;
            }
            const auto [pk, cd, o] = at(i);
            if (s.cache.untouched() - int64_t(uint64_t(j - i) * kHostScratchRow) < int64_t(8 * kGiB))
                throw std::runtime_error("join: below the owner's 8 GiB memory floor (host expert scratch)");
            try {
                group(pk, j - i, cd, o);
            } catch (const CacheFull&) {
                if (j - i == 1) throw;
                for (int k = i; k < j; ++k) {
                    const auto [pk1, cd1, o1] = at(k);
                    group(pk1, 1, cd1, o1);
                }
            }
            i = j;
        }
    };
    p.untouched = [&s] { return s.cache.untouched(); };
    p.count_ties = [&s](uint64_t n) { s.ties += n; };
    return p;
}

}  // namespace strata::nano::join
