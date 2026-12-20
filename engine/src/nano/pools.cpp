// Expert slots on both cards (pools.hpp). Host code; the kernels are step 5's (join_dev.cu launches them).
#include "pools.hpp"

#include <cuda_runtime_api.h>

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <deque>
#include <numeric>
#include <stdexcept>
#include <string>

namespace strata::nano::join {
namespace {

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) throw std::runtime_error(std::string("pools: ") + what + ": " + cudaGetErrorString(e));
}
constexpr uint32_t kProfMagic = 0x4652504eu;   // "NPRF"
constexpr uint32_t kProfVersion = 1;
constexpr uint64_t kSlot = xp::kExpertBytes;
constexpr uint64_t kHalf = xp::kMatrixBytes;
constexpr uint64_t kMargin = 256ull << 20;     // card memory left free beside the pools

// The catch of a pools entry that may make another card current for its copies (each sets card 0 back on its normal
// path): an error on the way (a failed transfer) must not leave card 1 current, since the session's later card-0
// launches after the failed step run on the current device. Called only inside a catch block: normal calls pay nothing.
[[noreturn]] void card0_rethrow(int dev0) {
    cudaSetDevice(dev0);
    throw;
}

// device memory with a check of the card's free memory first (a clear refusal instead of a failed launch later)
void* dmalloc(int dev, uint64_t bytes, const char* what) {
    ck(cudaSetDevice(dev), "cudaSetDevice");
    size_t fr = 0, tot = 0;
    ck(cudaMemGetInfo(&fr, &tot), "cudaMemGetInfo");
    if (bytes + kMargin > fr)
        throw std::runtime_error(std::string("pools: ") + what + " needs " + std::to_string(bytes >> 20) + " MiB on card " +
                                 std::to_string(dev) + ", " + std::to_string(fr >> 20) + " MiB free (256 MiB stay free)");
    void* p = nullptr;
    ck(cudaMalloc(&p, bytes ? bytes : 1), what);
    return p;
}

}  // namespace

// ------------------------------------------------------------------------------------------- host-only logic

Profile Profile::load(const std::string& path, int blocks) {
    FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) throw std::runtime_error("cannot read the profile " + path);
    uint32_t h[4] = {};
    Profile p(blocks);
    const bool ok = std::fread(h, sizeof h, 1, f) == 1 && h[0] == kProfMagic && h[1] == kProfVersion &&
                    h[2] == uint32_t(blocks) && h[3] == uint32_t(xp::kExperts) &&
                    std::fread(p.counts.data(), 8, p.counts.size(), f) == p.counts.size() && std::fgetc(f) == EOF;
    std::fclose(f);
    if (!ok) throw std::runtime_error("not a Nano expert profile of " + std::to_string(blocks) + " x 512: " + path);
    return p;
}

void Profile::save(const std::string& path) const {
    const std::string tmp = path + ".tmp";
    FILE* f = std::fopen(tmp.c_str(), "wb");
    if (!f) throw std::runtime_error("cannot write " + tmp);
    const uint32_t h[4] = {kProfMagic, kProfVersion, uint32_t(blocks), uint32_t(xp::kExperts)};
    const bool ok = std::fwrite(h, sizeof h, 1, f) == 1 && std::fwrite(counts.data(), 8, counts.size(), f) == counts.size() &&
                    std::fflush(f) == 0;
    if (std::fclose(f) != 0 || !ok) { std::remove(tmp.c_str()); throw std::runtime_error("cannot write " + tmp); }
    if (std::rename(tmp.c_str(), path.c_str()) != 0) throw std::runtime_error("cannot rename " + tmp);
}

std::vector<Pick> rank_profile(const Profile& p, int n0, int n1) {
    if (n0 < 0 || n1 < 0) throw std::invalid_argument("rank_profile: slot counts");
    std::vector<uint32_t> idx;
    for (uint32_t i = 0; i < p.counts.size(); ++i)
        if (p.counts[i]) idx.push_back(i);
    std::stable_sort(idx.begin(), idx.end(), [&](uint32_t a, uint32_t b) { return p.counts[a] > p.counts[b]; });
    std::vector<Pick> out;
    for (size_t k = 0; k < idx.size() && k < size_t(n0) + size_t(n1); ++k)
        out.push_back(Pick{int(idx[k] / xp::kExperts), int(idx[k] % xp::kExperts), k < size_t(n0) ? 0 : 1});
    return out;
}

std::vector<Loan> plan_loans(int capacity, int att_blocks) {
    std::vector<Loan> out;
    if (capacity < 0 || att_blocks < 0) throw std::invalid_argument("plan_loans");
    for (int a = 0; a < att_blocks; ++a)
        for (int pl = 0; pl < 3; ++pl) {
            const uint64_t rb = kPlaneRowBytes[pl], total = uint64_t(capacity) * rb;
            for (uint64_t j = 1; j * kSlot <= total; ++j) {
                const uint64_t off = total - j * kSlot;
                if (off % rb) throw std::logic_error("plan_loans: a slot is not a whole number of rows");
                out.push_back(Loan{a, pl, int(off / rb), off});
            }
        }
    return out;
}

// --------------------------------------------------------------------------------------------- the pools

struct Pools::Impl {
    PoolOptions o;
    int routed = 0;
    Bytes bytes;
    Read read;
    xp::Placement pl;
    struct Card {
        int dev = -1;
        int arena = 0, lent = 0, halves = 0;
        uint8_t *arena_mem = nullptr, *half_mem = nullptr;
        const uint8_t** ptr_d = nullptr;
        const uint8_t** hptr_d = nullptr;
        std::vector<const uint8_t*> ptr_h, hptr_h;
        uint16_t* homes_d = nullptr;
        cudaStream_t copy = nullptr, work = nullptr;
        std::vector<int32_t> owner;     // slot -> key (r * 512 + e) its home names, or -1
        std::vector<int32_t> content;   // slot -> key of the bytes it holds, or -1
        std::vector<char> pending;      // an upload into the slot is queued or in flight
        int slots() const { return arena + lent; }
    } c[2];
    std::vector<Loan> loans;            // loan i is card 0's slot arena + i
    std::vector<char> lvalid;
    int reserved = 0;                   // reclaim()'s watermark: no loan below it until unreserve
    bool lend_on = true;                // set_lending
    uint16_t* homes_h = nullptr;        // pinned mirror of the placement (the copies' source)
    cudaEvent_t homes_ev[2] = {nullptr, nullptr};
    bool dirty = false;
    // card 0 scratch for its own experts
    uint8_t *x_hid = nullptr, *x_half = nullptr;
    float* x_out = nullptr;
    uint32_t* xdone_h = nullptr;
    // card 1
    dev::Card1Packet* c1 = nullptr;     // pinned, portable, mapped (UVA: one address on every device and the host)
    int32_t* d1_picks = nullptr;
    uint8_t *d1_codes = nullptr, *d1_hid = nullptr, *d1_half = nullptr;
    float* d1_out = nullptr;
    // Separate from the token packets. A larger tile simply stages all
    // experts on card 0. No second arena of expert weights is needed.
    struct Prompt {
        static constexpr int rows = Pools::kPromptRows;
        uint16_t* home = nullptr;
        int32_t* picks = nullptr;
        uint8_t *codes = nullptr, *hid = nullptr;
        float* out = nullptr;
    } remote, mirror;
    struct Disp {
        int32_t picks[xp::kUsed];
        uint8_t codes[xp::kInCodeBytes];
    };
    Disp* disp = nullptr;               // pinned [routed]
    // promotion
    Crf crf;
    uint64_t tok = 1;
    std::vector<uint32_t> misses;       // keys that missed in the current token
    std::vector<char> pend_key;         // key -> an upload of it is queued or in flight
    std::vector<uint64_t> counts;
    struct Job {
        int card = 0, slot = 0, r = 0, e = 0;
        cudaEvent_t ev = nullptr;
        bool cancel = false;
    };
    std::deque<Job> queue;
    std::vector<Job> inflight;
    struct Stage {   // a pinned upload buffer; ev[k]: its last copy to card k (events belong to one device)
        uint8_t* buf = nullptr;
        cudaEvent_t ev[2] = {nullptr, nullptr};
        int card = -1;   // the card of the copy in flight, -1: free
        cudaError_t query() const { return card < 0 ? cudaSuccess : cudaEventQuery(ev[card]); }
        void wait() { if (card >= 0) ck(cudaEventSynchronize(ev[card]), "staging"); card = -1; }
    };
    std::vector<Stage> stage;
    std::vector<void*> host_allocs;
    Stats st;
    std::function<bool()> guard;
    int fault = 0, fault_hit = 0;       // inject(): the armed fault, the one that fired
    cudaError_t fire() {                // the armed fault fires once: the error its call reports
        fault_hit = fault;
        fault = 0;
        return cudaErrorInvalidValue;
    }

    Impl(int r, const PoolOptions& opt) : o(opt), routed(r), pl(r), crf(r) {}

    void* host(size_t bytes, unsigned flags) {
        void* p = nullptr;
        ck(cudaHostAlloc(&p, bytes, flags), "cudaHostAlloc");
        host_allocs.push_back(p);
        std::memset(p, 0, bytes);
        return p;
    }
    static int32_t key(int r, int e) { return r * xp::kExperts + e; }
    xp::Home home_of(int card, int slot) const {
        return xp::make_home(card == 0 ? xp::Place::Card0 : xp::Place::Card1, slot);
    }
    void dev0() const { ck(cudaSetDevice(o.device0), "cudaSetDevice"); }
    // a slot that may take a new expert now
    bool usable(int card, int s) const {
        const Card& k = c[card];
        if (k.owner[size_t(s)] >= 0 || k.pending[size_t(s)]) return false;
        return s < k.arena || lvalid[size_t(s - k.arena)];
    }
    int take_back(int upto);
    void evict(int card, int s) {
        Card& k = c[card];
        const int32_t kk = k.owner[size_t(s)];
        if (kk < 0) return;
        pl.set(kk / xp::kExperts, kk % xp::kExperts, xp::make_home(xp::Place::Host));
        k.owner[size_t(s)] = -1;
        dirty = true;
    }
    // copies one expert's bytes into slot s of card `card` (synchronous: initial placement, set_placement)
    void upload_now(int card, int s, int r, int e) {
        Stage& sg = stage[0];
        sg.wait();
        if (const uint8_t* src = bytes(r, e)) std::memcpy(sg.buf, src, kSlot);
        else { read(r, e, sg.buf); ++st.file_reads; }
        ck(cudaSetDevice(c[card].dev), "cudaSetDevice");
        ck(cudaMemcpy(const_cast<uint8_t*>(c[card].ptr_h[size_t(s)]), sg.buf, kSlot, cudaMemcpyHostToDevice), "upload");
        c[card].content[size_t(s)] = key(r, e);
        ++st.uploads;
        st.upload_bytes += kSlot;
        dev0();
    }
    void flush(void* stream0) {
        if (!dirty) return;
        for (cudaEvent_t ev : homes_ev)
            if (ev) ck(cudaEventSynchronize(ev), "home table copy");   // the mirror is the copies' source
        std::memcpy(homes_h, pl.table().data(), size_t(routed) * xp::kExperts * 2);
        for (int k = 0; k < 2; ++k) {
            if (c[k].dev < 0) continue;
            ck(cudaSetDevice(c[k].dev), "cudaSetDevice");
            cudaStream_t s = k == 0 ? static_cast<cudaStream_t>(stream0) : c[1].work;
            ck(cudaMemcpyAsync(c[k].homes_d, homes_h, size_t(routed) * xp::kExperts * 2, cudaMemcpyHostToDevice, s), "home table");
            ck(cudaEventRecord(homes_ev[k], s), "home table event");
        }
        dev0();
        dirty = false;
    }
    void cancel_slot(int card, int s) {   // a queued or in-flight upload into slot s is dropped (and awaited)
        Card& k = c[card];
        if (!k.pending[size_t(s)]) return;
        for (Job& j : queue)
            if (j.card == card && j.slot == s && !j.cancel) { j.cancel = true; pend_key[size_t(key(j.r, j.e))] = 0; }
        for (Job& j : inflight)
            if (j.card == card && j.slot == s && !j.cancel) {
                ck(cudaEventSynchronize(j.ev), "upload");
                j.cancel = true;
                pend_key[size_t(key(j.r, j.e))] = 0;
            }
        k.pending[size_t(s)] = 0;
        k.owner[size_t(s)] = -1;
        k.content[size_t(s)] = -1;
    }
};

Pools::Pools(int routed, const PoolOptions& o, Bytes bytes, Read read) : impl_(new Impl(routed, o)) {
    Impl& m = *impl_;
    m.bytes = std::move(bytes);
    m.read = std::move(read);
    if (o.plain && (o.half0 || o.half1)) throw std::invalid_argument("pools: plain-card requires full slots");
    if (o.slots0 < 0 || o.slots1 < 0 || o.half0 < 0 || o.half1 < 0 || o.slots0 > xp::kSlotLimit || o.slots1 > xp::kSlotLimit ||
        o.half0 > xp::kSlotLimit || o.half1 > xp::kSlotLimit || o.promote0 < 0 || o.promote1 < 0 || o.staging < 1 || o.lend_margin < 1)
        throw std::invalid_argument("pools: options out of range");
    if ((o.slots1 || o.half1 || o.promote1) && o.device1 < 0) throw std::invalid_argument("pools: card 1 slots without a card 1 device");
    if (o.device1 >= 0 && o.device1 == o.device0) throw std::invalid_argument("pools: card 1 must be another device");
    m.pend_key.assign(size_t(routed) * xp::kExperts, 0);
    m.counts.assign(size_t(routed) * xp::kExperts, 0);
    const size_t table = size_t(routed) * xp::kExperts * 2;
    m.homes_h = static_cast<uint16_t*>(m.host(table, cudaHostAllocPortable));
    for (int k = 0; k < 2; ++k) {
        Impl::Card& cd = m.c[k];
        cd.dev = k == 0 ? o.device0 : (o.slots1 || o.half1 ? o.device1 : -1);
        if (cd.dev < 0) continue;
        cd.arena = k == 0 ? o.slots0 : o.slots1;
        cd.halves = k == 0 ? o.half0 : o.half1;
        cd.arena_mem = static_cast<uint8_t*>(dmalloc(cd.dev, uint64_t(cd.arena) * kSlot, "the expert slots"));
        cd.half_mem = static_cast<uint8_t*>(dmalloc(cd.dev, uint64_t(cd.halves) * kHalf, "the half slots"));
        cd.homes_d = static_cast<uint16_t*>(dmalloc(cd.dev, table, "the home tables"));
        ck(cudaMemset(cd.homes_d, 0, table), "home tables");   // every expert on the host
        for (int s = 0; s < cd.arena; ++s) cd.ptr_h.push_back(cd.arena_mem + uint64_t(s) * kSlot);
        for (int s = 0; s < cd.halves; ++s) cd.hptr_h.push_back(cd.half_mem + uint64_t(s) * kHalf);
        cd.hptr_d = static_cast<const uint8_t**>(dmalloc(cd.dev, (cd.hptr_h.size() + 1) * sizeof(void*), "the half slot table"));
        if (!cd.hptr_h.empty())
            ck(cudaMemcpy(cd.hptr_d, cd.hptr_h.data(), cd.hptr_h.size() * sizeof(void*), cudaMemcpyHostToDevice), "half slot table");
        ck(cudaStreamCreateWithFlags(&cd.copy, cudaStreamNonBlocking), "copy stream");
        if (k == 1) ck(cudaStreamCreateWithFlags(&cd.work, cudaStreamNonBlocking), "card 1 stream");
        ck(cudaEventCreateWithFlags(&m.homes_ev[k], cudaEventDisableTiming), "event");
        cd.owner.assign(size_t(cd.arena), -1);
        cd.content.assign(size_t(cd.arena), -1);
        cd.pending.assign(size_t(cd.arena), 0);
    }
    // the arena's table (card 0's lent slots are appended by add_loans)
    for (int k = 0; k < 2; ++k) {
        Impl::Card& cd = m.c[k];
        if (cd.dev < 0) continue;
        if (k == 1 || !o.lend) {
            cd.ptr_d = static_cast<const uint8_t**>(dmalloc(cd.dev, (cd.ptr_h.size() + 1) * sizeof(void*), "the slot table"));
            if (!cd.ptr_h.empty())
                ck(cudaMemcpy(cd.ptr_d, cd.ptr_h.data(), cd.ptr_h.size() * sizeof(void*), cudaMemcpyHostToDevice), "slot table");
        }
    }
    // card 0's scratch for its own experts
    m.x_hid = static_cast<uint8_t*>(dmalloc(o.device0, size_t(xp::kUsed) * xp::kHidCodeBytes, "expert scratch"));
    m.x_half = static_cast<uint8_t*>(dmalloc(o.device0, size_t(xp::kUsed) * xp::kHidCodeBytes, "expert scratch"));
    m.x_out = static_cast<float*>(dmalloc(o.device0, size_t(routed) * xp::kUsed * xp::kIn * 4, "expert results"));
    m.xdone_h = static_cast<uint32_t*>(m.host(size_t(routed) * 4, cudaHostAllocMapped | cudaHostAllocPortable));
    if (m.c[1].dev >= 0) {
        const int d1 = m.c[1].dev;
        m.c1 = static_cast<dev::Card1Packet*>(m.host(sizeof(dev::Card1Packet) * size_t(routed), cudaHostAllocMapped | cudaHostAllocPortable));
        void* dp = nullptr;
        ck(cudaSetDevice(d1), "cudaSetDevice");
        ck(cudaHostGetDevicePointer(&dp, m.c1, 0), "card 1 packets");
        if (dp != m.c1) throw std::runtime_error("pools: mapped host memory without unified addressing");
        m.disp = static_cast<Impl::Disp*>(m.host(sizeof(Impl::Disp) * size_t(routed), cudaHostAllocPortable));
        m.d1_picks = static_cast<int32_t*>(dmalloc(d1, xp::kUsed * 4, "card 1 picks"));
        m.d1_codes = static_cast<uint8_t*>(dmalloc(d1, xp::kInCodeBytes, "card 1 codes"));
        m.d1_hid = static_cast<uint8_t*>(dmalloc(d1, size_t(xp::kUsed) * xp::kHidCodeBytes, "card 1 scratch"));
        m.d1_half = static_cast<uint8_t*>(dmalloc(d1, size_t(xp::kUsed) * xp::kHidCodeBytes, "card 1 scratch"));
        m.d1_out = static_cast<float*>(dmalloc(d1, size_t(xp::kUsed) * xp::kIn * 4, "card 1 results"));
    }
    void* dp = nullptr;
    m.dev0();
    ck(cudaHostGetDevicePointer(&dp, m.xdone_h, 0), "x_done");
    if (dp != m.xdone_h) throw std::runtime_error("pools: mapped host memory without unified addressing");
    m.stage.resize(size_t(o.staging));
    for (auto& s : m.stage) {
        s.buf = static_cast<uint8_t*>(m.host(kSlot, cudaHostAllocPortable));
        for (int k = 0; k < 2; ++k) {
            if (m.c[k].dev < 0) continue;
            ck(cudaSetDevice(m.c[k].dev), "cudaSetDevice");
            ck(cudaEventCreateWithFlags(&s.ev[k], cudaEventDisableTiming), "event");
        }
    }
    m.dev0();
}

Pools::~Pools() {
    Impl& m = *impl_;
    for (int k = 0; k < 2; ++k) {
        Impl::Card& cd = m.c[k];
        if (cd.dev < 0) continue;
        cudaSetDevice(cd.dev);
        if (cd.copy) cudaStreamSynchronize(cd.copy);
        if (cd.work) cudaStreamSynchronize(cd.work);
    }
    for (auto& j : m.inflight) if (j.ev) cudaEventDestroy(j.ev);
    for (auto& s : m.stage)
        for (cudaEvent_t ev : s.ev) if (ev) cudaEventDestroy(ev);
    for (cudaEvent_t ev : m.homes_ev) if (ev) cudaEventDestroy(ev);
    for (int k = 0; k < 2; ++k) {
        Impl::Card& cd = m.c[k];
        if (cd.dev < 0) continue;
        cudaSetDevice(cd.dev);
        void* ps[] = {cd.arena_mem, cd.half_mem, cd.ptr_d, cd.hptr_d, cd.homes_d};
        for (void* p : ps) if (p) cudaFree(p);
        if (cd.copy) cudaStreamDestroy(cd.copy);
        if (cd.work) cudaStreamDestroy(cd.work);
    }
    if (m.c[1].dev >= 0) {
        cudaSetDevice(m.c[1].dev);
        void* ps[] = {m.d1_picks, m.d1_codes, m.d1_hid, m.d1_half, m.d1_out,
                      m.remote.home, m.remote.picks, m.remote.codes, m.remote.hid, m.remote.out};
        for (void* p : ps) if (p) cudaFree(p);
    }
    cudaSetDevice(m.o.device0);
    void* ps[] = {m.x_hid, m.x_half, m.x_out};
    for (void* p : ps) if (p) cudaFree(p);
    for (void* p : m.host_allocs) cudaFreeHost(p);
}

const PoolOptions& Pools::options() const { return impl_->o; }
bool Pools::card1() const { return impl_->c[1].dev >= 0; }
bool Pools::any() const {
    const Impl& m = *impl_;
    return m.c[0].slots() + m.c[0].halves + (m.c[1].dev >= 0 ? m.c[1].slots() + m.c[1].halves : 0) > 0;
}

void Pools::add_loans(const std::vector<Loan>& loans, const std::vector<uint8_t*>& base) {
    Impl& m = *impl_;
    if (!m.o.lend) throw std::logic_error("pools: loans without lending");
    if (m.c[0].ptr_d) throw std::logic_error("pools: loans added twice");
    Impl::Card& cd = m.c[0];
    if (cd.arena + loans.size() > size_t(xp::kSlotLimit)) throw std::runtime_error("pools: more slots than a home can name");
    for (const Loan& l : loans) {
        const size_t i = size_t(l.att) * 3 + size_t(l.plane);
        if (i >= base.size() || !base[i]) throw std::invalid_argument("pools: a loan of an unknown plane");
        const uint8_t* p = base[i] + l.offset;
        if (reinterpret_cast<uintptr_t>(p) % 16) throw std::logic_error("pools: a lent slot is not 16-byte aligned");
        cd.ptr_h.push_back(p);
    }
    m.loans = loans;
    m.lvalid.assign(loans.size(), 0);
    cd.lent = int(loans.size());
    cd.owner.resize(size_t(cd.slots()), -1);
    cd.content.resize(size_t(cd.slots()), -1);
    cd.pending.resize(size_t(cd.slots()), 0);
    cd.ptr_d = static_cast<const uint8_t**>(dmalloc(cd.dev, (cd.ptr_h.size() + 1) * sizeof(void*), "the slot table"));
    if (!cd.ptr_h.empty())
        ck(cudaMemcpy(cd.ptr_d, cd.ptr_h.data(), cd.ptr_h.size() * sizeof(void*), cudaMemcpyHostToDevice), "slot table");
}

void Pools::initial(const Profile& p, int pos) try {
    Impl& m = *impl_;
    if (p.blocks != m.routed) throw std::invalid_argument("pools: the profile's block count");
    for (size_t i = 0; i < m.loans.size(); ++i)
        m.lvalid[i] = m.lend_on && m.loans[i].first >= pos + m.o.lend_margin && m.loans[i].first >= m.reserved;
    int n0 = 0;
    for (int s = 0; s < m.c[0].slots(); ++s) n0 += m.usable(0, s);
    const int n1 = m.c[1].dev >= 0 ? m.c[1].arena : 0;
    int next[2] = {0, 0};
    for (const Pick& pk : rank_profile(p, n0, n1)) {
        Impl::Card& cd = m.c[pk.card];
        if (m.pl.at(pk.r, pk.e) != xp::make_home(xp::Place::Host)) continue;
        while (next[pk.card] < cd.slots() && !m.usable(pk.card, next[pk.card])) ++next[pk.card];
        if (next[pk.card] >= cd.slots()) continue;
        const int s = next[pk.card]++;
        if (cd.content[size_t(s)] != Impl::key(pk.r, pk.e)) m.upload_now(pk.card, s, pk.r, pk.e);
        cd.owner[size_t(s)] = Impl::key(pk.r, pk.e);
        m.pl.set(pk.r, pk.e, m.home_of(pk.card, s));
        m.dirty = true;
    }
    m.flush(nullptr);
    m.dev0();
    ck(cudaDeviceSynchronize(), "initial placement");
} catch (...) {
    card0_rethrow(impl_->o.device0);
}

int Pools::reclaim(int upto) {
    impl_->reserved = std::max(impl_->reserved, upto);
    return impl_->take_back(upto);
}

// every loan starting below `upto` back to the history (its residents go home to the host); the reservation
// watermark is the history writers' (reclaim), not lending's on/off switch
int Pools::Impl::take_back(int upto) {
    Impl& m = *this;
    int n = 0;
    for (size_t i = 0; i < m.loans.size(); ++i) {
        if (!m.lvalid[i] || m.loans[i].first >= upto) continue;
        const int s = m.c[0].arena + int(i);
        m.cancel_slot(0, s);
        if (m.fault == kTakeBackFail) ck(m.fire(), "upload");   // T11: the loan's transfer failed while taken back
        m.evict(0, s);
        m.c[0].content[size_t(s)] = -1;   // rows will be written over it
        m.lvalid[i] = 0;
        ++n;
        ++m.st.loans_taken_back;
    }
    return n;
}

void Pools::unreserve() { impl_->reserved = 0; }

int Pools::lent_floor(int att, int plane, int capacity) const {
    const Impl& m = *impl_;
    int f = capacity;
    for (size_t i = 0; i < m.loans.size(); ++i)
        if (m.lvalid[i] && m.loans[i].att == att && m.loans[i].plane == plane) f = std::min(f, m.loans[i].first);
    return f;
}

void Pools::commit(int p, void* stream0) try {
    Impl& m = *impl_;
    if (m.o.lend) {
        if (m.lend_on) reclaim(p + 1);   // the step at p writes row p
        else m.take_back(1 << 30);
        for (size_t i = 0; m.lend_on && i < m.loans.size(); ++i)
            if (!m.lvalid[i] && m.loans[i].first >= p + m.o.lend_margin && m.loans[i].first >= m.reserved) m.lvalid[i] = 1;
    }
    for (size_t i = 0; i < m.inflight.size();) {
        Impl::Job& j = m.inflight[i];
        cudaError_t q = j.cancel ? cudaSuccess : cudaEventQuery(j.ev);
        if (q == cudaErrorNotReady) { ++i; continue; }
        ck(q, "upload");
        if (!j.cancel) {
            Impl::Card& cd = m.c[j.card];
            cd.pending[size_t(j.slot)] = 0;
            cd.content[size_t(j.slot)] = Impl::key(j.r, j.e);
            m.pend_key[size_t(Impl::key(j.r, j.e))] = 0;
            if (cd.owner[size_t(j.slot)] != Impl::key(j.r, j.e)) throw std::logic_error("pools: an upload's slot changed owner");
            m.pl.set(j.r, j.e, m.home_of(j.card, j.slot));
            m.dirty = true;
            ++m.st.uploads;
            m.st.upload_bytes += kSlot;
        }
        cudaEventDestroy(j.ev);
        m.inflight.erase(m.inflight.begin() + std::ptrdiff_t(i));
    }
    m.flush(stream0);
} catch (...) {
    card0_rethrow(impl_->o.device0);
}

void Pools::observe(int r, const int32_t* picks, int n) {
    Impl& m = *impl_;
    for (int k = 0; k < n; ++k) {
        const int e = picks[k];
        if (e < 0 || e >= xp::kExperts) throw std::out_of_range("pools: pick outside 0..511");
        const size_t i = size_t(Impl::key(r, e));
        ++m.counts[i];
        m.crf.touch(i, m.tok);
        const xp::Place pl = xp::home_place(m.pl.at(r, e));
        if (pl == xp::Place::Card0) ++m.st.hits0;
        else if (pl == xp::Place::Card1) ++m.st.hits1;
        else {
            pl == xp::Place::Half ? ++m.st.half_hits : ++m.st.misses;
            if (pl == xp::Place::Host) m.misses.push_back(uint32_t(i));
        }
    }
}

void Pools::select() {
    Impl& m = *impl_;
    const uint64_t t = m.tok++;
    std::vector<uint32_t> cand;
    cand.swap(m.misses);
    if (!m.o.promote0 && !m.o.promote1) return;
    if (m.guard && !m.guard()) { ++m.st.skipped_by_guard; return; }
    std::sort(cand.begin(), cand.end());
    cand.erase(std::unique(cand.begin(), cand.end()), cand.end());
    cand.erase(std::remove_if(cand.begin(), cand.end(), [&](uint32_t k) { return m.pend_key[k] != 0; }), cand.end());
    std::stable_sort(cand.begin(), cand.end(), [&](uint32_t a, uint32_t b) { return m.crf.value(a, t) > m.crf.value(b, t); });
    size_t ci = 0;
    for (int card = 0; card < 2 && ci < cand.size(); ++card) {
        Impl::Card& cd = m.c[card];
        int budget = card == 0 ? m.o.promote0 : m.o.promote1;
        if (cd.dev < 0 || !budget || !cd.slots()) continue;
        std::vector<int> fr;
        std::vector<std::pair<double, int>> res;
        for (int s = cd.slots() - 1; s >= 0; --s) {
            if (m.usable(card, s)) fr.push_back(s);
            else if (cd.owner[size_t(s)] >= 0 && !cd.pending[size_t(s)]) res.emplace_back(m.crf.value(size_t(cd.owner[size_t(s)]), t), s);
        }
        const size_t want = std::min(res.size(), size_t(budget));
        std::partial_sort(res.begin(), res.begin() + std::ptrdiff_t(want), res.end());
        size_t vi = 0;
        while (budget > 0 && ci < cand.size()) {
            const uint32_t k = cand[ci];
            int s;
            if (!fr.empty()) {
                s = fr.back();
                fr.pop_back();
            } else {
                if (vi >= want || m.crf.value(k, t) <= res[vi].first) break;
                s = res[vi++].second;
                m.evict(card, s);
                ++m.st.evictions;
            }
            cd.owner[size_t(s)] = int32_t(k);
            cd.pending[size_t(s)] = 1;
            m.pend_key[k] = 1;
            m.queue.push_back(Impl::Job{card, s, int(k) / xp::kExperts, int(k) % xp::kExperts});
            ++m.st.promotions;
            ++ci;
            --budget;
        }
    }
}

bool Pools::pump(const std::function<bool()>& more) try {
    Impl& m = *impl_;
    while (!m.queue.empty() && more()) {
        Impl::Job j = m.queue.front();
        if (j.cancel) { m.queue.pop_front(); continue; }
        Impl::Stage* sg = nullptr;
        for (auto& s : m.stage) {
            const cudaError_t q = s.query();
            if (q == cudaSuccess) { s.card = -1; sg = &s; break; }
            if (q != cudaErrorNotReady) ck(q, "staging");
        }
        if (!sg) return false;   // every staging buffer still in flight
        if (const uint8_t* src = m.bytes(j.r, j.e)) std::memcpy(sg->buf, src, kSlot);
        else { m.read(j.r, j.e, sg->buf); ++m.st.file_reads; }
        Impl::Card& cd = m.c[j.card];
        ck(cudaSetDevice(cd.dev), "cudaSetDevice");
        ck(cudaEventCreateWithFlags(&j.ev, cudaEventDisableTiming), "event");
        try {
            ck(cudaMemcpyAsync(const_cast<uint8_t*>(cd.ptr_h[size_t(j.slot)]), sg->buf, kSlot,
                               cudaMemcpyHostToDevice, cd.copy), "upload");
            // Inject T11 after enqueue so the error path really has a copy to drain.
            ck(m.fault == kUploadFail ? m.fire() : cudaEventRecord(j.ev, cd.copy), "upload");
            ck(cudaEventRecord(sg->ev[j.card], cd.copy), "event");
            m.dev0();
            m.inflight.push_back(j);
        } catch (...) {
            // Neither the slot nor the pinned source may be reused while a
            // copy without a tracking event is outstanding. Leave the job
            // queued for retry or cancellation, with no published home.
            cudaSetDevice(cd.dev);
            cudaStreamSynchronize(cd.copy);
            cudaEventDestroy(j.ev);
            throw;
        }
        sg->card = j.card;
        m.queue.pop_front();
    }
    return m.queue.empty();
} catch (...) {
    card0_rethrow(impl_->o.device0);
}

bool Pools::idle() const { return impl_->queue.empty(); }

void Pools::drain() {
    Impl& m = *impl_;
    while (!pump([] { return true; })) {
        for (auto& s : m.stage) s.wait();
    }
    for (auto& j : m.inflight) if (!j.cancel) ck(cudaEventSynchronize(j.ev), "upload");
}

const xp::Placement& Pools::placement() const { return impl_->pl; }

void Pools::set_placement(const xp::Placement& np) try {
    Impl& m = *impl_;
    if (np.blocks() != m.routed) throw std::invalid_argument("pools: placement block count");
    drain();
    for (int k = 0; k < 2; ++k)
        for (int s = 0; s < m.c[k].slots(); ++s) m.cancel_slot(k, s);
    for (auto& j : m.inflight) cudaEventDestroy(j.ev);   // all awaited and cancelled above
    m.inflight.clear();
    m.queue.clear();
    std::fill(m.pend_key.begin(), m.pend_key.end(), 0);
    const int full[2] = {m.c[0].slots(), m.c[1].dev >= 0 ? m.c[1].slots() : 0};
    const int half[2] = {m.c[0].halves, m.c[1].dev >= 0 ? m.c[1].halves : 0};
    np.validate(full[0], full[1], half[0], half[1]);
    for (int k = 0; k < 2; ++k) std::fill(m.c[k].owner.begin(), m.c[k].owner.end(), -1);
    std::vector<int32_t> hcontent[2];
    for (int r = 0; r < m.routed; ++r)
        for (int e = 0; e < xp::kExperts; ++e) {
            const xp::Home h = np.at(r, e);
            const xp::Place p = xp::home_place(h);
            if (p == xp::Place::Host) continue;
            const int s = xp::home_slot(h);
            if (p == xp::Place::Half) {   // half slots: up matrix only, uploaded every time (tests)
                const int card = xp::home_half_card(h);
                std::vector<uint8_t> buf(kSlot);
                if (const uint8_t* src = m.bytes(r, e)) std::memcpy(buf.data(), src, kSlot);
                else { m.read(r, e, buf.data()); ++m.st.file_reads; }
                ck(cudaSetDevice(m.c[card].dev), "cudaSetDevice");
                ck(cudaMemcpy(const_cast<uint8_t*>(m.c[card].hptr_h[size_t(s)]), buf.data(), kHalf, cudaMemcpyHostToDevice), "half upload");
                m.dev0();
                continue;
            }
            const int card = p == xp::Place::Card0 ? 0 : 1;
            if (s >= m.c[card].arena && !m.lvalid[size_t(s - m.c[card].arena)])
                throw std::invalid_argument("pools: a placement names a lent slot that is not lent now");
            if (m.c[card].content[size_t(s)] != Impl::key(r, e)) m.upload_now(card, s, r, e);
            m.c[card].owner[size_t(s)] = Impl::key(r, e);
        }
    m.pl = np;
    m.dirty = true;
    m.flush(nullptr);
    m.dev0();
    ck(cudaDeviceSynchronize(), "placement");
} catch (...) {
    card0_rethrow(impl_->o.device0);
}

void Pools::enable_prompt1() try {
    Impl& m = *impl_;
    const int d = m.c[1].dev;
    if (d < 0 || !m.o.plain || !m.c[1].arena || m.remote.out)
        throw std::invalid_argument("pools: prompt card 1 needs plain-card slots");
    constexpr size_t n = Impl::Prompt::rows, pairs = n * xp::kUsed;
    auto& a = m.remote;
    auto& h = m.mirror;
    a.home = static_cast<uint16_t*>(dmalloc(d, xp::kExperts * 2, "prompt homes"));
    a.picks = static_cast<int32_t*>(dmalloc(d, pairs * 4, "prompt picks"));
    a.codes = static_cast<uint8_t*>(dmalloc(d, n * xp::kInCodeBytes, "prompt codes"));
    a.hid = static_cast<uint8_t*>(dmalloc(d, pairs * xp::kHidCodeBytes, "prompt scratch"));
    a.out = static_cast<float*>(dmalloc(d, pairs * xp::kIn * 4, "prompt results"));
    h.home = static_cast<uint16_t*>(m.host(xp::kExperts * 2, cudaHostAllocPortable));
    h.picks = static_cast<int32_t*>(m.host(pairs * 4, cudaHostAllocPortable));
    h.codes = static_cast<uint8_t*>(m.host(n * xp::kInCodeBytes, cudaHostAllocPortable));
    h.out = static_cast<float*>(m.host(pairs * xp::kIn * 4, cudaHostAllocPortable));
    m.dev0();
} catch (...) {
    card0_rethrow(impl_->o.device0);
}

const float* Pools::prompt1(int r, int rows, const int32_t* picks, const uint8_t* codes0, uint16_t* homes) try {
    Impl& m = *impl_;
    auto& a = m.remote;
    auto& h = m.mirror;
    if (!a.out || rows < 1 || rows > Impl::Prompt::rows) return nullptr;
    const auto& c = m.c[1];
    // Use the committed host placement. The decode tables may still reflect
    // an eviction whose replacement has not finished uploading.
    for (int e = 0; e < xp::kExperts; ++e) {
        homes[e] = xp::make_home(xp::Place::Host);
        const auto place = m.pl.at(r, e);
        if (xp::home_place(place) != xp::Place::Card1) continue;
        const int s = xp::home_slot(place);
        const int key = Impl::key(r, e);
        if (s >= 0 && s < c.arena && !c.pending[s] && c.owner[s] == key && c.content[s] == key)
            homes[e] = place;
    }
    const size_t pairs = size_t(rows) * xp::kUsed;
    uint64_t hits = 0;
    for (size_t i = 0; i < pairs; ++i) {
        if (picks[i] < 0 || picks[i] >= xp::kExperts) throw std::out_of_range("prompt: card 1 pick");
        hits += xp::home_place(homes[picks[i]]) == xp::Place::Card1;
    }
    if (!hits) return nullptr;
    const size_t bytes = size_t(rows) * xp::kInCodeBytes;
    std::memcpy(h.picks, picks, pairs * 4);
    std::memcpy(h.home, homes, xp::kExperts * 2);
    ck(cudaMemcpy(h.codes, codes0, bytes, cudaMemcpyDeviceToHost), "prompt codes from card 0");
    ck(cudaSetDevice(c.dev), "prompt card 1");
    ck(cudaMemcpyAsync(a.codes, h.codes, bytes, cudaMemcpyHostToDevice, c.work), "prompt codes");
    ck(cudaMemcpyAsync(a.home, h.home, xp::kExperts * 2, cudaMemcpyHostToDevice, c.work), "prompt homes");
    ck(m.fault == kCard1Fail ? m.fire() : cudaMemcpyAsync(a.picks, h.picks, pairs * 4, cudaMemcpyHostToDevice, c.work),
       "prompt card 1 picks");
    dev::experts(bank(1), a.home, a.picks, rows, a.codes, a.hid, nullptr, a.out, c.work, true);
    ck(cudaMemcpyAsync(h.out, a.out, pairs * xp::kIn * 4, cudaMemcpyDeviceToHost, c.work), "prompt results");
    m.dev0();
    m.st.prompt1_pairs += hits;
    return h.out;
} catch (...) {
    if (impl_->remote.out) cudaStreamSynchronize(impl_->c[1].work);
    card0_rethrow(impl_->o.device0);
}

bool Pools::stage_resident(int r, int e, uint8_t* dst) try {
    Impl& m = *impl_;
    const auto home = m.pl.at(r, e);
    const auto place = xp::home_place(home);
    if (place != xp::Place::Card0 && place != xp::Place::Card1) return false;
    const int card = place == xp::Place::Card0 ? 0 : 1;
    const auto& c = m.c[card];
    const int slot = xp::home_slot(home);
    const int key = Impl::key(r, e);
    // A queued upload or a reclaimed history loan must never supply stale bytes.
    if (slot < 0 || slot >= c.slots() || c.pending[slot] || c.owner[slot] != key || c.content[slot] != key ||
        (slot >= c.arena && !m.lvalid.at(size_t(slot - c.arena)))) return false;
    ck(cudaSetDevice(c.dev), "prompt source device");
    ck(cudaMemcpy(dst, c.ptr_h[slot], kSlot, cudaMemcpyDeviceToHost), "prompt resident expert");
    m.dev0();
    return true;
} catch (...) {
    card0_rethrow(impl_->o.device0);
}

dev::ExpertBank Pools::bank(int card) const {
    const Impl& m = *impl_;
    dev::ExpertBank b;
    if (m.c[card].dev < 0) return b;
    b.full_ptr = m.c[card].ptr_d;
    b.half_ptr = m.c[card].hptr_d;
    b.card = card;
    return b;
}
const uint16_t* Pools::homes(int card, int r) const { return impl_->c[card].homes_d + size_t(r) * xp::kExperts; }
uint8_t* Pools::x_hid() const { return impl_->x_hid; }
uint8_t* Pools::x_half() const { return impl_->x_half; }
float* Pools::x_out(int r) const { return impl_->x_out + size_t(r) * xp::kUsed * xp::kIn; }
volatile uint32_t* Pools::x_done() const { return impl_->xdone_h; }
const dev::Card1Packet* Pools::c1_packets() const { return impl_->c1; }
const dev::Card1Packet* Pools::c1_host(int r) const { return impl_->c1 ? impl_->c1 + r : nullptr; }

void Pools::dispatch1(int r, const int32_t* picks, const uint8_t* codes, uint32_t gen) try {
    Impl& m = *impl_;
    if (m.c[1].dev < 0) throw std::logic_error("pools: no card 1");
    Impl::Disp& d = m.disp[r];
    std::memcpy(d.picks, picks, sizeof d.picks);
    std::memcpy(d.codes, codes, sizeof d.codes);
    cudaStream_t s = m.c[1].work;
    ck(cudaSetDevice(m.c[1].dev), "cudaSetDevice");
    ck(m.fault == kCard1Fail ? m.fire() : cudaMemcpyAsync(m.d1_picks, d.picks, sizeof d.picks, cudaMemcpyHostToDevice, s),
       "card 1 picks");   // T11
    ck(cudaMemcpyAsync(m.d1_codes, d.codes, sizeof d.codes, cudaMemcpyHostToDevice, s), "card 1 codes");
    dev::experts(bank(1), homes(1, r), m.d1_picks, 1, m.d1_codes, m.d1_hid, m.d1_half, m.d1_out, s, m.o.plain);
    if (gen) dev::publish1(m.d1_out, m.c1 + r, gen, s);
    else ck(cudaMemcpyAsync(m.c1[r].out, m.d1_out, sizeof m.c1[r].out, cudaMemcpyDeviceToHost, s), "card 1 results");
    m.dev0();
} catch (...) {
    card0_rethrow(impl_->o.device0);
}

bool Pools::card1_idle() {
    Impl& m = *impl_;
    if (m.c[1].dev < 0) return true;
    const cudaError_t q = cudaStreamQuery(m.c[1].work);
    if (q == cudaErrorNotReady) return false;
    ck(q, "card 1");
    return true;
}
void Pools::card1_wait() {
    Impl& m = *impl_;
    if (m.c[1].dev >= 0) ck(cudaStreamSynchronize(m.c[1].work), "card 1");
}

void Pools::run0(int r, const int32_t* picks_d, const uint8_t* codes_d, void* stream0) {
    Impl& m = *impl_;
    dev::experts(bank(0), homes(0, r), picks_d, 1, codes_d, m.x_hid, m.x_half, x_out(r), stream0, m.o.plain);
}

void Pools::run1(int r, const int32_t* picks, const uint8_t* codes, float* out, uint8_t* half) try {
    Impl& m = *impl_;
    if (m.c[1].dev < 0) throw std::logic_error("pools: no card 1");
    cudaStream_t s = m.c[1].work;
    ck(cudaSetDevice(m.c[1].dev), "cudaSetDevice");
    ck(m.fault == kCard1Fail ? m.fire() : cudaMemcpyAsync(m.d1_picks, picks, xp::kUsed * 4, cudaMemcpyHostToDevice, s),
       "card 1 picks");   // T11
    ck(cudaMemcpyAsync(m.d1_codes, codes, xp::kInCodeBytes, cudaMemcpyHostToDevice, s), "card 1 codes");
    dev::experts(bank(1), homes(1, r), m.d1_picks, 1, m.d1_codes, m.d1_hid, m.d1_half, m.d1_out, s, m.o.plain);
    if (out) ck(cudaMemcpyAsync(out, m.d1_out, size_t(xp::kUsed) * xp::kIn * 4, cudaMemcpyDeviceToHost, s), "card 1 results");
    if (half) ck(cudaMemcpyAsync(half, m.d1_half, size_t(xp::kUsed) * xp::kHidCodeBytes, cudaMemcpyDeviceToHost, s), "card 1 half codes");
    ck(cudaStreamSynchronize(s), "card 1");
    m.dev0();
} catch (...) {
    card0_rethrow(impl_->o.device0);
}

void Pools::inject(int fault) {
    if (fault < kNoFault || fault > kTakeBackFail) throw std::invalid_argument("pools: fault");
    impl_->fault = fault;
    impl_->fault_hit = 0;
}
int Pools::fault_reached() const { return impl_->fault_hit; }

Pools::Stats Pools::stats() const {
    const Impl& m = *impl_;
    Stats s = m.st;
    s.loans_active = 0;
    for (char v : m.lvalid) s.loans_active += v != 0;
    s.residents0 = s.residents1 = 0;
    for (int32_t o : m.c[0].owner) s.residents0 += o >= 0;
    for (int32_t o : m.c[1].owner) s.residents1 += o >= 0;
    return s;
}
void Pools::set_guard(std::function<bool()> ok) { impl_->guard = std::move(ok); }
void Pools::set_promotion(int p0, int p1) {
    if (p0 < 0 || p1 < 0 || (p1 && impl_->c[1].dev < 0)) throw std::invalid_argument("pools: promotion budgets");
    impl_->o.promote0 = p0;
    impl_->o.promote1 = p1;
}
void Pools::set_lending(bool on) {
    Impl& m = *impl_;
    if (on && !m.o.lend) throw std::logic_error("pools: lending was not set up (PoolOptions::lend)");
    m.lend_on = on;
    if (!on) m.take_back(1 << 30);   // lent again by the next commit once switched back on
}
void Pools::save_profile(const std::string& path) const {
    Profile p(impl_->routed);
    p.counts = impl_->counts;
    p.save(path);
}

}  // namespace strata::nano::join
