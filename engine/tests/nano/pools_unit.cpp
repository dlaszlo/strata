// nano-pools-unit: the expert pools of step 7 (pools.hpp) without the model.
//
// CPU part (always): the lending geometry (whole slots per plane, 736 slots lent at a 16,384-token context of a
// 262,144-token history, the plan's count), the profile ranking and file, the recency-frequency score.
// GPU part (--gpu; takes gpu.lock, no model): pools on card 0 (arena, half slots and slots lent from a stand-in
// history) and card 1 if there is one, with synthetic experts: the initial placement from a profile, every slot's
// bytes and both cards' home tables against the host's; card experts through the slot tables (an arena slot, a lent
// slot, card 1) against the scalar block-sum specification, bit for bit; promotion (the coldest resident goes, the
// upload lands at the next boundary), lending (taken back below the position, lent again after a rewind), and a
// placement switch that reuses the bytes already in the slots.
//
//   nano-pools-unit [--gpu]      exit 0: every check passed; 1: a failure; 2: usage or setup error
#include "join_dev.hpp"
#include "pools.hpp"

#include <cuda_runtime_api.h>
#include <fcntl.h>
#include <sys/file.h>
#include <unistd.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

using namespace strata::nano;
using namespace strata::nano::join;

namespace {

int failures = 0, checks = 0;
void check(bool ok, const std::string& what) {
    ++checks;
    if (!ok) {
        ++failures;
        std::printf("FAIL %s\n", what.c_str());
    }
}
void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "nano-pools-unit: %s: %s\n", what, cudaGetErrorString(e));
        std::exit(2);
    }
}

void cpu_part() {
    // lending geometry
    {
        const auto l = plan_loans(16384, 2);
        check(l.size() == 10, "16,384 positions, 2 attention blocks: 2 + 2 + 1 slots each");
        for (const Loan& x : l) {
            const uint64_t rb = kPlaneRowBytes[x.plane];
            check(uint64_t(x.first) * rb == x.offset && x.offset + xp::kExpertBytes <= 16384 * rb && x.offset % 16 == 0,
                  "a loan is whole rows inside its plane, 16-byte aligned");
        }
        for (size_t i = 0; i < l.size(); ++i)
            for (size_t j = i + 1; j < l.size(); ++j)
                if (l[i].att == l[j].att && l[i].plane == l[j].plane)
                    check(l[i].offset + xp::kExpertBytes <= l[j].offset || l[j].offset + xp::kExpertBytes <= l[i].offset,
                          "loans of one plane do not overlap");
        check(l[0].first == 16384 - 6528 && l[1].first == 16384 - 2 * 6528 && l[4].plane == 2 && l[4].first == 16384 - 13056,
              "slots are cut from the end of each plane");
    }
    {
        const auto l = plan_loans(262144, 8);
        int at16k = 0;
        for (const Loan& x : l) at16k += x.first >= 16384;
        check(l.size() == 8 * (40 + 40 + 20), "a 262,144-token history: 800 slots in all");
        check(at16k == 736, "736 slots lent at a 16,384-token context (plan 2.1, each plane cut by itself)");
    }
    // profile ranking: by count, ties to the lower block, then the lower expert; never-picked pairs not placed
    {
        Profile p(3);
        p.counts[size_t(2) * 512 + 7] = 5;
        p.counts[size_t(0) * 512 + 9] = 5;
        p.counts[size_t(1) * 512 + 511] = 9;
        p.counts[size_t(0) * 512 + 256] = 1;
        const auto r = rank_profile(p, 2, 1);
        check(r.size() == 3 && r[0].r == 1 && r[0].e == 511 && r[0].card == 0 && r[1].r == 0 && r[1].e == 9 && r[1].card == 0 &&
                  r[2].r == 2 && r[2].e == 7 && r[2].card == 1,
              "profile ranking order and cards");
        check(rank_profile(p, 10, 10).size() == 4, "pairs never picked are not placed");
        const std::string f = "nano-pools-unit.profile.tmp";
        p.save(f);
        const Profile q = Profile::load(f, 3);
        check(q.counts == p.counts, "profile file round trip");
        bool refused = false;
        try { Profile::load(f, 28); } catch (const std::exception&) { refused = true; }
        check(refused, "a profile of another block count is refused");
        std::remove(f.c_str());
    }
    // recency-frequency score
    {
        Crf c(1);
        c.touch(3, 10);
        check(c.value(3, 10) == 1.0 && c.value(3, 138) == 0.5, "the score halves in 128 tokens");
        c.touch(3, 138);
        check(c.value(3, 138) == 1.5 && c.value(4, 138) == 0.0, "a use adds one");
    }
}

// a synthetic expert: up then down, MXFP4 blocks with scales in 118..135 (no inf or NaN), codes from (r, e)
std::vector<uint8_t> pattern(int r, int e) {
    std::vector<uint8_t> b(xp::kExpertBytes);
    std::mt19937 g(uint32_t(r * 512 + e) * 2654435761u + 1);
    for (size_t i = 0; i < b.size(); i += xp::kMxBlock) {
        b[i] = uint8_t(118 + g() % 18);
        for (int k = 1; k < xp::kMxBlock; ++k) b[i + size_t(k)] = uint8_t(g());
    }
    return b;
}

int gpu_part() {
    int ndev = 0;
    ck(cudaGetDeviceCount(&ndev), "device count");
    const bool two = ndev >= 2;
    const int routed = 28;
    // a stand-in history of two attention blocks at 16,384 positions (K, V 8 MiB, index keys 4 MiB each)
    const int cap = 16384;
    std::vector<uint8_t*> planes;
    ck(cudaSetDevice(0), "device");
    for (int a = 0; a < 2; ++a)
        for (int pl = 0; pl < 3; ++pl) {
            void* p = nullptr;
            ck(cudaMalloc(&p, size_t(cap) * kPlaneRowBytes[pl]), "plane");
            ck(cudaMemset(p, 0x5a, size_t(cap) * kPlaneRowBytes[pl]), "plane");
            planes.push_back(static_cast<uint8_t*>(p));
        }
    PoolOptions o;
    o.slots0 = 4;
    o.half0 = 2;
    o.device1 = two ? 1 : -1;
    o.slots1 = two ? 3 : 0;
    o.lend = true;
    o.lend_margin = 1000;
    o.staging = 2;
    int reads = 0;
    std::vector<std::vector<uint8_t>> cache(size_t(routed) * 512);
    Pools::Bytes bytes = [&](int r, int e) -> const uint8_t* {
        auto& c = cache[size_t(r) * 512 + size_t(e)];
        return c.empty() ? nullptr : c.data();
    };
    Pools::Read read = [&](int r, int e, uint8_t* dst) {
        ++reads;
        const auto b = pattern(r, e);
        std::memcpy(dst, b.data(), b.size());
    };
    Pools pools(routed, o, bytes, read);
    pools.add_loans(plan_loans(cap, 2), planes);
    const int lent = 10, full0 = 4 + lent;
    // initial placement at position 0: loans starting at 1000 or above are lent (all ten)
    Profile prof(routed);
    for (int k = 0; k < 40; ++k) prof.counts[size_t(k % routed) * 512 + size_t((k * 37) % 512)] = uint64_t(1000 - k);
    cache[size_t(1) * 512 + 37] = pattern(1, 37);   // one from the host copy
    pools.initial(prof, 0);
    const auto order = rank_profile(prof, full0, o.slots1);
    const xp::Placement& pl = pools.placement();
    int s0 = 0, s1 = 0;
    bool homes_ok = true;
    for (const Pick& p : order) {
        const xp::Home want = p.card == 0 ? xp::make_home(xp::Place::Card0, s0++) : xp::make_home(xp::Place::Card1, s1++);
        homes_ok &= pl.at(p.r, p.e) == want;
    }
    check(homes_ok && s0 == full0 && s1 == o.slots1, "initial placement: the most picked to card 0 (arena, then lent), the next to card 1");
    check(reads == full0 + o.slots1 - 1, "initial placement read from the file what the host does not hold");
    // every slot's bytes, through the device slot table
    auto slot_bytes = [&](int card, int s) {
        std::vector<const uint8_t*> tab(size_t(card == 0 ? full0 : o.slots1));
        ck(cudaSetDevice(card == 0 ? 0 : 1), "device");
        ck(cudaMemcpy(tab.data(), pools.bank(card).full_ptr, tab.size() * sizeof(void*), cudaMemcpyDeviceToHost), "table");
        std::vector<uint8_t> b(xp::kExpertBytes);
        ck(cudaMemcpy(b.data(), tab[size_t(s)], b.size(), cudaMemcpyDeviceToHost), "slot");
        ck(cudaSetDevice(0), "device");
        return b;
    };
    auto homes_match = [&]() {
        bool ok = true;
        for (int card = 0; card < (two ? 2 : 1); ++card) {
            std::vector<uint16_t> h(size_t(routed) * 512);
            ck(cudaSetDevice(card), "device");
            ck(cudaDeviceSynchronize(), "sync");
            ck(cudaMemcpy(h.data(), pools.homes(card, 0), h.size() * 2, cudaMemcpyDeviceToHost), "homes");
            ok &= h == pools.placement().table();
        }
        ck(cudaSetDevice(0), "device");
        return ok;
    };
    auto contents_match = [&]() {
        bool ok = true;
        for (int r = 0; r < routed; ++r)
            for (int e = 0; e < 512; ++e) {
                const xp::Home h = pools.placement().at(r, e);
                const xp::Place p = xp::home_place(h);
                if (p != xp::Place::Card0 && p != xp::Place::Card1) continue;
                ok &= slot_bytes(p == xp::Place::Card0 ? 0 : 1, xp::home_slot(h)) == pattern(r, e);
            }
        return ok;
    };
    check(contents_match(), "every resident's slot holds its bytes (arena and lent slots, both cards)");
    check(homes_match(), "both cards' home tables equal the host's");

    // card experts through the slot tables against the scalar specification: the first arena slot, a lent slot, card 1
    {
        std::mt19937 g(5);
        std::vector<float> x(xp::kIn);
        for (float& v : x) v = std::ldexp(float(int(g() % 2001) - 1000), -9);
        std::vector<xp::BlockQ8> lat(xp::kInBlocks);
        xp::quantize_q8_0_ref(x.data(), lat.data(), xp::kInBlocks);
        int32_t *dp = nullptr;
        uint8_t* dc = nullptr;
        ck(cudaMalloc(reinterpret_cast<void**>(&dp), 40), "picks");
        ck(cudaMalloc(reinterpret_cast<void**>(&dc), xp::kInCodeBytes), "codes");
        ck(cudaMemcpy(dc, lat.data(), xp::kInCodeBytes, cudaMemcpyHostToDevice), "codes");
        int tested[3] = {0, 0, 0};
        for (int r = 0; r < routed; ++r) {
            int32_t picks[10];
            int n = 0;
            for (int e = 0; e < 512 && n < 10; ++e) {
                const xp::Place p = xp::home_place(pools.placement().at(r, e));
                if (p == xp::Place::Card0 || p == xp::Place::Card1) picks[n++] = e;
            }
            if (!n) continue;
            for (int e = 0; n < 10; ++e)
                if (xp::home_place(pools.placement().at(r, e)) == xp::Place::Host) picks[n++] = e;
            ck(cudaMemcpy(dp, picks, 40, cudaMemcpyHostToDevice), "picks");
            pools.run0(r, dp, dc, nullptr);
            std::vector<float> o0(size_t(10) * xp::kIn), o1(size_t(10) * xp::kIn);
            ck(cudaDeviceSynchronize(), "run0");
            ck(cudaMemcpy(o0.data(), pools.x_out(r), o0.size() * 4, cudaMemcpyDeviceToHost), "x_out");
            if (two) pools.run1(r, picks, reinterpret_cast<const uint8_t*>(lat.data()), o1.data(), nullptr);
            for (int k = 0; k < 10; ++k) {
                const xp::Home h = pools.placement().at(r, picks[k]);
                const xp::Place p = xp::home_place(h);
                if (p == xp::Place::Host) continue;
                const auto w = pattern(r, picks[k]);
                std::vector<float> want(xp::kIn);
                xp::expert_ref(w.data(), w.data() + xp::kMatrixBytes, lat.data(), want.data());
                const float* got = (p == xp::Place::Card0 ? o0.data() : o1.data()) + size_t(k) * xp::kIn;
                check(std::memcmp(got, want.data(), xp::kIn * 4) == 0,
                      "card expert = specification (block " + std::to_string(r) + ", expert " + std::to_string(picks[k]) + ")");
                ++tested[p == xp::Place::Card1 ? 2 : (xp::home_slot(h) >= o.slots0 ? 1 : 0)];
            }
        }
        check(tested[0] > 0 && tested[1] > 0 && (!two || tested[2] > 0), "experts tested in an arena slot, a lent slot and on card 1");
        std::printf("card experts against the specification: %d arena, %d lent, %d card 1\n", tested[0], tested[1], tested[2]);
        cudaFree(dp);
        cudaFree(dc);
    }

    // promotion: a pair that misses often beats the coldest resident of card 0
    {
        const Pools::Stats a = pools.stats();
        pools.set_promotion(1, two ? 1 : 0);
        int32_t hot[10];
        for (int k = 0; k < 10; ++k) hot[k] = 400 + k;   // block 27: never in the profile
        for (int t = 0; t < 4; ++t) {
            pools.observe(27, hot, 10);
            pools.select();
            pools.drain();
            pools.commit(0, nullptr);
        }
        const Pools::Stats b = pools.stats();
        int on0 = 0, on1 = 0;
        for (int k = 0; k < 10; ++k) {
            const xp::Place p = xp::home_place(pools.placement().at(27, 400 + k));
            on0 += p == xp::Place::Card0;
            on1 += p == xp::Place::Card1;
        }
        std::printf("promotion: %llu promotions, %d on card 0, %d on card 1\n", (unsigned long long) (b.promotions - a.promotions), on0, on1);
        // card 1 has three slots: the fourth hot pair finds only hotter residents there
        check(b.promotions - a.promotions == uint64_t(4 + (two ? 3 : 0)) && on0 == 4 && on1 == (two ? 3 : 0),
              "promotion: one per token and card while a colder resident exists, the hot pairs land");
        check(b.evictions - a.evictions == b.promotions - a.promotions, "each promotion evicted the coldest resident");
        check(contents_match() && homes_match(), "after promotion: slot bytes and home tables");
        pools.set_promotion(0, 0);
    }
    // lending: positions that reach a loan take it back; a rewind lends it again (empty)
    {
        int lent_at = 0;
        for (const Loan& l : plan_loans(cap, 2)) lent_at += l.first >= 16384 - 6528;   // the top loan of each plane
        pools.commit(3328, nullptr);   // the step at 3328 writes row 3328: the loans at 3328 come back
        const Pools::Stats s = pools.stats();
        check(s.loans_active == 4, "four loans start above 3,328 + 1,000 (K and V of two blocks at 9,856)");
        bool none_below = true;
        for (int r = 0; r < routed; ++r)
            for (int e = 0; e < 512; ++e) {
                const xp::Home h = pools.placement().at(r, e);
                if (xp::home_place(h) != xp::Place::Card0 || xp::home_slot(h) < o.slots0) continue;
                const Loan& l = plan_loans(cap, 2)[size_t(xp::home_slot(h) - o.slots0)];
                if (l.first <= 3328) std::printf("  resident %d/%d in slot %d (loan at %d)\n", r, e, xp::home_slot(h), l.first);
                none_below &= l.first > 3328;
            }
        check(none_below, "no resident left in a loan that was taken back");
        check(pools.lent_floor(0, 0, cap) == 9856 && pools.lent_floor(0, 2, cap) == cap, "lent floors");
        check(homes_match(), "after taking loans back: home tables");
        pools.commit(9000, nullptr);
        check(pools.stats().loans_active == 4, "a loan stays lent until a step writes its first row");
        pools.commit(9856, nullptr);
        check(pools.stats().loans_active == 0, "every loan back once the position reaches it");
        pools.unreserve();
        pools.commit(0, nullptr);
        check(pools.stats().loans_active == 10, "a rewind lends them again");
        pools.set_lending(false);
        pools.commit(0, nullptr);
        check(pools.stats().loans_active == 0 && homes_match(), "lending off: every loan back, home tables");
        pools.set_lending(true);
        pools.commit(0, nullptr);
        check(pools.stats().loans_active == 10, "lending back on: the loans are lent again");
        pools.reclaim(5000);
        pools.set_lending(false);
        pools.set_lending(true);
        pools.commit(0, nullptr);
        check(pools.stats().loans_active == 4, "a history reservation outlives lending off and on (only loans above 5,000)");
        pools.unreserve();
        pools.commit(0, nullptr);
        check(pools.stats().loans_active == 10, "after the rewind all ten again");
        (void) lent_at;
    }
    // placement switch: back and forth reuses the bytes in the slots
    {
        const xp::Placement now = pools.placement();
        const uint64_t up0 = pools.stats().uploads;
        pools.set_placement(xp::Placement::all_host(routed));
        check(homes_match(), "all host: home tables");
        pools.set_placement(now);
        check(pools.stats().uploads == up0 && contents_match() && homes_match(), "switching back uploads nothing");
        xp::Placement half = now;
        half.set(5, 5, xp::make_home(xp::Place::Half, 1, 0));
        pools.set_placement(half);
        check(xp::home_place(pools.placement().at(5, 5)) == xp::Place::Half && homes_match(), "a half-resident home");
        bool refused = false;
        xp::Placement bad = now;
        bad.set(6, 6, xp::make_home(xp::Place::Card0, full0));
        try { pools.set_placement(bad); } catch (const std::exception&) { refused = true; }
        check(refused, "a slot outside the pools is refused");
    }
    for (uint8_t* p : planes) cudaFree(p);
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    bool gpu = false;
    for (int i = 1; i < argc; ++i) {
        if (std::string(argv[i]) == "--gpu") gpu = true;
        else { std::fprintf(stderr, "usage: nano-pools-unit [--gpu]\n"); return 2; }
    }
    try {
        cpu_part();
        if (gpu) {
            const char* rt = std::getenv("XDG_RUNTIME_DIR");
            const std::string lock = (rt ? std::string(rt) : "/run/user/" + std::to_string(getuid())) + "/gpu.lock";
            const int fd = ::open(lock.c_str(), O_RDWR | O_CREAT | O_CLOEXEC, 0644);
            if (fd < 0 || ::flock(fd, LOCK_EX) != 0) { std::fprintf(stderr, "nano-pools-unit: cannot take %s\n", lock.c_str()); return 2; }
            gpu_part();
            ::close(fd);
        }
    } catch (const std::exception& e) {
        std::fprintf(stderr, "nano-pools-unit: %s\n", e.what());
        return 2;
    }
    std::printf("nano-pools-unit: %d checks, %d failures%s\n", checks, failures, gpu ? "" : " (CPU part only)");
    return failures ? 1 : 0;
}
