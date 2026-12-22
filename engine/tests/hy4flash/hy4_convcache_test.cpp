// T12 host regressions. No GPU runtime, model, or server.
#include <fstream>
#include <iterator>
#include <limits>

#include "hy4_convcache_store.h"
#include "mla_cache_layout.h"

namespace fs = std::filesystem;
using namespace hy4;

static int failed;
#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "FAIL %d: %s\n", __LINE__, #x); ++failed; } } while (0)

static CcHeader geometry(bool q8 = true) {
    CcHeader h{};
    std::memcpy(h.magic, CC_MAGIC, 8);
    h.hdr_bytes = sizeof h;
    h.kv_format_version = CC_KV_FORMAT_VERSION;
    h.n_layers = 2;
    h.ring = 96;
    h.window = 32;
    h.swa_mask = 1;
    h.row_bytes = (int)mla_cache_bytes(1, q8);
    h.model_bytes = 9000;
    h.model_sections[1][0] = 23;
    return h;
}

static CcHeader snapshot(int count, int checkpoint = -1) {
    CcHeader h = geometry();
    h.ntok = h.ring_pos[0] = count;
    h.nring = checkpoint < 0 ? 1 : 2;
    h.ring_pos[1] = checkpoint;
    return h;
}

static bool payload(int fd, const CcHeader& h) {
    const CcLayout l{h};
    const std::vector<uint8_t> data(l.file_bytes() - l.rings_offset(), 0x5a);
    return cc_disk::wr(fd, data.data(), data.size());
}

static std::vector<int32_t> ids(int count, int id) { return std::vector<int32_t>((size_t)count, id); }

static const auto expect_no_copy = [](int, const CcHeader&) {
    CHECK(false);
    return CcRestore::partial;
};

static void layout_and_live() {
    CHECK(mla_cache_bytes(1, true) == 656);
    CHECK(mla_cache_bytes(1, false) == 1152);
    CHECK(mla_cache_bytes(2560, true) == 1679360);
    CHECK(mla_cache_bytes(2560, false) == 2949120);
    CcHeader h = snapshot(32768, 32723);
    h.n_layers = 42;
    h.swa_mask = (1ull << 30) - 1;
    h.ring = 2560;
    h.window = 512;
    const CcLayout layout{h};
    CHECK(layout.ring_set_bytes() == 50380800);
    CHECK(layout.file_bytes() == 585338368);
    CHECK(layout.pool_bytes(131070) == (size_t)32768 * 256);
    CHECK(CcLayout::copy_fits(131070, 131072, 131088, 131072));
    CHECK(CcLayout::copy_fits(131072, 131072, 131088, 131072));
    CHECK(!CcLayout::copy_fits(131073, 131072, 131088, 131072));
    CHECK(!CcLayout::copy_fits(131070, 131072, 114704, 114688));
    CHECK(!CcLayout::copy_fits(131070, 131072, 131069, 131072));
    CHECK(!CcLayout::copy_fits(131070, 131072, 131088, 131061));
    CHECK(!CcLayout::copy_fits(0, 131072, 131088, 131072));
    CHECK(cc_live_start(4096, 4096, 4097, 512, 512, 0) == 4096);
    CHECK(cc_live_start(4096, 4096, 4096, 2560, 512, 0) == 4095);
    CHECK(cc_live_start(2081, 4096, 4097, 2560, 512, 0) == 2081);
    CHECK(cc_live_start(2080, 4096, 4097, 2560, 512, 0) == 2080);
    CHECK(cc_live_start(2079, 4096, 4097, 2560, 512, 0) == -1);
    CHECK(cc_live_start(0, 4096, 4097, 2560, 512, 0) == -1);
    CHECK(cc_live_start(100, 100, 101, 528, 512, 0) == 100);
    CHECK(cc_live_start(100, 100, 100, 528, 512, 0) == -1);
    std::puts("row layout, allocation boundary and live rewind: checked");
}

static void selection(const fs::path& dir) {
    const auto a = ids(64, 1), b = ids(64, 2), c = ids(64, 3);
    const auto aq = ids(65, 1), bq = ids(65, 2), cq = ids(65, 3);
    CcStore store;
    CHECK(store.init(dir.string(), 2 * CcLayout{snapshot(64)}.file_bytes(), geometry(), 256));
    CHECK(store.park(a, 64, -1, {}, payload));
    CHECK(store.park(b, 64, -1, {}, payload));
    const auto ap = store.best(aq), bp = store.best(bq);
    CHECK(ap && bp);
    CHECK(store.park(c, 64, -1, {}, payload));
    CHECK(store.parked() == 2);
    std::string err;
    CHECK(store.restore(ap, aq, err, expect_no_copy) == CcRestore::unavailable);
    CHECK(!store.best(aq));
    CHECK(store.restore(bp, bq, err, [](int fd, const CcHeader& h) {
        uint8_t sample = 0;
        CHECK(cc_disk::rd(fd, CcLayout{h}.rings_offset(), &sample, 1) && sample == 0x5a);
        return CcRestore::restored;
    }) == CcRestore::restored);
    CHECK(store.restore(bp, cq, err, expect_no_copy) == CcRestore::unavailable);

    const auto cp = store.best(cq);
    CHECK(store.park(c, 64, -1, {}, payload));  // exact same path, different publication
    CHECK(store.restore(cp, cq, err, expect_no_copy) == CcRestore::unavailable);
    const auto cp2 = store.best(cq);
    CHECK(cp2 && cp.id != cp2.id);
    // The new snapshot keeps C's ring position as a checkpoint and can safely subsume it.
    CcStore subsumption;
    CHECK(subsumption.init((dir / "subsumption").string(), 10 * CcLayout{snapshot(64)}.file_bytes(), geometry(), 256));
    CHECK(subsumption.park(c, 64, -1, {}, payload));
    const auto old = subsumption.best(cq);
    CHECK(subsumption.park(ids(65, 3), 65, 64, {}, payload));
    CHECK(subsumption.parked() == 1 && subsumption.best(cq).id != old.id);
    CHECK(subsumption.restore(old, cq, err, expect_no_copy) == CcRestore::unavailable);
    std::puts("selection across eviction, reindexing, replacement and subsumption: checked");
}

static void park_before_restore(const fs::path& dir) {
    // Reviewer P3: X[0,128) cannot serve a branch at 64; X[0,64) can.
    std::vector<int32_t> x(128);
    for (int i = 0; i < 128; ++i) x[i] = 1000 + i;
    const std::vector<int32_t> prefix(x.begin(), x.begin() + 64);
    auto query = prefix;
    query.insert(query.end(), {7, 8});
    const uint64_t one = CcLayout{snapshot(64)}.file_bytes();
    const uint64_t two = CcLayout{snapshot(128)}.file_bytes();
    CHECK(cc_live_start(64, 128, (int)query.size(), 96, 32, 0) == -1);
    for (bool fits_both : {true, false}) {
        CcStore store;
        const auto limit = one + (fits_both ? two : CcLayout{snapshot(32)}.file_bytes());
        CHECK(store.init((dir / (fits_both ? "room" : "tight")).string(), limit, geometry(), 256));
        CHECK(store.park(prefix, 64, -1, {}, payload));
        const CcPick pick = store.best(query);
        CHECK(pick && pick.start == 64);
        CHECK(store.park(ids(32, 99), 32, -1, {}, payload));  // unrelated entry is evictable
        CHECK(store.park(x, 128, -1, {}, payload, pick) == fits_both);
        if (fits_both) {
            CHECK(store.total() == limit && !store.best(ids(33, 99)));
            CHECK(store.best(x).start == 127);
        } else {
            CHECK(store.total() <= limit && store.parked() == 2 && store.best(x).start == 64);
        }
        const auto selected_again = store.best(query);
        CHECK(selected_again.id == pick.id && selected_again.start == pick.start);
        const auto should_not_replace = [](int, const CcHeader&) { CHECK(false); return false; };
        CHECK(!store.park(prefix, 64, -1, {}, should_not_replace, pick));
        std::string err;
        CHECK(store.restore(selected_again, query, err, [](int, const CcHeader&) {
            return CcRestore::restored;
        }) == CcRestore::restored);
    }
    // Even outside the protected-park path an unreachable prefix is still independently usable.
    CcStore unprotected;
    CHECK(unprotected.init((dir / "coverage").string(), one + two, geometry(), 256));
    CHECK(unprotected.park(prefix, 64, -1, {}, payload));
    CHECK(unprotected.park(x, 128, -1, {}, payload));
    CHECK(unprotected.best(query).start == 64 && unprotected.parked() == 2);
    std::puts("review P3: selected snapshot survives park, eviction and a tight budget: checked");
}

static void abandoned_temp_files(const fs::path& dir) {
    fs::create_directories(dir);
#ifdef _WIN32
    const auto pid = ::_getpid();
#else
    const auto pid = ::getpid();
#endif
    const auto dead = cc_disk::process_alive(4242) ? std::numeric_limits<int>::max() : 4242;
    const auto stale = dir / ("0123456789abcdef.h4cc." + std::to_string(dead) + ".99.tmp");
    const auto legacy = dir / "0123456789abcdef.h4cc.tmp";
    const auto live = dir / ("0123456789abcdef.h4cc." + std::to_string(pid) + ".99.tmp");
    const auto unrelated = dir / "unrelated.tmp";
    for (const auto& file : {stale, legacy, live, unrelated}) {
        std::ofstream out(file);
        out << std::string(1000, 'x');
    }
    CcStore store;
    CHECK(store.init(dir.string(), 1 << 20, geometry(), 256));
    CHECK(!fs::exists(stale) && !fs::exists(legacy));
    CHECK(fs::file_size(live) == 1000 && fs::file_size(unrelated) == 1000);
    CHECK(store.total() == 0);
    std::puts("review P1: dead and legacy temps removed; live and unrelated temps preserved: checked");
}

static void budget(const fs::path& dir) {
    CcStore store;
    const auto one = CcLayout{snapshot(64)}.file_bytes();
    CHECK(store.init(dir.string(), one, geometry(), 256));
    const auto too_big = ids(128, 1);
    const auto no_write = [](int, const CcHeader&) { CHECK(false); return false; };
    CHECK(!store.park(too_big, 128, -1, {}, no_write));
    CHECK(store.parked() == 0 && fs::is_empty(dir));
    CHECK(store.park(ids(64, 2), 64, -1, {}, payload));
    CHECK(!store.park(too_big, 128, -1, {}, no_write));
    CHECK(store.parked() == 1 && store.total() == one);

    CcStore bigger;
    CHECK(bigger.init(dir.string(), 4 * one, geometry(), 256));
    CHECK(bigger.park(too_big, 128, -1, {}, payload));
    CcStore reopened;
    CHECK(reopened.init(dir.string(), one, geometry(), 256));
    CHECK(reopened.parked() == 1 && reopened.total() == one);
    CHECK(reopened.best(ids(65, 2)));
    std::puts("oversized admission and scan eviction: checked");
}

static void placement(const fs::path& dir) {
    const auto q = ids(65, 1);
    auto g = geometry();
    const auto profile = cc_placement_hash({1, 0}, {2, 0}, 4, true, true);
    g.placement_hash = profile;
    CcStore writer;
    CHECK(writer.init(dir.string(), 1000000, g, 256));
    CHECK(writer.park(q, 64, 44, {}, payload));
    for (uint64_t key : {uint64_t{0}, cc_placement_hash({1, 0}, {2, 0}, 4, true, false),
                         cc_placement_hash({0, 1}, {2, 0}, 4, true, true),
                         cc_placement_hash({1, 0}, {0, 2}, 4, true, true),
                         cc_placement_hash({1, 0}, {2, 0}, 3, true, true),
                         cc_placement_hash({1, 0}, {2, 0}, 4, false, true)}) {
        g.placement_hash = key;
        CcStore reader;
        CHECK(reader.init(dir.string(), 1000000, g, 256));
        CHECK(!reader.best(q));
    }
    g.placement_hash = profile;
    CcStore same;
    CHECK(same.init(dir.string(), 1000000, g, 256) && same.best(q));
}

static void compatibility(const fs::path& dir) {
    const auto q = ids(65, 1);
    CcStore store;
    CHECK(store.init(dir.string(), 1000000, geometry(), 256));
    CHECK(store.park(q, 64, 44, {}, payload));
    auto branch = ids(64, 2);
    std::fill_n(branch.begin(), 30, 1);
    const auto from_checkpoint = store.best(branch);
    CHECK(from_checkpoint && from_checkpoint.start == 30 && from_checkpoint.set == 1);
    auto h = snapshot(64, 44);
    CHECK(cc_valid_header(h, geometry(), 256));
    for (int p : {-1, 0, 64, 65}) {
        h.ring_pos[1] = p;
        CHECK(!cc_valid_header(h, geometry(), 256));
    }
    h = snapshot(64);
    h.ring_pos[0]--;
    CHECK(!cc_valid_header(h, geometry(), 256));
    h = snapshot(64);
    h.nring = 3;
    CHECK(!cc_valid_header(h, geometry(), 256));
    for (const char* old : {"H4CC0001", "H4CC0002"}) {
        h = snapshot(64);
        std::memcpy(h.magic, old, 8);
        CHECK(!cc_valid_header(h, geometry(), 256));
    }

    CcStore reopened;
    CHECK(reopened.init(dir.string(), 1000000, geometry(), 256));
    CHECK(reopened.parked() == 1);
    const auto path = fs::directory_iterator(dir)->path();
    for (const char* old : {"H4CC0001", "H4CC0002"}) {
        const auto obsolete = dir / (std::string(old) + ".h4cc");
        fs::copy_file(path, obsolete);
        std::fstream f(obsolete, std::ios::binary | std::ios::in | std::ios::out);
        f.write(old, 8);
    }
    const auto old_numerics = dir / "old-numerics.h4cc";
    fs::copy_file(path, old_numerics);
    {
        std::fstream f(old_numerics, std::ios::binary | std::ios::in | std::ios::out);
        const int32_t version = CC_KV_FORMAT_VERSION - 1;
        f.seekp(offsetof(CcHeader, kv_format_version));
        f.write(reinterpret_cast<const char*>(&version), sizeof version);
        CHECK(f.good());
    }
    CcStore scan;
    CHECK(scan.init(dir.string(), 1000000, geometry(), 256));
    CHECK(scan.parked() == 1 && std::distance(fs::directory_iterator(dir), fs::directory_iterator()) == 1);
    auto changed = geometry();
    changed.model_sections[1][0] ^= 1;  // same file size, different weight digest
    for (auto incompatible : {geometry(false), changed}) {
        CcStore other;
        CHECK(other.init(dir.string(), 1000000, incompatible, 256) && !other.parked());
        CHECK(fs::exists(path));
        CHECK(other.park(q, 64, 44, {}, payload));  // same token sequence, different fingerprint
    }
    CHECK(std::distance(fs::directory_iterator(dir), fs::directory_iterator()) == 3);
    changed = geometry();
    changed.engram_on = 1;
    changed.engram_sha[0] = 42;
    CHECK(!cc_valid_header(snapshot(64), changed, 256));
    CHECK(!cc_valid_header(snapshot(64), geometry(), 63));
    changed = geometry();
    changed.ring += 16;
    CHECK(!cc_valid_header(snapshot(64), changed, 256));
    {
        auto current = geometry(), parked = snapshot(64);
        current.arithmetic.chunk = 512;
        CHECK(!cc_valid_header(parked, current, 256));  // old zero padding
        parked.arithmetic = current.arithmetic;
        CHECK(cc_valid_header(parked, current, 256));
        for (auto field : {&CcArithmetic::pf_cold_gpu, &CcArithmetic::pf_min_T, &CcArithmetic::pf_gather_max_T,
                           &CcArithmetic::span_max, &CcArithmetic::hi_activations, &CcArithmetic::gather_buffer,
                           &CcArithmetic::int8_mma, &CcArithmetic::dp4a, &CcArithmetic::cublas_mla, &CcArithmetic::mla_split_div}) {
            auto other = current;
            other.arithmetic.*field = 1;
            CHECK(!cc_valid_header(parked, other, 256));
            auto reverse = parked;
            reverse.arithmetic = other.arithmetic;
            CHECK(!cc_valid_header(reverse, current, 256));
        }
        current.arithmetic.pf_cpu_frac = 0.2;
        CHECK(!cc_valid_header(parked, current, 256));
    }
    {  // STRATA_HY4_DEC_COLD_GPU changes decode arithmetic: a prefix parked with it off is refused with it on, and the other way round
        auto on = geometry();
        on.dec_cold_gpu = 1;
        CHECK(!cc_valid_header(snapshot(64), on, 256));
        auto parked_on = snapshot(64);
        parked_on.dec_cold_gpu = 1;
        CHECK(cc_valid_header(parked_on, on, 256) && !cc_valid_header(parked_on, geometry(), 256));
        const fs::path sub = dir / "dec-cold";
        CcStore off_store;
        CHECK(off_store.init(sub.string(), 1000000, geometry(), 256));
        CHECK(off_store.park(q, 64, 44, {}, payload));
        CcStore on_store;
        CHECK(on_store.init(sub.string(), 1000000, on, 256) && !on_store.parked() && !on_store.best(q));
        CHECK(on_store.park(q, 64, 44, {}, payload));
        CcStore off_again;
        CHECK(off_again.init(sub.string(), 1000000, geometry(), 256) && off_again.parked() == 1);
        CcStore on_again;
        CHECK(on_again.init(sub.string(), 1000000, on, 256) && on_again.parked() == 1);
        fs::remove_all(sub);
    }

    const auto current = store.best(q);
    {
        std::fstream f(path, std::ios::binary | std::ios::in | std::ios::out);
        const int32_t different = 9;
        f.seekp(sizeof(CcHeader));
        f.write(reinterpret_cast<const char*>(&different), sizeof different);
        CHECK(f.good());
    }
    std::string err;
    CHECK(store.restore(current, q, err, expect_no_copy) == CcRestore::unavailable);
    CHECK(!store.best(q) && !fs::exists(path));
    CHECK(store.park(q, 64, 44, {}, payload));
    fs::resize_file(path, sizeof(CcHeader));
    CcStore truncated;
    CHECK(truncated.init(dir.string(), 1000000, geometry(), 256) && !truncated.parked() && !fs::exists(path));
    CHECK(std::distance(fs::directory_iterator(dir), fs::directory_iterator()) == 2);
    std::puts("file identity, older versions, geometry and truncation: checked");
}

// A ring that lost rows to a longer text before a rewind says so, in memory and in its file.
static void lost_rows(const fs::path& dir) {
    // ring 96, window 32: a text of 200 tokens, a branch at 170 that ends at 172, then one more step back
    int low = cc_ring_low(0, 200, 96, 32);
    CHECK(low == 200 - 32 - 32);
    CHECK(cc_live_start(170, 200, 172, 96, 32, low) == 170);
    CHECK(cc_live_start(168, 200, 172, 96, 32, low) == 168);
    low = cc_ring_low(low, 172, 96, 32);
    CHECK(low == 136);
    CHECK(cc_live_start(172, 172, 173, 96, 32, low) == 172);  // going on needs only the window before the end
    CHECK(cc_live_start(168, 172, 173, 96, 32, low) == 168);
    CHECK(cc_live_start(167, 172, 173, 96, 32, low) == -1);   // within the limit from 172, but row 135 was overwritten
    CHECK(cc_ring_low(low, 300, 96, 32) == 236);
    CHECK(cc_ring_low(0, 60, 96, 32) == 0 && cc_live_start(40, 60, 61, 96, 32, 0) == 40);
    CHECK(cc_live_start(100, 100, 101, 528, 512, cc_ring_low(0, 100, 528, 512)) == 100);
    CHECK(cc_live_start(4000, 4000, 4001, 528, 512, cc_ring_low(0, 4000, 528, 512)) == 4000);  // the smallest ring still goes on

    std::vector<int32_t> text(172);
    for (int i = 0; i < 172; ++i) text[(size_t)i] = 1000 + i;
    auto branch = [&](int at) {
        std::vector<int32_t> t(text.begin(), text.begin() + at);
        t.resize(180, 7);
        return t;
    };
    {
        CcStore store;
        CHECK(store.init(dir.string(), 10000000, geometry(), 256));
        CHECK(store.park(text, 172, -1, {low, 0}, payload));
    }
    CcStore store;  // from the file
    CHECK(store.init(dir.string(), 10000000, geometry(), 256) && store.parked() == 1);
    CHECK(store.best(branch(172)).start == 172 && store.best(branch(168)).start == 168 && store.best(branch(168)).low == low);
    CHECK(!store.best(branch(167)));
    std::string err;
    CcPick forged = store.best(branch(168));
    forged.start = 167;
    CHECK(store.restore(forged, branch(167), err, expect_no_copy) == CcRestore::unavailable);
    // a snapshot with a damaged ring does not replace one that still serves a branch
    CcStore both;
    const fs::path sub = dir / "both";
    CHECK(both.init(sub.string(), 10000000, geometry(), 256));
    CHECK(both.park(text, 160, -1, {cc_ring_low(0, 160, 96, 32), 0}, payload));
    CHECK(both.park(text, 172, -1, {low, 0}, payload));
    CHECK(both.parked() == 2 && both.best(branch(140)).start == 140);
    CHECK(both.park(text, 172, 160, {low, cc_ring_low(0, 160, 96, 32)}, payload));
    CHECK(both.parked() == 1 && both.best(branch(140)).start == 140);
    auto h = snapshot(64);
    h.ring_low[0] = 65;
    CHECK(!cc_valid_header(h, geometry(), 256));
    h.ring_low[0] = -1;
    CHECK(!cc_valid_header(h, geometry(), 256));
    std::puts("rows lost before a rewind, resident and parked: checked");
}

static void failed_io(const fs::path& dir) {
    CcStore store;
    CHECK(store.init(dir.string(), 1000000, geometry(), 256));
    const auto q = ids(65, 1);
    CHECK(store.park(q, 64, -1, {}, payload));
    const auto pick = store.best(q);
    CHECK(!store.park(q, 64, -1, {}, [](int fd, const CcHeader&) {
        const uint8_t byte = 0;
        return cc_disk::wr(fd, &byte, 1);  // short payload after creating a temporary file
    }));
    CHECK(store.parked() == 1 && store.best(q).id == pick.id);
    CHECK(std::distance(fs::directory_iterator(dir), fs::directory_iterator()) == 1);
#ifndef _WIN32
    // Keep a complete open fd and make rename fail. The old file must still be there.
    CHECK(!store.park(q, 64, -1, {}, [&](int fd, const CcHeader& h) {
        if (!payload(fd, h)) return false;
        for (const auto& file : fs::directory_iterator(dir)) {
            if (file.path().extension() == ".tmp") {
                CHECK(fs::remove(file.path()));
                break;
            }
        }
        return true;
    }));
    CHECK(store.parked() == 1 && store.best(q).id == pick.id);
    CHECK(std::distance(fs::directory_iterator(dir), fs::directory_iterator()) == 1);
#endif
    std::string err;
    CHECK(store.restore(pick, q, err, [](int fd, const CcHeader& h) {
        const CcLayout l{h};
        uint8_t byte = 0;
        CHECK(cc_disk::rd(fd, l.rings_offset(), &byte, 1) && byte == 0x5a);
        CHECK(!cc_disk::rd(fd, l.file_bytes(), &byte, 1));
        return CcRestore::partial;
    }) == CcRestore::partial);
    CHECK(!store.best(q) && fs::is_empty(dir));  // no reuse or disk usage after a payload failure
    CHECK(store.park(q, 64, -1, {}, payload));  // a later successful reread can replace the damaged state
    CHECK(store.best(q).id != pick.id);
    std::puts("failed-write rollback and partial-read invalidation: checked");
}

int main() {
    const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
    const fs::path dir = fs::current_path() / ("hy4-convcache-test-" + std::to_string(stamp));
    layout_and_live();
    selection(dir / "selection");
    park_before_restore(dir / "protected");
    abandoned_temp_files(dir / "temporary");
    budget(dir / "budget");
    compatibility(dir / "compatibility");
    placement(dir / "placement");
    lost_rows(dir / "lost");
    failed_io(dir / "failure");
    fs::remove_all(dir);
    if (failed) return 1;
    std::puts("hy4_convcache_test: ok");
}
