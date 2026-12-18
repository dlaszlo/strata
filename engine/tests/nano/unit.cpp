// nano-unit: unit tests of the Nano loader parts that need no model file (memory accounting, guard, steady point,
// content checks, the queued reader), and, given a model file and a scratch folder, the refusals of the binding on
// sparse copies of the real header.
//
//   nano-unit                       tests without a model file
//   nano-unit MODEL SCRATCH_DIR     also the binding refusals (writes sparse files of the model's size, a few MB on disk)
#include "loader.hpp"
#include "memory.hpp"
#include "upload.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <mutex>
#include <string>
#include <vector>

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

using namespace strata::nano;

static int failures = 0;
#define CHECK(c) do { if (!(c)) { std::fprintf(stderr, "FAIL %s:%d %s\n", __FILE__, __LINE__, #c); ++failures; } } while (0)

static void test_meminfo() {
    const MemInfo m = parse_meminfo("MemTotal:       64296928 kB\nMemFree: 1 kB\nMemAvailable:   36700160 kB\n"
                                    "SwapTotal: 8388604 kB\nSwapFree: 6000000 kB\n");
    CHECK(m.total == 64296928ull * 1024);
    CHECK(m.available == 36700160ull * 1024);
    CHECK(m.swap_total == 8388604ull * 1024);
    bool threw = false;
    try { parse_meminfo("MemTotal: 1 kB\n"); } catch (const std::exception&) { threw = true; }
    CHECK(threw);
}

static void test_admission() {
    // Plan 2.4: default layout 42.56 GiB, all fixed 38.46 GiB (with the 1.5 + 1 + 2 GiB of the other parts).
    const auto layouts = plan_layouts();
    const Footprint d = plan_footprint(layouts[0]);
    const Footprint f = plan_footprint(layouts[1]);
    CHECK(d.host_tier == (14336ull - 2109) * 3342336ull);
    CHECK(f.host_tier == (14336ull - 2109 - 1316) * 3342336ull);
    CHECK(std::abs(double(d.total()) / double(kGiB) - 42.56) < 0.01);
    CHECK(std::abs(double(f.total()) / double(kGiB) - 38.46) < 0.01);
    MemInfo m;
    m.total = 64296928ull * 1024;
    // Enough for the default layout.
    m.available = d.total() + 12 * kGiB;
    Admission a = admit(m, layouts);
    CHECK(a.admitted && a.layout.name == layouts[0].name);
    // One byte short for the default layout: the all-fixed layout is taken.
    m.available = d.total() + 12 * kGiB - 1;
    a = admit(m, layouts);
    CHECK(a.admitted && a.layout.name == layouts[1].name);
    // Short for both: refused, with a reason.
    m.available = f.total() + 12 * kGiB - 1;
    a = admit(m, layouts);
    CHECK(!a.admitted);
    CHECK(a.report.find("refused") != std::string::npos);
    // Less available than the footprint itself: refused, no wrap-around.
    m.available = 10 * kGiB;
    a = admit(m, layouts);
    CHECK(!a.admitted);
    // A layout with more slots than experts is an error.
    bool threw = false;
    try { plan_footprint(Layout{"x", 14336, 1}); } catch (const std::exception&) { threw = true; }
    CHECK(threw);
}

static void test_guard() {
    Guard g;   // reserve 12 GiB, margin 1 GiB
    MemInfo m;
    m.available = 30 * kGiB;
    CHECK(g.sample(m, 10 * kGiB) == Guard::Action::None);              // 20 GiB nobody uses
    CHECK(g.sample(m, 18 * kGiB + kGiB / 2) == Guard::Action::StopPromotion);   // 11.5
    CHECK(g.sample(m, 20 * kGiB) == Guard::Action::ReleaseAdaptive);   // 10
    CHECK(g.smallest() == int64_t(10 * kGiB));
    g.new_request();
    CHECK(g.sample(m, 0) == Guard::Action::None);
    CHECK(g.smallest() == int64_t(30 * kGiB));
}

static void test_steady() {
    SteadyDetector s(4);
    int fired = 0;
    // rising: 0.25, 0.5, 0.75, then flat 0.75 -> steady at the end of window 4
    const int hits[] = {1, 2, 3, 3};
    for (int w = 0; w < 4; ++w)
        for (int t = 0; t < 4; ++t) fired += s.token(t == 0 ? uint64_t(hits[w]) * 4 : 0, 4) ? (w + 1) * 10 : 0;
    CHECK(fired == 40);
    CHECK(s.steady());
}

// The upload hash is a sum over words: chunks at aligned offsets in any order give the whole buffer's hash, and a
// chunk at the wrong offset or a changed byte gives another.
static void test_upload_hash() {
    std::vector<uint8_t> b(3 * 4096 + 13);
    for (size_t i = 0; i < b.size(); ++i) b[i] = uint8_t(i * 131 + 7);
    const uint64_t whole = upload_host_hash(256, b.data(), b.size());
    const uint64_t parts = upload_host_hash(256 + 4096, b.data() + 4096, b.size() - 4096) + upload_host_hash(256, b.data(), 4096);
    CHECK(whole == parts);
    CHECK(upload_host_hash(256 + 4096, b.data(), 4096) != upload_host_hash(256, b.data(), 4096));
    b[5000] ^= 1;
    CHECK(upload_host_hash(256, b.data(), b.size()) != whole);
    std::vector<uint8_t> z(64, 0);
    CHECK(upload_host_hash(0, z.data(), z.size()) == 0);
}

static void test_checks() {
    // BF16: 1.0, -2^-10, +0, -0, NaN, +inf
    const uint16_t bf[] = {0x3f80, 0xba80, 0x0000, 0x8000, 0x7fc0, 0x7f80};
    TensorCheck c;
    check_chunk(kBF16, reinterpret_cast<const uint8_t*>(bf), sizeof bf, c);
    CHECK(c.bad == 2);
    CHECK(c.min_nonzero == 0x1p-10f);
    // F32: one NaN
    const float f[] = {1.0f, std::numeric_limits<float>::quiet_NaN(), -0.0f};
    TensorCheck cf;
    check_chunk(kF32, reinterpret_cast<const uint8_t*>(f), sizeof f, cf);
    CHECK(cf.bad == 1);
    // MXFP4: two blocks, the second with the NaN scale
    uint8_t mx[34] = {};
    mx[0] = 127;
    mx[17] = 0xff;
    TensorCheck cm;
    check_chunk(kMXFP4, mx, sizeof mx, cm);
    CHECK(cm.bad == 1);
}

static void test_reader(const std::string& dir) {
    // A file of 3 MiB + 123 bytes with a known pattern; items at unaligned offsets, direct and buffered.
    const std::string path = dir + "/nano-unit-reader.bin";
    const uint64_t size = (3ull << 20) + 123;
    {
        std::ofstream o(path, std::ios::binary);
        for (uint64_t i = 0; i < size; ++i) o.put(char((i * 131 + 7) & 0xff));
    }
    for (bool direct : {true, false}) {
        std::vector<ReadItem> items = {{nullptr, 5, 1000000, 0, 0}, {nullptr, 2000001, size - 2000001, 0, 0}};
        std::vector<TensorCheck> checks(1);
        std::vector<uint8_t> seen(size, 0);
        std::mutex lock;
        bool ok = true;
        QueuedReader r(path, 3, 1 << 16, direct);
        r.run(items, [&](const ReadItem& it, uint64_t at, const uint8_t* d, uint64_t len) {
            std::lock_guard g(lock);
            for (uint64_t i = 0; i < len; ++i) {
                const uint64_t o = it.offset + at + i;
                if (d[i] != uint8_t((o * 131 + 7) & 0xff)) ok = false;
                ++seen[o];
            }
        }, checks);
        CHECK(ok);
        uint64_t covered = 0;
        for (uint8_t s : seen) { CHECK(s <= 1); covered += s; }
        CHECK(covered == 1000000 + size - 2000001);
        // past the end of the file: a short read is an error
        std::vector<ReadItem> bad = {{nullptr, size - 10, 20, 0, 0}};
        bool threw = false;
        try { r.run(bad, [](const ReadItem&, uint64_t, const uint8_t*, uint64_t) {}, checks); }
        catch (const std::exception&) { threw = true; }
        CHECK(threw);
    }
    std::remove(path.c_str());
}

// Sparse copy of the model: the header bytes, then a hole up to the full size. Optionally patch bytes of the header.
static std::string sparse_copy(const std::string& model, const std::string& dir, const std::string& name,
                               const std::string& find = "", const std::string& replace = "") {
    Model m(model);
    const uint64_t head = m.file().data_start();
    std::vector<char> buf(head);
    {
        std::ifstream in(model, std::ios::binary);
        in.read(buf.data(), std::streamsize(head));
        if (!in) throw std::runtime_error("cannot read the header");
    }
    if (!find.empty()) {
        auto it = std::search(buf.begin(), buf.end(), find.begin(), find.end());
        if (it == buf.end() || find.size() != replace.size()) throw std::runtime_error("patch target not found");
        std::copy(replace.begin(), replace.end(), it);
    }
    const std::string path = dir + "/" + name;
    const int fd = ::open(path.c_str(), O_CREAT | O_TRUNC | O_WRONLY, 0600);
    if (fd < 0 || ::write(fd, buf.data(), head) != ssize_t(head) || ::ftruncate(fd, off_t(m.file().file_size())) != 0)
        throw std::runtime_error("cannot write " + path);
    ::close(fd);
    return path;
}

static bool refuses(const std::string& path, const char* expect) {
    try {
        Model m(path);
    } catch (const std::exception& e) {
        const bool ok = std::strstr(e.what(), expect) != nullptr;
        if (!ok) std::fprintf(stderr, "refused for another reason: %s\n", e.what());
        return ok;
    }
    return false;
}

static void test_binding(const std::string& model, const std::string& dir) {
    // the unchanged header binds (stream constants of the hole read as zero, which passes the range checks)
    const std::string same = sparse_copy(model, dir, "nano-same.gguf");
    { Model m(same); CHECK(m.census() == Census::expected()); }
    std::remove(same.c_str());
    struct Case { const char* name; std::string find, replace; const char* expect; } cases[] = {
        {"pre", "tekken-num3", "tekken-num4", "tokenizer.ggml.pre"},
        {"arch", "nemochonk.router_bias_space", "nemochonk.router_bias_spacf", "unknown metadata key"},
        {"tensor", "blk.39.ffn_down.weight", "blk.39.ffn_dowX.weight", "missing tensor blk.39.ffn_down.weight"},
    };
    for (const Case& c : cases) {
        const std::string p = sparse_copy(model, dir, std::string("nano-") + c.name + ".gguf", c.find, c.replace);
        CHECK(refuses(p, c.expect));
        std::remove(p.c_str());
    }
}

int main(int argc, char** argv) {
    test_meminfo();
    test_admission();
    test_guard();
    test_steady();
    test_upload_hash();
    test_checks();
    const std::string dir = argc > 2 ? argv[2] : ".";
    test_reader(dir);
    if (argc > 2) test_binding(argv[1], dir);
    std::printf("%s (%d failures)\n", failures ? "FAILED" : "passed", failures);
    return failures ? 1 : 0;
}
