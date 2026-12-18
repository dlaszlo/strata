// nano-unit: unit tests of the Nano loader parts that need no model file (memory accounting and guard).
#include "memory.hpp"

#include <cmath>

#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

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

int main() {
    test_meminfo();
    test_admission();
    test_guard();
    std::printf("%s (%d failures)\n", failures ? "FAILED" : "passed", failures);
    return failures ? 1 : 0;
}
