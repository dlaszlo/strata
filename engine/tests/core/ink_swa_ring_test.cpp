// Unit test of strata/core/ink_swa_ring.hpp: a prompt pass never writes more tokens into a sliding-window K/V ring than the ring can take
// without overwriting a key a query of the same pass still reads. No GPU.
#include "strata/core/ink_swa_ring.hpp"

#include <cstdio>

using strata::core::ink_swa_pass_keeps_window;
using strata::core::ink_swa_pass_rows;

static int g_fail = 0;
static void expect(bool ok, const char* what) {
    if (!ok) { std::printf("FAIL: %s\n", what); ++g_fail; }
}

int main() {
    using strata::core::ink_ls_peer_rows;
    expect(ink_ls_peer_rows(2048, 512, 1, 2, 32) == 512, "one pass on the coda card");
    expect(ink_ls_peer_rows(2048, 513, 1, 2, 32) == 544, "room for padded kernels");
    expect(ink_ls_peer_rows(2048, 16, 1, 2, 32) == 32, "tree verification still fits");
    expect(ink_ls_peer_rows(2048, 0, 1, 2, 32) == 2048, "default unchanged");
    expect(ink_ls_peer_rows(512, 2048, 1, 2, 32) == 512, "short chunk");
    expect(ink_ls_peer_rows(2048, 512, 2, 2, 32) == 2048, "multi-slot unchanged");
    expect(ink_ls_peer_rows(2048, 512, 1, 3, 32) == 2048, "multi-peer unchanged");
    constexpr int kWin = 1024;
    // the reference check finds the reported case: ring of 16+ slots (window + 32), a 64-token pass at 1024
    expect(!ink_swa_pass_keeps_window(kWin + 32, kWin, 1024, 64), "window + 32 ring, 64-token pass at 1024 must lose keys");
    expect(ink_swa_pass_keeps_window(kWin + 32, kWin, 1024, 32), "window + 32 ring, 32-token pass at 1024 keeps its window");
    expect(ink_swa_pass_keeps_window(kWin + 32, kWin, 1024, 33), "the bound itself: cap - win + 1 tokens still fit");
    expect(!ink_swa_pass_keeps_window(kWin + 32, kWin, 1024, 34), "one past the bound loses a key");
    expect(!ink_swa_pass_keeps_window(kWin + 32, kWin, 1024, 512), "the old chunking (512 tokens per pass) on the 16+ slot ring loses keys");

    // the old per-slot chunking (max_batch tokens per pass) on the ring of 16+ slots loses keys; the rule's pass size does not
    const int caps[] = {kWin + 32, kWin + 64, kWin + 512, kWin + 2048};
    const int batches[] = {16, 64, 256, 512, 2048};
    const int starts[] = {0, 7, 1000, 1024, 1056, 3000, 70001};
    for (int cap : caps) {
        for (int mb : batches) {
            const int rows = ink_swa_pass_rows(cap, kWin, mb);
            expect(rows >= 1 && rows <= mb, "rows within 1 .. max_batch");
            expect(rows == mb || rows == cap - kWin, "rows is max_batch or what the ring takes");
            for (int p0 : starts) {
                if (!ink_swa_pass_keeps_window(cap, kWin, p0, rows)) {
                    std::printf("  cap %d max_batch %d p0 %d rows %d\n", cap, mb, p0, rows);
                    expect(false, "a pass of the rule's size keeps every window key");
                }
            }
        }
    }
    // the daily one-slot ring (window + max(max_batch, 64)) keeps the full max_batch pass: its prompt chunking does not change
    for (int mb : batches) expect(ink_swa_pass_rows(kWin + std::max(mb, 64), kWin, mb) == mb, "one-slot ring: rows == max_batch");
    std::printf("%s\n", g_fail ? "FAIL" : "PASS");
    return g_fail ? 1 : 0;
}
