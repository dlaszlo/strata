// Exercise Q36's actual producer, ring and writer with host-only CUDA copies.
#include <algorithm>
#include <cassert>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <thread>

using cudaStream_t = void*;
using cudaEvent_t = int*;
constexpr int cudaEventDisableTiming = 1, cudaEventBlockingSync = 2, cudaHostAllocDefault = 0;
constexpr int cudaMemcpyDeviceToDevice = 0, cudaMemcpyDeviceToHost = 1;
static std::mutex transfer_mutex;
static std::condition_variable transfer_cv;
static bool transfers_ready = true;

template<class T>
int cudaMalloc(T** out, size_t bytes) { *out = static_cast<T*>(std::malloc(bytes)); return *out ? 0 : 1; }
template<class T>
int cudaHostAlloc(T** out, size_t bytes, int) { return cudaMalloc(out, bytes); }
int cudaFree(void* ptr) { std::free(ptr); return 0; }
int cudaFreeHost(void* ptr) { return cudaFree(ptr); }
int cudaSetDevice(int) { return 0; }
int cudaEventCreateWithFlags(cudaEvent_t* event, int) { *event = new int(0); return 0; }
int cudaEventDestroy(cudaEvent_t event) { delete event; return 0; }
int cudaEventRecord(cudaEvent_t, cudaStream_t) { return 0; }
int cudaEventSynchronize(cudaEvent_t) {
    std::unique_lock lock(transfer_mutex);
    transfer_cv.wait(lock, [] { return transfers_ready; });
    return 0;
}
int cudaMemcpyAsync(void* dst, const void* src, size_t bytes, int, cudaStream_t) {
    std::memcpy(dst, src, bytes);
    return 0;
}
int cudaMemcpy2DAsync(void* dst, size_t dp, const void* src, size_t sp, size_t width, size_t height, int,
                      cudaStream_t) {
    for (size_t y = 0; y < height; ++y)
        std::memcpy(static_cast<char*>(dst) + y * dp, static_cast<const char*>(src) + y * sp, width);
    return 0;
}
int cudaMemset2DAsync(void* ptr, size_t pitch, int value, size_t width, size_t height, cudaStream_t) {
    for (size_t y = 0; y < height; ++y) std::memset(static_cast<char*>(ptr) + y * pitch, value, width);
    return 0;
}
#define CK(call) do { if ((call) != 0) std::abort(); } while (false)
#include "../../src/qwen35/q36_expert_record.cuh"

namespace ER = strata::expert_record;
namespace ET = strata::qwen35::expert_trace;
using W = ET::Work;
constexpr int layers = 40, experts = 16, top_k = 8, blob = 96, stride = 128;

int main(int argc, char** argv) {
    if (argc != 3 && argc != 4) return 2;
    const std::string_view fault = argc == 4 ? argv[3] : "";
    FILE* file = std::fopen(argv[1], "w");
    if (!file) return 2;
    std::vector<ER::Pool> pools;
    for (int l = 0; l <= layers; ++l) {
        ER::Pool pool("gpu0.layer" + std::to_string(l), "gpu0", "primary", stride);
        pool.layer = l;
        for (int i = 0; i < (l == 0 ? 4 : experts); ++i) pool.owners.push_back(l * experts + i);
        pools.push_back(std::move(pool));
    }
    const int peer_pool = int(pools.size());
    pools.emplace_back("gpu1.layer0", "gpu1", "peer", stride, std::vector<int>{4, 5});
    pools.back().layer = 0;
    std::vector<int> backing;
    for (int i = 0; i < experts; ++i) backing.push_back(i);
    pools.emplace_back("ram.layer0", "ram", "backing", stride, backing);
    pools.back().layer = 0;

    ET::Recorder trace(file, std::string_view(argv[2]) == "detailed", experts, top_k, 8, 5, layers + 1,
                       layers, 0, 1, "host Ornith fixture", std::vector<size_t>((layers + 1) * experts, blob),
                       std::move(pools));
    W work;
    trace.request_begin(0, "ornith-0", 5);

    auto stage = [&](int start, int count, bool card) {
        ER::Movement move{card ? "card" : "ram", "card", card ? "q36-stage-card" : "q36-stage-ram",
                          uint64_t(count * stride), start};
        move.visit = 0;
        move.body_count = count;
        trace.movement(move);
    };
    auto card_routes = [&](int l, int n) {
        int32_t ids[5 * top_k];
        for (int i = 0; i < n * top_k; ++i) ids[i] = i % top_k;
        trace.device_routes(l, n, ids, nullptr);
    };
    trace.begin_forward(5, false, work, nullptr, [](int r) { return ER::Row{0, r, -1, ER::prompt}; });
    const bool drop = fault == "drop";
    if (drop) {
        std::lock_guard lock(transfer_mutex);
        transfers_ready = false;  // no writer can retire the first forward
    }
    stage(0, 2, true);
    if (fault == "stage-overlap") {
        stage(1, 15, false);  // full coverage, but expert 1 is copied twice
    } else {
        stage(2, 14, false);  // includes resident experts 2 and 3, and peer experts 4 and 5
    }
    trace.path(0, ET::Path::streamed);
    trace.path(1, ET::Path::prompt);
    work[W::prompt_layers] = 2;
    work[W::stage_card_copies] = work[W::stage_ram_copies] = 1;
    work[W::stage_card_bytes] = 2 * stride;
    work[W::stage_ram_bytes] = (fault == "stage-overlap" ? 15 : 14) * stride;
    for (int l = 0; l < layers; ++l) card_routes(l, 5);
    trace.end_forward(work, nullptr);

    if (drop) {
        for (int i = 1; i <= 50; ++i) trace.request_begin(i % 2 + 1, "backpressure", 0);
        {
            std::lock_guard lock(transfer_mutex);
            transfers_ready = true;
        }
        transfer_cv.notify_all();
        trace.close(work);
        return 0;
    }

    trace.prompt_done(0, 5);
    auto hybrid = [&](int n, bool swapped, bool planned, bool reference) {
        trace.path(0, ET::Path::hybrid);
        if (planned) trace.peer_plan(0, false, reference);
        for (int i = 0; i < n * top_k; ++i) {
            const int expert = i % top_k;
            const int kind = expert < (swapped ? 3 : 4) ? 0 :
                             planned && (expert == 4 || (expert == 5 && !swapped)) ? 2 : 1;
            trace.hybrid_pick(0, i, expert, kind);
        }
        const int gpu = swapped ? 3 : 4;
        const int peer_experts = !planned ? 0 : swapped ? 1 : 2;
        const int peer = peer_experts * n;
        work[W::hybrid_card] += gpu * n;
        work[W::cpu] += (top_k - gpu - peer_experts) * n;
        if (planned) work[W::tier_misses] += (top_k - gpu - peer_experts) * n;
        if (peer) {
            trace.movement({"ram", "peer", "q36-peer-input", 384});
            trace.movement({"peer", "ram", "q36-peer-output", uint64_t(peer * 32)});
            trace.movement({"card", "ram", "q36-peer-activation-download", uint64_t(n * 64)});
            work[W::peer_activation_download_bytes] += n * 64;
            work[W::tier_in] += 384;
            work[W::tier_out] += peer * 32;
            work[W::tier_blob] += peer_experts * blob;
            work[W::tier_hits] += peer;
            work[W::peer] += peer;
            work[W::peer_launches]++;
            work[reference ? W::cpu_shadow : W::cpu_skips] += peer;
            if (reference) {
                ER::Movement check{"peer", "ram", "q36-peer-check"};
                check.units = peer;
                trace.movement(check);
                work[W::check_rows] += peer;
            }
        }
        if (fault != "merge-hook-and-counter") work[W::merge_bytes] += n * top_k * 36;
        if (fault != "merge-hook" && fault != "merge-hook-and-counter")
            trace.movement({"ram", "card", "q36-merge-upload", uint64_t(n * top_k * 36)});
        for (int l = 1; l < layers; ++l) card_routes(l, n);
        trace.end_forward(work, nullptr);
    };

    trace.request_begin(1, "ornith-1", 1);
    trace.begin_forward(3, false, work, nullptr, [](int r) {
        if (r == 2) return ER::Row{1, 0, -1, ER::prompt};
        return ER::Row{0, 5 + r, r, ER::verify, r - 1};
    });
    hybrid(3, false, true, false);
    trace.prompt_done(1, 1);
    trace.verdict(0, 2, fault == "verdict-hook-and-counter" ? 2 : 1);
    ++work[W::offered];
    ++work[fault == "verdict-hook-and-counter" ? W::accepted : W::rejected];

    trace.begin_replacement(0, work);
    ER::Movement primary{"ram", "card", "q36-primary-swap", blob, 8, 0, 3, 3};
    primary.visit = 0;
    trace.movement(primary);
    ++work[W::primary_swaps];
    trace.end_replacement(work);

    trace.begin_replacement(0, work);
    ER::Movement peer{"ram", "peer", "q36-peer-swap", blob, 9, peer_pool, 1, 5};
    peer.visit = 0;
    peer.pending = true;
    trace.movement(peer);
    ++work[W::peer_swaps];
    work[W::peer_swap_bytes] += blob;
    trace.end_replacement(work, reinterpret_cast<cudaStream_t>(1));

    trace.begin_forward(1, false, work, nullptr, [](int) { return ER::Row{1, 1, -1, ER::decode}; });
    hybrid(1, true, false, false);   // peer planner ineligible, even though its pool has a selected expert
    trace.begin_forward(2, false, work, nullptr, [](int r) { return ER::Row{0, 6 + r, r, ER::verify, r - 1}; });
    hybrid(2, true, true, true);     // reference CPU computations are counted apart from executor lanes
    trace.verdict(0, 2, 2);
    ++work[W::offered];
    ++work[W::accepted];

    trace.begin_forward(2, true, work, nullptr, [](int r) { return ER::Row{r, 1, -1, ER::draft}; });
    card_routes(layers, 2);
    trace.end_forward(work, nullptr);

    trace.request_end(1);
    trace.request_end(0, 2, 1);  // the engine kept one of the two proposed drafts
    trace.close(work);
}
