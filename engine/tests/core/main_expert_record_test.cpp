#include "strata/core/main_expert_record.hpp"
#include "strata/kernels/cpu/expert_layout.hpp"

namespace trace = strata::core::expert_trace;
namespace er = strata::expert_record;
using Work = er::EngineWork;

int main(int argc, char** argv) {
    if (argc != 5) return 2;
    // A gate can terminate after the first row even with a zero per-token threshold.
    if (trace::draft_route_rows(true, false, 4, 1) != 1 ||
        trace::draft_route_rows(false, false, 4, 2) != 2 ||
        trace::draft_route_rows(false, true, 4, 2) != 4 ||
        trace::draft_route_rows(true, true, 4, 2) != 2 ||
        trace::draft_route_rows(false, false, 0, 0) != 0) return 2;
    strata::kernels::cpu::ExpertLayout layout;
    layout.native = true;
    layout.n_layers = 2;
    layout.n_expert = 2;
    layout.bytes = {512, 1024};
    if (layout.blob_bytes(1, 0) != 1024) return 2;
#if defined(STRATA_HAVE_Q4S)
    layout.sk = true;
    layout.ebytes = {512, 512, 768, 1024};
    if (layout.blob_bytes(1, 0) != 768 || layout.blob_bytes(1, 1) != 1024) return 2;
#endif
    const bool q4 = std::string_view(argv[3]) == "q4";
    const int layers = q4 ? 40 : 48, k = q4 ? 8 : 10, ne = q4 ? 256 : 512;
    const std::string_view scenario = argv[4];
    const bool routed_draft = scenario != "target-only";
    const bool detailed = std::string_view(argv[2]) == "detailed";
    FILE* file = std::fopen(argv[1], "w");
    if (!file) return 2;
    if (!trace::valid_request_id("harness-13_a") || trace::valid_request_id("") ||
        trace::valid_request_id("_a") || trace::valid_request_id("a=1") ||
        trace::valid_request_id(std::string(129, 'a'))) return 2;
    std::vector<er::Pool> pools;
    pools.emplace_back("primary0", "gpu0", "primary", 128);
    pools.emplace_back("primary1", "gpu1", "primary", 128);
    pools.emplace_back("peer", "gpu2", "peer", 128);
    pools.emplace_back("backing", "ram", "backing", 128, std::vector<int>{ne + 20});
    if (routed_draft) pools.emplace_back("mtp", "gpu1", "static", 128);
    for (int l = 0; l < layers; ++l) {
        pools[l < 10 ? 0 : 1].owners.push_back(l * ne);
        pools[2].owners.push_back(l * ne + 1);
    }
    if (routed_draft) for (int e = 0; e < ne; ++e) pools[4].owners.push_back(layers * ne + e);
    trace::Recorder recorder(file, detailed, ne, k, layers, std::vector<size_t>(size_t(layers + routed_draft) * ne, 128),
                              std::move(pools), "host-fixture", {10}, routed_draft ? layers : -1);
    trace::instance.store(&recorder);
    recorder.begin(1, "harness-13_a", 3);
    if (scenario == "no-context") {
        if (trace::target(1, 0) || trace::batch(129, nullptr, nullptr)) return 3;
    }
    {
        trace::RequestContext request(1);
        auto mixed = trace::target(2, 1);
        auto verify = trace::target(3, 2);
        auto tree = trace::target(1, 2, true);
        if (!mixed || mixed->rows[0].phase != er::prompt || mixed->rows[1].phase != er::decode ||
            !verify || verify->rows[2].phase != er::verify || verify->rows[2].parent != 1 ||
            !tree || tree->rows[0].phase != er::verify) return 3;
        trace::AttachForward attach(verify);
        trace::ForwardScope stage(trace::target(3, 2));
        if (stage.owns || stage.forward != verify || trace::attached_forward != verify) return 3;
        {
            trace::RequestContext peer_request(3);
            trace::AttachForward peer_attach(mixed);
            if (trace::request_slot != 3 || trace::attached_forward != mixed) return 3;
        }
        if (trace::request_slot != 1 || trace::attached_forward != verify) return 3;
    }
    if (trace::request_slot != -1 || trace::attached_forward) return 3;
    if (scenario == "batch-context") {
        recorder.begin(3, "second", 2);
        const int slots[] = {1, 1, 3, 3, 1, 1, -1};
        const int64_t pos[] = {2, 3, 0, 1, 4, 5, 0};
        auto batch = trace::batch(7, slots, pos);
        if (!batch || !batch->window || batch->rows[0].branch != 0 || batch->rows[1].branch != 1 ||
            batch->rows[2].phase != er::prompt || batch->rows[3].phase != er::decode ||
            batch->rows[4].branch != 2 || batch->rows[5].parent != 2 || batch->rows[6].slot != 62 ||
            batch->rows[6].phase != er::decode) return 3;
        int wide_slots[128];
        int64_t wide_positions[128];
        for (int i = 0; i < 128; ++i) {
            wide_slots[i] = i < 64 ? 1 : 3;
            wide_positions[i] = 2 + i % 64;
        }
        auto wide = trace::batch(128, wide_slots, wide_positions);
        if (!wide || wide->rows[63].branch != 63 || wide->rows[64].branch != 0 ||
            wide->rows[127].slot != 3 || wide->rows[127].parent != 62) return 3;
        recorder.end(3);
    }
    auto route = [&](trace::Forward& f, int visit, int first, int n) {
        std::vector<int32_t> ids(size_t(n) * k);
        for (int r = 0; r < n; ++r)
            for (int i = 0; i < k; ++i)
                ids[size_t(r) * k + i] = i < 2 ? i : i + (first + r) * k;
        const auto lane = [&](int, int expert) {
            if (scenario == "unavailable" && expert == 2) return er::unavailable;
            if (f.first_visit == layers || expert == 0) return er::card;
            if (expert == 1) return er::peer;
            return expert % 2 == 0 ? er::cpu_ram : er::staged_ram;
        };
        f.account(visit, first, n, [&](Work& work, int row) {
            if (f.first_visit == layers) { ++work[Work::drafts]; return; }
            for (int i = 0; i < k; ++i) {
                const auto where = lane(i, ids[row * k + i]);
                work[Work::lookups] += where == er::card || where == er::cpu_ram;
                work[Work::hits] += where == er::card;
                work[Work::peer] += where == er::peer;
                work[Work::cpu] += where == er::cpu_ram;
                work[Work::staged] += where == er::staged_ram;
            }
        });
        const int stage = recorder.stage(visit);
        const bool mismatch = visit == 0 && first == 1 && scenario == "stage-mismatch";
        f.route(visit, stage + mismatch, visit < 10 ? 0 : 1, first, n, ids.data(), lane);
        if (visit == 0 && first == 0 && scenario == "duplicate-pick")
            f.route(visit, stage, 0, first, n, ids.data(), lane);
    };
    auto prompt = recorder.forward(2, 0, er::prompt, 1);
    // Stages deliver the same two rows independently. The final serializer owns their order.
    std::thread front([&] {
        for (int l = 0; l < 10; ++l) route(*prompt, l, 0, 2);
    });
    for (int l = 10; l < layers; ++l) {
        if (scenario == "missing" && l == 23) continue;
        route(*prompt, l, 0, 2);
    }
    front.join();
    if (scenario == "bad-forward") prompt->bad = true;
    trace::PromptCopies copies(prompt.get());
    copies.submitted(3, 0, 128, er::now_ns());
    copies.submitted(ne - 1, 0, 128, er::now_ns());
    prompt->count_copies(0, 2);
    copies.defer(*prompt, ne, [] { return er::now_ns(); });
    recorder.submit(std::move(prompt));
    {
        trace::RequestContext request(1);
        trace::ForwardScope decode(trace::target(1, 2));
        for (int l = 0; l < layers; ++l) route(*decode.forward, l, 0, 1);
    }

    {
        trace::RequestContext request(1);
        trace::ForwardScope speculative(trace::target(3, 3));
        if (!speculative.owns || speculative.forward != trace::attached_forward) return 3;
        for (int l = 0; l < layers; ++l) {
            route(*speculative.forward, l, 0, 1);
            route(*speculative.forward, l, 1, 2);
        }
    }
    const int32_t tree_path[] = {0, 2};
    if (scenario != "superseded") recorder.commit(1, 2, tree_path);

    auto discarded = recorder.forward(2, 5, er::decode, 1, true);
    discarded->expected_visits = 10;
    for (int l = 0; l < 10; ++l) route(*discarded, l, 0, 2);
    recorder.submit_verdict(std::move(discarded), 0);

    if (scenario == "batch-drafts") {
        recorder.begin(3, "second", 2);
        std::vector<int32_t> ids(3 * 2 * k);
        std::iota(ids.begin(), ids.end(), 0);
        trace::batch_drafts(recorder, 1, 2, 3, ids.data(), [](int i) {
            return i == 0 ? std::pair{3, 5} : std::pair{1, 2};
        });
        recorder.end(3);
    } else if (routed_draft) {
        auto draft = recorder.forward(2, 2, er::draft, 1);
        route(*draft, layers, 0, 1);
        route(*draft, layers, 1, 1);
        recorder.submit(std::move(draft));
    }

    er::Movement swap{"ram", "card", "adaptive-swap", 128, ne + 20, 0, 1, ne};
    swap.pending = swap.defer_ready = true;
    swap.submitted_ns = er::now_ns();
    recorder.movement(swap, uint64_t{1} << 1);
    if (scenario != "missing-ready") recorder.ready(0, 1);
    if (scenario == "stray-ready") recorder.ready(0, 1);
    er::Movement backing{"ram", "ram", "ram-exchange", 128, ne, 3, 0, ne + 20};
    recorder.movement(backing, uint64_t{1} << 1);
    if (scenario == "valid") recorder.report(1, {3, 3, 1, 1, 1, 2, 2, 1});
    recorder.end(1);
    trace::instance.store(nullptr);
    return 0;
}
