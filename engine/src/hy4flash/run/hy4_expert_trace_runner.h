// Included in Runner so the hooks use its actual expert tables and streams.
std::unique_ptr<ExpertTrace> expert_trace;
std::array<hipEvent_t, 8> trace_fences{};
int32_t* trace_graph_ids = nullptr;
er::Phase trace_phase = er::decode;
const TreeSpec* trace_tree = nullptr;
er::Hy4Work trace_spec_work{};
CpuExpertStats trace_cpu_start{};
uint64_t trace_streamed_start = 0, trace_promotes_start = 0, trace_tail_start = 0;
uint64_t trace_prompt_bytes_start = 0, trace_prompt_copies_start = 0, trace_decode_copies_start = 0;
uint64_t trace_rows_start = 0, trace_prompt_rows = 0, trace_spec_rows = 0;

bool trace_init(const std::string& model, std::string& err) {
    const char* path = std::getenv("STRATA_EXPERT_RECORD");
    if (!path || !*path) return true;
    const char* mode = std::getenv("STRATA_EXPERT_RECORD_MODE");
    if (mode && std::strcmp(mode, "counters") && std::strcmp(mode, "detailed")) {
        err = "invalid STRATA_EXPERT_RECORD_MODE";
        return false;
    }
#ifdef STRATA_HY4_DISTRIBUTED
    if (remote_experts) { err = "expert recording requires local Hy4 expert executors"; return false; }
#endif
    // HY4_LAYER_SPAN prompt spans (forward_span) move and run experts outside the recorded per-chunk path
    if (span_max >= 2) { err = "expert recording does not cover HY4_LAYER_SPAN prompt spans; unset HY4_LAYER_SPAN"; return false; }
    std::vector<uint32_t> size_by_rank;
    std::vector<uint16_t> by_rank, codes;
    if (!CpuExperts::read_body_bytes(model, size_by_rank, err) ||
        !CpuExperts::read_rank_table(model, by_rank, codes, err)) return false;
    constexpr int count = ExpertTrace::layers * ExpertTrace::experts;
    if (size_by_rank.size() != count || by_rank.size() != count) {
        err = "unexpected Hy4 expert directory geometry";
        return false;
    }
    std::vector<size_t> sizes(count);
    for (int i = 0; i < count; ++i) sizes[i / 512 * 512 + by_rank[i]] = size_by_rank[i];
    const std::string gpu = "gpu" + std::to_string(g.primary_gpu);
    std::vector<er::Pool> pools;
    pools.emplace_back("hy4-adaptive", gpu, "adaptive", vcache_slot_bytes);
    pools.emplace_back("hy4-cold", "ram", "cold", cpu.cold_slot_bytes());
    pools.emplace_back("hy4-local", gpu, "static");
    pools.emplace_back("hy4-ram", "ram", "backing");
    pools.emplace_back("hy4-mapped", "ram", "backing");
    for (const auto& pr : g.peers)
        pools.emplace_back("hy4-peer" + std::to_string(pr.dev), "gpu" + std::to_string(pr.dev), "peer");
    for (const auto& slot : vslots)
        pools[ExpertTrace::adaptive_pool].owners.push_back(slot.layer < 0 ? -1 : slot.layer * 512 + slot.expert);
    pools[ExpertTrace::cold_pool].owners.assign(cpu.cold_slots(), -1);
    for (int key = 0; key < count; ++key) {
        const int tier = g.experts[key].tier;
        if (tier == 0) pools[2].owners.push_back(key);
        else if (tier == 2) pools[3].owners.push_back(key);
        else if (tier == 1) pools[4].owners.push_back(key);
        else if (tier == 4) {
            for (size_t p = 0; p < g.peers.size(); ++p)
                if (g.peers[p].experts[key].tier == 0) pools[5 + p].owners.push_back(key);
        }
    }
    FILE* file = std::fopen(path, "wb");
    if (!file) { err = "cannot open Hy4 expert recording"; return false; }
    expert_trace.reset(new ExpertTrace(file, mode && !std::strcmp(mode, "detailed"),
                                      g.primary_gpu, std::move(sizes), std::move(pools)));
    expert_trace->start(model.c_str());
    size_t i = 0;
    for (auto& p : expert_trace->buffers.storage()) {
        HCK(hipHostMalloc((void**)&p.ids, (size_t)41 * std::max(Tc, 8) * 16 * sizeof(int32_t), hipHostMallocDefault));
        HCK(hipEventCreateWithFlags(&trace_fences[i], hipEventDisableTiming | hipEventBlockingSync));
        const hipEvent_t event = trace_fences[i++];
        p.fence = [event, device = g.primary_gpu] {
            return hipSetDevice(device) == hipSuccess && hipEventSynchronize(event) == hipSuccess;
        };
    }
#if HY4_HAS_GRAPHS
    if (cuda_graph_on && !hyb)
        HCK(hipMalloc((void**)&trace_graph_ids, (size_t)41 * 8 * 16 * sizeof(int32_t)));
#endif
    return true;
}

void trace_stop() {
    vcache_flush();
    expert_trace->stop();
    size_t i = 0;
    for (auto& p : expert_trace->buffers.storage()) {
        if (trace_fences[i]) (void)hipEventDestroy(trace_fences[i]);
        ++i;
        if (p.ids) (void)hipHostFree(p.ids);
    }
    if (trace_graph_ids) (void)hipFree(trace_graph_ids);
}

void trace_request(const char* id, int prompt) {
    trace_spec_work = {};
    trace_phase = er::prompt;
    trace_cpu_start = cpu.stats();
    trace_streamed_start = dec_pcie_bytes;
    trace_promotes_start = vc_promotes;
    trace_tail_start = tail_skipped_pairs;
    trace_prompt_bytes_start = pf_dma_bytes;
    trace_prompt_copies_start = pf_dma_experts;
    trace_decode_copies_start = dec_pcie_gpu_experts;
    trace_rows_start = forward_rows;
    trace_prompt_rows = trace_spec_rows = 0;
    expert_trace->begin(id, prompt);
}

void trace_finish_prompt(int processed) {
    trace_prompt_rows = processed;
    trace_phase = er::decode;
}

void trace_end_request(int generated) {
    const auto st = cpu.stats();
    auto trace_work = trace_spec_work;
    trace_work[er::Hy4Work::prompt] = trace_prompt_rows;
    trace_work[er::Hy4Work::decode] += forward_rows - trace_rows_start - trace_prompt_rows - trace_spec_rows;
    trace_work[er::Hy4Work::cpu_pairs] = st.pairs - trace_cpu_start.pairs;
    trace_work[er::Hy4Work::cpu_skips] = st.skipped_unresident - trace_cpu_start.skipped_unresident;
    trace_work[er::Hy4Work::cold_reads] = st.cold_reads - trace_cpu_start.cold_reads;
    trace_work[er::Hy4Work::cold_hits] = st.cold_hits - trace_cpu_start.cold_hits;
    trace_work[er::Hy4Work::cold_bytes] = st.cold_bytes - trace_cpu_start.cold_bytes;
    trace_work[er::Hy4Work::cold_errors] = st.cold_errors - trace_cpu_start.cold_errors;
    trace_work[er::Hy4Work::streamed_bytes] = dec_pcie_bytes - trace_streamed_start;
    trace_work[er::Hy4Work::promotes] = vc_promotes - trace_promotes_start;
    trace_work[er::Hy4Work::tail] = tail_skipped_pairs - trace_tail_start;
    trace_work[er::Hy4Work::prompt_bytes] = pf_dma_bytes - trace_prompt_bytes_start;
    trace_work[er::Hy4Work::prompt_copies] = pf_dma_experts - trace_prompt_copies_start;
    trace_work[er::Hy4Work::decode_copies] = dec_pcie_gpu_experts - trace_decode_copies_start;
    trace_work[er::Hy4Work::generated] = generated;
    expert_trace->end(trace_work);
}

TraceLane trace_engine_lane(int key, bool staged = false, bool cpu = false, bool tail = false) const {
    return resolve_trace_lane(g.experts[key].tier, h_experts[key].pad, staged, cpu, tail);
}

uint16_t* trace_cpu_skips(int layer, int T) const {
    auto* p = expert_trace ? expert_trace->current : nullptr;
    return p ? p->cpu_skips.data() + size_t(layer) * T : nullptr;
}

void trace_routes(int layer, int T, const int32_t* host, const uint8_t* cpu_mask = nullptr,
                  const uint8_t* staged = nullptr, const int* min_rank = nullptr) {
    if (capturing) {
        if (trace_graph_ids)
            HCK(hipMemcpyAsync(trace_graph_ids + (size_t)layer * T * 16, moe_idx,
                               (size_t)T * 16 * sizeof(int32_t), hipMemcpyDeviceToDevice, st));
        return;
    }
    auto* p = expert_trace->current;
    if (!p) return;
    auto& visit = p->visits[layer];
    if (visit.stamp) { p->bad = true; return; }
    visit.stamp = er::now_ns();
    int32_t* dst = p->ids + (size_t)layer * T * 16;
    if (host) std::copy_n(host, (size_t)T * 16, dst);
    else {
        HCK(hipMemcpyAsync(dst, moe_idx, (size_t)T * 16 * sizeof(int32_t), hipMemcpyDeviceToHost, st));
        p->fenced = true;
    }
    for (int e = 0; e < 512; ++e) {
        const auto lane = trace_engine_lane(layer * 512 + e, staged && staged[e],
                                            cpu_mask && cpu_mask[e], min_rank && min_rank[e] >= tail_skip);
        p->bad |= lane.bad;
        visit.lanes[e] = lane.lane;
    }
}

void trace_miss_routes(int ml, int T, const int32_t* ids, const uint8_t* staged, const int* min_rank) {
    uint8_t cpu_mask[512]{};
    if (staged) {
        for (int i = 0; i < T * 16; ++i)
            if (h_use[i] && ids[i] >= 0 && ids[i] < 512) cpu_mask[ids[i]] = 1;
    }
    trace_routes(ml, T, ids, cpu_mask, staged, min_rank);
}

void trace_full_graph(int T) {
    auto* p = expert_trace->current;
    if (!p) return;
    if (!trace_graph_ids) { p->bad = true; return; }
    HCK(hipMemcpyAsync(p->ids, trace_graph_ids, (size_t)41 * T * 16 * sizeof(int32_t),
                       hipMemcpyDeviceToHost, st));
    p->fenced = true;
    for (int l = 0; l < 41; ++l) {
        auto& v = p->visits[l];
        v.stamp = er::now_ns();
        for (int e = 0; e < 512; ++e) v.lanes[e] = trace_engine_lane(l * 512 + e).lane;
    }
}

void trace_stage(const char* reason, int layer, size_t bytes, uint64_t submitted, int key = -1) {
    if (!bytes) return;
    const bool bounce = pf_bounce || std::string_view(reason) == "prompt-stage-hy4-gather";
    er::Movement m{bounce ? "pinned-bounce" : "pinned-arena", "card", reason, bytes, key};
    m.visit = layer;
    m.submitted_ns = submitted;
    m.submission_lower_bound = true;
    m.observed_ns = submitted;
    if (expert_trace->current) expert_trace->current->fenced = true;
    expert_trace->move(m);
}

void trace_promote(const char* reason, const char* source, int slot, int key, int evicted,
                   size_t bytes, bool pending) {
    er::Movement m{source, "card", reason, bytes, key};
    m.pool = ExpertTrace::adaptive_pool;
    m.slot = slot;
    m.evicted = evicted;
    m.pending = m.defer_ready = pending;
    m.submitted_ns = m.observed_ns = er::now_ns();
    m.submission_lower_bound = true;
    if (!pending && expert_trace->current) expert_trace->current->fenced = true;
    expert_trace->move(m);
}

void trace_publish_promotion(int slot, int key) {
    er::Movement m{"card", "card", "hy4-promote-ready", 0, key};
    m.storage_slot = slot;
    m.observed_ns = er::now_ns();
    expert_trace->move(m);
}

void trace_pf_group(int layer, const PfGroup& group, uint64_t submitted) {
    auto* p = expert_trace->current;
    if (!p || group.runs.empty()) return;
    size_t bytes = 0;
    for (int e = 0; e < 512; ++e) {
        const auto view = cpu.view(layer, e);
        if (!view.body) continue;
        const auto addr = reinterpret_cast<uintptr_t>(view.body);
        const auto end = std::upper_bound(group.runs.begin(), group.runs.end(), addr,
                                        [](uintptr_t v, const PfRun& r) {
                                            return v < reinterpret_cast<uintptr_t>(r.host);
                                        });
        if (end == group.runs.begin()) continue;
        const auto& run = *std::prev(end);
        const size_t padded = (size_t(view.body_bytes) + 4095) & ~size_t(4095);
        if (addr - reinterpret_cast<uintptr_t>(run.host) + padded > run.bytes) continue;
        if (p->visits[layer].staged[e]) p->bad = true;
        p->visits[layer].staged[e] = 1;
        bytes += padded;
        trace_stage("prompt-stage-hy4-full", layer, padded, submitted, layer * 512 + e);
    }
    if (bytes != group.total_bytes) p->bad = true;
}
