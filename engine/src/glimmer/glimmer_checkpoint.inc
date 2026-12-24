// Included inside strata::glimmer, where Impl and the CUDA copy helpers are visible.
// During decode the global K/V prefix stays in place. Only circular caches
// need a host snapshot. Stream global layers at lease switch or shutdown.
bool GlimmerEngine::checkpoint(int n, std::vector<uint8_t>& rings,
                               sessions::Stream* file, bool capture) {
    auto& x = *impl_;
    if (x.paged_batch_active || n <= 0 || n > x.max_ctx) return false;
    const bool reading = file && !file->writing();
    const bool resume = reading || (!file && !capture);
    if (capture && (x.kv_corrupted || x.kv_valid_end != n)) return false;
    if (resume) x.invalidate_cache();
    const auto& cfg = x.model.cfg;
    const auto& df = x.model.df_cfg;
    struct Span { int gpu; uint8_t* data; size_t bytes; bool ring; };
    std::vector<Span> spans;
    uint64_t ring_bytes = 0, total = 0;
    auto add = [&](int gpu, void* data, size_t row, int cap) {
        const size_t bytes = row * (cap ? std::min(n, cap) : n);
        spans.push_back({gpu, static_cast<uint8_t*>(data), bytes, cap != 0});
        if (cap) ring_bytes += bytes;
        total += bytes;
    };
    for (int l = 0; l < cfg.n_layers; ++l) {
        const int gpu = x.model.layers[l].device;
        auto& w = x.ws[gpu];
        const bool swa = cfg.sw_pattern[l] != 0;
        const int cap = swa ? x.target_swa_ring_cap : 0;
        const auto mode = swa ? x.swa_kv_mode : x.global_kv_mode;
        const size_t row = kv_row_bytes_for_mode(mode, cfg.n_kv, cfg.head_dim);
        if (mode == KvMode::Fp16) {
            add(gpu, w.cache_k[l], row, cap);
            add(gpu, w.cache_v[l], row, cap);
        } else {
            add(gpu, w.cache_k8[l], row, cap);
            add(gpu, w.cache_v8[l], row, cap);
        }
    }
    if (df.enabled) {
        const int gpu = x.model.draft_device;
        auto& w = x.ws[gpu];
        const size_t row = sizeof(__half) * df.n_kv * df.head_dim;
        for (int l = 0; l < df.n_layers; ++l) {
            add(gpu, w.df_cache_k[l], row, x.draft_kv_ring_cap);
            add(gpu, w.df_cache_v[l], row, x.draft_kv_ring_cap);
        }
    }
    if (file) {
        // Auto-selected KV formats and ring sizes can differ between launches.
        const int layout[] = {int(x.global_kv_mode), int(x.swa_kv_mode), x.target_swa_ring_cap,
                              x.draft_kv_ring_cap, cfg.n_layers, df.enabled ? df.n_layers : 0};
        int disk[sizeof(layout) / sizeof(int)];
        std::memcpy(disk, layout, sizeof(layout));
        if (!file->pod(disk) || std::memcmp(layout, disk, sizeof(layout)) ||
            (reading ? total != file->remaining() : total > file->remaining())) return false;
    }
    if (ring_bytes > (512ULL << 20)) return false;
    if (capture || reading) rings.resize(ring_bytes);
    if (rings.size() != ring_bytes) return false;
    if (reading) x.ensure_kv_mapped(n);
    int previous = 0;
    GLIMMER_CUDA_CHECK(cudaGetDevice(&previous));
    struct RestoreDevice { int id; ~RestoreDevice() { (void)cudaSetDevice(id); } } restore{previous};
    for (int d = 0; d < x.model.num_gpus; ++d) {
        GLIMMER_CUDA_CHECK(cudaSetDevice(d));
        GLIMMER_CUDA_CHECK(cudaDeviceSynchronize());
    }
    std::vector<uint8_t> buffer(file ? 4u << 20 : 0);
    size_t off = 0;
    for (auto span : spans) {
        if (!file && !span.ring) continue;
        GLIMMER_CUDA_CHECK(cudaSetDevice(span.gpu));
        if (span.ring) {
            auto* host = rings.data() + off;
            if (capture) GLIMMER_CUDA_CHECK(cudaMemcpy(host, span.data, span.bytes, cudaMemcpyDefault));
            if (file && !file->bytes(host, span.bytes)) return false;
            if (resume) GLIMMER_CUDA_CHECK(cudaMemcpy(span.data, host, span.bytes, cudaMemcpyDefault));
            off += span.bytes;
        } else {
            for (size_t i = 0; i < span.bytes; i += buffer.size()) {
                const size_t len = std::min(buffer.size(), span.bytes - i);
                if (!reading) GLIMMER_CUDA_CHECK(cudaMemcpy(buffer.data(), span.data + i, len, cudaMemcpyDefault));
                if (!file->bytes(buffer.data(), len)) return false;
                if (reading) GLIMMER_CUDA_CHECK(cudaMemcpy(span.data + i, buffer.data(), len, cudaMemcpyDefault));
            }
        }
    }
    if (resume) {
        if (x.target_swa_ring_cap) x.target_swa_oldest = std::max(0, n - x.target_swa_ring_cap);
        if (x.draft_kv_ring_cap) x.draft_kv_oldest = std::max(0, n - x.draft_kv_ring_cap);
        x.kv_valid_end = n;
        x.kv_corrupted = false;
    }
    return true;
}
