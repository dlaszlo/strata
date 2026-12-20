// Included by q36_engine.cu after Engine and ImgReq. Only the single-session
// serve path grants managed leases. Keep a verified prompt prefix,
// before any speculative rows or re-rendered assistant text can enter it.
struct ManagedPrompt {
    strata::sessions::Slots leases;
    using Stream = strata::sessions::Stream;
    bool owned = false;
    size_t cells = 0;
    std::vector<unsigned char> mark;
    std::vector<float> rows;
    std::vector<int32_t> positions;

    bool enabled(const Engine& e) const { return e.n_sess == 1 && leases.enabled(); }

    // The recurrent layers change during generation. The KV prefix is append-only,
    // so only the recurrent bytes have to move. Always recompute the final logits.
    template <class F> static void visit_mark(Engine& e, F part) {
        const auto& g = e.m->g;
        for (size_t l = 0; l < e.conv.size(); ++l) {
            if (!e.conv[l]) continue;
            part(e.conv[l], size_t(g.ssm_conv_channels) * (g.ssm_d_conv - 1) * sizeof(float));
            part(e.S[l], size_t(g.ssm_v_heads) * g.ssm_state_size * g.ssm_state_size * sizeof(float));
        }
        part(e.hlast, size_t(g.n_embd) * sizeof(float));
    }

    void size_mark(Engine& e) {
        size_t bytes = 0;
        visit_mark(e, [&](void*, size_t n) { bytes += n; });
        mark.resize(bytes);
    }

    void transfer_mark(Engine& e, bool loading) {
        size_t off = 0;
        visit_mark(e, [&](void* device, size_t n) {
            if (loading) CK(cudaMemcpyAsync(device, mark.data() + off, n, cudaMemcpyHostToDevice, e.st));
            else CK(cudaMemcpyAsync(mark.data() + off, device, n, cudaMemcpyDeviceToHost, e.st));
            off += n;
        });
        CK(cudaStreamSynchronize(e.st));
    }

    // count is bounded by the validated request. Never allocate from an
    // unchecked file length or overwrite the arriving tokens or pictures.
    static bool prefix(const ImgReq& ir, size_t count, size_t width, size_t& values, size_t& coords) {
        values = 0;
        for (const ImgKey& image : ir.imgs) {
            if (size_t(image.cell) >= count) break;
            if (size_t(image.cell + image.n) > count) return false;
            values += size_t(image.n) * width;
        }
        coords = values ? count * 3 : 0;
        return values <= ir.rows.size() && coords <= ir.mrope.size();
    }

    bool stream(Engine& e, Stream& io, const std::vector<int32_t>& ids, const ImgReq* incoming) {
        const bool loading = incoming != nullptr;
        const auto& g = e.m->g;
        std::vector<unsigned char> scratch(4u << 20);
        auto exact = [&](const void* src, size_t n) {
            if (!loading) return io.bytes(src, n);
            const auto* p = static_cast<const unsigned char*>(src);
            while (n) {
                const size_t k = std::min(n, scratch.size());
                if (!io.bytes(scratch.data(), k) || std::memcmp(scratch.data(), p, k)) return false;
                n -= k;
                p += k;
            }
            return true;
        };
        const uint64_t shape[] = {
            0x5133364d00000002ULL, uint64_t(e.kv_mode), uint64_t(e.mtp_d), uint64_t(e.conv.size()),
            uint64_t(g.n_head_kv), uint64_t(g.head_dim), uint64_t(g.n_embd), uint64_t(g.n_vocab),
            uint64_t(g.ssm_conv_channels), uint64_t(g.ssm_d_conv), uint64_t(g.ssm_v_heads), uint64_t(g.ssm_state_size)
        };
        uint64_t n = cells;
        if (!exact(shape, sizeof shape) || !io.pod(n) || !n || n > ids.size() || (loading && n == ids.size()) || n > uint64_t(e.ctx)
            || !exact(ids.data(), n * sizeof(int32_t))) return false;

        size_t values = rows.size(), coords = positions.size();
        if (loading && !prefix(*incoming, n, g.n_embd, values, coords)) return false;
        const uint64_t dims[] = {values, coords};
        if (!exact(dims, sizeof dims)
            || !exact(loading ? incoming->rows.data() : rows.data(), values * sizeof(float))
            || !exact(loading ? incoming->mrope.data() : positions.data(), coords * sizeof(int32_t))) return false;
        const size_t layers = e.m->layers.size() + (e.m->has_mtp && e.mtp_d > 0);
        const size_t attn = std::count_if(e.kc.begin(), e.kc.begin() + layers, [](float* p) { return p != nullptr; });
        if (loading) size_mark(e);
        const uint64_t remaining = mark.size() + n * kv_tok_bytes(g.n_head_kv, g.head_dim, attn, e.kv_mode);
        if (loading ? io.remaining() != remaining : io.remaining() < remaining) return false;
        if (!io.bytes(mark.data(), mark.size())) return false;

        // Same layout as copy_session(): [head][ctx][row], including the
        // optional MTP layer. Do not copy unused cells, even for compressed KV.
        CK(cudaStreamSynchronize(e.st));
        auto plane = [&](float* storage, size_t stride) {
            for (size_t h = 0; h < size_t(g.n_head_kv); ++h) {
                auto* p = reinterpret_cast<unsigned char*>(storage) + h * size_t(e.ctx) * stride;
                size_t left = n * stride;
                while (left) {
                    const size_t k = std::min(left, scratch.size());
                    if (!loading) {
                        CK(cudaMemcpyAsync(scratch.data(), p, k, cudaMemcpyDeviceToHost, e.st));
                        CK(cudaStreamSynchronize(e.st));
                    }
                    if (!io.bytes(scratch.data(), k)) return false;
                    if (loading) {
                        CK(cudaMemcpyAsync(p, scratch.data(), k, cudaMemcpyHostToDevice, e.st));
                        CK(cudaStreamSynchronize(e.st));
                    }
                    p += k;
                    left -= k;
                }
            }
            return true;
        };
        const size_t rb = kv_row_bytes(g.head_dim, e.kv_mode), sb = kv_scale_bytes(g.head_dim, e.kv_mode);
        for (size_t l = 0; l < layers; ++l) {
            if (!e.kc[l]) continue;
            if (!plane(e.kc[l], rb) || !plane(e.vc[l], rb)) return false;
            if (sb && (!plane(e.ksc[l], sb) || !plane(e.vsc[l], sb))) return false;
        }
        if (loading && io.remaining() != 0) return false;
        cells = n;
        return true;
    }

    void save(Engine& e) {
        if (owned && cells && cells <= e.sess[0].live.size()) {
            try {
                if (leases.save([&](Stream& io) { return stream(e, io, e.sess[0].live, nullptr); }))
                    std::fprintf(stderr, "strata-q36: saved %zu prompt tokens\n", cells);
                else std::fprintf(stderr, "strata-q36: skipping session save\n");
            } catch (const std::exception&) {
                std::fprintf(stderr, "strata-q36: skipping session save\n");
            }
        }
        cells = 0;
        rows.clear();
        positions.clear();
    }

    void begin(Engine& e, const std::string& tag, const std::vector<int32_t>& ids, const ImgReq& ir) {
        if (!owned && tag.empty()) return;   // ordinary untagged traffic
        auto& ss = e.sess[0];
        const bool switching = !owned || !leases.same(tag);
        if (switching) {
            save(e);
            owned = leases.select(tag);
            if (owned) {
                bool ok = false;
                try {
                    ok = leases.restore([&](Stream& io) { return stream(e, io, ids, &ir); });
                } catch (const std::exception&) {
                    // Fall through to the same invalidation as checksum or EOF failure.
                }
                if (!leases.enabled()) owned = false;
                if (!ok || !owned) cells = 0;
                else std::fprintf(stderr, "strata-q36: restored %zu prompt tokens\n", cells);
            }
        } else {
            size_t values, coords;
            if (cells >= ids.size() || cells > ss.live.size()
                || !std::equal(ss.live.begin(), ss.live.begin() + cells, ids.begin())
                || !prefix(ir, cells, e.m->g.n_embd, values, coords)
                || values != rows.size() || coords != positions.size()
                || (values && std::memcmp(ir.rows.data(), rows.data(), values * sizeof(float)))
                || (coords && std::memcmp(ir.mrope.data(), positions.data(), coords * sizeof(int32_t))))
                cells = 0;
        }
        // For a same-owner text edit the native ring can still hold an
        // earlier exact checkpoint. Never use that shortcut across images.
        if (!switching && !cells && rows.empty() && ss.imgs.empty() && ir.imgs.empty()) return;
        // Publish nothing until the whole file, checksum and EOF have passed.
        // On a miss request() calls reset() and overwrites every reachable KV
        // cell from zero. Never retain a GDN checkpoint from a prior owner.
        ss.live.clear();
        ss.imgs.clear();
        if (switching || !cells) {
            ss.ckpts.clear();
            ss.ckpt_next = 0;
            ss.ckpt_last_k = -1;
        } else {
            for (auto& ck : ss.ckpts) if (ck.pos > int64_t(cells)) ck.pos = -1;
            ss.ckpt_last_k = int64_t(cells) / std::max<int64_t>(1, e.ckpt_every);
        }
        if (!cells) return;
        transfer_mark(e, true);
        ss.live.assign(ids.begin(), ids.begin() + cells);
        ss.pos = e.pos = int64_t(cells);
        // request() reinstalls the arriving M-RoPE table and rotary delta.
    }

    // Chat templates may change the assistant opening on follow-up.
    // Always leave a suffix to read, including for retries and MTP.
    static size_t boundary(const ImgReq& ir, size_t n) {
        size_t cut = n >= 16 ? n - 8 : n - 1;
        for (const auto& k : ir.imgs)
            if (size_t(k.cell) < cut && size_t(k.cell + k.n) > cut)
                cut = size_t(k.cell + k.n) < n ? size_t(k.cell + k.n) : size_t(k.cell);
        return cut;
    }

    void capture(Engine& e, const ImgReq& ir, size_t n, bool fresh) {
        size_t values, coords;
        cells = 0;
        if (!n || !prefix(ir, n, e.m->g.n_embd, values, coords)) return;
        try {
            if (fresh) size_mark(e);
            rows.assign(ir.rows.begin(), ir.rows.begin() + values);
            positions.assign(ir.mrope.begin(), ir.mrope.begin() + coords);
        } catch (const std::bad_alloc&) {
            std::fprintf(stderr, "strata-q36: skipping session capture\n");
            return;
        }
        if (fresh) transfer_mark(e, false);
        cells = n;
    }
};
