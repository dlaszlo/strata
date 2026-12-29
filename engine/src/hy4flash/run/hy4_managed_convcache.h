// Device staging for the Hy4 SSD conversation cache. The store owns files and entry selection.
#pragma once

#include <cmath>
#include <cstdlib>
#include <limits>

#include "hy4_convcache_store.h"
#include "hy4_graph.hip.h"
#include "../../common/managed_slots.hpp"
#include "../../common/sha256.hpp"

#if defined(HY4_CUDA) && HY4_CUDA && !defined(hipMemcpyDefault)
#define hipMemcpyDefault cudaMemcpyDefault
#endif

namespace hy4 {

class ManagedConvCache {
public:
    bool on = false;
    int min_tokens = 1024;
    int ck_pos = -1;  // prompt-end ring copy of the resident sequence
    int ck_low = 0;   // the first row it holds (cc_ring_low)

    ManagedConvCache() = default;
    ManagedConvCache(const ManagedConvCache&) = delete;
    ManagedConvCache& operator=(const ManagedConvCache&) = delete;
    ~ManagedConvCache() {
        if (stg_) (void)hipHostFree(stg_);
        if (ckbuf_) (void)hipHostFree(ckbuf_);
    }

    bool init(Runner& r, const std::string& dir, double gib, int min_tok, bool managed = false) {
        const double bytes = gib * 1073741824.0;
        if (!managed && (!std::isfinite(bytes) || bytes < 1 || bytes >= (double)std::numeric_limits<uint64_t>::max())) return false;
        min_tokens = std::max(64, min_tok);
        geom_.n_layers = r.c.n_layers;
        if (geom_.n_layers <= 0 || geom_.n_layers > 64) return false;
        geom_.row_bytes = (int32_t)mla_cache_bytes(1, r.kv_q8);
        geom_.ring = r.ring;
        geom_.window = r.c.window;
        for (int l = 0; l < geom_.n_layers; ++l)
            if (r.c.is_swa[l]) geom_.swa_mask |= 1ull << l;
        geom_.model_bytes = r.g.rd.file_size();
        const auto& sections = r.g.rd.header().sections;
        static_assert(sizeof(geom_.model_sections) / 32 == strata::artifact::STRATA_NUM_SECTIONS, "cache section digest count");
        for (size_t i = 0; i < strata::artifact::STRATA_NUM_SECTIONS; ++i) {
            const auto& sha = sections[i].sha256;
            if (sections[i].byte_length && !has_digest(sha)) return false;
            std::copy_n(sha, 32, geom_.model_sections[i]);
        }
        if (r.engram_ready) {
            const auto& sha = r.eio.section_digest();
            if (!has_digest(sha)) return false;
            std::copy_n(sha, 32, geom_.engram_sha);
        }
        geom_.engram_on = r.engram_ready;
        geom_.index_topk = r.index_on ? r.index_topk : 0;
        geom_.tail_skip = r.tail_skip;
        geom_.det_mix = r.det_mix;
        geom_.placement_hash = cc_placement_hash(r.g.place_order, r.g.expert_tier, r.vcache_nslots,
                                                 r.vcache_frozen, !r.g.expert_profile.empty());
        geom_.dec_cold_gpu = r.dc_on ? 1 : 0;  // 0 in files written before the field (pad): those were all off
        auto& a = geom_.arithmetic;
        a.chunk = r.Tc;
        a.tune = r.tune;
        a.pf_stream = r.pf_stream;
        a.pf_bounce = r.pf_bounce;
        a.pf_cold_gpu = r.pf_cold_gpu;
        a.pf_min_T = r.pf_min_T;
        a.pf_gather_max_T = r.pf_gather_max_T;
        a.pf_cpu_frac = r.pf_cpu_frac;
        a.pf_cap = r.pf_cap;
        a.pf_nbuf = r.pf_nbuf;
        a.gather_buffer = r.h_bounce[0] != nullptr;  // required by pf_use_gather even on a pinned arena
        a.dec_pcie_share = r.dec_pcie_share;
        a.dec_pcie_min_cnt = r.dec_pcie_min_cnt;
        a.vcache_decay = r.vcache_decay;
        a.vcache_max_swaps = r.vcache_max_swaps;
        a.span_max = r.span_max;
        a.span_min_area = r.span_min_area;
        // Match the linear dispatch choices in Runner's graph key. The
        // attention and cuBLAS overrides also change accumulation order.
        a.lin_gemv_max = skd::lin_gemv_max_m();
        a.moe_dec_max = skd::moe_dec_max_m();
        auto override_int = [](const char* name, int fallback) {
            const char* s = std::getenv(name);
            return s ? std::atoi(s) : fallback;
        };
        a.host_kv_stage = override_int("HY4_HOST_KV_STAGE", -1);
#if HY4_MMA
        a.mma = 1;
#if HY4_CUDA
        a.int8_mma = skd::lin_int8_mma();
        a.dp4a = skd::lin_dp4a();
#else
        a.int8_mma = skd::int8_wmma_mode();
#endif
#endif
#if HY4_CUDA
        a.cuda = 1;
        a.cublas_pf = skd::cublas_pf_mode();
        a.cublas_min_m = skd::cublas_pf_min_m();
        a.cublas_mla = override_int("HY4_CUBLAS_MLA", 2);
        a.cublas_scratch_mb = std::max(16, override_int("HY4_CUBLAS_SCRATCH_MB", 64));
        a.mla_split_div = std::max(1, override_int("HY4_MLA_SPLIT_DIV", 1));
#else
        a.mla_split_div = std::max(1, override_int("HY4_MLA_SPLIT_DIV", 2));
        a.rdna2_one_term = override_int("HY4_RDNA2_1TERM", 0) != 0;
        a.no_w16 = std::getenv("HY4_NO_W16") != nullptr;
#endif
        if (r.hyb) {
            a.hi_activations = r.cpu.hi_activations();
            const char* kernel = r.cpu.kernel_name();
            if (std::strlen(kernel) >= sizeof a.cpu_kernel) return false;
            std::strcpy(a.cpu_kernel, kernel);
        }
        if (managed) {
            // Same device layout and checkpoint buffers, no second store or directory scan.
            if (!cc_valid_geometry(geom_) || r.max_ctx <= 0) return false;
            cc_set_format(geom_);
        } else if (!store_.init(dir, (uint64_t)bytes, geom_, r.max_ctx)) return false;

        HCK(hipHostMalloc((void**)&stg_, STG, hipHostMallocDefault));
        const size_t checkpoint_bytes = CcLayout{geom_}.ring_set_bytes();
        if (checkpoint_bytes) HCK(hipHostMalloc((void**)&ckbuf_, checkpoint_bytes, hipHostMallocDefault));
        on = true;
        if (managed) return true;
        fprintf(stderr, "[convcache] %s: %d parked conversation(s), %.2f of %.1f GiB, ring %d, rewind up to %d tokens, parks sequences of %d+ tokens\n",
                dir.c_str(), parked(), store_.total() / 1073741824.0, gib, r.ring, cc_rewind_limit(r.ring, r.c.window), min_tokens);
        return true;
    }

    void checkpoint(Runner& r, int pos, int low) {
        if (!on) return;
        HCK(hipStreamSynchronize(r.st));
        const CcLayout layout{geom_};
        size_t off = 0;
        for (int l = 0; l < geom_.n_layers; ++l)
            if (layout.swa(l)) {
                HCK(hipMemcpy(ckbuf_ + off, r.kcache[l], layout.ring_bytes(), hipMemcpyDefault));
                off += layout.ring_bytes();
            }
        ck_pos = pos;
        ck_low = low;
    }

    void restore_checkpoint(Runner& r) {
        HCK(hipStreamSynchronize(r.st));
        const CcLayout layout{geom_};
        size_t off = 0;
        for (int l = 0; l < geom_.n_layers; ++l)
            if (layout.swa(l)) {
                HCK(hipMemcpy(r.kcache[l], ckbuf_ + off, layout.ring_bytes(), hipMemcpyDefault));
                off += layout.ring_bytes();
            }
    }

    CcPick best(const std::vector<int32_t>& ids) const { return store_.best(ids); }
    int parked() const { return store_.parked(); }

    bool park(Runner& r, const std::vector<int32_t>& tok, int fwd, int low, const CcPick& keep = {}) {
        if (!on || fwd < min_tokens || !CcLayout::copy_fits(fwd, r.max_ctx, r.slots_sparse, r.kv_alloc_pos)) return false;
        return store_.park(tok, fwd, ck_pos, {low, ck_low}, [&](int fd, const CcHeader& h) {
            const CcLayout layout{h};
            HCK(hipDeviceSynchronize());
            for (int l = 0; l < h.n_layers; ++l)
                if (layout.swa(l) && !d2f(fd, r.kcache[l], layout.ring_bytes())) return false;
            if (h.nring == 2 && !cc_disk::wr(fd, ckbuf_, layout.ring_set_bytes())) return false;
            return write_sparse(fd, r, h, false);
        }, keep);
    }

    CcRestore restore(Runner& r, const CcPick& pick, const std::vector<int32_t>& ids, std::string& err) {
        const int s = pick.start;
        const double t0 = now_s();
        return store_.restore(pick, ids, err, [&](int fd, const CcHeader& h) {
            // The restore copies [0,s), not a speculative window. The next forward grows its own workspace.
            if (!r.kv_ensure(s) || !CcLayout::copy_fits(s, r.max_ctx, r.slots_sparse, r.kv_alloc_pos)) {
                err = "context too small for the parked sequence";
                return CcRestore::unavailable;
            }
            HCK(hipDeviceSynchronize());

            if (!read_payload(fd, r, h, s, pick.set)) return CcRestore::partial;
            ck_pos = -1;
            fprintf(stderr, "[convcache] restored %d of %d parked tokens (ring set at %d) in %.0f ms\n",
                    s, h.ntok, h.ring_pos[pick.set], (now_s() - t0) * 1000.0);
            return CcRestore::restored;
        });
    }

    using PictureKey = std::array<uint8_t, 32>;

    // The managed file contains one prompt-end checkpoint. Generation can
    // wrap the live SWA ring, but the sparse prompt rows stay in place.
    bool save_managed(strata::sessions::Stream& io, Runner& r, const std::vector<int32_t>& tok, int fwd) {
        if (!on || ck_pos <= 0 || ck_pos > fwd || (size_t)ck_pos > tok.size() ||
            !CcLayout::copy_fits(ck_pos, r.max_ctx, r.slots_sparse, r.kv_alloc_pos)) return false;
        CcHeader h = geom_;
        h.ntok = h.ring_pos[0] = ck_pos;
        h.ring_low[0] = ck_low;
        h.nring = 1;
        h.ring_pos[1] = -1;
        const CcLayout layout{h};
        if (layout.file_bytes() > io.remaining()) return false;
        const std::vector<int32_t> prefix(tok.begin(), tok.begin() + ck_pos);
        h.token_hash = cc_token_hash(prefix);
        if (!io.pod(h) || !io.bytes(prefix.data(), prefix.size() * sizeof(int32_t))) return false;
        HCK(hipDeviceSynchronize());
        // A short prompt only wrote [0,ck_pos). Do not export old ring
        // contents from another lease in the unused space.
        if (ck_pos < h.ring && layout.ring_set_bytes()) {
            const size_t used = layout.kv_bytes(ck_pos);
            for (size_t off = 0; off < layout.ring_set_bytes(); off += layout.ring_bytes())
                std::memset(ckbuf_ + off + used, 0, layout.ring_bytes() - used);
        }
        if (!io.bytes(ckbuf_, layout.ring_set_bytes()) || !write_sparse(io.fd(), r, h, true)) return false;
        uint64_t written = 0;
        return cc_disk::size(io.fd(), written) && written == sizeof(PictureKey) + layout.file_bytes();
    }

    int load_managed(strata::sessions::Stream& io, Runner& r, const std::vector<int32_t>& ids, int& low) {
        const uint64_t bytes = io.remaining();
        CcHeader h{};
        if (!on || !io.pod(h) || !cc_valid_header(h, geom_, r.max_ctx) || h.nring != 1 ||
            (size_t)h.ntok > ids.size() || CcLayout{h}.file_bytes() != bytes) return 0;
        std::vector<int32_t> prefix((size_t)h.ntok);
        if (!io.bytes(prefix.data(), prefix.size() * sizeof(int32_t)) || cc_token_hash(prefix) != h.token_hash ||
            !std::equal(prefix.begin(), prefix.end(), ids.begin())) return 0;
        // An identical prompt must re-read its last row for logits and DFly2.
        const int start = cc_live_start(h.ntok, h.ntok, (int)ids.size(), r.ring, r.c.window, h.ring_low[0]);
        if (start <= 0 || !r.kv_ensure(start) || !CcLayout::copy_fits(start, r.max_ctx, r.slots_sparse, r.kv_alloc_pos)) return 0;
        HCK(hipDeviceSynchronize());
        low = h.ring_low[0];
        return read_payload(io.fd(), r, h, start, 0, sizeof(PictureKey)) ? start : 0;
    }

private:
    static constexpr size_t STG = (size_t)64 << 20;
    uint8_t* stg_ = nullptr;
    uint8_t* ckbuf_ = nullptr;
    CcHeader geom_{};
    CcStore store_;

    static bool has_digest(const uint8_t (&sha)[32]) {
        return std::any_of(sha, sha + 32, [](uint8_t b) { return b != 0; });
    }

    bool write_sparse(int fd, Runner& r, const CcHeader& h, bool managed) {
        const CcLayout layout{h};
        for (int l = 0; l < h.n_layers; ++l) {
            if (layout.swa(l)) continue;
            if (!d2f(fd, r.sparse_kv_src_ptr(l), layout.kv_bytes(h.ntok))) return false;
            if (managed && !r.index_on) {
                if (!write_zeros(fd, layout.ivg_bytes(h.ntok) + layout.pool_bytes(h.ntok))) return false;
                continue;
            }
            // Only completed groups of four belong to the prompt. Padding
            // the extra boundary row avoids persisting later decode data.
            const size_t pad = managed ? CcLayout::POOL_B : 0;
            if (!d2f(fd, r.sparse_ivg_src_ptr(l), layout.ivg_bytes(h.ntok)) ||
                !d2f(fd, r.sparse_pooled_src_ptr(l), layout.pool_bytes(h.ntok) - pad) || (pad && !write_zeros(fd, pad))) return false;
        }
        return true;
    }

    bool write_zeros(int fd, size_t n) {
        std::memset(stg_, 0, std::min(n, STG));
        while (n) {
            const size_t k = std::min(n, STG);
            if (!cc_disk::wr(fd, stg_, k)) return false;
            n -= k;
        }
        return true;
    }

    bool read_payload(int fd, Runner& r, const CcHeader& h, int s, int set, uint64_t base = 0) {
        const CcLayout layout{h};
        uint64_t off = base + layout.rings_offset() + (uint64_t)set * layout.ring_set_bytes();
        for (int l = 0; l < h.n_layers; ++l)
            if (layout.swa(l)) {
                if (!f2d(fd, off, r.kcache[l], layout.ring_bytes())) return false;
                off += layout.ring_bytes();
            }
        off = base + layout.sparse_offset();
        for (int l = 0; l < h.n_layers; ++l) {
            if (layout.swa(l)) continue;
            if (r.kv_resident_on) {
                // A later tier switch can expose the full host copy again.
                if (!cc_disk::rd(fd, off, r.h_kcache_full[l], layout.kv_bytes(s)) ||
                    !cc_disk::rd(fd, off + layout.kv_bytes(h.ntok), r.h_ivg_full[l], layout.ivg_bytes(s)) ||
                    !cc_disk::rd(fd, off + layout.kv_bytes(h.ntok) + layout.ivg_bytes(h.ntok), r.h_pooled_full[l], layout.pool_bytes(s)))
                    return false;
                r.sparse_res_sync_from_host(l, s);
            } else if (!f2d(fd, off, r.kcache[l], layout.kv_bytes(s)) ||
                !f2d(fd, off + layout.kv_bytes(h.ntok), r.ivg[l], layout.ivg_bytes(s)) ||
                !f2d(fd, off + layout.kv_bytes(h.ntok) + layout.ivg_bytes(h.ntok), r.pooled[l], layout.pool_bytes(s)))
                return false;
            off += layout.sparse_layer_bytes(h.ntok);
        }
        return true;
    }

    bool d2f(int fd, const void* src, size_t n) {
        auto* s = (const uint8_t*)src;
        while (n > 0) {
            const size_t k = std::min(n, STG);
            if (hipMemcpy(stg_, s, k, hipMemcpyDefault) != hipSuccess || !cc_disk::wr(fd, stg_, k)) return false;
            s += k;
            n -= k;
        }
        return true;
    }

    bool f2d(int fd, uint64_t off, void* dst, size_t n) {
        auto* d = (uint8_t*)dst;
        while (n > 0) {
            const size_t k = std::min(n, STG);
            if (!cc_disk::rd(fd, off, stg_, k) || hipMemcpy(d, stg_, k, hipMemcpyDefault) != hipSuccess) return false;
            d += k;
            off += k;
            n -= k;
        }
        return true;
    }
};

}  // namespace hy4
