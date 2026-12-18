// Shared body of the original router and its recording variant.
    INK_PDL_WAIT();   // PERF-STEP: first statement on every path (programmatic dependent launch)
    const int tok = blockIdx.x;
    if (tok >= M) return;
    const int lane = threadIdx.x;
    const float* lg = r_logits + (size_t)tok * kInkExperts;

    float sc[4], pr[4];
    int id[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int e = lane + 32 * j;
        const float p = 1.0f / (1.0f + expf(-lg[e]));
        id[j] = e;
        pr[j] = p;
        sc[j] = p + gate_b[e];
    }

    int best_id[kInkTopK];
    float best_p[kInkTopK];
    float psum = 0.0f;
#pragma unroll
    for (int k = 0; k < kInkTopK; ++k) {
        float mv = -1e30f;
        int mi = 1000000;
        float mp = 0.0f;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            if (sc[j] > mv || (sc[j] == mv && id[j] < mi)) {
                mv = sc[j]; mi = id[j]; mp = pr[j];
            }
        }
#pragma unroll
        for (int o = 16; o >= 1; o >>= 1) {
            float ov = __shfl_xor_sync(0xFFFFFFFFu, mv, o);
            int   oi = __shfl_xor_sync(0xFFFFFFFFu, mi, o);
            float op = __shfl_xor_sync(0xFFFFFFFFu, mp, o);
            if (ov > mv || (ov == mv && oi < mi)) { mv = ov; mi = oi; mp = op; }
        }
        best_id[k] = mi;
        best_p[k] = mp;
        psum += mp;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            if (id[j] == mi) sc[j] = -1e30f;
        }
    }
    // Opt-in TAIL SKIP (ink_tail_skip.cuh): every lane holds the same best_id / best_p, so drop_mask is warp-uniform.
    uint32_t drop_mask = 0;     // slots skipped (no expert, weight 0)
    uint32_t sub_mask = 0;      // slots swapped for a resident fallback expert
    int sub_id[kInkTopK];
    float kept_psum = psum;
    // cold = not in VRAM: the virtual hot mask when given, else the real tier of the expert (2 = cold)
    uint32_t cold_mask = 0;
    if (ta.cnt || ta.cold_only || ta.mode_fb) {
#pragma unroll
        for (int k = 0; k < kInkTopK; ++k) {
            bool cold = true;
            if (ta.hot) cold = ta.hot[ta.ip * kInkExperts + best_id[k]] == 0;
            else if (ta.ex) cold = static_cast<const InkExpertDev*>(ta.ex)[best_id[k]].tier == 2;
            if (cold) cold_mask |= (1u << k);
        }
    }
    if (ta.cnt && lane == 0 && (ta.ex || ta.hot)) {
        unsigned long long* c = ta.cnt + (size_t)ta.visit * kInkTailStatW;
        atomicAdd(c + 12, (unsigned long long)__popc(cold_mask));
    }
    if (ta.on) {
        float dropped_share = 0.0f, dropped_p = 0.0f;
        const float inv_ps = 1.0f / (psum + 1e-20f);
        uint32_t cand = 0;
#pragma unroll
        for (int k = kInkTopK - 1; k >= 1; --k) {
            if (k < ta.first_rank0) continue;
            if (ta.cold_only && !(cold_mask & (1u << k))) continue;
            const float s = best_p[k] * inv_ps;
            if (s <= ta.thr && (ta.cap <= 0.0f || dropped_share + s <= ta.cap)) {
                cand |= (1u << k);
                dropped_share += s;
                dropped_p += best_p[k];
            }
        }
        if (ta.mask_out && lane == 0) ta.mask_out[tok] = (int)cand;   // calibration: the candidates are only recorded
        if (!ta.calib) {
            if (ta.mode_fb && ta.fb) {
#pragma unroll
                for (int k = 1; k < kInkTopK; ++k) {
                    sub_id[k] = -1;
                    if (cand & (1u << k)) {
                        const int t = (int)ta.fb[ta.ip * kInkExperts + best_id[k]];
                        bool tcold = true;
                        if (ta.hot) tcold = ta.hot[ta.ip * kInkExperts + t] == 0;
                        else if (ta.ex) tcold = static_cast<const InkExpertDev*>(ta.ex)[t].tier == 2;
                        if (!tcold) { sub_mask |= (1u << k); sub_id[k] = t; }
                        else drop_mask |= (1u << k);
                    }
                }
            } else {
                drop_mask = cand;
            }
            if (ta.renorm && drop_mask) {
                float dp = 0.0f;
#pragma unroll
                for (int k = 1; k < kInkTopK; ++k) if (drop_mask & (1u << k)) dp += best_p[k];
                kept_psum = psum - dp;
            }
        }
        const uint32_t applied = drop_mask | sub_mask;
        if (ta.cnt && lane == 0) {
            unsigned long long* c = ta.cnt + (size_t)ta.visit * kInkTailStatW;
            atomicAdd(c + 0, 1ull);
            if (applied) {
#pragma unroll
                for (int k = 1; k < kInkTopK; ++k) if (applied & (1u << k)) atomicAdd(c + 1 + k, 1ull);
                atomicAdd(c + 9, (unsigned long long)(dropped_share * 1.0e6f + 0.5f));
                if (ta.ex || ta.hot) atomicAdd(c + 13, (unsigned long long)__popc(applied & cold_mask));
            }
        }
        if (drop_mask) {
            const int nd = __popc(drop_mask);
            const int first = __ffs(drop_mask) - 1;
#pragma unroll
            for (int k = 1; k < kInkTopK; ++k) {
                if (drop_mask & (1u << k)) {
                    float* row = ta.y_pair + ((size_t)tok * kInkTopK + k) * kInkHidden;
                    if (ta.comp && k == first) {   // the layer's mean drift of a skipped expert, once per skipped slot
                        const float* cb = ta.comp + (size_t)ta.ip * kInkHidden;
                        const float sc = ta.comp_scale * (float)nd;
                        for (int d = lane; d < kInkHidden; d += 32) row[d] = cb[d] * sc;
                    } else {
                        for (int d = lane; d < kInkHidden; d += 32) row[d] = 0.0f;
                    }
                }
            }
        }
    }
    if (lane < kInkTopK) {
        const float inv = route_scale / (kept_psum + 1e-20f);
        if (ta.on && (drop_mask & (1u << lane))) {
            topk_idx[(size_t)tok * kInkTopK + lane] = ta.cnt ? -(best_id[lane] + 2) : -1;   // with the counters on the id stays readable: -(id + 2)
            topk_w[(size_t)tok * kInkTopK + lane] = 0.0f;
        } else if (ta.on && (sub_mask & (1u << lane))) {
            topk_idx[(size_t)tok * kInkTopK + lane] = sub_id[lane];   // a resident expert instead of the cold one, the original weight
            topk_w[(size_t)tok * kInkTopK + lane] = best_p[lane] * inv;
        } else {
            topk_idx[(size_t)tok * kInkTopK + lane] = best_id[lane];
            topk_w[(size_t)tok * kInkTopK + lane] = best_p[lane] * inv;
        }
#ifdef INK_RECORD_TOPK
        if (drop_mask & (1u << lane)) sink.drop(tok * kInkTopK + lane);
        else sink.pick(tok * kInkTopK + lane, (sub_mask & (1u << lane)) ? sub_id[lane] : best_id[lane]);
#endif
    }
