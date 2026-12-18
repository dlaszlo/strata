// Shared body of the original router and its recording variant.
    INK_PDL_WAIT();
    (void)sec4_base;
    if (blockIdx.x > 0) return;
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    __shared__ int s_tok_e[16][kInkTopK];
    __shared__ int s_cnt[128], s_off[128], s_act[128], s_tcnt[128], s_fill[128];

    if (tid < 128) { s_cnt[tid] = 0; s_fill[tid] = 0; }
    __syncthreads();

    for (int tok = warp; tok < M; tok += 8) {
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
                if (sc[j] > mv || (sc[j] == mv && id[j] < mi)) { mv = sc[j]; mi = id[j]; mp = pr[j]; }
            }
#pragma unroll
            for (int o = 16; o >= 1; o >>= 1) {
                const float ov = __shfl_xor_sync(0xFFFFFFFFu, mv, o);
                const int   oi = __shfl_xor_sync(0xFFFFFFFFu, mi, o);
                const float op = __shfl_xor_sync(0xFFFFFFFFu, mp, o);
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
        if (lane < kInkTopK) {
            const int e_sel = best_id[lane];
            s_tok_e[tok][lane] = e_sel;
            if (ex[e_sel].tier <= 1) atomicAdd(&s_cnt[e_sel], 1);
            const float inv = route_scale / (psum + 1e-20f);
#ifdef INK_RECORD_TOPK
            sink.pick(tok * kInkTopK + lane, e_sel);
#endif
            topk_idx[(size_t)tok * kInkTopK + lane] = e_sel;
            topk_w[(size_t)tok * kInkTopK + lane] = best_p[lane] * inv;
        }
    }
    __syncthreads();

    if (tid < 128) {
        const int cv = s_cnt[tid];
        const int is_act = cv > 0 ? 1 : 0;
        const int nt = (cv + tile_rows - 1) / tile_rows;
        s_off[tid] = cv; s_act[tid] = is_act; s_tcnt[tid] = nt;
    }
    __syncthreads();
#pragma unroll
    for (int d = 1; d < 128; d <<= 1) {
        int a0 = 0, a1 = 0, a2 = 0;
        if (tid < 128 && tid >= d) { a0 = s_off[tid - d]; a1 = s_act[tid - d]; a2 = s_tcnt[tid - d]; }
        __syncthreads();
        if (tid < 128) { s_off[tid] += a0; s_act[tid] += a1; s_tcnt[tid] += a2; }
        __syncthreads();
    }
    if (tid < 128) {
        const int cv = s_cnt[tid];
        const int off_e = s_off[tid] - cv;
        s_fill[tid] = off_e;
        tb.cnt[tid] = cv;
        tb.off[tid] = off_e;
        if (tid == 127) {
            tb.off[128] = s_off[127];
            *tb.nact = s_act[127];
            *tb.n_tiles = s_tcnt[127];
        }
        if (cv > 0) tb.active[s_act[tid] - 1] = tid;
        const int nt = (cv + tile_rows - 1) / tile_rows;
        if (nt > 0) {
            const int tbase = s_tcnt[tid] - nt;
            for (int ti = 0; ti < nt; ++ti) tb.tiles[tbase + ti] = make_int2(tid, off_e + ti * tile_rows);
        }
    }
    __syncthreads();

    // Deterministic token-ordered scatter on CTA 0 (matches single-thread/sequential order!)
    if (tid == 0) {
        for (int tok = 0; tok < M; ++tok) {
            for (int k = 0; k < kInkTopK; ++k) {
                const int e = s_tok_e[tok][k];
                if (ex[e].tier <= 1) {
                    const int pos = s_fill[e]++;
                    tb.pairs[pos] = tok * kInkTopK + k;
                    tb.tok_idx[pos] = tok;
                }
            }
        }
    }
