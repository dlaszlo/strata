// hy4_serve.hip.h - the `strata-hy4 --serve` front end: Strata's engine line protocol over Runner.
//
// serve (terminal/serve/server.py StrataEngine) starts the engine as `strata-hy4 --serve <args>` with text pipes and talks to it in lines; tokenizer, chat template, tool-call
// parsing and the HTTP APIs stay in Python. The protocol is written down in phaseA-tests/hy4/HY4-INTEGRATION-DESIGN.md section 1:
//
//   stdout, at start:        INFO engine=... arch=hy4flash ...   then exactly one   READY <max_context> stop hold rid
//   stdin, per request:      GEN <max_new> [temperature=F top_p=F top_k=N min_p=F penalty_repeat=F penalty_freq=F penalty_present=F penalty_last_n=N seed=N] id,id,...
//   stdout, per request:     [RESUME n]  PP <read> <total> <ms> <tok/s> (per prefill chunk)  T <id> (per token)  DONE <generated> <prompt_tokens> <prompt_ms> <decode_ms> <finish>
//   stdin, any time:         STOP (end the running request at the next token / chunk boundary: DONE ... cancel)   QUIT (or EOF: free the GPU and exit)
//   GEN key hold=N:ID:       the thinking budget (READY advertises "hold"): unless token ID came first, the request ends after N generated tokens with finish "hold";
//                            the resident K/V then ends at the last emitted token or just before it (as after STOP or at the token limit), so with --session-reuse 1
//                            a continuation that extends prompt + generated tokens reads only its new part
//
// Only protocol lines go to stdout. With session reuse, text prompts can resume an extension or a shared prefix
// still covered by the resident SWA ring; after STOP while a text prompt was read, its finished chunks count as resident.
// A disk cache additionally enables prompt-end checkpoints and parking. STRATA_HY4_WINDOW_COPIES keeps windows in RAM for a shared prefix that ends further back.
//
// Written against Runner's committed API (init, forward_chunk, head, logits, d_argmax, prefetch_engram, eio); no kernel is touched.
#pragma once
#include <atomic>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <exception>
#include <iostream>
#include <memory>
#include <mutex>
#include <numeric>
#include <random>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#include "hy4_graph.hip.h"
#include "hy4_spec.hip.h"
#include "hy4_managed_convcache.h"
#include "hy4_prompt_read.h"
#include "hy4_window_copies.h"
#include "hy4_convcache_3tier.h"
#include "hy4_session_g3g4.h"

namespace hy4 {

struct ServeOpts {
    std::string model, engram;
    int max_ctx = 32768;
    int chunk = 512;
    int index_topk = 2048;
    bool no_index = false, no_engram = false;
    bool session_reuse = false;
    std::string cc_dir;       // --session-cache-dir / --conversation-cache-dir: empty = auto default-ON; "off" = SSD disabled
    double cc_gib = 32.0;     // --session-cache-max-gib / --conversation-cache-gib
    int cc_ssd_slots = 64;    // --session-cache-slots
    double cc_ram_mib = -1.0; // --conversation-cache-mib (-1 = auto from free host RAM; 0 = RAM tier off)
    int cc_ram_slots = 4;     // --conversation-cache-slots
    int cc_min = 1024;        // --conversation-cache-min-tokens
    int tail_skip = 0;  // opt-in only (0 = OFF by default)
    std::string draft = "auto";  // auto = dfly2.1/dfly2/mtp when available; off; dfly2; dfly2.1; mtp
    std::string draft_model;     // optional external DFly2.1 GGUF path (--draft-model); auto-discovered for GGUF models
    std::string dfly_override;   // optional flat DFLYOVR1 or DFOV0001 binary overriding model.dfly_layers.* in VRAM
    SpecCfg spec;
    std::string vision;                   // HY4-VISION: path of mmproj GGUF or Vision .strata (--vision); auto-discovered for GGUF models
    VisionMode vision_mode = VisionMode::Auto;  // auto: CPU (0 VRAM) on discrete GPUs < 22 GiB, GPU on >= 22 GiB & UMA
    int64_t image_max_pixels = 1048576;         // A12: sensible 1 MP default (override with --image-max-pixels)
    bool image_max_pixels_explicit = false;
    int primary_gpu = 0;
    std::vector<int> peer_devs;
    double vram_experts_gb = -1.0;
    double ram_experts_gb = -1.0;
    int kv_resident = -1;    // --kv-resident <cells>: -1=auto, 0=off, >0=hot VRAM window cells
    std::string layer_split;
    std::string expert_profile;        // --expert-profile: placement order from a learned profile (hy4_placement.h); empty = the pack's order
    std::string expert_profile_save;   // --expert-profile-save: count decode routes and save them as a profile; empty = nothing counted
    double expert_profile_save_min = 10.0;  // --expert-profile-save-every: minutes between saves after a request (0: only at QUIT / end of input)
    std::string expert_mask_path;  // opt-in --expert-mask <path> (empty = OFF, 0-ULP stock)
    std::string expert_profile_path;       // A13: optional --expert-profile <path>
    std::string save_expert_profile_path;  // A13: optional --save-expert-profile <path>
    float route_prior = 0.0f;      // opt-in --route-prior <lambda> (0.0f = OFF, 0-ULP stock)
#ifdef STRATA_HY4_DISTRIBUTED
    RemoteExperts* remote_experts = nullptr;
#endif
};

// ---- protocol output: one line at a time, flushed -------------------------------------------------------------------------------------------------------------
#ifndef _MSC_VER
inline void proto(const char* fmt, ...) __attribute__((format(printf, 1, 2)));
#endif
inline void proto(const char* fmt, ...) {
    char buf[1024];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(buf, sizeof buf, fmt, ap);
    va_end(ap);
    fputs(buf, stdout);
    fputc('\n', stdout);
    fflush(stdout);
}

// ---- stdin on its own thread: STOP is seen while a request runs -----------------------------------------------------------------------------------------------
class LineInput {
    struct State {
        std::atomic<bool> stop{false};
        std::mutex mutex;
        std::condition_variable ready;
        std::deque<std::string> lines;
        bool eof = false;
    };
    std::shared_ptr<State> state_ = std::make_shared<State>();

public:
    std::atomic<bool>& stop = state_->stop;
    void start() {
        std::thread([state = state_] {
            std::string line;
            while (std::getline(std::cin, line)) {
                while (!line.empty() && (line.back() == '\r' || line.back() == '\n')) line.pop_back();
                if (line == "STOP") {
                    state->stop.store(true);
                    continue;
                }
                const bool quit = line == "QUIT";
                std::lock_guard<std::mutex> lk(state->mutex);
                state->lines.push_back(std::move(line));
                state->ready.notify_one();
                if (quit) break;
            }
            std::lock_guard<std::mutex> lk(state->mutex);
            state->eof = true;
            state->ready.notify_all();
        }).detach();
    }
    // false at EOF with nothing left
    bool next(std::string& out) {
        std::unique_lock<std::mutex> lk(state_->mutex);
        state_->ready.wait(lk, [this] { return !state_->lines.empty() || state_->eof; });
        if (state_->lines.empty()) return false;
        out = std::move(state_->lines.front());
        state_->lines.pop_front();
        return true;
    }
};

// ---- parsing a GEN line ---------------------------------------------------------------------------------------------------------------------------------------
struct GenReq {
    int max_new = 0;
    std::string rid;
    std::string session;
    SampleOpts s;
    std::vector<int32_t> ids;
    bool prefill_only = false;
    int hold_after = 0, hold_end = -1;  // hold=N:ID (the thinking budget): end with finish "hold" after N generated tokens unless token ID came first
    bool cache_prompt = true;
    bool preserve_reply = true;       // G3: preserve exact generated reply tokens across BPE re-tokenization (default ON)
    bool ignore_eos = false;          // opt-in benchmark key (ignore_eos=1) for exact fixed-length decode runs
    std::vector<std::string> images;  // HY4-VISION: image=<path> keys (percent-decoded), one per picture in prompt order (protocol 1.6b)
};

inline bool parse_gen(const std::string& line, GenReq& r, std::string& err, bool managed = false) {
    // "GEN <max_new> [k=v ...] <ids>"
    std::vector<std::string> w;
    size_t i = 0;
    while (i < line.size()) {
        while (i < line.size() && line[i] == ' ') ++i;
        size_t j = i;
        while (j < line.size() && line[j] != ' ') ++j;
        if (j > i) w.push_back(line.substr(i, j - i));
        i = j;
    }
    if (w.size() < 3 || w[0] != "GEN") {
        err = "expected: GEN <max_new> [key=value ...] [image=<path> ...] <ids>";
        return false;
    }
    char* e = nullptr;
    long mn = strtol(w[1].c_str(), &e, 10);
    if (*e || mn < 0) {
        err = "bad max_new";
        return false;
    }
    r.max_new = (int)mn;
    for (size_t k = 2; k + 1 < w.size(); ++k) {
        size_t eq = w[k].find('=');
        if (eq == std::string::npos) {
            err = "bad key " + w[k];
            return false;
        }
        std::string key = w[k].substr(0, eq), val = w[k].substr(eq + 1);
        if (managed && key == "session") {
            if (!r.session.empty() || val.size() != 32 || val.find_first_not_of("0123456789abcdef") != std::string::npos) {
                err = "malformed or duplicate session";
                return false;
            }
            r.session = std::move(val);
            continue;
        }
        if (key == "rid") {
            if (!r.rid.empty() || !er::valid_request_id(val)) {
                err = "malformed or duplicate rid";
                return false;
            }
            r.rid = std::move(val);
            continue;
        }
        double d = atof(val.c_str());
        if (key == "temperature") r.s.temperature = (float)d;
        else if (key == "top_p") r.s.top_p = (float)d;
        else if (key == "top_k") {
            const int tk = (int)d;
            r.s.top_k = (tk <= 0 || tk > 64) ? 64 : tk;
        }
        else if (key == "min_p") r.s.min_p = (float)d;
        else if (key == "penalty_repeat") r.s.rep = (float)d;
        else if (key == "penalty_freq") r.s.freq = (float)d;
        else if (key == "penalty_present") r.s.pres = (float)d;
        else if (key == "penalty_last_n") r.s.last_n = (int)d;
        else if (key == "seed") r.s.seed = (uint64_t)strtoull(val.c_str(), nullptr, 10);
        else if (key == "prefill") r.prefill_only = d != 0;
        else if (key == "cache_prompt") r.cache_prompt = (val != "0");
        else if (key == "preserve_reply") r.preserve_reply = (val != "0");
        else if (key == "ignore_eos") r.ignore_eos = (val != "0");
        else if (key == "image") r.images.push_back(pct_decode(val));  // HY4-VISION
        else if (key == "hold") {
            const size_t colon = val.find(':');
            char* e1 = nullptr;
            char* e2 = nullptr;
            const long n = colon == std::string::npos ? 0 : strtol(val.c_str(), &e1, 10);
            const long id = colon == std::string::npos ? -1 : strtol(val.c_str() + colon + 1, &e2, 10);
            if (r.hold_after != 0 || colon == std::string::npos || e1 != val.c_str() + colon || *e2 || n <= 0 || id < 0) {
                err = "invalid hold";
                return false;
            }
            r.hold_after = (int)n;
            r.hold_end = (int)id;
        }
        else if (key == "pcie_frac" || key == "spec_min_p" || key == "prefill_pipe") continue;  // tuning keys of the Strata engine: not ours
        else {
            err = "unsupported key " + key;
            return false;
        }
    }
    const std::string& ids = w.back();
    size_t p = 0;
    while (p < ids.size()) {
        char* ee = nullptr;
        long v = strtol(ids.c_str() + p, &ee, 10);
        if (ee == ids.c_str() + p) {
            err = "bad token id list";
            return false;
        }
        r.ids.push_back((int32_t)v);
        p = (size_t)(ee - ids.c_str());
        if (p < ids.size() && ids[p] == ',') ++p;
    }
    return true;
}

// ---- sampling on the host from the fp32 logits of the last position ----------------------------------------------------------------------------------------
// order: penalties on the logits, top-k candidates (<= 64), temperature softmax, min_p, top_p, draw
inline int sample_host(float* lg, int V, const SampleOpts& s, const std::vector<int32_t>& hist, std::mt19937_64& rng) {
    if (s.penalties() && s.last_n > 0) {
        size_t from = hist.size() > (size_t)s.last_n ? hist.size() - (size_t)s.last_n : 0;
        std::unordered_map<int32_t, int> count;
        for (size_t i = from; i < hist.size(); ++i) ++count[hist[i]];
        for (auto& kv : count) {
            if (kv.first < 0 || kv.first >= V) continue;
            float& x = lg[kv.first];
            if (s.rep != 1.f) x = x > 0 ? x / s.rep : x * s.rep;
            x -= (float)kv.second * s.freq + (s.pres != 0.f ? s.pres : 0.f);
        }
    }
    int K = std::min(std::max(1, s.top_k), 64);
    std::vector<int> idx(V);
    std::iota(idx.begin(), idx.end(), 0);
    std::partial_sort(idx.begin(), idx.begin() + K, idx.end(), [&](int a, int b) { return lg[a] > lg[b] || (lg[a] == lg[b] && a < b); });
    if (s.greedy()) return idx[0];
    std::vector<double> p(K);
    double mx = lg[idx[0]], sum = 0;
    for (int i = 0; i < K; ++i) {
        p[i] = std::exp((lg[idx[i]] - mx) / s.temperature);
        sum += p[i];
    }
    for (auto& x : p) x /= sum;
    int keep = K;
    if (s.min_p > 0.f) {
        double thr = s.min_p * p[0];
        keep = 1;
        while (keep < K && p[keep] >= thr) ++keep;
    }
    if (s.top_p < 1.f) {
        double c = 0;
        int k2 = 0;
        while (k2 < keep) {
            c += p[k2++];
            if (c >= s.top_p) break;
        }
        keep = std::max(1, k2);
    }
    double z = 0;
    for (int i = 0; i < keep; ++i) z += p[i];
    std::uniform_real_distribution<double> u(0.0, z);
    double r = u(rng), c = 0;
    for (int i = 0; i < keep; ++i) {
        c += p[i];
        if (r <= c) return idx[i];
    }
    return idx[keep - 1];
}

inline bool finite_row(const float* lg, int V) {
    for (int i = 0; i < V; i += 97)
        if (!std::isfinite(lg[i])) return false;
    return true;
}

// T13 only. Report logits before any generated row can make the two requests diverge.
inline void convcache_test_logits(Runner& r, std::vector<float>& logits) {
    HCK(hipMemcpy(logits.data(), r.logits, logits.size() * sizeof(float), hipMemcpyDeviceToHost));
    if (!std::all_of(logits.begin(), logits.end(), [](float x) { return std::isfinite(x); })) {
        proto("CC_TEST_TOP nonfinite");
        return;
    }
    std::vector<int> ids(logits.size());
    std::iota(ids.begin(), ids.end(), 0);
    const int n = std::min(8, (int)ids.size());
    std::partial_sort(ids.begin(), ids.begin() + n, ids.end(), [&](int a, int b) {
        return logits[a] == logits[b] ? a < b : logits[a] > logits[b];
    });
    std::string top;
    for (int i = 0; i < n; ++i) {
        char item[48];
        std::snprintf(item, sizeof item, " %d:%.9g", ids[i], logits[ids[i]]);
        top += item;
    }
    proto("CC_TEST_TOP%s", top.c_str());
}

// ---- the loop --------------------------------------------------------------------------------------------------------------------------------------------------
inline int hy4_serve_main(const ServeOpts& o) {
    hipDeviceProp_t p;
    HCK(hipGetDeviceProperties(&p, o.primary_gpu));
    size_t fr = 0, tot = 0;
    gpu_mem_avail(fr, tot);
    fprintf(stderr, "[gpu] %s %s free %.1f / %.1f GiB%s\n", p.name, gpu_arch(p), fr / 1073741824.0, tot / 1073741824.0, p.integrated ? " (UMA)" : "");
    std::string eff_vision = o.vision;
    if (eff_vision.empty() && is_gguf_file(o.model)) eff_vision = find_companion_mmproj(o.model);
    const bool vision_uses_gpu = !eff_vision.empty() && !VisionEncoder::should_use_cpu(o.vision_mode);
    GpuModel g;
    g.primary_gpu = o.primary_gpu;
    g.has_vision = vision_uses_gpu;
    g.draft_enabled = (o.draft != "off");
    g.vram_experts_gb_cap = o.vram_experts_gb;
    g.ram_experts_gb_cap = o.ram_experts_gb;
    g.layer_split_spec = o.layer_split;
    g.peer_devs = o.peer_devs;
    g.expert_profile = o.expert_profile;
    g.expert_profile_path = o.expert_profile_path;
    g.save_expert_profile_path = o.save_expert_profile_path;
    bool expert_split = !o.peer_devs.empty();
    size_t min_peer_tot = 0;
    for (int pd : o.peer_devs) {
        HCK(hipSetDevice(pd));
        size_t pfr = 0, ptot = 0;
        gpu_mem_avail(pfr, ptot);
        min_peer_tot = (min_peer_tot == 0) ? ptot : std::min(min_peer_tot, ptot);
    }
    if (!o.peer_devs.empty()) HCK(hipSetDevice(o.primary_gpu));
#ifdef STRATA_HY4_DISTRIBUTED
    if (o.remote_experts) {
        g.expert_shard = 0;
        expert_split = true;
    }
#endif
    const int serve_chunk = plan_memory(o.max_ctx, o.chunk, tot, o.model, expert_split, vision_uses_gpu, (int)o.peer_devs.size(), min_peer_tot, fr, o.draft != "off", o.kv_resident);
    g.planned_chunk = serve_chunk;
    if (!o.expert_mask_path.empty()) {
        std::string merr;
        if (!g.expert_mask.load_file(o.expert_mask_path, 41, 512, 16, merr)) {
            proto("ERR %s", merr.c_str());
            return 1;
        }
        fprintf(stderr, "[expert-mask] loaded %s: active=%lld masked=%lld (%.1f%%)\n",
                o.expert_mask_path.c_str(), (long long)g.expert_mask.active_count(),
                (long long)g.expert_mask.masked_count(), 100.0 * g.expert_mask.masked_fraction());
    }
    double t_load0 = now_s();
    if (!load_gpu_model(g, o.model, true)) {
        proto("ERR cannot load %s", o.model.c_str());
        return 1;
    }
    if (!o.dfly_override.empty()) {
        std::string derr;
        if (!load_dfly_override(g, o.dfly_override, derr)) {
            proto("ERR %s", derr.c_str());
            return 1;
        }
    }
    fprintf(stderr, "[load] total %.1f s\n", now_s() - t_load0);
    const int max_ctx = o.max_ctx;
    Runner r(g, max_ctx, std::max(serve_chunk, 1));
    r.index_topk = o.index_topk;
    r.index_on = o.no_index ? 0 : 1;
    r.tail_skip = o.tail_skip;
    r.route_prior = o.route_prior;
    r.kv_resident_req = o.kv_resident;
#ifdef STRATA_HY4_DISTRIBUTED
    r.remote_experts = o.remote_experts;
#endif
    std::string err;
    if (!r.init(o.no_engram ? std::string() : o.engram, err, o.no_engram)) {
        proto("ERR init: %s", err.c_str());
        return 1;
    }
    // --expert-profile-save: count the decode routes from here on and write them as a profile after a request (at most every
    // --expert-profile-save-every minutes) and when the input ends
    if (!o.expert_profile_save.empty()) r.route_heat.assign((size_t)41 * 512, 0);
    double profile_saved_at = now_s();
    auto save_profile = [&](const char* when) {
        if (o.expert_profile_save.empty()) return;
        uint64_t steps = 0;
        for (int l = 0; l < 41; ++l) {
            if (r.route_steps[l] == 0) {
                fprintf(stderr, "[profile] not saved (%s): MoE layer %d routed no decode step through the host, so its experts would rank last\n", when, l);
                return;
            }
            steps = std::max<uint64_t>(steps, r.route_steps[l]);
        }
        std::string perr;
        if (!write_strp_profile(o.expert_profile_save, 41, 512, rank_by_heat(41, 512, r.route_heat, g.place_pos), perr)) {
            fprintf(stderr, "[profile] not saved (%s): %s\n", when, perr.c_str());
            return;
        }
        profile_saved_at = now_s();
        fprintf(stderr, "[profile] saved %s (%s): %llu decode steps counted\n", o.expert_profile_save.c_str(), when, (unsigned long long)steps);
    };
    DFly2 df(r);
    bool use_spec = false;
    if (o.draft != "off") {
        if (r.Tc < 8 && o.draft != "mtp") {
            fprintf(stderr, "[dfly2] chunk %d < 8; starting without drafter\n", r.Tc);
        } else {
            size_t df_fr = 0, df_tot = 0;
            gpu_mem_avail(df_fr, df_tot);
            std::string df_path = o.draft_model;
            if (df_path.empty() && g.is_gguf && o.draft != "mtp") df_path = find_companion_dfly21(o.model);
            const size_t df_need = !df_path.empty() ? ((size_t)1280 << 20) : ((size_t)512 << 20);
            if (df_fr < df_need && r.vcache_nslots > 0) r.vcache_release_vram(df_need);
            if (o.draft == "mtp") {
                if (df.init_mtp(o.model, err)) {
                    use_spec = true;
                    r.det_mix = true;
                } else {
                    fprintf(stderr, "[mtp] built-in blk.42 MTP unavailable (%s); continuing without drafter\n", err.c_str());
                    err.clear();
                }
            } else if (!df_path.empty()) {
                if (df.init_gguf(df_path, err)) {
                    use_spec = true;
                    r.det_mix = true;
                } else {
                    fprintf(stderr, "[dfly2.1] external drafter unavailable (%s)\n", err.c_str());
                    err.clear();
                }
            } else if (df.init(err)) {
                use_spec = true;
                r.det_mix = true;
            } else {
                err.clear();
            }
            if (!use_spec && o.draft == "auto" && g.is_gguf && g.has_mtp) {
                if (df.init_mtp(o.model, err)) {
                    use_spec = true;
                    r.det_mix = true;
                } else {
                    fprintf(stderr, "[mtp] blk.42 fallback unavailable (%s); continuing without drafter\n", err.c_str());
                    err.clear();
                }
            }
        }
    }
    std::unique_ptr<Spec> spec;
    if (use_spec) spec.reset(new Spec(r, df, o.spec));
    // HY4_FREEZE_PLACEMENT=1: every expert keeps the device it has once loading is done: no promotions into the adaptive VRAM slots and no PCIe miss lane
    // (Runner::vcache_frozen, as --spec-check uses it). The CPU and the GPU expert kernels round differently, so with placement that follows timing the greedy
    // output differs from run to run; frozen, two runs of one request can be compared ID for ID. Slots still go back to the K/V as it grows (by position, not by time).
    {
        const char* fz = std::getenv("HY4_FREEZE_PLACEMENT");
        if (fz && atoi(fz) != 0) {
            r.vcache_flush();
            r.vcache_frozen = true;
            fprintf(stderr, "[serve] HY4_FREEZE_PLACEMENT=1: expert placement frozen after load (%d adaptive VRAM slots keep their experts; no promotions, no PCIe miss lane)\n",
                    r.vcache_nslots);
        }
    }
    // HY4_TEST_CONVCACHE=1 (T13 GPU tests only): placement frozen, CC_TEST_* lines on the protocol
    const char* cc_test_env = std::getenv("HY4_TEST_CONVCACHE");
    const bool cc_test = cc_test_env && std::string(cc_test_env) == "1";
    if (cc_test) {
        r.vcache_frozen = true;
        proto("CC_TEST_READY");
    }
    // HY4_LAYER_SPAN=N (off by default): read long prompts N full chunks at a time, one layer at a time (Runner::forward_span)
    {
        const char* ls = std::getenv("HY4_LAYER_SPAN");
        if (ls && atoi(ls) >= 2) r.span_init(atoi(ls));
    }
#ifdef STRATA_HY4_DISTRIBUTED
    if (o.remote_experts) o.remote_experts->start(r.Tc);
#endif
    const int V = r.c.vocab, EOS = r.c.eos, EOT = 120008;
    std::vector<int32_t> tok;
    tok.reserve((size_t)max_ctx + 16);  // real model token IDs [0, V): the Engram prefetch thread reads it
    std::vector<int32_t> key_tok;       // G4 prefix-matching keys: text tokens verbatim, image positions = synthetic hash IDs >= V
    key_tok.reserve((size_t)max_ctx + 16);
    int fwd = 0;                        // positions whose KV is resident (tok[0, fwd) went through forward_chunk)
    bool stopped_prefill = false;
    int ring_low = 0;                   // the SWA rings hold the rows [ring_low, fwd) (cc_ring_low)
    std::vector<float> hl((size_t)V);
    size_t f2 = 0, t2 = 0;
    gpu_mem_avail(f2, t2);
    std::string base = o.model;
    size_t sl = base.find_last_of("/\\");
    if (sl != std::string::npos) base = base.substr(sl + 1);
    // G3: load lightweight token_id -> decoded byte piece table from model file for exact reply-token preservation
    VocabTable vocab;
    ReplyTokenLedger reply_ledger;
    const bool g3_env_on = exact_reply_tokens_env_on();
    if (g3_env_on && vocab.load_from_model_file(o.model)) {
        fprintf(stderr, "[g3] exact reply-token preservation ready (%d vocab pieces)\n", vocab.size());
    }
    // HY4-VISION: pictures need the Vision mmproj/shard; probe it now (cheap, no GPU) so INFO tells serve the truth, and load it on the first picture request (not at start)
    bool images_ok = false;
    VisionShardInfo vprobe_info;
    VisionEncoder venc;
    VisionCtx vctx;
    if (!eff_vision.empty()) {
        std::string verr;
        if (vision_probe(eff_vision, vprobe_info, verr)) images_ok = true;
        else fprintf(stderr, "[vision] disabled: %s\n", verr.c_str());
    }
    const VitCfg active_vcfg = images_ok ? vprobe_info.c : VitCfg();
    // A12: Cap auto-CPU Vision resolution at 0.5 MP unless caller explicitly passed --image-max-pixels
    const int64_t eff_max_pixels = (!o.image_max_pixels_explicit && VisionEncoder::should_use_cpu(o.vision_mode))
        ? std::min<int64_t>(o.image_max_pixels, 524288) : o.image_max_pixels;
    // Lease-bound checkpoints use our slot format. The upstream three-tier cache
    // owns unleased sessions and its own image and reply-token ledger.
    strata::sessions::Slots leases;
    const bool managed = leases.enabled();
    if (managed || cc_test || r.expert_trace || !o.expert_profile_save.empty() ||
        getenv("STRATA_HY4_WINDOW_COPIES") || getenv("HY4_LAYER_SPAN")) {
        ManagedConvCache cc;
        if (managed) {
            if (!cc.init(r, {}, 0, 0, true)) {
                proto("ERR cannot initialize Hy4 managed checkpoint geometry");
                return 1;
            }
            proto("INFO managed_sessions=1");
        } else if (!o.cc_dir.empty() && !cc.init(r, o.cc_dir, o.cc_gib, o.cc_min)) {
            fprintf(stderr, "[convcache] off: cannot use %s\n", o.cc_dir.c_str());
        }
        const bool disk_cache = cc.on && !managed;
        const bool reuse = o.session_reuse || cc.on;
        // STRATA_HY4_WINDOW_COPIES=N (off by default): a prompt that leaves the resident text further back than the rings reach goes on from a saved window
        WindowCopies windows;
        auto window_to_host = [&](int pos, uint8_t* host, int only_layer = -1) {
            windows.each_piece(pos, [&](int l, int slot, int rows, size_t offset) {
                if (only_layer >= 0 && l != only_layer) return;
                HCK(hipMemcpyAsync(host + offset, (const uint8_t*)r.kcache[l] + mla_cache_bytes(slot, r.kv_q8), mla_cache_bytes(rows, r.kv_q8), hipMemcpyDeviceToHost, r.st));
            });
        };
        auto save_window = [&](int pos) {
            windows.save(tok, pos, ring_low, [&](uint8_t* host) {
                window_to_host(pos, host);
                HCK(hipStreamSynchronize(r.st));
            });
        };
        auto restore_window = [&](int pos) {
            const uint8_t* host = windows.rows(pos);
            windows.each_piece(pos, [&](int l, int slot, int rows, size_t offset) {
                HCK(hipMemcpyAsync((uint8_t*)r.kcache[l] + mla_cache_bytes(slot, r.kv_q8), host + offset, mla_cache_bytes(rows, r.kv_q8), hipMemcpyHostToDevice, r.st));
            });
            HCK(hipStreamSynchronize(r.st));
            ring_low = std::max(0, pos - r.c.window);
        };
        SpanWindows span_windows;  // declared after r, windows and window_to_host: it goes before them
        if (const char* wc = std::getenv("STRATA_HY4_WINDOW_COPIES"); wc && atoi(wc) > 0 && !reuse) {
            fprintf(stderr, "[windows] STRATA_HY4_WINDOW_COPIES needs --session-reuse 1 or a conversation cache; off\n");
        } else if (wc && atoi(wc) > 0) {
            WindowCopies::Shape shape{{}, r.ring, r.c.window, mla_cache_bytes(1, r.kv_q8)};
            for (int l = 0; l < r.c.n_layers; ++l)
                if (r.c.is_swa[l]) shape.layers.push_back(l);
            windows.init(shape, atoi(wc), r.cpu.optional_pin_budget());  // what is free above the RAM the engine leaves alone
            const double mib = windows.copy_bytes() / 1048576.0;
            if (!windows.on()) fprintf(stderr, "[windows] STRATA_HY4_WINDOW_COPIES=%s: no RAM to spare for a saved window of %.1f MiB; off\n", wc, mib);
            else fprintf(stderr, "[windows] STRATA_HY4_WINDOW_COPIES=%s: %d saved windows of %.1f MiB (%zu sliding-window layers), %.0f MiB of RAM\n", wc, windows.limit(), mib, shape.layers.size(), windows.limit() * mib);
            if (windows.on() && r.span_max >= 2) {
                const double span_mib = r.span_max * mib;
                const SpanWindows::Memory pinned{
                    [&r](size_t bytes) {
                        void* p = nullptr;
                        if (r.cpu.optional_pin_budget() >= bytes && hipHostMalloc(&p, bytes, hipHostMallocDefault) == hipSuccess) return (uint8_t*)p;
                        (void)hipGetLastError();
                        return (uint8_t*)nullptr;
                    },
                    [&r] { (void)hipStreamSynchronize(r.st); }, [](uint8_t* p) { (void)hipHostFree(p); }};
                if (span_windows.open(r.span_window, r.span_max, windows.copy_bytes(), pinned, [&](int layer, int k, int end) { window_to_host(end, span_windows.chunk(k), layer); }))
                    fprintf(stderr, "[windows] %.0f MiB more, pinned, for the chunk ends inside a layer span\n", span_mib);
                else fprintf(stderr, "[windows] cannot pin %.0f MiB for the chunk ends inside a layer span: a window is saved at the span's end only\n", span_mib);
            }
            if (windows.on()) r.cpu.refresh_cold_budget();
        }
        bool dirty = false, owned = false;
        ManagedConvCache::PictureKey resident_pictures{};
        auto save_managed = [&]() {
            if (!owned || !dirty || cc.ck_pos <= 0 || fwd < cc.ck_pos) return;
            bool ok = false;
            try {
                ok = leases.save([&](strata::sessions::Stream& io) {
                    return io.pod(resident_pictures) && cc.save_managed(io, r, tok, fwd);
                });
            } catch (const std::exception&) {
                // A failed save must not block a switch or shutdown.
            }
            if (ok) fprintf(stderr, "[hy4] saved %d prompt tokens\n", cc.ck_pos);
            else fprintf(stderr, "[hy4] skipping session save\n");
        };
        proto("INFO engine=hy4-serve-0 arch=hy4flash backend=hip format=%s model=%s layers=%d vocab=%d chunk=%d session_reuse=%d drafter=%s images=%d vision_mode=%s conversation_cache=%d",
              g.is_gguf ? "gguf" : "strata", base.c_str(), r.c.n_layers, V, r.Tc,
              reuse ? 1 : 0, use_spec ? df.drafter_name() : "none", images_ok ? 1 : 0,
              VisionEncoder::should_use_cpu(o.vision_mode) ? "cpu" : "gpu", disk_cache ? cc.parked() : -1);
        const bool measuring = std::getenv("STRATA_MANIFEST") != nullptr;
        if (measuring) {
            std::vector<int> selected{o.primary_gpu};
            selected.insert(selected.end(), o.peer_devs.begin(), o.peer_devs.end());
            for (size_t stage = 0; stage < selected.size(); ++stage) {
                const int ordinal = selected[stage];
                char bdf[32]{};
                if (hipDeviceGetPCIBusId(bdf, (int)sizeof bdf, ordinal) == hipSuccess)
                    proto("INFO device_pci_%d=%s device_stage_%d=%zu", ordinal, bdf, ordinal, stage);
            }
#if HY4_CUDA
            int runtime_version = 0;
            if (cudaRuntimeGetVersion(&runtime_version) == cudaSuccess)
                proto("INFO cuda_compile_version=%d cuda_runtime_version=%d", CUDART_VERSION, runtime_version);
#endif
        }
        if (!r.trace_init(o.model, err)) {
            proto("ERR %s", err.c_str());
            return 1;
        }
        proto("READY %d stop hold rid", max_ctx);

        LineInput in;
        in.start();
        std::string line;
        while (in.next(line)) {
            if (line == "QUIT") break;
            if (line.empty()) continue;
            GenReq q;
            std::string perr;
            if (!parse_gen(line, q, perr, managed)) {
                proto("ERR %s", perr.c_str());
                continue;
            }
            in.stop.store(false);
            // HY4-VISION (protocol 1.6b): image=<path> keys, one per image-pad token of the ids. Decode + resize the pictures (CPU), expand each pad to its run, tell serve with IMG lines.
            r.drain_engram();  // a prefetch issued before the previous request was cancelled may still read tok, r.vis and vctx.mask
            r.vis = nullptr;
            vctx.release();
            const bool has_images = !q.images.empty();
            const double t_req = now_s();
            std::vector<ImageRec> recs;
            if (has_images) {
                std::string ierr;
                if (!images_ok) {
                    proto("ERR image: this engine was started without the Vision shard (--vision Hy4-Flash-Vision.strata)");
                    continue;
                }
                bool bad = false;
                for (const std::string& f : q.images) {
                    ImageRec rc;
                    if (!prepare_picture(f, active_vcfg.min_pixels, eff_max_pixels, rc, ierr)) {
                        bad = true;
                        break;
                    }
                    recs.push_back(std::move(rc));
                }
                std::vector<int32_t> ex;
                if (bad || !expand_image_pads(q.ids, active_vcfg.image_token, recs, ex, ierr)) {
                    proto("ERR image: %s", ierr.c_str());
                    continue;
                }
                q.ids.swap(ex);
                for (size_t i = 0; i < recs.size(); ++i) proto("IMG %zu %d", i + 1, image_token_count(recs[i].h, recs[i].w));
            } else if (std::find(q.ids.begin(), q.ids.end(), (int32_t)active_vcfg.image_token) != q.ids.end()) {
                proto("ERR image: 0 files for %d image placeholders", (int)std::count(q.ids.begin(), q.ids.end(), (int32_t)active_vcfg.image_token));
                continue;
            }
            const int T0 = (int)q.ids.size();
            if (T0 == 0) {
                proto("ERR empty prompt");
                continue;
            }
            if (T0 >= max_ctx) {
                proto("ERR prompt exceeds context (%d of %d)", T0, max_ctx);
                continue;
            }
            if (q.prefill_only) {
                proto("ERR prefill=1 is not supported");
                continue;
            }
            if (q.hold_after > 0 && q.hold_end >= V) {
                proto("ERR invalid hold");
                continue;
            }
            // Encode pictures from the vision shard or mmproj before building the prompt.
            if (has_images) {
                std::string ierr;
                venc.cancel = &in.stop;
                if (!VisionEncoder::should_use_cpu(o.vision_mode))
                    r.vcache_release_vram(1280ull << 20);  // reclaim ~1.25 GiB from tail vcache slabs only when Vision runs on GPU
                if (!venc.load(eff_vision, ierr, o.vision_mode) || !vctx.setup(venc, r.st, q.ids, recs, r.Tc, ierr)) {
                    venc.unload();
                    if (in.stop.load()) {
                        proto("DONE 0 %d %.1f 0.0 cancel", T0, (now_s() - t_req) * 1000.0);
                        continue;
                    }
                    proto("ERR image: %s", ierr.c_str());
                    continue;
                }
                fprintf(stderr, "[vision] %zu picture(s), %d image rows, encoded in %.2f s%s\n", recs.size(), vctx.n_rows, vctx.t_encode, venc.cpu_mode ? " (CPU)" : "");
                // On <= 20 GB GPUs (or whenever free VRAM < 4 GiB, or CPU fallback), always unload Vision weights immediately after encoding
                // so hot MoE experts and elastic KV keep full VRAM headroom (#6528).
                size_t vf = 0, vt = 0;
                HCK(hipMemGetInfo(&vf, &vt));
                if (venc.cpu_mode || (!gpu_is_uma() && vt < ((size_t)22 << 30)) || vf < ((size_t)4 << 30)) venc.unload();
                r.vis = &vctx;
            }
            // KV reuse: pure extension, resident rewind (live or prompt-end ring copy), or parked SSD sequence
            int start = 0;
            bool from_ck = false;
            // Image pads alone identify neither the pixels nor the mRoPE grid.
            // Match every normalized input and its position, including on live reuse.
            ManagedConvCache::PictureKey pictures{};
            if (managed && has_images) {
                strata::common::Sha256 hash;
                for (size_t i = 0; i < recs.size(); ++i) {
                    const auto& im = recs[i];
                    const int layout[] = {vctx.spans[i].start, im.w, im.h};
                    hash.update(reinterpret_cast<const uint8_t*>(layout), sizeof(layout));
                    hash.update(im.rgb.data(), im.rgb.size());
                }
                pictures = hash.finish();
            }
            if (managed && (resident_pictures != pictures || !leases.same_live(q.session))) {
                save_managed();
                // Discard both resident candidates before loading even a single
                // row. A short read or rejected lease must leave no usable prefix.
                fwd = 0;
                cc.ck_pos = -1;
                windows.cut(0);
                dirty = false;
                resident_pictures = pictures;
                owned = leases.select(q.session);
                if (owned) {
                    bool ok = false;
                    try {
                        ok = leases.restore([&](strata::sessions::Stream& io) {
                            ManagedConvCache::PictureKey saved_pictures{};
                            if (!io.pod(saved_pictures) || pictures != saved_pictures) return false;
                            start = cc.load_managed(io, r, q.ids, ring_low);
                            return start > 0;
                        });
                    } catch (const std::exception&) {
                        // Rebuild every attended row and every completed pool group.
                    }
                    if (!ok) start = 0;
                    else fprintf(stderr, "[hy4] restored %d prompt tokens\n", start);
                }
            }
            // The picture key guards the live ring as well as a leased file.
            const bool cacheable = !has_images || owned || (managed && q.session.empty());
            if (cacheable && reuse && fwd > 0 && (int)tok.size() >= fwd) {
                const int n = cc_common(tok.data(), fwd, q.ids);
                // an exact extension reads only the new tokens; a prompt that is exactly the resident tokens (a DFly2 window stopped inside its
                // accepted rows by STOP, the token limit or a hold, and the request continues from there) reads its last token again for the
                // logits, as a verify step rewrites a position; otherwise the live state is rewound to the common prefix, with or without the
                // disk cache, when the ring still holds it
                start = stopped_prefill ? cc_stopped_start(n, fwd, T0, r.Tc, r.c.window, ring_low)
                                        : std::max(0, cc_live_start(n, fwd, T0, r.ring, r.c.window, ring_low));
                if (cc.on && cc.ck_pos <= fwd && start != fwd) {
                    const int s_ck = cc_start_for(n, cc.ck_pos, T0, r.ring, r.c.window, cc.ck_low);
                    if (s_ck > start) {
                        start = s_ck;
                        from_ck = true;
                    }
                }
            }
            stopped_prefill = false;
            const int saved = has_images ? 0 : windows.find(q.ids);  // also after a STOP inside a layer span, when nothing else is left
            bool from_window = saved > start;
            if (from_window) {
                start = saved;
                from_ck = false;
            }
            CcPick pk;
            if (disk_cache && !has_images) {
                pk = cc.best(q.ids);
                if (pk.start - start <= 256) pk = {};
            }
            const bool same_conv = start > 0 && (cc.ck_pos > 0 ? start >= cc.ck_pos - 64 : fwd - start <= 512);
            if (disk_cache && dirty && fwd >= cc.min_tokens && (pk || !same_conv)) {
                cc.park(r, tok, fwd, ring_low, pk);
                dirty = false;
                if (!has_images) {
                    pk = cc.best(q.ids);
                    if (pk.start - start <= 256) pk = {};
                }
            }
            if (pk) {
                std::string cerr;
                const CcRestore result = cc.restore(r, pk, q.ids, cerr);
                if (result != CcRestore::unavailable) {  // the sparse rows are the parked text's now, or partly
                    from_window = false;
                    windows.cut(0);
                }
                if (result == CcRestore::restored) {
                    start = pk.start;
                    from_ck = false;
                    dirty = false;
                    ring_low = pk.low;
                } else {
                    if (result == CcRestore::partial) {
                        // A payload read may already have overwritten the resident ring or sparse rows.
                        // Forward from zero so each attended row and completed pool group is rebuilt.
                        start = 0;
                        from_ck = false;
                        dirty = false;
                    }
                    fprintf(stderr, "[convcache] %s: %s\n", cerr.c_str(), start > 0 ? "using resident state" : "reading the prompt instead");
                }
            }
            if (from_ck) {
                cc.restore_checkpoint(r);
                ring_low = cc.ck_low;
            }
            if (from_window) {
                restore_window(start);
                fprintf(stderr, "[windows] going on from the window saved at %d tokens\n", start);
            }
            windows.cut(start);
            if (start == 0) ring_low = 0;
            // A divergent prompt rewrites sparse rows in the previous cut.
            // STOP before the next checkpoint must never pair them with its old ring.
            if (start == 0 || start < cc.ck_pos) cc.ck_pos = -1;
            tok.assign(q.ids.begin(), q.ids.end());
            r.engram_carry.sync_from_history(tok.data(), start);
            fwd = 0;
            if (start > 0) proto("RESUME %d", start);
            std::mt19937_64 rng(q.s.seed ? q.s.seed : std::random_device{}());
            const double t0 = has_images ? t_req : now_s();  // the prompt time of a picture request includes the picture encoding
            int done = start;
            bool cancelled = false, failed = false;
#if HY4_CUDA
            skd::measure_cublas_prefill = measuring;
            skd::measured_cublas_prefill_calls = 0;
            skd::measured_cublas_captures = 0;
#endif
            if (r.expert_trace) r.trace_request(q.rid.empty() ? "local" : q.rid.c_str(), T0);
            // HY4_LAYER_SPAN=N: two or more full chunks ahead are read as one span, one layer at a time (Runner::forward_span); it fetches their Engram rows itself
            auto span_next = [&](int at) { return r.span_max >= 2 && (T0 - at) / r.Tc >= 2 && r.span_ok(r.Tc); };
            const uint64_t span_n0 = r.span_n, span_c0 = r.span_chunks, span_a0 = r.span_area_bytes, span_ae0 = r.span_area_experts;
            const uint64_t span_x0 = r.span_extra_bytes, span_xe0 = r.span_extra_experts, span_r0 = r.span_restore_bytes, span_b0 = r.span_xbuf_n;
            if (!span_next(done)) r.prefetch_engram(tok.data(), done, std::min(r.Tc, T0 - done));
            PromptRead reading;  // a failed cold expert read is retried once: the reads are idempotent and the chunk rewrites its K/V positions
            while (done < T0) {
                int T = std::min(r.Tc, T0 - done);
                int step = T;  // tokens read by this pass of the loop
                reading.begin_pass();
                if (span_next(done)) {
                    bool stopped = false;
                    const int chunks = std::min((T0 - done) / r.Tc, r.span_max);
                    const int got = r.forward_span(tok.data(), done, chunks, err, &in.stop, stopped);
                    if (got <= 0) {
                        if (stopped) {
                            cancelled = true;
                            break;
                        }
                        if (!reading.failed() && Runner::cold_read_error(err) && PromptRead::can_repeat(done, chunks * r.Tc, r.ring, r.c.window)) {
                            reading.read_failed();
                            fprintf(stderr, "[serve] %s; reading the span at %d again\n", err.c_str(), done);
                            continue;
                        }
                        failed = true;
                        break;
                    }
                    T = r.Tc;
                    step = got * r.Tc;
                } else if (!r.forward_chunk(tok.data(), done, T, err)) {
                    if (!reading.failed() && Runner::cold_read_error(err)) {
                        reading.read_failed();
                        fprintf(stderr, "[serve] %s; reading the chunk at %d again\n", err.c_str(), done);
                        continue;
                    }
                    failed = true;
                    break;
                }
                done += step;
                if (done < T0 && !span_next(done)) r.prefetch_engram(tok.data(), done, std::min(r.Tc, T0 - done));
                const bool last = done == T0;
                if (done > start) dirty = true;
                if (last) {
                    r.head(T, T - 1);
                    if (use_spec) df.snap_h(0);
                }
                HCK(hipStreamSynchronize(r.st));
                r.pflush();
                const double ms = (now_s() - t0) * 1000.0;
                proto("PP %d %d %.0f %.1f", done, T0, ms, (done - start) / std::max(1e-9, ms / 1000.0));
                fwd = done;
                reading.end_pass(done);
                const bool save_windows = !has_images && !reading.failed();
                for (int k = 0, at = done - step + T; at < done; ++k, at += T) {  // the chunk ends inside a layer span
                    ring_low = cc_ring_low(ring_low, at, r.ring, r.c.window);
                    if (save_windows && span_windows.on())
                        windows.save(tok, at, ring_low, [&](uint8_t* host) { std::memcpy(host, span_windows.chunk(k), windows.copy_bytes()); });
                }
                // This pass wrote exactly through done-1. Retain the previous
                // low watermark, including any earlier speculative writes.
                const int prefill_low = std::max(ring_low, done - r.ring);
                ring_low = cc_ring_low(ring_low, done, r.ring, r.c.window);
                if (save_windows) save_window(done);
                if (last && cacheable) cc.checkpoint(r, T0, ring_low);
                if (!last && in.stop.load()) {
                    ring_low = prefill_low;
                    cancelled = true;
                    break;
                }
            }
            if (reading.failed()) windows.cut(0);  // also when the repeated read was good
#if HY4_CUDA
            skd::measure_cublas_prefill = false;
#endif
            if (r.span_n > span_n0)
                fprintf(stderr, "[span] prompt: %llu span(s) (%llu with two residual buffers on the card) of %llu chunks; layer area %.2f GB (%llu experts), copied per chunk %.2f GB (%llu experts), slot experts put back %.2f GB\n",
                        (unsigned long long)(r.span_n - span_n0), (unsigned long long)(r.span_xbuf_n - span_b0), (unsigned long long)(r.span_chunks - span_c0), (r.span_area_bytes - span_a0) / 1e9,
                        (unsigned long long)(r.span_area_experts - span_ae0), (r.span_extra_bytes - span_x0) / 1e9, (unsigned long long)(r.span_extra_experts - span_xe0),
                        (r.span_restore_bytes - span_r0) / 1e9);
            // a cold expert read that failed twice ends this request, not the engine: nothing this request computed is trusted any more,
            // so the next request reads its prompt from the beginning and no checkpoint of this conversation is used
            auto drop_conversation = [&]() {
                r.drain_engram();
                fwd = 0;
                dirty = false;
                cc.ck_pos = -1;
                windows.cut(0);
            };
            if (failed) {
                r.drain_engram();
                proto("ERR forward: %s", err.c_str());
                if (!Runner::cold_read_error(err)) return 1;
                drop_conversation();
                continue;
            }
            const double prompt_ms = (now_s() - t0) * 1000.0;
            if (r.expert_trace) r.trace_finish_prompt(done - start);
            int made = 0;
            const char* finish = "length";
            const double t1 = now_s();
            if (cancelled) {
                if (r.expert_trace) r.trace_end_request(0);
                proto("DONE 0 %d %.1f 0.0 cancel", T0, prompt_ms);
                const int discarded = r.drain_engram();
                if (cc_test) fprintf(stderr, "[convcache-test] STOP drained %d pending Engram slot(s)\n", discarded);
                // The next request goes on after the finished chunks (tok only shrinks now: the drained fetch was reading it).
                fwd = reading.keep(reuse, has_images);
                stopped_prefill = fwd > 0;
                tok.resize((size_t)fwd);
                continue;
            }
            // decode statistics of this request (printed after DONE): the counters before the first decode step
            const double st_wait0 = r.t_cpu_wait;
            const double st_route0 = r.t_route_sync, st_join0 = r.t_pool_join, st_slot0 = r.t_slot_sync;
            const uint64_t st_steps0 = r.small_steps, st_rows0 = r.small_rows, st_prom0 = r.vc_promotes;
            const uint64_t st_p0[5] = {r.pairs_vram, r.pairs_peer, r.pairs_pcie, r.pairs_cpu, r.pairs_cold};
            const CpuExpertStats st_cpu0 = r.cpu.stats();
            const uint64_t st_dc0[5] = {r.dc_experts, r.dc_hits, r.dc_reads, r.dc_read_bytes, r.dc_pairs};
            const double st_dcw0 = r.dc_wait_s;
            const int room = max_ctx - T0 - 1;
            const int limit = std::min(q.max_new, std::max(0, room));
            if (cc_test && limit > 0) convcache_test_logits(r, hl);
            bool nonfinite = false;
            // the logits of the last prompt position are on the device now
            const bool greedy_fast = q.s.greedy() && !q.s.penalties();
            bool first = true;
            bool holding = q.hold_after > 0, held = false;  // hold=N:ID: holding until token ID is generated; held: the request ended at the hold point
            const bool spec_path = use_spec && limit > 0;
            if (spec_path) {
                // DFly2 lossless greedy + exact probabilistic rejection sampling: tokens are emitted as they are accepted
                std::string fin, e2;
                int emitted = 0;
                fwd = spec->run(tok, limit, max_ctx, EOS, EOT, [&](int t) {
                    proto("T %d", t);
                    ++emitted;
                    if (t == q.hold_end) holding = false;
                    // the hold point: stop after this token; the spec loop keeps the K/V of the emitted tokens it verified, as after STOP (fwd <= tok.size())
                    if (holding && emitted == q.hold_after && t != EOS && t != EOT && emitted < limit) {
                        held = true;
                        return false;
                    }
                    return !in.stop.load();
                }, fin, e2, made, &q.s, &rng);
                if (fin == "error") {
                    r.drain_engram();
                    proto("ERR spec: %s", e2.c_str());
                    if (!Runner::cold_read_error(e2)) return 1;
                    drop_conversation();
                    continue;
                }
                finish = held ? "hold" : fin == "stop" ? "stop" : fin == "cancel" ? "cancel" : "length";
                spec->report(stderr, (now_s() - t1) * 1000.0);
            }
            while (!spec_path && made < limit) {
                int next = 0;
                if (greedy_fast) {
                    hipLaunchKernelGGL(k_argmax, dim3(1), dim3(1024), 0, r.st, r.logits, V, r.d_argmax);
                    int32_t nx = 0;
                    HCK(hipMemcpy(&nx, r.d_argmax, 4, hipMemcpyDeviceToHost));
                    next = nx;
                } else {
                    HCK(hipMemcpy(hl.data(), r.logits, (size_t)V * 4, hipMemcpyDeviceToHost));
                    if (!finite_row(hl.data(), V)) {
                        nonfinite = true;
                        break;
                    }
                    next = sample_host(hl.data(), V, q.s, tok, rng);
                }
                (void)first;
                first = false;
                tok.push_back(next);
                ++made;
                proto("T %d", next);
                if (next == EOS || next == EOT) {
                    finish = "stop";
                    break;
                }
                if (next == q.hold_end) holding = false;
                if (in.stop.load()) {
                    finish = "cancel";
                    break;
                }
                if (made >= limit) break;
                if (holding && made == q.hold_after) {
                    held = true;
                    finish = "hold";
                    break;
                }
                int pos = (int)tok.size() - 1;
                if (!r.forward_step(tok.data(), pos, 1, err)) {
                    failed = true;
                    break;
                }
                fwd = pos + 1;
                r.head(1, 0);
                HCK(hipStreamSynchronize(r.st));
                r.pflush();
            }
            if (failed) {
                r.drain_engram();
                proto("ERR forward: %s", err.c_str());
                if (!Runner::cold_read_error(err)) return 1;
                drop_conversation();
                continue;
            }
            if (r.expert_trace) r.trace_end_request(made);
            if (nonfinite) finish = "nonfinite";
            if (managed && nonfinite) drop_conversation();
            if (!reuse || !cacheable) fwd = 0;
            ring_low = cc_ring_low(ring_low, fwd, r.ring, r.c.window);
            r.drain_engram();
            r.vis = nullptr;
            const double decode_ms = (now_s() - t1) * 1000.0;
            if (cc_test) proto("CC_TEST_FWD %d", fwd);
#if HY4_CUDA
            if (measuring) {
                proto("DONE %d %d %.1f %.1f %s 0 0 %d cublas_prefill=%llu:%llu", made, T0, prompt_ms,
                      decode_ms, finish, start, (unsigned long long)skd::measured_cublas_prefill_calls,
                      (unsigned long long)skd::measured_cublas_captures);
            } else
#endif
            proto("DONE %d %d %.1f %.1f %s 0 0 %d", made, T0, prompt_ms, decode_ms, finish, start);
            if (nonfinite) windows.cut(0);
            else if (fwd > 0 && !reading.failed()) save_window(fwd);  // the next prompt often leaves this text right behind the reply
            // Per step the host's route synchronization and miss handler time,
            // per verified row the routed pairs by the device that computed them, and the SSD reads of the cold experts
            const uint64_t st_steps = r.small_steps - st_steps0, st_rows = r.small_rows - st_rows0;
            if (st_steps > 0) {
                const uint64_t st_p[5] = {r.pairs_vram - st_p0[0], r.pairs_peer - st_p0[1], r.pairs_pcie - st_p0[2], r.pairs_cpu - st_p0[3], r.pairs_cold - st_p0[4]};
                const double rows = (double)std::max<uint64_t>(st_rows, 1);
                const uint64_t all = st_p[0] + st_p[1] + st_p[2] + st_p[3] + st_p[4];
                fprintf(stderr, "[serve] decode: %d tokens, %llu steps of %.2f rows, %.1f ms per step, host spent %.2f ms per step on route sync and misses; "
                                "routed pairs per row: primary VRAM %.1f, peer %.1f, PCIe lane %.1f, CPU %.1f, SSD %.1f (%.1f%% on a card); %llu promotions%s\n",
                        made, (unsigned long long)st_steps, st_rows / (double)st_steps, decode_ms / (double)st_steps, (r.t_cpu_wait - st_wait0) * 1000.0 / (double)st_steps,
                        st_p[0] / rows, st_p[1] / rows, st_p[2] / rows, st_p[3] / rows, st_p[4] / rows, all ? 100.0 * (st_p[0] + st_p[1] + st_p[2]) / (double)all : 0.0,
                        (unsigned long long)(r.vc_promotes - st_prom0), r.vcache_frozen ? " (placement frozen)" : "");
                const double unit = 1000.0 / (double)st_steps;
                const double sync = r.t_route_sync - st_route0, join = r.t_pool_join - st_join0, slot = r.t_slot_sync - st_slot0;
                fprintf(stderr, "[serve] hybrid host ms/step: route_sync=%.3f pool_join=%.3f scratch_sync=%.3f other=%.3f\n",
                        sync * unit, join * unit, slot * unit, (r.t_cpu_wait - st_wait0 - sync - join - slot) * unit);
                if (r.hyb && r.has_cold) {
                    const CpuExpertStats c1 = r.cpu.stats();
                    fprintf(stderr, "[serve] decode cold: %.2f SSD reads per row (%.2f MB), %.2f cache hits per row, pool waited %.3f ms per step for reads\n",
                            (c1.cold_reads - st_cpu0.cold_reads) / rows, (c1.cold_bytes - st_cpu0.cold_bytes) / 1e6 / rows, (c1.cold_hits - st_cpu0.cold_hits) / rows,
                            (c1.cold_wait_s - st_cpu0.cold_wait_s) * 1000.0 / (double)st_steps);
                    if (r.dc_on)
                        fprintf(stderr, "[serve] decode cold on the card (STRATA_HY4_DEC_COLD_GPU): %.2f experts per row (%.1f routed pairs), %.2f SSD reads per row (%.2f MB), "
                                        "%.2f ring hits per row, host waited %.3f ms per step for the reads\n",
                                (r.dc_experts - st_dc0[0]) / rows, (r.dc_pairs - st_dc0[4]) / rows, (r.dc_reads - st_dc0[2]) / rows, (r.dc_read_bytes - st_dc0[3]) / 1e6 / rows,
                                (r.dc_hits - st_dc0[1]) / rows, (r.dc_wait_s - st_dcw0) * 1000.0 / (double)st_steps);
                    if (c1.cold_slots_cap > 0)
                        fprintf(stderr, "[serve] cold cache elastic: %d of %d slots (%.0f MiB) now, fewest %d; %llu shrinks, %llu grows since the start\n", c1.cold_slots, c1.cold_slots_cap,
                                c1.cold_slots * (double)c1.cold_slot_bytes / 1048576.0, c1.cold_slots_lowest, (unsigned long long)c1.cold_shrinks, (unsigned long long)c1.cold_grows);
                }
            }
            if (st_steps > 0 && r.hyb) {
                const CpuExpertStats c1 = r.cpu.stats();
                const uint64_t g1 = c1.col_groups[0] - st_cpu0.col_groups[0], g2 = c1.col_groups[1] - st_cpu0.col_groups[1];
                if (g1 + g2 > 0)
                    fprintf(stderr, "[serve] decode hidden columns (STRATA_HY4_COUNT_COLUMNS): zero groups of 4 in every row using the expert: %.2f%% of %llu (experts of one row), %.2f%% of %llu (shared by rows)\n",
                            g1 ? 100.0 * (c1.col_zero[0] - st_cpu0.col_zero[0]) / (double)g1 : 0.0, (unsigned long long)g1,
                            g2 ? 100.0 * (c1.col_zero[1] - st_cpu0.col_zero[1]) / (double)g2 : 0.0, (unsigned long long)g2);
            }
            if (o.expert_profile_save_min > 0.0 && now_s() - profile_saved_at >= o.expert_profile_save_min * 60.0) save_profile("after a request");
        }
        save_profile("end of input");
        r.drain_engram();
        if (managed) save_managed();
        else if (disk_cache && dirty && fwd >= cc.min_tokens) cc.park(r, tok, fwd, ring_low);
        HCK(hipDeviceSynchronize());
        return 0;
    }
    ConvCache3Tier cc;
    cc.init(r, o.cc_dir, o.cc_gib, o.cc_ssd_slots, o.cc_ram_mib, o.cc_ram_slots, o.cc_min, o.model,
            strata::hy4_flash::SessionDiskStore::kDefaultMinFreeBytes, ram_avail_gb());
    cc.set_ram_admit([](std::size_t need_bytes) -> bool {
        const double free_gb = ram_avail_gb();
        return free_gb <= 0.1 || static_cast<double>(need_bytes) <= std::max(0.0, free_gb - 2.0) * 1073741824.0;
    });
    const bool reuse = o.session_reuse || cc.on || cc.rewind_on;
    bool dirty = false;
    std::vector<strata::hy4_flash::SessionImageSpan> live_img_spans;
    emit_hy4_active_features(r, use_spec ? spec->cfg.K : 0);
    const std::string tier_info = cc.telemetry_info_line();
    fprintf(stderr, "%s\n", tier_info.c_str());
    proto("%s", tier_info.c_str());
    proto("INFO engine=hy4-serve-0 arch=hy4flash backend=hip format=%s model=%s layers=%d vocab=%d chunk=%d session_reuse=%d drafter=%s images=%d vision_mode=%s conversation_cache=%d session_3tier_spill=%d kv_resident=%d g3_exact_reply=%d g4_image_reuse=1",
          g.is_gguf ? "gguf" : "strata", base.c_str(), r.c.n_layers, V, r.Tc,
          reuse ? 1 : 0, use_spec ? df.drafter_name() : "none", images_ok ? 1 : 0,
          VisionEncoder::should_use_cpu(o.vision_mode) ? "cpu" : "gpu", cc.on ? cc.parked() : (cc.rewind_on ? 0 : -1),
          cc.ssd_on ? 1 : 0,
          r.kv_resident_on ? r.kv_resident_cells : 0, (g3_env_on && vocab.ready()) ? 1 : 0);
    proto("READY %d stop hold rid", max_ctx);

    LineInput in;
    in.start();
    std::string line;
    while (in.next(line)) {
        if (line == "QUIT") break;
        if (line.empty()) continue;
        GenReq q;
        std::string perr;
        if (!parse_gen(line, q, perr)) {
            proto("ERR %s", perr.c_str());
            continue;
        }
        in.stop.store(false);
        // F12: Always drain/cancel any stale background Engram prefetch before modifying tok or starting a new request!
        r.cancel_engram_prefetch();
        // A14 (HY-08): Snapshot per-request telemetry counters for accurate DONE reporting
        const long spec_acc0 = spec ? spec->S.accepted : 0;
        const long spec_off0 = spec ? spec->S.verified_slots : 0;
        const long spec_rounds0 = spec ? spec->S.spec_iters : 0;
        const double spec_draft_ms0 = spec ? spec->S.t_draft : 0.0;
        const uint64_t vc_hits0 = r.vc_hits;
        const uint64_t vc_misses0 = r.vc_misses;
        const uint64_t cpu_exp0 = r.dec_pcie_cpu_experts;
        const uint64_t pcie_exp0 = r.dec_pcie_gpu_experts;
        const hy4::CpuExpertStats cold0 = r.hyb ? r.cpu.stats() : hy4::CpuExpertStats();
        auto emit_done_line = [&](int gen_tok, int p_tok, double p_ms, double d_ms, const char* fin_s, int reused_tok, int p_read) {
            const long d_acc = spec ? (spec->S.accepted - spec_acc0) : 0;
            const long d_off = spec ? (spec->S.verified_slots - spec_off0) : 0;
            const long d_rounds = spec ? (spec->S.spec_iters - spec_rounds0) : 0;
            const double d_draft_ms = spec ? (spec->S.t_draft - spec_draft_ms0) : 0.0;
            uint64_t d_hits = r.vc_hits - vc_hits0;
            uint64_t d_misses = r.vc_misses - vc_misses0;
            uint64_t d_lookups = d_hits + d_misses;
            if (!r.hyb && d_lookups == 0 && gen_tok > 0) {
                d_hits = (uint64_t)gen_tok * 41ull * 16ull;
                d_lookups = d_hits;
            }
            const hy4::CpuExpertStats cold1 = r.hyb ? r.cpu.stats() : hy4::CpuExpertStats();
            const uint64_t d_cpu_exp = r.dec_pcie_cpu_experts - cpu_exp0;
            const uint64_t d_pcie_exp = r.dec_pcie_gpu_experts - pcie_exp0;
            const uint64_t d_file_blobs = cold1.cold_reads - cold0.cold_reads;
            const double d_file_mb = (double)(cold1.cold_bytes - cold0.cold_bytes) / 1e6;
            const int kv_in_vram = (!r.kv_is_host && (!r.kv_resident_on || r.kv_using_res)) ? 1 : 0;
            const double hit_pct = d_lookups > 0 ? (100.0 * (double)d_hits / (double)d_lookups) : 100.0;
            proto("DONE %d %d %.1f %.1f %s %ld %ld %d %llu %llu %llu %llu %.2f %d %llu drafter=%s rounds=%ld draft_ms=%.1f kv_in_vram=%d hit_rate=%.1f cpu_experts=%llu",
                  gen_tok, p_tok, p_ms, d_ms, fin_s, d_acc, d_off, reused_tok,
                  (unsigned long long)d_hits, (unsigned long long)d_lookups,
                  (unsigned long long)d_cpu_exp, (unsigned long long)d_file_blobs, d_file_mb,
                  std::max(0, p_read), (unsigned long long)d_pcie_exp,
                  use_spec ? df.drafter_name() : "none", d_rounds, d_draft_ms,
                  kv_in_vram, hit_pct, (unsigned long long)d_cpu_exp);
        };
        // HY4-VISION (protocol 1.6b): image=<path> keys, one per image-pad token of the ids. Decode + resize the pictures (CPU), expand each pad to its run, tell serve with IMG lines.
        r.vis = nullptr;
        vctx.release();
        const bool has_images = !q.images.empty();
        const double t_req = now_s();
        std::vector<ImageRec> recs;
        std::vector<uint64_t> img_hashes;
        std::vector<int32_t> key_ids;
        std::vector<ImageSpan> req_spans;
        RopePos req_pos;
        if (has_images) {
            std::string ierr;
            if (!images_ok) {
                proto("ERR image: this engine was started without the Vision shard (--vision Hy4-Flash-Vision.strata)");
                continue;
            }
            bool bad = false;
            for (const std::string& f : q.images) {
                ImageRec rc;
                if (!prepare_picture(f, active_vcfg.min_pixels, eff_max_pixels, rc, ierr)) {
                    bad = true;
                    break;
                }
                img_hashes.push_back(hash_image_rec(rc, active_vcfg, eff_max_pixels));
                recs.push_back(std::move(rc));
            }
            std::vector<int32_t> ex;
            if (bad || !expand_image_pads(q.ids, active_vcfg.image_token, recs, ex, ierr)) {
                proto("ERR image: %s", ierr.c_str());
                continue;
            }
            q.ids.swap(ex);
            if (!build_prefix_key_ids(q.ids, active_vcfg.image_token, recs, img_hashes, V, key_ids, req_spans, req_pos, ierr)) {
                proto("ERR image: %s", ierr.c_str());
                continue;
            }
            for (size_t i = 0; i < recs.size(); ++i) proto("IMG %zu %d", i + 1, image_token_count(recs[i].h, recs[i].w));
        } else {
            if (std::find(q.ids.begin(), q.ids.end(), (int32_t)active_vcfg.image_token) != q.ids.end()) {
                proto("ERR image: 0 files for %d image placeholders", (int)std::count(q.ids.begin(), q.ids.end(), (int32_t)active_vcfg.image_token));
                continue;
            }
            key_ids = q.ids;
        }
        // G3: canonicalize any re-tokenized assistant replies back to their exact original generated tokens BEFORE prefix matching!
        if (g3_env_on && q.preserve_reply && vocab.ready()) {
            int replaced_toks = 0;
            const size_t max_prompt = max_ctx > 1 ? static_cast<size_t>(max_ctx - 1) : 0u;
            const int splices = reply_ledger.canonicalize(q.ids, key_ids, vocab, V, &replaced_toks, max_prompt);
            if (splices > 0) {
                fprintf(stderr, "[g3] preserved exact reply tokens (%d span(s), %d re-tokenized tokens canonicalized)\n", splices, replaced_toks);
                if (has_images) {
                    std::string ierr;
                    if (!build_prefix_key_ids(q.ids, active_vcfg.image_token, recs, img_hashes, V, key_ids, req_spans, req_pos, ierr)) {
                        proto("ERR image: %s", ierr.c_str());
                        continue;
                    }
                }
            }
        }
        const int T0 = (int)q.ids.size();
        if (T0 == 0) {
            proto("ERR empty prompt");
            continue;
        }
        if (T0 >= max_ctx) {
            proto("ERR prompt exceeds context (%d of %d)", T0, max_ctx);
            continue;
        }
        if (q.hold_after > 0 && q.hold_end >= V) {
            proto("ERR invalid hold");
            continue;
        }
        if (q.prefill_only) {
            proto("ERR prefill=1 is not supported");
            continue;
        }
        std::vector<strata::hy4_flash::SessionImageSpan> prompt_img_spans;
        prompt_img_spans.reserve(req_spans.size());
        for (size_t k = 0; k < req_spans.size() && k < img_hashes.size(); ++k) {
            prompt_img_spans.push_back(strata::hy4_flash::SessionImageSpan{
                static_cast<int32_t>(req_spans[k].start), static_cast<int32_t>(req_spans[k].n), img_hashes[k]});
        }
        // G4 + L2 KV reuse: works for BOTH text-only AND multimodal (picture) chats using `key_tok` vs `key_ids`!
        // Reuses text before the first picture immediately, reuses identical pictures (pixel+grid hash match),
        // and rejects different same-size pictures, resized pictures, or text-vs-image mismatches.
        int start = 0;
        bool from_ck = false;
        const bool allow_reuse = reuse && q.cache_prompt;
        if (allow_reuse && fwd > 0 && (int)key_tok.size() >= fwd) {
            const int n = ConvCache3Tier::common(key_tok.data(), fwd, key_ids);
            if (n == fwd && fwd < T0) start = clamp_prefix_for_images(fwd, req_spans, T0);
            else if (cc.rewind_on && n > 0) {
                cc.note_written(fwd);
                const int s_live = cc.start_for(n, fwd, T0, cc.live_ring_min);
                const int s_ck = (cc.ck_pos > 0 && cc.ck_pos <= fwd) ? cc.start_for(n, cc.ck_pos, T0, cc.ck_ring_min) : -1;
                if (s_live > 0 && s_live >= s_ck) start = clamp_prefix_for_images(s_live, req_spans, T0);
                else if (s_ck > 0) {
                    start = clamp_prefix_for_images(s_ck, req_spans, T0);
                    from_ck = (start > 0);
                }
            }
        }
        ConvCache3Tier::Pick pk;
        if (cc.on && q.cache_prompt) {
            pk = cc.best(key_ids, prompt_img_spans);
            if (pk.valid()) {
                pk.start = clamp_prefix_for_images(pk.start, req_spans, T0);
                if (pk.start <= start + 256) pk = ConvCache3Tier::Pick();
            }
        }
        const bool same_conv = start > 0 && (cc.ck_pos > 0 ? start >= cc.ck_pos - 64 : fwd - start <= 512);
        if (cc.on && dirty && fwd >= cc.min_tokens && (pk.valid() || !same_conv)) {
            cc.park(r, key_tok, fwd, pk.id, live_img_spans, {}, pk.ssd_path);  // protect RAM/SSD donor from eviction
            dirty = false;
        }
        if (pk.valid()) {
            std::string cerr;
            if (cc.restore(r, pk, cerr)) {
                start = pk.start;
                from_ck = false;
                dirty = false;
            } else {
                fprintf(stderr, "[convcache] %s: reading the prompt instead\n", cerr.c_str());
                start = 0;
                from_ck = false;
            }
        } else if (from_ck) {
            cc.restore_checkpoint(r);
        }
        if (start == 0 || pk.valid()) {
            cc.reset_live(pk.valid() ? std::max(0, start - cc.rewind_limit()) : 0);
        }
        // G4 Vision setup AFTER `start` is chosen: encode ONLY pictures ending strictly after `start` (0 ms ViT when cached!),
        // while ALWAYS loading full 3D mRoPE `d_tab` & `pos.delta` so post-image text & decode positions remain 100% exact!
        if (has_images) {
            std::string ierr;
            const int need_enc = count_uncached_images(req_spans, start);
            bool released_for_vision = false;
            auto cleanup_vision_and_reclaim = [&]() {
                venc.progress_cb = nullptr;
                venc.unload();
                if (released_for_vision) {
                    r.vcache_reclaim_vram();
                    released_for_vision = false;
                }
            };
            if (need_enc > 0) {
                venc.cancel = &in.stop;
                // A12: Emit PP keepalive lines during CPU Vision encoding so Serve never times out a silent engine
                venc.progress_cb = [&](int /*layer_done*/, int /*total_layers*/, double /*elapsed_s*/) {
                    proto("PP %d %d %.0f 0.0", start, T0, (now_s() - t_req) * 1000.0);
                };
                if (!VisionEncoder::should_use_cpu(o.vision_mode) && r.vcache_nslots > 0) {
                    const int before_slots = r.vcache_nslots;
                    r.vcache_release_vram(1280ull << 20);  // reclaim ~1.25 GiB from tail vcache slabs only when Vision runs on GPU
                    released_for_vision = (r.vcache_nslots < before_slots);
                }
                if (!venc.load(eff_vision, ierr, o.vision_mode)) {
                    cleanup_vision_and_reclaim();
                    if (pk.valid() || from_ck) { fwd = 0; key_tok.clear(); live_img_spans.clear(); }
                    if (in.stop.load()) {
                        emit_done_line(0, T0, (now_s() - t_req) * 1000.0, 0.0, "cancel", start, 0);
                        continue;
                    }
                    proto("ERR image: %s", ierr.c_str());
                    continue;
                }
            }
            int encoded_pics = 0;
            if (!vctx.setup_for_resume(need_enc > 0 ? &venc : nullptr, r.st, q.ids, recs, start, r.Tc, active_vcfg.image_token, ierr, &encoded_pics)) {
                if (need_enc > 0) cleanup_vision_and_reclaim();
                if (pk.valid() || from_ck) { fwd = 0; key_tok.clear(); live_img_spans.clear(); }
                if (in.stop.load()) {
                    emit_done_line(0, T0, (now_s() - t_req) * 1000.0, 0.0, "cancel", start, 0);
                    continue;
                }
                proto("ERR image: %s", ierr.c_str());
                continue;
            }
            venc.progress_cb = nullptr;
            if (encoded_pics > 0) {
                fprintf(stderr, "[vision] %d/%zu picture(s) encoded (%d image rows, %zu cached) in %.2f s%s\n",
                        encoded_pics, recs.size(), vctx.n_rows, recs.size() - (size_t)encoded_pics, vctx.t_encode, venc.cpu_mode ? " (CPU)" : "");
                // Universal ALL-GPU Elastic Vision: unload Vision weights immediately after encoding and restore
                // vcache slabs unless all experts are VRAM-resident with >= ViT + 1 GiB spare VRAM (or UMA).
                size_t vf = 0, vt = 0;
                gpu_mem_avail(vf, vt);
                const bool warm_keep = !released_for_vision && !venc.cpu_mode &&
                                       (gpu_is_uma() || (!r.has_cold && vf >= venc.vi.sec1_len + (1ull << 30)));
                if (!warm_keep) {
                    cleanup_vision_and_reclaim();
                }
            } else {
                if (released_for_vision) {
                    r.vcache_reclaim_vram();
                    released_for_vision = false;
                }
                fprintf(stderr, "[vision] G4 reused all %zu picture(s) from KV prefix (RESUME %d, pos.delta=%d, 0 ms ViT)\n",
                        recs.size(), start, vctx.pos.delta);
            }
            r.vis = &vctx;
        }
        tok.assign(q.ids.begin(), q.ids.end());
        key_tok.assign(key_ids.begin(), key_ids.end());
        live_img_spans = prompt_img_spans;
        fwd = start;
        if (start > 0) proto("RESUME %d", start);
        std::mt19937_64 rng(q.s.seed ? q.s.seed : std::random_device{}());
        const double t0 = has_images ? t_req : now_s();  // the prompt time of a picture request includes the picture encoding
        int done = start;
        bool cancelled = false, failed = false;
        r.prefetch_engram(tok.data(), done, std::min(r.Tc, T0 - done));
        while (done < T0) {
            const int rem = T0 - done;
            const bool use_sc = r.can_superchunk_lm(rem);
            int T = use_sc ? r.pick_superchunk_T(rem) : std::min(r.Tc, rem);
            int last_T_mb = T;
            if (use_sc && T > r.Tc) {
                if (!r.forward_superchunk_lm(tok.data(), done, T, last_T_mb, err)) {
                    failed = true;
                    break;
                }
            } else {
                if (!r.forward_chunk(tok.data(), done, T, err)) {
                    failed = true;
                    break;
                }
            }
            done += T;
            if (done < T0 && !r.can_superchunk_lm(T0 - done)) r.prefetch_engram(tok.data(), done, std::min(r.Tc, T0 - done));
            const bool last = done == T0;
            if (done > start) dirty = true;
            if (last) {
                r.head(last_T_mb, last_T_mb - 1);
                if (use_spec) df.snap_h(0);
            }
            HCK(hipStreamSynchronize(r.st));
            r.pflush();
            const double ms = (now_s() - t0) * 1000.0;
            proto("PP %d %d %.0f %.1f", done, T0, ms, (done - start) / std::max(1e-9, ms / 1000.0));
            fwd = done;
            cc.note_written(fwd);
            if (last && cc.rewind_on) cc.checkpoint(r, T0);
            if (!last && in.stop.load()) {
                cancelled = true;
                break;
            }
        }
        if (failed) {
            proto("ERR forward: %s", err.c_str());
            return 1;
        }
        const double prompt_ms = (now_s() - t0) * 1000.0;
        int made = 0;
        const char* finish = "length";
        const double t1 = now_s();
        if (cancelled) {
            // F12: Cancel any pending Engram prefetch for the abandoned chunk and resync 2-token carry!
            r.cancel_engram_prefetch(fwd > 0 ? tok.data() : nullptr, fwd);
            // Plan 2 G2 / L2 / G4: preserve resident KV [0..fwd) (and key_tok) after Stop so the next turn resumes without re-reading completed chunks!
            if (reuse && q.cache_prompt && fwd > 0) {
                tok.resize((size_t)fwd);
                key_tok.resize((size_t)fwd);
                if (cc.rewind_on) cc.checkpoint(r, fwd);
                dirty = true;
            } else {
                fwd = 0;
                key_tok.clear();
                live_img_spans.clear();
                dirty = false;
            }
            emit_done_line(0, T0, prompt_ms, 0.0, "cancel", start, done - start);
            continue;
        }
        const int room = max_ctx - T0 - 1;
        const int limit = std::min(q.max_new, std::max(0, room));
        bool nonfinite = false;
        // the logits of the last prompt position are on the device now
        const bool greedy_fast = q.s.greedy() && !q.s.penalties();
        const int eff_eos = q.ignore_eos ? -1 : EOS;
        const int eff_eot = q.ignore_eos ? -1 : EOT;
        bool first = true;
        bool holding = q.hold_after > 0, held = false;
        const bool spec_path = use_spec && limit > 0;
        if (spec_path) {
            // DFly2 lossless greedy + exact probabilistic rejection sampling: tokens are emitted as they are accepted.
            // On picture turns (pos.delta != 0), keep linear verify (tree=false) so vis->fix_k / vis->fix_q apply exact 3D mRoPE pos.delta!
            const bool saved_tree = spec->cfg.tree;
            if (has_images) spec->cfg.tree = false;
            std::string fin, e2;
            int emitted = 0;
            fwd = spec->run(tok, limit, max_ctx, eff_eos, eff_eot, [&](int t) {
                proto("T %d", t);
                ++emitted;
                if (t == q.hold_end) holding = false;
                if (holding && emitted == q.hold_after && t != eff_eos && t != eff_eot && emitted < limit) {
                    held = true;
                    return false;
                }
                return !in.stop.load();
            }, fin, e2, made, &q.s, &rng);
            spec->cfg.tree = saved_tree;
            if (fin == "error") {
                proto("ERR spec: %s", e2.c_str());
                return 1;
            }
            finish = held ? "hold" : fin == "stop" ? "stop" : fin == "cancel" ? "cancel" : "length";
            spec->report(stderr, (now_s() - t1) * 1000.0);
        }
        while (!spec_path && made < limit) {
            int next = 0;
            if (greedy_fast) {
                const int32_t nx = r.argmax_logits(V);
                if (nx < 0) {
                    nonfinite = true;
                    break;
                }
                next = nx;
            } else {
                // A8: Exact GPU Top-K (K <= 64) sampling: 516 B D2H instead of 483 KB!
                const int K_samp = std::min(std::max(1, q.s.top_k), 64);
                int32_t pen_ids[256], pen_cnt[256];
                const int n_pen = build_penalty_table(q.s, tok, 256, pen_ids, pen_cnt);
                if (n_pen >= 0 && r.fetch_logits_topk_gpu(1, K_samp, r.logits, V, n_pen, pen_ids, pen_cnt, q.s.rep, q.s.freq, q.s.pres)) {
                    if (r.h_topk_nf[0] != 0) {
                        nonfinite = true;
                        break;
                    }
                    SparseDist dist;
                    compute_dist_from_topk(r.h_topk_ids, r.h_topk_vals, K_samp, q.s, dist);
                    next = sample_from_dist(dist, rng);
                } else {
                    HCK(hipStreamSynchronize(r.st));
                    HCK(hipMemcpy(hl.data(), r.logits, (size_t)V * 4, hipMemcpyDeviceToHost));
                    if (!finite_row(hl.data(), V)) {
                        nonfinite = true;
                        break;
                    }
                    next = sample_host(hl.data(), V, q.s, tok, rng);
                }
            }
            (void)first;
            first = false;
            tok.push_back(next);
            ++made;
            proto("T %d", next);
            if (next == eff_eos || next == eff_eot) {
                finish = "stop";
                break;
            }
            if (in.stop.load()) {
                finish = "cancel";
                break;
            }
            if (made >= limit) break;
            if (next == q.hold_end) holding = false;
            if (holding && made == q.hold_after) {
                finish = "hold";
                break;
            }
            int pos = (int)tok.size() - 1;
            if (!r.forward_chunk(tok.data(), pos, 1, err)) {
                failed = true;
                break;
            }
            fwd = pos + 1;
            r.head(1, 0);
            HCK(hipStreamSynchronize(r.st));
            r.pflush();
        }
        if (failed) {
            proto("ERR forward: %s", err.c_str());
            return 1;
        }
        if (nonfinite) finish = "nonfinite";
        // Sync key_tok with newly generated reply tokens and record exact reply tokens in G3 ledger!
        if (!nonfinite && (int)tok.size() > T0) {
            key_tok.insert(key_tok.end(), tok.begin() + T0, tok.end());
            if (g3_env_on && q.preserve_reply && vocab.ready() && made > 0) {
                std::vector<int32_t> prompt_key(key_tok.begin(), key_tok.begin() + T0);
                reply_ledger.record(prompt_key, tok.data() + T0, (size_t)(tok.size() - (size_t)T0), EOS, EOT, vocab);
            }
        }
        if (!reuse || !q.cache_prompt || nonfinite) {
            fwd = 0;
            key_tok.clear();
            live_img_spans.clear();
            dirty = false;
        }
        r.vis = nullptr;
        const double decode_ms = (now_s() - t1) * 1000.0;
        emit_hy4_dispatch_stats();
        fprintf(stderr, "%s\n", cc.stats_line().c_str());
        emit_done_line(made, T0, prompt_ms, decode_ms, finish, start, done - start);
    }
    if (!o.save_expert_profile_path.empty()) r.save_expert_profile(o.save_expert_profile_path);
    emit_hy4_dispatch_stats();
    if (cc.on && dirty && fwd >= cc.min_tokens) cc.park(r, key_tok, fwd, 0, live_img_spans);
    fprintf(stderr, "%s\n", cc.stats_line().c_str());
    HCK(hipDeviceSynchronize());
    return 0;
}

}  // namespace hy4
