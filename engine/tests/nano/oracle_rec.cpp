// nano-oracle-rec: step-1 recordings of the whole-model oracle (plan 4.2 and 4.8) for Mistral 5 Nano.
//
//   nano-oracle-rec --model GGUF --out DIR (--tokens FILE | --text TEXT) [--full-rows A-B] [--ctx N] [--floor-gib G]
//
// The reference runs as the plan fixes it: a CPU-only build (refused if any other backend registers), one position
// per decode, one thread, no extra buffer types, mapped load, 16-bit history, flash attention on, a small context.
// The per-node callback sees every graph node of every position and writes one line per node to DIR/nodes.tsv:
//   row  index  name  op  type  ne0,ne1,ne2,ne3  hash
// where hash is a 64-bit hash of the node's bytes (row-major, as the reference holds them; a non-contiguous view is
// hashed through its strides). Rows in --full-rows also get the nodes' bytes in DIR/full/ROW.bin with an index
// DIR/full/ROW.tsv (name, op, type, shape, hash, offset, bytes): each distinct content once per row (a node whose
// hash and size equal an earlier node's points at the earlier bytes), and nothing for the layout-only nodes VIEW,
// RESHAPE, TRANSPOSE and PERMUTE (their bytes are their source's, listed with offset -1). DIR/logits.tsv holds the hash of each position's logits and its top token.
// Two runs with the same input must write byte-identical nodes.tsv and logits.tsv (step 1's check).
//
// Run it inside a memory-limited scope (systemd-run --user --scope -p MemoryMax=...): mapped expert pages beyond the
// limit are dropped instead of filling RAM. A guard thread stops the run when MemAvailable minus this process's
// resident file pages falls below --floor-gib (memory nobody touches; default 8).
#include <llama.h>
#include <ggml.h>
#include <ggml-backend.h>
#include <ggml-cpu.h>

#include <atomic>
#include <chrono>
#include <cinttypes>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

namespace {

uint64_t mix(uint64_t h, uint64_t v) {
    h ^= v + 0x9e3779b97f4a7c15ull + (h << 6) + (h >> 2);
    h *= 0xbf58476d1ce4e5b9ull;
    return h ^ (h >> 31);
}

uint64_t hash_bytes(const uint8_t* p, size_t n, uint64_t h) {
    size_t i = 0;
    for (; i + 8 <= n; i += 8) { uint64_t v; std::memcpy(&v, p + i, 8); h = mix(h, v); }
    uint64_t t = 0;
    std::memcpy(&t, p + i, n - i);
    return mix(h, t ^ (uint64_t(n - i) << 56));
}

// the node's bytes in row-major order (one row of ne0 elements at a time, through the strides)
void gather(const ggml_tensor* t, std::vector<uint8_t>& out) {
    const size_t row = ggml_row_size(t->type, t->ne[0]);
    out.resize(row * size_t(t->ne[1]) * size_t(t->ne[2]) * size_t(t->ne[3]));
    const auto* base = static_cast<const uint8_t*>(t->data);
    size_t o = 0;
    if (ggml_blck_size(t->type) == 1 && t->nb[0] != ggml_type_size(t->type)) {     // a transposed view: element by element
        const size_t es = ggml_type_size(t->type);
        for (int64_t i3 = 0; i3 < t->ne[3]; ++i3)
            for (int64_t i2 = 0; i2 < t->ne[2]; ++i2)
                for (int64_t i1 = 0; i1 < t->ne[1]; ++i1)
                    for (int64_t i0 = 0; i0 < t->ne[0]; ++i0, o += es)
                        std::memcpy(out.data() + o, base + i0 * t->nb[0] + i1 * t->nb[1] + i2 * t->nb[2] + i3 * t->nb[3], es);
        return;
    }
    for (int64_t i3 = 0; i3 < t->ne[3]; ++i3)
        for (int64_t i2 = 0; i2 < t->ne[2]; ++i2)
            for (int64_t i1 = 0; i1 < t->ne[1]; ++i1, o += row)
                std::memcpy(out.data() + o, base + i1 * t->nb[1] + i2 * t->nb[2] + i3 * t->nb[3], row);
}

struct Rec {
    FILE* nodes = nullptr;
    int row = 0, index = 0, full_a = -1, full_b = -2;
    FILE* full_bin = nullptr;
    FILE* full_idx = nullptr;
    uint64_t full_off = 0;
    std::map<std::pair<uint64_t, size_t>, uint64_t> written;     // (hash, bytes) -> offset in this row's file
    std::string dir;
    std::vector<uint8_t> buf;
    bool bad_backend = false;

    static bool eval(ggml_tensor* t, bool ask, void* ud) {
        auto* r = static_cast<Rec*>(ud);
        if (ask) return true;
        if (t->buffer && !ggml_backend_buffer_is_host(t->buffer)) { r->bad_backend = true; return false; }
        r->gather_and_write(t);
        return true;
    }

    void gather_and_write(const ggml_tensor* t) {
        gather(t, buf);
        const uint64_t h = hash_bytes(buf.data(), buf.size(), 0x6e616e6f ^ uint64_t(t->type));
        std::fprintf(nodes, "%d\t%d\t%s\t%s\t%s\t%" PRId64 ",%" PRId64 ",%" PRId64 ",%" PRId64 "\t%016" PRIx64 "\n", row,
                     index++, t->name, ggml_op_desc(t), ggml_type_name(t->type), t->ne[0], t->ne[1], t->ne[2], t->ne[3], h);
        if (full_bin) {
            const bool layout = t->op == GGML_OP_VIEW || t->op == GGML_OP_RESHAPE || t->op == GGML_OP_TRANSPOSE ||
                                t->op == GGML_OP_PERMUTE;
            long long off = -1;
            if (!layout) {
                auto [it, fresh] = written.try_emplace({h, buf.size()}, full_off);
                if (fresh) {
                    std::fwrite(buf.data(), 1, buf.size(), full_bin);
                    full_off += buf.size();
                }
                off = (long long)it->second;
            }
            std::fprintf(full_idx, "%s\t%s\t%s\t%" PRId64 ",%" PRId64 ",%" PRId64 ",%" PRId64 "\t%016" PRIx64 "\t%lld\t%zu\n",
                         t->name, ggml_op_desc(t), ggml_type_name(t->type), t->ne[0], t->ne[1], t->ne[2], t->ne[3], h, off,
                         buf.size());
        }
    }

    void begin(int r) {
        row = r;
        index = 0;
        if (r >= full_a && r <= full_b) {
            const std::string stem = dir + "/full/" + std::to_string(r);
            full_bin = std::fopen((stem + ".bin").c_str(), "wb");
            full_idx = std::fopen((stem + ".tsv").c_str(), "w");
            full_off = 0;
            written.clear();
        }
    }

    void end() {
        if (full_bin) { std::fclose(full_bin); std::fclose(full_idx); full_bin = full_idx = nullptr; }
    }
};

long read_kib(const char* file, const char* key) {
    std::ifstream in(file);
    std::string line;
    while (std::getline(in, line))
        if (line.rfind(key, 0) == 0) return std::atol(line.c_str() + std::strlen(key));
    return -1;
}

}  // namespace

int main(int argc, char** argv) {
    std::string model_path, out_dir, tokens_file, text;
    int ctx = 4096;
    double floor_gib = 8.0;
    int full_a = -1, full_b = -2;
    for (int i = 1; i + 1 < argc; i += 2) {
        const std::string k = argv[i], v = argv[i + 1];
        if (k == "--model") model_path = v;
        else if (k == "--out") out_dir = v;
        else if (k == "--tokens") tokens_file = v;
        else if (k == "--text") text = v;
        else if (k == "--ctx") ctx = std::atoi(v.c_str());
        else if (k == "--floor-gib") floor_gib = std::atof(v.c_str());
        else if (k == "--full-rows") { if (std::sscanf(v.c_str(), "%d-%d", &full_a, &full_b) != 2) return 2; }
        else { std::fprintf(stderr, "unknown option %s\n", k.c_str()); return 2; }
    }
    if (model_path.empty() || out_dir.empty() || (tokens_file.empty() == text.empty())) {
        std::fprintf(stderr, "usage: nano-oracle-rec --model GGUF --out DIR (--tokens FILE | --text TEXT) [--full-rows A-B] "
                             "[--ctx N] [--floor-gib G]\n");
        return 2;
    }
    std::filesystem::create_directories(out_dir + "/full");

    std::atomic<bool> stop{false};
    std::atomic<long> low_mib{1L << 40};
    std::thread guard([&] {
        while (!stop) {
            const long avail = read_kib("/proc/meminfo", "MemAvailable:");
            const long file = read_kib("/proc/self/status", "RssFile:");
            const long untouched = (avail - file) / 1024;
            if (untouched < low_mib) low_mib = untouched;
            if (untouched < long(floor_gib * 1024)) {
                std::fprintf(stderr, "memory guard: %ld MiB untouched, below the %.1f GiB floor; stopping\n", untouched, floor_gib);
                std::_Exit(3);
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(250));
        }
    });

    llama_backend_init();
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        ggml_backend_dev_t d = ggml_backend_dev_get(i);
        if (ggml_backend_dev_type(d) != GGML_BACKEND_DEVICE_TYPE_CPU) {
            std::fprintf(stderr, "refused: backend %s is registered; the oracle is the CPU-only build\n", ggml_backend_dev_name(d));
            return 1;
        }
    }
    auto mp = llama_model_default_params();
    mp.load_mode = LLAMA_LOAD_MODE_MMAP;
    mp.use_extra_bufts = false;
    mp.n_gpu_layers = 0;
    llama_model* model = llama_model_load_from_file(model_path.c_str(), mp);
    if (!model) return 1;
    const llama_vocab* vocab = llama_model_get_vocab(model);

    std::vector<llama_token> toks;
    if (!tokens_file.empty()) {
        std::ifstream in(tokens_file);
        long t;
        while (in >> t) toks.push_back(llama_token(t));
    } else {
        toks.resize(text.size() + 2);
        const int n = llama_tokenize(vocab, text.c_str(), int(text.size()), toks.data(), int(toks.size()), true, false);
        if (n < 0) return 1;
        toks.resize(n);
    }
    if (toks.empty() || int(toks.size()) > ctx) { std::fprintf(stderr, "need 1..ctx tokens\n"); return 2; }

    Rec rec;
    rec.dir = out_dir;
    rec.full_a = full_a;
    rec.full_b = full_b;
    rec.nodes = std::fopen((out_dir + "/nodes.tsv").c_str(), "w");
    FILE* logits_f = std::fopen((out_dir + "/logits.tsv").c_str(), "w");
    FILE* tok_f = std::fopen((out_dir + "/tokens.txt").c_str(), "w");
    for (auto t : toks) std::fprintf(tok_f, "%d\n", t);
    std::fclose(tok_f);

    auto cp = llama_context_default_params();
    cp.cb_eval = Rec::eval;
    cp.cb_eval_user_data = &rec;
    cp.n_ctx = ctx;
    cp.n_batch = cp.n_ubatch = 1;
    cp.n_seq_max = 1;
    cp.n_threads = cp.n_threads_batch = 1;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    cp.type_k = cp.type_v = GGML_TYPE_F16;
    cp.no_perf = true;
    llama_context* lctx = llama_init_from_model(model, cp);
    if (!lctx) return 1;
    const int n_vocab = llama_vocab_n_tokens(vocab);

    const auto t0 = std::chrono::steady_clock::now();
    for (int p = 0; p < int(toks.size()); ++p) {
        llama_batch b = llama_batch_init(1, 0, 1);
        b.token[0] = toks[p]; b.pos[0] = p; b.n_seq_id[0] = 1; b.seq_id[0][0] = 0; b.logits[0] = 1;
        b.n_tokens = 1;
        rec.begin(p);
        const int rc = llama_decode(lctx, b);
        llama_batch_free(b);
        rec.end();
        if (rc || rec.bad_backend) { std::fprintf(stderr, "decode failed at row %d (%d)\n", p, rc); return 1; }
        const float* lg = llama_get_logits_ith(lctx, 0);
        int best = 0;
        for (int i = 1; i < n_vocab; ++i) if (lg[i] > lg[best]) best = i;
        std::fprintf(logits_f, "%d\t%016" PRIx64 "\t%d\n", p,
                     hash_bytes(reinterpret_cast<const uint8_t*>(lg), size_t(n_vocab) * 4, 0x6c6f67), best);
        std::fflush(logits_f);
        std::fflush(rec.nodes);
        std::fprintf(stderr, "row %d/%zu, %.0f s, untouched low %ld MiB\n", p + 1, toks.size(),
                     std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(), low_mib.load());
    }
    std::fclose(rec.nodes);
    std::fclose(logits_f);
    std::FILE* meta = std::fopen((out_dir + "/meta.txt").c_str(), "w");
    std::fprintf(meta, "system_info\t%s\nrows\t%zu\nctx\t%d\nthreads\t1\nubatch\t1\nflash_attn\ton\nkv\tf16\nextra_bufts\toff\n"
                       "load\tmmap\nuntouched_low_mib\t%ld\n", llama_print_system_info(), toks.size(), ctx, low_mib.load());
    std::fclose(meta);
    stop = true;
    guard.join();
    llama_free(lctx);
    llama_model_free(model);
    return 0;
}
