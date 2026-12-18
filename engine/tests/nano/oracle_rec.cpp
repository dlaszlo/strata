// nano-oracle-rec: step-1 recordings of the whole-model oracle (plan 4.2 and 4.8) for Mistral 5 Nano.
//
//   nano-oracle-rec --model GGUF --out DIR (--tokens FILE | --text TEXT | --text-file FILE) [--max-rows N]
//                   [--full-rows A-B[,C-D...]] [--span A-B] [--zstd] [--ctx N] [--floor-gib G]
//
// The reference runs as the plan fixes it: a CPU-only build (refused if any other backend registers), one position
// per decode, one thread, no extra buffer types, mapped load, 16-bit history, flash attention on, a small context.
// The per-node callback sees every graph node of every position and writes one line per node to DIR/nodes.tsv:
//   row  index  name  op  type  ne0,ne1,ne2,ne3  hash
// where hash is a 64-bit hash of the node's bytes (row-major, as the reference holds them; a non-contiguous view is
// hashed through its strides). Rows in --full-rows also get every node's logical bytes in DIR/full/ROW.bin with an
// index DIR/full/ROW.tsv, one line per node in graph order:
//   index name op type ne hash offset bytes nb0,nb1,nb2,nb3 op_params(16 x i32) srcs view
// Each distinct content is stored once per row (a node whose hash and size equal an earlier node's points at the
// earlier bytes, so a RESHAPE costs nothing). srcs lists every source as nINDEX (a node of this decode) or l:NAME (a
// leaf: weight, input, cache); view is SOURCE@OFFSET for a view (VIEW, RESHAPE, TRANSPOSE, PERMUTE, in-place ops),
// else "-". Strides, op parameters, sources and view offsets are what a replay needs to rebuild a layout node. DIR/logits.tsv holds the hash of each position's logits and its top token.
// Two runs with the same input must write byte-identical nodes.tsv and logits.tsv (step 1's check).
//
// Full rows also write an expert record for every MUL_MAT_ID node to DIR/experts.bin (format: expert_rec.hpp): the
// input, the picks and the oracle's plain output, which nano-expert-oracle replays through the reference's block-sum
// kernel. --zstd pipes each full row's bytes through the zstd program (ROW.bin.zst; the index offsets are those of
// the uncompressed stream). --span A-B decodes positions A..B as one batch (T1's multi-row span): its nodes are
// listed under row A, its logits under each row; every other position is one decode as before. A span needs
// n_ubatch = its length, so nodes.tsv of the rows before it is the check that this setting changes nothing there.
//
// Run it inside a memory-limited scope (systemd-run --user --scope -p MemoryMax=...): mapped expert pages beyond the
// limit are dropped instead of filling RAM. A guard thread watches MemAvailable minus this process's resident file
// pages (memory nobody touches): within 2 GiB of --floor-gib (default and least 8) it pages out this process's
// mappings of the model file (madvise MADV_PAGEOUT; the run goes on, slower), and any sample below the floor stops
// the run (exit 3), even one that a page-out would have recovered.
#include <llama.h>
#include <ggml.h>
#include <ggml-backend.h>
#include <ggml-cpu.h>

#include "expert_rec.hpp"

#include <atomic>
#include <chrono>
#include <cinttypes>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <iterator>
#include <fstream>
#include <map>
#include <unordered_map>
#include <sstream>
#include <string>
#include <thread>

#include <sys/mman.h>
#include <vector>

namespace {
using strata::nano::ExpertHeader;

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
    int row = 0, rows = 1, index = 0;
    std::vector<std::pair<int, int>> full_ranges;
    bool zstd = false;
    FILE* experts = nullptr;
    FILE* full_bin = nullptr;
    FILE* full_idx = nullptr;
    uint64_t full_off = 0;
    std::map<std::pair<uint64_t, size_t>, uint64_t> written;     // (hash, bytes) -> offset in this row's file
    std::string dir;
    std::vector<uint8_t> buf;
    bool bad_backend = false;
    std::unordered_map<const ggml_tensor*, int> seen;    // nodes of the current decode -> index
    int expert_records = 0;                              // in the current decode
    long expert_total = 0;
    uint64_t expert_off = 0;
    FILE* experts_idx = nullptr;

    static void put(FILE* f, const void* p, size_t n, const char* what) {
        if (n && std::fwrite(p, 1, n, f) != n) {
            std::fprintf(stderr, "writing %s failed\n", what);
            std::_Exit(1);
        }
    }

    std::string ref(const ggml_tensor* t) const {
        if (!t) return "-";
        auto it = seen.find(t);
        return it != seen.end() ? "n" + std::to_string(it->second) : std::string("l:") + t->name;
    }

    static bool eval(ggml_tensor* t, bool ask, void* ud) {
        auto* r = static_cast<Rec*>(ud);
        if (ask) return true;
        if (t->buffer && !ggml_backend_buffer_is_host(t->buffer)) { r->bad_backend = true; return false; }
        r->gather_and_write(t);
        return true;
    }

    bool is_full(int r) const {
        for (auto [a, b] : full_ranges) if (r >= a && r <= b) return true;
        return false;
    }

    void write_expert(const ggml_tensor* t) {
        ExpertHeader h{};
        std::snprintf(h.weight, sizeof h.weight, "%s", t->src[0]->name);
        h.row = row;
        h.rows = rows;
        for (int i = 0; i < 4; ++i) { h.in_ne[i] = t->src[1]->ne[i]; h.ids_ne[i] = t->src[2]->ne[i]; h.out_ne[i] = t->ne[i]; }
        put(experts, &h, sizeof h, "experts.bin");
        std::vector<uint8_t> b;
        gather(t->src[1], b);
        put(experts, b.data(), b.size(), "experts.bin");
        expert_off += sizeof h + b.size();
        gather(t->src[2], b);
        put(experts, b.data(), b.size(), "experts.bin");
        put(experts, buf.data(), buf.size(), "experts.bin");
        expert_off += b.size() + buf.size();
        ++expert_records;
    }

    void gather_and_write(const ggml_tensor* t) {
        const int my_index = index;
        gather(t, buf);
        const uint64_t h = hash_bytes(buf.data(), buf.size(), 0x6e616e6f ^ uint64_t(t->type));
        std::fprintf(nodes, "%d\t%d\t%s\t%s\t%s\t%" PRId64 ",%" PRId64 ",%" PRId64 ",%" PRId64 "\t%016" PRIx64 "\n", row,
                     index++, t->name, ggml_op_desc(t), ggml_type_name(t->type), t->ne[0], t->ne[1], t->ne[2], t->ne[3], h);
        if (full_bin && t->op == GGML_OP_MUL_MAT_ID) {
            if (t->src[1]->type != GGML_TYPE_F32 || t->src[2]->type != GGML_TYPE_I32 || t->type != GGML_TYPE_F32) {
                std::fprintf(stderr, "unexpected MUL_MAT_ID types at %s\n", t->name);
                std::_Exit(1);
            }
            write_expert(t);
        }
        if (full_bin) {
            auto [it, fresh] = written.try_emplace({h, buf.size()}, full_off);
            if (fresh) {
                put(full_bin, buf.data(), buf.size(), "a full row");
                full_off += buf.size();
            }
            std::string params, srcs;
            for (int i = 0; i < GGML_MAX_OP_PARAMS / 4; ++i) params += (i ? "," : "") + std::to_string(t->op_params[i]);
            for (int i = 0; i < GGML_MAX_SRC; ++i)
                if (t->src[i]) srcs += (srcs.empty() ? "" : ",") + ref(t->src[i]);
            const std::string view = t->view_src ? ref(t->view_src) + "@" + std::to_string(t->view_offs) : "-";
            if (std::fprintf(full_idx, "%d\t%s\t%s\t%s\t%" PRId64 ",%" PRId64 ",%" PRId64 ",%" PRId64 "\t%016" PRIx64
                             "\t%" PRIu64 "\t%zu\t%zu,%zu,%zu,%zu\t%s\t%s\t%s\n",
                             my_index, t->name, ggml_op_desc(t), ggml_type_name(t->type), t->ne[0], t->ne[1], t->ne[2], t->ne[3],
                             h, it->second, buf.size(), t->nb[0], t->nb[1], t->nb[2], t->nb[3], params.c_str(),
                             srcs.empty() ? "-" : srcs.c_str(), view.c_str()) < 0) {
                std::fprintf(stderr, "writing a full-row index failed\n");
                std::_Exit(1);
            }
        }
        seen[t] = my_index;
    }

    void begin(int r, int n) {
        row = r;
        rows = n;
        index = 0;
        seen.clear();
        expert_records = 0;
        if (is_full(r)) {
            const std::string stem = dir + "/full/" + std::to_string(r);
            full_bin = zstd ? popen(("zstd -q -T1 -3 -f -o '" + stem + ".bin.zst'").c_str(), "w")
                            : std::fopen((stem + ".bin").c_str(), "wb");
            if (!full_bin) { std::fprintf(stderr, "cannot write %s\n", stem.c_str()); std::_Exit(1); }
            full_idx = std::fopen((stem + ".tsv").c_str(), "w");
            full_off = 0;
            written.clear();
        }
    }

    void end() {
        if (full_bin) {
            if (zstd ? pclose(full_bin) != 0 : std::fclose(full_bin) != 0) {
                std::fprintf(stderr, "writing the full row %d failed\n", row);
                std::_Exit(1);
            }
            if (std::fclose(full_idx) != 0) { std::fprintf(stderr, "writing the full-row index %d failed\n", row); std::_Exit(1); }
            full_bin = full_idx = nullptr;
            // every decode of this model has 28 routed blocks, each with an up and a down product
            if (expert_records != 56) {
                std::fprintf(stderr, "row %d: %d expert products recorded, 56 expected\n", row, expert_records);
                std::_Exit(1);
            }
            expert_total += expert_records;
            if (std::fflush(experts) != 0 ||
                std::fprintf(experts_idx, "%d\t%d\t%d\t%" PRIu64 "\n", row, rows, expert_records, expert_off) < 0 ||
                std::fflush(experts_idx) != 0) {
                std::fprintf(stderr, "writing the expert records failed\n");
                std::_Exit(1);
            }
        }
    }
};

// Pages out every mapping of `path` in this process (clean file pages are dropped; the run reads them again).
void shed_mappings(const std::string& path) {
    std::ifstream maps("/proc/self/maps");
    std::string line;
    while (std::getline(maps, line)) {
        if (line.size() < path.size() || line.compare(line.size() - path.size(), path.size(), path) != 0) continue;
        unsigned long a = 0, b = 0;
        if (std::sscanf(line.c_str(), "%lx-%lx", &a, &b) == 2) madvise(reinterpret_cast<void*>(a), b - a, MADV_PAGEOUT);
    }
}

long read_kib(const char* file, const char* key) {
    std::ifstream in(file);
    std::string line;
    while (std::getline(in, line))
        if (line.rfind(key, 0) == 0) return std::atol(line.c_str() + std::strlen(key));
    return -1;
}

}  // namespace

int main(int argc, char** argv) {
    std::string model_path, out_dir, tokens_file, text, text_file;
    std::vector<std::pair<int, int>> full_ranges;
    int span_a = -1, span_b = -2, max_rows = 0;
    bool zstd = false;
    int ctx = 4096;
    double floor_gib = 8.0;
    for (int i = 1; i < argc; i += 2) {
        if (!std::strcmp(argv[i], "--zstd")) { zstd = true; --i; continue; }
        if (i + 1 >= argc) { std::fprintf(stderr, "option %s needs a value\n", argv[i]); return 2; }
        const std::string k = argv[i], v = argv[i + 1];
        if (k == "--model") model_path = v;
        else if (k == "--out") out_dir = v;
        else if (k == "--tokens") tokens_file = v;
        else if (k == "--text") text = v;
        else if (k == "--ctx") ctx = std::atoi(v.c_str());
        else if (k == "--floor-gib") floor_gib = std::atof(v.c_str());
        else if (k == "--text-file") text_file = v;
        else if (k == "--max-rows") max_rows = std::atoi(v.c_str());
        else if (k == "--span") { if (std::sscanf(v.c_str(), "%d-%d", &span_a, &span_b) != 2 || span_b < span_a) return 2; }
        else if (k == "--full-rows") {
            std::stringstream ss(v);
            std::string part;
            while (std::getline(ss, part, ',')) {
                int a, b;
                if (std::sscanf(part.c_str(), "%d-%d", &a, &b) == 2) full_ranges.push_back({a, b});
                else if (std::sscanf(part.c_str(), "%d", &a) == 1) full_ranges.push_back({a, a});
                else return 2;
            }
        }
        else { std::fprintf(stderr, "unknown option %s\n", k.c_str()); return 2; }
    }
    if (!text_file.empty()) {
        std::ifstream in(text_file, std::ios::binary);
        text.assign(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
        if (text.empty()) { std::fprintf(stderr, "empty text file\n"); return 2; }
    }
    if (model_path.empty() || out_dir.empty() || (tokens_file.empty() == text.empty())) {
        std::fprintf(stderr, "usage: nano-oracle-rec --model GGUF --out DIR (--tokens FILE | --text TEXT | --text-file FILE) "
                             "[--max-rows N] [--full-rows A-B,...] [--span A-B] [--zstd] [--ctx N] [--floor-gib G]\n");
        return 2;
    }
    if (zstd && out_dir.find('\'') != std::string::npos) { std::fprintf(stderr, "--zstd: no quote in DIR\n"); return 2; }
    if (!(floor_gib >= 8.0)) { std::fprintf(stderr, "--floor-gib below the owner's 8 GiB is refused\n"); return 2; }
    for (auto [a, b] : full_ranges)       // a full row inside a span would never be written: refuse it
        for (int r = a; r <= b; ++r)
            if (span_a >= 0 && r > span_a && r <= span_b) {
                std::fprintf(stderr, "full row %d lies inside the span %d-%d; name the span's first row\n", r, span_a, span_b);
                return 2;
            }
    std::filesystem::create_directories(out_dir + "/full");

    std::atomic<bool> stop{false};
    std::atomic<long> low_mib{1L << 40};
    std::atomic<long> sheds{0}, breaches{0};
    const std::string model_abs = std::filesystem::canonical(model_path).string();
    auto untouched_mib = [] {
        const long avail = read_kib("/proc/meminfo", "MemAvailable:"), file = read_kib("/proc/self/status", "RssFile:");
        if (avail < 0 || file < 0) {          // a missing sample is not a pass
            std::fprintf(stderr, "memory guard: no MemAvailable or RssFile sample; stopping\n");
            std::_Exit(3);
        }
        return (avail - file) / 1024;
    };
    // A sample below the floor stops the run at once, even if paging out would recover it: the floor is the owner's
    // and is never crossed. Paging out starts 2 GiB above it, so that a recording can go on under pressure.
    struct Joiner {
        std::atomic<bool>& stop;
        std::thread t;
        ~Joiner() { stop = true; if (t.joinable()) t.join(); }
    };
    Joiner guard{stop, std::thread([&] {
        while (!stop) {
            long untouched = untouched_mib();
            if (untouched < low_mib) low_mib = untouched;           // the low point before any page-out
            if (untouched < long(floor_gib * 1024)) {
                ++breaches;
                std::fprintf(stderr, "memory guard: %ld MiB untouched, below the %.1f GiB floor; stopping\n", untouched, floor_gib);
                std::_Exit(3);
            }
            if (untouched < long(floor_gib * 1024) + 2048) {
                shed_mappings(model_abs);
                ++sheds;
                untouched = untouched_mib();
                if (untouched < low_mib) low_mib = untouched;
            }
            if (untouched < long(floor_gib * 1024)) {
                std::fprintf(stderr, "memory guard: %ld MiB untouched, below the %.1f GiB floor; stopping\n", untouched, floor_gib);
                std::_Exit(3);
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(250));
        }
    })};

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
    if (max_rows > 0 && int(toks.size()) > max_rows) toks.resize(max_rows);
    if (toks.empty() || int(toks.size()) > ctx) { std::fprintf(stderr, "need 1..ctx tokens\n"); return 2; }
    if (span_a >= 0 && span_b >= int(toks.size())) { std::fprintf(stderr, "the span ends after the last row\n"); return 2; }

    Rec rec;
    rec.dir = out_dir;
    rec.full_ranges = full_ranges;
    rec.zstd = zstd;
    std::filesystem::remove(out_dir + "/meta.txt");     // the completion marker of an earlier run in this folder
    rec.experts = std::fopen((out_dir + "/experts.bin").c_str(), "wb");
    rec.experts_idx = std::fopen((out_dir + "/experts.tsv").c_str(), "w");
    rec.nodes = std::fopen((out_dir + "/nodes.tsv").c_str(), "w");
    FILE* logits_f = std::fopen((out_dir + "/logits.tsv").c_str(), "w");
    FILE* tok_f = std::fopen((out_dir + "/tokens.txt").c_str(), "w");
    if (!rec.experts || !rec.experts_idx || !rec.nodes || !logits_f || !tok_f) { std::fprintf(stderr, "cannot write in %s\n", out_dir.c_str()); return 1; }
    for (auto t : toks) std::fprintf(tok_f, "%d\n", t);
    if (std::fclose(tok_f) != 0) return 1;

    auto cp = llama_context_default_params();
    cp.cb_eval = Rec::eval;
    cp.cb_eval_user_data = &rec;
    cp.n_ctx = ctx;
    cp.n_batch = cp.n_ubatch = span_a >= 0 ? span_b - span_a + 1 : 1;
    cp.n_seq_max = 1;
    cp.n_threads = cp.n_threads_batch = 1;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    cp.type_k = cp.type_v = GGML_TYPE_F16;
    cp.no_perf = true;
    llama_context* lctx = llama_init_from_model(model, cp);
    if (!lctx) return 1;
    const int n_vocab = llama_vocab_n_tokens(vocab);

    const auto t0 = std::chrono::steady_clock::now();
    for (int p = 0; p < int(toks.size());) {
        const int n = p == span_a ? span_b - span_a + 1 : 1;
        llama_batch b = llama_batch_init(n, 0, 1);
        for (int j = 0; j < n; ++j) {
            b.token[j] = toks[p + j]; b.pos[j] = p + j; b.n_seq_id[j] = 1; b.seq_id[j][0] = 0; b.logits[j] = 1;
        }
        b.n_tokens = n;
        rec.begin(p, n);
        const int rc = llama_decode(lctx, b);
        llama_batch_free(b);
        rec.end();
        if (rc || rec.bad_backend) { std::fprintf(stderr, "decode failed at row %d (%d)\n", p, rc); return 1; }
        for (int j = 0; j < n; ++j) {
            const float* lg = llama_get_logits_ith(lctx, j);
            int best = 0;
            for (int i = 1; i < n_vocab; ++i) if (lg[i] > lg[best]) best = i;
            std::fprintf(logits_f, "%d\t%016" PRIx64 "\t%d\n", p + j,
                         hash_bytes(reinterpret_cast<const uint8_t*>(lg), size_t(n_vocab) * 4, 0x6c6f67), best);
        }
        p += n;
        if (std::ferror(logits_f) || std::ferror(rec.nodes) || std::fflush(logits_f) != 0 || std::fflush(rec.nodes) != 0) {
            std::fprintf(stderr, "writing nodes.tsv or logits.tsv failed\n");
            return 1;
        }
        std::fprintf(stderr, "row %d/%zu, %.0f s, untouched low %ld MiB, page-outs %ld\n", p, toks.size(),
                     std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(), low_mib.load(), sheds.load());
    }
    if (std::fclose(rec.nodes) != 0 || std::fclose(logits_f) != 0 || std::fclose(rec.experts) != 0 ||
        std::fclose(rec.experts_idx) != 0) {
        std::fprintf(stderr, "closing the recording files failed\n");
        return 1;
    }
    // provenance: the recorder's commit (NAME.commit next to the binary, written by the build), the model, the tokens
    std::string commit = "unknown";
    {
        std::ifstream c(std::filesystem::read_symlink("/proc/self/exe").string() + ".commit");
        if (c) std::getline(c, commit);
    }
    const uint64_t tok_hash = hash_bytes(reinterpret_cast<const uint8_t*>(toks.data()), toks.size() * sizeof(llama_token), 0x746f6b);
    // arguments without locations or prompt text: paths become their file names, a --text becomes its hash
    std::string args;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        const std::string prev = i > 1 ? argv[i - 1] : "";
        if (prev == "--text") a = "hash:" + std::to_string(hash_bytes(reinterpret_cast<const uint8_t*>(a.data()), a.size(), 0));
        else if (prev == "--model" || prev == "--out" || prev == "--tokens" || prev == "--text-file")
            a = std::filesystem::path(a).filename().string();
        args += (i > 1 ? " " : "") + a;
    }
    // provenance sidecar: every loaded shared library of the reference (name, size, 64-bit hash of its bytes) and the
    // hash of the file's first 32 MiB (the GGUF metadata and tensor table, then the start of the weights)
    std::string libs;
    {
        std::ifstream maps("/proc/self/maps");
        std::string line;
        std::map<std::string, bool> seen_lib;
        while (std::getline(maps, line)) {
            const auto slash = line.find('/');
            if (slash == std::string::npos) continue;
            const std::string path = line.substr(slash);
            const std::string name = std::filesystem::path(path).filename().string();
            if (name.find("ggml") == std::string::npos && name.find("llama") == std::string::npos) continue;
            if (seen_lib.count(path)) continue;
            seen_lib[path] = true;
            std::ifstream f(path, std::ios::binary);
            std::string bytes((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
            char h[17];
            std::snprintf(h, sizeof h, "%016" PRIx64, hash_bytes(reinterpret_cast<const uint8_t*>(bytes.data()), bytes.size(), 0));
            libs += "lib\t" + name + "\t" + std::to_string(bytes.size()) + "\t" + h + "\n";
        }
    }
    uint64_t header_hash = 0;
    {
        std::ifstream f(model_abs, std::ios::binary);
        std::vector<char> head(32u << 20);
        f.read(head.data(), std::streamsize(head.size()));
        header_hash = hash_bytes(reinterpret_cast<const uint8_t*>(head.data()), size_t(f.gcount()), 0);
    }
    const std::string tmp = out_dir + "/meta.txt.tmp";
    std::FILE* meta = std::fopen(tmp.c_str(), "w");
    if (!meta) return 1;
    std::fprintf(meta, "system_info\t%s\nrows\t%zu\nctx\t%d\nthreads\t1\nubatch\t%u\nflash_attn\ton\nkv\tf16\nextra_bufts\toff\n"
                       "load\tmmap\nspan\t%d-%d\nuntouched_low_mib\t%ld\nfloor_gib\t%.1f\nfloor_breaches\t%ld\npage_outs\t%ld\n"
                       "expert_records\t%ld\nexpert_bytes\t%" PRIu64 "\nrecorder_commit\t%s\nmodel_file\t%s\nmodel_bytes\t%ju\n"
                       "tokens_hash\t%016" PRIx64 "\nmodel_header_hash\t%016" PRIx64 "\nargs\t%s\n%scomplete\t1\n",
                 llama_print_system_info(), toks.size(), ctx, cp.n_ubatch, span_a, span_b, low_mib.load(), floor_gib,
                 breaches.load(), sheds.load(), rec.expert_total, rec.expert_off, commit.c_str(),
                 std::filesystem::path(model_abs).filename().c_str(), uintmax_t(std::filesystem::file_size(model_abs)), tok_hash,
                 header_hash, args.c_str(), libs.c_str());
    if (std::fclose(meta) != 0) return 1;
    std::filesystem::rename(tmp, out_dir + "/meta.txt");
    stop = true;
    guard.t.join();
    llama_free(lctx);
    llama_model_free(model);
    return 0;
}
