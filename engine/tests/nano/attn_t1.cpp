// nano-attn-t1: T1 of the attention mixer (plan 4.8): every operator of the eight attention blocks replayed from the
// oracle's recorded full rows and compared bitwise, on the host forms and on the card kernels.
//
//   nano-attn-t1 --model FILE --rows DIR (--host | --card D[,D...] | both) [--only A-B[,C-D...]] [--blocks B[,B...]]
//                [--model-lock-fd FD] [--lock-fd FD]
//
// DIR is a recording of nano-oracle-rec (meta.txt, full/ROW.tsv, full/ROW.bin.zst). The rows are meta.txt's
// manifest (full_rows, or the recorder's --full-rows argument for an older recording); every listed row must be
// there. A run over the whole manifest and all eight blocks prints FULL, any narrower run SUBSET. For each row and
// each attention block, the block's input x (attn_norm, F32) and the history before the
// position (the recorded caches) are taken from the row, and these graph nodes are compared:
//   index key: the BF16 product, NORM, MUL k_norm.weight, ADD k_norm.bias, the F16 history row (SET_ROWS);
//   query, key, value products; the key and value history rows;
//   when the history exceeds 2,048 rows: index query NORM, MUL, ADD and the attn_q_b product; indexer.proj before the
//   scale (F32 product of the F32 input) and after SCALE; the indexer scores; TOP_K (element for element on the
//   host, as a set on the card); TOP_K_MASK;
//   FLASH_ATTN_EXT (kqv_out) and the output projection attn_output.
// The card arm checks what the card keeps (history rows, index key, index query, head weights, scores, selection,
// attention output, projection). Every recorded node is checked against its recorded hash and size before use.
// Exit 0 only when every comparison passed and at least one was made.
//
// Locks: ${XDG_RUNTIME_DIR:-/run/user/UID}/nano-model.lock first (the model file is mapped), then, with --card, the
// GPU lock ${XDG_RUNTIME_DIR:-/run/user/UID}/gpu.lock; both opened in a creating mode and held until the card
// memory is freed (or passed in held by a runner, as nano-load takes them). The owner's 8 GiB floor (MemAvailable
// minus the model's resident mapped pages) is checked under the locks with the run's budget, after every row and at
// the end.
#include "attn_common.hpp"
#include "memory.hpp"
#include "model.hpp"

#include <zstd.h>

#include <algorithm>
#include <cinttypes>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

using namespace strata::nano;
using namespace strata::nano::attn;
using namespace strata::nano::attn::test;

namespace {

constexpr int kAttnBlocks[] = {3, 7, 12, 17, 22, 27, 32, 36};
int failures = 0, checks = 0;
void check(bool ok) {
    ++checks;
    if (!ok) ++failures;
}
void check(bool ok, const std::string& what) {
    if (!ok) std::fprintf(stderr, "FAIL %s\n", what.c_str());
    check(ok);
}

// --- the recording --------------------------------------------------------------------------------------------

// nano-oracle-rec's hash of a node's bytes
uint64_t mix(uint64_t h, uint64_t v) {
    h ^= v + 0x9e3779b97f4a7c15ull + (h << 6) + (h >> 2);
    h *= 0xbf58476d1ce4e5b9ull;
    return h ^ (h >> 31);
}
uint64_t hash_bytes(const uint8_t* p, size_t n, uint64_t h) {
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        uint64_t v;
        std::memcpy(&v, p + i, 8);
        h = mix(h, v);
    }
    uint64_t t = 0;
    std::memcpy(&t, p + i, n - i);
    return mix(h, t ^ (uint64_t(n - i) << 56));
}

struct Node {
    int index = 0;
    std::string name, op, type;
    int64_t ne[4] = {};
    uint64_t hash = 0, offset = 0, bytes = 0;
    int32_t params[16] = {};
    std::vector<std::string> srcs;
    bool has_src(const std::string& s) const { return std::find(srcs.begin(), srcs.end(), s) != srcs.end(); }
    int64_t count() const { return ne[0] * ne[1] * ne[2] * ne[3]; }
};

std::vector<std::string> split(const std::string& s, char c) {
    std::vector<std::string> out;
    std::string cur;
    std::istringstream in(s);
    while (std::getline(in, cur, c)) out.push_back(cur);
    return out;
}

std::vector<Node> read_index(const std::string& path) {
    std::ifstream f(path);
    if (!f) throw std::runtime_error("cannot open " + path);
    std::vector<Node> nodes;
    std::string line;
    while (std::getline(f, line)) {
        const auto c = split(line, '\t');
        if (c.size() != 12) throw std::runtime_error(path + ": a line without 12 fields");
        Node n;
        n.index = std::stoi(c[0]);
        n.name = c[1];
        n.op = c[2];
        n.type = c[3];
        const auto ne = split(c[4], ',');
        const auto pr = split(c[9], ',');
        if (ne.size() != 4 || pr.size() != 16) throw std::runtime_error(path + ": malformed ne or op_params");
        for (int i = 0; i < 4; ++i) n.ne[i] = std::stoll(ne[i]);
        for (int i = 0; i < 16; ++i) n.params[i] = int32_t(std::stol(pr[i]));
        n.hash = std::stoull(c[5], nullptr, 16);
        n.offset = std::stoull(c[6]);
        n.bytes = std::stoull(c[7]);
        if (c[10] != "-") n.srcs = split(c[10], ',');
        if (n.index != int(nodes.size())) throw std::runtime_error(path + ": node indices out of sequence");
        nodes.push_back(std::move(n));
    }
    if (nodes.empty()) throw std::runtime_error(path + ": empty");
    return nodes;
}

size_t type_size(const std::string& t) {
    if (t == "f32" || t == "i32") return 4;
    if (t == "f16" || t == "bf16") return 2;
    throw std::runtime_error("unexpected node type " + t);
}
uint64_t type_id(const std::string& t) {
    if (t == "f32") return 0;
    if (t == "f16") return 1;
    if (t == "i32") return 26;
    if (t == "bf16") return 30;
    throw std::runtime_error("unexpected node type " + t);
}

// Streams ROW.bin.zst once and keeps the bytes of the requested nodes; checks every node's size and hash.
class RowData {
public:
    void want(const Node* n) {
        if (n) wanted_.emplace(n->index, n);
    }
    void load(const std::string& zst) {
        for (auto& [i, n] : wanted_) {
            if (n->bytes != uint64_t(n->count()) * type_size(n->type))
                throw std::runtime_error("node " + std::to_string(i) + ": recorded size does not match its shape");
            data_[i].resize(n->bytes);
        }
        std::FILE* f = std::fopen(zst.c_str(), "rb");
        if (!f) throw std::runtime_error("cannot open " + zst);
        std::unique_ptr<ZSTD_DCtx, size_t (*)(ZSTD_DCtx*)> dc(ZSTD_createDCtx(), ZSTD_freeDCtx);
        std::vector<uint8_t> in(ZSTD_DStreamInSize()), out(ZSTD_DStreamOutSize());
        uint64_t pos = 0, end = 0;
        for (auto& [i, n] : wanted_) end = std::max(end, n->offset + n->bytes);
        size_t got;
        bool done = false;
        while (!done && (got = std::fread(in.data(), 1, in.size(), f)) > 0) {
            ZSTD_inBuffer ib{in.data(), got, 0};
            while (ib.pos < ib.size) {
                ZSTD_outBuffer ob{out.data(), out.size(), 0};
                const size_t r = ZSTD_decompressStream(dc.get(), &ob, &ib);
                if (ZSTD_isError(r)) {
                    std::fclose(f);
                    throw std::runtime_error(zst + ": " + ZSTD_getErrorName(r));
                }
                const uint64_t lo = pos, hi = pos + ob.pos;
                for (auto& [i, n] : wanted_) {
                    const uint64_t a = std::max(lo, n->offset), b = std::min(hi, n->offset + n->bytes);
                    if (a < b) std::memcpy(data_[i].data() + (a - n->offset), out.data() + (a - lo), b - a);
                }
                pos = hi;
                if (pos >= end) done = true;
            }
        }
        std::fclose(f);
        if (pos < end) throw std::runtime_error(zst + ": ends before the requested nodes");
        for (auto& [i, n] : wanted_) {
            const uint64_t h = hash_bytes(data_[i].data(), data_[i].size(), 0x6e616e6f ^ type_id(n->type));
            if (h != n->hash) throw std::runtime_error(zst + ": node " + std::to_string(i) + " fails its hash");
        }
    }
    template <class T>
    const T* get(const Node* n) const {
        if (type_size(n->type) != sizeof(T)) throw std::runtime_error("node " + n->name + ": element size mismatch");
        return reinterpret_cast<const T*>(data_.at(n->index).data());
    }

private:
    std::map<int, const Node*> wanted_;
    std::map<int, std::vector<uint8_t>> data_;
};

// --- one attention block in one row ---------------------------------------------------------------------------

struct BlockNodes {
    const Node *x = nullptr, *ikraw = nullptr, *ikN = nullptr, *ikM = nullptr, *ikA = nullptr;
    const Node *q = nullptr, *k = nullptr, *v = nullptr, *cache_ik = nullptr, *cache_k = nullptr, *cache_v = nullptr;
    const Node *iqN = nullptr, *iqM = nullptr, *iqA = nullptr, *iq = nullptr, *proj = nullptr, *scale = nullptr;
    const Node *scores = nullptr, *topk = nullptr, *mask = nullptr, *fa = nullptr, *out = nullptr;
    bool indexer = false;
    int n_kv = 0;
};

const Node* find(const std::vector<Node>& ns, int from, const std::string& op, const std::string& name,
                 const std::string& src, bool required = true) {
    for (size_t i = size_t(from); i < ns.size(); ++i) {
        const Node& n = ns[i];
        if (n.op != op) continue;
        if (!name.empty() && n.name != name) continue;
        if (!src.empty() && !n.has_src(src)) continue;
        return &n;
    }
    if (required) throw std::runtime_error("no node " + op + " " + name + " " + src);
    return nullptr;
}
std::string nref(const Node* n) { return "n" + std::to_string(n->index); }

BlockNodes locate(const std::vector<Node>& ns, int b) {
    const std::string B = std::to_string(b), w = "l:blk." + B + ".";
    BlockNodes r;
    r.x = find(ns, 0, "MUL", "attn_norm-" + B, "");
    const int s = r.x->index;
    r.ikraw = find(ns, s, "MUL_MAT", "", w + "indexer.attn_k.weight");
    r.ikN = find(ns, s, "NORM", "", nref(r.ikraw));
    r.ikM = find(ns, s, "MUL", "", nref(r.ikN));
    r.ikA = find(ns, s, "ADD", "", nref(r.ikM));
    check(r.ikM->has_src(w + "indexer.k_norm.weight") && r.ikA->has_src(w + "indexer.k_norm.bias"), "k_norm wiring");
    r.q = find(ns, s, "MUL_MAT", "", w + "attn_q.weight");
    r.k = find(ns, s, "MUL_MAT", "", w + "attn_k.weight");
    r.v = find(ns, s, "MUL_MAT", "", w + "attn_v.weight");
    r.cache_ik = find(ns, s, "SET_ROWS", "cache_idx_k_l" + B + " (view)", "");
    r.cache_k = find(ns, s, "SET_ROWS", "cache_k_l" + B + " (view)", "");
    r.cache_v = find(ns, s, "SET_ROWS", "cache_v_l" + B + " (view)", "");
    r.fa = find(ns, r.cache_v->index, "FLASH_ATTN_EXT", "", "");
    r.out = find(ns, r.fa->index, "MUL_MAT", "", w + "attn_output.weight");
    r.proj = find(ns, s, "MUL_MAT", "", w + "indexer.proj.weight", false);
    r.indexer = r.proj && r.proj->index < r.fa->index;
    if (r.indexer) {
        r.iqN = find(ns, s, "NORM", "", nref(r.x));
        r.iqM = find(ns, s, "MUL", "", nref(r.iqN));
        r.iqA = find(ns, s, "ADD", "", nref(r.iqM));
        check(r.iqM->has_src(w + "indexer.q_norm.weight") && r.iqA->has_src(w + "indexer.q_norm.bias"), "q_norm wiring");
        r.iq = find(ns, s, "MUL_MAT", "", w + "indexer.attn_q_b.weight");
        check(r.iq->has_src(nref(r.iqA)), "attn_q_b reads the normalised query");
        check(r.proj->has_src(nref(r.x)), "indexer.proj reads the F32 input x");
        r.scale = find(ns, s, "SCALE", "", nref(r.proj));
        r.scores = find(ns, s, "LIGHTNING_INDEXER", "indexer_score-" + B, "");
        r.topk = find(ns, s, "TOP_K", "indexer_top_k-" + B, "");
        r.mask = find(ns, r.topk->index, "TOP_K_MASK", "", "");
        check(r.fa->has_src(nref(r.mask)), "flash attention reads the top-k mask");
    }
    r.n_kv = int(ns[std::stoi(r.fa->srcs.at(1).substr(1))].ne[1]);
    return r;
}

std::vector<float> host_ln(const float* x, int n, float eps) {
    std::vector<float> y(n);
    layer_norm(x, n, eps, y.data());
    return y;
}

HostWeights block_weights(const Model& m, int b) {
    const Block& blk = m.blocks()[b];
    if (blk.mixer != Mixer::Attention) throw std::runtime_error("block " + std::to_string(b) + " is not attention");
    auto u16 = [&](const Tensor* t) {
        if (t->type != kBF16) throw std::runtime_error(t->name + ": not BF16");
        std::vector<uint16_t> v(t->bytes / 2);
        std::memcpy(v.data(), m.data(*t), t->bytes);
        return v;
    };
    auto f32 = [&](const Tensor* t) {
        if (t->type != kF32) throw std::runtime_error(t->name + ": not F32");
        std::vector<float> v(t->bytes / 4);
        std::memcpy(v.data(), m.data(*t), t->bytes);
        return v;
    };
    HostWeights w;
    w.wq = u16(blk.attn_q);
    w.wk = u16(blk.attn_k);
    w.wv = u16(blk.attn_v);
    w.wik = u16(blk.idx_attn_k);
    w.wiqb = u16(blk.idx_attn_q_b);
    w.wo = u16(blk.attn_output);
    w.wproj = f32(blk.idx_proj);
    w.iqn_w = f32(blk.idx_q_norm);
    w.iqn_b = f32(blk.idx_q_norm_b);
    w.ikn_w = f32(blk.idx_k_norm);
    w.ikn_b = f32(blk.idx_k_norm_b);
    const size_t want[] = {size_t(kQRows) * kWidth, size_t(kHead) * kWidth, size_t(kHead) * kWidth,
                           size_t(kIdxHead) * kWidth, size_t(kIdxQRows) * kWidth, size_t(kWidth) * kQRows};
    const size_t got[] = {w.wq.size(), w.wk.size(), w.wv.size(), w.wik.size(), w.wiqb.size(), w.wo.size()};
    for (int i = 0; i < 6; ++i)
        if (want[i] != got[i]) throw std::runtime_error("block " + std::to_string(b) + ": unexpected weight shape");
    if (w.wproj.size() != size_t(kIdxHeads) * kWidth || w.iqn_w.size() != size_t(kWidth) ||
        w.ikn_w.size() != size_t(kIdxHead))
        throw std::runtime_error("block " + std::to_string(b) + ": unexpected indexer weight shape");
    w.proj_scale = 1.0f / std::sqrt(512.0f);
    w.iq_eps = 1e-6f;
    w.ik_eps = 1e-6f;
    return w;
}

float param_f(const Node* n) {
    float f;
    std::memcpy(&f, &n->params[0], 4);
    return f;
}

std::vector<std::pair<int, int>> ranges(const char* s) {
    std::vector<std::pair<int, int>> out;
    for (const auto& part : split(s, ',')) {
        const auto d = part.find('-');
        const int a = std::stoi(part.substr(0, d)), b = d == std::string::npos ? a : std::stoi(part.substr(d + 1));
        if (b < a) throw std::runtime_error(std::string("empty or reversed range in ") + s);
        out.emplace_back(a, b);
    }
    if (out.empty()) throw std::runtime_error("empty list");
    return out;
}

}  // namespace

int main(int argc, char** argv) {
    std::string model_path, rows_dir;
    const char *only = nullptr, *cards = nullptr, *blocks_arg = nullptr, *model_lock_fd = nullptr, *lock_fd = nullptr;
    bool host = false;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&]() -> const char* {
            if (i + 1 >= argc) throw std::runtime_error(a + " needs a value");
            return argv[++i];
        };
        try {
            if (a == "--model") model_path = next();
            else if (a == "--rows") rows_dir = next();
            else if (a == "--only") only = next();
            else if (a == "--card") cards = next();
            else if (a == "--blocks") blocks_arg = next();
            else if (a == "--host") host = true;
            else if (a == "--model-lock-fd") model_lock_fd = next();
            else if (a == "--lock-fd") lock_fd = next();
            else throw std::runtime_error("unknown argument " + a);
        } catch (const std::exception& e) {
            std::fprintf(stderr, "%s\n", e.what());
            return 2;
        }
    }
    if (model_path.empty() || rows_dir.empty() || (!host && !cards)) {
        std::fprintf(stderr,
                     "usage: nano-attn-t1 --model FILE --rows DIR [--host] [--card D[,D...]] (at least one of them) "
                     "[--only A-B,...] [--blocks B,...] [--model-lock-fd FD] [--lock-fd FD]\n");
        return 2;
    }
    try {
        namespace fs = std::filesystem;
        // the recording: complete, single-threaded, one position per step, flash attention, F16 caches, this model
        std::map<std::string, std::string> meta;
        {
            std::ifstream f(rows_dir + "/meta.txt");
            if (!f) throw std::runtime_error("no meta.txt in " + rows_dir);
            std::string line;
            while (std::getline(f, line)) {
                const auto t = line.find('\t');
                if (t != std::string::npos && !meta.count(line.substr(0, t))) meta[line.substr(0, t)] = line.substr(t + 1);
            }
        }
        const std::pair<const char*, const char*> need[] = {
            {"complete", "1"}, {"threads", "1"}, {"ubatch", "1"}, {"flash_attn", "on"}, {"kv", "f16"}};
        for (auto [k, v] : need)
            if (meta[k] != v) throw std::runtime_error(std::string("recording: ") + k + " is not " + v);
        if (meta["model_file"] != fs::path(model_path).filename().string() ||
            meta["model_bytes"] != std::to_string(fs::file_size(model_path)))
            throw std::runtime_error("the model file is not the recording's (name or size)");

        // The manifest: meta.txt's full_rows (one-row positions; a span "batch:A-B" is not a one-position replay and
        // is left out), or for a recording made before that line, the recorder's --full-rows argument. Every listed
        // row must have its index and bytes; a run over the whole manifest is the full T1, any --only a subset.
        std::string list = meta["full_rows"];
        if (list.empty()) {
            const std::string args = meta["args"], key = "--full-rows ";
            const auto at = args.find(key);
            if (at == std::string::npos) throw std::runtime_error("recording: no full_rows and no --full-rows");
            list = args.substr(at + key.size(), args.find(' ', at + key.size()) - at - key.size());
        }
        std::vector<int> manifest;
        for (const auto& part : split(list, ',')) {
            if (part.rfind("batch:", 0) == 0) continue;
            for (auto [a, b] : ranges(part.c_str()))
                for (int r = a; r <= b; ++r) manifest.push_back(r);
        }
        std::sort(manifest.begin(), manifest.end());
        if (manifest.empty() || std::adjacent_find(manifest.begin(), manifest.end()) != manifest.end())
            throw std::runtime_error("recording: empty or repeated full rows");
        for (int r : manifest)
            for (const char* ext : {".tsv", ".bin.zst"})
                if (!fs::exists(rows_dir + "/full/" + std::to_string(r) + ext))
                    throw std::runtime_error("row " + std::to_string(r) + " is in the manifest but has no " + ext);
        std::vector<int> rows = manifest;
        if (only) {
            rows.clear();
            for (auto [a, b] : ranges(only))
                for (int r = a; r <= b; ++r) {
                    if (!std::binary_search(manifest.begin(), manifest.end(), r))
                        throw std::runtime_error("row " + std::to_string(r) + " is not a full row of the recording");
                    rows.push_back(r);
                }
            std::sort(rows.begin(), rows.end());
            if (std::adjacent_find(rows.begin(), rows.end()) != rows.end())
                throw std::runtime_error("--only names a row twice");
        }
        const bool whole = rows == manifest;
        std::vector<int> blocks(std::begin(kAttnBlocks), std::end(kAttnBlocks));
        if (blocks_arg) {
            blocks.clear();
            for (auto [a, b] : ranges(blocks_arg))
                for (int x = a; x <= b; ++x) {
                    if (std::find(std::begin(kAttnBlocks), std::end(kAttnBlocks), x) == std::end(kAttnBlocks))
                        throw std::runtime_error("block " + std::to_string(x) + " is not an attention block");
                    if (std::find(blocks.begin(), blocks.end(), x) != blocks.end())
                        throw std::runtime_error("--blocks names block " + std::to_string(x) + " twice");
                    blocks.push_back(x);
                }
            std::sort(blocks.begin(), blocks.end());
        }
        std::vector<int> devices;
        if (cards)
            for (auto [a, b] : ranges(cards))
                for (int d = a; d <= b; ++d) {
                    if (std::find(devices.begin(), devices.end(), d) != devices.end())
                        throw std::runtime_error("--card names a device twice");
                    devices.push_back(d);
                }
        const int capacity = *std::max_element(rows.begin(), rows.end()) + 1;

        RuntimeLock model_lock("nano-model.lock", model_lock_fd);
        std::unique_ptr<RuntimeLock> gpu_lock;
        if (!devices.empty()) gpu_lock = std::make_unique<RuntimeLock>("gpu.lock", lock_fd);
        Model model(model_path);
        // The owner's floor, checked under the locks: memory this run does not touch (MemAvailable minus the model's
        // resident mapped pages, which count as used) stays at least 8 GiB, also after the next allocations. The
        // budget: the touched weight pages and the host copies (twice the block weights), the cards' host-side
        // staging, the row's node bytes and histories (512 MiB).
        uint64_t weight_bytes = 0;
        for (int b : blocks) {
            const Block& blk = model.blocks()[b];
            for (const Tensor* t : {blk.attn_q, blk.attn_k, blk.attn_v, blk.attn_output, blk.idx_attn_k,
                                    blk.idx_attn_q_b, blk.idx_proj, blk.idx_q_norm, blk.idx_q_norm_b, blk.idx_k_norm,
                                    blk.idx_k_norm_b})
                weight_bytes += t->bytes;
        }
        auto untouched = [&]() {
            uint64_t mapped = 0;
            for (const Tensor& t : model.tensors()) mapped += resident_bytes(model.data(t), t.bytes);
            const uint64_t avail = read_meminfo().available;
            return avail > mapped ? avail - mapped : 0;
        };
        const uint64_t budget = 2 * weight_bytes + 512 * kMiB;
        uint64_t low = untouched();
        if (low < kGiB * 8 + budget)
            throw std::runtime_error("the 8 GiB floor: " + std::to_string(low >> 20) + " MiB untouched, the run needs " +
                                     std::to_string(budget >> 20) + " MiB more");
        std::map<int, HostWeights> weights;
        for (int b : blocks) weights.emplace(b, block_weights(model, b));
        // cards: one per device and block (weights stay; histories are reloaded per row)
        std::vector<std::vector<std::unique_ptr<Card>>> card(devices.size());
        for (size_t d = 0; d < devices.size(); ++d)
            for (int b : blocks) card[d].push_back(std::make_unique<Card>(devices[d], weights.at(b), capacity, 1));

        int replayed_rows = 0;
        for (int row : rows) {
            const std::string stem = rows_dir + "/full/" + std::to_string(row);
            const auto nodes = read_index(stem + ".tsv");
            std::vector<BlockNodes> bn;
            RowData data;
            for (int b : blocks) {
                bn.push_back(locate(nodes, b));
                const BlockNodes& n = bn.back();
                for (const Node* p : {n.x, n.ikraw, n.ikN, n.ikM, n.ikA, n.q, n.k, n.v, n.cache_ik, n.cache_k, n.cache_v,
                                      n.iqN, n.iqM, n.iqA, n.iq, n.proj, n.scale, n.scores, n.topk, n.mask, n.fa, n.out})
                    if (p && (p != n.proj || n.indexer)) data.want(p);
            }
            data.load(stem + ".bin.zst");
            const int pos = row, visible = pos + 1;
            for (size_t bi = 0; bi < blocks.size(); ++bi) {
                const int b = blocks[bi];
                const BlockNodes& n = bn[bi];
                const HostWeights& w = weights.at(b);
                const std::string where = "row " + std::to_string(row) + " block " + std::to_string(b);
                // the recorded structure, before any byte is used: a mismatch stops the run
                auto need = [&](bool ok, const char* what) {
                    if (!ok) throw std::runtime_error(where + ": " + what);
                    check(true);
                };
                auto shape = [&](const Node* p, const char* type, int64_t n0, int64_t n1, bool at_least = false) {
                    return p->type == type && p->ne[0] == n0 && (at_least ? p->ne[1] >= n1 : p->ne[1] == n1) &&
                           p->ne[2] == 1 && p->ne[3] == 1;
                };
                need(n.n_kv == padded_len(visible), "history length is not the padded length");
                need(n.indexer == (visible > kTopK), "indexer present other than exactly above 2,048 rows");
                need(shape(n.x, "f32", kWidth, 1), "input x shape");
                need(shape(n.ikraw, "f32", kIdxHead, 1) && shape(n.ikN, "f32", kIdxHead, 1) &&
                         shape(n.ikM, "f32", kIdxHead, 1) && shape(n.ikA, "f32", kIdxHead, 1), "index key shapes");
                need(shape(n.q, "f32", kQRows, 1) && shape(n.k, "f32", kHead, 1) && shape(n.v, "f32", kHead, 1),
                     "query, key, value shapes");
                need(shape(n.cache_k, "f16", kHead, capacity, true) && shape(n.cache_v, "f16", kHead, capacity, true) &&
                         shape(n.cache_ik, "f16", kIdxHead, capacity, true),
                     "K, V and index-key cache shapes (rows at least the history capacity)");
                need(shape(n.fa, "f32", kHead, kHeads) && shape(n.out, "f32", kWidth, 1), "attention output shapes");
                if (n.indexer)
                    need(shape(n.iqN, "f32", kWidth, 1) && shape(n.iqM, "f32", kWidth, 1) && shape(n.iqA, "f32", kWidth, 1) &&
                             shape(n.iq, "f32", kIdxQRows, 1) && shape(n.proj, "f32", kIdxHeads, 1) &&
                             shape(n.scale, "f32", kIdxHeads, 1) && shape(n.scores, "f32", n.n_kv, 1) &&
                             shape(n.topk, "i32", kTopK, 1) && shape(n.mask, "f16", n.n_kv, 1),
                         "indexer shapes");
                check(uint32_t(n.ikN->params[0]) == 0x358637BDu, where + ": index key eps 1e-6");
                if (n.indexer) {
                    check(uint32_t(n.iqN->params[0]) == 0x358637BDu, where + ": index query eps 1e-6");
                    check(param_f(n.scale) == w.proj_scale, where + ": head weight scale 1/sqrt(512)");
                }
                const float* x = data.get<float>(n.x);
                // the history before the position, from the recorded caches (they hold the row at pos as well)
                HostHistory hh(capacity);
                std::memcpy(hh.k.data(), data.get<uint16_t>(n.cache_k), size_t(pos) * kHead * 2);
                std::memcpy(hh.v.data(), data.get<uint16_t>(n.cache_v), size_t(pos) * kHead * 2);
                std::memcpy(hh.ik.data(), data.get<uint16_t>(n.cache_ik), size_t(pos) * kIdxHead * 2);
                const uint16_t* rec_k = data.get<uint16_t>(n.cache_k) + size_t(pos) * kHead;
                const uint16_t* rec_v = data.get<uint16_t>(n.cache_v) + size_t(pos) * kHead;
                const uint16_t* rec_ik = data.get<uint16_t>(n.cache_ik) + size_t(pos) * kIdxHead;
                std::vector<int32_t> rec_set;
                if (n.indexer) {
                    const int32_t* t = data.get<int32_t>(n.topk);
                    rec_set.assign(t, t + kTopK);
                    std::sort(rec_set.begin(), rec_set.end());
                }
                if (host) {
                    const std::string hw = where + " host";
                    HostHistory h2 = hh;
                    const HostStep e = host_forward(w, h2, x, pos);
                    check(same("index key product", e.ikraw.data(), data.get<float>(n.ikraw), kIdxHead, hw));
                    const auto ln = host_ln(e.ikraw.data(), kIdxHead, w.ik_eps);
                    check(same("index key NORM", ln.data(), data.get<float>(n.ikN), kIdxHead, hw));
                    std::vector<float> mul(kIdxHead);
                    for (int i = 0; i < kIdxHead; ++i) mul[i] = ln[i] * w.ikn_w[i];
                    check(same("index key MUL", mul.data(), data.get<float>(n.ikM), kIdxHead, hw));
                    check(same("index key ADD", e.ikn.data(), data.get<float>(n.ikA), kIdxHead, hw));
                    check(same("q", e.q.data(), data.get<float>(n.q), kQRows, hw));
                    check(same("k", e.k.data(), data.get<float>(n.k), kHead, hw));
                    check(same("v", e.v.data(), data.get<float>(n.v), kHead, hw));
                    check(same("k history row", h2.k.data() + size_t(pos) * kHead, rec_k, kHead, hw));
                    check(same("v history row", h2.v.data() + size_t(pos) * kHead, rec_v, kHead, hw));
                    check(same("index key history row", h2.ik.data() + size_t(pos) * kIdxHead, rec_ik, kIdxHead, hw));
                    if (n.indexer) {
                        const auto qn = host_ln(x, kWidth, w.iq_eps);
                        check(same("index query NORM", qn.data(), data.get<float>(n.iqN), kWidth, hw));
                        std::vector<float> qm(kWidth);
                        for (int i = 0; i < kWidth; ++i) qm[i] = qn[i] * w.iqn_w[i];
                        check(same("index query MUL", qm.data(), data.get<float>(n.iqM), kWidth, hw));
                        check(same("index query ADD", e.iqn.data(), data.get<float>(n.iqA), kWidth, hw));
                        check(same("index query attn_q_b", e.iq.data(), data.get<float>(n.iq), kIdxQRows, hw));
                        check(same("indexer.proj before SCALE", e.hw_raw.data(), data.get<float>(n.proj), kIdxHeads, hw));
                        check(same("indexer.proj SCALE", e.hw.data(), data.get<float>(n.scale), kIdxHeads, hw));
                        check(same("indexer scores", e.scores.data(), data.get<float>(n.scores), size_t(n.n_kv), hw));
                        check(same("TOP_K", e.topk.data(), data.get<int32_t>(n.topk), kTopK, hw));
                        const auto m = topk_mask_f16(e.allow);
                        check(same("TOP_K_MASK", m.data(), data.get<uint16_t>(n.mask), size_t(n.n_kv), hw));
                    }
                    check(same("FLASH_ATTN_EXT", e.att.data(), data.get<float>(n.fa), kQRows, hw));
                    check(same("attn_output", e.y.data(), data.get<float>(n.out), kWidth, hw));
                }
                for (size_t d = 0; d < devices.size(); ++d) {
                    Card& c = *card[d][bi];
                    const std::string cw = where + " card " + std::to_string(devices[d]);
                    c.set_history(hh, pos);
                    c.run(x, pos, 1, Options{});
                    const auto& s = c.s;
                    check(same("index key ADD", dev_read(s.ikn, kIdxHead).data(), data.get<float>(n.ikA), kIdxHead, cw));
                    check(same("index key product", dev_read(s.ikraw, kIdxHead).data(), data.get<float>(n.ikraw), kIdxHead, cw));
                    check(same("q", dev_read(s.q, kQRows).data(), data.get<float>(n.q), kQRows, cw));
                    check(same("k history row", dev_read(c.h.k + size_t(pos) * kHead, kHead).data(), rec_k, kHead, cw));
                    check(same("v history row", dev_read(c.h.v + size_t(pos) * kHead, kHead).data(), rec_v, kHead, cw));
                    check(same("index key history row", dev_read(c.h.ik + size_t(pos) * kIdxHead, kIdxHead).data(),
                               rec_ik, kIdxHead, cw));
                    if (n.indexer) {
                        check(same("index query attn_q_b", dev_read(s.iq, kIdxQRows).data(), data.get<float>(n.iq), kIdxQRows, cw));
                        check(same("indexer.proj before SCALE", dev_read(s.hw_raw, kIdxHeads).data(),
                                   data.get<float>(n.proj), kIdxHeads, cw));
                        check(same("indexer.proj SCALE", dev_read(s.hw, kIdxHeads).data(), data.get<float>(n.scale),
                                   kIdxHeads, cw));
                        check(same("indexer scores", dev_read(s.scores, size_t(n.n_kv)).data(),
                                   data.get<float>(n.scores), size_t(n.n_kv), cw));
                        auto sel = dev_read(s.sel, kTopK);
                        check(std::is_sorted(sel.begin(), sel.end()), cw + ": selection in history order");
                        check(same("TOP_K set", sel.data(), rec_set.data(), kTopK, cw));
                        const auto info = dev_read(s.info, 4);
                        if (info[2]) {
                            ++replayed_rows;
                            std::printf("%s: tied cut (%d scores at the cut), replayed\n", cw.c_str(), info[3]);
                        }
                    }
                    check(same("FLASH_ATTN_EXT", dev_read(s.att, kQRows).data(), data.get<float>(n.fa), kQRows, cw));
                    check(same("attn_output", dev_read(c.y, kWidth).data(), data.get<float>(n.out), kWidth, cw));
                }
            }
            low = std::min(low, untouched());
            if (low < 8 * kGiB) throw std::runtime_error("the 8 GiB floor was breached during the run");
            std::printf("row %d: %d checks so far, %d failures\n", row, checks, failures);
            std::fflush(stdout);
        }
        low = std::min(low, untouched());
        check(low >= 8 * kGiB, "the 8 GiB floor after the run");
        card.clear();
        const bool all_blocks = std::equal(blocks.begin(), blocks.end(), std::begin(kAttnBlocks), std::end(kAttnBlocks));
        std::printf("nano-attn-t1: %s (%zu of %zu manifest rows, %zu of 8 blocks), host %s, cards %zu; "
                    "lowest untouched memory %.1f GiB; card replays at tied cuts: %d\n",
                    whole && all_blocks ? "FULL" : "SUBSET", rows.size(), manifest.size(), blocks.size(),
                    host ? "yes" : "no", devices.size(), double(low) / double(kGiB), replayed_rows);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
    std::printf("nano-attn-t1: %d checks, %d failures\n", checks, failures);  // the first line says FULL or SUBSET
    return failures || checks == 0 ? 1 : 0;
}
