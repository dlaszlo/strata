// nano-router-t1: T1 of the router and of the combination of the ten expert results, against the whole-model rows
// of a nano-oracle-rec recording (DIR/full/ROW.tsv and ROW.bin.zst, recorded with --zstd).
//
//   nano-router-t1 --model GGUF --recording DIR [--card DEVICE] [--rows A-B] [--model-lock-fd FD] [--lock-fd FD]
//   nano-router-t1 --self-test      (the zstd reader at buffer edges; no model, no lock)
//
// For every routed block of every full row the recording lists (meta.txt "--full-rows"; --rows narrows them and
// makes the run LIMITED), from the oracle's own router input (the source of ffn_gate_inp's product):
//   logits (node ffn_gate_inp x input), probs (ffn_moe_probs), scores (ffn_moe_probs_biased), picks (ffn_moe_topk),
//   weights (ffn_moe_weights_scaled): router::route on the host; with --card also k_router on that card, its tie
//   flags against select::router_tie, the host fallback (router::replay_ties) for flagged rows;
//   The router input is checked to be the F32 product with ffn_pre_exp_norm that ffn_latent_down also reads (the
//   original F32 vector, before the latent projection's BF16 rounding).
//   combined output (ffn_moe_out): router::combine, and with --card k_combine, of the oracle's own expert results
//   (ffn_moe_down) with Strata's picks and weights.
// Every compared node's bytes are first checked against the hash the recording lists for it; each row must have 28
// routed blocks with the exact shapes of a one-position decode. Locks (run_guard.hpp): nano-model.lock before the
// model is opened, gpu.lock before card memory with --card, both held to the end; the 8 GiB floor is checked
// before each row. The zstd streams are read with libzstd (no shell).
#include "experts.hpp"
#include "model.hpp"
#include "router.hpp"
#include "run_guard.hpp"
#include "select.hpp"
#if defined(NANO_CARD)
#include "experts_card.hpp"
#endif

#include <zstd.h>

#include <algorithm>
#include <cinttypes>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <memory>
#include <set>
#include <sstream>
#include <string>
#include <vector>

using namespace strata::nano;

namespace {

// the recorder's node hash (oracle_rec.cpp), seeded with 0x6e616e6f ^ the ggml type (F32 0, I32 26)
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

struct Node {
    int index = -1;
    std::string name, op, type;
    int64_t ne[4] = {};
    uint64_t hash = 0, offset = 0, bytes = 0;
    std::vector<std::string> srcs;
};

std::vector<std::string> split(const std::string& s, char c) {
    std::vector<std::string> out;
    std::string cur;
    std::istringstream in(s);
    while (std::getline(in, cur, c)) out.push_back(cur);
    return out;
}

std::vector<Node> read_index(const std::string& path) {
    std::ifstream in(path);
    if (!in) throw std::runtime_error("no " + path);
    std::vector<Node> nodes;
    std::string line;
    while (std::getline(in, line)) {
        const auto f = split(line, '\t');
        if (f.size() != 12) throw std::runtime_error(path + ": a line without 12 fields");
        Node n;
        n.index = std::stoi(f[0]);
        if (n.index != int(nodes.size())) throw std::runtime_error(path + ": nodes out of order");
        n.name = f[1];
        n.op = f[2];
        n.type = f[3];
        const auto ne = split(f[4], ',');
        if (ne.size() != 4) throw std::runtime_error(path + ": bad shape");
        for (int i = 0; i < 4; ++i) n.ne[i] = std::stoll(ne[size_t(i)]);
        n.hash = std::stoull(f[5], nullptr, 16);
        n.offset = std::stoull(f[6]);
        n.bytes = std::stoull(f[7]);
        if (f[10] != "-") n.srcs = split(f[10], ',');
        nodes.push_back(std::move(n));
    }
    return nodes;
}

// The bytes of the wanted ranges of one zstd stream (offsets of the uncompressed stream).
class Ranges {
public:
    void want(uint64_t off, uint64_t n) {
        auto& v = parts_[off];
        if (v.size() < n) v.resize(size_t(n));
    }
    const std::vector<uint8_t>& at(uint64_t off) const { return parts_.at(off); }
    void read(const std::string& path) {
        FILE* f = std::fopen(path.c_str(), "rb");
        if (!f) throw std::runtime_error("cannot open " + path);
        read(f, path, ZSTD_DStreamOutSize());
    }
    // Decodes the stream f (closed here); out_size is the output buffer's size (a parameter for the self-test).
    void read(FILE* f, const std::string& path, size_t out_size) {
        std::unique_ptr<ZSTD_DCtx, size_t (*)(ZSTD_DCtx*)> d(ZSTD_createDCtx(), ZSTD_freeDCtx);
        std::vector<uint8_t> in(ZSTD_DStreamInSize()), out(out_size);
        uint64_t pos = 0;
        size_t last = 0, got;
        while ((got = std::fread(in.data(), 1, in.size(), f)) > 0) {
            ZSTD_inBuffer ib{in.data(), got, 0};
            ZSTD_outBuffer ob{out.data(), out.size(), 0};
            do {   // until the input is used and the decoder holds nothing more (a full output buffer may hide more)
                ob.pos = 0;
                last = ZSTD_decompressStream(d.get(), &ob, &ib);
                if (ZSTD_isError(last)) { std::fclose(f); throw std::runtime_error(path + ": " + ZSTD_getErrorName(last)); }
                copy(pos, out.data(), ob.pos);
                pos += ob.pos;
            } while (ib.pos < ib.size || (last != 0 && ob.pos == ob.size));   // a full buffer may hide more, unless the frame ended
        }
        const bool err = std::ferror(f) != 0;
        std::fclose(f);
        if (err || last != 0) throw std::runtime_error(path + ": truncated or unreadable zstd stream");   // 0: a frame ended
        for (const auto& [off, v] : parts_)
            if (off + v.size() > pos) throw std::runtime_error(path + ": ends before offset " + std::to_string(off + v.size()));
        size_ = pos;
    }
    uint64_t size() const { return size_; }

private:
    void copy(uint64_t pos, const uint8_t* p, size_t n) {
        for (auto& [off, v] : parts_) {
            const uint64_t a = std::max(off, pos), b = std::min(off + v.size(), pos + n);
            if (a < b) std::memcpy(v.data() + (a - off), p + (a - pos), size_t(b - a));
        }
    }
    std::map<uint64_t, std::vector<uint8_t>> parts_;
    uint64_t size_ = 0;
};

std::vector<int> parse_rows(const std::string& spec) {
    std::vector<int> rows;
    for (const auto& part : split(spec, ',')) {
        const auto ab = split(part, '-');
        if (ab.empty() || ab.size() > 2) throw std::runtime_error("bad row list " + spec);
        const int a = std::stoi(ab[0]), b = ab.size() == 2 ? std::stoi(ab[1]) : a;
        if (a < 0 || b < a) throw std::runtime_error("bad row list " + spec);
        for (int r = a; r <= b; ++r) rows.push_back(r);
    }
    if (std::set<int>(rows.begin(), rows.end()).size() != rows.size()) throw std::runtime_error("a row listed twice in " + spec);
    return rows;
}

// The reader on streams whose length ends exactly at, just before and just after the output buffer's edge, and on a
// truncated stream (which must fail).
int self_test() {
    int bad = 0;
    const size_t buf = 4096;
    for (size_t n : {buf, 2 * buf, 3 * buf, buf - 1, buf + 1, size_t(1), 5 * buf + 7}) {
        std::vector<uint8_t> raw(n);
        for (size_t i = 0; i < n; ++i) raw[i] = uint8_t((i * 2654435761u) >> 13);
        std::vector<uint8_t> z(ZSTD_compressBound(n));
        const size_t zn = ZSTD_compress(z.data(), z.size(), raw.data(), n, 3);
        if (ZSTD_isError(zn)) { std::printf("compress failed\n"); return 1; }
        for (int cut = 0; cut < 2; ++cut) {
            Ranges r;
            r.want(0, n);
            FILE* f = fmemopen(z.data(), cut ? zn - 1 : zn, "rb");
            bool ok = true;
            try { r.read(f, "self-test", buf); } catch (const std::exception&) { ok = false; }
            const bool want = !cut;
            const bool equal = ok && r.size() == n && std::memcmp(r.at(0).data(), raw.data(), n) == 0;
            if (ok != want || (want && !equal)) {
                ++bad;
                std::printf("FAIL: %zu bytes%s: %s\n", n, cut ? " (truncated)" : "", ok ? "accepted" : "refused");
            }
        }
    }
    std::printf("nano-router-t1 self-test: %s\n", bad ? "FAIL" : "PASS");
    return bad ? 1 : 0;
}

struct Counts {
    long compared = 0, differ = 0;
    void add(bool equal) { ++compared; differ += !equal; }
};

}  // namespace

int main(int argc, char** argv) {
    std::string model_path, dir, only;
    int card_dev = -1;
    const char *model_lock_fd = nullptr, *gpu_lock_fd = nullptr;
    if (argc == 2 && !std::strcmp(argv[1], "--self-test")) return self_test();
    for (int i = 1; i + 1 < argc; i += 2) {
        const std::string k = argv[i], v = argv[i + 1];
        if (k == "--model") model_path = v;
        else if (k == "--recording") dir = v;
        else if (k == "--card") card_dev = std::atoi(v.c_str());
        else if (k == "--rows") only = v;
        else if (k == "--model-lock-fd") model_lock_fd = argv[i + 1];
        else if (k == "--lock-fd") gpu_lock_fd = argv[i + 1];
        else { std::fprintf(stderr, "unknown option %s\n", k.c_str()); return 2; }
    }
    if (model_path.empty() || dir.empty() || (argc % 2) != 1) {
        std::fprintf(stderr, "usage: nano-router-t1 --model GGUF --recording DIR [--card DEVICE] [--rows A-B] [--model-lock-fd FD] [--lock-fd FD]\n");
        return 2;
    }
#if !defined(NANO_CARD)
    if (card_dev >= 0) { std::fprintf(stderr, "nano-router-t1: built without CUDA\n"); return 2; }
    (void) gpu_lock_fd;
#endif
    try {
        // the recording: complete, this model, the full rows it lists
        std::map<std::string, std::string> meta;
        {
            std::ifstream in(dir + "/meta.txt");
            std::string line;
            while (std::getline(in, line)) {
                const auto tab = line.find('\t');
                if (tab != std::string::npos) meta[line.substr(0, tab)] = line.substr(tab + 1);
            }
        }
        if (meta["complete"] != "1") throw std::runtime_error(dir + "/meta.txt does not mark the recording complete");
        if (meta["model_file"] != std::filesystem::path(model_path).filename().string() ||
            meta["model_bytes"] != std::to_string(std::filesystem::file_size(model_path)))
            throw std::runtime_error("the recording was made with another model file (" + meta["model_file"] + ")");
        const auto args = split(meta["args"], ' ');
        std::string listed;
        for (size_t i = 0; i + 1 < args.size(); ++i)
            if (args[i] == "--full-rows") listed = args[i + 1];
        if (listed.empty() || meta["args"].find("--zstd") == std::string::npos)
            throw std::runtime_error("the recording has no zstd full rows");
        const std::vector<int> all = parse_rows(listed);
        std::vector<int> rows = all;
        if (!only.empty()) {
            rows = parse_rows(only);
            const std::set<int> have(all.begin(), all.end());
            for (int r : rows)
                if (!have.count(r)) throw std::runtime_error("row " + std::to_string(r) + " is not a full row of the recording");
        }
        const bool limited = std::set<int>(rows.begin(), rows.end()) != std::set<int>(all.begin(), all.end());

        testing::RuntimeLock model_lock("nano-model.lock", model_lock_fd);   // before the model is mapped
        testing::require_floor(nullptr, 1ull << 30, "before the run");
        Model model(model_path);
#if defined(NANO_CARD)
        std::unique_ptr<testing::RuntimeLock> gpu_lock;   // declared before the card: released after its memory
        std::unique_ptr<xp::card::Card> card;
        if (card_dev >= 0) {
            gpu_lock = std::make_unique<testing::RuntimeLock>("gpu.lock", gpu_lock_fd);
            card = std::make_unique<xp::card::Card>(card_dev, 0, 1, 1, 1);
            std::vector<xp::Home> host(xp::kExperts, xp::make_home(xp::Place::Host, 0));
            card->set_homes(host.data());
        }
#endif
        Counts logits, probs, sel, picks, weights, comb, c_logits, c_probs, c_sel, c_tie, c_picks, c_weights, c_comb;
        long blocks_done = 0, flagged = 0, host_ties = 0, replayed = 0;
        std::set<int> high;
        for (int row : rows) {
            const std::string stem = dir + "/full/" + std::to_string(row);
            testing::require_floor(&model, 512ull << 20, "before row " + std::to_string(row));
            const std::vector<Node> nodes = read_index(stem + ".tsv");
            std::map<std::string, int> by_name;
            for (const Node& n : nodes) by_name.emplace(n.name, n.index);
            auto node = [&](const std::string& name) -> const Node& {
                auto it = by_name.find(name);
                if (it == by_name.end()) throw std::runtime_error("row " + std::to_string(row) + ": no node " + name);
                return nodes[size_t(it->second)];
            };
            auto src = [&](const Node& n, size_t i) -> const Node& {
                if (n.srcs.size() <= i || n.srcs[i].size() < 2 || n.srcs[i][0] != 'n')
                    throw std::runtime_error("row " + std::to_string(row) + ": " + n.name + " has no node source " + std::to_string(i));
                const int k = std::stoi(n.srcs[i].substr(1));
                if (k < 0 || k >= n.index) throw std::runtime_error("row " + std::to_string(row) + ": bad source of " + n.name);
                return nodes[size_t(k)];
            };
            auto shape = [&](const Node& n, const char* type, std::initializer_list<int64_t> ne) {
                int64_t want[4] = {1, 1, 1, 1};
                int i = 0;
                for (int64_t v : ne) want[i++] = v;
                const uint64_t es = 4;
                if (n.type != type || std::memcmp(n.ne, want, sizeof want) != 0 || n.bytes != es * uint64_t(want[0] * want[1] * want[2] * want[3]))
                    throw std::runtime_error("row " + std::to_string(row) + ": " + n.name + " has an unexpected type or shape");
            };
            struct Blk {
                int block;
                const Node *x, *lg, *pr, *sl, *tk, *w, *down, *out;
            };
            std::vector<Blk> blks;
            Ranges data;
            for (int b : model.routed_blocks()) {
                const std::string L = std::to_string(b);
                Blk k{b, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr};
                k.pr = &node("ffn_moe_probs-" + L);
                k.lg = &src(*k.pr, 0);
                if (k.pr->op != "SIGMOID" || k.lg->op != "MUL_MAT" || k.lg->srcs.empty() || k.lg->srcs[0] != "l:blk." + L + ".ffn_gate_inp.weight")
                    throw std::runtime_error("row " + std::to_string(row) + ": block " + L + ": the router nodes are not where expected");
                k.x = &src(*k.lg, 1);
                // the router input is the F32 product with ffn_pre_exp_norm, the same node the latent projection
                // reads (before its BF16 rounding), not a rounded copy
                if (k.x->op != "MUL" || std::find(k.x->srcs.begin(), k.x->srcs.end(), "l:blk." + L + ".ffn_pre_exp_norm.weight") == k.x->srcs.end())
                    throw std::runtime_error("row " + std::to_string(row) + ": block " + L + ": the router input is not the ffn_pre_exp_norm product");
                bool latent_reads_it = false;
                for (const Node& n : nodes)
                    if (n.op == "MUL_MAT" && n.srcs.size() == 2 && n.srcs[0] == "l:blk." + L + ".ffn_latent_down.weight")
                        latent_reads_it = n.srcs[1] == "n" + std::to_string(k.x->index);
                if (!latent_reads_it)
                    throw std::runtime_error("row " + std::to_string(row) + ": block " + L + ": the router and the latent projection read different inputs");
                k.sl = &node("ffn_moe_probs_biased-" + L);
                k.tk = &node("ffn_moe_topk-" + L);
                k.w = &node("ffn_moe_weights_scaled-" + L);
                k.down = &node("ffn_moe_down-" + L);
                k.out = &node("ffn_moe_out-" + L);
                shape(*k.x, "f32", {router::kWidth});
                shape(*k.lg, "f32", {xp::kExperts});
                shape(*k.pr, "f32", {xp::kExperts});
                shape(*k.sl, "f32", {xp::kExperts});
                shape(*k.tk, "i32", {xp::kUsed});
                shape(*k.w, "f32", {1, xp::kUsed});
                shape(*k.down, "f32", {xp::kIn, xp::kUsed});
                shape(*k.out, "f32", {xp::kIn});
                for (const Node* n : {k.x, k.lg, k.pr, k.sl, k.tk, k.w, k.down, k.out}) data.want(n->offset, n->bytes);
                blks.push_back(k);
            }
            if (blks.size() != 28) throw std::runtime_error("row " + std::to_string(row) + ": not 28 routed blocks");
            data.read(stem + ".bin.zst");
            auto bytes = [&](const Node& n) -> const uint8_t* {
                const auto& v = data.at(n.offset);
                const uint64_t seed = 0x6e616e6full ^ uint64_t(n.type == "i32" ? 26 : 0);
                if (hash_bytes(v.data(), size_t(n.bytes), seed) != n.hash)
                    throw std::runtime_error("row " + std::to_string(row) + ": the bytes of " + n.name + " do not match their hash");
                return v.data();
            };
            for (const Blk& k : blks) {
                const Block& bl = model.blocks()[size_t(k.block)];
                const float* W = reinterpret_cast<const float*>(model.data(*bl.router));
                const float* bias = reinterpret_cast<const float*>(model.data(*bl.router_bias));
                const float* x = reinterpret_cast<const float*>(bytes(*k.x));
                const uint8_t *r_lg = bytes(*k.lg), *r_pr = bytes(*k.pr), *r_sl = bytes(*k.sl), *r_tk = bytes(*k.tk), *r_w = bytes(*k.w);
                const float* r_down = reinterpret_cast<const float*>(bytes(*k.down));
                const uint8_t* r_out = bytes(*k.out);
                float lg[512], pr[512], sl[512], w[10], out[768];
                int32_t pk[10];
                router::route(W, bias, x, lg, pr, sl, pk, w);
                logits.add(!std::memcmp(lg, r_lg, 2048));
                probs.add(!std::memcmp(pr, r_pr, 2048));
                sel.add(!std::memcmp(sl, r_sl, 2048));
                picks.add(!std::memcmp(pk, r_tk, 40));
                weights.add(!std::memcmp(w, r_w, 40));
                host_ties += select::router_tie(sl, 512, 10);
                for (int32_t e : pk) if (e > 255) high.insert(e);
                router::combine(r_down, w, out);
                comb.add(!std::memcmp(out, r_out, 3072));
#if defined(NANO_CARD)
                if (card) {
                    float clg[512], cpr[512], csl[512], cw[10], cout[768];
                    int32_t cpk[10], tie = 0;
                    card->route(W, bias, x, 1, clg, cpr, csl, cpk, cw, &tie);
                    c_logits.add(!std::memcmp(clg, r_lg, 2048));
                    c_probs.add(!std::memcmp(cpr, r_pr, 2048));
                    c_sel.add(!std::memcmp(csl, r_sl, 2048));
                    c_tie.add(tie == int(select::router_tie(csl, 512, 10)));
                    flagged += tie != 0;
                    replayed += router::replay_ties(1, cpr, csl, cpk, cw, &tie);
                    c_picks.add(!std::memcmp(cpk, r_tk, 40));
                    c_weights.add(!std::memcmp(cw, r_w, 40));
                    std::vector<float> res(r_down, r_down + xp::kUsed * xp::kIn);
                    card->combine(cpk, 1, cw, res.data(), res.data(), res.data(), cout);
                    c_comb.add(!std::memcmp(cout, r_out, 3072));
                }
#endif
                ++blocks_done;
            }
            std::fprintf(stderr, "row %d: %zu blocks\n", row, blks.size());
        }
        auto line = [](const char* what, const Counts& c) {
            std::printf("  %-26s %8ld compared, %ld differ\n", what, c.compared, c.differ);
            return c.differ == 0;
        };
        std::printf("router T1: %zu rows%s, %ld routed blocks (%s)\n", rows.size(), limited ? " (LIMITED by --rows)" : "", blocks_done, dir.c_str());
        bool ok = blocks_done == long(rows.size()) * 28 && blocks_done > 0;
        ok &= line("host logits", logits);
        ok &= line("host probs", probs);
        ok &= line("host scores", sel);
        ok &= line("host picks", picks);
        ok &= line("host weights", weights);
        ok &= line("host combined (ffn_moe_out)", comb);
        if (card_dev >= 0) {
            ok &= c_logits.compared == blocks_done;
            ok &= line("card logits", c_logits);
            ok &= line("card probs", c_probs);
            ok &= line("card scores", c_sel);
            ok &= line("card tie flag = host rule", c_tie);
            ok &= line("card picks (after fallback)", c_picks);
            ok &= line("card weights (after fallback)", c_weights);
            ok &= line("card combined", c_comb);
            std::printf("  card rows flagged %ld, replayed on the host %ld\n", flagged, replayed);
        }
        std::printf("  rows with a tie among the eleven best (host rule): %ld; expert numbers above 255 picked: %zu distinct\n",
                    host_ties, high.size());
        if (!ok) { std::printf("T1 router: FAIL\n"); return 1; }
        if (limited) { std::printf("T1 router: LIMITED (no differences in %zu of %zu rows; not a T1 pass)\n", rows.size(), all.size()); return 3; }
        std::printf("T1 router: PASS\n");
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "nano-router-t1: %s\n", e.what());
        return 1;
    }
}
