// tests/core/gguf_geometry_test.cpp - the model's geometry from its GGUF metadata (strata::read_geometry) and the
// check against the shape the kernels are compiled for (strata::geometry_unsupported, check_architecture), on
// synthetic GGUFs: no model, no GPU.
//
// The full metadata checks the published qwen4exp shape where one is available. The derived fixtures cover
// a file with only the required keys, a pruned expert count, conflicting keys and incompatible shapes.
//
// `gguf_geometry_test --real SHARD1`: the geometry a real model's metadata shard declares, and the verdict.
#include "qwen4exp_metadata_fixture.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <filesystem>
#include <string>
#include <vector>

namespace fs = std::filesystem;
using strata::core::ModelGeometry;

namespace {
int g_fail = 0;
void check(bool ok, const std::string& what) {
    std::printf("  %-90s %s\n", what.c_str(), ok ? "ok" : "FAIL");
    if (!ok) ++g_fail;
}

struct TempDir {
    fs::path path;
    TempDir() {
        path = fs::temp_directory_path() /
               ("strata-gguf-geometry-test-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
        fs::create_directories(path);
    }
    ~TempDir() {
        std::error_code ignored;
        fs::remove_all(path, ignored);
    }
};

using fixture::ratios;
constexpr auto& kCompiled = strata::core::kCompiledGeometry;

std::vector<fixture::Kv> full_keys(size_t vocab = 1000) {
    return fixture::qwen4exp_full_keys(kCompiled, vocab);
}

/// `kv` with `key` replaced by `v` (or removed, when `v` is null).
std::vector<fixture::Kv> with(std::vector<fixture::Kv> kv, const std::string& key, const fixture::Kv* v) {
    for (auto it = kv.begin(); it != kv.end(); ++it)
        if (it->key == key) {
            if (v) *it = *v;
            else kv.erase(it);
            return kv;
        }
    if (v) kv.push_back(*v);
    return kv;
}

struct Result {
    std::string read_err, unsupported, guard;
    ModelGeometry g;
};
Result run(const fs::path& dir, const std::vector<fixture::Kv>& kv) {
    static int n = 0;
    const fs::path p = dir / ("m" + std::to_string(n++) + ".gguf");
    fixture::write(p, kv, {});
    Result r;
    const strata::GgufFile f(p.string());
    r.read_err = strata::read_geometry(f, r.g);
    if (r.read_err.empty()) r.unsupported = strata::geometry_unsupported(r.g);
    r.guard = strata::check_architecture(f);
    return r;
}
bool has(const std::string& s, const std::string& part) { return s.find(part) != std::string::npos; }

bool same_shape(const ModelGeometry& a, const ModelGeometry& b) {
    return a.n_embd == b.n_embd && a.n_layers == b.n_layers && a.n_mtp_layers == b.n_mtp_layers &&
           a.qsa_interval == b.qsa_interval && a.n_vocab == b.n_vocab && a.ssm_state_size == b.ssm_state_size &&
           a.ssm_k_heads == b.ssm_k_heads &&
           a.ssm_v_heads == b.ssm_v_heads && a.ssm_d_conv == b.ssm_d_conv &&
           a.ssm_conv_channels == b.ssm_conv_channels && a.ssm_value_dim == b.ssm_value_dim && a.n_head == b.n_head &&
           a.n_head_kv == b.n_head_kv && a.head_dim == b.head_dim && a.n_rot == b.n_rot &&
           a.idx_q_heads == b.idx_q_heads && a.idx_key_dim == b.idx_key_dim && a.idx_block == b.idx_block &&
           a.idx_top_k == b.idx_top_k && a.hc == b.hc && a.hc_lr == b.hc_lr && a.n_expert == b.n_expert &&
           a.n_expert_used == b.n_expert_used && a.n_ff == b.n_ff && a.n_ff_shexp == b.n_ff_shexp;
}

int real_model(const std::string& shard) {
    try {
        const strata::GgufFile f(shard);
        ModelGeometry g;
        const std::string err = strata::read_geometry(f, g);
        if (!err.empty()) {
            std::printf("  refused: %s\n", err.c_str());
            return 1;
        }
        std::printf("  n_embd %lld, layers %lld (attention every %lld), vocab %lld, rms_eps %g\n", (long long) g.n_embd,
                    (long long) g.n_layers, (long long) g.qsa_interval, (long long) g.n_vocab, g.rms_eps);
        std::printf("  GDN: state %lld, k heads %lld, v heads %lld, conv %lld (%lld channels, values %lld)\n",
                    (long long) g.ssm_state_size, (long long) g.ssm_k_heads, (long long) g.ssm_v_heads,
                    (long long) g.ssm_d_conv, (long long) g.ssm_conv_channels, (long long) g.ssm_value_dim);
        std::printf("  QSA: heads %lld/%lld x %lld, rope %lld, indexer %lld x %lld, block %lld, top-k %lld\n",
                    (long long) g.n_head, (long long) g.n_head_kv, (long long) g.head_dim, (long long) g.n_rot,
                    (long long) g.idx_q_heads, (long long) g.idx_key_dim, (long long) g.idx_block,
                    (long long) g.idx_top_k);
        std::printf("  HC %lld (rank %lld); MoE %lld experts, %lld per token, ff %lld\n", (long long) g.hc,
                    (long long) g.hc_lr, (long long) g.n_expert, (long long) g.n_expert_used, (long long) g.n_ff);
        const std::string why = strata::geometry_unsupported(g);
        std::printf("  the compiled kernels: %s\n", why.empty() ? "can run it" : why.c_str());
        return why.empty() ? 0 : 1;
    } catch (const std::exception& e) {
        std::printf("  refused: %s\n", e.what());
        return 1;
    }
}
}  // namespace

int main(int argc, char** argv) {
    if (argc == 3 && std::string(argv[1]) == "--real") return real_model(argv[2]);
    std::printf("gguf_geometry_test\n");
    TempDir d;
    const std::string p = "qwen4exp.";
    const auto& c = kCompiled;
    const auto layers = c.n_layers;
    const auto interval = c.qsa_interval;
    const auto block = c.idx_block;
    {
        const Result r = run(d.path, fixture::qwen4exp_model_keys(1000));
        ModelGeometry want = c;
        want.n_vocab = 1000;
        check(r.read_err.empty(), "the full key set reads" + (r.read_err.empty() ? "" : ": " + r.read_err));
        check(same_shape(r.g, want), "  and gives the compiled shape (vocabulary from tokenizer.ggml.tokens)");
        check(r.g.ssm_conv_channels == 2 * c.ssm_state_size * c.ssm_k_heads + c.ssm_value_dim,
              "  conv channels derived from the K groups and the GDN inner width");
        check(r.unsupported.empty() && r.guard.empty(),
              "  the kernels and guard accept the metadata fixture" + (r.guard.empty() ? "" : ": " + r.guard));
    }
    {
        const auto six = fixture::qwen4exp_required_keys(c, layers);
        const Result r = run(d.path, six);
        ModelGeometry want = c;
        want.n_mtp_layers = 0;
        check(r.read_err.empty() && same_shape(r.g, want) && r.guard.empty(),
              "only the six required keys: compiled defaults and no in-file MTP tail");
        for (const char* key : {"block_count", "embedding_length", "expert_count", "expert_used_count",
                                "attention.head_count", "attention.head_count_kv"}) {
            const Result m = run(d.path, with(six, p + key, nullptr));
            check(has(m.read_err, "missing") && has(m.read_err, key) && m.guard == m.read_err,
                  std::string("a file without ") + key + " is refused, naming it");
        }
    }
    {
        // A pruned model: the same kernels accept a different number of experts and a different top-k.
        const auto pruned_experts = c.n_expert / 2;
        const auto pruned_top_k = c.n_expert_used == 1 ? 2 : c.n_expert_used - 1;
        const fixture::Kv e = fixture::u32(p + "expert_count", pruned_experts);
        const fixture::Kv k = fixture::u32(p + "expert_used_count", pruned_top_k);
        const Result r = run(d.path, with(with(full_keys(), e.key, &e), k.key, &k));
        check(r.read_err.empty() && r.g.n_expert == pruned_experts && r.g.n_expert_used == pruned_top_k && r.guard.empty(),
              "a pruned variant with a different top-k reads and is accepted");
        const fixture::Kv k65 = fixture::u32(p + "expert_used_count", 65);
        check(has(run(d.path, with(full_keys(), k65.key, &k65)).read_err, "expert_used_count = 65"),
              "65 experts per token is refused (the router takes 1..64)");
        const fixture::Kv k0 = fixture::u32(p + "expert_used_count", 0);
        check(has(run(d.path, with(full_keys(), k0.key, &k0)).read_err, "must be positive"),
              "0 experts per token is refused");
    }
    {
        // keys that describe one thing twice must agree
        const fixture::Kv vl = fixture::u32(p + "attention.value_length", 128);
        check(has(run(d.path, with(full_keys(), vl.key, &vl)).read_err, "attention.value_length = 128"),
              "a value head width other than the key head width is refused");
        const auto shared_width = 2 * c.n_ff;
        const fixture::Kv sh = fixture::u32(p + "expert_shared_feed_forward_length", shared_width);
        check(has(run(d.path, with(full_keys(), sh.key, &sh)).read_err,
                  "expert_shared_feed_forward_length = " + std::to_string(shared_width)),
              "a shared expert wider than the routed ones is refused");
        const fixture::Kv in = fixture::u32(p + "ssm.inner_size", c.ssm_value_dim - c.ssm_state_size);
        check(has(run(d.path, with(full_keys(), in.key, &in)).read_err, "square heads"),
              "ssm.inner_size other than state_size x time_step_rank is refused");
        std::vector<uint64_t> shifted = ratios(layers, interval, block);
        shifted[interval - 1] = 0;
        shifted[interval - 2] = block;
        const fixture::Kv cr = fixture::u32s(p + "attention.compress_ratios", shifted);
        check(has(run(d.path, with(full_keys(), cr.key, &cr)).read_err,
                  "compress_ratios[" + std::to_string(interval - 2) + "] = " + std::to_string(block)),
              "compress_ratios that disagree with full_attention_interval are refused at the first layer");
        const std::string ratio_count_error = "one entry for each of the " + std::to_string(layers);
        const fixture::Kv short_cr = fixture::u32s(p + "attention.compress_ratios", ratios(layers - 1, interval, block));
        check(has(run(d.path, with(full_keys(), short_cr.key, &short_cr)).read_err, ratio_count_error),
              "compress_ratios of another length are refused");
        // A custom geometry can have only one full-attention layer. These two fixtures need two.
        const auto two_attention_layers = std::max(layers, 2 * interval);
        const auto second_attention = 2 * interval - 1;
        const fixture::Kv ratio_blocks = fixture::u32(p + "block_count", two_attention_layers + c.n_mtp_layers);
        const auto ratio_keys = with(full_keys(), ratio_blocks.key, &ratio_blocks);
        const std::string second_ratio = "compress_ratios[" + std::to_string(second_attention) + "] = ";
        std::vector<uint64_t> mixed = ratios(two_attention_layers, interval, block);
        mixed[second_attention] = 2 * block;
        const fixture::Kv mx = fixture::u32s(p + "attention.compress_ratios", mixed);
        check(has(run(d.path, with(ratio_keys, mx.key, &mx)).read_err, second_ratio + std::to_string(2 * block)),
              "two pooling blocks in one model are refused");
        // #2396: an all-zero list is a converter placeholder. It leaves the compiled pooling block in place.
        const fixture::Kv zeros = fixture::u32s(p + "attention.compress_ratios", std::vector<uint64_t>(layers, 0));
        const Result z = run(d.path, with(full_keys(), zeros.key, &zeros));
        check(z.read_err.empty() && z.guard.empty() && z.g.idx_block == block, "an all-zero compress_ratios list is treated as absent");
        const fixture::Kv zshort = fixture::u32s(p + "attention.compress_ratios", std::vector<uint64_t>(layers - 1, 0));
        check(has(run(d.path, with(full_keys(), zshort.key, &zshort)).read_err, ratio_count_error),
              "an all-zero list of another length is still refused");
        std::vector<uint64_t> one_set(two_attention_layers, 0);
        one_set[interval - 1] = block;      // The second full-attention layer is missing its ratio.
        const fixture::Kv partial = fixture::u32s(p + "attention.compress_ratios", one_set);
        check(has(run(d.path, with(ratio_keys, partial.key, &partial)).read_err, second_ratio + "0"),
              "a list with one non-zero entry is checked in full");
        const fixture::Kv fl = fixture::f32(p + "block_count", layers + c.n_mtp_layers);
        check(has(run(d.path, with(full_keys(), fl.key, &fl)).read_err, "is not an integer"),
              "a float where a count belongs is refused");
    }
    {
        // a consistent file of another shape reads, and the kernels refuse it naming the key
        const auto other_layers = layers + interval;
        const fixture::Kv bc = fixture::u32(p + "block_count", other_layers + c.n_mtp_layers);
        const fixture::Kv cr = fixture::u32s(p + "attention.compress_ratios", ratios(other_layers, interval, block));
        const Result r = run(d.path, with(with(full_keys(), bc.key, &bc), cr.key, &cr));
        check(r.read_err.empty() && r.g.n_layers == other_layers && r.g.n_qsa_layers() == other_layers / interval &&
                  r.g.n_gdn_layers() == other_layers - other_layers / interval,
              "a different trunk layer count reads with its full-attention split");
        const std::string layer_mismatch = p + "block_count = " + std::to_string(other_layers) +
                                           ", the kernels are compiled for " + std::to_string(layers);
        check(r.unsupported == layer_mismatch && r.guard == layer_mismatch,
              "  and refused: " + r.unsupported);
        const fixture::Kv hd = fixture::u32(p + "attention.key_length", 128), vd = fixture::u32(p + "attention.value_length", 128);
        const Result h = run(d.path, with(with(full_keys(), hd.key, &hd), vd.key, &vd));
        check(h.read_err.empty() && h.g.head_dim == 128 && has(h.guard, "attention.key_length = 128"),
              "head width 128 reads and is refused: " + h.guard);
        const auto other_top_k = c.idx_top_k == 1024 ? 2048 : 1024;
        const fixture::Kv tk = fixture::u32(p + "attention.indexer.top_k", other_top_k);
        check(has(run(d.path, with(full_keys(), tk.key, &tk)).guard,
                  "attention.indexer.top_k = " + std::to_string(other_top_k)),
              "a different indexer budget is refused");
        const float other_eps = c.rms_eps < 5e-6 ? 1e-5f : 1e-6f;
        const fixture::Kv eps = fixture::f32(p + "attention.layer_norm_rms_epsilon", other_eps);
        const std::string epsilon_mismatch = p + "attention.layer_norm_rms_epsilon = " +
                                             (other_eps == 1e-5f ? "1e-05" : "1e-06");
        check(has(run(d.path, with(full_keys(), eps.key, &eps)).guard, epsilon_mismatch),
              "a different rms epsilon is refused");
        const Result vocab = run(d.path, full_keys(151936));
        check(vocab.g.n_vocab == 151936 && vocab.guard.empty(),
              "another vocabulary size is accepted (the head and embedding take their tensors' shapes)");
        const fixture::Kv arch = fixture::str("general.architecture", "glm5next");
        const Result a = run(d.path, with(full_keys(), arch.key, &arch));
        check(a.read_err == "architecture is 'glm5next', this engine requires 'qwen4exp'" && a.guard == a.read_err,
              "another architecture is refused by name, by the reader and the guard");
    }
    {
        // Qwen3.8-27B's own keys (qwen35, dense): the reader names the architecture, not the first qwen4exp key it
        // misses (which is what generate printed before the reader checked the name)
        const std::vector<fixture::Kv> dense = {
            fixture::str("general.architecture", "qwen35"), fixture::u32("qwen35.block_count", 65),
            fixture::u32("qwen35.embedding_length", 5120), fixture::u32("qwen35.feed_forward_length", 17408),
            fixture::u32("qwen35.attention.head_count", 24), fixture::u32("qwen35.attention.head_count_kv", 4)};
        const Result r = run(d.path, dense);
        check(r.read_err == "architecture is 'qwen35', this engine requires 'qwen4exp'",
              "a dense qwen35 file is refused by its architecture: " + r.read_err);
        const Result none = run(d.path, with(dense, "general.architecture", nullptr));
        check(none.read_err == "missing general.architecture", "a file without general.architecture says so");
    }
    std::printf(g_fail ? "gguf_geometry_test: %d FAILED\n" : "gguf_geometry_test: all passed\n", g_fail);
    return g_fail ? 1 : 0;
}
