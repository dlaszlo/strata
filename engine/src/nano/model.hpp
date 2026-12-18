// Strict binding of the Mistral 5 Nano GGUF (architecture "nemochonk", BF16 trunk with MXFP4 experts).
//
// The binding is the first milestone of loading ("process started", plan section 2.6): the header and every one of
// the 1,048 tensor descriptions are checked before any card memory is taken or any weight byte is read. Anything
// that is not exactly the model this engine was written for is an error, never a fallback:
//   * every nemochonk.* metadata key is known and has the pinned value; an unknown nemochonk.* key is refused,
//     because the reference changes its graph on keys such as ssm.decay_min or nextn_predict_layers;
//   * the block kinds follow from the per-block arrays and must be the four kinds of plan 1.2;
//   * every tensor is bound once by name, shape and type; its extent is aligned, inside the file, and no two
//     extents overlap; a tensor the binding did not ask for is an error;
//   * the per-type census equals the header census (plan 1.1).
// The binding reads only the header and the 3 x 3 stream constants (a few hundred bytes), so it maps no weight pages.
#pragma once

#include "strata/artifact/gguf_reader.hpp"

#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <map>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace strata::nano {

// ggml type ids used by the file.
enum : uint32_t { kF32 = 0, kBF16 = 30, kMXFP4 = 39 };

// Model constants. They are checked against the file, never read from it and trusted.
struct Dims {
    static constexpr int blocks = 40;
    static constexpr int width = 3072;
    static constexpr int vocab = 262144;
    static constexpr int streams = 3;               // hyper-connection count
    // recurrent mixer
    static constexpr int rec_heads = 24;
    static constexpr int rec_key = 128;             // query and key width per head (state size)
    static constexpr int rec_value = 64;            // value width per head
    static constexpr int rec_updates = 3;           // Householder updates per token
    static constexpr int conv_kernel = 4;
    static constexpr int conv_channels = rec_heads * (rec_key + rec_updates * (rec_key + rec_value));  // 16,896
    static constexpr int rec_inner = rec_heads * rec_value;                                             // 1,536
    // attention mixer
    static constexpr int att_heads = 16;
    static constexpr int att_head = 256;
    static constexpr int idx_heads = 4;
    static constexpr int idx_head = 128;
    static constexpr int idx_top_k = 2048;
    // feed-forward parts
    static constexpr int dense_hidden = 12288;
    static constexpr int experts = 512;
    static constexpr int experts_used = 10;
    static constexpr int expert_hidden = 4096;
    static constexpr int latent = 768;
    static constexpr int shared_hidden = 4096;
    // one expert matrix (up 768 -> 4096 or down 4096 -> 768) in MXFP4: 32 weights in 17 bytes
    static constexpr uint64_t expert_matrix_bytes = uint64_t(latent) * expert_hidden / 32 * 17;            // 1,671,168
    static constexpr uint64_t expert_bytes = 2 * expert_matrix_bytes;                                       // 3,342,336
};

// The header census of plan 1.1; the binding must reproduce it exactly.
struct Census {
    uint64_t tensors = 0;
    uint64_t f32_count = 0, f32_bytes = 0;
    uint64_t bf16_count = 0, bf16_bytes = 0;
    uint64_t mxfp4_count = 0, mxfp4_bytes = 0;
    uint64_t trunk_bytes = 0;       // everything but the expert banks and the input embedding table
    uint64_t embedding_bytes = 0;
    uint64_t expert_bank_bytes = 0;
    static Census expected() {
        Census c;
        c.tensors = 1048;
        c.f32_count = 598;  c.f32_bytes = 187001404ull;
        c.bf16_count = 394; c.bf16_bytes = 9902751744ull;
        c.mxfp4_count = 56; c.mxfp4_bytes = 47915728896ull;
        c.trunk_bytes = 8479140412ull;
        c.embedding_bytes = 1610612736ull;
        c.expert_bank_bytes = 47915728896ull;
        return c;
    }
    bool operator==(const Census&) const = default;
};

enum class Role : uint8_t { Trunk, Embedding, ExpertBank };
enum class Mixer : uint8_t { Recurrent, Attention };
enum class Ffn : uint8_t { None, Dense, Routed };

struct Tensor {
    std::string name;
    uint32_t type = 0;
    std::vector<uint64_t> shape;    // GGUF order, dimension 0 fastest
    uint64_t offset = 0;            // absolute offset in the file
    uint64_t bytes = 0;
    int block = -1;                 // -1 for the model-level tensors
    Role role = Role::Trunk;
};

// Each pointer names a bound tensor; nullptr where the block kind has no such part.
struct Block {
    int index = 0;
    Mixer mixer = Mixer::Recurrent;
    Ffn ffn = Ffn::None;
    // streams
    const Tensor *hc_attn_read = nullptr, *hc_attn_mix = nullptr, *hc_attn_write = nullptr, *attn_norm = nullptr;
    const Tensor *hc_ffn_read = nullptr, *hc_ffn_mix = nullptr, *hc_ffn_write = nullptr, *ffn_norm = nullptr;
    const Tensor *hc_moe_read = nullptr, *ffn_pre_exp_norm = nullptr;
    // recurrent mixer
    const Tensor *ssm_a = nullptr, *ssm_dt_b = nullptr, *ssm_norm = nullptr, *ssm_beta = nullptr, *ssm_alpha = nullptr;
    const Tensor *ssm_conv1d = nullptr, *attn_gate = nullptr;
    // both mixers
    const Tensor *attn_q = nullptr, *attn_k = nullptr, *attn_v = nullptr, *attn_output = nullptr;
    // indexer
    const Tensor *idx_q_norm = nullptr, *idx_q_norm_b = nullptr, *idx_k_norm = nullptr, *idx_k_norm_b = nullptr;
    const Tensor *idx_attn_q_b = nullptr, *idx_attn_k = nullptr, *idx_proj = nullptr;
    // dense part
    const Tensor *ffn_up = nullptr, *ffn_down = nullptr;
    // routed part
    const Tensor *router = nullptr, *router_bias = nullptr, *latent_down = nullptr, *latent_up = nullptr;
    const Tensor *routed_norm = nullptr, *up_exps = nullptr, *down_exps = nullptr, *up_shexp = nullptr,
                 *down_shexp = nullptr;
};

class Model {
public:
    explicit Model(const std::string& path) : file_(path) { bind(); }
    Model(const Model&) = delete;
    Model& operator=(const Model&) = delete;

    const GgufFile& file() const { return file_; }
    const std::vector<Tensor>& tensors() const { return tensors_; }
    const std::array<Block, Dims::blocks>& blocks() const { return blocks_; }
    const Tensor& embedding() const { return *embedding_; }
    const Tensor& output() const { return *output_; }
    const Tensor& output_norm() const { return *output_norm_; }
    const Tensor& hc_head_read() const { return *hc_head_read_; }
    const Census& census() const { return census_; }
    const Tensor* find(const std::string& name) const {
        auto it = index_.find(name);
        return it == index_.end() ? nullptr : &tensors_[it->second];
    }
    // routed blocks in order, and the bank offset of one expert's up or down matrix
    const std::vector<int>& routed_blocks() const { return routed_; }
    static uint64_t expert_offset(const Tensor& bank, int expert) {
        return bank.offset + uint64_t(expert) * Dims::expert_matrix_bytes;
    }
    const uint8_t* data(const Tensor& t) const { return file_.tensor_data(*file_.find(t.name)); }

private:
    GgufFile file_;
    std::vector<Tensor> tensors_;
    std::unordered_map<std::string, size_t> index_;
    std::array<Block, Dims::blocks> blocks_{};
    std::vector<int> routed_;
    const Tensor *embedding_ = nullptr, *output_ = nullptr, *output_norm_ = nullptr, *hc_head_read_ = nullptr;
    Census census_;

    [[noreturn]] static void fail(const std::string& what) { throw std::runtime_error("Nano GGUF: " + what); }

    const MetaValue& meta(const std::string& key) const {
        const MetaValue* v = file_.get(key);
        if (!v) fail("missing metadata key " + key);
        return *v;
    }
    void require_num(const std::string& key, double value) const {
        const MetaValue& v = meta(key);
        if (!v.is_num() || v.num() != value) fail("unsupported value of " + key);
    }
    void require_str(const std::string& key, const std::string& value) const {
        const MetaValue& v = meta(key);
        if (v.type != MetaType::STRING || v.s != value) fail("unsupported value of " + key);
    }
    std::vector<uint64_t> layer_array(const std::string& key) const {
        const MetaValue& v = meta(key);
        if (v.type != MetaType::ARRAY || v.count != Dims::blocks || v.items.size() != Dims::blocks)
            fail(key + " is not an array of one value per block");
        std::vector<uint64_t> out;
        for (const auto& e : v.items) {
            if (!e.is_num() || e.type == MetaType::F32 || e.type == MetaType::F64) fail(key + " holds a non-integer");
            out.push_back(e.u);
        }
        return out;
    }

    void check_metadata() const {
        require_str("general.architecture", "nemochonk");
        if (file_.alignment() != 32) fail("alignment is not 32");
        // Every nemochonk.* key, and nothing else under that prefix.
        static const char* known[] = {
            "block_count", "context_length", "embedding_length", "feed_forward_length", "attention.head_count",
            "attention.head_count_kv", "rope.freq_base", "attention.layer_norm_rms_epsilon", "attention.key_length",
            "attention.value_length", "expert_count", "expert_used_count", "expert_shared_count",
            "expert_feed_forward_length", "expert_weights_scale", "expert_weights_norm", "expert_gating_func",
            "moe_latent_size", "attention.indexer.head_count", "attention.indexer.key_length",
            "attention.indexer.top_k", "attention.layer_norm_epsilon", "ssm.conv_kernel", "ssm.group_count",
            "ssm.state_size", "ssm.time_step_rank", "ssm.inner_size", "router_bias_space",
            "hyper_connection.count", "vocab_size"};
        std::map<std::string, bool> seen;
        for (const char* k : known) seen[std::string("nemochonk.") + k] = false;
        for (const auto& [key, value] : file_.metadata()) {
            if (key.rfind("nemochonk.", 0) != 0) continue;
            auto it = seen.find(key);
            if (it == seen.end()) fail("unknown metadata key " + key + " (it could change the graph)");
            it->second = true;
        }
        for (const auto& [key, present] : seen)
            if (!present) fail("missing metadata key " + key);
        require_num("nemochonk.block_count", Dims::blocks);
        require_num("nemochonk.context_length", 1048576);
        require_num("nemochonk.embedding_length", Dims::width);
        require_num("nemochonk.vocab_size", Dims::vocab);
        require_num("nemochonk.attention.head_count", Dims::att_heads);
        require_num("nemochonk.attention.key_length", Dims::att_head);
        require_num("nemochonk.attention.value_length", Dims::att_head);
        require_num("nemochonk.attention.layer_norm_rms_epsilon", double(1e-5f));
        require_num("nemochonk.attention.layer_norm_epsilon", double(1e-6f));
        require_num("nemochonk.expert_count", Dims::experts);
        require_num("nemochonk.expert_used_count", Dims::experts_used);
        require_num("nemochonk.expert_shared_count", 1);
        require_num("nemochonk.expert_weights_scale", double(3.16f));
        require_num("nemochonk.expert_weights_norm", 1);
        require_num("nemochonk.expert_gating_func", 2);   // sigmoid
        require_num("nemochonk.moe_latent_size", Dims::latent);
        require_num("nemochonk.attention.indexer.head_count", Dims::idx_heads);
        require_num("nemochonk.attention.indexer.key_length", Dims::idx_head);
        require_num("nemochonk.attention.indexer.top_k", Dims::idx_top_k);
        require_num("nemochonk.ssm.conv_kernel", Dims::conv_kernel);
        require_num("nemochonk.ssm.group_count", Dims::rec_heads);
        require_num("nemochonk.ssm.state_size", Dims::rec_key);
        require_num("nemochonk.ssm.time_step_rank", Dims::rec_heads);
        require_num("nemochonk.ssm.inner_size", Dims::rec_inner);
        require_str("nemochonk.router_bias_space", "score");
        require_num("nemochonk.hyper_connection.count", Dims::streams);
        // The rope base is present in the header but the graph applies no position encoding (plan 1.5).
        // Tokenizer contract (plan 1.8): checked here so that a server and an engine never disagree about it.
        require_str("tokenizer.ggml.model", "gpt2");
        require_str("tokenizer.ggml.pre", "tekken-num3");
        require_num("tokenizer.ggml.bos_token_id", 1);
        require_num("tokenizer.ggml.eos_token_id", 2);
        require_num("tokenizer.ggml.unknown_token_id", 0);
        require_num("tokenizer.ggml.padding_token_id", 11);
        require_num("tokenizer.ggml.add_bos_token", 1);
        require_num("tokenizer.ggml.add_eos_token", 0);
        if (file_.get("tokenizer.ggml.tokens") == nullptr || meta("tokenizer.ggml.tokens").count != Dims::vocab)
            fail("vocabulary size of the tokenizer is not 262144");
    }

    void bind() {
        check_metadata();
        const auto ff = layer_array("nemochonk.feed_forward_length");
        const auto kv = layer_array("nemochonk.attention.head_count_kv");
        const auto fe = layer_array("nemochonk.expert_feed_forward_length");

        tensors_.reserve(2048);   // never reallocated: blocks point into it
        const uint64_t limit = file_.file_size() - file_.data_start();
        std::map<uint64_t, uint64_t> extents;
        auto bind_one = [&](const std::string& name, std::vector<uint64_t> shape, uint32_t type, int block,
                            Role role) -> const Tensor* {
            const TensorInfo* t = file_.find(name);
            if (!t) fail("missing tensor " + name);
            if (t->shape != shape || t->type != type) fail("tensor " + name + " has an unexpected shape or type");
            const uint64_t size = tensor_payload_bytes(*t);
            if (!size || t->offset % 32 || size > limit || t->offset > limit - size)
                fail("tensor " + name + " lies outside the data section");
            if (!extents.emplace(t->offset, t->offset + size).second) fail("two tensors start at one offset");
            if (!index_.emplace(name, tensors_.size()).second) fail("tensor " + name + " bound twice");
            tensors_.push_back(Tensor{name, type, shape, file_.data_start() + t->offset, size, block, role});
            return &tensors_.back();
        };
        const uint64_t W = Dims::width;
        embedding_ = bind_one("token_embd.weight", {W, Dims::vocab}, kBF16, -1, Role::Embedding);
        output_ = bind_one("output.weight", {W, Dims::vocab}, kBF16, -1, Role::Trunk);
        output_norm_ = bind_one("output_norm.weight", {W}, kF32, -1, Role::Trunk);
        hc_head_read_ = bind_one("hc_head_read.weight", {Dims::streams}, kF32, -1, Role::Trunk);

        int n_dense = 0, n_rec_only = 0, n_att_routed = 0, n_rec_routed = 0;
        for (int i = 0; i < Dims::blocks; ++i) {
            const std::string p = "blk." + std::to_string(i) + ".";
            Block& b = blocks_[i];
            b.index = i;
            if (kv[i] != 0 && kv[i] != 1) fail("block " + std::to_string(i) + " has an unsupported key/value head count");
            if (ff[i] != 0 && ff[i] != uint64_t(Dims::dense_hidden)) fail("block " + std::to_string(i) + " dense width");
            if (fe[i] != 0 && fe[i] != uint64_t(Dims::expert_hidden)) fail("block " + std::to_string(i) + " expert width");
            if (ff[i] && fe[i]) fail("block " + std::to_string(i) + " has both a dense and a routed part");
            b.mixer = kv[i] ? Mixer::Attention : Mixer::Recurrent;
            b.ffn = ff[i] ? Ffn::Dense : fe[i] ? Ffn::Routed : Ffn::None;
            auto T = [&](const char* n, std::vector<uint64_t> shape, uint32_t type, Role role = Role::Trunk) {
                return bind_one(p + n, std::move(shape), type, i, role);
            };
            const uint64_t S = Dims::streams;
            b.attn_norm = T("attn_norm.weight", {W}, kF32);
            b.hc_attn_read = T("hc_attn_read.weight", {S}, kF32);
            b.hc_attn_mix = T("hc_attn_mix.weight", {S, S}, kF32);
            b.hc_attn_write = T("hc_attn_write.weight", {S}, kF32);
            if (b.mixer == Mixer::Recurrent) {
                const uint64_t h = Dims::rec_heads, d = Dims::rec_key, v = Dims::rec_inner, r = Dims::rec_updates;
                b.attn_q = T("attn_q.weight", {W, h * d}, kBF16);
                b.attn_k = T("attn_k.weight", {W, h * d * r}, kBF16);
                b.attn_v = T("attn_v.weight", {W, v * r}, kBF16);
                b.attn_output = T("attn_output.weight", {v, W}, kBF16);
                b.attn_gate = T("attn_gate.weight", {W, v}, kBF16);
                b.ssm_conv1d = T("ssm_conv1d.weight", {Dims::conv_kernel, Dims::conv_channels}, kF32);
                b.ssm_alpha = T("ssm_alpha.weight", {W, h}, kBF16);
                b.ssm_beta = T("ssm_beta.weight", {W, h * r}, kBF16);
                b.ssm_a = T("ssm_a.weight", {h}, kF32);
                b.ssm_dt_b = T("ssm_dt.bias", {h}, kF32);
                b.ssm_norm = T("ssm_norm.weight", {v}, kF32);
            } else {
                const uint64_t q = uint64_t(Dims::att_heads) * Dims::att_head;
                b.attn_q = T("attn_q.weight", {W, q}, kBF16);
                b.attn_k = T("attn_k.weight", {W, Dims::att_head}, kBF16);
                b.attn_v = T("attn_v.weight", {W, Dims::att_head}, kBF16);
                b.attn_output = T("attn_output.weight", {q, W}, kBF16);
                b.idx_q_norm = T("indexer.q_norm.weight", {W}, kF32);
                b.idx_q_norm_b = T("indexer.q_norm.bias", {W}, kF32);
                b.idx_k_norm = T("indexer.k_norm.weight", {Dims::idx_head}, kF32);
                b.idx_k_norm_b = T("indexer.k_norm.bias", {Dims::idx_head}, kF32);
                b.idx_attn_q_b = T("indexer.attn_q_b.weight", {W, uint64_t(Dims::idx_head) * Dims::idx_heads}, kBF16);
                b.idx_attn_k = T("indexer.attn_k.weight", {W, Dims::idx_head}, kBF16);
                b.idx_proj = T("indexer.proj.weight", {W, Dims::idx_heads}, kF32);
            }
            if (b.ffn != Ffn::None) {
                b.ffn_norm = T("ffn_norm.weight", {W}, kF32);
                b.hc_ffn_read = T("hc_ffn_read.weight", {S}, kF32);
                b.hc_ffn_mix = T("hc_ffn_mix.weight", {S, S}, kF32);
                b.hc_ffn_write = T("hc_ffn_write.weight", {S}, kF32);
            }
            if (b.ffn == Ffn::Dense) {
                b.ffn_up = T("ffn_up.weight", {W, Dims::dense_hidden}, kBF16);
                b.ffn_down = T("ffn_down.weight", {Dims::dense_hidden, W}, kBF16);
            } else if (b.ffn == Ffn::Routed) {
                const uint64_t d = Dims::latent, f = Dims::expert_hidden, n = Dims::experts;
                b.hc_moe_read = T("hc_moe_read.weight", {S}, kF32);
                b.ffn_pre_exp_norm = T("ffn_pre_exp_norm.weight", {W}, kF32);
                b.router = T("ffn_gate_inp.weight", {W, n}, kF32);
                b.router_bias = T("exp_probs_b.bias", {n}, kF32);
                b.latent_down = T("ffn_latent_down.weight", {W, d}, kBF16);
                b.latent_up = T("ffn_latent_up.weight", {d, W}, kBF16);
                b.routed_norm = T("ffn_routed_norm.weight", {d}, kF32);
                b.up_exps = T("ffn_up_exps.weight", {d, f, n}, kMXFP4, Role::ExpertBank);
                b.down_exps = T("ffn_down_exps.weight", {f, d, n}, kMXFP4, Role::ExpertBank);
                b.up_shexp = T("ffn_up_shexp.weight", {W, Dims::shared_hidden}, kBF16);
                b.down_shexp = T("ffn_down_shexp.weight", {Dims::shared_hidden, W}, kBF16);
                routed_.push_back(i);
            }
            if (b.mixer == Mixer::Recurrent && b.ffn == Ffn::Dense) ++n_dense;
            else if (b.mixer == Mixer::Recurrent && b.ffn == Ffn::None) ++n_rec_only;
            else if (b.mixer == Mixer::Attention && b.ffn == Ffn::Routed) ++n_att_routed;
            else if (b.mixer == Mixer::Recurrent && b.ffn == Ffn::Routed) ++n_rec_routed;
            else fail("block " + std::to_string(i) + " is none of the four block kinds");
        }
        if (n_dense != 4 || n_rec_only != 8 || n_att_routed != 8 || n_rec_routed != 20)
            fail("the block kinds are not 4 dense, 8 recurrent-only, 8 attention-routed, 20 recurrent-routed");
        if (tensors_.size() != file_.tensors().size())
            fail("the file holds " + std::to_string(file_.tensors().size() - tensors_.size()) +
                 " tensors the binding did not ask for");
        uint64_t end = 0;
        for (auto [start, stop] : extents) {
            if (start < end) fail("two tensor extents overlap");
            end = stop;
        }
        for (const Tensor& t : tensors_) {
            ++census_.tensors;
            if (t.type == kF32) { ++census_.f32_count; census_.f32_bytes += t.bytes; }
            if (t.type == kBF16) { ++census_.bf16_count; census_.bf16_bytes += t.bytes; }
            if (t.type == kMXFP4) { ++census_.mxfp4_count; census_.mxfp4_bytes += t.bytes; }
            if (t.role == Role::Trunk) census_.trunk_bytes += t.bytes;
            if (t.role == Role::Embedding) census_.embedding_bytes += t.bytes;
            if (t.role == Role::ExpertBank) census_.expert_bank_bytes += t.bytes;
        }
        if (!(census_ == Census::expected())) fail("the byte census differs from the header census of the plan");
        check_stream_constants();
    }

    // The converter already applied the sigmoid to the read weights (sigmoid) and the write weights (2 x sigmoid) and
    // built the mix as a diagonal matrix (ref/conversion/nemochonk.py, modify_tensors; plan 1.3). A file where that is not so was converted another way, and the engine would then apply the
    // transform twice or not at all.
    void check_stream_constants() const {
        auto values = [&](const Tensor* t) {
            std::vector<float> v(t->bytes / 4);
            std::memcpy(v.data(), file_.tensor_data(*file_.find(t->name)), t->bytes);
            return v;
        };
        auto check_gate = [&](const Tensor* t, float top) {
            if (!t) return;
            for (float x : values(t))
                if (!(x >= 0.0f && x <= top)) fail(t->name + " is not a converted sigmoid output");
        };
        auto check_mix = [&](const Tensor* t) {
            if (!t) return;
            const auto v = values(t);
            for (int r = 0; r < 3; ++r)
                for (int c = 0; c < 3; ++c)
                    if (r != c && v[r * 3 + c] != 0.0f) fail(t->name + " is not diagonal");
        };
        check_gate(hc_head_read_, 1.0f);
        for (const Block& b : blocks_) {
            check_gate(b.hc_attn_read, 1.0f); check_gate(b.hc_attn_write, 2.0f); check_mix(b.hc_attn_mix);
            check_gate(b.hc_ffn_read, 1.0f); check_gate(b.hc_ffn_write, 2.0f); check_mix(b.hc_ffn_mix);
            check_gate(b.hc_moe_read, 1.0f);
        }
    }
};

}  // namespace strata::nano
