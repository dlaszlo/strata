// Published qwen4exp shape metadata shared by the model-family and GGUF reader tests.
#pragma once

#include "gguf_fixture.hpp"

#include <cstdio>
#include <string_view>
#include <utility>

namespace fixture {

// Unsloth Qwen3.8-Flash-Next UD-IQ4_XS, as in the original GGUF fixture.
inline constexpr strata::core::ModelGeometry kFlashNextMetadata{
    .n_embd = 2560, .n_layers = 48, .qsa_interval = 4, .rms_eps = 1e-6,
    .ssm_state_size = 128, .ssm_k_heads = 16, .ssm_v_heads = 48, .ssm_d_conv = 4, .ssm_value_dim = 6144,
    .n_head = 24, .n_head_kv = 2, .head_dim = 256, .n_rot = 64,
    .idx_q_heads = 4, .idx_key_dim = 128, .idx_block = 4, .idx_top_k = 2048,
    .hc = 4, .hc_lr = 320, .n_expert = 512, .n_expert_used = 10, .n_ff = 640, .n_ff_shexp = 640,
    .n_mtp_layers = 0,
};

// Unsloth Qwen4-35B-A3B UD-Q4_K_XL shard 1. Its block_count is 41 including the MTP block.
inline constexpr strata::core::ModelGeometry kQwen4LiteMetadata{
    .n_embd = 2048, .n_layers = 40, .qsa_interval = 4, .rms_eps = 1e-6,
    .ssm_state_size = 128, .ssm_k_heads = 16, .ssm_v_heads = 32, .ssm_d_conv = 4, .ssm_value_dim = 4096,
    .n_head = 16, .n_head_kv = 2, .head_dim = 256, .n_rot = 64,
    .idx_q_heads = 4, .idx_key_dim = 128, .idx_block = 4, .idx_top_k = 2048,
    .hc = 4, .hc_lr = 256, .n_expert = 256, .n_expert_used = 8, .n_ff = 512, .n_ff_shexp = 512,
    .n_mtp_layers = 1,
};

inline std::vector<uint64_t> ratios(int64_t layers, int64_t interval, uint64_t block) {
    std::vector<uint64_t> r((size_t) layers, 0);
    for (int64_t l = interval - 1; l < layers; l += interval) r[(size_t) l] = block;
    return r;
}

/// Write the shape keys with synthetic tokenizer tokens. Derived cases supply the compiled shape here.
inline std::vector<Kv> qwen4exp_full_keys(const strata::core::ModelGeometry& g, size_t vocab,
                                         std::vector<uint64_t> compress_ratios = {}, uint64_t context_length = 262144) {
    const std::string p = "qwen4exp.";
    const auto blocks = g.n_layers + g.n_mtp_layers;
    if (compress_ratios.empty()) compress_ratios = ratios(blocks, g.qsa_interval, g.idx_block);
    auto kv = qwen4exp_required_keys(g, blocks);
    std::vector<std::string> tokens(vocab);
    for (size_t i = 0; i < vocab; ++i) tokens[i] = "t" + std::to_string(i);
    kv.insert(kv.end(), {
        u32(p + "context_length", context_length),
        f32(p + "rope.freq_base", 1e7f),
        f32(p + "attention.layer_norm_rms_epsilon", g.rms_eps),
        u32(p + "attention.key_length", g.head_dim),
        u32(p + "attention.value_length", g.head_dim),
        u32(p + "expert_feed_forward_length", g.n_ff),
        u32(p + "expert_shared_feed_forward_length", g.n_ff_shexp),
        u32(p + "ssm.conv_kernel", g.ssm_d_conv),
        u32(p + "ssm.state_size", g.ssm_state_size),
        u32(p + "ssm.group_count", g.ssm_k_heads),
        u32(p + "ssm.time_step_rank", g.ssm_v_heads),
        u32(p + "ssm.inner_size", g.ssm_value_dim),
        u32(p + "full_attention_interval", g.qsa_interval),
        u32(p + "rope.dimension_count", g.n_rot),
        u32(p + "hyper_connection.count", g.hc),
        u32(p + "hyper_connection.low_rank", g.hc_lr),
        u32(p + "attention.indexer.head_count", g.idx_q_heads),
        u32(p + "attention.indexer.key_length", g.idx_key_dim),
        u32(p + "attention.indexer.top_k", g.idx_top_k),
        u32s(p + "attention.compress_ratios", std::move(compress_ratios)),
        str("tokenizer.ggml.model", "gpt2"),
        strs("tokenizer.ggml.tokens", std::move(tokens))});
    if (g.n_mtp_layers) kv.push_back(u32(p + "nextn_predict_layers", g.n_mtp_layers));
    return kv;
}

inline std::vector<Kv> qwen4exp_model_keys(size_t vocab) {
    const std::string_view name = strata::core::kGeometryName;
    if (name == "flash_next") return qwen4exp_full_keys(kFlashNextMetadata, vocab);
    if (name == "q4_lite") {
        auto compress_ratios = ratios(40, 4, 4);
        compress_ratios.push_back(4);   // The published file also lists a ratio for its MTP block at index 40.
        return qwen4exp_full_keys(kQwen4LiteMetadata, vocab, std::move(compress_ratios), 1048576);
    }
    std::printf("  %s: no published metadata table in this test, using the compiled shape\n", strata::core::kGeometryName);
    return qwen4exp_full_keys(strata::core::kCompiledGeometry, vocab);
}

}  // namespace fixture
