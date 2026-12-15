#pragma once
#include "strata/artifact/gguf_reader.hpp"
#include <array>

namespace strata::comet {
enum Format { F32=0, Q5=6, Q8=8, Q4K=12, Q6K=14, BF16=30 };
enum class Kind { Mamba, Attention, Moe, Draft };

struct Weight {
    const void* host = nullptr;
    size_t bytes = 0;
    int type = 0, cols = 0, rows = 0;
    const float* device = nullptr;
};
struct Block {
    Kind kind;
    Weight norm;
    Weight in, conv, bias, dt, a, d, group, out;
    Weight q, k, v, o;
    Weight router, correction, reduce, expand, up, down, shared_up, shared_down;
    Weight enorm, hnorm, fusion, post, final_norm;
};

// This descriptor deliberately accepts just the supplied Comet variant. Bind
// every view before allocating device state or dereferencing any tensor.
struct Model {
    GgufFile file;
    Weight embedding, norm, head;
    std::array<Block,89> blocks;
    std::vector<Weight*> dense;
    explicit Model(const std::string& path) : file(path) {
        const auto& meta = file.metadata();
        if (meta.at("general.architecture").s != "nemotron_h_moe" ||
            meta.at("general.file_type").u != 15 || file.alignment() != 32)
            throw std::runtime_error("expected Comet nemotron_h_moe Q4_K_M");
        auto field = [&](std::string key) -> const MetaValue& {
            return meta.at("nemotron_h_moe." + key);
        };
        auto require = [&](const char* key, double value) {
            if (!field(key).is_num() || field(key).num() != value)
                throw std::runtime_error(std::string("unsupported Comet field ") + key);
        };
        require("block_count",89);
        require("nextn_predict_layers",1);
        require("embedding_length",4096);
        require("vocab_size",131072);
        require("ssm.inner_size",8192);
        require("ssm.group_count",8);
        require("ssm.time_step_rank",128);
        require("ssm.conv_kernel",4);
        require("ssm.state_size",128);
        require("attention.head_count",32);
        require("attention.key_length",128);
        require("attention.value_length",128);
        require("attention.layer_norm_epsilon",1e-5f);
        require("expert_count",256);
        require("expert_used_count",22);
        require("expert_group_count",1);
        require("expert_shared_count",1);
        require("expert_weights_scale",5);
        require("expert_weights_norm",1);
        require("moe_latent_size",1024);
        require("expert_feed_forward_length",2432);
        require("expert_shared_feed_forward_length",5376);

        const auto& kv = field("attention.head_count_kv").items;
        const auto& ff = field("feed_forward_length").items;
        if (kv.size()!=89 || ff.size()!=89) throw std::runtime_error("invalid layer arrays");
        std::map<uint64_t,uint64_t> ranges;
        std::string prefix;
        auto bind = [&](Weight& w, std::string name, std::vector<uint64_t> shape, int type, int alt=-1) {
            name = prefix + name;
            const auto* t = file.find(name);
            if (!t || t->shape!=shape || (int(t->type)!=type && int(t->type)!=alt))
                throw std::runtime_error("missing or incompatible tensor " + name);
            auto size = tensor_payload_bytes(*t);
            auto limit = file.file_size() - file.data_start();
            if (!size || t->offset%32 || size>limit || t->offset>limit-size ||
                !ranges.emplace(t->offset,t->offset+size).second)
                throw std::runtime_error("invalid tensor extent " + name);
            w = {file.tensor_data(*t),size,int(t->type),int(shape[0]),shape.size()>1?int(shape[1]):1};
            if (shape.size()!=3) dense.push_back(&w);
        };
        bind(embedding,"token_embd.weight",{4096,131072},Q4K);
        bind(norm,"output_norm.weight",{4096},F32);
        bind(head,"output.weight",{4096,131072},Q6K);
        int recurrent=0, attention=0, routed=0;
        for (int i=0;i<89;i++) {
            prefix="blk."+std::to_string(i)+".";
            auto& b = blocks[i];
            bool draft=i==88;
            if ((kv[i].u && kv[i].u!=2) || (ff[i].u && ff[i].u!=2432) ||
                draft != bool(kv[i].u && ff[i].u)) throw std::runtime_error("invalid mixer " + prefix);
            bind(b.norm,"attn_norm.weight",{4096},F32);
            if (!kv[i].u && !ff[i].u) {
                ++recurrent;
                b.kind=Kind::Mamba;
                bind(b.in,"ssm_in.weight",{4096,18560},Q4K);
                bind(b.conv,"ssm_conv1d.weight",{4,10240},F32);
                bind(b.bias,"ssm_conv1d.bias",{10240},F32);
                bind(b.dt,"ssm_dt.bias",{128},F32);
                bind(b.a,"ssm_a",{1,128},F32);
                bind(b.d,"ssm_d",{1,128},F32);
                bind(b.group,"ssm_norm.weight",{1024,8},F32);
                bind(b.out,"ssm_out.weight",{8192,4096},Q4K);
            }
            if (kv[i].u) {
                attention+=!draft;
                b.kind=Kind::Attention;
                bind(b.q,"attn_q.weight",{4096,4096},Q4K);
                bind(b.k,"attn_k.weight",{4096,256},Q4K);
                bind(b.v,"attn_v.weight",{4096,256},Q4K,Q6K);
                bind(b.o,"attn_output.weight",{4096,4096},Q4K);
            }
            if (ff[i].u) {
                routed+=!draft;
                b.kind=Kind::Moe;
                bind(b.router,"ffn_gate_inp.weight",{4096,256},draft?BF16:F32);
                bind(b.correction,"exp_probs_b.bias",{256},F32);
                bind(b.reduce,"ffn_latent_down.weight",{4096,1024},Q4K);
                bind(b.expand,"ffn_latent_up.weight",{1024,4096},Q4K);
                bind(b.up,"ffn_up_exps.weight",{1024,2432,256},Q4K);
                bind(b.down,"ffn_down_exps.weight",{2432,1024,256},Q5,Q8);
                bind(b.shared_up,"ffn_up_shexp.weight",{4096,5376},Q4K);
                bind(b.shared_down,"ffn_down_shexp.weight",{5376,4096},Q4K,Q6K);
            }
            if (draft) {
                b.kind=Kind::Draft;
                bind(b.enorm,"nextn.enorm.weight",{4096},F32);
                bind(b.hnorm,"nextn.hnorm.weight",{4096},F32);
                bind(b.fusion,"nextn.eh_proj.weight",{8192,4096},Q4K);
                bind(b.post,"post_attention_norm.weight",{4096},F32);
                bind(b.final_norm,"nextn.shared_head_norm.weight",{4096},F32);
            }
        }
        if (attention!=8 || routed!=40 || recurrent!=40 || ranges.size()!=file.tensors().size())
            throw std::runtime_error("unexpected Comet block or tensor inventory");
        uint64_t end=0;
        for (auto [start,stop] : ranges) {
            if (start<end) throw std::runtime_error("overlapping Comet tensors");
            end=stop;
        }
    }
};
} // namespace strata::comet
