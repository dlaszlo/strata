// Shared parts of Nano's step-3 tests: the two runtime locks, the owner's memory floor, a weight reader that copies
// tensors out of the GGUF with pread (no mapped weight pages), and the oracle nodes of one block in a full row.
#pragma once

#include "memory.hpp"
#include "model.hpp"
#include "trunk_rows.hpp"

#include <fcntl.h>
#include <sys/file.h>
#include <unistd.h>

#include <cstdio>
#include <cstdlib>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace strata::nano::t3 {

// A shared lock in the runtime folder, opened in a creating mode (the folder is a tmpfs), held until destruction.
// Locks are always taken in the order nano-model.lock, then gpu.lock, and released in the reverse order.
struct RuntimeLock {
    int fd = -1;
    explicit RuntimeLock(const char* file) {
        const char* rt = std::getenv("XDG_RUNTIME_DIR");
        const std::string path = (rt && *rt ? std::string(rt) : "/run/user/" + std::to_string(getuid())) + "/" + file;
        fd = open(path.c_str(), O_WRONLY | O_CREAT | O_APPEND | O_CLOEXEC, 0644);
        if (fd < 0) throw std::runtime_error("cannot open " + path);
        std::fprintf(stderr, "waiting for %s\n", file);
        if (flock(fd, LOCK_EX) != 0) { close(fd); throw std::runtime_error("flock on " + path + " failed"); }
        std::fprintf(stderr, "holding %s\n", file);
    }
    ~RuntimeLock() { if (fd >= 0) close(fd); }
    RuntimeLock(const RuntimeLock&) = delete;
    RuntimeLock& operator=(const RuntimeLock&) = delete;
};

// The owner's floor: MemAvailable minus `extra` bytes this run is about to take stays at least 8 GiB.
inline void require_floor(uint64_t extra, const char* when) {
    const MemInfo m = read_meminfo();
    if (m.available < extra + 8 * kGiB)
        throw std::runtime_error(std::string("memory floor ") + when + ": " + std::to_string(m.available >> 20) +
                                 " MiB available, " + std::to_string(extra >> 20) + " MiB needed above the owner's 8 GiB");
}

// Tensors copied out of the file on first use. The model's pages are read with pread, so none of them is mapped.
class Weights {
public:
    explicit Weights(const Model& m) : m_(m) {}
    const std::vector<uint8_t>& raw(const std::string& name) {
        auto it = cache_.find(name);
        if (it != cache_.end()) return it->second;
        const Tensor* t = m_.find(name);
        if (!t) throw std::runtime_error("no tensor " + name);
        require_floor(t->bytes, "before a weight read");
        std::vector<uint8_t> v(t->bytes);
        if (!m_.file().pread_at(t->offset, v.data(), v.size())) throw std::runtime_error("short read of " + name);
        bytes_ += v.size();
        return cache_.emplace(name, std::move(v)).first->second;
    }
    const float* f32(const std::string& name) {
        const Tensor* t = m_.find(name);
        if (!t || t->type != kF32) throw std::runtime_error(name + " is not F32");
        return reinterpret_cast<const float*>(raw(name).data());
    }
    const uint16_t* bf16(const std::string& name) {
        const Tensor* t = m_.find(name);
        if (!t || t->type != kBF16) throw std::runtime_error(name + " is not BF16");
        return reinterpret_cast<const uint16_t*>(raw(name).data());
    }
    void drop(const std::string& name) {
        auto it = cache_.find(name);
        if (it != cache_.end()) { bytes_ -= it->second.size(); cache_.erase(it); }
    }
    uint64_t bytes() const { return bytes_; }
    const Model& model() const { return m_; }

private:
    const Model& m_;
    std::map<std::string, std::vector<uint8_t>> cache_;
    uint64_t bytes_ = 0;
};

inline std::string bw(int b, const char* name) { return "blk." + std::to_string(b) + "." + name; }

// The oracle's nodes of one block (and of the output step for the last block) in a full row.
struct Taps {
    const rows::Node *s_in = nullptr, *a_read = nullptr, *a_x = nullptr;
    // recurrent mixer
    const rows::Node *q = nullptr, *k = nullptr, *v = nullptr, *gate = nullptr, *alpha = nullptr, *beta = nullptr;
    const rows::Node *conv_hist = nullptr, *conv_in = nullptr, *conv_out = nullptr, *silu = nullptr, *state_in = nullptr,
                     *gdn = nullptr, *gated = nullptr, *y = nullptr;
    // attention mixer: step 4 owns it up to its output projection (t.out); step 3 owns the stream write after it
    const rows::Node* att = nullptr;
    // mixer output and stream write
    const rows::Node *out = nullptr, *mix = nullptr, *written = nullptr, *mid = nullptr;
    // feed-forward part
    const rows::Node *f_mix = nullptr, *f_read = nullptr, *f_x = nullptr, *up = nullptr, *act = nullptr, *down = nullptr;
    const rows::Node *moe_out = nullptr, *r_x = nullptr, *lat_up = nullptr, *f_sum = nullptr, *f_written = nullptr;
    const rows::Node *moe_read = nullptr, *moe_x = nullptr, *latent = nullptr;
    const rows::Node* l_out = nullptr;
    // output step
    const rows::Node *h_read = nullptr, *h_x = nullptr, *logits = nullptr;
};

inline const rows::Node& with_leaf(const rows::Row& r, const std::string& op, const std::string& leaf) {
    const std::string want = "l:" + leaf;
    for (const auto& n : r.nodes())
        if (n.op == op)
            for (const auto& s : n.srcs)
                if (s == want) return n;
    throw std::runtime_error("row " + std::to_string(r.row()) + ": no " + op + " with " + leaf);
}
// the RESHAPE that views node n from offset 0, or n itself when there is none
inline const rows::Node& reshape_of(const rows::Row& r, const rows::Node& n) {
    const std::string want = "n" + std::to_string(n.index) + "@0";
    for (size_t i = n.index + 1; i < r.nodes().size(); ++i)
        if (r.nodes()[i].op == "RESHAPE" && r.nodes()[i].view == want) return r.nodes()[i];
    return n;
}

inline const rows::Node& next_op(const rows::Row& r, const rows::Node& from, const std::string& op) {
    for (size_t i = from.index + 1; i < r.nodes().size(); ++i)
        if (r.nodes()[i].op == op) return r.nodes()[i];
    throw std::runtime_error("row " + std::to_string(r.row()) + ": no " + op + " after " + from.name);
}

inline Taps taps(const rows::Row& r, const Block& b) {
    Taps t;
    const int i = b.index;
    const std::string si = std::to_string(i);
    t.a_read = &r.by_weight("MUL_MAT", bw(i, "hc_attn_read.weight"));
    t.s_in = &r.src(*t.a_read, 1);
    t.a_x = &with_leaf(r, "MUL", bw(i, "attn_norm.weight"));
    t.out = &r.by_weight("MUL_MAT", bw(i, "attn_output.weight"));
    if (b.mixer == Mixer::Recurrent) {
        t.q = &r.by_weight("MUL_MAT", bw(i, "attn_q.weight"));
        t.k = &r.by_weight("MUL_MAT", bw(i, "attn_k.weight"));
        t.v = &r.by_weight("MUL_MAT", bw(i, "attn_v.weight"));
        t.gate = &r.by_weight("MUL_MAT", bw(i, "attn_gate.weight"));
        t.alpha = &r.by_weight("MUL_MAT", bw(i, "ssm_alpha.weight"));
        t.beta = &r.by_weight("MUL_MAT", bw(i, "ssm_beta.weight"));
        t.conv_hist = &r.named("conv_states_reshaped-" + si);
        t.conv_in = &r.named("conv_input-" + si);
        t.conv_out = &with_leaf(r, "SSM_CONV", bw(i, "ssm_conv1d.weight"));
        t.silu = &r.consumer(*t.conv_out, "SILU");
        t.gdn = &next_op(r, *t.conv_out, "GATED_DELTA_NET");
        t.state_in = &r.src(*t.gdn, 5);
        t.gated = &r.consumer(r.consumer(*t.gate, "SILU"), "MUL");
        t.y = &with_leaf(r, "MUL", bw(i, "ssm_norm.weight"));
    } else {
        t.att = &r.src(*t.out, 1);
    }
    t.mix = &r.by_weight("MUL_MAT", bw(i, "hc_attn_mix.weight"));
    t.written = &r.consumer(reshape_of(r, *t.out), "MUL_MAT");
    t.mid = &r.consumer(*t.mix, "ADD");
    t.l_out = &r.named("l_out-" + si);
    if (b.ffn != Ffn::None) {
        const bool dense = b.ffn == Ffn::Dense;
        t.f_mix = &r.by_weight("MUL_MAT", bw(i, "hc_ffn_mix.weight"));
        t.f_read = &r.by_weight("MUL_MAT", bw(i, "hc_ffn_read.weight"));
        t.f_x = &with_leaf(r, "MUL", bw(i, "ffn_norm.weight"));
        t.up = &r.by_weight("MUL_MAT", bw(i, dense ? "ffn_up.weight" : "ffn_up_shexp.weight"));
        t.act = &next_op(r, *t.up, "SQR");
        t.down = &r.by_weight("MUL_MAT", bw(i, dense ? "ffn_down.weight" : "ffn_down_shexp.weight"));
        if (!dense) {
            t.moe_out = &r.named("ffn_moe_out-" + si);
            t.r_x = &with_leaf(r, "MUL", bw(i, "ffn_routed_norm.weight"));
            t.lat_up = &r.by_weight("MUL_MAT", bw(i, "ffn_latent_up.weight"));
            t.f_sum = &r.consumer(*t.down, "ADD");
            t.moe_read = &r.by_weight("MUL_MAT", bw(i, "hc_moe_read.weight"));
            t.moe_x = &with_leaf(r, "MUL", bw(i, "ffn_pre_exp_norm.weight"));
            t.latent = &r.by_weight("MUL_MAT", bw(i, "ffn_latent_down.weight"));
        }
        t.f_written = &r.consumer(reshape_of(r, dense ? *t.down : *t.f_sum), "MUL_MAT");
    }
    if (i == Dims::blocks - 1) {
        t.h_read = &r.by_weight("MUL_MAT", "hc_head_read.weight");
        t.h_x = &with_leaf(r, "MUL", "output_norm.weight");
        t.logits = &r.named("result_output");
    }
    return t;
}

}  // namespace strata::nano::t3
