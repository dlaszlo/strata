// R4 §4.2 fixes the whole-model oracle at one token per decode. At N>=2
// the reference may use llamafile instead of the single-row BF16 reduction.
// Pack the three full single-row records without recomputing a single value.
#pragma once
#include "trunk_common.hpp"
#include "accept.hpp"

namespace strata::nano::rows {
struct SpanRows {
    static Row pack(const Model& model, const std::string& dir, const std::function<void(uint64_t)>& guard) {
        using acceptance::check;
        using T = t3::Taps;
        const Row in[] = {Row(dir, 2047, guard), Row(dir, 2048, guard), Row(dir, 2049, guard)};
        // Only the two later graphs have the indexer. Use the middle graph
        // for node identity. Never match different graphs by node number.
        Row out(in[1]);
        out.row_ = 2047;
        out.data_.clear();
        for (auto& n : out.nodes_) n.bytes = n.offset = n.hash = 0;
        auto put = [&](const Node& n, const void* src, size_t bytes) {
            auto& dst = out.nodes_.at(n.index);
            if (dst.bytes) {
                check(dst.bytes == bytes && !std::memcmp(out.bytes(dst), src, bytes), "inconsistent shared node");
                return;
            }
            check(bytes && bytes <= Row::kMaxRowBytes - out.data_.size(), "joined row too large");
            dst.offset = out.data_.size();
            dst.bytes = bytes;
            auto p = static_cast<const uint8_t*>(src);
            out.data_.insert(out.data_.end(), p, p + bytes);
        };
        auto stack = [&](auto get, int first = 0) {
            const auto& n = get(1);
            std::vector<uint8_t> v(n.bytes * 3);
            for (int j = first; j < 3; ++j) {
                const auto& src = get(j);
                check(src.type == n.type && src.op == n.op && src.bytes == n.bytes, "inconsistent " + n.name);
                std::memcpy(v.data() + j * n.bytes, in[j].bytes(src), n.bytes);
            }
            put(n, v.data(), v.size());
        };
        for (const auto& b : model.blocks()) {
            const T t[] = {t3::taps(in[0], b), t3::taps(in[1], b), t3::taps(in[2], b)};
            for (auto ptr : {&T::s_in, &T::a_read, &T::a_x, &T::q, &T::k, &T::v, &T::gate, &T::alpha, &T::beta,
                             &T::conv_out, &T::silu, &T::gated, &T::y, &T::att, &T::out, &T::mix, &T::written,
                             &T::mid, &T::f_mix, &T::f_read, &T::f_x, &T::up, &T::act, &T::down, &T::moe_out,
                             &T::r_x, &T::lat_up, &T::f_sum, &T::f_written, &T::moe_read, &T::moe_x, &T::latent,
                             &T::l_out, &T::h_read, &T::h_x, &T::logits}) {
                if (t[1].*ptr) stack([&](int j) -> const Node& {
                    check(t[j].*ptr != nullptr, "missing span tap");
                    return *(t[j].*ptr);
                });
            }
            const auto id = std::to_string(b.index);
            if (b.mixer == Mixer::Recurrent) {
                for (auto ptr : {&T::conv_hist, &T::state_in})
                    put(*(t[1].*ptr), in[0].bytes(*(t[0].*ptr)), (t[0].*ptr)->bytes);
                constexpr int state = 24 * 128 * 128, width = 16896;
                std::vector<float> g(3 * 9216 + state), conv(width * 6);
                for (int j = 0; j < 3; ++j) {
                    check(t[j].gdn->bytes == (9216 + state) * 4 && t[j].conv_in->bytes == width * 4 * 4,
                          "unexpected recurrent shape");
                    const float* p = in[j].f32(*t[j].gdn);
                    std::copy_n(p, j == 2 ? 9216 + state : 9216, g.data() + j * 9216);
                    if (j < 2)
                        check(t[j + 1].state_in->bytes == state * 4 &&
                              !std::memcmp(p + 9216, in[j + 1].f32(*t[j + 1].state_in), state * 4), "nonadjacent state");
                    const float* x = in[j].f32(*t[j].conv_in);
                    for (int c = 0; c < width; ++c) {
                        auto* y = conv.data() + c * 6 + j;
                        if (j) check(!std::memcmp(y, x + c * 4, 12), "nonadjacent conv");
                        std::copy_n(x + c * 4, 4, y);
                    }
                }
                put(*t[1].gdn, g.data(), g.size() * 4);
                put(*t[1].conv_in, conv.data(), conv.size() * 4);
            } else {
                for (auto w : {b.attn_q, b.idx_attn_k, b.idx_attn_q_b, b.idx_proj})
                    stack([&](int j) -> const Node& { return in[j].by_weight("MUL_MAT", w->name); },
                          w == b.idx_attn_q_b || w == b.idx_proj ? 1 : 0);
                auto top = [&](int j) -> const Node& { return in[j].named("indexer_top_k-" + id); };
                stack(top, 1);
                stack([&](int j) -> const Node& { return in[j].named("indexer_score-" + id); }, 1);
                stack([&](int j) -> const Node& { return t3::next_op(in[j], top(j), "TOP_K_MASK"); }, 1);
                for (auto key : {"cache_k_l", "cache_v_l", "cache_idx_k_l"}) {
                    const auto name = std::string(key) + id + " (view)";
                    const auto& n = in[2].named(name);
                    for (int j : {0, 1}) {
                        const auto& earlier = in[j].named(name);
                        check(earlier.bytes == n.bytes && !std::memcmp(in[j].bytes(earlier), in[2].bytes(n),
                              n.bytes / 4096 * (2048 + j)), "cache prefix changed");
                    }
                    put(in[1].named(name), in[2].bytes(n), n.bytes);
                }
            }
            if (t[1].moe_out) {
                for (auto key : {"ffn_moe_probs-", "ffn_moe_probs_biased-", "ffn_moe_topk-",
                                 "ffn_moe_weights_scaled-", "ffn_moe_down-"})
                    stack([&](int j) -> const Node& { return in[j].named(key + id); });
                for (int depth : {1, 2}) stack([&](int j) -> const Node& {
                    const auto& lg = in[j].src(in[j].named("ffn_moe_probs-" + id), 0);
                    return depth == 1 ? lg : in[j].src(lg, 1);
                });
            }
        }
        return out;
    }
};
} // namespace strata::nano::rows
