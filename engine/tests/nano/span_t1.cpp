// R4 T1, consecutive single-position recordings across the first indexed position.
// Replay each operator with recorded inputs, never with a preceding test's
// approximate result. nano-experts-t1 separately checks the raw expert records.
#include "accept.hpp"
#include "attn_common.hpp"
#include "experts_card.hpp"
#include "router.hpp"
#include "trunk_card_t1.hpp"
#include "span_rows.hpp"

namespace {
using namespace strata::nano;
using acceptance::check;
using rows::Node;
using rows::Row;
constexpr int cap = 4096;
int checks = 0, differences = 0;
void compare(int block, const std::string& stage, const void* got, const void* want, size_t bytes) {
    check(got && want && bytes, "empty comparison");
    ++checks;
    if (!std::memcmp(got, want, bytes)) return;
    if (++differences <= 36) {
        const auto* a = static_cast<const uint8_t*>(got);
        const auto* b = static_cast<const uint8_t*>(want);
        size_t k = 0;
        while (a[k] == b[k]) ++k;
        std::fprintf(stderr, "block %d %s first byte %zu/%zu: %02x vs %02x\n", block, stage.c_str(), k, bytes, a[k], b[k]);
    }
}

template<int R, int start>
struct Span {
    static void shape(const Node& n, const std::string& type, int width, int rows = R) {
        check(n.type == type && n.bytes == size_t(width) * rows * rows::type_size(type),
              "unexpected " + n.name + " width or type");
    }

    void validate(const t3::Taps& t, const Block& b) {
        auto matrix = [](const Node* n, int width) { shape(*n, "f32", width); };
        for (auto* n : {t.s_in, t.mix, t.written, t.mid, t.l_out}) matrix(n, 9216);
        for (auto* n : {t.a_read, t.a_x, t.out}) matrix(n, 3072);
        if (b.mixer == Mixer::Recurrent) {
            shape(*t.conv_hist, "f32", 16896 * 3, 1);
            shape(*t.conv_in, "f32", 16896, R + 3);
            shape(*t.state_in, "f32", 24 * 128 * 128, 1);
            shape(*t.gdn, "f32", 24 * 128 * 128 + R * 9216, 1);
            matrix(t.conv_out, 16896);
            matrix(t.silu, 16896);
            matrix(t.gated, 1536);
            matrix(t.y, 1536);
        }
        if (b.ffn != Ffn::None) {
            for (auto* n : {t.f_mix, t.f_written}) matrix(n, 9216);
            for (auto* n : {t.f_read, t.f_x, t.down}) matrix(n, 3072);
            const int hidden = b.ffn == Ffn::Dense ? 12288 : 4096;
            matrix(t.up, hidden);
            matrix(t.act, hidden);
            if (b.ffn != Ffn::Dense) {
                for (auto* n : {t.moe_out, t.r_x, t.latent}) matrix(n, 768);
                for (auto* n : {t.lat_up, t.f_sum, t.moe_read, t.moe_x}) matrix(n, 3072);
            }
        }
        if (t.logits) { matrix(t.h_x, 3072); matrix(t.logits, Dims::vocab); }
    }

    void route(const Row& r, const Block& b, t3::Weights& wt, xp::card::Card& c) {
        int i = b.index;
        const auto name = std::to_string(i);
        const auto& pr = r.named("ffn_moe_probs-" + name);
        const auto& lg = r.src(pr, 0);
        const auto& x = r.src(lg, 1); // F32 router input, before BF16 rounding of the latent projection
        const auto& sel = r.named("ffn_moe_probs_biased-" + name);
        const auto& tk = r.named("ffn_moe_topk-" + name);
        const auto& w = r.named("ffn_moe_weights_scaled-" + name);
        const auto& down = r.named("ffn_moe_down-" + name);
        const auto& sum = r.named("ffn_moe_out-" + name);
        shape(x, "f32", 3072);
        for (auto* n : {&pr, &lg, &sel}) shape(*n, "f32", 512);
        shape(tk, "i32", 10);
        shape(w, "f32", 10);
        shape(down, "f32", 7680);
        shape(sum, "f32", 768);
        const float* W = wt.f32(b.router->name);
        const float* bias = wt.f32(b.router_bias->name);
        float logits[R * 512], probs[R * 512], scores[R * 512], weights[R * 10], out[R * 768];
        int32_t picks[R * 10], ties[R];
        const auto* ids = reinterpret_cast<const int32_t*>(r.bytes(tk));
        for (int j = 0; j < R * 10; ++j) check(ids[j] >= 0 && ids[j] < 512, "invalid expert ID");
        auto verify = [&](const std::string& label) {
            compare(i, label + " logits", logits, r.bytes(lg), lg.bytes);
            compare(i, label + " sigmoid", probs, r.bytes(pr), pr.bytes);
            compare(i, label + " scores", scores, r.bytes(sel), sel.bytes);
            compare(i, label + " ranks", picks, ids, tk.bytes);
            compare(i, label + " weights", weights, r.bytes(w), w.bytes);
            compare(i, label + " sum", out, r.bytes(sum), sum.bytes);
        };
        for (int j = 0; j < R; ++j) {
            router::route(W, bias, r.f32(x) + j * 3072, logits + j * 512, probs + j * 512,
                          scores + j * 512, picks + j * 10, weights + j * 10);
            router::combine(r.f32(down) + j * 7680, r.f32(w) + j * 10, out + j * 768);
        }
        verify("router host");
        c.route(W, bias, r.f32(x), R, logits, probs, scores, picks, weights, ties);
        router::replay_ties(R, probs, scores, picks, weights, ties);
        const auto* d = r.f32(down);
        c.combine(ids, R, r.f32(w), d, d, d, out);
        verify("router card");
    }

    void attention(const Row& r, const Block& b, t3::Weights& wt, const t3::Taps& t, int dev) {
        using namespace attn;
        using namespace attn::test;
        const auto name = std::to_string(b.index);
        auto u16 = [&](const Tensor* tensor) {
            const auto* p = wt.bf16(tensor->name);
            return std::vector<uint16_t>(p, p + tensor->bytes / 2);
        };
        auto f32 = [&](const Tensor* tensor) {
            const auto* p = wt.f32(tensor->name);
            return std::vector<float>(p, p + tensor->bytes / 4);
        };
        HostWeights w{u16(b.attn_q), u16(b.attn_k), u16(b.attn_v), u16(b.idx_attn_k), u16(b.idx_attn_q_b),
                      u16(b.attn_output), f32(b.idx_proj), f32(b.idx_q_norm), f32(b.idx_q_norm_b),
                      f32(b.idx_k_norm), f32(b.idx_k_norm_b), 1.f / std::sqrt(512.f), 1e-6f, 1e-6f};
        const auto& q = r.by_weight("MUL_MAT", b.attn_q->name);
        const auto& ik = r.by_weight("MUL_MAT", b.idx_attn_k->name);
        const auto& iq = r.by_weight("MUL_MAT", b.idx_attn_q_b->name);
        const auto& proj = r.by_weight("MUL_MAT", b.idx_proj->name);
        const auto& scores = r.named("indexer_score-" + name);
        const auto& top = r.named("indexer_top_k-" + name);
        const auto& mask = t3::next_op(r, top, "TOP_K_MASK");
        shape(scores, "f32", 2304);
        shape(mask, "f16", 2304);
        shape(top, "i32", 2048);
        auto cache = [&](const char* key, int width) {
            const auto& n = r.named(std::string(key) + name + " (view)");
            shape(n, "f16", width, cap);
            check(n.op == "SET_ROWS", "missing cache update");
            return reinterpret_cast<const uint16_t*>(r.bytes(n));
        };
        const auto* k = cache("cache_k_l", kHead);
        const auto* v = cache("cache_v_l", kHead);
        const auto* index = cache("cache_idx_k_l", kIdxHead);
        HostHistory h(cap);
        std::copy_n(k, start * kHead, h.k.data());
        std::copy_n(v, start * kHead, h.v.data());
        std::copy_n(index, start * kIdxHead, h.ik.data());
        Card c(dev, w, cap, 4);
        c.set_history(h, start);
        // Seed only the old prefix. One call must cross the selection boundary.
        int off = 0;
        for (int count : (R == 3 ? std::vector<int>{3} : std::vector<int>{3, 4, 2})) {
            c.run(r.f32(*t.a_x) + off * kWidth, start + off, count, Options{});
            auto block = [&](const float* got, const Node& n, int width) {
                shape(n, "f32", width);
                // A plain 2047 single-token graph has no index query or head weights.
                int skip = R == 3 && (&n == &iq || &n == &proj) ? 1 : 0;
                compare(b.index, n.name, dev_read(got + skip * width, (count - skip) * width).data(),
                        r.f32(n) + (off + skip) * width, (count - skip) * width * 4);
            };
            block(c.s.q, q, kQRows);
            block(c.s.ikraw, ik, kIdxHead);
            block(c.s.att, *t.att, kQRows);
            block(c.y, *t.out, kWidth);
            auto appended = [&](const char* what, const uint16_t* got, const uint16_t* want, int width) {
                size_t p = size_t(start + off) * width;
                compare(b.index, what, dev_read(got + p, count * width).data(), want + p, count * width * 2);
            };
            appended("K", c.h.k, k, kHead);
            appended("V", c.h.v, v, kHead);
            appended("index K", c.h.ik, index, kIdxHead);
            if (start + off + count > kTopK) {
                block(c.s.iq, iq, kIdxQRows);
                block(c.s.hw_raw, proj, kIdxHeads);
            }
            for (int j = 0; j < count; ++j) {
                const int pos = off + j;
                const int visible = start + pos + 1;
                std::vector<uint16_t> expected(2304, 0xfc00);
                if (visible <= kTopK) {
                    if (R == 3) continue;  // no recorded TOP_K_MASK until position 2048
                    std::fill_n(expected.begin(), visible, 0);
                } else {
                    compare(b.index, "index scores", dev_read(c.s.scores + j * c.s.stride, 2304).data(),
                            r.f32(scores) + pos * 2304, 2304 * 4);
                    const auto* a = reinterpret_cast<const int32_t*>(r.bytes(top)) + pos * kTopK;
                    std::vector<int32_t> sorted(a, a + kTopK);
                    std::sort(sorted.begin(), sorted.end());
                    const auto selected = dev_read(c.s.sel + j * kTopK, kTopK);
                    compare(b.index, "selected set", selected.data(), sorted.data(), kTopK * 4);
                    for (int index : selected) {
                        check(index >= 0 && index < visible, "selected future or invalid history row");
                        expected[index] = 0;
                    }
                }
                compare(b.index, "causal mask", expected.data(), r.bytes(mask) + pos * 2304 * 2, 2304 * 2);
            }
            off += count;
        }
    }

    // Distinguish an input flushed too early from a half-ULP tie rounded to
    // BF16 zero. Scale the rounded values back to the normal F32 range.
    void edge_cases(TrunkCard& card) {
        constexpr int width = 3072, n = 32;
        const uint32_t bits[] = {0, 0x80000000u, 1, 0x80000001u, 0x7fff, 0x8000, 0x8001, 0x80008000u, 0x80008001u};
        std::vector<uint16_t> matrix(n * width);
        std::vector<float> input(R * width), result(R * n), expected(R * n);
        for (int i = 0; i < n; ++i) matrix[i * width + i] = ref::to_bf16(0x1p120f);
        for (int j = 0; j < R; ++j) {
            float* row = input.data() + j * width;
            for (int i = 0; i < n; ++i) std::memcpy(row + i, bits + (i + j) % std::size(bits), 4);
            ref::gemv_bf16(matrix.data(), n, width, row, expected.data() + j * n);
        }
        check(expected[5] == 0.f && expected[6] > 0.f && expected[8] < 0.f, "BF16 boundary fixture");
        auto* w = static_cast<uint16_t*>(card.alloc(matrix.size() * 2));
        auto* x = static_cast<float*>(card.alloc(input.size() * 4));
        auto* y = static_cast<float*>(card.alloc(result.size() * 4));
        card.put(w, matrix.data(), matrix.size() * 2);
        card.put(x, input.data(), input.size() * 4);
        card.output_from_x(x, w, n, y, n, R);
        card.sync();
        card.get(result.data(), y, result.size() * 4);
        compare(-1, "BF16 rounding", result.data(), expected.data(), result.size() * 4);
        card.free(y);
        card.free(x);
        card.free(w);

        constexpr int count = 2305;
        std::vector<float> zeros(count, 0.f);
        std::vector<uint8_t> member(count), want(count);
        std::vector<int32_t> top(attn::kTopK);
        select::indexer_topk_oracle(zeros.data(), count, attn::kTopK, top.data());
        for (int id : top) want[id] = 1;
        auto* scores = static_cast<float*>(card.alloc(count * 4));
        auto* selection = static_cast<uint8_t*>(card.alloc(count));
        card.put(scores, zeros.data(), count * 4);
        const char* err = nullptr;
        if (!attn::replay_partial_sort(scores, count, attn::kTopK, selection, nullptr, &err))
            throw std::runtime_error(err);
        card.sync();
        card.get(member.data(), selection, count);
        compare(-1, "all zero scores", member.data(), want.data(), count);
        card.free(selection);
        card.free(scores);
    }

    void replay(const Row& r, const Model& model, int device) {
        t3::Weights wt(model);
        card::Trunk trunk(device, -1, model, wt, TrunkConfig{}, R);
        edge_cases(trunk.card());
        xp::card::Card experts(device, 0, 1, 1, R);
        std::vector<xp::Home> homes(xp::kExperts, xp::make_home(xp::Place::Host, 0));
        experts.set_homes(homes.data());
        int rec = 0, att = 0, routed_blocks = 0, output = 0;
        trunk.on_plain = [](int i, const char* stage, const char* what, size_t first, size_t diff, size_t n, float, float) {
            ++checks;
            if (diff && ++differences <= 36)
                std::fprintf(stderr, "block %d %s %s first word %zu, %zu/%zu differ\n", i, stage, what, first, diff, n);
        };
        for (const auto& b : model.blocks()) {
            t3::require_floor(2 * kGiB, "before block");
            auto t = t3::taps(r, b);
            validate(t, b);
            if (b.mixer == Mixer::Attention) {
                attention(r, b, wt, t, device);
                ++att;
            } else ++rec;
            if (t.moe_out) {
                route(r, b, wt, experts);
                ++routed_blocks;
            }
            trunk.t1_block(r, b, t, [&](int block, const char* stage, const char* what, const float* got,
                                        const Node& n, size_t count) {
                check(n.type == "f32" && (!count || count * 4 == n.bytes), "bad comparison size");
                compare(block, std::string(stage) + " " + what, got, r.bytes(n), n.bytes);
                output += &n == t.logits;
            });
        }
        check(rec == 32 && att == 8 && routed_blocks == 28 && output == 1, "incomplete block coverage");
        std::printf("T1 span device %d: 40 blocks, 28 routed, 8 attention, %d output rows\n", device, R);
    }
};
} // namespace

int main(int argc, char** argv) try {
    bool batch = argc == 4 && std::string(argv[3]) == "--batch-diagnostic";
    if (argc != 3 && !batch) throw std::invalid_argument("usage: nano-span-t1 GGUF ROWS_DIR [--batch-diagnostic]");
    acceptance::Segment segment(8);
    Model m(argv[1]);
    std::map<std::string, std::string> meta;
    std::ifstream in(std::string(argv[2]) + "/meta.txt");
    std::string line;
    while (std::getline(in, line)) {
        const auto tab = line.find('\t');
        if (tab != std::string::npos) meta.emplace(line.substr(0, tab), line.substr(tab + 1));
    }
    check(meta["complete"] == "1" && meta["ctx"] == "4096" && meta["threads"] == "1" &&
          (batch ? meta["span"] == "2044-2052" : meta["ubatch"] == "1") &&
          meta["model_file"] == std::filesystem::path(argv[1]).filename().string() &&
          meta["model_bytes"] == std::to_string(std::filesystem::file_size(argv[1])), "wrong span recording");
    auto guard = [](uint64_t bytes) { t3::require_floor(bytes + 3 * kGiB, "before span"); };
    if (batch) {
        Row r(argv[2], 2044, guard);
        for (int d : {0, 1}) Span<9, 2044>{}.replay(r, m, d);
        std::printf("T1 batch diagnostic 2044..2052: %d checks, %d differences\n", checks, differences);
        return differences ? 1 : 0;
    }
    const Row r = rows::SpanRows::pack(m, argv[2], guard);
    for (int d : {0, 1}) Span<3, 2047>{}.replay(r, m, d);
    std::puts("T1 span fixtures: BF16 rounding and all-zero selection on both cards");
    std::printf("T1 span 2047..2049: %d checks, %d differences\n", checks, differences);
    return differences ? 1 : 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "T1 span INCOMPLETE: %s\n", e.what());
    return 2;
}
