// The card side of Nano's trunk (plan step 3): weights of a block on a card, scratch for a span of rows, and the
// launches of trunk.hpp's kernel sequence. Host code; the kernels are in trunk_kernels.cuh and trunk_card.cu.
#pragma once

#include "trunk.hpp"

#include <cstdint>
#include <functional>
#include <stdexcept>
#include <string>
#include <vector>

namespace strata::nano {

// Optional device outputs of the intermediate results of a block (test T1). Any pointer may be null.
struct BlockDebug {
    float *a = nullptr, *x = nullptr;                                            // attention read: R x 3072
    float *conv = nullptr, *silu = nullptr, *attn = nullptr, *gated = nullptr;   // recurrent mixer traces
    float *out = nullptr, *mixed = nullptr, *written = nullptr;                  // output projection and write
    float *f_a = nullptr, *f_x = nullptr, *up = nullptr, *act = nullptr, *down = nullptr;
    float *r_x = nullptr, *lat_up = nullptr, *f = nullptr, *f_mixed = nullptr, *f_written = nullptr;
    float *m_a = nullptr, *m_x = nullptr;                                         // the experts' input
};

// The recurrent state of one block on the card: 16,896 x 3 conv history and 24 x 64 x 128 state, both F32.
struct RecState {
    float* conv = nullptr;
    float* state = nullptr;
    // Optional (a verify pass, verify.hpp): where TrunkCard::recurrent also keeps the conv history and the state after
    // every row but the last (R - 1 copies of 16,896 x 3 and 24 x 64 x 128 F32). Not owned; null: not kept.
    float* conv_rows = nullptr;
    float* state_rows = nullptr;
};

class TrunkCard {
public:
    // `max_rows`: the largest span one call takes (products run in launches of at most 8 rows)
    TrunkCard(int device, const TrunkConfig& cfg, int max_rows);
    ~TrunkCard();
    TrunkCard(const TrunkCard&) = delete;
    TrunkCard& operator=(const TrunkCard&) = delete;

    // a tensor's bytes on the host, by name (called with the size the binding expects)
    using Fetch = std::function<const uint8_t*(const std::string& name, uint64_t bytes)>;
    // copies one block's trunk to the card; the down matrices are stored by column
    DevBlock upload(const Model& m, int block, const Fetch& fetch);
    void release(DevBlock& b);
    RecState new_state();   // zeroed
    void release(RecState& s);

    // One block for R rows. s_in: R x 9216 streams in; s_out: R x 9216 out (not aliasing s_in). Routed blocks need
    // the experts' weighted sum `moe_sum` (R x 768, the oracle's ffn_moe_out) and may return the experts' latent
    // input (R x 768); attention blocks need the attention mixer's projected output `att` (R x 3072: step 4 owns the
    // attention mixer up to and including its output projection, this class the stream write after it).
    // Recurrent blocks need `st`.
    void block(const DevBlock& b, RecState* st, const float* s_in, float* s_out, int R, const float* moe_sum,
               const float* att, float* latent, BlockDebug* dbg = nullptr);

    // the kernels one by one (T1 replays them on recorded inputs)
    void proj(const DevBlock& b, const float* s_in, float* proj, int R, BlockDebug* dbg);        // proj: R x 18528
    void recurrent(const DevBlock& b, RecState& st, const float* proj, float* y, int R, BlockDebug* dbg);
    void out_write(const DevBlock& b, const float* in, const float* s_in, float* s_out, int R, BlockDebug* dbg);
    void stream_write(const DevBlock& b, const float* f, const float* s_in, float* s_out, int R, BlockDebug* dbg);
    void ffn_up(const DevBlock& b, const float* s_mid, int R, BlockDebug* dbg);   // into act_bf16()
    void ffn_down(const DevBlock& b, const float* s_mid, float* s_out, float* d, int R, BlockDebug* dbg);  // s_out or d
    void routed_tail(const DevBlock& b, const float* moe_sum, const float* d, const float* s_mid, float* s_out, int R,
                     BlockDebug* dbg);
    void moe_in(const DevBlock& b, const float* s_in, float* latent, int R, BlockDebug* dbg);
    // Step 6 (the joined token): moe_in that also returns the normalised F32 routed input x_moe (R x 3072), the
    // router's input, as a regular output; and the attention block's normalised stream read x (hc_attn_read and
    // attn_norm, R x 3072 F32), the attention mixer's input, in one kernel of its own.
    void moe_in(const DevBlock& b, const float* s_in, float* latent, float* x_moe, int R);
    void read_norm(const DevBlock& b, const float* s_in, float* x, int R);
    // the BF16 activations the up product writes and the down product reads (R x 12288)
    uint16_t* act_bf16() { return actb_; }

    // Output step for `rows` rows of the output matrix `w` (row-major, rows x 3072): from the last block's streams
    // (head read and norm in the prologue; x_out gets the normalised input, R x 3072) or from a given input x.
    void output_from_streams(const float* head_read, const float* out_norm, const float* l_out, const uint16_t* w,
                             int rows, float* logits, long long ls, int R, float* x_out);
    void output_from_x(const float* x, const uint16_t* w, int rows, float* logits, long long ls, int R);

    // device helpers
    void* alloc(uint64_t bytes);   // checks the card's free memory first (a margin of 256 MiB stays free)
    void free(void* p);
    void put(void* dst, const void* src, uint64_t bytes);
    void get(void* dst, const void* src, uint64_t bytes);
    void sync();
    int device() const { return dev_; }
    const TrunkConfig& config() const { return cfg_; }
    void set_config(const TrunkConfig& c) {
        if (const std::string why = c.invalid(); !why.empty()) throw std::runtime_error("trunk config: " + why);
        cfg_ = c;
    }

    // The stream every launch of this class goes to (a cudaStream_t; nullptr, the default: the legacy stream). The
    // joined token's graph is captured from a stream of its own. sync() still waits for the whole device.
    void set_stream(void* s) { stream_ = s; }
    void* stream() const { return stream_; }
    int sms() const { return sms_; }
    unsigned long long* norm_counter() const { return counters_; }   // device: the norms' sequential redos

    // counters: kernel launches since the last reset; norm sums redone in the oracle's order; down outputs that
    // came out +-0 and were computed again densely
    unsigned long long launches() const { return launches_; }
    void reset_launches() { launches_ = 0; }
    unsigned long long norm_redos();
    unsigned long long down_redos();

private:
    int dev_;
    TrunkConfig cfg_;
    int max_rows_;
    int sms_ = 0;
    unsigned long long launches_ = 0;
    void* stream_ = nullptr;
    float *proj_ = nullptr, *y_ = nullptr, *mid_ = nullptr, *d_ = nullptr, *part_ = nullptr;
    uint16_t* actb_ = nullptr;
    unsigned* tickets_ = nullptr;
    unsigned long long* counters_ = nullptr;   // [0] norm redos, [1] down redos
    friend struct TrunkLaunch;
};

}  // namespace strata::nano
