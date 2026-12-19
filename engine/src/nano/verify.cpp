// Verify rows (verify.hpp): the prompt reader's short pass with every row's logits, and the rollback from the
// recurrent kernel's per-row copies.
#include "verify.hpp"

#include "join_parts.hpp"
#include "memory.hpp"
#include "trunk_card.hpp"

#include <cuda_runtime.h>

#include <stdexcept>
#include <string>
#include <vector>

namespace strata::nano::verify {
namespace {

constexpr uint64_t kConvFloats = 16896ull * 3, kStateFloats = 24ull * 64 * 128;
constexpr int kRec = 32;

void check(cudaError_t e, const char* what) {
    if (e != cudaSuccess) throw std::runtime_error(std::string("verify: ") + what + ": " + cudaGetErrorString(e));
}

prompt::Options reader_options(int max_rows) {
    prompt::Options o;
    o.path = prompt::Path::Short;
    o.short_max = max_rows;
    o.medium_max = max_rows;
    o.all_logits = true;
    return o;
}

}  // namespace

struct Rows::Impl {
    join::Session& session;
    join::Parts P;
    int max_rows;
    prompt::Reader reader;
    std::vector<float*> conv_rows, state_rows;   // per recurrent block: (max_rows - 1) copies each
    int p0 = -1, n = 0;                          // the last pass (n = 0: none to keep)
    Stats st;

    Impl(join::Session& s, int rows) : session(s), P(s.parts()), max_rows(rows), reader(s, reader_options(rows)) {
        if (rows < 2 || rows > 8) throw std::invalid_argument("verify: max_rows must be in 2..8");
        const uint64_t copies = uint64_t(rows - 1);
        try {
            for (int i = 0; i < kRec; ++i) {
                conv_rows.push_back(static_cast<float*>(P.card->alloc(copies * kConvFloats * 4)));
                state_rows.push_back(static_cast<float*>(P.card->alloc(copies * kStateFloats * 4)));
            }
        } catch (...) {
            release();
            throw;
        }
    }
    ~Impl() { release(); }
    void release() {
        try { P.card->sync(); } catch (...) {}
        for (float* p : conv_rows) P.card->free(p);
        for (float* p : state_rows) P.card->free(p);
        conv_rows.clear();
        state_rows.clear();
    }

    // the per-row copies are wanted only inside this class's own pass: set for it, cleared on every way out
    struct Attach {
        Impl& v;
        explicit Attach(Impl& x) : v(x) {
            for (int i = 0; i < kRec; ++i) {
                v.P.rec[i].conv_rows = v.conv_rows[size_t(i)];
                v.P.rec[i].state_rows = v.state_rows[size_t(i)];
            }
        }
        ~Attach() {
            for (int i = 0; i < kRec; ++i) {
                v.P.rec[i].conv_rows = nullptr;
                v.P.rec[i].state_rows = nullptr;
            }
        }
    };

    void pass(const int* tokens, int rows, float* logits, const prompt::Probe& probe) {
        if (rows < 1 || rows > max_rows) throw std::invalid_argument("verify: rows out of range");
        if (!logits) throw std::invalid_argument("verify: a pass needs its logits");
        n = 0;
        const int p = *P.pos;
        {
            Attach a(*this);
            reader.read(tokens, rows, logits, probe);
        }
        p0 = p;
        n = rows;
        ++st.passes;
        st.rows += uint64_t(rows);
    }

    void keep(int k) {
        if (n == 0) throw std::logic_error("verify: no pass to keep rows of");
        if (k < 1 || k > n) throw std::invalid_argument("verify: keep out of range");
        if (*P.broken || *P.pos != p0 + n) throw std::logic_error("verify: the session moved since the pass");
        const int rows = n;
        n = 0;   // once per pass
        st.kept += uint64_t(k);
        if (k == rows) {   // direct commit: the live states are row n - 1's already
            ++st.full;
            return;
        }
        *P.broken = true;   // until every copy succeeded
        check(cudaSetDevice(P.device), "cudaSetDevice");
        check(cudaDeviceSynchronize(), "sync");
        for (int i = 0; i < kRec; ++i) {
            check(cudaMemcpy(P.rec[i].conv, conv_rows[size_t(i)] + uint64_t(k - 1) * kConvFloats, kConvFloats * 4,
                             cudaMemcpyDeviceToDevice), "conv rollback");
            check(cudaMemcpy(P.rec[i].state, state_rows[size_t(i)] + uint64_t(k - 1) * kStateFloats, kStateFloats * 4,
                             cudaMemcpyDeviceToDevice), "state rollback");
        }
        check(cudaDeviceSynchronize(), "sync");
        *P.pos = p0 + k;   // history rows past it are stale: the next step or pass writes each before it is read
        *P.broken = false;
        ++st.rollbacks;
    }
};

Rows::Rows(join::Session& s, int max_rows) : impl_(std::make_unique<Impl>(s, max_rows)) {}
Rows::~Rows() = default;
void Rows::pass(const int* tokens, int n, float* logits, const prompt::Probe& probe) { impl_->pass(tokens, n, logits, probe); }
void Rows::keep(int k) { impl_->keep(k); }
int Rows::max_rows() const { return impl_->max_rows; }
Rows::Stats Rows::stats() const { return impl_->st; }

}  // namespace strata::nano::verify
