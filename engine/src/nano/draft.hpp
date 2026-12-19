// Drafting from the context at a fixed depth (plan R4 step 8, section 8 option 2): the generation loop of serve.hpp
// (run_request) stays as it is, one select() per generated token on that token's logits; this class answers its
// advance() calls from verify windows. Host only; no CUDA, no model.
//
// advance(t): the chosen token t is the next input. When the open window's next row is t, that row was evaluated
// already and its logits are returned without any card work. Otherwise the window ends (the rows already confirmed
// are kept, the rest rolled back), the proposer is asked for up to `depth` tokens that may follow t, and a new window
// [t, d1 .. dk] goes through one verify pass; its row 0 answers this call, rows 1.. answer the next calls while the
// sampler keeps choosing the proposed tokens. With no proposal t takes a plain step.
//
// So the sampler sees for every generated token exactly the logits a plain step gives (the verify rows are
// bit-identical to steps, T4), and draws once per generated token, never for a proposal it does not reach: the token
// sequence and the generator's progression equal those of plain decoding with the same seed (T9 with drafting).
//
// Window bounds: at most `left` rows (each row gives the logits of one more generated token), at most the context
// capacity, and never past the next checkpoint multiple (serve.hpp takes a checkpoint there, and the session must stand
// at it: a window ends exactly at the multiple, so a fully used window needs no rollback for it). settle() brings the
// session to the logical position (the confirmed rows); checkpoint_at() and finish() call it.
//
// Core (the session side):
//   const float* step(int token)               one row at position(), its logits; advances by 1
//   const float* pass(const int* rows, int n)  n rows at position(), n x vocab logits; advances by n
//   void keep(int k)                           keeps rows [0, k) of the last pass (1 <= k <= n)
//   int position() const
// Proposer (the context the proposals come from):
//   void append(const int* tokens, int n)      the tokens that became inputs, in order
//   int propose(int max_k, int* out)           up to max_k tokens that may follow; how many
//   void reset()
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace strata::nano::draft {

struct Counters {
    std::uint64_t offered = 0;    // proposals sent through verify passes
    std::uint64_t accepted = 0;   // proposals whose rows answered an advance (the sampler chose them)
    std::uint64_t passes = 0, steps = 0, rollbacks = 0, full = 0;
};

template <class Core, class Proposer>
class Window {
public:
    Window(Core& core, Proposer& proposer, int depth, int vocab, int capacity, int every)
        : core_(core), prop_(proposer), depth_(depth), vocab_(vocab), capacity_(capacity), every_(every) {
        if (depth < 1 || depth > 7) throw std::invalid_argument("draft depth must be in 1..7");
        if (capacity < 1 || every < 1) throw std::invalid_argument("draft window bounds must be positive");
    }

    // A new request starts: `context` is what the session's state stands for (the proposer is rebuilt from it unless it
    // already holds exactly these tokens).
    void begin(const std::vector<int>& context) {
        if (open_) throw std::logic_error("draft: a window is still open at the start of a request");
        if (lost_ || context != fed_) {
            lost_ = false;
            prop_.reset();
            fed_ = context;
            if (!fed_.empty()) prop_.append(fed_.data(), int(fed_.size()));
        }
        request_ = Counters{};
    }
    // prompt rows the session read (in order, right after begin or earlier prompt rows)
    void prompt(const int* tokens, int n) {
        if (open_) throw std::logic_error("draft: prompt rows while a window is open");
        feed(tokens, n);
    }

    const float* advance(int token, int left) {
        if (open_ && cursor_ < n_ && rows_[size_t(cursor_)] == token) {   // a proposal the sampler chose
            feed(&token, 1);
            ++request_.accepted;
            ++total_.accepted;
            ++cursor_;
            const float* l = logits_ + size_t(cursor_ - 1) * size_t(vocab_);
            if (cursor_ == n_) close();
            return l;
        }
        settle();
        const int p = core_.position();
        int k = std::min(depth_, left - 1);                     // each row gives one generated token's logits
        k = std::min(k, capacity_ - p - 1);                     // rows p .. p + k inside the context
        k = std::min(k, int((std::int64_t(p) / every_ + 1) * every_ - p) - 1);   // up to the next checkpoint multiple
        feed(&token, 1);
        int got = 0;
        if (k > 0) {
            proposal_.resize(size_t(k));
            got = std::clamp(prop_.propose(k, proposal_.data()), 0, k);
        }
        if (got == 0) {
            ++request_.steps;
            ++total_.steps;
            return core_.step(token);
        }
        rows_.assign(1, token);
        rows_.insert(rows_.end(), proposal_.begin(), proposal_.begin() + got);
        n_ = got + 1;
        logits_ = core_.pass(rows_.data(), n_);
        open_ = true;
        cursor_ = 1;
        request_.offered += std::uint64_t(got);
        total_.offered += std::uint64_t(got);
        ++request_.passes;
        ++total_.passes;
        return logits_;
    }

    // The session back at the logical position: the confirmed rows of an open window kept, the rest rolled back.
    void settle() {
        if (!open_) return;
        const int keep = cursor_;
        open_ = false;
        core_.keep(keep);
        if (keep < n_) {
            ++request_.rollbacks;
            ++total_.rollbacks;
        }
    }
    // A failed request: the session's state is unusable; nothing is kept (the next begin() rebuilds the proposer).
    void abandon() {
        open_ = false;
        lost_ = true;   // begin() rebuilds the proposer
    }

    const Counters& request() const { return request_; }
    const Counters& total() const { return total_; }
    bool open() const { return open_; }
    int depth() const { return depth_; }

private:
    void feed(const int* tokens, int n) {
        if (n <= 0) return;
        if (lost_) throw std::logic_error("draft: a failed request's context is gone");
        fed_.insert(fed_.end(), tokens, tokens + n);
        prop_.append(tokens, n);
    }
    void close() {   // every row of the window was confirmed: committed as it is
        open_ = false;
        core_.keep(n_);
        ++request_.full;
        ++total_.full;
    }

    Core& core_;
    Proposer& prop_;
    int depth_, vocab_, capacity_, every_;
    std::vector<int> fed_;        // the inputs the logical state stands for
    std::vector<int> rows_, proposal_;
    const float* logits_ = nullptr;
    bool open_ = false, lost_ = false;
    int n_ = 0, cursor_ = 0;
    Counters request_, total_;
};

}  // namespace strata::nano::draft
