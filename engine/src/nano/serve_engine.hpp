#pragma once
#include "prompt.hpp"
#include "draft.hpp"
#include "join.hpp"
#include "locks.hpp"
#include "memory.hpp"
#include "sampler.hpp"
#include "card_filter.hpp"
#include "serve.hpp"
#include "verify.hpp"

#include <strata/spec/suffix_drafter.hpp>

#include <algorithm>
#include <cinttypes>
#include <cmath>
#include <cstdio>
#include <iostream>
#include <map>
#include <memory>
#include <random>
#include <string>
#include <vector>

namespace strata::nano::serving {

class Sampler {
public:
    Sampler(const serve::Sampling& s, sampling::CardFilter* filter) : chain_(settings(s)), filter_(filter) {
        if (filter_) filter_->begin(settings(s));
    }

    int select(const float* logits) {
        if (filter_) {
            auto c = filter_->take();
            if (c.size) return chain_.select_survivors(c);
        }
        for (int i = 0; i < serve::vocabulary; ++i)
            if (!std::isfinite(logits[i])) return -1;
        return chain_.select(logits, serve::vocabulary);
    }

private:
    // the reference's types: float settings, int32 top_k, a 32-bit seed (sampler.hpp)
    static sampling::Settings settings(const serve::Sampling& s) {
        sampling::Settings o;
        o.temperature = float(s.temperature);
        o.top_k = s.top_k;
        o.top_p = float(s.top_p);
        o.min_p = float(s.min_p);
        o.seed = uint32_t(s.seed);
        return o;
    }
    sampling::Chain chain_;
    sampling::CardFilter* filter_;
};

// draft.hpp's Core on the session (single steps) and its verify rows (passes)
struct Core {
    join::Session& s;
    verify::Rows& rows;
    std::vector<float> one = std::vector<float>(size_t(serve::vocabulary)), many;
    int position() const { return s.position(); }
    const float* step(int token) {
        s.step(token, one.data());
        return one.data();
    }
    const float* pass(const int* tokens, int n) {
        many.resize(size_t(n) * size_t(serve::vocabulary));
        rows.pass(tokens, n, many.data());
        return many.data();
    }
    void keep(int k) { rows.keep(k); }
};

// draft.hpp's Proposer: Strata's suffix lookup over the conversation's inputs
struct Proposer {
    strata::spec::SuffixDrafter d;
    std::vector<int32_t> buf;
    void reset() { d.reset(); }
    void append(const int* tokens, int n) {
        buf.assign(tokens, tokens + n);
        d.append(buf.data(), buf.size());
    }
    int propose(int max_k, int* out) {
        buf.resize(size_t(max_k));
        const int n = d.propose(max_k, buf.data());
        for (int i = 0; i < n; ++i) out[i] = buf[size_t(i)];
        return n;
    }
};

// serve.hpp's Session interface on join::Session.
class Engine {
public:
    Engine(join::Session& s, sampling::CardFilter* filter, const prompt::Options& options = {})
        : s_(s), filter_(filter), logits_(size_t(serve::vocabulary)), options_(options) {}
    // drafting at a fixed depth (1..7) from the next request on
    void enable_drafting(int depth, int capacity) {
        rows_ = std::make_unique<verify::Rows>(s_, depth + 1);
        core_ = std::make_unique<Core>(Core{s_, *rows_});
        win_ = std::make_unique<draft::Window<Core, Proposer>>(*core_, prop_, depth, serve::vocabulary, capacity,
                                                                serve::checkpoint_every);
    }

    std::size_t begin(const serve::Request& request, const serve::ReusePlan& plan) {
        if (broken_) {   // a failed request leaves no committed state: the plan then starts at 0
            s_.reset();
            snaps_.clear();
            broken_ = false;
        }
        if (plan.rewind) {
            if (plan.keep == 0) s_.reset();
            else s_.restore(snaps_.at(plan.keep), int(plan.keep));
        } else if (std::size_t(s_.position()) != plan.keep) {
            throw std::logic_error("the live state is not at the committed position");
        }
        reader_.reset();
        const int unread = int(request.prompt.size() - plan.keep);
        path_ = options_.path_for(unread);
        if (win_) win_->begin(std::vector<int>(request.prompt.begin(), request.prompt.begin() + std::ptrdiff_t(plan.keep)));
        return plan.keep;
    }
    int tile_size() const { return serve::checkpoint_every; }
    prompt::Path prompt_path() const { return path_; }

    // One logical prompt can contain many 8192-row checkpoint intervals.
    // Keep the staging arena between intervals. The final one-token read
    // produces the logits after the prompt's penultimate checkpoint.
    const float* prefill(const int* tokens, int n, bool last, const std::function<bool()>& stop) {
        const int pos = s_.position();
        const auto mark = snaps_.find(size_t(pos));
        // A live continuation after generation need not itself be a checkpoint.
        std::vector<uint8_t> live;
        if (pos && mark == snaps_.end()) live = s_.snapshot();
        if (last && n == 1) reader_.reset();
        const bool tail_step = last && n == 1 && s_.reuse_experts() && !win_;
        if (!reader_ && !tail_step) {
            auto opt = options_;
            opt.path = last && n == 1 ? prompt::Path::Short : path_;
            if (last && n == 1) opt.short_max = 1;
            opt.stop = [stop] {
                if (stop()) throw serve::RequestStopped();
                return false;
            };
            reader_ = std::make_unique<prompt::Reader>(s_, opt);
        }
        try {
            if (tail_step) {
                // A short reader computes every expert on the host. For the
                // final row use the live placement and still return full logits.
                if (stop()) throw serve::RequestStopped();
                s_.step(tokens[0], logits_.data());
            } else {
                reader_->read(tokens, n, last ? logits_.data() : nullptr);
            }
        } catch (const serve::RequestStopped&) {
            // A stopped reader may already have updated some layers. Its
            // history writes started at pos. Only the earlier prefix survives.
            reader_.reset();
            if (!pos) s_.reset();
            else s_.restore(mark == snaps_.end() ? live : mark->second, pos);
            throw;
        }
        if (last) reader_.reset();
        if (win_) win_->prompt(tokens, n);
        return last ? logits_.data() : nullptr;
    }
    const float* advance(int token, int left) {
        if (win_) return win_->advance(token, left);
        s_.step(token, logits_.data(), {}, filter_);
        return logits_.data();
    }
    void checkpoint_at(std::size_t position) {
        if (win_) win_->settle();   // the session at the logical position (a window ends at a checkpoint multiple)
        if (std::size_t(s_.position()) != position) throw std::logic_error("checkpoint away from the live position");
        snaps_[position] = s_.snapshot();
    }
    void drop_checkpoint(std::size_t position) { snaps_.erase(position); }
    void finish(bool ok) {
        reader_.reset();
        if (!ok) {
            broken_ = true;
            if (win_) win_->abandon();
            return;
        }
        if (win_) win_->settle();   // the rows past the last confirmed one rolled back
    }
    draft::Counters drafts() const { return win_ ? win_->request() : draft::Counters{}; }
    std::string draft_summary() const {
        if (!win_) return "drafting off";
        const draft::Counters& c = win_->total();
        return "drafting depth " + std::to_string(win_->depth()) + ": " + std::to_string(c.accepted) + " of " +
               std::to_string(c.offered) + " proposals accepted, " + std::to_string(c.passes) + " passes, " +
               std::to_string(c.steps) + " steps, " + std::to_string(c.rollbacks) + " rollbacks";
    }

private:
    join::Session& s_;
    sampling::CardFilter* filter_;
    std::vector<float> logits_;
    std::map<std::size_t, std::vector<uint8_t>> snaps_;
    bool broken_ = false;
    prompt::Options options_;
    prompt::Path path_ = prompt::Path::Auto;
    std::unique_ptr<prompt::Reader> reader_;
    Proposer prop_;
    std::unique_ptr<verify::Rows> rows_;
    std::unique_ptr<Core> core_;
    std::unique_ptr<draft::Window<Core, Proposer>> win_;
};

} // namespace strata::nano::serving
