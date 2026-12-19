// Nano's token sampler: the reference's sampling chain for the four settings the serve pipe carries.
//
// The reference is llama.cpp's common sampler with its default chain (common/common.h `samplers`, built in
// common/sampling.cpp common_sampler_init) as the llama.cpp server runs it on the CPU. With no penalties, DRY, top-n-sigma,
// typical-p, XTC or dynamic temperature (the serve pipe has none of them, so they are no-ops there) the chain is
//
//     top_k(k) -> top_p(p, min_keep) -> min_p(p, min_keep) -> temperature(t) -> dist(seed), or greedy when t == 0.0f,
//
// over the candidate array {id, logit, 0} for every token in id order, unsorted. Each step below is the reference's own
// code path (src/llama-sampler.cpp at the pinned revision of strata/nano/llama.cpp): the same float and double arithmetic
// (expf on the F32 difference, F32 softmax and F32 running sum in top_p, F64 sum and a >= target in dist), the same
// bucket partial sort and std::sort / std::partial_sort calls with the same comparator (so ties come out in the same
// order with the same standard library), and the same min_keep and early-exit rules. The settings are converted the way
// the reference stores them: temperature, top_p and min_p to float (a positive temperature below the smallest float
// becomes 0.0f, which the reference treats as greedy), top_k to int32, the seed to its low 32 bits.
//
// One deliberate difference: when the draw's mass is not finite (for example a positive temperature so small that a scaled
// logit overflows, 1e-40 with logits above 1), dist selects nothing (-1, the engine ends the reply as nonfinite) where the
// reference would compute NaN and take its last candidate.
//
// Pinned (where the reference has a choice this engine does not offer): min_keep = 0 (the reference default); the seed
// is used as given, also 0xFFFFFFFF, which the reference would replace by a random seed; one std::mt19937 per request,
// seeded once, drawn once per generated token (also when one candidate is left, as the reference does).
#pragma once

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <random>
#include <vector>

namespace strata::nano::sampling {

struct TokenData {   // the reference's llama_token_data
    std::int32_t id;
    float logit;
    float p;
};

struct Candidates {   // the reference's llama_token_data_array
    TokenData* data;
    std::size_t size;
    std::int64_t selected;
    bool sorted;
};

struct Settings {
    float temperature = 0.0f;
    std::int32_t top_k = 0;
    float top_p = 1.0f;
    float min_p = 0.0f;
    std::uint32_t seed = 0;
    std::size_t min_keep = 0;
};

namespace detail {

inline bool comp(const TokenData& a, const TokenData& b) { return a.logit > b.logit; }

// llama_token_data_array_partial_sort
inline void partial_sort(const Candidates& cur, int npartial, std::vector<TokenData>& res) {
    constexpr int nbuckets = 128;
    constexpr float bucket_low = -10.0f;
    constexpr float bucket_high = 10.0f;
    constexpr float bucket_scale = nbuckets / (bucket_high - bucket_low);
    constexpr float bucket_inter = -bucket_low * bucket_scale;

    std::vector<int> bucket_idx;
    std::vector<int> histo(nbuckets, 0);
    std::vector<TokenData*> bucket_ptrs;
    bucket_idx.reserve(cur.size);

    for (int i = 0; i < (int)cur.size; ++i) {
        const float val = cur.data[i].logit;
        int ib = int(bucket_scale * val + bucket_inter);
        ib = std::max(0, std::min(nbuckets - 1, ib));
        bucket_idx.push_back(ib);
        ++histo[ib];
    }
    int nhave = 0;
    int ib = nbuckets - 1;
    for (; ib >= 0; --ib) {
        nhave += histo[ib];
        if (nhave >= npartial) break;
    }
    res.resize(nhave);
    auto* ptr = res.data();
    bucket_ptrs.reserve(nbuckets - ib);
    for (int j = nbuckets - 1; j >= ib; --j) {
        bucket_ptrs.push_back(ptr);
        ptr += histo[j];
    }
    for (int i = 0; i < (int)cur.size; ++i) {
        int j = bucket_idx[i];
        if (j >= ib) *bucket_ptrs[nbuckets - 1 - j]++ = cur.data[i];
    }

    ptr = res.data();
    int ndone = 0;
    for (int j = nbuckets - 1; j > ib; --j) {
        std::sort(ptr, ptr + histo[j], comp);
        ptr += histo[j];
        ndone += histo[j];
    }
    std::partial_sort(ptr, ptr + npartial - ndone, ptr + histo[ib], comp);
}

// llama_token_data_array_partial_sort_inplace
inline void partial_sort_inplace(Candidates* cur_p, int npartial) {
    if (npartial <= 128) {
        std::partial_sort(cur_p->data, cur_p->data + npartial, cur_p->data + cur_p->size, comp);
        cur_p->size = npartial;
        cur_p->sorted = true;
        return;
    }
    std::vector<TokenData> tmp;
    partial_sort(*cur_p, npartial, tmp);
    std::copy(tmp.data(), tmp.data() + npartial, cur_p->data);
    cur_p->size = npartial;
    cur_p->sorted = true;
}

// llama_sampler_softmax_impl
inline void softmax(Candidates* cur_p, bool do_sort) {
    if (do_sort && !cur_p->sorted) partial_sort_inplace(cur_p, (int)cur_p->size);
    float max_l = cur_p->data[0].logit;
    if (!cur_p->sorted)
        for (std::size_t i = 1; i < cur_p->size; ++i) max_l = std::max(max_l, cur_p->data[i].logit);
    float cum_sum = 0.0f;
    for (std::size_t i = 0; i < cur_p->size; ++i) {
        float p = expf(cur_p->data[i].logit - max_l);
        cur_p->data[i].p = p;
        cum_sum += p;
    }
    for (std::size_t i = 0; i < cur_p->size; ++i) cur_p->data[i].p /= cum_sum;
}

// llama_sampler_top_k_impl
inline void top_k(Candidates* cur_p, std::int32_t k) {
    if (k <= 0) return;
    k = std::min(k, (int)cur_p->size);
    if (!cur_p->sorted) partial_sort_inplace(cur_p, k);
    cur_p->size = k;
}

// llama_sampler_top_p_apply
inline void top_p(Candidates* cur_p, float p, std::size_t min_keep, std::vector<TokenData>& buf_sort) {
    if (p >= 1.0f) return;
    softmax(cur_p, false);
    std::size_t k = cur_p->size;
    auto* pdata = cur_p->data;
    if (!cur_p->sorted && cur_p->size > 1024) {
        k = std::min<std::size_t>(256, cur_p->size);
        partial_sort(*cur_p, (int)k, buf_sort);
        pdata = buf_sort.data();
    } else if (!cur_p->sorted) {
        partial_sort_inplace(cur_p, (int)k);
    }
    float cum_sum = 0.0f;
    std::size_t last_idx = cur_p->size;
    for (std::size_t i = 0; i < cur_p->size; ++i) {
        cum_sum += pdata[i].p;
        if (cum_sum >= p && i + 1 >= min_keep) {
            last_idx = i + 1;
            break;
        }
        if (!cur_p->sorted && i == k - 1) {
            k = cur_p->size;
            partial_sort(*cur_p, (int)k, buf_sort);
            pdata = buf_sort.data();
        }
    }
    if (!cur_p->sorted) {
        std::copy(buf_sort.data(), buf_sort.data() + last_idx, cur_p->data);
        cur_p->sorted = true;
    }
    cur_p->size = last_idx;
}

// llama_sampler_min_p_apply
inline void min_p(Candidates* cur_p, float p, std::size_t min_keep) {
    if (p <= 0.0f || !cur_p->size) return;
    bool min_p_applied = false;
    if (!cur_p->sorted) {
        std::vector<TokenData> filtered_tokens;
        float max_logit = -FLT_MAX;
        for (std::size_t i = 0; i < cur_p->size; ++i) max_logit = std::max(max_logit, cur_p->data[i].logit);
        const float min_logit = max_logit + logf(p);
        for (std::size_t i = 0; i < cur_p->size; ++i)
            if (cur_p->data[i].logit >= min_logit) filtered_tokens.push_back(cur_p->data[i]);
        if (!filtered_tokens.empty() && filtered_tokens.size() >= min_keep) {
            std::copy(filtered_tokens.begin(), filtered_tokens.end(), cur_p->data);
            cur_p->size = filtered_tokens.size();
            min_p_applied = true;
        }
    }
    if (!min_p_applied) {
        if (!cur_p->sorted) partial_sort_inplace(cur_p, (int)cur_p->size);
        const float min_logit = cur_p->data[0].logit + logf(p);
        std::size_t i = 1;
        for (; i < cur_p->size; ++i)
            if (cur_p->data[i].logit < min_logit && i >= min_keep) break;
        cur_p->size = i;
    }
}

// llama_sampler_temp_impl (temp_ext with delta 0 calls it directly)
inline void temp(Candidates* cur_p, float t) {
    if (cur_p->size == 0) return;
    if (t <= 0.0f) {
        std::size_t max_i = 0;
        float max_l = cur_p->data[0].logit;
        for (std::size_t i = 1; i < cur_p->size; ++i) {
            if (cur_p->data[i].logit > max_l) {
                cur_p->data[max_i].logit = -INFINITY;
                max_i = i;
                max_l = cur_p->data[i].logit;
            } else {
                cur_p->data[i].logit = -INFINITY;
            }
        }
        return;
    }
    for (std::size_t i = 0; i < cur_p->size; ++i) cur_p->data[i].logit /= t;
}

// llama_sampler_greedy_apply
inline void greedy(Candidates* cur_p) {
    cur_p->selected = 0;
    for (std::size_t i = 1; i < cur_p->size; ++i)
        if (cur_p->data[i].logit > cur_p->data[cur_p->selected].logit) cur_p->selected = (std::int64_t)i;
}

// llama_sampler_dist_apply (the single-pass branch the reference compiles)
inline void dist(Candidates* cur_p, std::mt19937& rng) {
    if (cur_p->size == 0) {
        cur_p->selected = -1;
        return;
    }
    cur_p->selected = 0;
    std::uniform_real_distribution<double> d(0.0f, 1.0f);
    if (cur_p->size == 1) {
        (void)d(rng);
        cur_p->data[0].p = 1.0f;
        return;
    }
    float max_l = cur_p->data[0].logit;
    if (!cur_p->sorted)
        for (std::size_t i = 1; i < cur_p->size; ++i) max_l = std::max(max_l, cur_p->data[i].logit);
    double sum_cum = 0.0f;
    for (std::size_t i = 0; i < cur_p->size; ++i) {
        float p = expf(cur_p->data[i].logit - max_l);
        cur_p->data[i].p = p;
        sum_cum += p;
    }
    // Not in the reference: a mass that is not a finite positive number (a temperature so small that the scaled logits
    // overflow to inf, then inf - inf) selects nothing instead of falling through to the last candidate.
    if (!std::isfinite(sum_cum) || !(sum_cum > 0)) {
        cur_p->selected = -1;
        return;
    }
    const double rnd = d(rng);
    double sum_run = 0.0f;
    const double sum_tgt = sum_cum * rnd;
    bool found = false;
    for (std::size_t i = 0; i < cur_p->size; ++i) {
        if (!found) {
            sum_run += cur_p->data[i].p;
            if (sum_run >= sum_tgt) {
                cur_p->selected = (std::int64_t)i;
                found = true;
            }
        }
        cur_p->data[i].p /= sum_cum;
    }
    if (!found) cur_p->selected = (std::int64_t)cur_p->size - 1;
}

}  // namespace detail

// One request's sampler: settings and random state. select() runs the chain on one row of logits.
class Chain {
public:
    explicit Chain(const Settings& s) : s_(s) { rng_.seed(s.seed); }

    // The stages before the draw, for the operator checks of T9: the candidates left after top_k, top_p, min_p and temperature.
    Candidates filter(const float* logits, std::int32_t n) {
        cur_.resize(std::size_t(n));
        for (std::int32_t t = 0; t < n; ++t) cur_[std::size_t(t)] = TokenData{t, logits[t], 0.0f};
        Candidates c{cur_.data(), cur_.size(), -1, false};
        detail::top_k(&c, s_.top_k);
        detail::top_p(&c, s_.top_p, s_.min_keep, buf_sort_);
        detail::min_p(&c, s_.min_p, s_.min_keep);
        detail::temp(&c, s_.temperature);
        return c;
    }

    bool greedy() const { return s_.temperature == 0.0f; }   // common_sampler_init's greedy rule (no dynamic temperature)

    // The chosen token id, or -1 when no candidate is left.
    std::int32_t select(const float* logits, std::int32_t n) {
        return draw(filter(logits, n));
    }

    // The card returns unsorted min_p survivors in original token order.
    std::int32_t select_survivors(Candidates c) {
        if (!c.size) return -1;
        detail::temp(&c, s_.temperature);
        return draw(c);
    }

private:
    std::int32_t draw(Candidates c) {
        if (greedy()) detail::greedy(&c);
        else detail::dist(&c, rng_);
        return c.selected < 0 ? -1 : c.data[c.selected].id;
    }

    Settings s_;
    std::mt19937 rng_;
    std::vector<TokenData> cur_, buf_sort_;
};

}  // namespace strata::nano::sampling
