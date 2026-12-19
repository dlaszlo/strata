// R4 item 18. Device pointers must be ready (projection streams joined).
// Split output is [0, first.size), [first.size, first.size + second.size).
#pragma once
#include "sampler.hpp"
#include <memory>

namespace strata::nano::sampling {

struct LogitPart {
    const float* logits = nullptr;
    int size = 0;
    int device = 0;
};

class CardFilter {
public:
    CardFilter();
    ~CardFilter();
    CardFilter(const CardFilter&) = delete;
    CardFilter& operator=(const CardFilter&) = delete;

    // Reset on every request, including after STOP. The chain's preceding
    // stages must be identities for the unsorted min_p branch to apply.
    bool begin(const Settings& s);
    // False asks the caller for the ordinary host row (including min_keep fallback).
    bool collect(LogitPart first, LogitPart second = {});
    // A row can be consumed only once. The result still needs temperature and the draw.
    Candidates take();
    uint64_t rows() const { return rows_; }

private:
    struct Part;
    std::unique_ptr<Part> parts_[2];
    std::vector<TokenData> tokens_;
    Settings settings_{};
    bool active_ = false, pending_ = false;
    uint64_t rows_ = 0;
};

} // namespace strata::nano::sampling
