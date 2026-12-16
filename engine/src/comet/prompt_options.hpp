#pragma once

namespace strata::comet {
struct PromptOptions {
    bool timing=false;
    bool dense=false;
    bool moe=false;

    bool enabled() const { return timing || dense || moe; }
};
} // namespace strata::comet
