#pragma once

namespace strata::comet {
struct PromptOptions {
    bool timing=false;
    bool dense=false;

    bool enabled() const { return timing || dense; }
};
} // namespace strata::comet
