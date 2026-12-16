#pragma once

namespace strata::comet {
struct PromptOptions {
    bool timing=false;
    bool dense=false;
    bool moe=false;
    bool attention=false;

    bool enabled() const { return timing || dense || moe || attention; }
};
} // namespace strata::comet
