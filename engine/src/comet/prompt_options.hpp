#pragma once

namespace strata::comet {
struct PromptOptions {
    int span=0;
    bool timing=false;
    bool dense=false;
    bool moe=false;
    bool attention=false;
    bool ssd=false;

    bool enabled() const { return timing || dense || moe || attention || ssd; }
};
} // namespace strata::comet
