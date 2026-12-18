#pragma once

namespace strata::comet {
struct PromptOptions {
    int span=0;
    bool timing=false;
    bool dense=false;
    bool moe=false;
    bool attention=false;
    bool ssd=false;
    bool share_expert_work=false;

    bool enabled() const { return timing || dense || moe || attention || ssd || share_expert_work; }
};
} // namespace strata::comet
