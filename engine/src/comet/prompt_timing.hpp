#pragma once
#include <cuda_runtime.h>
#include <array>
#include <cstdio>
#include <stdexcept>
#include <vector>

namespace strata::comet {
// Host-submitted boundaries on the primary stream. A span includes waits
// and launch gaps. Upload streams overlap resident work inside "experts".
// Do not add independent transfer timings to this critical-path breakdown.
class PromptTiming {
public:
    enum Phase { Other, Dense, Scan, Attention, Route, Shared, Experts, Replace, Draft, Count };
    explicit PromptTiming(bool enabled) : enabled_(enabled) {}
    PromptTiming(const PromptTiming&) = delete;
    PromptTiming& operator=(const PromptTiming&) = delete;
    ~PromptTiming() {
        for (auto event : events_) cudaEventDestroy(event);
    }
    void begin(int start,int n) {
        active_=enabled_ && n>=96;
        if (!active_) return;
        start_=start;
        n_=n;
        spans_.clear();
        boundary(Other);
    }
    void boundary(Phase next) {
        if (!active_ || (!spans_.empty() && next==spans_.back())) return;
        if (events_.size()==spans_.size()) {
            events_.push_back(nullptr);
            check(cudaEventCreate(&events_.back()));
        }
        check(cudaEventRecord(events_[spans_.size()]));
        spans_.push_back(next);
    }
    void finish() {
        if (!active_) return;
        boundary(Count);
        check(cudaEventSynchronize(events_[spans_.size()-1]));
        std::array<double,Count> totals{};
        for (size_t i=1;i<spans_.size();i++) {
            float ms=0;
            check(cudaEventElapsedTime(&ms,events_[i-1],events_[i]));
            totals[spans_[i-1]]+=ms;
        }
        constexpr const char* names[]={"other","dense","scan","attention","route","shared","experts","replace","draft"};
        std::fprintf(stderr,"comet_tile start=%d rows=%d",start_,n_);
        for (int i=0;i<Count;i++) std::fprintf(stderr," %s_ms=%.3f",names[i],totals[i]);
        std::fputc('\n',stderr);
        active_=false;
    }
private:
    static void check(cudaError_t s) {
        if (s!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(s));
    }
    bool enabled_,active_=false;
    int start_=0,n_=0;
    std::vector<cudaEvent_t> events_;
    std::vector<Phase> spans_;
};
} // namespace strata::comet
