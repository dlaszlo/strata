#pragma once

#include <strata/core/main_expert_record.hpp>
#include <strata/core/on_device.hpp>
#include <cuda_runtime.h>

namespace strata::core::expert_trace {

// A fresh event belongs to the observation. Ring-slot events in the engine can
// be recorded again before the writer gets to them.
class Fence {
public:
    explicit Fence(cudaStream_t stream) {
        if (cudaGetDevice(&device_) == cudaSuccess &&
            cudaEventCreateWithFlags(&event_, cudaEventDisableTiming | cudaEventBlockingSync) == cudaSuccess)
            recorded_ = cudaEventRecord(event_, stream) == cudaSuccess;
    }
    ~Fence() {
        if (event_) {
            const OnDevice on(device_);
            cudaEventDestroy(event_);
        }
    }
    Fence(const Fence&) = delete;
    Fence& operator=(const Fence&) = delete;

    uint64_t wait() const {
        if (!recorded_) return 0;
        const OnDevice on(device_);
        if (cudaEventSynchronize(event_) != cudaSuccess) return 0;
        return er::now_ns();
    }

private:
    int device_ = 0;
    cudaEvent_t event_ = nullptr;
    bool recorded_ = false;
};

} // namespace strata::core::expert_trace
