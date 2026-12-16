#pragma once
#include "model.hpp"

#include <algorithm>
#include <fstream>
#include <sys/mman.h>
#include <thread>

namespace strata::comet {
// Optional bounded page faults into the original, reclaimable GGUF mapping.
// A cold first prompt otherwise faults thousands of isolated expert ranges
// while the device waits. Never pin a second copy or change global VM policy.
inline bool room_for_model(uint64_t bytes) {
    std::ifstream mem("/proc/meminfo");
    std::string key, unit;
    uint64_t kib;
    while (mem >> key >> kib >> unit)
        if (key=="MemAvailable:") return kib*1024 > bytes + (12ull<<30);
    return false;
}

inline std::jthread warm_mapping(const Model& model) {
#ifdef MADV_POPULATE_READ
    const auto& file=model.file;
    const auto& first=file.tensors().front();
    auto* data=file.tensor_data(first)-first.offset-file.data_start();
    const auto total=file.file_size();
    if (room_for_model(total)) {
        return std::jthread([data,total](std::stop_token stop) {
            // Submit ahead of the synchronous mapping walk. A single
            // fault at a time leaves the drive waiting for the CPU.
            constexpr uint64_t chunk=64ull<<20, ahead=256ull<<20, request=128ull<<10;
            uint64_t next=0;
            for (uint64_t off=0;off<total && !stop.stop_requested();off+=chunk) {
                if (off%(1ull<<30)==0 && !room_for_model(total-off)) break;
                for (; next<std::min(total,off+ahead); next+=request) {
                    if (madvise(const_cast<uint8_t*>(data+next),std::min(request,total-next),
                                MADV_WILLNEED)) return;
                }
                if (madvise(const_cast<uint8_t*>(data+off),std::min(chunk,total-off),
                            MADV_POPULATE_READ)) break;
            }
        });
    }
#endif
    return {};
}
} // namespace strata::comet
