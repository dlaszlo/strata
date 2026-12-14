#pragma once

#include <array>
#include <condition_variable>
#include <cstdint>
#include <mutex>

namespace strata::expert_record {

// One producer owns a reserved packet until publication. The consumer owns it
// from take() through release(), including any wait for its device payload.
template<class Packet, size_t Capacity>
class Ring {
public:
    auto& storage() { return packets_; }

    Packet* reserve(bool wait) {
        std::unique_lock<std::mutex> lock(mu_);
        if (reserved_) return nullptr;
        if (wait) cv_.wait(lock, [&] { return written_ - read_ < Capacity; });
        if (written_ - read_ == Capacity) return nullptr;
        reserved_ = true;
        return &packets_[written_ % Capacity];
    }

    void publish() {
        {
            std::lock_guard<std::mutex> lock(mu_);
            ++written_;
            reserved_ = false;
        }
        cv_.notify_all();
    }

    Packet* take() {
        std::unique_lock<std::mutex> lock(mu_);
        cv_.wait(lock, [&] { return read_ < written_ || stopped_; });
        return read_ < written_ ? &packets_[read_ % Capacity] : nullptr;
    }

    void release() {
        {
            std::lock_guard<std::mutex> lock(mu_);
            ++read_;
        }
        cv_.notify_all();
    }

    void stop() {
        {
            std::lock_guard<std::mutex> lock(mu_);
            stopped_ = true;
        }
        cv_.notify_all();
    }

private:
    std::array<Packet, Capacity> packets_{};
    std::mutex mu_;
    std::condition_variable cv_;
    uint64_t written_ = 0, read_ = 0;
    bool stopped_ = false, reserved_ = false;
};

}  // namespace strata::expert_record
