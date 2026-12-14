#pragma once

#include <strata/core/expert_record.hpp>
#include <strata/core/expert_record_ring.hpp>

#include <condition_variable>
#include <mutex>

namespace strata::ink::expert_transport {

namespace er = strata::expert_record;

using er::Ring;

template<size_t MaxRows>
struct Verify {
    uint64_t sequence = 0;
    int rows = 0, position = 0, keep = -1;
    std::array<int32_t, MaxRows> path{};

    er::Row row(uint64_t seq, int slot, int pos, const int8_t* parent) {
        if (sequence != seq) *this = {seq, 0, pos};
        const int branch = rows++;
        return {slot, pos, branch, er::verify, parent ? *parent : branch - 1};
    }

    bool choose(int count, const int32_t* selected) {
        if (rows > int(MaxRows) || count < 0) return false;
        keep = std::min(rows, count);
        for (int i = 0; i < keep; ++i) path[i] = selected ? selected[i] : i;
        return true;
    }

    int resolve(int limit, int32_t* kept) const {
        const int chosen = keep < 0 ? rows : keep;
        const int count = limit < 0 ? chosen : std::min(chosen, limit);
        for (int i = 0; i < count; ++i) kept[i] = keep < 0 ? i : path[i];
        return count;
    }

    int rollback(int keep_position) const { return std::max(0, keep_position - position); }
};

inline er::Phase phase_at(er::Phase requested, int position, int prompt_end) {
    return requested == er::verify ? er::verify : (position < prompt_end ? er::prompt : er::decode);
}

// Single ordered note stream, shared by the CPU doorbell producer and recorder.
template<size_t Capacity>
class ColdNotes {
public:
    bool push(uint32_t seq, er::Movement move) {
        std::lock_guard<std::mutex> lock(mu_);
        if (written_ - read_ == Capacity) return false;
        notes_[written_++ % Capacity] = {seq, move};
        return true;
    }

    // Negative signed distance handles doorbell wraparound. Report any stale
    // notes as lost so a capture cannot silently omit their movements.
    bool take(uint32_t seq, er::Movement& move, uint64_t& lost) {
        std::lock_guard<std::mutex> lock(mu_);
        while (read_ < written_ && int32_t(notes_[read_ % Capacity].seq - seq) < 0) {
            ++lost;
            ++read_;
        }
        if (read_ == written_ || notes_[read_ % Capacity].seq != seq) return false;
        move = notes_[read_++ % Capacity].move;
        return true;
    }

    uint64_t remaining() {
        std::lock_guard<std::mutex> lock(mu_);
        return written_ - read_;
    }

private:
    struct Note { uint32_t seq; er::Movement move; };
    std::array<Note, Capacity> notes_{};
    std::mutex mu_;
    uint64_t written_ = 0, read_ = 0;
};

}  // namespace strata::ink::expert_transport
