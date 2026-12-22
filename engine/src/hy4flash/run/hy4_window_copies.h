// hy4_window_copies.h - saved windows in RAM for an edit further back than the rings reach (STRATA_HY4_WINDOW_COPIES=N, off by default). Host rules and host
// memory, no GPU types: tests/hy4flash/hy4_prompt_read_test.cpp runs them against a model of the rings.
//
// The sparse layers keep a row for every position. A sliding-window layer keeps a ring, and once a text is more than cc_rewind_limit past a position, the
// window before that position is overwritten. A copy is that window, [pos - window, pos), of every sliding-window layer, taken when exactly pos tokens were
// read. Put back into the rings it gives the state at the end of reading those pos tokens, as long as the sparse rows [0, pos) are still that text's.
//
// So all copies belong to one text, the one the sparse rows hold, and three rules keep it that way:
//   save:  after a finished pass, with the tokens read so far; the copy goes to the end of the list. At the limit the first and the last copy stay, and
//          the one between them goes whose loss leaves the smallest gap. With a limit of one only the last one stays
//   cut:   before sparse rows from `pos` on are written, the copies behind pos are dropped. Writing from 0, or rows of another text: all of them
//   find:  only a copy whose tokens are the first tokens of the request
#pragma once
#include <algorithm>
#include <climits>
#include <cstdint>
#include <functional>
#include <memory>
#include <new>
#include <utility>
#include <vector>

#include "hy4_convcache_store.h"

namespace hy4 {

class WindowCopies {
public:
    struct Shape {
        std::vector<int> layers;  // the sliding-window layers
        int ring = 0, window = 0;
        size_t row_bytes = 0;
        size_t copy_bytes() const { return layers.size() * (size_t)window * row_bytes; }
    };
    static constexpr int MAX_COPIES = 64;  // 615 MiB with 30 layers, a window of 512 and Q8 rows, 1,080 MiB with FP16 rows

    // Takes the memory of all copies now, and never more later: as many of the `copies` as MAX_COPIES, spare_ram (bytes) and the system allow, perhaps none.
    // It is ordinary RAM and written here once, so that whoever measures the free RAM next sees it gone.
    void init(Shape shape, int copies, uint64_t spare_ram) {
        shape_ = std::move(shape);
        const uint64_t fit = copy_bytes() ? spare_ram / copy_bytes() : 0;
        copies = (int)std::min<uint64_t>((uint64_t)std::clamp(copies, 0, MAX_COPIES), fit);
        for (; limit_ < copies; ++limit_) {
            Rows rows(new (std::nothrow) uint8_t[copy_bytes()]());
            if (!rows) break;
            free_.push_back(std::move(rows));
        }
    }
    bool on() const { return limit_ > 0; }
    int limit() const { return limit_; }
    int count() const { return (int)copies_.size(); }
    size_t copy_bytes() const { return shape_.copy_bytes(); }

    // Where the window before `pos` lies: piece(layer, first ring slot, rows, byte offset in a copy). A window that wraps around the ring's end has two pieces.
    template <class Piece>
    void each_piece(int pos, Piece piece) const {
        size_t offset = 0;
        for (int layer : shape_.layers) {
            for (int p = std::max(0, pos - shape_.window); p < pos;) {
                const int slot = p % shape_.ring;
                const int rows = std::min(pos - p, shape_.ring - slot);
                piece(layer, slot, rows, offset);
                offset += (size_t)rows * shape_.row_bytes;
                p += rows;
            }
        }
    }

    // The position of the last copy that a request for `ids` can go on from, 0 = none. At least one token is left to read, for the logits and the drafter.
    int find(const std::vector<int32_t>& ids) const {
        const int common = std::min(cc_common(text_.data(), (int)text_.size(), ids), (int)ids.size() - 1);
        int pos = 0;
        for (const Copy& c : copies_)
            if (c.pos <= common) pos = c.pos;
        return pos;
    }

    // The copy at a position that find() returned.
    const uint8_t* rows(int pos) const {
        for (const Copy& c : copies_)
            if (c.pos == pos) return c.rows.get();
        return nullptr;
    }

    void cut(int pos) {
        while (!copies_.empty() && copies_.back().pos > pos) drop(copies_.size() - 1);
    }

    // tok[0, pos) is read; `low` is the first row the rings hold (cc_ring_low). fill(host) writes the pieces of the window; they are complete when it returns.
    template <class Fill>
    void save(const std::vector<int32_t>& tok, int pos, int low, Fill fill) {
        if (!on() || pos <= 0 || !cc_window_held(pos, shape_.window, low)) return;
        if (!copies_.empty() && copies_.back().pos >= pos) return;  // nothing was read since the last one
        if (free_.empty()) drop(smallest_gap(pos));
        Rows rows = std::move(free_.back());
        free_.pop_back();
        fill(rows.get());
        text_.assign(tok.begin(), tok.begin() + pos);
        copies_.push_back({pos, std::move(rows)});
    }

private:
    using Rows = std::unique_ptr<uint8_t[]>;
    struct Copy {
        int pos;
        Rows rows;
    };
    Shape shape_;
    int limit_ = 0;
    std::vector<Copy> copies_;   // by position
    std::vector<Rows> free_;     // memory without a copy; copies_ and free_ together are always limit_
    std::vector<int32_t> text_;  // the tokens the copies were made from

    void drop(size_t i) {
        free_.push_back(std::move(copies_[i].rows));
        copies_.erase(copies_.begin() + (std::ptrdiff_t)i);
    }

    // Which copy makes room for one at `end`: never the first, unless there is no other. Of equal gaps the oldest one.
    size_t smallest_gap(int end) const {
        size_t best = 0;
        int smallest = INT_MAX;
        for (size_t i = 1; i < copies_.size(); ++i) {
            const int after = i + 1 < copies_.size() ? copies_[i + 1].pos : end;
            const int gap = after - copies_[i - 1].pos;
            if (gap < smallest) {
                smallest = gap;
                best = i;
            }
        }
        return best;
    }
};

// The windows at the chunk ends inside a layer span: the rings have lost them when the span ends, so the Runner's callback copies each one into a pinned buffer
// as soon as its layer has taken the chunk. This object owns the buffer and the callback. When it goes, the callback goes first, then it waits for the copies
// that the card still writes, then the buffer is freed. So it must go before the Runner, whose stream it waits for, and before what the callback uses.
class SpanWindows {
public:
    using Callback = std::function<void(int layer, int chunk, int end)>;
    struct Memory {
        std::function<uint8_t*(size_t)> take;       // nullptr = none to be had
        std::function<void()> wait;                 // returns when the card has finished what was queued
        std::function<void(uint8_t*)> give_back;
    };

    SpanWindows() = default;
    SpanWindows(const SpanWindows&) = delete;
    SpanWindows& operator=(const SpanWindows&) = delete;
    ~SpanWindows() { close(); }

    // Takes room for `chunks` windows and puts `fill` into the Runner's callback `slot`; false, and nothing taken, when there is no memory.
    bool open(Callback& slot, int chunks, size_t copy_bytes, Memory memory, Callback fill) {
        close();
        memory_ = std::move(memory);
        buffer_ = memory_.take((size_t)chunks * copy_bytes);
        if (!buffer_) return false;
        copy_bytes_ = copy_bytes;
        slot_ = &slot;
        slot = std::move(fill);
        return true;
    }
    bool on() const { return buffer_ != nullptr; }
    uint8_t* chunk(int k) const { return buffer_ + (size_t)k * copy_bytes_; }

    void close() {
        if (slot_) *slot_ = nullptr;
        slot_ = nullptr;
        if (!buffer_) return;
        memory_.wait();
        memory_.give_back(buffer_);
        buffer_ = nullptr;
    }

private:
    Memory memory_;
    uint8_t* buffer_ = nullptr;
    size_t copy_bytes_ = 0;
    Callback* slot_ = nullptr;
};

}  // namespace hy4
