// Projected Nano image rows. Only the server knows how they were transported.
// Positions are absolute within the request so rewinds and tile cuts do not
// need a separate cursor. The same immutable data identifies live checkpoints.
#pragma once

#include <array>
#include <cmath>
#include <cstddef>
#include <memory>
#include <stdexcept>
#include <utility>
#include <vector>

namespace strata::nano::vision {

constexpr int placeholder = -1;
constexpr int width = 3072;
using Row = std::array<float, width>;
static_assert(sizeof(Row) == width * 4);

inline void expand(const Row& row, float* streams) {
    for (int j = 0; j < width; ++j) {
        streams[3 * j] = row[j];
        streams[3 * j + 1] = row[j];
        streams[3 * j + 2] = row[j];
    }
}

class Rows {
public:
    Rows(const std::vector<int>& prompt, std::vector<Row> rows)
        : index_(prompt.size(), -1), rows_(std::move(rows)) {
        std::size_t next = 0;
        for (std::size_t p = 0; p < prompt.size(); ++p)
            if (prompt[p] == placeholder) index_[p] = int(next++);
        if (!next || next != rows_.size()) throw std::invalid_argument("vision row count differs from prompt");
        for (const auto& row : rows_)
            for (float x : row)
                if (!std::isfinite(x)) throw std::invalid_argument("nonfinite vision embedding");
    }

    const Row* at(std::size_t pos) const {
        return pos < index_.size() && index_[pos] >= 0 ? &rows_[std::size_t(index_[pos])] : nullptr;
    }

private:
    std::vector<int> index_;
    std::vector<Row> rows_;
};
using Input = std::shared_ptr<const Rows>;

} // namespace strata::nano::vision
