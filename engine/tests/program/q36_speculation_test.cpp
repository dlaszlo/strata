#include "strata/qwen35/speculation.hpp"

using strata::qwen35::spec_draft_limit;

static_assert(spec_draft_limit(2, 29, 32) == 2);
static_assert(spec_draft_limit(2, 30, 32) == 1);
static_assert(spec_draft_limit(2, 31, 32) == 0);
static_assert(spec_draft_limit(2, 32, 32) == 2);
static_assert(spec_draft_limit(2, 63, 32) == 0);
static_assert(spec_draft_limit(2, 31, 0) == 2);

constexpr bool counts_shortened_windows() {
    strata::qwen35::SpecCounts counts;
    int pos = 30;
    pos += 1 + counts.add({spec_draft_limit(2, pos, 32), 0});
    pos += 1 + counts.add({spec_draft_limit(2, pos, 32), 0});
    pos += 1 + counts.add({spec_draft_limit(2, pos, 32), 1});
    return pos == 34 && counts.offered == 3 && counts.accepted == 1;
}

static_assert(counts_shortened_windows());

int main() {}
