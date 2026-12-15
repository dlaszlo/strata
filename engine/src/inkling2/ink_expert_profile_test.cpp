#include "ink_expert_profile.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

int main() {
    using namespace ink2;
    int bad = 0;
    auto chk = [&](bool c, const char* what) { if (!c) { std::fprintf(stderr, "FAIL: %s\n", what); ++bad; } };

    // round trip
    InkExpertProfile p;
    p.layers = 2; p.experts = 4; p.model_bytes = 12345;
    p.cnt = {0, 5, 1, 0, 8, 0, 8, 2};
    const char* tmpdir = std::getenv("TMPDIR");
    const std::string path = std::string(tmpdir && *tmpdir ? tmpdir : "/tmp") + "/ink_expert_profile_test.bin";
    std::string err;
    chk(p.save(path, err), "save");
    InkExpertProfile q;
    chk(q.load(path, err), "load");
    chk(q.layers == 2 && q.experts == 4 && q.model_bytes == 12345 && q.cnt == p.cnt, "the same profile comes back");
    chk(q.matches(2, 4, 12345) && !q.matches(2, 4, 12346) && !q.matches(3, 4, 12345), "matches checks the shape and the model file's size");
    std::remove(path.c_str());
    chk(!q.load(path, err) && q.empty(), "a missing file is refused and leaves the profile empty");

    // reorder: most picked first, the pack's order between equal counts
    std::vector<int> order = {0, 1, 2, 3, 4, 5, 6, 7};
    ink_profile_reorder(order, p.cnt, [](int di) { return di; });
    chk(order == std::vector<int>({4, 6, 1, 7, 2, 0, 3, 5}), "reorder by count, stable");

    // usage: layer 1 has 18 picks = 9 visits at top_k 2; expert 0 is picked 8 / 9 of the visits; the layer runs 3 times a token;
    // a round every 4 tokens, decay 0.95: 8/9 * 3 * 4 / 0.05
    const auto u = ink_profile_usage(p, 2, 4, 0.95f, [](int l) { return l == 1 ? 3 : 1; });
    chk(std::fabs(u[4] - (float)(8.0 / 9.0 * 3.0 * 4.0 / 0.05)) < 1e-3f, "steady-state usage of a looped layer's expert");
    chk(u[0] == 0.0f && std::fabs(u[1] - (float)(5.0 / 3.0 * 4.0 / 0.05)) < 1e-3f, "layer 0: 6 picks = 3 visits");

    if (bad == 0) std::printf("ink_expert_profile_test: all passed\n");
    return bad ? 1 : 0;
}
