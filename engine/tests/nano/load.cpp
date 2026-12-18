// nano-load: the strict binding of the Nano loader, run on the real file.
//
//   nano-load MODEL                      bind the file, print the census and the block kinds (milestone 1)
// The model path is a parameter; nothing here names a location on the build machine.
#include "model.hpp"

#include <chrono>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

using namespace strata::nano;

namespace {
const char* kind_name(const Block& b) {
    if (b.mixer == Mixer::Recurrent && b.ffn == Ffn::Dense) return "recurrent+dense";
    if (b.mixer == Mixer::Recurrent && b.ffn == Ffn::None) return "recurrent";
    if (b.mixer == Mixer::Attention) return "attention+experts";
    return "recurrent+experts";
}
}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: nano-load MODEL\n");
        return 2;
    }
    try {
        const auto t0 = std::chrono::steady_clock::now();
        Model m(argv[1]);
        const double bound_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        const Census& c = m.census();
        std::printf("bound %llu tensors in %.3f s\n", (unsigned long long) c.tensors, bound_s);
        std::printf("F32   %llu tensors %llu bytes\nBF16  %llu tensors %llu bytes\nMXFP4 %llu tensors %llu bytes\n",
                    (unsigned long long) c.f32_count, (unsigned long long) c.f32_bytes,
                    (unsigned long long) c.bf16_count, (unsigned long long) c.bf16_bytes,
                    (unsigned long long) c.mxfp4_count, (unsigned long long) c.mxfp4_bytes);
        std::printf("trunk %llu bytes, embedding %llu bytes, expert banks %llu bytes: equal to the plan's census\n",
                    (unsigned long long) c.trunk_bytes, (unsigned long long) c.embedding_bytes,
                    (unsigned long long) c.expert_bank_bytes);
        std::string kinds;
        for (const Block& b : m.blocks()) kinds += std::to_string(b.index) + ":" + kind_name(b) + " ";
        std::printf("blocks %s\n", kinds.c_str());

        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "nano-load: %s\n", e.what());
        return 1;
    }
}
