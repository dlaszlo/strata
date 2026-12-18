// nano-load: the strict binding and the admission check of the Nano loader, run on the real file.
//
//   nano-load MODEL                      bind the file, print the census and the block kinds (milestone 1)
//   nano-load MODEL --admission [--meminfo FILE] [--reserve-gib N] [--slots-4060 N] [--slots-4070 N]
//                                        plan the footprint and admit or refuse (exit 3 when refused)
// The model path is a parameter; nothing here names a location on the build machine.
#include "memory.hpp"

#include <chrono>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

using namespace strata::nano;

namespace {
const char* arg(int argc, char** argv, const char* name) {
    for (int i = 2; i + 1 < argc; ++i)
        if (!std::strcmp(argv[i], name)) return argv[i + 1];
    return nullptr;
}
bool flag(int argc, char** argv, const char* name) {
    for (int i = 2; i < argc; ++i)
        if (!std::strcmp(argv[i], name)) return true;
    return false;
}
const char* kind_name(const Block& b) {
    if (b.mixer == Mixer::Recurrent && b.ffn == Ffn::Dense) return "recurrent+dense";
    if (b.mixer == Mixer::Recurrent && b.ffn == Ffn::None) return "recurrent";
    if (b.mixer == Mixer::Attention) return "attention+experts";
    return "recurrent+experts";
}
}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: nano-load MODEL [--admission ...]\n");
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

        if (flag(argc, argv, "--admission")) {
            const char* mi = arg(argc, argv, "--meminfo");
            const MemInfo info = mi ? read_meminfo(mi) : read_meminfo();
            const char* r = arg(argc, argv, "--reserve-gib");
            SlotPlan slots;
            if (const char* s = arg(argc, argv, "--slots-4060")) slots.slots_4060 = uint32_t(std::atoi(s));
            if (const char* s = arg(argc, argv, "--slots-4070")) slots.slots_4070 = uint32_t(std::atoi(s));
            const Admission a = admit(info, plan_layouts(slots), r ? uint64_t(std::atof(r) * double(kGiB)) : kDefaultReserve);
            std::printf("%s", a.report.c_str());
            if (!a.admitted) return 3;
        }

        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "nano-load: %s\n", e.what());
        return 1;
    }
}
