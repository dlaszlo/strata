// nano-load: the strict binding, the admission check and the queued reads of the Nano loader, run on the real file.
//
//   nano-load MODEL                      bind the file, print the census and the block kinds (milestone 1)
//   nano-load MODEL --admission [--meminfo FILE] [--reserve-gib N] [--slots-4060 N] [--slots-4070 N]
//                                        plan the footprint and admit or refuse (exit 3 when refused)
//   nano-load MODEL --read-trunk [--threads N] [--buffered]
//                                        read the whole trunk through the queue with the content checks, no card
//   nano-load MODEL --warm-block B       read one routed block's experts as host tier (buffered, mapped), report
//                                        how much of the mapping became resident and the guard quantity
//   nano-load MODEL --upload-trunk DEV [--threads N]
//                                        read the trunk (O_DIRECT) straight onto card DEV, compare the host's and the
//                                        card's position-keyed hash, mark milestone 2 (first safe request); takes the
//                                        shared GPU lock ${XDG_RUNTIME_DIR:-/run/user/UID}/gpu.lock and waits for it
// The model path is a parameter; nothing here names a location on the build machine.
#include "loader.hpp"
#include "memory.hpp"
#if defined(NANO_CUDA)
#include "upload.hpp"

#include <fcntl.h>
#include <sys/file.h>
#include <unistd.h>
#endif

#include <atomic>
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
#if defined(NANO_CUDA)
// The shared GPU lock of the machine: exclusive flock, file opened in a creating mode (its folder is a tmpfs).
int take_gpu_lock() {
    const char* rt = std::getenv("XDG_RUNTIME_DIR");
    const std::string dir = rt && *rt ? rt : "/run/user/" + std::to_string(getuid());
    const int fd = open((dir + "/gpu.lock").c_str(), O_WRONLY | O_CREAT | O_APPEND | O_CLOEXEC, 0644);
    if (fd < 0) throw std::runtime_error("cannot open the GPU lock in " + dir);
    std::fprintf(stderr, "waiting for the GPU lock\n");
    if (flock(fd, LOCK_EX) != 0) throw std::runtime_error("flock on the GPU lock failed");
    return fd;
}
#endif
const char* kind_name(const Block& b) {
    if (b.mixer == Mixer::Recurrent && b.ffn == Ffn::Dense) return "recurrent+dense";
    if (b.mixer == Mixer::Recurrent && b.ffn == Ffn::None) return "recurrent";
    if (b.mixer == Mixer::Attention) return "attention+experts";
    return "recurrent+experts";
}
}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: nano-load MODEL [--admission ...|--read-trunk ...|--warm-block B|--upload-trunk DEV]\n");
        return 2;
    }
    try {
        Milestones ms;
        Model m(argv[1]);
        ms.mark_bound();
        const Census& c = m.census();
        std::printf("bound %llu tensors in %.3f s\n", (unsigned long long) c.tensors, ms.bound_s);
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

        if (flag(argc, argv, "--read-trunk")) {
            const auto ts = trunk_tensors(m);
            std::vector<TensorCheck> checks(ts.size());
            const char* th = arg(argc, argv, "--threads");
            QueuedReader reader(argv[1], th ? std::atoi(th) : 4, 8ull << 20, !flag(argc, argv, "--buffered"));
            const ReadStats s = reader.run(whole_tensors(ts), [](const ReadItem&, uint64_t, const uint8_t*, uint64_t) {}, checks);
            uint64_t bad = 0, bytes = 0;
            for (size_t i = 0; i < ts.size(); ++i) {
                bad += checks[i].bad;
                bytes += checks[i].bytes;
                if (checks[i].bytes != ts[i]->bytes) throw std::runtime_error("check did not see all of " + ts[i]->name);
            }
            std::printf("trunk read: %llu bytes in %llu requests, %.2f s (functional only, not a timing run); "
                        "non-finite values %llu\n",
                        (unsigned long long) s.bytes, (unsigned long long) s.requests, s.seconds, (unsigned long long) bad);
            for (const Tensor* t : trunk_down_matrices(m)) {
                for (size_t i = 0; i < ts.size(); ++i)
                    if (ts[i] == t)
                        std::printf("smallest non-zero weight %-28s %.9g (2^%d)\n", t->name.c_str(),
                                    double(checks[i].min_nonzero), std::ilogb(checks[i].min_nonzero));
            }
            if (bad || bytes != c.trunk_bytes) return 1;
        }

        if (const char* bs = arg(argc, argv, "--warm-block")) {
            const int bi = std::atoi(bs);
            if (bi < 0 || bi >= Dims::blocks || m.blocks()[bi].ffn != Ffn::Routed)
                throw std::runtime_error("--warm-block needs a routed block");
            const Block& b = m.blocks()[bi];
            const uint8_t* up = m.data(*b.up_exps);
            const uint8_t* down = m.data(*b.down_exps);
            const uint64_t before = resident_bytes(up, b.up_exps->bytes) + resident_bytes(down, b.down_exps->bytes);
            std::vector<ReadItem> items;
            for (int e = 0; e < Dims::experts; ++e) expert_items(b, e, 0, items);
            std::vector<TensorCheck> checks(1);
            QueuedReader reader(argv[1], 4, 8ull << 20, false);
            const ReadStats s = reader.run(items, [](const ReadItem&, uint64_t, const uint8_t*, uint64_t) {}, checks);
            const uint64_t after = resident_bytes(up, b.up_exps->bytes) + resident_bytes(down, b.down_exps->bytes);
            const MemInfo info = read_meminfo();
            std::printf("block %d host tier: %llu bytes read in %.2f s, NaN scales %llu; resident before %s, after %s; "
                        "guard quantity (MemAvailable - resident mapped) %s\n",
                        bi, (unsigned long long) s.bytes, s.seconds, (unsigned long long) checks[0].bad,
                        gib(before).c_str(), gib(after).c_str(),
                        gib(uint64_t(std::max<int64_t>(0, Guard::quantity(info, after)))).c_str());
            if (checks[0].bad || after < b.up_exps->bytes + b.down_exps->bytes - 2 * 4096) return 1;
        }
        if (const char* dv = arg(argc, argv, "--upload-trunk")) {
#if defined(NANO_CUDA)
            const int lock = take_gpu_lock();
            const auto ts = trunk_tensors(m);
            std::vector<ReadItem> items = whole_tensors(ts);
            uint64_t arena = 0;
            for (ReadItem& it : items) {                 // each tensor at a 256-byte aligned arena offset
                it.dest = arena;
                arena = (arena + it.bytes + 255) & ~255ull;
            }
            CardArena card(std::atoi(dv), arena);
            std::atomic<uint64_t> host_hash{0};
            std::vector<TensorCheck> checks(ts.size());
            const char* th = arg(argc, argv, "--threads");
            QueuedReader reader(argv[1], th ? std::atoi(th) : 4, 8ull << 20, true);
            const ReadStats s = reader.run(items, [&](const ReadItem& it, uint64_t at, const uint8_t* p, uint64_t n) {
                card.put(it.dest + at, p, n);
                host_hash += upload_host_hash(it.dest + at, p, n);
            }, checks);
            uint64_t bad = 0;
            for (const TensorCheck& k : checks) bad += k.bad;
            const uint64_t dh = card.device_hash();
            if (dh == host_hash.load() && bad == 0 && s.bytes == c.trunk_bytes) ms.mark_first_safe();
            std::printf("trunk on card %s: %llu bytes in %llu requests, arena %llu bytes, non-finite values %llu, "
                        "hash host %016llx card %016llx: %s\n%s(functional only, not a timing run)\n",
                        dv, (unsigned long long) s.bytes, (unsigned long long) s.requests, (unsigned long long) arena,
                        (unsigned long long) bad, (unsigned long long) host_hash.load(), (unsigned long long) dh,
                        dh == host_hash.load() ? "equal" : "DIFFERENT", ms.report().c_str());
            close(lock);
            if (ms.first_safe_s < 0) return 1;
#else
            (void) dv;
            throw std::runtime_error("--upload-trunk needs a build with CUDA");
#endif
        }
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "nano-load: %s\n", e.what());
        return 1;
    }
}
