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
//                                        card's position-keyed hash, mark "trunk on card" (a part of milestone 2; the
//                                        first safe request also needs residents and the cold path); takes the shared
//                                        GPU lock ${XDG_RUNTIME_DIR:-/run/user/UID}/gpu.lock, waits for it, holds it
//                                        until the card memory is freed, and leaves the wait out of the times;
//                                        prints the upload's seconds (read, card copy and hash) besides the milestones
// Locks: real work first takes ${XDG_RUNTIME_DIR:-/run/user/UID}/nano-model.lock (one Nano model reader at a time),
// then, for a card, the GPU lock: always in this order. --model-lock-fd FD and --lock-fd FD take descriptors from a
// caller that already holds them (a quiet-window runner); each is checked to be that lock file and to hold it.
// Every real-work option passes live admission (12 GiB reserve by default) first, and checks the owner's 8 GiB
// floor (untouched memory) before and after its work; a breach fails the run.
// The model path is a parameter; nothing here names a location on the build machine.
#include "loader.hpp"
#include "memory.hpp"
#if defined(NANO_CUDA)
#include "upload.hpp"
#endif

#include <fcntl.h>
#include <sys/file.h>
#include <sys/stat.h>
#include <unistd.h>

#include <atomic>
#include <memory>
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
// The shared GPU lock of the machine: exclusive flock, file opened in a creating mode (its folder is a tmpfs). Held
// by the object; declared before any card memory, so it is released only after that memory is freed.
#endif

// A shared lock in the runtime folder (opened in a creating mode: the folder is a tmpfs), held until destruction.
// Given a caller's descriptor, it checks that the descriptor is this file and holds the lock (a non-blocking flock
// succeeds at once only on the holder's own open description, or on a free lock, which it then holds), and leaves
// the descriptor open for the caller.
struct RuntimeLock {
    int fd = -1;
    bool own = false;
    double waited_s = 0;
    RuntimeLock(const char* file, const char* passed_fd) {
        const char* rt = std::getenv("XDG_RUNTIME_DIR");
        const std::string path = (rt && *rt ? std::string(rt) : "/run/user/" + std::to_string(getuid())) + "/" + file;
        if (passed_fd) {
            fd = std::atoi(passed_fd);
            struct stat a{}, b{};
            if (fstat(fd, &a) != 0 || stat(path.c_str(), &b) != 0 || a.st_dev != b.st_dev || a.st_ino != b.st_ino)
                throw std::runtime_error(std::string("descriptor ") + passed_fd + " is not " + path);
            if (flock(fd, LOCK_EX | LOCK_NB) != 0)
                throw std::runtime_error(std::string("descriptor ") + passed_fd + " does not hold " + path);
            return;
        }
        fd = open(path.c_str(), O_WRONLY | O_CREAT | O_APPEND | O_CLOEXEC, 0644);
        if (fd < 0) throw std::runtime_error("cannot open " + path);
        own = true;
        std::fprintf(stderr, "waiting for %s\n", file);
        const auto t0 = Clock::now();
        if (flock(fd, LOCK_EX) != 0) { close(fd); throw std::runtime_error("flock on " + path + " failed"); }
        waited_s = std::chrono::duration<double>(Clock::now() - t0).count();
    }
    ~RuntimeLock() { if (own) close(fd); }
    RuntimeLock(const RuntimeLock&) = delete;
    RuntimeLock& operator=(const RuntimeLock&) = delete;
};

// The owner's floor: memory that the engine never touches (MemAvailable minus the model's resident mapped pages)
// stays at least 8 GiB. Checked before work with the bytes the work may add, and after it; a breach fails the run.
constexpr uint64_t kFloor = 8 * kGiB;
uint64_t mapped_resident(const Model& m) {
    uint64_t r = 0;
    for (const Tensor& t : m.tensors()) r += resident_bytes(m.data(t), t.bytes);
    return r;
}
void require_floor(const Model& m, uint64_t extra, const char* when) {
    const MemInfo info = read_meminfo();
    if (info.available == 0) throw std::runtime_error("no MemAvailable sample; refused");
    const int64_t q = Guard::quantity(info, mapped_resident(m)) - int64_t(extra);
    if (q < int64_t(kFloor))
        throw std::runtime_error(std::string("memory floor: ") + std::to_string(q >> 20) + " MiB untouched " + when +
                                 ", below the owner's 8 GiB");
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

        const bool work = flag(argc, argv, "--read-trunk") || arg(argc, argv, "--warm-block") || arg(argc, argv, "--upload-trunk");
        if (const char* r = arg(argc, argv, "--reserve-gib"); r && std::atof(r) < 8.0)
            throw std::runtime_error("--reserve-gib below the owner's 8 GiB is refused");
        if (work && arg(argc, argv, "--meminfo"))
            throw std::runtime_error("--meminfo (a simulated machine) only with --admission alone, never before real work");
        // one Nano model reader at a time, taken before the GPU lock; held until the end of main
        std::unique_ptr<RuntimeLock> model_lock;
        if (work) {
            model_lock = std::make_unique<RuntimeLock>("nano-model.lock", arg(argc, argv, "--model-lock-fd"));
            ms.exclude(model_lock->waited_s);
        }
        if (flag(argc, argv, "--admission") || work) {      // real work always passes live admission first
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
            require_floor(m, 0, "after the trunk read");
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
            require_floor(m, b.up_exps->bytes + b.down_exps->bytes - before, "if the block became resident");
            std::vector<ReadItem> items;
            for (int e = 0; e < Dims::experts; ++e) expert_items(b, e, 0, items);
            std::vector<TensorCheck> checks(1);
            QueuedReader reader(argv[1], 4, 8ull << 20, false);
            const ReadStats s = reader.run(items, [](const ReadItem&, uint64_t, const uint8_t*, uint64_t) {}, checks);
            const uint64_t after = resident_bytes(up, b.up_exps->bytes) + resident_bytes(down, b.down_exps->bytes);
            require_floor(m, 0, "after warming the block");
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
            require_floor(m, 0, "before the upload");
            RuntimeLock lock("gpu.lock", arg(argc, argv, "--lock-fd"));     // released after the arena below is freed
            ms.exclude(lock.waited_s);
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
            const auto up0 = Clock::now();
            const ReadStats s = reader.run(items, [&](const ReadItem& it, uint64_t at, const uint8_t* p, uint64_t n) {
                card.put(it.dest + at, p, n);
                host_hash += upload_host_hash(it.dest + at, p, n);
            }, checks);
            uint64_t bad = 0;
            for (const TensorCheck& k : checks) bad += k.bad;
            const uint64_t dh = card.device_hash();
            const double upload_s = std::chrono::duration<double>(Clock::now() - up0).count();
            if (dh == host_hash.load() && bad == 0 && s.bytes == c.trunk_bytes) ms.mark_trunk_on_card();
            require_floor(m, 0, "after the upload");
            std::printf("trunk on card %s: %llu bytes in %llu requests, arena %llu bytes, non-finite values %llu, "
                        "hash host %016llx card %016llx: %s\nupload %.3f s (reader %.3f s), %.2f GB/s\n%s"
                        "(GPU lock wait %.1f s excluded)\n",
                        dv, (unsigned long long) s.bytes, (unsigned long long) s.requests, (unsigned long long) arena,
                        (unsigned long long) bad, (unsigned long long) host_hash.load(), (unsigned long long) dh,
                        dh == host_hash.load() ? "equal" : "DIFFERENT", upload_s, s.seconds, double(s.bytes) / upload_s / 1e9,
                        ms.report().c_str(), lock.waited_s);
            if (ms.trunk_on_card_s < 0) return 1;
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
