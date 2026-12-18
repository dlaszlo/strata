// Locks and the memory floor for the Nano step-5 test drivers (nano-experts-t1, nano-experts-t3).
//
// Locks (the owner's rules, same as nano-load): a run that reads the Nano model first takes
// ${XDG_RUNTIME_DIR:-/run/user/UID}/nano-model.lock, then, for a card, the shared GPU lock gpu.lock; always in this
// order, each held until the end of the run (declare the lock objects before any model mapping or card memory, so
// that they are released only after those are gone). --model-lock-fd FD / --lock-fd FD take descriptors a caller
// already holds; each is checked to be that file and to hold the lock.
//
// Floor: memory the engine never touches (MemAvailable minus the model's resident mapped pages, Guard::quantity of
// memory.hpp) must stay at least 8 GiB after the bytes a step is about to allocate; a breach fails the run.
#pragma once

#include "memory.hpp"
#include "model.hpp"

#include <fcntl.h>
#include <sys/file.h>
#include <sys/stat.h>
#include <unistd.h>

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>

namespace strata::nano::testing {

struct RuntimeLock {
    int fd = -1;
    bool own = false;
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
        if (flock(fd, LOCK_EX) != 0) { close(fd); throw std::runtime_error("flock on " + path + " failed"); }
    }
    ~RuntimeLock() { if (own) close(fd); }
    RuntimeLock(const RuntimeLock&) = delete;
    RuntimeLock& operator=(const RuntimeLock&) = delete;
};

constexpr uint64_t kFloor = 8 * kGiB;

inline uint64_t mapped_resident(const Model* m) {
    if (!m) return 0;
    uint64_t r = 0;
    for (const Tensor& t : m->tensors()) r += resident_bytes(m->data(t), t.bytes);
    return r;
}

inline void require_floor(const Model* m, uint64_t extra, const std::string& when) {
    const MemInfo info = read_meminfo();
    if (info.available == 0) throw std::runtime_error("no MemAvailable sample; refused");
    const int64_t q = Guard::quantity(info, mapped_resident(m)) - int64_t(extra);
    if (q < int64_t(kFloor))
        throw std::runtime_error("memory floor: " + std::to_string(q >> 20) + " MiB untouched " + when + ", below the owner's 8 GiB");
}

}  // namespace strata::nano::testing
