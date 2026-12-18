// The two runtime locks of a Nano job that uses a card, taken as a pair (owner rules: nano-model.lock first, then
// the shared gpu.lock; both in ${XDG_RUNTIME_DIR:-/run/user/UID}, opened in a creating mode).
#pragma once

#include <fcntl.h>
#include <sys/file.h>
#include <unistd.h>

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <thread>

namespace strata::nano::locks {

// nano-model.lock and gpu.lock as a pair, in that order, both without blocking: when the GPU lock is busy the model
// lock is released again, so no other Nano job waits behind a holder that itself waits. Retried every 5 s.
struct Pair {
    int model = -1, gpu = -1;
    static int open_lock(const char* file) {
        const char* rt = std::getenv("XDG_RUNTIME_DIR");
        const std::string path = (rt && *rt ? std::string(rt) : "/run/user/" + std::to_string(getuid())) + "/" + file;
        const int fd = ::open(path.c_str(), O_WRONLY | O_CREAT | O_APPEND | O_CLOEXEC, 0644);
        if (fd < 0) throw std::runtime_error("cannot open " + path);
        return fd;
    }
    bool take(double wait_minutes) {
        model = open_lock("nano-model.lock");
        gpu = open_lock("gpu.lock");
        const auto until = std::chrono::steady_clock::now() + std::chrono::duration<double>(wait_minutes * 60.0);
        for (bool said = false;; said = true) {
            if (flock(model, LOCK_EX | LOCK_NB) == 0) {
                if (flock(gpu, LOCK_EX | LOCK_NB) == 0) {
                    std::fprintf(stderr, "holding nano-model.lock and gpu.lock\n");
                    return true;
                }
                flock(model, LOCK_UN);
            }
            if (std::chrono::steady_clock::now() > until) return false;
            if (!said) std::fprintf(stderr, "waiting for nano-model.lock and gpu.lock (at most %.0f min)\n", wait_minutes);
            std::this_thread::sleep_for(std::chrono::seconds(5));
        }
    }
    ~Pair() {   // released in the reverse order
        if (gpu >= 0) ::close(gpu);
        if (model >= 0) ::close(model);
    }
};

}  // namespace strata::nano::locks
