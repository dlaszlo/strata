// The two runtime locks of a Nano job that uses a card, taken as a pair (owner rules: nano-model.lock first, then
// the shared gpu.lock; both in ${XDG_RUNTIME_DIR:-/run/user/UID}, opened in a creating mode).
#pragma once

#include <fcntl.h>
#include <signal.h>
#include <sys/file.h>
#include <sys/time.h>
#include <sys/stat.h>
#include <unistd.h>

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <thread>

namespace strata::nano::locks {

// nano-model.lock and gpu.lock as a pair, in that order. The model lock is waited for in the kernel's queue (a
// blocking flock, so this job keeps its turn among the other Nano jobs, bounded by an alarm); the GPU lock is then
// only tried: when it is busy the model lock is released again, so no Nano job waits behind a holder that itself
// waits, and the pair is queued for again after 2 s. The whole wait is bounded by `wait_minutes`.
struct Pair {
    int model = -1, gpu = -1;
    static int open_lock(const char* file) {
        const char* rt = std::getenv("XDG_RUNTIME_DIR");
        const std::string path = (rt && *rt ? std::string(rt) : "/run/user/" + std::to_string(getuid())) + "/" + file;
        const int fd = ::open(path.c_str(), O_WRONLY | O_CREAT | O_APPEND | O_CLOEXEC, 0644);
        if (fd < 0) throw std::runtime_error("cannot open " + path);
        return fd;
    }
    static void on_alarm(int) {}
    // a blocking flock that gives up after `seconds` (SIGALRM without SA_RESTART interrupts it)
    static bool flock_for(int fd, double seconds) {
        if (seconds <= 0) return flock(fd, LOCK_EX | LOCK_NB) == 0;
        struct sigaction sa{}, old{};
        sa.sa_handler = on_alarm;
        sigemptyset(&sa.sa_mask);
        sa.sa_flags = 0;
        sigaction(SIGALRM, &sa, &old);
        struct itimerval t{}, none{};
        t.it_value.tv_sec = time_t(seconds);
        t.it_value.tv_usec = suseconds_t((seconds - double(time_t(seconds))) * 1e6);
        if (t.it_value.tv_sec == 0 && t.it_value.tv_usec == 0) t.it_value.tv_usec = 1;
        setitimer(ITIMER_REAL, &t, nullptr);
        const int rc = flock(fd, LOCK_EX);
        setitimer(ITIMER_REAL, &none, nullptr);
        sigaction(SIGALRM, &old, nullptr);
        return rc == 0;
    }
    bool take(double wait_minutes) {
        model = open_lock("nano-model.lock");
        gpu = open_lock("gpu.lock");
        const auto until = std::chrono::steady_clock::now() + std::chrono::duration<double>(wait_minutes * 60.0);
        for (bool said = false;; said = true) {
            if (!said) std::fprintf(stderr, "waiting for nano-model.lock and gpu.lock (at most %.0f min)\n", wait_minutes);
            const double left = std::chrono::duration<double>(until - std::chrono::steady_clock::now()).count();
            if (flock_for(model, left)) {
                if (flock(gpu, LOCK_EX | LOCK_NB) == 0) {
                    std::fprintf(stderr, "holding nano-model.lock and gpu.lock\n");
                    return true;
                }
                flock(model, LOCK_UN);
            }
            if (std::chrono::steady_clock::now() > until) return false;
            std::this_thread::sleep_for(std::chrono::seconds(2));
        }
    }
    // Descriptors a caller already holds (inherited from a launcher that took the pair, model lock first): each must
    // be that lock file and hold its lock (a fresh open cannot get it; flock on the descriptor itself succeeds).
    void adopt(int model_fd, int gpu_fd) {
        model = check_held(model_fd, "nano-model.lock");
        gpu = check_held(gpu_fd, "gpu.lock");
        std::fprintf(stderr, "holding nano-model.lock and gpu.lock (inherited descriptors %d, %d)\n", model_fd, gpu_fd);
    }
    static int check_held(int fd, const char* file) {
        const char* rt = std::getenv("XDG_RUNTIME_DIR");
        const std::string path = (rt && *rt ? std::string(rt) : "/run/user/" + std::to_string(getuid())) + "/" + file;
        struct stat a{}, b{};
        if (fd < 0 || fstat(fd, &a) != 0 || stat(path.c_str(), &b) != 0 || a.st_dev != b.st_dev || a.st_ino != b.st_ino)
            throw std::runtime_error("descriptor " + std::to_string(fd) + " is not " + path);
        // first a fresh open of the file: it must not get the lock (a free lock is an error, not taken here)
        const int probe = ::open(path.c_str(), O_WRONLY | O_CREAT | O_APPEND | O_CLOEXEC, 0644);
        if (probe < 0) throw std::runtime_error("cannot open " + path);
        const bool free_lock = flock(probe, LOCK_EX | LOCK_NB) == 0;
        if (free_lock) flock(probe, LOCK_UN);
        ::close(probe);
        if (free_lock) throw std::runtime_error("descriptor " + std::to_string(fd) + " does not hold " + path + " (the lock is free)");
        if (flock(fd, LOCK_EX | LOCK_NB) != 0)
            throw std::runtime_error("descriptor " + std::to_string(fd) + " does not hold " + path + " (another process does)");
        return fd;
    }
    ~Pair() {   // released in the reverse order
        if (gpu >= 0) ::close(gpu);
        if (model >= 0) ::close(model);
    }
};

}  // namespace strata::nano::locks
