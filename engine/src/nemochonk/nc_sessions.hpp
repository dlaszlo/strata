// One live KV. Only a trusted local launcher may grant a disk slot.
// Ownership selects a candidate. NcEngine::park_load still checks every row.
#pragma once
#include "nc_engine.hpp"
#include <cstdio>
#include <algorithm>
#include <cerrno>
#include <string>
#ifdef __linux__
#include <fcntl.h>
#include <sys/file.h>
#include <sys/stat.h>
#include <sys/statvfs.h>
#include <unistd.h>
#endif

namespace strata::nemochonk {
class NcSessions {
    std::string root_, live_;
#ifdef __linux__
    int dir_ = -1, owner_ = -1;

    struct Lock {
        int fd;
        explicit Lock(int d) : fd(::flock(d, LOCK_EX) ? -1 : d) {}
        ~Lock() { if (fd >= 0) ::flock(fd, LOCK_UN); }
    };

    static bool private_file(const struct stat& st) {
        return S_ISREG(st.st_mode) && st.st_uid == ::geteuid() &&
               !(st.st_mode & 0077) && st.st_nlink == 1;
    }

    // Only fixed names are opened. The request never supplies a pathname.
    std::string slot(const std::string& tag) const {
        if (tag.size() != 32 || tag.find_first_not_of("0123456789abcdef") != std::string::npos) return {};
        for (int i = 0; i < 4; ++i) {
            const auto key = std::to_string(i) + ".lease";
            int fd = ::openat(dir_, key.c_str(), O_RDONLY | O_NONBLOCK | O_CLOEXEC | O_NOFOLLOW);
            if (fd < 0) continue;
            struct stat st{};
            char bytes[32];
            bool ok = ::fstat(fd, &st) == 0 && private_file(st) && st.st_size == 32 &&
                      ::read(fd, bytes, 32) == 32 && tag.compare(0, 32, bytes, 32) == 0;
            ::close(fd);
            if (ok) return std::to_string(i) + ".ncp";
        }
        return {};
    }

    uint64_t room() const {
        // Leave 512 MiB within the shared 8 GiB for projections, transient
        // image data and metadata. One anonymous writer under the same lock.
        uint64_t left = 7680ULL << 20;
        for (int i = 0; i < 4; ++i) {
            struct stat st{};
            auto name = std::to_string(i) + ".ncp";
            if (::fstatat(dir_, name.c_str(), &st, AT_SYMLINK_NOFOLLOW)) {
                if (errno == ENOENT) continue;
                return 0;
            }
            if (!private_file(st) || (uint64_t)st.st_size >= left) return 0;
            left -= (uint64_t)st.st_size;
        }
        struct statvfs v{};
        if (::fstatvfs(dir_, &v)) return 0;
        uint64_t free = v.f_bavail * (uint64_t)v.f_frsize;
        constexpr uint64_t floor = (4ULL << 30) + (512ULL << 20);
        return free <= floor ? 0 : std::min(left, free - floor);
    }

    bool store(NcEngine& eng, int pos, std::string& err) {
        if (pos <= 0) return true;
        const auto name = slot(live_);
        if (name.empty()) return true; // retired or one-shot
        const auto available = room();
        if (available && eng.park_save(root_ + "/" + name, pos, err, available)) {
            std::fprintf(stderr, "[nc] parked %d prompt tokens in %s\n", pos, name.c_str());
            return true;
        }
        if (err == "copying GPU state" || eng.peer_timed_out()) return false;
        std::fprintf(stderr, "[nc] skipped session save: %s\n", available ? err.c_str() : "storage limit");
        err.clear();
        return true;
    }
#endif
public:
    bool open(const std::string& root) {
#ifdef __linux__
        root_ = root;
        dir_ = ::open(root.c_str(), O_RDONLY | O_CLOEXEC | O_DIRECTORY | O_NOFOLLOW);
        struct stat st{};
        if (dir_ < 0 || ::fstat(dir_, &st) || st.st_uid != ::geteuid() || (st.st_mode & 0077)) return false;
        owner_ = ::openat(dir_, "engine.lock", O_RDWR | O_CREAT | O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC, 0600);
        return owner_ >= 0 && !::fstat(owner_, &st) && private_file(st) && !st.st_size &&
               !::flock(owner_, LOCK_EX | LOCK_NB);
#else
        return false;
#endif
    }

    ~NcSessions() {
#ifdef __linux__
        if (owner_ >= 0) ::close(owner_);
        if (dir_ >= 0) ::close(dir_);
#endif
    }

    // Called after validation and image expansion, before the first
    // potentially destructive reuse_prefix. No slot has two owners.
    int resume(NcEngine& eng, int& pos, const std::string& tag, const std::vector<int>& ids,
               const NcImagePrefix* image, std::string& err) {
#ifdef __linux__
        Lock lock(dir_);
        if (lock.fd < 0) { err = "session lock failed"; return -1; }
        const auto name = slot(tag);
        const auto next = name.empty() ? std::string{} : tag;
        if (!next.empty() && next == live_) {
            // STOP may interrupt this turn. Only keep a revalidated cut,
            // never a later position from a superseded branch.
            pos = eng.reuse_prefix(ids.data(), (int)ids.size(), err, image);
            return pos;
        }
        if (!store(eng, pos, err)) return -1;
        pos = 0;
        live_.clear();
        if (eng.reuse_prefix(nullptr, 0, err) < 0) return -1;
        if (name.empty()) return 0;
        live_ = next;
        struct stat st{};
        if (::fstatat(dir_, name.c_str(), &st, AT_SYMLINK_NOFOLLOW)) {
            if (errno == ENOENT) return 0;
            err = "cannot inspect session file";
            return -1;
        }
        if (!private_file(st)) { err = "unsafe session file"; return -1; }
        int reused = eng.park_load(root_ + "/" + name, ids.data(), (int)ids.size(), err, image);
        if (reused < 0) return -1;
        if (!reused && (err == "cannot open private checkpoint" || err == "checkpoint read unavailable")) {
            // Keep a potentially valid file. No write can replace it.
            std::fprintf(stderr, "[nc] session read unavailable, using full prompt\n");
            live_.clear();
            err.clear();
            return 0;
        }
        if (reused) std::fprintf(stderr, "[nc] restored %d prompt tokens from %s\n", reused, name.c_str());
        else std::fprintf(stderr, "[nc] discarded session checkpoint: %s\n", err.c_str());
        // Single-use transfer. A changed input under this same lease
        // supersedes the old one. A different lease never reaches this file.
        if (::unlinkat(dir_, name.c_str(), 0)) { err = "cannot retire session file"; return -1; }
        err.clear();
        pos = reused; // keep the restored checkpoint eligible across STOP
        return reused;
#else
        return -1;
#endif
    }

    bool finish(NcEngine& eng, int pos) {
#ifdef __linux__
        Lock lock(dir_);
        std::string err;
        return lock.fd >= 0 && store(eng, pos, err);
#else
        return false;
#endif
    }
};
}
