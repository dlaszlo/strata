// Linux, one engine per run. Only the local launcher can issue a lease.
// The engine-specific callback verifies geometry, actual tokens and image data.
#pragma once
#include <algorithm>
#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <type_traits>
#include <vector>
#ifdef __linux__
#include <dirent.h>
#include <fcntl.h>
#include <sys/file.h>
#include <sys/stat.h>
#include <sys/statvfs.h>
#include <unistd.h>
#endif

namespace strata::sessions {
class Stream {
    friend class Slots;
    int file_;
    bool writing_;
    uint64_t left_;
    Stream(int file, bool writing, uint64_t left) : file_(file), writing_(writing), left_(left) {}
public:
    int fd() const { return file_; }
    uint64_t remaining() const { return left_; }
    bool writing() const { return writing_; }
    bool bytes(void* data, size_t n) {
#ifdef __linux__
        if (n > left_ || (!data && n)) return false;
        left_ -= n;
        auto p = static_cast<unsigned char*>(data);
        while (n) {
            ssize_t got = writing_ ? ::write(file_, p, n) : ::read(file_, p, n);
            if (got < 0 && errno == EINTR) continue;
            if (got <= 0) return false;
            p += got;
            n -= got;
        }
        return true;
#else
        return false;
#endif
    }
    bool bytes(const void* data, size_t n) {
        return writing_ && bytes(const_cast<void*>(data), n);
    }
    template<class T> bool pod(T& item) {
        static_assert(std::is_trivially_copyable<T>::value);
        return bytes(&item, sizeof(item));
    }
};

class Slots {
    std::string root_, family_, identity_, live_;
    bool memory_only_ = false;
#ifdef __linux__
    struct File {
        int fd = -1;
        File() = default;
        explicit File(int v) : fd(v) {}
        File(const File&) = delete;
        ~File() { if (fd >= 0) ::close(fd); }
    } dir_, owner_;
    struct Guard {
        int dir;
        explicit Guard(int d) : dir(d >= 0 && !::flock(d, LOCK_EX) ? d : -1) {}
        ~Guard() { if (dir >= 0) ::flock(dir, LOCK_UN); }
    };
    bool enabled_ = false;
    static bool hex(const std::string& str, size_t n) {
        return str.size() == n && str.find_first_not_of("0123456789abcdef") == std::string::npos;
    }
    static bool safe(const struct stat& st) {
        return S_ISREG(st.st_mode) && st.st_uid == ::geteuid() && !(st.st_mode & 0077) && st.st_nlink == 1;
    }
    static std::string env(const char* name) {
        auto value = std::getenv(name);
        return value ? value : "";
    }
    int open_read(const std::string& name) const {
        return ::openat(dir_.fd, name.c_str(), O_RDONLY | O_CLOEXEC | O_NOFOLLOW | O_NONBLOCK);
    }
    int slot(const std::string& tag) const {
        if (!enabled_ || !hex(tag, 32)) return -1;
        for (int i = 0; i < 4; ++i) {
            File key(open_read(std::to_string(i) + ".lease"));
            struct stat st{};
            char data[32];
            if (key.fd >= 0 && !::fstat(key.fd, &st) && safe(st) && st.st_size == 32 &&
                ::read(key.fd, data, 32) == 32 && !std::memcmp(data, tag.data(), 32)) return i;
        }
        return -1;
    }
    std::string prefix(int i) const { return std::to_string(i) + "." + family_ + "."; }
    std::string name(int i) const {
        // Do not put bearer tokens in paths or diagnostics. An extra
        // generation stamp protects against interrupted slot retirement.
        uint64_t stamp = 14695981039346656037ULL;
        for (auto c : live_) stamp = (stamp ^ uint8_t(c)) * 1099511628211ULL;
        char buf[17];
        std::snprintf(buf, sizeof buf, "%016llx", (unsigned long long)stamp);
        return prefix(i) + identity_ + "." + buf + ".state";
    }
    template<class Fn> static bool walk(int dir, Fn fn) {
        int copy = ::openat(dir, ".", O_DIRECTORY | O_RDONLY | O_CLOEXEC);
        if (copy < 0) return false;
        DIR* list = ::fdopendir(copy);
        if (!list) { ::close(copy); return false; }
        bool ok = true;
        for (;;) {
            errno = 0;
            auto e = ::readdir(list);
            if (!e) { ok = errno == 0; break; }
            if (!fn(std::string(e->d_name))) { ok = false; break; }
        }
        ::closedir(list);
        return ok;
    }
public:
    static uint64_t room(int dir) {
        uint64_t remaining = 7680ULL << 20;
        if (!walk(dir, [&](const std::string& n) {
            if (n.size() < 5 || n[0] < '0' || n[0] > '3' || n[1] != '.') return true;
            struct stat st{};
            if (::fstatat(dir, n.c_str(), &st, AT_SYMLINK_NOFOLLOW) || !safe(st) ||
                uint64_t(st.st_size) >= remaining) return false;
            remaining -= uint64_t(st.st_size);
            return true;
        })) return 0;
        struct statvfs v{};
        if (::fstatvfs(dir, &v)) return 0;
        const uint64_t free = v.f_bavail * uint64_t(v.f_frsize), reserve = 4608ULL << 20;
        return free <= reserve ? 0 : std::min(remaining, free - reserve);
    }
private:
    // Include bytes written through an engine's existing fd helpers.
    // The checksum covers accidental damage. Never accept imported snapshots.
    bool checksum(int fd, uint64_t size, uint64_t& hash) const {
        std::vector<uint64_t> block(65536);
        hash = 14695981039346656037ULL;
        for (auto c : family_ + identity_ + live_) hash = (hash ^ uint8_t(c)) * 1099511628211ULL;
        uint64_t off = 0;
        while (off < size) {
            size_t n = size_t(std::min<uint64_t>(size - off, block.size()*8));
            block[(n-1)/8] = 0;
            for (size_t pos = 0; pos < n;) {
                ssize_t k = ::pread(fd, reinterpret_cast<char*>(block.data()) + pos, n - pos, off + pos);
                if (k < 0 && errno == EINTR) continue;
                if (k <= 0) return false;
                pos += k;
            }
            for (size_t j = 0; j < (n+7)/8; ++j) hash = (hash ^ block[j]) * 1099511628211ULL;
            off += n;
        }
        hash ^= size;
        return true;
    }
    bool consume(const std::string& filename) {
        if (!::unlinkat(dir_.fd, filename.c_str(), 0)) return true;
        std::fprintf(stderr, "managed sessions: removal failed, disabling reuse\n");
        enabled_ = false;
        return false;
    }
    struct Consume {
        Slots& owner;
        const std::string& path;
        bool active = true;
        bool finish() { active = false; return owner.consume(path); }
        ~Consume() { if (active) owner.consume(path); }
    };
    bool clean_stale(int index) {
        const auto start = prefix(index);
        return walk(dir_.fd, [&](const std::string& n) {
            if (n.compare(0, start.size(), start) || n == name(index) ||
                n.size() != start.size() + 87 || n.substr(n.size()-6) != ".state" ||
                !hex(n.substr(start.size(),64),64) || n[start.size()+64] != '.' ||
                !hex(n.substr(start.size()+65,16),16)) return true;
            struct stat st{};
            return !::fstatat(dir_.fd, n.c_str(), &st, AT_SYMLINK_NOFOLLOW) && safe(st) && consume(n);
        });
    }
#endif
public:
    Slots() {
#ifdef __linux__
        root_ = env("STRATA_SESSION_DIR");
        if (root_.empty()) return;
        family_ = env("STRATA_SESSION_ENGINE");
        identity_ = env("STRATA_SESSION_IDENTITY");
        if (root_[0] != '/' || !hex(identity_,64) ||
            !(family_=="comet" || family_=="hy4" || family_=="inkling" || family_=="tess" ||
              family_=="muse" || family_=="ornith" || family_=="qwen4" || family_=="qwen4one")) return;
        dir_.fd = ::open(root_.c_str(), O_DIRECTORY | O_RDONLY | O_CLOEXEC | O_NOFOLLOW);
        struct stat st{};
        if (dir_.fd < 0 || ::fstat(dir_.fd, &st) || st.st_uid != ::geteuid() || (st.st_mode & 0077)) return;
        owner_.fd = ::openat(dir_.fd, "engine.lock", O_RDWR|O_CREAT|O_CLOEXEC|O_NOFOLLOW|O_NONBLOCK, 0600);
        enabled_ = owner_.fd >= 0 && !::fstat(owner_.fd, &st) && safe(st) && !st.st_size &&
                   !::flock(owner_.fd, LOCK_EX | LOCK_NB);
        if (!enabled_) std::fprintf(stderr, "managed sessions: unsafe or busy directory\n");
#endif
    }
    bool enabled() const {
#ifdef __linux__
        return enabled_;
#else
        return false;
#endif
    }
    bool same(const std::string& tag) const {
#ifdef __linux__
        if (!enabled_ || tag.empty() || live_ != tag) return false;
        Guard lock(dir_.fd);
        return lock.dir >= 0 && slot(tag) >= 0;
#else
        return false;
#endif
    }
    // Two untagged requests may compare their resident prefixes. A rejected
    // or revoked lease is never an untagged request. Disk I/O still requires
    // a nonempty live_ and a fresh lease check under the directory lock.
    bool same_live(const std::string& tag) const {
        return tag.empty() ? memory_only_ : same(tag);
    }
    bool select(const std::string& tag) {
        live_.clear();
        memory_only_ = enabled() && tag.empty();
        if (tag.empty()) return false;
#ifdef __linux__
        if (!enabled_) return false;
        Guard lock(dir_.fd);
        int i = lock.dir >= 0 ? slot(tag) : -1;
        if (i < 0) return false;
        live_ = tag;
        if (!clean_stale(i)) { live_.clear(); return false; }
        return true;
#else
        return false;
#endif
    }
    template<class Fn> bool save(Fn fn) {
#ifdef __linux__
        if (!enabled_ || live_.empty()) return false;
        Guard lock(dir_.fd);
        int i = lock.dir >= 0 ? slot(live_) : -1;
        if (i < 0) return false;
        const auto available = room(dir_.fd);
        if (available < 9) return false;
        File out(::openat(dir_.fd, ".", O_RDWR|O_CLOEXEC|O_TMPFILE, 0600));
        if (out.fd < 0) return false;
        Stream io(out.fd, true, available - 8);
        if (!fn(io)) return false;
        const auto end = ::lseek(out.fd, 0, SEEK_END);
        uint64_t hash;
        if (end <= 0 || uint64_t(end) > available - 8 || !checksum(out.fd,end,hash) ||
            ::write(out.fd,&hash,8) != 8 || ::fsync(out.fd)) return false;
        auto path = std::string("/proc/self/fd/") + std::to_string(out.fd);
        return !::linkat(AT_FDCWD,path.c_str(),dir_.fd,name(i).c_str(),AT_SYMLINK_FOLLOW) && !::fsync(dir_.fd);
#else
        return false;
#endif
    }
    template<class Fn> bool restore(Fn fn) {
#ifdef __linux__
        if (!enabled_ || live_.empty()) return false;
        Guard lock(dir_.fd);
        int i = lock.dir >= 0 ? slot(live_) : -1;
        if (i < 0) return false;
        auto path = name(i);
        File in(open_read(path));
        struct stat st{};
        if (in.fd < 0 || ::fstat(in.fd, &st) || !safe(st)) return false;
        Consume retire{*this, path};
        uint64_t hash, stored;
        bool ok = false;
        if (st.st_size > 8 && uint64_t(st.st_size) <= (7680ULL<<20)) {
            const uint64_t n = st.st_size - 8;
            if (!checksum(in.fd,n,hash) || ::pread(in.fd,&stored,8,n) != 8) return false;
            if (hash == stored) {
                Stream io(in.fd, false, n);
                ok = fn(io);
            }
        }
        return retire.finish() && ok;
#else
        return false;
#endif
    }
    // Adapter for engines with an existing checked, atomic file format.
    template<class Fn> bool save_file(Fn fn, uint64_t max_bytes) {
#ifdef __linux__
        if (!enabled_ || live_.empty()) return false;
        Guard lock(dir_.fd);
        int i = lock.dir >= 0 ? slot(live_) : -1;
        if (i < 0 || !max_bytes || max_bytes > room(dir_.fd)) return false;
        const auto path = name(i);
        struct stat st{};
        // A cancelled read can leave this lease's last checkpoint in
        // place. The native writer replaces it atomically, within room().
        if (!::fstatat(dir_.fd,path.c_str(),&st,AT_SYMLINK_NOFOLLOW)) {
            if (!safe(st)) return false;
        } else if (errno != ENOENT) return false;
        if (!fn(root_ + "/" + path)) return false;
        if (::fstatat(dir_.fd,path.c_str(),&st,AT_SYMLINK_NOFOLLOW) || !safe(st)) return false;
        if (uint64_t(st.st_size) <= max_bytes) return true;
        consume(path);
#endif
        return false;
    }
    template<class Fn> bool restore_file(Fn fn) {
#ifdef __linux__
        if (!enabled_ || live_.empty()) return false;
        Guard lock(dir_.fd);
        int i = lock.dir >= 0 ? slot(live_) : -1;
        if (i < 0) return false;
        auto path = name(i);
        File in(open_read(path));
        struct stat st{};
        if (in.fd < 0 || ::fstat(in.fd,&st) || !safe(st)) return false;
        Consume retire{*this, path};
        const bool ok = fn(root_ + "/" + path);
        return retire.finish() && ok;
#else
        return false;
#endif
    }
};
}
