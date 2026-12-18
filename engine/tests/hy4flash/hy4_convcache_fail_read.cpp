// Hy4 conversation-cache fault injector (T13, Linux 64-bit). Build with
// c++ -shared -fPIC hy4_convcache_fail_read.cpp -o hy4_convcache_fail_read.so
// The Python test preloads this only in the test child and targets one .h4cc payload offset.
#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <sys/syscall.h>
#include <unistd.h>

static ssize_t test_pread(int fd, void* buffer, size_t count, off64_t offset) {
    const char* target = std::getenv("HY4_TEST_FAIL_CC_READ_AT");
    if (target && offset >= 0) {
        const auto fail_at = std::strtoll(target, nullptr, 10);
        if (fail_at >= offset && static_cast<uint64_t>(fail_at - offset) < count) {
            char link[64], path[4096];
            std::snprintf(link, sizeof link, "/proc/self/fd/%d", fd);
            const auto n = ::readlink(link, path, sizeof path);
            if (n >= 5 && std::memcmp(path + n - 5, ".h4cc", 5) == 0) {
                std::fprintf(stderr, "[test] injected Hy4 cache read failure at %lld (offset=%lld, count=%zu)\n",
                             fail_at, static_cast<long long>(offset), count);
                errno = EIO;
                return -1;
            }
        }
    }
    return ::syscall(SYS_pread64, fd, buffer, count, offset);
}

extern "C" ssize_t pread(int fd, void* buffer, size_t count, off_t offset) {
    return test_pread(fd, buffer, count, offset);
}

extern "C" ssize_t pread64(int fd, void* buffer, size_t count, off64_t offset) {
    return test_pread(fd, buffer, count, offset);
}

#ifdef __GLIBC__
// Fortified reads enter libc here and bypass the public pread symbols.
extern "C" [[noreturn]] void __chk_fail();

extern "C" ssize_t __pread_chk(int fd, void* buffer, size_t count, off_t offset, size_t buffer_size) {
    if (count > buffer_size) __chk_fail();
    return test_pread(fd, buffer, count, offset);
}

extern "C" ssize_t __pread64_chk(int fd, void* buffer, size_t count, off64_t offset, size_t buffer_size) {
    if (count > buffer_size) __chk_fail();
    return test_pread(fd, buffer, count, offset);
}
#endif
