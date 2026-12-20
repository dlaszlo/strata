// Private vision=HEX input from the terminal's external Nano projector.
#pragma once

#include "nc_tekken.hpp"

#include <algorithm>
#include <cerrno>
#include <charconv>
#include <cstdint>
#include <string>
#include <vector>
#if defined(__linux__)
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace strata::nemochonk {

constexpr int nc_vision_width = 3072;
constexpr int nc_vision_marker = -1;

// A rectangular grid has one marker per embedding, [IMG_BREAK] between
// scanlines and [IMG_END] after the last. Adjacent images can differ in size.
inline int nc_vision_rows(const std::vector<int>& ids) {
    constexpr int max_side = 1540 / 28;
    int rows = 0, width = 0, height = 0, column = 0;
    for (int id : ids) {
        if (id == nc_vision_marker) {
            if (++column > max_side || ++rows > 8192) return 0;
        } else if (id == TekkenTokenizer::ID_IMG_BREAK || id == TekkenTokenizer::ID_IMG_END) {
            if (!column || ++height > max_side || (width && column != width)) return 0;
            width = column;
            column = 0;
            if (id == TekkenTokenizer::ID_IMG_END) width = height = 0;
        } else if (column || height || id < 0 || id == TekkenTokenizer::ID_IMG) {
            return 0;
        }
    }
    return (column || height) ? 0 : rows;
}

inline bool nc_read_vision(const std::string& hex, const std::vector<int>& ids,
                           const std::vector<uint16_t>& separator, std::vector<uint16_t>& bf16, std::string& err) {
#if defined(__linux__)
    int count = nc_vision_rows(ids);
    if (!count || separator.size() != nc_vision_width) { err = "invalid vision grid"; return false; }
    if (hex.empty() || (hex.size() & 1)) { err = "invalid vision path"; return false; }
    std::string path;
    for (size_t i = 0; i < hex.size(); i += 2) {
        unsigned byte;
        const char* p = hex.data() + i;
        auto result = std::from_chars(p, p + 2, byte, 16);
        if (result.ec != std::errc{} || result.ptr != p + 2 || !byte) {
            err = "invalid vision path";
            return false;
        }
        path.push_back((char)byte);
    }
    struct File {
        int fd;
        ~File() { if (fd >= 0) ::close(fd); }
    } file{::open(path.c_str(), O_RDONLY | O_CLOEXEC | O_NOFOLLOW | O_NONBLOCK)};
    struct stat st{};
    const size_t elements = (size_t)count * nc_vision_width;
    if (file.fd < 0 || ::fstat(file.fd, &st) || !S_ISREG(st.st_mode) ||
        st.st_uid != ::geteuid() || st.st_nlink != 1 || (st.st_mode & 0077) ||
        st.st_size != (off_t)(elements * 4)) {
        err = "expected a private file with one F32 row per vision marker";
        return false;
    }

    // Stream one little-endian F32 row at a time. Round once to BF16 at the
    // same input boundary as native mmproj and reject NaN/Inf or overflow.
    // Treat a scanline break exactly like a native mmproj row. Only the
    // external vectors are read from disk. [IMG_END] stays a text token.
    const size_t breaks = std::count(ids.begin(), ids.end(), TekkenTokenizer::ID_IMG_BREAK);
    bf16.resize(elements + breaks * nc_vision_width);
    unsigned char buf[nc_vision_width * 4];
    size_t row = 0;
    for (int id : ids) {
        if (id == TekkenTokenizer::ID_IMG_BREAK) {
            std::copy(separator.begin(), separator.end(), bf16.data() + row++ * nc_vision_width);
            continue;
        }
        if (id != nc_vision_marker) continue;
        for (size_t done = 0; done < sizeof(buf);) {
            auto n = ::read(file.fd, buf + done, sizeof(buf) - done);
            if (n < 0 && errno == EINTR) continue;
            if (n <= 0) { err = "cannot read vision rows"; return false; }
            done += (size_t)n;
        }
        for (int c = 0; c < nc_vision_width; ++c) {
            const unsigned char* b = buf + 4 * c;
            uint32_t bits = b[0] | (uint32_t(b[1]) << 8) | (uint32_t(b[2]) << 16) | (uint32_t(b[3]) << 24);
            uint32_t rounded = (bits + 0x7fffu + ((bits >> 16) & 1u)) >> 16;
            if ((bits & 0x7f800000u) == 0x7f800000u || (rounded & 0x7f80u) == 0x7f80u) {
                err = "nonfinite vision embedding";
                return false;
            }
            bf16[row * nc_vision_width + c] = (uint16_t)rounded;
        }
        ++row;
    }
    return true;
#else
    (void)hex; (void)ids; (void)separator; (void)bf16;
    err = "external vision rows require Linux";
    return false;
#endif
}

} // namespace strata::nemochonk
