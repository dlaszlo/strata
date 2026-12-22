// Host-side Hy4 conversation cache format, selection and file lifecycle.
#pragma once
#include <algorithm>
#include <cerrno>
#include <charconv>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <fcntl.h>
#include <sys/stat.h>
#ifdef _WIN32
#include <io.h>
#include <process.h>
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <signal.h>
#include <unistd.h>
#endif

#include "mla_cache_layout.h"

namespace hy4 {

constexpr char CC_MAGIC[] = "H4CC0003";  // 0002 stored the row size; 0003 binds the model and settings.
// Bump when Hy4 changes the stored representation or numerics of KV or IndexPool rows.
// 2: ring_low. Files of version 1 do not say which ring rows were lost, and rows computed from such ones may be in them.
constexpr int32_t CC_KV_FORMAT_VERSION = 2;
// Bind to the resolved arithmetic and routing policy. The chunk is always
// positive, so older headers (zero padding) count as foreign, not corrupt.
struct CcArithmetic {
    uint64_t pf_cap, span_min_area;
    double pf_cpu_frac, dec_pcie_share, vcache_decay;
    int32_t chunk, tune, pf_stream, pf_bounce, pf_cold_gpu, pf_min_T, pf_gather_max_T;
    int32_t dec_pcie_min_cnt, vcache_max_swaps, span_max, hi_activations, pf_nbuf;
    int32_t gather_buffer;
    char cpu_kernel[28];
    int32_t cuda, mma, lin_gemv_max, moe_dec_max, int8_mma, dp4a;
    int32_t cublas_pf, cublas_min_m, cublas_mla, cublas_scratch_mb;
    int32_t mla_split_div, rdna2_one_term, no_w16, host_kv_stage;
};
static_assert(sizeof(CcArithmetic) == 176, "no padding in disk fingerprint");
struct CcHeader {
    char magic[8];
    uint32_t hdr_bytes;
    int32_t n_layers, ring, window, ntok, nring, row_bytes;
    int32_t kv_format_version;
    int32_t ring_pos[2];    // set 0 is the live end, set 1 is an optional earlier prompt end
    uint64_t swa_mask;
    uint64_t model_bytes;
    uint8_t model_sections[6][32];  // SHA-256 values recorded in the .strata section table
    uint8_t engram_sha[32];         // section 4 of the loaded Engram shard, or zero when off
    int32_t index_topk, tail_skip, det_mix, engram_on;
    uint64_t token_hash;
    int32_t dec_cold_gpu, dec_cold_reserved;  // STRATA_HY4_DEC_COLD_GPU as resolved (Runner::dc_on): decode cold experts on the card round differently
    uint64_t placement_hash;  // zero in older snapshots with unknown expert placement
    CcArithmetic arithmetic;
    int32_t ring_low[2];  // ring set i holds the rows [ring_low[i], ring_pos[i]) (cc_ring_low)
};
static_assert(sizeof(CcHeader) == 512, "CcHeader is 512 bytes");

inline void cc_set_format(CcHeader& h) {
    std::memcpy(h.magic, CC_MAGIC, sizeof h.magic);
    h.hdr_bytes = sizeof(CcHeader);
    h.kv_format_version = CC_KV_FORMAT_VERSION;
}

// CPU and GPU experts round differently. Bind to the profile actually loaded,
// even if --expert-profile-save subsequently replaces the file at the same path.
inline uint64_t cc_placement_hash(const std::vector<uint32_t>& order, const std::vector<uint8_t>& tiers,
                                  int adaptive_slots, bool frozen, bool profiled) {
    uint64_t h = 1469598103934665603ull;
    auto add = [&](uint64_t x) { h = (h ^ x) * 1099511628211ull; };
    add(profiled);
    add(frozen);
    add(adaptive_slots);
    add(order.size());
    for (auto i : order) add(i);
    add(tiers.size());
    for (auto t : tiers) add(t);
    return h ? h : 1;
}

inline int cc_common(const int32_t* a, int na, const std::vector<int32_t>& b) {
    const int n = std::min(na, (int)b.size());
    int i = 0;
    while (i < n && a[i] == b[i]) ++i;
    return i;
}

inline uint64_t cc_token_hash(const std::vector<int32_t>& tokens) {
    uint64_t hash = 1469598103934665603ull;
    for (int32_t token : tokens) hash = (hash ^ (uint32_t)token) * 1099511628211ull;
    return hash;
}

inline int cc_rewind_limit(int ring, int window) { return ring - window - 32; }

// The first position whose row a ring still holds. Each row takes the slot of the one `ring` positions before it, and a rewind does not bring that one back:
// after a rewind the ring holds less behind its end than cc_rewind_limit says. So `low` follows every write (end = the end of the text then; the 32 rows of
// slack in cc_rewind_limit cover rejected drafts) and only a text read from position 0 starts again with low = 0.
inline int cc_ring_low(int low, int end, int ring, int window) { return std::max(low, end - std::max(0, cc_rewind_limit(ring, window)) - window); }
inline bool cc_window_held(int start, int window, int low) { return std::max(0, start - window) >= low; }

inline int cc_start_for(int common, int pos, int prompt, int ring, int window, int low) {
    if (pos <= 0 || prompt <= 1) return -1;
    const int start = std::min({common, pos, prompt - 1});
    return start > 0 && pos - start <= cc_rewind_limit(ring, window) && cc_window_held(start, window, low) ? start : -1;
}

// A stopped prefill ended on a complete chunk. A different suffix can change
// the expert batches even for the common part of that chunk, so replay it
// from its actual start. A prefill may itself have started at a nonzero offset.
inline int cc_stopped_start(int common, int fwd, int prompt, int chunk, int window, int low) {
    if (common == fwd && fwd < prompt && cc_window_held(fwd, window, low)) return fwd;
    const int cut = fwd - chunk;
    return cut > 0 && cut <= common && cut < prompt && cc_window_held(cut, window, low) ? cut : 0;
}

// Exact extension needs no rewind. Leave one prompt row to rebuild the logits on an exact repeat.
inline int cc_live_start(int common, int fwd, int prompt, int ring, int window, int low) {
    return common == fwd && fwd < prompt && cc_window_held(fwd, window, low) ? fwd : cc_start_for(common, fwd, prompt, ring, window, low);
}

struct CcLayout {
    static constexpr size_t IVG_B = 256 * 2, POOL_B = 128 * 2;
    const CcHeader& h;
    bool swa(int layer) const { return (h.swa_mask >> layer) & 1; }
    size_t kv_bytes(int positions) const { return (size_t)positions * h.row_bytes; }
    size_t ring_bytes() const { return kv_bytes(h.ring); }
    static size_t ivg_bytes(int positions) { return (size_t)positions * IVG_B; }
    static size_t pool_bytes(int positions) { return (size_t)(positions / 4 + 1) * POOL_B; }
    size_t sparse_layer_bytes(int positions) const { return kv_bytes(positions) + ivg_bytes(positions) + pool_bytes(positions); }
    size_t ring_set_bytes() const { return (size_t)swa_count() * ring_bytes(); }
    uint64_t rings_offset() const { return sizeof(CcHeader) + (uint64_t)h.ntok * sizeof(int32_t); }
    uint64_t sparse_offset() const { return rings_offset() + (uint64_t)h.nring * ring_set_bytes(); }
    uint64_t file_bytes() const { return sparse_offset() + (uint64_t)(h.n_layers - swa_count()) * sparse_layer_bytes(h.ntok); }

    // Runner allocates sparse KV slots, raw IndexPool rows (allocated + 8) and pooled rows
    // (allocated / 4 + 8). The file includes one pooled boundary row. A copy needs no decode padding.
    static bool copy_fits(int positions, int max_ctx, int slots, int allocated) {
        return positions > 0 && positions <= max_ctx && positions <= slots &&
               positions <= (int64_t)allocated + 8 && positions / 4 + 1 <= (int64_t)allocated / 4 + 8;
    }

private:
    int swa_count() const {
        int n = 0;
        for (auto mask = h.swa_mask; mask; mask &= mask - 1) ++n;
        return n;
    }
};

inline bool cc_valid_positions(const CcHeader& h) {
    if (h.ntok <= 0 || h.ring_pos[0] != h.ntok || h.ring_low[0] < 0 || h.ring_low[0] > h.ntok) return false;
    if (h.nring == 1) {
        return h.ring_pos[1] == -1 && h.ring_low[1] == 0;
    }
    return h.nring == 2 && h.ring_pos[1] > 0 && h.ring_pos[1] < h.ntok && h.ring_low[1] >= 0 && h.ring_low[1] <= h.ring_pos[1];
}

inline bool cc_same_fingerprint(const CcHeader& h, CcHeader expected) {
    expected.ntok = h.ntok;
    expected.nring = h.nring;
    expected.token_hash = h.token_hash;
    std::copy_n(h.ring_pos, 2, expected.ring_pos);
    std::copy_n(h.ring_low, 2, expected.ring_low);
    return std::memcmp(&h, &expected, sizeof h) == 0;
}

inline bool cc_valid_header(const CcHeader& h, const CcHeader& expected, int max_ctx) {
    return h.ntok <= max_ctx && cc_valid_positions(h) && cc_same_fingerprint(h, expected);
}

inline bool cc_valid_geometry(const CcHeader& h) {
    return h.n_layers > 0 && h.n_layers <= 64 &&
           (h.n_layers == 64 || !(h.swa_mask >> h.n_layers)) &&
           h.window > 0 && h.ring >= h.window &&
           (h.row_bytes == (int)mla_cache_bytes(1, true) || h.row_bytes == (int)mla_cache_bytes(1, false));
}

namespace cc_disk {
    inline int open_write(const std::string& p) {
#ifdef _WIN32
        return ::_open(p.c_str(), _O_WRONLY | _O_CREAT | _O_EXCL | _O_BINARY, _S_IREAD | _S_IWRITE);
#else
        return ::open(p.c_str(), O_WRONLY | O_CREAT | O_EXCL, 0644);
#endif
    }
    inline int open_read(const std::string& p) {
#ifdef _WIN32
        return ::_open(p.c_str(), _O_RDONLY | _O_BINARY);
#else
        return ::open(p.c_str(), O_RDONLY);
#endif
    }
    inline bool close_fd(int fd) {
#ifdef _WIN32
        return ::_close(fd) == 0;
#else
        return ::close(fd) == 0;
#endif
    }
    inline bool sync_fd(int fd) {
#ifdef _WIN32
        return ::_commit(fd) == 0;
#else
        int rc;
        do { rc = ::fsync(fd); } while (rc < 0 && errno == EINTR);
        return rc == 0;
#endif
    }
    inline bool wr(int fd, const void* p, size_t n) {
        const uint8_t* b = (const uint8_t*)p;
        while (n > 0) {
#ifdef _WIN32
            unsigned chunk = (unsigned)std::min<size_t>(n, 1u << 30);
            int w = ::_write(fd, b, chunk);
            if (w <= 0) return false;
#else
            ssize_t w = ::write(fd, b, n);
            if (w <= 0) {
                if (w < 0 && errno == EINTR) continue;
                return false;
            }
#endif
            b += w;
            n -= (size_t)w;
        }
        return true;
    }
    inline bool rd(int fd, uint64_t off, void* p, size_t n) {
        uint8_t* b = (uint8_t*)p;
#ifdef _WIN32
        if (::_lseeki64(fd, (__int64)off, SEEK_SET) < 0) return false;
        while (n > 0) {
            unsigned chunk = (unsigned)std::min<size_t>(n, 1u << 30);
            int g = ::_read(fd, b, chunk);
            if (g <= 0) return false;
            b += g;
            n -= (size_t)g;
        }
#else
        while (n > 0) {
            ssize_t g = ::pread(fd, b, n, (off_t)off);
            if (g <= 0) {
                if (g < 0 && errno == EINTR) continue;
                return false;
            }
            b += g;
            off += (uint64_t)g;
            n -= (size_t)g;
        }
#endif
        return true;
    }

    inline bool size(int fd, uint64_t& bytes) {
#ifdef _WIN32
        struct _stat64 st;
        if (::_fstat64(fd, &st) != 0 || !(st.st_mode & _S_IFREG) || st.st_size < 0) return false;
#else
        struct stat st;
        if (::fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) || st.st_size < 0) return false;
#endif
        bytes = (uint64_t)st.st_size;
        return true;
    }

    struct ReadFile {
        explicit ReadFile(const std::string& path) : fd(open_read(path)) {}
        ~ReadFile() { if (fd >= 0) close_fd(fd); }
        ReadFile(const ReadFile&) = delete;
        ReadFile& operator=(const ReadFile&) = delete;
        const int fd;
    };

    // A concurrent park may have replaced the path while we were reading the old file.
    inline bool same_file(int fd, const std::string& path) {
#ifdef _WIN32
        const auto opened = (HANDLE)::_get_osfhandle(fd);
        const HANDLE named = ::CreateFileW(std::filesystem::path(path).c_str(), 0,
                                          FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                                          nullptr, OPEN_EXISTING, FILE_FLAG_OPEN_REPARSE_POINT, nullptr);
        if (named == INVALID_HANDLE_VALUE) return false;
        BY_HANDLE_FILE_INFORMATION a{}, b{};
        const bool same = ::GetFileInformationByHandle(opened, &a) && ::GetFileInformationByHandle(named, &b) &&
                          a.dwVolumeSerialNumber == b.dwVolumeSerialNumber &&
                          a.nFileIndexHigh == b.nFileIndexHigh && a.nFileIndexLow == b.nFileIndexLow;
        ::CloseHandle(named);
        return same;
#else
        struct stat opened{}, named{};
        return ::fstat(fd, &opened) == 0 && ::lstat(path.c_str(), &named) == 0 &&
               opened.st_dev == named.st_dev && opened.st_ino == named.st_ino;
#endif
    }

    inline bool publish(const std::string& tmp, const std::string& target, const std::string& dir) {
#ifdef _WIN32
        (void)dir;
        // Windows does not provide fsync on a directory handle. Ask for a write-through rename.
        return ::MoveFileExW(std::filesystem::path(tmp).c_str(), std::filesystem::path(target).c_str(),
                             MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH) != 0;
#else
        const ReadFile parent(dir);
        if (parent.fd < 0 || !sync_fd(parent.fd) || ::rename(tmp.c_str(), target.c_str()) != 0) return false;
        if (!sync_fd(parent.fd))
            std::fprintf(stderr, "[convcache] could not sync %s after publishing %s: %s\n",
                         dir.c_str(), target.c_str(), std::strerror(errno));
        return true;
#endif
    }

    inline bool process_alive(int pid) {
#ifdef _WIN32
        HANDLE process = ::OpenProcess(SYNCHRONIZE, FALSE, (DWORD)pid);
        if (!process) return ::GetLastError() != ERROR_INVALID_PARAMETER;
        const bool alive = ::WaitForSingleObject(process, 0) != WAIT_OBJECT_0;
        ::CloseHandle(process);
        return alive;
#else
        return ::kill(pid, 0) == 0 || errno != ESRCH;
#endif
    }

    inline bool abandoned_temp(std::string_view name) {
        const auto suffix = name.find(".h4cc.");
        if (suffix == name.npos || name.substr(name.size() - 4) != ".tmp") return false;
        name.remove_prefix(suffix + 6);
        if (name == "tmp") return true;  // older writers did not include a PID
        const auto dot = name.find('.');
        if (dot == name.npos) return true;
        int pid = 0;
        const auto parsed = std::from_chars(name.data(), name.data() + dot, pid);
        return parsed.ec != std::errc{} || parsed.ptr != name.data() + dot || pid <= 0 || !process_alive(pid);
    }
}  // namespace cc_disk

struct CcPick {
    uint64_t id = 0;  // never reused within a store, even when a file replaces an older entry
    int start = 0, set = -1;
    int low = 0;  // ring_low of the set
    explicit operator bool() const { return id != 0; }
};

struct CcLow { int live = 0, checkpoint = 0; };  // ring_low of the two sets of a park

enum class CcRestore { unavailable, partial, restored };

class CcStore {
public:
    bool init(const std::string& dir, uint64_t budget, CcHeader geometry, int max_ctx) {
        if (dir.empty() || !budget || !cc_valid_geometry(geometry) || max_ctx <= 0) return false;
        dir_ = dir;
        budget_ = budget;
        geometry_ = geometry;
        cc_set_format(geometry_);
        const auto* fingerprint = reinterpret_cast<const unsigned char*>(&geometry_);
        fingerprint_hash_ = 1469598103934665603ull;
        for (size_t i = 0; i < sizeof geometry_; ++i)
            fingerprint_hash_ = (fingerprint_hash_ ^ fingerprint[i]) * 1099511628211ull;
        max_ctx_ = max_ctx;
        std::error_code ec;
        std::filesystem::create_directories(dir_, ec);
        if (ec) return false;
        scan();
        return true;
    }

    int parked() const { return (int)entries_.size(); }
    uint64_t total() const {
        uint64_t bytes = 0;
        for (const Entry& e : entries_) bytes += e.bytes;
        return bytes;
    }

    CcPick best(const std::vector<int32_t>& ids) const {
        CcPick pick;
        for (const Entry& e : entries_) {
            const int common = cc_common(e.toks.data(), e.h.ntok, ids);
            for (int set = 0; set < e.h.nring; ++set) {
                const int start = cc_start_for(common, e.h.ring_pos[set], (int)ids.size(), e.h.ring, e.h.window, e.h.ring_low[set]);
                if (start > pick.start) pick = {e.id, start, set, e.h.ring_low[set]};
            }
        }
        return pick;
    }

    // The writer supplies only the K/V and IndexPool payload. Publish before removing an older entry.
    template<class WritePayload>
    bool park(const std::vector<int32_t>& toks, int fwd, int checkpoint, CcLow low, WritePayload write_payload,
              const CcPick& keep = {}) {
        if (fwd <= 0 || fwd > max_ctx_ || (size_t)fwd > toks.size()) return false;
        const auto started = std::chrono::steady_clock::now();
        Entry e;
        e.h = geometry_;
        e.h.ntok = e.h.ring_pos[0] = fwd;
        e.h.nring = checkpoint > 0 && checkpoint < fwd ? 2 : 1;
        e.h.ring_pos[1] = e.h.nring == 2 ? checkpoint : -1;
        e.h.ring_low[0] = low.live;
        e.h.ring_low[1] = e.h.nring == 2 ? low.checkpoint : 0;
        e.bytes = CcLayout{e.h}.file_bytes();
        if (e.bytes > budget_) {
            std::fprintf(stderr, "[convcache] skipping %d tokens: %.2f GB exceeds %.2f GiB budget\n",
                         fwd, e.bytes / 1e9, budget_ / 1073741824.0);
            return false;
        }

        e.toks.assign(toks.begin(), toks.begin() + fwd);
        e.h.token_hash = cc_token_hash(e.toks);
        char name[48];
        std::snprintf(name, sizeof name, "%016llx-%016llx.h4cc",
                      (unsigned long long)e.h.token_hash, (unsigned long long)fingerprint_hash_);
        e.path = (std::filesystem::path(dir_) / name).string();
        const auto protected_entry = std::find_if(entries_.begin(), entries_.end(),
                                                  [&](const Entry& old) { return old.id == keep.id; });
        if (protected_entry != entries_.end() &&
            (protected_entry->path == e.path || protected_entry->bytes > budget_ - e.bytes)) return false;
#ifdef _WIN32
        const auto pid = ::_getpid();
#else
        const auto pid = ::getpid();
#endif
        const auto tick = std::chrono::steady_clock::now().time_since_epoch().count();
        const std::string tmp = e.path + "." + std::to_string(pid) + "." + std::to_string(tick) + ".tmp";
        const int fd = cc_disk::open_write(tmp);
        if (fd < 0) {
            std::fprintf(stderr, "[convcache] cannot write %s: %s\n", tmp.c_str(), std::strerror(errno));
            return false;
        }
        using cc_disk::wr;
        bool ok = wr(fd, &e.h, sizeof e.h) && wr(fd, e.toks.data(), (size_t)fwd * sizeof(int32_t)) &&
                  write_payload(fd, e.h);
        uint64_t written = 0;
        ok = ok && cc_disk::size(fd, written) && written == e.bytes && cc_disk::sync_fd(fd);
        ok = cc_disk::close_fd(fd) && ok;
        if (ok) ok = cc_disk::publish(tmp, e.path, dir_);
        if (!ok) {
            remove_file(tmp);
            std::fprintf(stderr, "[convcache] writing %s failed\n", e.path.c_str());
            return false;
        }
        e.id = ++last_id_;
        e.used = FileTime::clock::now();
        for (auto it = entries_.begin(); it != entries_.end();) {
            if (it->id == keep.id) {
                ++it;
            } else if (it->path == e.path) {
                it = entries_.erase(it);
            } else if (it->h.ntok <= fwd && cc_common(it->toks.data(), it->h.ntok, e.toks) == it->h.ntok &&
                       covers_rings(e.h, it->h)) {
                remove_file(it->path);
                it = entries_.erase(it);
            } else {
                ++it;
            }
        }
        const auto bytes = e.bytes;
        const int ck = e.h.ring_pos[1];
        const uint64_t published = e.id;
        entries_.push_back(std::move(e));
        evict(keep.id, published);
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - started).count();
        const std::string extra = ck > 0 ? " and " + std::to_string(ck) : "";
        std::fprintf(stderr, "[convcache] parked %d tokens (%s, %.2f GB, ring sets at %d%s) in %.0f ms\n",
                     fwd, name, bytes / 1e9, fwd, extra.c_str(), ms);
        return true;
    }

    // Reopen and verify the exact entry before calling into any device code. The same fd supplies its payload.
    template<class ReadPayload>
    CcRestore restore(const CcPick& pick, const std::vector<int32_t>& ids, std::string& err, ReadPayload read_payload) {
        const auto it = std::find_if(entries_.begin(), entries_.end(), [&](const Entry& e) { return e.id == pick.id; });
        if (it == entries_.end() || pick.set < 0 || pick.set >= it->h.nring) {
            err = "parked entry is gone";
            return CcRestore::unavailable;
        }
        const int common = cc_common(it->toks.data(), it->h.ntok, ids);
        if (pick.start <= 0 || pick.start != cc_start_for(common, it->h.ring_pos[pick.set], (int)ids.size(), it->h.ring, it->h.window, it->h.ring_low[pick.set])) {
            err = "parked prefix no longer matches";
            return CcRestore::unavailable;
        }
        CcRestore result = CcRestore::unavailable;
        bool forget = false, remove = false;
        {
            cc_disk::ReadFile file(it->path);
            Entry actual;
            const auto state = read_entry(file.fd, actual);
            if (state != FileState::valid || actual.bytes != it->bytes ||
                std::memcmp(&actual.h, &it->h, sizeof(CcHeader)) != 0 || actual.toks != it->toks) {
                err = "parked file changed or is unreadable: " + it->path;
                forget = true;
            } else {
                result = read_payload(file.fd, actual.h);
                if (result == CcRestore::partial) {
                    err = "reading parked state failed: " + it->path;
                    forget = true;
                } else if (result == CcRestore::restored && cc_disk::same_file(file.fd, it->path)) {
                    it->used = FileTime::clock::now();
                    std::error_code ec;
                    std::filesystem::last_write_time(it->path, it->used, ec);
                }
            }
            remove = (state == FileState::invalid || result == CcRestore::partial) &&
                     file.fd >= 0 && cc_disk::same_file(file.fd, it->path);
        }
        if (remove) remove_file(it->path);
        if (forget) entries_.erase(it);
        return result;
    }

private:
    using FileTime = std::filesystem::file_time_type;
    struct Entry {
        std::string path;
        CcHeader h{};
        std::vector<int32_t> toks;
        uint64_t id = 0, bytes = 0;
        FileTime used{};
    };
    std::vector<Entry> entries_;
    CcHeader geometry_{};
    std::string dir_;
    uint64_t budget_ = 0, last_id_ = 0, fingerprint_hash_ = 0;
    int max_ctx_ = 0;

    enum class FileState { invalid, foreign, valid };

    FileState read_entry(int fd, Entry& e) const {
        if (fd < 0 || !cc_disk::size(fd, e.bytes) || !cc_disk::rd(fd, 0, &e.h, sizeof e.h) ||
            std::memcmp(e.h.magic, CC_MAGIC, sizeof e.h.magic) != 0 || e.h.hdr_bytes != sizeof e.h ||
            e.h.kv_format_version < CC_KV_FORMAT_VERSION || !cc_valid_geometry(e.h) ||
            !cc_valid_positions(e.h) || e.bytes != CcLayout{e.h}.file_bytes()) return FileState::invalid;
        if (!cc_valid_header(e.h, geometry_, max_ctx_)) return FileState::foreign;
        e.toks.resize((size_t)e.h.ntok);
        return cc_disk::rd(fd, sizeof(CcHeader), e.toks.data(), e.toks.size() * sizeof(int32_t)) &&
               cc_token_hash(e.toks) == e.h.token_hash ? FileState::valid : FileState::invalid;
    }

    static bool covers_rings(const CcHeader& newer, const CcHeader& older) {
        const int limit = cc_rewind_limit(older.ring, older.window);
        if (limit < 0) return true;
        for (int i = 0; i < older.nring; ++i) {
            const int pos = older.ring_pos[i];
            const int low = older.ring_low[i];
            const int earliest = std::max({1, pos - limit, low > 0 ? low + older.window : 0});
            bool covered = earliest > pos;
            for (int j = 0; j < newer.nring; ++j) {
                const int candidate = newer.ring_pos[j];
                if (candidate >= pos && candidate - earliest <= limit && cc_window_held(earliest, newer.window, newer.ring_low[j])) covered = true;
            }
            if (!covered) return false;
        }
        return true;
    }

    static void remove_file(const std::string& path) {
        std::error_code ec;
        std::filesystem::remove(path, ec);
        if (ec) std::fprintf(stderr, "[convcache] could not remove %s: %s\n", path.c_str(), ec.message().c_str());
    }

    void drop(std::vector<Entry>::iterator it) {
        std::fprintf(stderr, "[convcache] dropped %s (%d tokens): over %.1f GiB\n", it->path.c_str(), it->h.ntok, budget_ / 1073741824.0);
        remove_file(it->path);
        entries_.erase(it);
    }

    void evict(uint64_t keep = 0, uint64_t published = 0) {
        for (uint64_t bytes = total(); bytes > budget_;) {
            auto it = entries_.end();
            for (auto e = entries_.begin(); e != entries_.end(); ++e) {
                if (e->id != keep && e->id != published && (it == entries_.end() || e->used < it->used)) it = e;
            }
            if (it == entries_.end()) break;  // admission ensures the protected entries fit together
            bytes -= it->bytes;
            drop(it);
        }
    }

    void scan() {
        std::error_code ec;
        for (auto it = std::filesystem::directory_iterator(dir_, ec); !ec && it != std::filesystem::directory_iterator(); it.increment(ec)) {
            std::error_code entry_error;
            if (!std::filesystem::is_regular_file(it->symlink_status(entry_error))) continue;
            if (it->path().extension() == ".tmp" && cc_disk::abandoned_temp(it->path().filename().string())) {
                remove_file(it->path().string());
                continue;
            }
            if (it->path().extension() != ".h4cc") continue;
            Entry e;
            e.path = it->path().string();
            FileState state;
            bool remove = false;
            {
                cc_disk::ReadFile file(e.path);
                state = read_entry(file.fd, e);
                if (file.fd < 0 && errno != ENOENT)
                    std::fprintf(stderr, "[convcache] could not inspect %s: %s\n", e.path.c_str(), std::strerror(errno));
                remove = state == FileState::invalid && file.fd >= 0 && cc_disk::same_file(file.fd, e.path);
            }
            if (state != FileState::valid) {
                if (remove) {
                    std::fprintf(stderr, "[convcache] removing obsolete or damaged park %s\n", e.path.c_str());
                    remove_file(e.path);
                }
                continue;
            }
            e.id = ++last_id_;
            e.used = it->last_write_time(entry_error);
            if (entry_error) e.used = FileTime::clock::now();
            entries_.push_back(std::move(e));
            if (entries_.back().bytes > budget_) drop(entries_.end() - 1);
        }
        evict();
    }
};

}  // namespace hy4
