// Shared parts of the attention-mixer tests (nano-attn-unit, nano-attn-t1): the host form of the whole mixer for one
// position, built from the oracle-order routines of attn_host.hpp, and one card's buffers.
#pragma once

#include "attn.hpp"
#include "attn_host.hpp"
#include "select.hpp"

#include <cuda_runtime.h>
#include <fcntl.h>
#include <sys/file.h>
#include <sys/stat.h>
#include <unistd.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <algorithm>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

namespace strata::nano::attn::test {

struct HostWeights {
    std::vector<uint16_t> wq, wk, wv, wik, wiqb, wo;
    std::vector<float> wproj, iqn_w, iqn_b, ikn_w, ikn_b;
    float proj_scale = 0.0f, iq_eps = 0.0f, ik_eps = 0.0f;
};

struct HostHistory {
    std::vector<uint16_t> k, v, ik;
    int capacity = 0;
    explicit HostHistory(int cap)
        : k(size_t(cap) * kHead), v(size_t(cap) * kHead), ik(size_t(cap) * kIdxHead), capacity(cap) {}
};

// Every intermediate of one position, in the graph's order.
struct HostStep {
    std::vector<float> q, k, v, ikraw, ikn, iqn, iq, hw_raw, hw, scores, att, y;
    std::vector<int32_t> topk;   // the selected rows (the oracle's top-k output, order included, by default)
    std::vector<uint8_t> allow;  // rows the attention reads
    int visible = 0, n_kv = 0;
    bool indexer = false;
};

// The history arrays must hold the padded length of pos + 1 rows (the oracle scores them; rows after pos are masked).
inline HostStep host_forward(const HostWeights& w, HostHistory& h, const float* x, int pos, bool lower_index = false) {
    HostStep s;
    s.visible = pos + 1;
    s.n_kv = padded_len(s.visible);
    s.q.resize(kQRows); s.k.resize(kHead); s.v.resize(kHead); s.ikraw.resize(kIdxHead); s.ikn.resize(kIdxHead);
    s.iqn.resize(kWidth); s.iq.resize(kIdxQRows); s.hw_raw.resize(kIdxHeads); s.hw.resize(kIdxHeads);
    matvec_bf16(x, w.wq.data(), kWidth, kQRows, s.q.data());
    matvec_bf16(x, w.wk.data(), kWidth, kHead, s.k.data());
    matvec_bf16(x, w.wv.data(), kWidth, kHead, s.v.data());
    matvec_bf16(x, w.wik.data(), kWidth, kIdxHead, s.ikraw.data());
    layer_norm_affine(s.ikraw.data(), kIdxHead, w.ik_eps, w.ikn_w.data(), w.ikn_b.data(), s.ikn.data());
    for (int i = 0; i < kHead; ++i) {
        h.k[size_t(pos) * kHead + i] = f16_from_f32(s.k[i]);
        h.v[size_t(pos) * kHead + i] = f16_from_f32(s.v[i]);
    }
    for (int i = 0; i < kIdxHead; ++i) h.ik[size_t(pos) * kIdxHead + i] = f16_from_f32(s.ikn[i]);
    layer_norm_affine(x, kWidth, w.iq_eps, w.iqn_w.data(), w.iqn_b.data(), s.iqn.data());
    matvec_bf16(s.iqn.data(), w.wiqb.data(), kWidth, kIdxQRows, s.iq.data());
    matvec_f32(x, w.wproj.data(), kWidth, kIdxHeads, s.hw_raw.data());
    for (int i = 0; i < kIdxHeads; ++i) s.hw[i] = s.hw_raw[i] * w.proj_scale;
    s.indexer = s.visible > kTopK;
    if (s.indexer) {
        s.scores.resize(s.n_kv);
        // rows after pos are masked; the host form reads them only if the history holds them
        const int readable = std::min(s.n_kv, h.capacity);
        indexer_scores(s.iq.data(), s.hw.data(), h.ik.data(), s.visible, readable, s.scores.data());
        for (int j = readable; j < s.n_kv; ++j) s.scores[j] = -std::numeric_limits<float>::infinity();
        if (lower_index) {
            std::vector<uint8_t> m;
            select::indexer_topk_lower_index(s.scores.data(), s.n_kv, kTopK, m);
            for (int j = 0; j < s.n_kv; ++j)
                if (m[j]) s.topk.push_back(j);
        } else {
            s.topk.resize(kTopK);
            select::indexer_topk_oracle(s.scores.data(), s.n_kv, kTopK, s.topk.data());
        }
    }
    s.allow = allowed_rows(s.visible, s.n_kv, s.topk.data(), int(s.topk.size()));
    s.att.resize(kQRows);
    attention(s.q.data(), h.k.data(), h.v.data(), s.allow.data(), s.n_kv, s.att.data());  // reads allowed rows only
    s.y.resize(kWidth);
    matvec_bf16(s.att.data(), w.wo.data(), kQRows, kWidth, s.y.data());
    return s;
}

// A shared lock in the runtime folder ${XDG_RUNTIME_DIR:-/run/user/UID}/FILE (opened in a creating mode: the folder
// is a tmpfs), held until destruction. Given a caller's descriptor (a runner that already holds the lock), it checks
// that the descriptor is this file and holds the lock, as nano-load does, and leaves it open for the caller.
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
        if (flock(fd, LOCK_EX) != 0) {
            close(fd);
            throw std::runtime_error("flock on " + path + " failed");
        }
    }
    ~RuntimeLock() {
        if (own) close(fd);
    }
    RuntimeLock(const RuntimeLock&) = delete;
    RuntimeLock& operator=(const RuntimeLock&) = delete;
};

inline void cuda_ok(cudaError_t e, const char* what) {
    if (e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}

template <class T>
std::vector<T> dev_read(const T* p, size_t n) {
    std::vector<T> v(n);
    cuda_ok(cudaMemcpy(v.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost), "download");
    return v;
}

// One card's copy of one block's weights, a history and a scratch. Frees everything on destruction, so a lock held
// by an object declared before it is released only after the card memory is gone.
struct Card {
    int device = 0;
    DevWeights w;
    DevHistory h;
    DevScratch s;
    float *x = nullptr, *y = nullptr;
    std::vector<void*> owned;

    template <class T>
    T* alloc(size_t n, int fill = -1) {
        T* p = nullptr;
        cuda_ok(cudaMalloc(&p, n * sizeof(T)), "cudaMalloc");
        owned.push_back(p);
        if (fill >= 0) cuda_ok(cudaMemset(p, fill, n * sizeof(T)), "cudaMemset");
        return p;
    }
    template <class T>
    const T* up(const std::vector<T>& v) {
        T* p = alloc<T>(v.size());
        cuda_ok(cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice), "upload");
        return p;
    }
    // poison: the scratch is filled with 0xff bytes before the counters are cleared (neighbour rows must not matter)
    Card(int dev, const HostWeights& hw, int capacity, int max_rows) : device(dev) {
        cuda_ok(cudaSetDevice(dev), "cudaSetDevice");
        w.wq = up(hw.wq); w.wk = up(hw.wk); w.wv = up(hw.wv); w.wik = up(hw.wik); w.wiqb = up(hw.wiqb);
        w.wo = up(hw.wo); w.wproj = up(hw.wproj); w.iqn_w = up(hw.iqn_w); w.iqn_b = up(hw.iqn_b);
        w.ikn_w = up(hw.ikn_w); w.ikn_b = up(hw.ikn_b);
        w.proj_scale = hw.proj_scale; w.iq_eps = hw.iq_eps; w.ik_eps = hw.ik_eps;
        h.capacity = capacity;
        h.k = alloc<uint16_t>(size_t(capacity) * kHead, 0);
        h.v = alloc<uint16_t>(size_t(capacity) * kHead, 0);
        h.ik = alloc<uint16_t>(size_t(capacity) * kIdxHead, 0);
        void* base = alloc<uint8_t>(scratch_bytes(max_rows, capacity), 0xff);
        s = scratch_layout(base, max_rows, capacity);
        scratch_clear(s, nullptr);
        x = alloc<float>(size_t(max_rows) * kWidth);
        y = alloc<float>(size_t(max_rows) * kWidth);
        cuda_ok(cudaDeviceSynchronize(), "setup");
    }
    Card(const Card&) = delete;
    Card& operator=(const Card&) = delete;
    ~Card() {
        cudaSetDevice(device);
        cudaDeviceSynchronize();
        for (void* p : owned) cudaFree(p);
        cudaDeviceSynchronize();
    }
    void set_history(const HostHistory& hh, int rows) {
        cuda_ok(cudaSetDevice(device), "cudaSetDevice");
        cuda_ok(cudaMemcpy(h.k, hh.k.data(), size_t(rows) * kHead * 2, cudaMemcpyHostToDevice), "history");
        cuda_ok(cudaMemcpy(h.v, hh.v.data(), size_t(rows) * kHead * 2, cudaMemcpyHostToDevice), "history");
        cuda_ok(cudaMemcpy(h.ik, hh.ik.data(), size_t(rows) * kIdxHead * 2, cudaMemcpyHostToDevice), "history");
    }
    void run(const float* xh, int pos0, int rows, const Options& opt) {
        cuda_ok(cudaSetDevice(device), "cudaSetDevice");
        cuda_ok(cudaMemcpy(x, xh, size_t(rows) * kWidth * 4, cudaMemcpyHostToDevice), "x");
        const char* err = nullptr;
        if (!forward(w, h, s, x, y, pos0, rows, opt, nullptr, &err)) throw std::runtime_error(err ? err : "forward");
        cuda_ok(cudaDeviceSynchronize(), "forward");
    }
};

// Byte comparison; prints the first difference. Returns true when equal.
template <class T>
bool same(const char* what, const T* a, const T* b, size_t n, const std::string& where) {
    if (std::memcmp(a, b, n * sizeof(T)) == 0) return true;
    size_t bad = 0, first = n;
    for (size_t i = 0; i < n; ++i)
        if (std::memcmp(a + i, b + i, sizeof(T)) != 0) {
            if (first == n) first = i;
            ++bad;
        }
    if constexpr (std::is_floating_point_v<T>)
        std::fprintf(stderr, "DIFF %s %s: %zu of %zu differ, first at %zu: %.9g vs %.9g\n", where.c_str(), what, bad, n,
                     first, double(a[first]), double(b[first]));
    else
        std::fprintf(stderr, "DIFF %s %s: %zu of %zu differ, first at %zu: %lld vs %lld\n", where.c_str(), what, bad, n,
                     first, (long long) a[first], (long long) b[first]);
    return false;
}

}  // namespace strata::nano::attn::test
