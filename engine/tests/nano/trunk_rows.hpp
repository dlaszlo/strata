// Reader for the full oracle rows written by nano-oracle-rec (DIR/full/ROW.tsv and ROW.bin or ROW.bin.zst), and the
// lookups step 3's replay needs: a node by its name, or by its operator and first source. Every node's bytes are the
// node's logical content in row-major order, as the recorder gathered them.
#pragma once

#include <spawn.h>
#include <sys/wait.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <cinttypes>
#include <functional>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

extern char** environ;

namespace strata::nano::rows {

struct Node {
    int index = 0;
    std::string name, op, type;
    int64_t ne[4] = {};
    uint64_t hash = 0, offset = 0, bytes = 0;
    std::vector<std::string> srcs;
    std::string view;
};

// the recorder's node hash (oracle_rec.cpp): hash_bytes(content, 0x6e616e6f ^ ggml type)
inline uint64_t mix(uint64_t h, uint64_t v) {
    h ^= v + 0x9e3779b97f4a7c15ull + (h << 6) + (h >> 2);
    h *= 0xbf58476d1ce4e5b9ull;
    return h ^ (h >> 31);
}
inline uint64_t hash_bytes(const void* data, size_t n, uint64_t h) {
    const auto* p = static_cast<const uint8_t*>(data);
    size_t i = 0;
    for (; i + 8 <= n; i += 8) { uint64_t v; std::memcpy(&v, p + i, 8); h = mix(h, v); }
    uint64_t t = 0;
    std::memcpy(&t, p + i, n - i);
    return mix(h, t ^ (uint64_t(n - i) << 56));
}
inline uint64_t node_hash_f32(const void* data, size_t n) { return hash_bytes(data, n, 0x6e616e6f ^ 0ull); }
// ggml type ids of the types a row holds (ggml.h)
inline uint64_t type_id(const std::string& t) {
    if (t == "f32") return 0;
    if (t == "f16") return 1;
    if (t == "i32") return 26;
    if (t == "bf16") return 30;
    if (t == "i64") return 27;
    throw std::runtime_error("unknown node type " + t);
}
inline uint64_t type_size(const std::string& t) { return t == "f16" || t == "bf16" ? 2 : t == "i64" ? 8 : 4; }

// Reads the whole output of `zstd -dc FILE` (started with an argument vector, no shell) into out[0..n).
inline void zstd_read(const std::string& file, uint8_t* out, uint64_t n) {
    int fds[2];
    if (pipe(fds) != 0) throw std::runtime_error("pipe failed");
    posix_spawn_file_actions_t fa;
    posix_spawn_file_actions_init(&fa);
    posix_spawn_file_actions_adddup2(&fa, fds[1], 1);
    posix_spawn_file_actions_addclose(&fa, fds[0]);
    posix_spawn_file_actions_addclose(&fa, fds[1]);
    const char* argv[] = {"zstd", "-dcq", "--", file.c_str(), nullptr};
    pid_t pid = 0;
    const int rc = posix_spawnp(&pid, "zstd", &fa, nullptr, const_cast<char* const*>(argv), environ);
    posix_spawn_file_actions_destroy(&fa);
    close(fds[1]);
    if (rc != 0) { close(fds[0]); throw std::runtime_error("cannot start zstd"); }
    uint64_t got = 0;
    for (;;) {
        const ssize_t k = read(fds[0], out + got, got < n ? n - got : 0);
        if (k < 0 && errno == EINTR) continue;
        if (k <= 0) break;
        got += uint64_t(k);
    }
    char extra;
    const bool more = got == n && read(fds[0], &extra, 1) > 0;
    close(fds[0]);
    int status = 0;
    waitpid(pid, &status, 0);
    if (got != n || more || !WIFEXITED(status) || WEXITSTATUS(status) != 0)
        throw std::runtime_error("decompressing " + file + " gave another length or failed");
}

class Row {
public:
    static constexpr uint64_t kMaxRowBytes = uint64_t(4) << 30;   // a full row is about 310 MB
    // `before_alloc(bytes)` is called with the row's size before its buffer is taken (the caller's memory check).
    // Every node's bytes are checked against the recorded hash and its size against its shape.
    Row(const std::string& dir, int row, const std::function<void(uint64_t)>& before_alloc = {}) : row_(row) {
        const std::string stem = dir + "/full/" + std::to_string(row);
        std::ifstream idx(stem + ".tsv");
        if (!idx) throw std::runtime_error("no full row " + stem + ".tsv");
        std::string line;
        while (std::getline(idx, line)) {
            std::vector<std::string> f;
            std::stringstream ss(line);
            std::string c;
            while (std::getline(ss, c, '\t')) f.push_back(c);
            if (f.size() != 12) throw std::runtime_error("malformed line in " + stem + ".tsv");
            Node n;
            n.index = std::stoi(f[0]);
            n.name = f[1];
            n.op = f[2];
            n.type = f[3];
            if (std::sscanf(f[4].c_str(), "%" SCNd64 ",%" SCNd64 ",%" SCNd64 ",%" SCNd64, &n.ne[0], &n.ne[1], &n.ne[2],
                            &n.ne[3]) != 4)
                throw std::runtime_error("malformed shape in " + stem + ".tsv");
            n.hash = std::stoull(f[5], nullptr, 16);
            n.offset = std::stoull(f[6]);
            n.bytes = std::stoull(f[7]);
            if (f[10] != "-") {
                std::stringstream s2(f[10]);
                while (std::getline(s2, c, ',')) n.srcs.push_back(c);
            }
            n.view = f[11];
            if (n.index != int(nodes_.size())) throw std::runtime_error("node indices out of order in " + stem + ".tsv");
            // shape, size and place checked before any arithmetic on them is trusted: every dimension in
            // 0..2^31, the product without overflow, the node inside the largest row this test accepts
            const std::string where = "node " + std::to_string(n.index) + " (" + n.name + ") in " + stem + ".tsv: ";
            if (n.type != "f32" && n.type != "f16" && n.type != "bf16" && n.type != "i32" && n.type != "i64")
                throw std::runtime_error(where + "unknown type " + n.type);
            unsigned __int128 count = 1;
            for (int d = 0; d < 4; ++d) {
                if (n.ne[d] < 0 || n.ne[d] > (int64_t(1) << 31)) throw std::runtime_error(where + "dimension out of range");
                count *= uint64_t(n.ne[d]);
                if (count > kMaxRowBytes) throw std::runtime_error(where + "shape too large");
            }
            if (n.bytes > kMaxRowBytes || n.offset > kMaxRowBytes - n.bytes)
                throw std::runtime_error(where + "offset and size outside the largest accepted row");
            if (count * type_size(n.type) != n.bytes) throw std::runtime_error(where + "size and shape disagree");
            nodes_.push_back(std::move(n));
        }
        uint64_t end = 0;
        for (const Node& n : nodes_) end = std::max(end, n.offset + n.bytes);
        if (before_alloc) before_alloc(end);
        data_.resize(end);
        if (std::FILE* plain = std::fopen((stem + ".bin").c_str(), "rb")) {
            const size_t got = std::fread(data_.data(), 1, end, plain);
            const bool at_end = std::fgetc(plain) == EOF;
            if (std::fclose(plain) != 0 || got != end || !at_end) throw std::runtime_error("short read of " + stem + ".bin");
        } else {
            zstd_read(stem + ".bin.zst", data_.data(), end);
        }
        for (const Node& n : nodes_)
            if (hash_bytes(data_.data() + n.offset, n.bytes, 0x6e616e6f ^ type_id(n.type)) != n.hash)
                throw std::runtime_error("node " + std::to_string(n.index) + " (" + n.name + ") of " + stem +
                                         " does not match its recorded hash");
    }

    int row() const { return row_; }
    const std::vector<Node>& nodes() const { return nodes_; }
    const Node& node(int i) const { return nodes_.at(i); }
    // the node's bytes (checked against the recorded hash when the row was read)
    const float* f32(const Node& n) const {
        if (n.type != "f32") throw std::runtime_error("node " + n.name + " is not F32");
        if (n.bytes % 4) throw std::runtime_error("node " + n.name + " has a partial F32 value");
        return reinterpret_cast<const float*>(data_.data() + n.offset);
    }
    const uint8_t* bytes(const Node& n) const { return data_.data() + n.offset; }
    // first node with this exact name at or after `from`
    const Node& named(const std::string& name, int from = 0) const {
        for (size_t i = from; i < nodes_.size(); ++i)
            if (nodes_[i].name == name) return nodes_[i];
        throw std::runtime_error("row " + std::to_string(row_) + ": no node " + name);
    }
    // first node with this operator whose first source is the leaf `leaf` (a weight name)
    const Node& by_weight(const std::string& op, const std::string& leaf) const {
        const std::string want = "l:" + leaf;
        for (const Node& n : nodes_)
            if (n.op == op && !n.srcs.empty() && n.srcs[0] == want) return n;
        throw std::runtime_error("row " + std::to_string(row_) + ": no " + op + " of " + leaf);
    }
    // the node a source entry "nINDEX" names
    const Node& src(const Node& n, int k) const {
        const std::string& s = n.srcs.at(k);
        if (s.size() < 2 || s[0] != 'n') throw std::runtime_error("source " + s + " of " + n.name + " is not a node");
        return nodes_.at(std::stoi(s.substr(1)));
    }
    // the first node after `after` with this operator that reads node `of` as a source
    const Node& consumer(const Node& of, const std::string& op, int after = -1) const {
        const std::string want = "n" + std::to_string(of.index);
        for (size_t i = std::max(after + 1, of.index + 1); i < nodes_.size(); ++i) {
            if (nodes_[i].op != op) continue;
            for (const auto& s : nodes_[i].srcs)
                if (s == want) return nodes_[i];
        }
        throw std::runtime_error("row " + std::to_string(row_) + ": no " + op + " reading " + of.name);
    }

private:
    // Only the multi-row operator test packs independently verified recordings.
    friend struct SpanRows;
    int row_;
    std::vector<Node> nodes_;
    std::vector<uint8_t> data_;
};

}  // namespace strata::nano::rows
