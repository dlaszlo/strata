// R4 step 11. One invocation is one lock segment. The parent pins every input and
// executable and resumes only a successfully checkpointed (exit 75) segment.
#pragma once
#include "run_guard.hpp"
#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <thread>
#include <vector>

namespace acceptance {
using namespace strata::nano;
using Clock = std::chrono::steady_clock;
constexpr int vocab = Dims::vocab, routed = 28, ranks = 10, sample = 128;
constexpr int capacity = 262144, generated = 128, prefix = capacity - generated;
constexpr int boundary = prefix - 1; // keep the last prompt token to reproduce its logits after a restore
inline void check(bool ok, const std::string& msg) {
    if (!ok) throw std::runtime_error(msg);
}
inline int top(const float* x) {
    check(x && std::all_of(x, x + vocab, [](float v) { return std::isfinite(v); }), "bad logits");
    return int(std::max_element(x, x + vocab) - x);
}
struct Segment {
    testing::RuntimeLock model{"nano-model.lock", nullptr};
    testing::RuntimeLock gpu{"gpu.lock", nullptr};
    Clock::time_point start = Clock::now();
    std::atomic<bool> stop{false};
    static long free_mib() {
        std::ifstream in("/proc/self/status");
        std::string line;
        while (std::getline(in, line)) {
            if (line.starts_with("RssFile:"))
                return (long(read_meminfo().available >> 10) - std::stol(line.substr(8))) / 1024;
        }
        throw std::runtime_error("cannot measure resident mappings");
    }
    std::thread watch;
    explicit Segment(long planned_gib) {
        check(free_mib() >= (planned_gib + 12) * 1024, "admission would leave less than 12 GiB");
        watch = std::thread([this] {
            while (!stop) {
                try {
                    if (free_mib() < 8192 || seconds() >= 455) {
                        std::fprintf(stderr, "INCOMPLETE: memory floor or segment limit\n");
                        std::_Exit(77);
                    }
                } catch (...) { std::_Exit(77); }
                std::this_thread::sleep_for(std::chrono::milliseconds(100));
            }
        });
    }
    double seconds() const { return std::chrono::duration<double>(Clock::now() - start).count(); }
    ~Segment() { stop = true; watch.join(); }
};
struct Args {
    std::string model, tokens, out, mode;
    bool long_run = false;
    std::vector<int> ids;
    Args(int argc, char** argv) {
        check(argc == 6, "need MODEL IDS OUTPUT t8|t10 control|fused|prompt|pools|reference");
        model = argv[1]; tokens = argv[2]; out = argv[3]; mode = argv[5];
        long_run = std::string(argv[4]) == "t10";
        check(long_run || std::string(argv[4]) == "t8", "bad test");
        std::ifstream in(tokens);
        int x;
        while (in >> x) {
            check(x >= 0 && x < vocab, "bad ID");
            ids.push_back(x);
        }
        check(in.eof() && ids.size() == size_t(long_run ? prefix : sample), "wrong input length");
    }
    std::string state() const { return out + ".state"; }
};
inline void publish(const std::string& out) {
    std::filesystem::rename(out + ".tmp", out);
}
inline void answer(const Args& a, const std::vector<int>& ids) {
    check(ids.size() == generated, "short answer");
    std::ofstream out(a.out + ".tmp");
    for (int id : ids) out << id << '\n';
    out.close();
    check(bool(out), "answer write failed");
    publish(a.out);
}
// T8 stream, row-major. Token ID, 28 ordered top-ten routes, then all F32 logits.
struct Routes {
    std::array<int32_t, routed * ranks> values;
    Routes() { values.fill(-1); }
    void put(int r, const int32_t* picks) {
        check(r >= 0 && r < routed && picks && values[r * ranks] == -1, "duplicate or invalid route");
        for (int j = 0; j < ranks; ++j) {
            check(picks[j] >= 0 && picks[j] < 512 && std::find(picks, picks + j, picks[j]) == picks + j, "bad pick");
            values[r * ranks + j] = picks[j];
        }
    }
    void emit(std::ofstream& out, int32_t token, const float* logits) const {
        check(std::find(values.begin(), values.end(), -1) == values.end(), "missing route");
        top(logits);
        out.write(reinterpret_cast<const char*>(&token), sizeof token);
        out.write(reinterpret_cast<const char*>(values.data()), sizeof values);
        out.write(reinterpret_cast<const char*>(logits), vocab * sizeof(float));
        check(bool(out), "T8 write failed");
    }
};
} // namespace acceptance
