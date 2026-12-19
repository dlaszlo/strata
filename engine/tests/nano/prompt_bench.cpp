// nano-prompt-bench: time to the first token of one prompt through a chosen prompt path (plan M10), with the logits'
// hash, so that the paths and tile sizes can also be checked against each other (they must give the same bytes).
//
//   nano-prompt-bench --model GGUF --tokens FILE [--n N] [--path auto|short|medium|long] [--tile N] [--span N]
//                     [--attn-rows N] [--short-max N] [--blocksum] [--scalar-experts] [--capacity N] [--device 0] [--cache-gib 16]
//                     [--minutes 10] [--wait-minutes 120]
//
// FILE: a fixture's .tok.json (its "prompt_tokens" list) or whitespace-separated token IDs; the first N are read
// (all by default). Prints the load time, the reading time (the first token's time without the load), tokens per
// second, the reader's counters, the argmax and a hash of the logits. Takes the lock pair (nano-model.lock, then
// gpu.lock) without blocking, retried for --wait-minutes; a watchdog ends the run --minutes after the locks were
// taken (exit 77). Exit 0 done, 2 usage or run error, 76 the locks were not free.
#include "join.hpp"
#include "locks.hpp"
#include "memory.hpp"
#include "prompt.hpp"
#include "trunk_rows.hpp"

#include <chrono>
#include <cinttypes>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

using namespace strata::nano;

namespace {

[[noreturn]] void usage(const std::string& why) {
    std::fprintf(stderr, "nano-prompt-bench: %s\n", why.c_str());
    std::exit(2);
}

std::vector<int> read_tokens(const std::string& path) {
    std::ifstream f(path);
    if (!f) usage("cannot read " + path);
    std::stringstream ss;
    ss << f.rdbuf();
    std::string s = ss.str();
    const size_t k = s.find("\"prompt_tokens\"");
    if (k != std::string::npos) {
        const size_t a = s.find('[', k), b = s.find(']', k);
        if (a == std::string::npos || b == std::string::npos || b < a) usage(path + ": no prompt_tokens list");
        s = s.substr(a + 1, b - a - 1);
        for (char& c : s)
            if (c == ',') c = ' ';
    }
    std::vector<int> t;
    std::istringstream in(s);
    long long v;
    while (in >> v) {
        if (v < 0 || v >= Dims::vocab) usage(path + ": token outside the vocabulary");
        t.push_back(int(v));
    }
    if (!in.eof()) usage(path + ": not a list of token IDs");
    return t;
}

prompt::Path parse_path(const std::string& s) {
    if (s == "auto") return prompt::Path::Auto;
    if (s == "short") return prompt::Path::Short;
    if (s == "medium") return prompt::Path::Medium;
    if (s == "long") return prompt::Path::Long;
    usage("--path must be auto, short, medium or long");
}
const char* path_name(prompt::Path p) {
    switch (p) {
        case prompt::Path::Short: return "short";
        case prompt::Path::Medium: return "medium";
        case prompt::Path::Long: return "long";
        default: return "auto";
    }
}

}  // namespace

int main(int argc, char** argv) {
    std::string model_path, tok_path;
    int n = 0, capacity = 0, device = 0;
    double cache_gib = 16.0, minutes = 10.0, wait_minutes = 120.0;
    bool blocksum = false;
    prompt::Options popt;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&]() -> std::string {
            if (i + 1 >= argc) usage(a + " needs a value");
            return argv[++i];
        };
        if (a == "--model") model_path = next();
        else if (a == "--tokens") tok_path = next();
        else if (a == "--n") n = std::stoi(next());
        else if (a == "--path") popt.path = parse_path(next());
        else if (a == "--tile") popt.tile = std::stoi(next());
        else if (a == "--span") popt.span = std::stoi(next());
        else if (a == "--attn-rows") popt.attn_rows = std::stoi(next());
        else if (a == "--short-max") popt.short_max = std::stoi(next());
        else if (a == "--blocksum") blocksum = true;
        else if (a == "--scalar-experts") popt.expert_tensor_cores = false;
        else if (a == "--capacity") capacity = std::stoi(next());
        else if (a == "--device") device = std::stoi(next());
        else if (a == "--cache-gib") cache_gib = std::stod(next());
        else if (a == "--minutes") minutes = std::stod(next());
        else if (a == "--wait-minutes") wait_minutes = std::stod(next());
        else usage("unknown option " + a);
    }
    if (model_path.empty() || tok_path.empty()) usage("needs --model and --tokens");
    if (!std::isfinite(minutes) || minutes < 1.0 || minutes > 60.0) usage("--minutes must be in 1..60");
    if (!std::isfinite(wait_minutes) || wait_minutes < 0.0 || wait_minutes > 24 * 60) usage("--wait-minutes must be in 0..1440");
    if (!std::isfinite(cache_gib) || cache_gib < 1.0 || cache_gib > 64.0) usage("--cache-gib must be in 1..64");
    std::vector<int> tokens = read_tokens(tok_path);
    if (n > 0) {
        if (n > int(tokens.size())) usage("--n beyond the file's tokens");
        tokens.resize(size_t(n));
    }
    if (tokens.empty()) usage("no tokens");
    if (capacity == 0) capacity = (int(tokens.size()) + 1 + 255) / 256 * 256;
    if (capacity < int(tokens.size()) + 1) usage("--capacity below the prompt length + 1");
    try {
        locks::Pair locks;
        if (!locks.take(wait_minutes)) {
            std::printf("nano-prompt-bench: the lock pair was not free within %.1f minutes\n", wait_minutes);
            return 76;
        }
        const auto t0 = std::chrono::steady_clock::now();
        std::thread([minutes] {
            std::this_thread::sleep_for(std::chrono::duration<double>(minutes * 60.0));
            std::fprintf(stderr, "nano-prompt-bench: watchdog: %.1f minutes since the locks\n", minutes);
            std::fflush(stderr);
            std::_Exit(77);
        }).detach();
        Model m(model_path);
        const uint64_t cache_bytes = join::admit(m, uint64_t(cache_gib * double(1ull << 30)), 3 * kGiB);
        auto fetch = join::pread_fetch(m);
        join::Options opt;
        opt.device = device;
        opt.capacity = capacity;
        opt.expert_cache_bytes = cache_bytes;
        opt.arith = blocksum ? join::kBlockSum : join::kPlain;
        join::Session s(m, fetch, opt);
        fetch = {};
        prompt::Reader reader(s, popt);
        const auto t1 = std::chrono::steady_clock::now();
        std::vector<float> logits(Dims::vocab);
        reader.read(tokens.data(), int(tokens.size()), logits.data());
        const auto t2 = std::chrono::steady_clock::now();
        const double load = std::chrono::duration<double>(t1 - t0).count();
        const double read = std::chrono::duration<double>(t2 - t1).count();
        int best = 0;
        for (int i = 1; i < Dims::vocab; ++i)
            if (logits[size_t(i)] > logits[size_t(best)]) best = i;
        const prompt::Reader::Stats st = reader.stats();
        std::printf("nano-prompt-bench: %zu tokens, path %s, layout tile %d span %d attn-rows %d slots %d, %s experts%s\n",
                    tokens.size(), path_name(reader.last_path()), st.tile, st.span, st.attn_rows, st.arena_slots,
                    blocksum ? "block-sum" : "plain",
                    blocksum ? (popt.expert_tensor_cores ? " (tensor cores)" : " (scalar card kernels)") : "");
        std::printf("  load %.1f s, reading %.2f s (%.1f tokens/s)\n", load, read, double(tokens.size()) / read);
        std::printf("  spans %" PRIu64 ", tiles %" PRIu64 ", host expert pairs %" PRIu64 ", card expert pairs %" PRIu64
                    ", staged experts %" PRIu64 " (%" PRIu64 " bytes), launches %" PRIu64 "\n",
                    st.spans, st.tiles, st.host_expert_pairs, st.card_expert_pairs, st.staged_experts, st.staged_bytes,
                    st.launches);
        std::printf("  argmax %d, logits hash %016" PRIx64 "\n", best,
                    rows::hash_bytes(logits.data(), logits.size() * 4, 1));
    } catch (const std::exception& e) {
        std::fprintf(stderr, "nano-prompt-bench: %s\n", e.what());
        return 2;
    }
    return 0;
}
