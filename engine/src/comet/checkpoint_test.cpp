// Exercise the real lease, file and GEN paths without loading CUDA or a model.
#include "checkpoints.hpp"
#include "serve.hpp"
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <sys/stat.h>

namespace {
namespace fs = std::filesystem;
using namespace strata::comet;

struct TestEngine {
    struct { int ctx = 32, mtp = 5; } opts;
    std::vector<int> saved_prompt, history;
    std::vector<float> saved_logits;
    bool valid = false, boundary_valid = false;
    int recurrent = 0, saved = 0;
    std::vector<float> next;

    bool transfer_boundary(strata::sessions::Stream& io, int, bool) { return io.pod(saved); }
    size_t begin(const std::vector<int>& prompt, const float*& logits) {
        if (valid && boundary_valid && saved_prompt.size() <= prompt.size() &&
            std::equal(saved_prompt.begin(), saved_prompt.end(), prompt.begin())) {
            recurrent = saved;
            logits = saved_logits.data();
            return saved_prompt.size();
        }
        boundary_valid = false;
        recurrent = 0;
        return 0;
    }
    int tile_size() const { return 1; }
    const float* prefill(const int* tokens, int, bool, bool) {
        next.assign(strata::comet::pipe::vocabulary, -10);
        recurrent = (recurrent + *tokens) % strata::comet::pipe::vocabulary;
        next[recurrent] = 10;
        return next.data();
    }
    void checkpoint(const std::vector<int>& prompt, const float* logits, bool keep) {
        if (!keep || !boundary_valid) save_boundary(prompt, prompt.size(), logits);
    }
    void save_boundary(const std::vector<int>& prompt, size_t n, const float* logits) {
        saved_prompt.assign(prompt.begin(), prompt.begin()+n);
        if (logits != saved_logits.data()) saved_logits.assign(logits, logits + strata::comet::pipe::vocabulary);
        saved = recurrent;
        boundary_valid = true;
    }
    int predict() const { return -1; }
    const float* advance(int, int) { throw strata::comet::pipe::RequestStopped{}; }
    void finish(bool ok) { valid = ok; }
};

struct Workspace {
    fs::path root;
    ~Workspace() { std::error_code ec; fs::remove_all(root, ec); }
};

std::string run(const std::string& input) {
    TestEngine engine;
    Checkpoints slots;
    if (!slots.enabled()) throw std::runtime_error("managed Comet sessions disabled");
    std::istringstream requests(input + "QUIT\n");
    std::ostringstream replies;
    serve(engine, engine.opts.ctx, requests, replies, true, true, &slots);
    slots.save(engine);
    return replies.str();
}

void expect(const std::string& response, const std::string& text) {
    if (response.find(text) == std::string::npos) throw std::runtime_error("expected " + text + " in " + response);
}

void check_reuse(const std::string& response, const std::vector<int>& expected) {
    std::istringstream lines(response);
    std::vector<int> counts;
    for (std::string line; std::getline(lines, line);)
        if (line.starts_with("DONE ")) counts.push_back(std::stoi(line.substr(line.rfind(' '))));
    if (counts != expected) throw std::runtime_error("unexpected Comet reuse sequence: " + response);
}
} // namespace

int main() try {
    ::umask(0077);
    char name[] = "comet-checkpoint.XXXXXX";
    if (!::mkdtemp(name)) throw std::runtime_error("cannot create test directory");
    Workspace work{fs::absolute(name)};
    ::setenv("STRATA_SESSION_DIR", work.root.c_str(), 1);
    ::setenv("STRATA_SESSION_ENGINE", "comet", 1);
    ::setenv("STRATA_SESSION_IDENTITY", std::string(64, 'c').c_str(), 1);
    const std::string a(32, 'a'), b(32, 'b');
    std::ofstream(work.root / "0.lease") << a;
    std::ofstream(work.root / "1.lease") << b;
    const std::string ask = "GEN 1 session=";
    auto ab = run(ask + a + " 4,5\n" + ask + b + " 4,5\n" + ask + a + " 4,5,6\n");
    expect(ab, "INFO managed_sessions=1\nREADY 32 stop hold\n");
    expect(ab, "T 15\nDONE 1 3 ");
    check_reuse(ab, {0, 0, 2});
    auto resumed = run(ask + a + " 4,5,6\n");
    expect(resumed, "T 15\nDONE 1 3 ");
    expect(resumed, " length 0 0 3\n");
    check_reuse(run(ask + b + " 4,7\n"), {0});
    expect(run(ask + a + " session=" + b + " 4,5,6\n"), "ERR invalid session\n");
    fs::path file;
    for (const auto& entry : fs::directory_iterator(work.root))
        if (entry.path().filename().string().starts_with("0.comet.")) file = entry.path();
    fs::resize_file(file, fs::file_size(file)-1);
    expect(run(ask + a + " 4,5,6\n"), " length 0 0 0\n");
    expect(run("GEN 2 session=" + a + " 4,5,6,7\n"), " stop 0 0 3\n");
    if (fs::exists(file)) throw std::runtime_error("STOP published a Comet checkpoint");
    check_reuse(run(ask + a + " 4,5\nGEN 1 4,5\n" + ask + a + " 4,5\n"), {0, 0, 2});
    const std::string prefix = " 1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,";
    check_reuse(run("GEN 1"+prefix+"3\nGEN 1"+prefix+"4,5\n"), {0, 8});
    check_reuse(run("GEN 1 4,5\nGEN 1 4,5,6\nGEN 1 4,7\n"), {0, 2, 0});
    const std::string unissued(32, 'f');
    check_reuse(run("GEN 1 4,5\n"+ask+unissued+" 4,5\nGEN 1 4,5\nGEN 1 4,5\n"), {0, 0, 0, 2});
    check_reuse(run(ask+a+prefix+"3\n"), {0});
    auto changed = run(ask+a+prefix+"4,5\n");
    check_reuse(changed, {8});
    expect(changed, "T 24\n");
    fs::remove(work.root / "0.lease");
    check_reuse(run(ask + a + " 4,5\n"), {0});
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
