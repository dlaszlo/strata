#include "comet/serve.hpp"

#include <iostream>
#include <limits>
#include <sstream>
#include <string_view>
#include <vector>

namespace {
using namespace strata::comet;

struct StubEngine {
    std::vector<float> logits = std::vector<float>(pipe::vocabulary, -100);
    int resets = 0;
    std::vector<int> input;

    size_t begin(const std::vector<int>&, const float*&) { ++resets; return 0; }
    void save_boundary(const std::vector<int>&, size_t, const float*) {}
    void checkpoint(const std::vector<int>&, const float*, bool) {}
    void finish(bool) {}
    int tile_size() const { return 1; }
    const float* prefill(const int* tokens, int, bool, bool) { return advance(*tokens, 1); }
    const float* advance(int token, int) {
        input.push_back(token);
        logits[5] = logits[11] = -100;
        logits[6] = token == 13 ? std::numeric_limits<float>::quiet_NaN() : -100;
        logits[token == 5 ? 11 : 5] = 4;
        return logits.data();
    }
    int predict() const { return 5; }
};

void require(bool check, std::string_view message) {
    if (!check) throw std::runtime_error(std::string(message));
}

void test_pipe() {
    StubEngine engine;
    std::istringstream in(
        "STOP\nGEN 2 temperature=0 top_k=0 seed=1 42\n"
        "GEN 1 4,5\nGEN 0 42\nGEN 2 4,5,6\n"
        "GEN 1 131072\nGEN 1 4,\nGEN 1 top_p=nan 4\nGEN 1 hold=2 4\n"
        "GEN 1 13\nGEN 1 42\nQUIT\nGEN 1 42\n");
    std::ostringstream out;
    serve(engine, 4, in, out);
    const auto text = out.str();
    require(text.starts_with("READY 4\n"), "ready or idle STOP produced the wrong response");
    require(text.find("T 5\nT 11\nDONE 2 1 ") != std::string::npos, "generation or MTP agreement");
    require(text.find(" eos 1 2 0\n") != std::string::npos, "EOS finish or draft counters");
    require(text.find(" length 0 0 0\n") != std::string::npos, "length finish");
    require(text.find("ERR prompt and token limit exceed context capacity\n") != std::string::npos, "context was not checked");
    require(text.find("ERR prompt token outside vocabulary\n") != std::string::npos, "vocabulary was not checked");
    require(text.find("ERR invalid prompt token\n") != std::string::npos, "trailing comma was accepted");
    require(text.find("ERR invalid top_p\n") != std::string::npos, "invalid sampling value was accepted");
    require(text.find("ERR unsupported sampling option hold\n") != std::string::npos, "unknown option was accepted");
    require(text.find(" nonfinite 0 0 0\n") != std::string::npos, "NaN did not finish the request");
    require(engine.resets == 5 && engine.input == std::vector{42, 5, 4, 5, 42, 13, 42}, "request state or QUIT");
}

void test_long_prompt() {
    constexpr int capacity = 262144;
    std::string ids = "1";
    for (int i = 1; i < capacity; ++i) ids += ",1";
    std::istringstream exact("0 " + ids);
    require(pipe::parse_request(exact, capacity).prompt.size() == capacity, "full prompt");
    for (const auto& text : {"1 " + ids, "0 " + ids + ",1"}) {
        std::istringstream over(text);
        try {
            pipe::parse_request(over, capacity);
            throw std::runtime_error("accepted oversized context");
        } catch (const std::invalid_argument&) {}
    }
}

void test_hold() {
    StubEngine engine;
    std::istringstream input(
        "GEN 3 hold=1:13 42\n"  // Hold before advancing token 5.
        "STOP\n"                // Closing the generator may queue a late STOP.
        "GEN 3 hold=1:5 42\n"   // End marker disarms the hold at the boundary.
        "GEN 3 hold=2:13 42\n"  // EOS takes precedence.
        "GEN 1 hold=1:13 42\n"  // No continuation room.
        "GEN 3 hold=0:13 42\nGEN 3 hold=2:131072 42\n"
        "GEN 3 hold=2:13 hold=3:13 42\nGEN 3 hold=2 42\nQUIT\n");
    std::ostringstream out;
    serve(engine, 4, input, out, true, true);
    auto text = out.str();
    require(text.starts_with("READY 4 stop hold\n"), "hold negotiation");
    require(text.find(" hold 1 1 0\n") != std::string::npos, "hold finish and counts");
    const auto first = text.find(" eos 1 2 0\n");
    require(first != std::string::npos && text.find(" eos 1 2 0\n", first+1) != std::string::npos,
            "end marker and EOS");
    require(text.find(" length 1 1 0\n") != std::string::npos, "limit should win at hold");
    require(engine.resets == 4 && engine.input == std::vector{42,42,5,42,5,42}, "advanced past hold");
    std::istringstream lines(text);
    int errors = 0;
    for (std::string line; std::getline(lines, line);)
        errors += line == "ERR invalid hold";
    require(errors == 4, "invalid hold accepted");
}

void test_decode_stop() {
    struct Interruptible : StubEngine {
        bool committed = false;
        const float* advance(int, int) { throw pipe::RequestStopped{}; }
        void finish(bool ok) { committed = ok; }
    } engine;
    std::istringstream input("GEN 3 42\nQUIT\n");
    std::ostringstream out;
    serve(engine, 4, input, out, true, true);
    require(engine.committed && out.str().find(" stop 1 1 0\n") != std::string::npos, "decode stop");
    require(engine.input == std::vector{42}, "stop advanced the emitted token");
}

void test_sampler() {
    std::vector<float> logits(pipe::vocabulary, -100);
    logits[9] = 3;
    logits[10] = 3;
    logits[12] = 2;
    require(pipe::Sampler({}).select(logits.data()) == 9, "greedy tie is not leftmost");
    require(pipe::Sampler({1, 0, 0.1, 0, 24}).select(logits.data()) == 9, "top-p did not retain only the lead token");
    pipe::Sampler min_p({1, 0, 1, 1, 24});
    pipe::Sampler top_k({1, 2, 1, 0, 24});
    bool first = false, second = false;
    for (int i = 0; i < 32; ++i) {
        const int chosen = min_p.select(logits.data());
        require(chosen == 9 || chosen == 10, "min-p did not retain tied leaders");
        require(chosen == top_k.select(logits.data()), "top-k or same-seed ordering");
        first |= chosen == 9;
        second |= chosen == 10;
    }
    require(first && second, "sampled mode did not pick both leading tokens");
}
} // namespace

int main() {
    try {
        test_pipe();
        test_hold();
        test_decode_stop();
        test_long_prompt();
        test_sampler();
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
