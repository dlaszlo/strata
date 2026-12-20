// nano-serve-proto: host tests of engine/src/nano/serve.hpp, the engine side of Nano's server pipe, on a fake forward pass:
// request parsing, the lines a request writes, the hold rule, STOP, the reuse plan and the checkpoint positions. The reuse cases
// are the same as in terminal/serve/test_nano.py (FakeEngineProtocol), so the C++ pipe and the Python stand-in cannot drift apart.
#include "serve.hpp"

#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <deque>
#include <functional>
#include <limits>
#include <mutex>
#include <streambuf>
#include <thread>
#include <sstream>
#include <string>
#include <vector>

using namespace strata::nano::serve;

static int failures = 0;
#define CHECK(c) do { if (!(c)) { std::fprintf(stderr, "FAIL %s:%d %s\n", __FILE__, __LINE__, #c); ++failures; } } while (0)

struct FakeSession {
    int tile = 4;
    int stop_after = -1;                    // advance() throws RequestStopped on this call (counted from 0)
    int fail_prefill = -1;                  // prefill() throws on this call (counted from 0 within a request)
    std::function<void()> on_advance;       // called at every advance (the live STOP test waits there)
    std::vector<std::pair<std::size_t, int>> reads;   // (first position, rows) of every prefill call
    std::vector<std::size_t> checkpoints, dropped;
    std::set<std::size_t> live;             // checkpoints held across requests, and the most held at once
    std::size_t peak = 0;
    std::size_t position = 0;
    int advances = 0, prefills = 0;
    bool finished = false, finished_ok = false;
    float logits[1] = {0};
    std::vector<int> parked;
    int loads = 0, saves = 0, invalidations = 0;
    bool corrupt = false;

    int load_park(const std::string&, const int* ids, int count) {
        ++loads;
        if (corrupt || int(parked.size()) > count || !std::equal(parked.begin(), parked.end(), ids))
            throw std::runtime_error("invalid fake checkpoint");
        position = parked.size();
        return int(position);
    }
    void save_park(const std::string&, const std::vector<int>& ids, std::size_t n) {
        ++saves;
        CHECK(live.count(n) && n <= ids.size() && ids.size() == position);
        parked.assign(ids.begin(), ids.begin() + n);
    }

    std::size_t begin(const Request&, const ReusePlan& plan) {
        reads.clear(); checkpoints.clear(); dropped.clear(); advances = 0; prefills = 0; finished = false;
        position = plan.keep;
        return plan.keep;
    }
    int tile_size() const { return tile; }
    const float* prefill(const int*, int n, bool) {
        if (prefills++ == fail_prefill) throw std::runtime_error("injected prefill failure");
        reads.push_back({position, n});
        position += n;
        return logits;
    }
    void checkpoint_at(std::size_t p) { checkpoints.push_back(p); live.insert(p); peak = std::max(peak, live.size()); }
    void drop_checkpoint(std::size_t p) { dropped.push_back(p); live.erase(p); }
    const float* advance(int, int) {
        if (on_advance) on_advance();
        if (advances++ == stop_after) throw RequestStopped();
        ++position;
        return logits;
    }
    void finish(bool ok) { finished = true; finished_ok = ok; if (!ok) { ++invalidations; live.clear(); } }
};

static const auto never = [] { return false; };

struct ScriptSampler {
    std::vector<int> script;
    std::size_t next = 0;
    int select(const float*) { return next < script.size() ? script[next++] : end_token; }
};

static Request parse(const std::string& line, int capacity = 64, bool hold = true) {
    std::istringstream in(line);
    return parse_request(in, capacity, hold, true);
}

static bool refused(const std::string& line, int capacity = 64, bool hold = true) {
    try { parse(line, capacity, hold); } catch (const std::invalid_argument&) { return true; }
    return false;
}

static std::vector<std::string> lines_of(const std::string& text) {
    std::vector<std::string> out;
    std::istringstream in(text);
    for (std::string l; std::getline(in, l);) out.push_back(l);
    return out;
}

static std::string fields(const std::string& done, int from) {   // DONE's fields from index `from` (skips the two timings)
    std::istringstream in(done);
    std::string w, out;
    for (int i = 0; in >> w; ++i) if (i >= from) out += (out.empty() ? "" : " ") + w;
    return out;
}

static void test_parse() {
    const Request r = parse("4 temperature=1.0 top_p=1.0 min_p=0.005 top_k=0 seed=7 hold=3:35 1,34,9");
    CHECK(r.limit == 4 && r.prompt == std::vector<int>({1, 34, 9}));
    CHECK(r.sampling.temperature == 1.0 && r.sampling.min_p == 0.005 && r.sampling.seed == 7);
    CHECK(r.hold_after == 3 && r.hold_end == 35);
    CHECK(refused("4 hold=3:35 1,2", 64, false));               // a hold the engine did not offer
    CHECK(refused("4 presence_penalty=1 1,2"));
    CHECK(refused("4 top_p=0 1,2"));
    CHECK(refused("4 1,262144"));                               // outside the vocabulary
    CHECK(refused("4 1,2 3"));                                  // anything after the prompt
    CHECK(refused("62 1,2,3"));                                 // prompt and limit over the capacity
    CHECK(!refused("61 1,2,3"));
    CHECK(refused("4"));
}

static void test_vision() {
    namespace vision = strata::nano::vision;
    struct Temp {
        char path[40] = ".nano image.XXXXXX";
        int fd = ::mkstemp(path);
        ~Temp() { if (fd >= 0) { ::close(fd); ::unlink(path); } }
    } file;
    if (file.fd < 0) throw std::runtime_error("cannot create test rows");
    const char* digits = "0123456789abcdef";
    std::string hex;
    for (unsigned char c : std::string(file.path)) {
        hex += digits[c >> 4];
        hex += digits[c & 15];
    }
    const std::string arg = "1 vision=" + hex;
    const std::string line = arg + " 1,3,-1,12,-1,5";
    CHECK(refused("1 1,-1,5"));
    CHECK(refused("1 vision= 1,-1"));
    CHECK(refused("1 vision=0 1,-1"));
    CHECK(refused("1 vision=zz 1,-1"));
    CHECK(refused("1 vision=00 1,-1"));
    CHECK(refused(line));  // empty file

    std::array<vision::Row, 2> rows{};
    rows[0][0] = 1.00000011920928955078125f;
    rows[1].back() = -2.00001f;
    auto publish = [&] {
        if (::pwrite(file.fd, rows.data(), sizeof(rows), 0) != ssize_t(sizeof(rows)))
            throw std::runtime_error("cannot write test rows");
    };
    publish();
    CHECK(::fchmod(file.fd, 0640) == 0);
    CHECK(refused(line));
    CHECK(::fchmod(file.fd, 0600) == 0);
    const auto alias = std::string(file.path) + ".link";
    if (::link(file.path, alias.c_str()) == 0) {
        CHECK(refused(line));
        CHECK(::unlink(alias.c_str()) == 0);
    } else CHECK(false);
    if (::symlink(file.path, alias.c_str()) == 0) {
        CHECK(refused(arg + "2e6c696e6b 1,-1,-1"));  // ".link"
        CHECK(::unlink(alias.c_str()) == 0);
    } else CHECK(false);
    std::string many = arg + " 1";
    for (int i = 0; i <= 8192; ++i) many += ",-1";
    CHECK(refused(many, 16384));
    CHECK(refused(arg + " 1,5"));
    CHECK(refused(arg + " 1,-1"));
    CHECK(refused(arg + " 1,-1,-1,-1"));
    CHECK(refused(arg + " 1,-2,-1,-1"));
    CHECK(refused(arg + " vision=" + hex + " 1,-1,-1"));
    std::istringstream disabled(line);
    try {
        parse_request(disabled, 64, true);
        CHECK(false);
    } catch (const std::invalid_argument& exc) { CHECK(std::string(exc.what()) == "image rows disabled"); }
    const auto r = parse(line);
    bool denied = false;
    try {
        std::istringstream input(line);
        parse_request(input, 64, true, true, [&](std::size_t bytes) {
            CHECK(bytes == sizeof(rows) + r.prompt.size() * sizeof(int));
            throw std::runtime_error("insufficient memory");
        });
    } catch (const std::runtime_error&) { denied = true; }
    CHECK(denied);
    CHECK(r.images && !r.images->at(0) && !r.images->at(3) && !r.images->at(6));
    CHECK(*r.images->at(2) == rows[0] && *r.images->at(4) == rows[1]);
    std::array<float, 3 * vision::width> expanded;
    vision::expand(*r.images->at(2), expanded.data());
    for (std::size_t i = 0; i < expanded.size(); ++i) CHECK(expanded[i] == rows[0][i / 3]);

    FakeSession s;
    Committed c(2);
    auto expect = [&](const Request& req, int keep) {
        ScriptSampler sampler{{end_token}};
        std::ostringstream out;
        run_request(s, sampler, c, req, out, never);
        CHECK(fields(lines_of(out.str()).back(), 8) == std::to_string(keep));
    };
    expect(r, 0);
    expect(parse(line), 5);  // identical data in a new allocation
    rows[1].back() = -2.f;
    publish();
    expect(parse(line), 4);  // changed data under the same name
    rows[0][0] = 1.f;
    publish();
    expect(parse(line), 2);  // even a low mantissa bit changes reuse
    expect(parse("1 1,3,7,12,8,5"), 2);
    expect(r, 2);
    s.fail_prefill = 0;
    bool failed = false;
    try { expect(r, 5); }
    catch (const std::runtime_error&) { failed = true; }
    CHECK(failed && s.invalidations == 1 && c.tokens().empty() && c.checkpoints().empty());
    s.fail_prefill = -1;
    expect(r, 0);

    // Neither text parking nor a previous successful GEN may save image checkpoints.
    auto pipe = [](FakeSession& fake, const std::string& commands) {
        std::istringstream in(commands + "QUIT\n");
        std::ostringstream out;
        serve(fake, [](const Sampling&) { return ScriptSampler{{end_token}}; },
              32, "ab12", in, out, 2, "ab12.nck", true);
        CHECK(lines_of(out.str()).front() == "INFO conversation_key=ab12 images=1");
        CHECK(lines_of(out.str()).back().starts_with("DONE "));
    };
    const auto image = "GEN " + line + "\n";
    const std::string text = "GEN 1 1,3,7,12,8,5\n";
    FakeSession first, last, edited;
    first.parked = {1, 3};
    pipe(first, image);
    CHECK(first.loads == 0 && first.saves == 0);
    pipe(last, text + image);
    CHECK(last.loads == 1 && last.saves == 0);
    pipe(edited, image + text);
    CHECK(edited.loads == 0 && edited.saves == 1 && edited.parked == std::vector<int>({1,3,7,12,8}));

    rows[0][0] = std::numeric_limits<float>::infinity();
    publish();
    CHECK(refused(line));
    rows[0][0] = std::numeric_limits<float>::quiet_NaN();
    publish();
    CHECK(refused(line));
    expect(r, 5);  // immutable snapshot survives replacement of the file
}

static void test_reply_lines() {
    FakeSession s;
    ScriptSampler sampler{{34, 100, 35, 200, end_token, 300}};
    Committed c(8);
    std::ostringstream out;
    run_request(s, sampler, c, parse("16 1,3,5,7,9,11,4"), out, never);
    const auto l = lines_of(out.str());
    CHECK(l.size() == 1 + 5 + 1 || l.size() == 2 + 5 + 1);
    CHECK(l.front().rfind("PP ", 0) == 0);
    CHECK(l[l.size() - 6] == "T 34" && l[l.size() - 2] == "T 2");
    CHECK(fields(l.back(), 0).rfind("DONE 5 7 ", 0) == 0);
    CHECK(fields(l.back(), 5) == "eos 0 0 0");
    CHECK(s.finished && s.finished_ok);
    CHECK(c.tokens() == std::vector<int>({1, 3, 5, 7, 9, 11, 4, 34, 100, 35, 200}));
}

static void test_hold() {
    for (const bool thinks : {true, false}) {
        FakeSession s;
        ScriptSampler sampler{thinks ? std::vector<int>{34, 5, 6, 7, 8, end_token} : std::vector<int>{5, 6, 7, 8, end_token}};
        Committed c;
        std::ostringstream out;
        run_request(s, sampler, c, parse("16 hold=3:35 1,4"), out, never);
        const auto done = lines_of(out.str()).back();
        // a reply that opens [THINK] stops after 3 tokens; one that answers directly is not held
        CHECK(fields(done, 5).rfind(thinks ? "hold" : "eos", 0) == 0);
        CHECK(fields(done, 1).rfind(thinks ? "3 " : "5 ", 0) == 0);
    }
    FakeSession s;                                              // [/THINK] before the count: the hold ends
    ScriptSampler sampler{{34, 5, 35, 7, 8, end_token}};
    Committed c;
    std::ostringstream out;
    run_request(s, sampler, c, parse("16 hold=3:35 1,4"), out, never);
    CHECK(fields(lines_of(out.str()).back(), 5).rfind("eos", 0) == 0);
}

static void test_stop() {
    FakeSession s;
    s.stop_after = 1;
    ScriptSampler sampler{{34, 5, 6, 7, end_token}};
    Committed c;
    std::ostringstream out;
    run_request(s, sampler, c, parse("16 1,4"), out, never);
    const auto l = lines_of(out.str());
    CHECK(fields(l.back(), 5).rfind("stop", 0) == 0);
    CHECK(fields(l.back(), 1).rfind("2 ", 0) == 0);             // two tokens written; the third advance never ran
}

// One request through run_request: the prompt, the generated script; returns DONE's `reused`.
static std::size_t run(FakeSession& s, Committed& c, const std::vector<int>& prompt, std::vector<int> script) {
    ScriptSampler sampler{std::move(script)};
    Request r;
    r.limit = 64;
    r.prompt = prompt;
    std::ostringstream out;
    run_request(s, sampler, c, r, out, never);
    std::istringstream done(lines_of(out.str()).back());
    std::string w;
    for (int i = 0; i < 9; ++i) done >> w;
    return std::stoul(w);
}

static std::vector<int> seq(int n, int base) {
    std::vector<int> v;
    for (int i = 0; i < n; ++i) v.push_back(base + i);
    return v;
}

// Only checkpoints that were really taken on the committed branch are offered (the same cases as test_nano.py
// FakeEngineProtocol.test_reuse_plan, so the C++ pipe and the Python stand-in cannot drift apart).
static void test_reuse_plan() {
    FakeSession s;
    Committed c(8);
    const auto p1 = seq(20, 100);
    CHECK(run(s, c, p1, {7, 8, 9, end_token}) == 0);
    CHECK(c.tokens().size() == 23);                             // p1 + 7, 8, 9 (the end token is not committed)
    CHECK((c.checkpoints() == std::set<std::size_t>{8, 16, 19, 20}));
    auto ext = p1;
    ext.insert(ext.end(), {7, 8, 9, end_token, 50});
    CHECK(c.plan(ext).keep == 23 && !c.plan(ext).rewind);       // extends the committed tokens: all kept
    auto edit = p1;
    edit[13] = 1;
    CHECK(c.plan(edit).keep == 8 && c.plan(edit).rewind);       // shared 13: the checkpoint at 8
    auto after = p1;
    after.insert(after.end(), {7, 99});
    CHECK(c.plan(after).keep == 20 && c.plan(after).rewind);    // shared 21: the prompt-end checkpoint at 20
    CHECK(c.plan(seq(5, 100)).keep == 0);                        // below the first checkpoint: the empty state
    CHECK(c.plan(p1).keep == 19 && c.plan(p1).rewind);          // the same prompt again: one token read (the mark before its end)
}

// Codex's chain: a checkpoint of a branch that was cut away is never offered again.
static void test_edited_chain() {
    FakeSession s;
    Committed c(8);
    CHECK(run(s, c, seq(5, 100), {end_token}) == 0);            // checkpoint at 5 (prompt end)
    auto second = seq(7, 100);
    second[1] = 1;                                              // edited at index 1: back to the empty state
    CHECK(run(s, c, second, {end_token}) == 0);
    CHECK((c.checkpoints() == std::set<std::size_t>{6, 7}));    // 4 and 5 belonged to the first branch
    CHECK((s.dropped == std::vector<std::size_t>{4, 5}));
    auto third = second;
    third[5] = 2;                                               // shares 5 with the second prompt: no checkpoint at 5 exists
    CHECK(c.plan(third).keep == 0 && c.plan(third).rewind);
    // generation crosses a checkpoint position: prompt 7 + three committed generated tokens; the state reached 8 while generating
    FakeSession g;
    Committed d(8);
    run(g, d, seq(7, 100), {40, 41, 42});                       // limit 64, script ends: the sampler gives the end token next
    CHECK(d.checkpoints().count(8) == 1 && g.checkpoints.back() == 8);
    auto branch = d.tokens();
    branch.resize(9);
    branch[8] = 77;                                             // shares 8 positions
    branch.push_back(5);
    CHECK(d.plan(branch).keep == 8 && d.plan(branch).rewind);
}

// A request that fails leaves no committed state; the retry equals a run on a fresh engine.
static void test_failure_then_retry() {
    const auto prompt = seq(13, 100);
    FakeSession fresh;
    Committed fc(8);
    run(fresh, fc, seq(9, 200), {end_token});
    const auto want = run(fresh, fc, prompt, {50, end_token});
    const auto want_reads = fresh.reads;

    FakeSession s;
    Committed c(8);
    run(s, c, seq(9, 200), {end_token});
    run(s, c, prompt, {50, end_token});                         // committed: prompt + 50
    s.fail_prefill = 0;
    bool threw = false;
    try {
        auto edited = prompt;
        edited[10] = 3;
        ScriptSampler sampler{{end_token}};
        Request r;
        r.limit = 4;
        r.prompt = edited;
        std::ostringstream out;
        run_request(s, sampler, c, r, out, never);
    } catch (const std::runtime_error&) { threw = true; }
    CHECK(threw && s.finished && !s.finished_ok);
    CHECK(c.tokens().empty() && c.checkpoints().empty());
    s.fail_prefill = -1;
    FakeSession clean;
    Committed cc(8);
    CHECK(run(s, c, prompt, {50, end_token}) == run(clean, cc, prompt, {50, end_token}));
    CHECK(s.reads == clean.reads && s.checkpoints == clean.checkpoints && c.tokens() == cc.tokens());
    CHECK(want == 0 && want_reads == clean.reads);
    // non-finite logits: no committed state either
    FakeSession nf;
    Committed nc(8);
    run(nf, nc, prompt, {-1});
    CHECK(nf.finished && !nf.finished_ok && nc.tokens().empty());
}

// The same prompt sent again reads one token; prompt marks are kept for the last two prompts only, and their memory is bounded.
static void test_resend_and_mark_cap() {
    FakeSession s;
    Committed c(8);
    auto p = seq(13, 100);
    run(s, c, p, {50, end_token});
    CHECK(run(s, c, p, {50, end_token}) == 12);                 // regenerate: the mark before the end
    CHECK((s.reads == std::vector<std::pair<std::size_t, int>>{{12, 1}}));
    Committed d(8);
    FakeSession t;
    auto q = seq(3, 100);
    for (int turn = 0; turn < 4; ++turn) {                     // each turn extends the committed tokens by four
        run(t, d, q, {60 + turn, end_token});
        q = d.tokens();
        for (int i = 0; i < 4; ++i) q.push_back(200 + 10 * turn + i);
    }
    std::size_t prompt_marks = 0;
    for (const auto m : d.checkpoints()) prompt_marks += m % 8 != 0;
    CHECK(prompt_marks == prompt_marks_kept);
    CHECK((t.dropped == std::vector<std::size_t>{3, 7}));       // the session was told to free the older ones
    CHECK(checkpoint_bytes == 31653888);
    CHECK(max_checkpoints(262144) == 36 && max_checkpoint_bytes(262144) == 36 * checkpoint_bytes);
}

// Codex's case: old prompt marks are freed before a new one is taken, so the peak never passes max_checkpoints().
static void test_checkpoint_peak() {
    FakeSession s;
    Committed c(8);
    const auto p = seq(17, 100);
    for (const std::size_t n : {3, 6, 17}) run(s, c, std::vector<int>(p.begin(), p.begin() + n), {end_token});
    CHECK((c.checkpoints() == std::set<std::size_t>{3, 5, 6, 8, 16, 17}));
    CHECK(s.peak == max_checkpoints(17, 8) && s.peak == 6);
    CHECK((s.live == std::set<std::size_t>{3, 5, 6, 8, 16, 17}));
    bool threw = false;
    try { Committed bad(0); } catch (const std::invalid_argument&) { threw = true; }
    CHECK(threw);
    FakeSession z;
    z.tile = 0;
    Committed zc(8);
    threw = false;
    try { run(z, zc, seq(4, 1), {end_token}); } catch (const std::logic_error&) { threw = true; }
    CHECK(threw && z.finished && !z.finished_ok);
}

static void test_tiles_stop_at_checkpoints() {
    FakeSession s;
    s.tile = 5;
    ScriptSampler sampler{{end_token}};
    Committed c(8);
    std::vector<int> prompt(19, 7);
    std::ostringstream out;
    Request r;
    r.limit = 1;
    r.prompt = prompt;
    run_request(s, sampler, c, r, out, never);
    CHECK(s.reads == (std::vector<std::pair<std::size_t, int>>{{0, 5}, {5, 3}, {8, 5}, {13, 3}, {16, 2}, {18, 1}}));
    CHECK(s.checkpoints == (std::vector<std::size_t>{8, 16, 18, 19}));

    FakeSession live;
    live.tile = checkpoint_every;
    Committed full;
    r.prompt.assign(8195, 7);
    ScriptSampler once{{end_token}};
    run_request(live, once, full, r, out, never);
    CHECK(live.reads == (std::vector<std::pair<std::size_t, int>>{{0,8192}, {8192,2}, {8194,1}}));
    CHECK(full.plan(r.prompt).keep == 8194);
    r.prompt[8193] = 8;
    CHECK(full.plan(r.prompt).keep == 8192);
    ScriptSampler again{{end_token}};
    run_request(live, again, full, r, out, never);
    CHECK(live.reads == (std::vector<std::pair<std::size_t, int>>{{8192,2}, {8194,1}}));
}

static void test_serve_loop() {
    FakeSession s;
    std::istringstream in("NOPE\nGEN 4 1,4\nGEN 4 hold=0:35 1,4\nQUIT\nGEN 4 1,4\n");
    std::ostringstream out;
    serve(s, [](const Sampling&) { return ScriptSampler{{9, end_token}}; }, 32, "ab12", in, out);
    const auto l = lines_of(out.str());
    CHECK(l.size() >= 6);
    CHECK(l[0] == "INFO conversation_key=ab12" && l[1] == "READY 32 stop hold");
    CHECK(l[2] == "ERR unknown command NOPE");
    CHECK(l.back() == "ERR invalid hold");                     // and nothing after QUIT
    int dones = 0;
    for (const auto& x : l) dones += x.rfind("DONE ", 0) == 0;
    CHECK(dones == 1);
    CHECK(!s.loads && !s.saves);
}

static void test_parking() {
    const std::string key(64, 'b');
    auto pipe = [&](FakeSession& s, const std::string& commands) {
        std::istringstream in(commands);
        std::ostringstream out;
        serve(s, [](const Sampling&) { return ScriptSampler{{9, 10, 11, 12, end_token}}; },
              32, key, in, out, 4, key + ".nck");
        return lines_of(out.str()).back();
    };
    const std::string gen = "GEN 6 1,3,5,7\n";
    FakeSession cold;
    CHECK(fields(pipe(cold, gen + "QUIT\n"), 5) == "eos 0 0 0");
    CHECK(cold.loads == 1 && cold.saves == 1 && cold.parked == std::vector<int>({1, 3, 5}));
    FakeSession warm;
    warm.parked = cold.parked;
    CHECK(fields(pipe(warm, gen + "QUIT\n"), 5) == "eos 0 0 3");
    CHECK(warm.reads == (std::vector<std::pair<std::size_t, int>>{{3, 1}}));
    CHECK(warm.live.count(3) && warm.parked == cold.parked);
    FakeSession extension;
    extension.parked = cold.parked;
    CHECK(fields(pipe(extension, "GEN 6 1,3,5,7,90,91\n" + gen + "QUIT\n"), 5) == "eos 0 0 3");
    CHECK(extension.loads == 1 && extension.saves == 1 && extension.parked == cold.parked);
    for (const auto& ids : {std::vector<int>{1, 99}, std::vector<int>{1, 3, 5, 7}, cold.parked}) {
        FakeSession bad;
        bad.parked = ids;
        bad.corrupt = ids == cold.parked;
        CHECK(fields(pipe(bad, gen + "QUIT\n"), 5) == "eos 0 0 0");
        CHECK(bad.invalidations == 1 && bad.reads.front().first == 0 && bad.parked == cold.parked);
    }
    FakeSession eof, fault, stop;
    pipe(eof, gen);
    fault.fail_prefill = 0;
    CHECK(pipe(fault, gen + "QUIT\n").starts_with("ERR "));
    stop.stop_after = 0;
    CHECK(fields(pipe(stop, gen + "QUIT\n"), 5) == "stop 0 0 0");
    CHECK(!eof.saves && !fault.saves && !stop.saves);
}

// An input the test writes while serve() runs (blocking reads, like a pipe).
class LiveInput : public std::streambuf {
public:
    void push(const std::string& text) { std::lock_guard<std::mutex> l(mu_); data_.insert(data_.end(), text.begin(), text.end()); cv_.notify_all(); }
    void close() { std::lock_guard<std::mutex> l(mu_); closed_ = true; cv_.notify_all(); }
    bool drained() { std::lock_guard<std::mutex> l(mu_); return data_.empty(); }
protected:
    int_type underflow() override {
        std::unique_lock<std::mutex> l(mu_);
        cv_.wait(l, [&] { return !data_.empty() || closed_; });
        if (data_.empty()) return traits_type::eof();
        ch_ = data_.front();
        data_.pop_front();
        setg(&ch_, &ch_, &ch_ + 1);
        return traits_type::to_int_type(ch_);
    }
private:
    std::mutex mu_;
    std::condition_variable cv_;
    std::deque<char> data_;
    bool closed_ = false;
    char ch_ = 0;
};

class SyncOut : public std::stringbuf {          // the test reads what serve() wrote so far
public:
    std::string text() { std::lock_guard<std::recursive_mutex> l(mu_); return str(); }
protected:
    // recursive: stringbuf's xsputn calls overflow when it grows
    std::streamsize xsputn(const char* s, std::streamsize n) override { std::lock_guard<std::recursive_mutex> l(mu_); return std::stringbuf::xsputn(s, n); }
    int_type overflow(int_type c) override { std::lock_guard<std::recursive_mutex> l(mu_); return std::stringbuf::overflow(c); }
private:
    std::recursive_mutex mu_;
};

// STOP while a request generates ends it at once; a STOP after its DONE does not reach the next request.
static void test_live_stop() {
    LiveInput input;
    std::istream in(&input);
    SyncOut sink;
    std::ostream out(&sink);
    FakeSession s;
    std::mutex mu;
    std::condition_variable cv;
    int advanced = 0;
    s.on_advance = [&] {
        std::unique_lock<std::mutex> l(mu);
        ++advanced;
        cv.notify_all();
        if (advanced == 2) {                                    // wait until the test sent STOP and the reader took it
            cv.wait(l, [&] { return advanced < 0; });
        }
    };
    std::thread server([&] {
        serve(s, [](const Sampling&) { return ScriptSampler{std::vector<int>(30, 9)}; }, 64, "k", in, out);
    });
    input.push("GEN 20 1,4\n");
    {
        std::unique_lock<std::mutex> l(mu);
        cv.wait(l, [&] { return advanced == 2; });
    }
    input.push("STOP\n");
    for (int i = 0; i < 200 && !input.drained(); ++i) std::this_thread::sleep_for(std::chrono::milliseconds(5));
    std::this_thread::sleep_for(std::chrono::milliseconds(50));   // the reader sets the flag right after it takes the line
    {
        std::lock_guard<std::mutex> l(mu);
        advanced = -100;
        cv.notify_all();
    }
    for (int i = 0; i < 400 && sink.text().find("DONE") == std::string::npos; ++i) std::this_thread::sleep_for(std::chrono::milliseconds(5));
    input.push("STOP\nGEN 3 1,4\nQUIT\n");                      // a STOP with nothing running: ignored
    server.join();
    const auto l = lines_of(sink.text());
    std::vector<std::string> dones;
    for (const auto& x : l) if (x.rfind("DONE ", 0) == 0) dones.push_back(x);
    CHECK(dones.size() == 2);
    if (dones.size() == 2) {
        CHECK(fields(dones[0], 5).rfind("stop", 0) == 0);
        CHECK(fields(dones[0], 1).rfind("2 ", 0) == 0);         // the STOP came during the second advance: no third token
        CHECK(fields(dones[1], 5).rfind("length", 0) == 0);     // the later request ran to its limit
    }
}

int main() {
    test_parse();
    test_vision();
    test_reply_lines();
    test_hold();
    test_stop();
    test_reuse_plan();
    test_edited_chain();
    test_failure_then_retry();
    test_resend_and_mark_cap();
    test_checkpoint_peak();
    test_tiles_stop_at_checkpoints();
    test_serve_loop();
    test_parking();
    test_live_stop();
    std::printf("nano-serve-proto: %s\n", failures ? "FAILED" : "all passed");
    return failures ? 1 : 0;
}
