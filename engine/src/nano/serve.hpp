// The engine side of Nano's server pipe (plan step 10): the line protocol, the hold rule, and the interface the forward pass will
// implement for reuse and rewind of conversations. Host-only; no CUDA, no model.
//
// Protocol (the same pipe as Comet's engine/src/comet/serve.hpp; the server side is terminal/serve/nano_kind.py, the test stand-in
// terminal/tools/nano_fake_engine.py, which must keep writing what run_request below writes):
//
//   start   strata-nano --serve --model M.gguf --ctx N --conversation-key HEX [options]
//   engine  INFO ... conversation_key=HEX ...      the key it was given, echoed (the server checks it)
//           READY <ctx> stop hold
//   server  GEN <max_new> [temperature=T] [top_p=P] [min_p=M] [top_k=K] [seed=S] [hold=N:ID] [vision=HEX] <id,id,...>
//   engine  PP <read> <total> <ms>
//           T <id>                                  one per generated token; the last may be the end token 2
//           DONE <generated> <prompt> <prompt_ms> <decode_ms> <finish> <accepted> <offered> <reused>
//           ERR <message>                           instead of DONE; the engine stays ready
//   server  STOP                                    ends the running request before its next token (finish "stop")
//           QUIT
//
// --image-rows adds images=1 to INFO and permits vision=HEX, a private file path in hexadecimal bytes. One 3072-wide little-endian F32 row
// per -1 in prompt order. All other IDs (including row breaks) use ordinary text embeddings. The server owns the file.
//
// finish: eos (token 2), length, hold, stop, nonfinite. Padding (11) is never an end. `reused` counts the prompt tokens taken
// from the committed state instead of being read.
//
// Hold (the server's reasoning budget): hold=N:ID ends the request after N generated tokens unless token ID came first. Nano's
// reply opens its reasoning with [THINK] (34); a reply whose first token is not [THINK] has no reasoning to cap, so the hold is
// off for it (the server counts reasoning tokens only, and a hold inside the answer would cut it).
//
// Reuse and rewind (plan item 22, built with the whole forward pass): the engine keeps the committed state of the last
// conversation: the tokens of the prompt and of every generated token but the last (the last is the next request's first input,
// as with Comet), the attention history of those positions, and the recurrent checkpoints that were really taken on that token
// branch: at every multiple of `every` (8,192) the reading or the generation passed, and at the end of a prompt and the position
// before it (for the last two prompts only; older ones are freed). Position 0 (the empty state) is always available. One
// checkpoint is 30.19 MiB (checkpoint_bytes); max_checkpoint_bytes() is what the memory accounting must hold for them. A new prompt that extends the committed tokens keeps everything. One that shares a
// shorter prefix keeps the attention history up to the nearest real checkpoint at or below the shared prefix (rows past it are
// cut, not recomputed), restores the recurrent state from that checkpoint, and reads the rest again; checkpoints past it are
// dropped, because the branch they belong to is gone. A request that fails (an exception in the forward pass, non-finite logits)
// leaves no committed state: the next one reads from position 0. A STOP keeps what was committed before it. With --park,
// the launcher's conversation key names one text checkpoint. Only the first request can restore it, after checking its
// tokens. Image requests use in-memory checkpoints and compare the actual row bytes, never the temporary filename.
//
// STOP is read while a request runs: serve() reads the input on its own thread, and run_request checks the flag before every
// prompt tile and every generated token.
#pragma once

#include "vision.hpp"

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <bit>
#include <cerrno>
#include <condition_variable>
#include <deque>
#include <functional>
#include <iterator>
#include <mutex>
#include <thread>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace strata::nano::serve {

constexpr int vocabulary = 262144;
constexpr int end_token = 2;          // </s>
constexpr int think_token = 34;       // [THINK]
constexpr int checkpoint_every = 8192;

struct RequestStopped : std::runtime_error {
    RequestStopped() : std::runtime_error("request stopped") {}
};

struct Sampling {
    double temperature = 0;
    int top_k = 0;
    double top_p = 1;
    double min_p = 0;
    std::uint64_t seed = 0;
};

struct Request {
    int limit = 0;
    int hold_after = 0, hold_end = -1;
    Sampling sampling;
    std::vector<int> prompt;
    vision::Input images;
};

template<class Number>
Number parse_number(std::string_view text, std::string_view name) {
    Number value{};
    const auto [end, error] = std::from_chars(text.data(), text.data() + text.size(), value);
    if (error != std::errc{} || end != text.data() + text.size()) throw std::invalid_argument("invalid " + std::string(name));
    return value;
}

inline void set_sampling(Sampling& s, std::string_view key, std::string_view value) {
    if (key == "seed") {
        s.seed = (!value.empty() && value.front() == '-') ? (parse_number<std::int64_t>(value, key), 0)
                                                           : parse_number<std::uint64_t>(value, key);
        return;
    }
    if (key == "top_k") { s.top_k = parse_number<int>(value, key); return; }
    if (key != "temperature" && key != "top_p" && key != "min_p")
        throw std::invalid_argument("unsupported sampling option " + std::string(key));
    const double x = parse_number<double>(value, key);
    if (!std::isfinite(x) || (key == "top_p" && (x <= 0 || x > 1)) || (key == "min_p" && (x < 0 || x > 1)))
        throw std::invalid_argument("invalid " + std::string(key));
    (key == "temperature" ? s.temperature : key == "top_p" ? s.top_p : s.min_p) = x;
}

using VisionGuard = std::function<void(std::size_t)>;

inline vision::Input read_vision(std::string_view hex, const std::vector<int>& prompt, const VisionGuard& guard = {}) {
    static_assert(std::endian::native == std::endian::little);
    const auto count = std::count(prompt.begin(), prompt.end(), vision::placeholder);
    if (!count || count > 8192) throw std::invalid_argument("vision requires 1..8192 image rows");
    if (hex.empty() || hex.size() % 2) throw std::invalid_argument("invalid vision path");
    std::string path;
    for (std::size_t i = 0; i < hex.size(); i += 2) {
        unsigned byte;
        const char* p = hex.data() + i;
        const auto [end, error] = std::from_chars(p, p + 2, byte, 16);
        if (error != std::errc{} || end != p + 2 || !byte) throw std::invalid_argument("invalid vision path");
        path.push_back(char(byte));
    }
    struct File {
        int fd;
        ~File() { if (fd >= 0) ::close(fd); }
    } file{::open(path.c_str(), O_RDONLY | O_CLOEXEC | O_NOFOLLOW | O_NONBLOCK)};
    struct stat st{};
    const auto bytes = std::size_t(count) * sizeof(vision::Row);
    if (file.fd < 0 || ::fstat(file.fd, &st) || !S_ISREG(st.st_mode) || st.st_uid != ::geteuid() ||
        st.st_nlink != 1 || (st.st_mode & 0077) || st.st_size != off_t(bytes))
        throw std::invalid_argument("expected a private vision file of exactly one row per placeholder");
    if (guard) guard(bytes + prompt.size() * sizeof(int));
    std::vector<vision::Row> rows(static_cast<std::size_t>(count));
    auto* dst = reinterpret_cast<char*>(rows.data());
    for (std::size_t done = 0; done < bytes;) {
        const auto n = ::read(file.fd, dst + done, bytes - done);
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) throw std::invalid_argument("cannot read vision rows");
        done += std::size_t(n);
    }
    return std::make_shared<const vision::Rows>(prompt, std::move(rows));
}

inline Request parse_request(std::istream& fields, int capacity, bool supports_hold, bool image_rows = false, const VisionGuard& guard = {}) {
    Request r;
    std::string word;
    if (!(fields >> word)) throw std::invalid_argument("GEN needs a token limit and a prompt");
    r.limit = parse_number<int>(word, "token limit");
    if (r.limit < 0) throw std::invalid_argument("token limit must be nonnegative");
    bool prompt_seen = false;
    std::string vision_path;
    while (fields >> word) {
        if (prompt_seen) throw std::invalid_argument("unexpected argument after prompt");
        const std::string_view w(word);
        const auto eq = w.find('=');
        if (eq != std::string_view::npos) {
            if (w.substr(0, eq) == "vision") {
                if (!image_rows) throw std::invalid_argument("image rows disabled");
                if (!vision_path.empty() || eq + 1 == w.size()) throw std::invalid_argument("invalid vision argument");
                vision_path = w.substr(eq + 1);
                continue;
            }
            if (w.substr(0, eq) == "hold") {
                const auto v = w.substr(eq + 1);
                const auto colon = v.find(':');
                if (!supports_hold || r.hold_after || colon == std::string_view::npos) throw std::invalid_argument("invalid hold");
                r.hold_after = parse_number<int>(v.substr(0, colon), "hold count");
                r.hold_end = parse_number<int>(v.substr(colon + 1), "hold end");
                if (r.hold_after <= 0 || r.hold_end < 0 || r.hold_end >= vocabulary) throw std::invalid_argument("invalid hold");
                continue;
            }
            set_sampling(r.sampling, w.substr(0, eq), w.substr(eq + 1));
            continue;
        }
        auto ids = w;
        while (true) {
            const auto comma = ids.find(',');
            const int t = parse_number<int>(ids.substr(0, comma), "prompt token");
            if ((t < 0 && (t != vision::placeholder || vision_path.empty())) || t >= vocabulary)
                throw std::invalid_argument("prompt token outside vocabulary");
            if (r.prompt.size() == static_cast<std::size_t>(capacity)) throw std::invalid_argument("prompt exceeds context capacity");
            r.prompt.push_back(t);
            if (comma == std::string_view::npos) break;
            ids.remove_prefix(comma + 1);
        }
        prompt_seen = true;
    }
    if (r.prompt.empty()) throw std::invalid_argument("GEN needs a nonempty prompt");
    if (r.limit > capacity - static_cast<int>(r.prompt.size()))
        throw std::invalid_argument("prompt and token limit exceed context capacity");
    if (!vision_path.empty()) r.images = read_vision(vision_path, r.prompt, guard);
    return r;
}

// What a new prompt can take from the committed state.
struct ReusePlan {
    std::size_t keep = 0;        // positions taken from the committed state (DONE's `reused`)
    bool rewind = false;         // true: the recurrent state is restored from the real checkpoint at `keep` (0: the empty state),
                                 // and the history rows past it are cut
};

// One full recurrent checkpoint: 32 recurrent blocks x (24 heads x 64 x 128 state + 3 x 16,896 convolution rows) x 4 bytes.
constexpr std::size_t checkpoint_bytes = std::size_t{32} * (24 * 64 * 128 + 3 * 16896) * 4;   // 31,653,888 (30.19 MiB)
// Checkpoints kept at prompt ends: the end and the position before it, of the last two prompts. Older ones are dropped.
constexpr std::size_t prompt_marks_kept = 4;

// The most checkpoints the engine holds at once for a context of `capacity` positions, and their bytes: the engine's memory
// accounting (plan 2.4) must count these, they are not in the 2 GiB of heap, server and tokenizer.
constexpr std::size_t max_checkpoints(std::size_t capacity, std::size_t every = checkpoint_every) {
    return capacity / every + prompt_marks_kept;
}
constexpr std::size_t max_checkpoint_bytes(std::size_t capacity, std::size_t every = checkpoint_every) {
    return max_checkpoints(capacity, every) * checkpoint_bytes;
}

// The committed tokens and the recurrent checkpoints that really exist on them. run_request keeps it in step with the session:
// start() when the plan is applied, mark() for every checkpoint the session takes, commit() after a request that ended well,
// invalidate() after one that did not. The positions start() and make_room() return are checkpoints the session must free.
class Committed {
public:
    explicit Committed(int every = checkpoint_every) : every_(static_cast<std::size_t>(every)) {
        if (every <= 0) throw std::invalid_argument("the checkpoint interval must be positive");
    }

    ReusePlan plan(const std::vector<int>& prompt, const vision::Input& images = {}) const {
        std::size_t n = 0;
        while (n < tokens_.size() && n < prompt.size() && tokens_[n] == prompt[n]) {
            if (tokens_[n] == vision::placeholder) {
                const auto* old = images_ ? images_->at(n) : nullptr;
                const auto* row = images ? images->at(n) : nullptr;
                if (!old || !row || std::memcmp(old, row, sizeof(*row))) break;
            }
            ++n;
        }
        n = std::min(n, prompt.empty() ? 0 : prompt.size() - 1);   // the last prompt token is always read: it gives the logits
        if (n == tokens_.size()) return {n, false};                // the live state at the end of the committed tokens
        std::size_t best = 0;
        for (const auto m : marks_) if (m <= n) best = std::max(best, m);
        return {best, true};
    }

    // The plan is applied: a rewind drops the tokens and the checkpoints past the kept position.
    std::vector<std::size_t> start(const ReusePlan& plan) {
        std::vector<std::size_t> dropped;
        if (!plan.rewind) return dropped;
        tokens_.resize(plan.keep);
        for (auto it = marks_.upper_bound(plan.keep); it != marks_.end(); it = marks_.erase(it)) dropped.push_back(*it);
        extra_.erase(std::remove_if(extra_.begin(), extra_.end(), [&](std::size_t m) { return m > plan.keep; }), extra_.end());
        return dropped;
    }

    // Whether a checkpoint at `position` is new (not 0, not taken yet).
    bool wants(std::size_t position) const { return position != 0 && marks_.count(position) == 0; }

    // Before a checkpoint at `position` is taken: the old prompt marks it replaces, freed first, so the session never holds more
    // than max_checkpoints() at once (not even for a moment).
    std::vector<std::size_t> make_room(std::size_t position) {
        std::vector<std::size_t> dropped;
        if (!wants(position) || position % every_ == 0) return dropped;
        while (extra_.size() >= prompt_marks_kept) {
            dropped.push_back(extra_.front());
            marks_.erase(extra_.front());
            extra_.pop_front();
        }
        return dropped;
    }

    // The checkpoint at `position` was taken.
    void mark(std::size_t position) {
        if (!wants(position)) return;
        marks_.insert(position);
        if (position % every_ != 0) extra_.push_back(position);
    }

    // After a request that ended well (eos, length, hold, stop): the tokens the state now stands for.
    void commit(std::vector<int> tokens, vision::Input images = {}) {
        tokens_ = std::move(tokens);
        images_ = std::move(images);
    }

    void invalidate() noexcept { tokens_.clear(); images_.reset(); marks_.clear(); extra_.clear(); }

    const std::vector<int>& tokens() const { return tokens_; }
    const std::set<std::size_t>& checkpoints() const { return marks_; }
    std::size_t every() const { return every_; }

private:
    std::size_t every_;
    std::vector<int> tokens_;
    vision::Input images_;
    std::set<std::size_t> marks_;
    std::deque<std::size_t> extra_;          // prompt marks, oldest first
};

// The forward pass the engine provides (step 6 onward). run_request below drives it; a fake in engine/tests/nano/serve_proto.cpp
// stands in for it until it exists.
//
//   std::size_t begin(const Request&, const ReusePlan&)     apply the plan: plan.rewind -> cut the history rows past plan.keep
//                                                           and restore the recurrent checkpoint at plan.keep (0: the empty
//                                                           state); returns plan.keep
//   int tile_size()                                         prompt rows read per call
//   const float* prefill(const int* ids, int n, bool last)  read n prompt rows; logits of the last row when `last`
//   void checkpoint_at(std::size_t position)                keep the recurrent state of `position` (the state is at it now)
//   void drop_checkpoint(std::size_t position)              free that checkpoint (a cut branch, or an old prompt mark)
//   const float* advance(int token, int left)               commit one generated token, logits of the next
//   void finish(bool ok)                                    end of the request; false: the state and every checkpoint are
//                                                           unusable (the next request starts from position 0)
//   drafts() (optional)                                     the request's drafting counts, `.accepted` and `.offered`, for
//                                                           DONE (a session without it reports 0 0)
// Any of them may throw: run_request then drops the committed state first, calls finish(false) (whose own failure is
// swallowed), and lets the error through (ERR).
//
// Sampler: int select(const float* logits) (-1 for non-finite logits).

using Clock = std::chrono::steady_clock;
inline long long elapsed_ms(Clock::time_point from) {
    return std::chrono::duration_cast<std::chrono::milliseconds>(Clock::now() - from).count();
}

// `stopped_by_client()`: true once a STOP for this request came. Return true for a completed, successful request.
template<class Session, class Sampler, class Stopped>
bool run_request(Session& session, Sampler& sampler, Committed& committed, const Request& request, std::ostream& out,
                 const Stopped& stopped_by_client, Clock::time_point t0 = Clock::now()) {
    const ReusePlan plan = committed.plan(request.prompt, request.images);
    std::vector<int> state;          // the tokens the session's state stands for, as the request goes on
    std::size_t reused = 0;
    std::vector<int> generated;
    const char* finish = "length";
    long long prompt_ms = 0;
    auto t1 = t0;
    const auto checkpoint = [&](std::size_t position) {
        if (!committed.wants(position)) return;
        for (const auto p : committed.make_room(position)) session.drop_checkpoint(p);   // free first, then take
        session.checkpoint_at(position);
        committed.mark(position);
    };
    try {
        reused = session.begin(request, plan);
        if (reused != plan.keep) throw std::logic_error("the session did not apply the reuse plan");
        for (const auto p : committed.start(plan)) session.drop_checkpoint(p);
        state.assign(request.prompt.begin(), request.prompt.begin() + static_cast<std::ptrdiff_t>(reused));
        const float* logits = nullptr;
        auto last_progress = t0;
        const std::size_t every = committed.every();
        const std::size_t size = request.prompt.size();
        bool stopped = false;
        for (std::size_t first = reused; first < size;) {
            if (stopped_by_client()) { stopped = true; break; }   // between tiles: no tile is half written
            const int tile = session.tile_size();
            if (tile <= 0) throw std::logic_error("the session's tile size must be positive");
            std::size_t n = std::min<std::size_t>(static_cast<std::size_t>(tile), size - first);
            // a tile never crosses a checkpoint position: the multiples of `every`, and the position before the prompt's end
            // (so the same prompt sent again reads one token, not everything since the last multiple)
            std::size_t stop_at = (first / every + 1) * every;
            if (size - 1 > first) stop_at = std::min(stop_at, size - 1);
            if (first + n > stop_at) n = stop_at - first;
            const bool last = first + n == size;
            const int* ids = request.prompt.data() + first;
            try {
                if constexpr (requires { session.prefill(ids, int(n), last, stopped_by_client); })
                    logits = session.prefill(ids, int(n), last, stopped_by_client);
                else
                    logits = session.prefill(ids, int(n), last);
            } catch (const RequestStopped&) {  // the session restored the last complete chunk
                stopped = true;
                break;
            }
            state.insert(state.end(), request.prompt.begin() + static_cast<std::ptrdiff_t>(first),
                         request.prompt.begin() + static_cast<std::ptrdiff_t>(first + n));
            first += n;
            if (first % every == 0 || first + 1 == size || last) checkpoint(first);
            const auto now = Clock::now();
            if (first == n + reused || last || now - last_progress >= std::chrono::seconds(1)) {
                out << "PP " << first << ' ' << size << ' ' << elapsed_ms(t0) << '\n' << std::flush;
                last_progress = now;
            }
        }
        prompt_ms = elapsed_ms(t0);
        t1 = Clock::now();
        if (stopped) finish = "stop";
        bool holding = request.hold_after > 0;
        while (!stopped && static_cast<int>(generated.size()) < request.limit) {
            if (stopped_by_client()) { finish = "stop"; break; }
            const int chosen = sampler.select(logits);
            if (chosen < 0) { finish = "nonfinite"; break; }
            generated.push_back(chosen);
            out << "T " << chosen << '\n' << std::flush;
            if (chosen == end_token) { finish = "eos"; break; }
            if (generated.size() == 1 && chosen != think_token) holding = false;
            if (chosen == request.hold_end) holding = false;
            if (static_cast<int>(generated.size()) == request.limit) break;
            if (holding && static_cast<int>(generated.size()) == request.hold_after) { finish = "hold"; break; }
            try {
                logits = session.advance(chosen, request.limit - static_cast<int>(generated.size()));
            } catch (const RequestStopped&) {               // a session that polls STOP itself: thrown before any change
                finish = "stop";
                break;
            }
            state.push_back(chosen);
            if (state.size() % every == 0) checkpoint(state.size());
        }
        const bool ok = std::string_view(finish) != "nonfinite";
        if (!ok) committed.invalidate();
        session.finish(ok);
        if (ok) committed.commit(std::move(state), request.images);
    } catch (...) {
        committed.invalidate();
        try { session.finish(false); } catch (...) {}       // cleanup never replaces the first error
        throw;
    }
    std::uint64_t accepted = 0, offered = 0;   // drafting (plan step 8): a session that drafts reports its counts
    if constexpr (requires { session.drafts().accepted; session.drafts().offered; }) {
        accepted = session.drafts().accepted;
        offered = session.drafts().offered;
    }
    out << "DONE " << generated.size() << ' ' << request.prompt.size() << ' ' << prompt_ms << ' ' << elapsed_ms(t1) << ' '
        << finish << ' ' << accepted << ' ' << offered << ' ' << reused << '\n' << std::flush;
    return std::string_view(finish) != "stop" && std::string_view(finish) != "nonfinite";
}

// Never load into a live conversation. Session::load checks the saved tokens against this exact prompt and leaves
// at least one row to read for logits. Recreate just this one real checkpoint for later in-process rewinds.
template<class Session>
void unpark(Session& session, Committed& committed, const std::string& file, const std::vector<int>& prompt) {
    if (prompt.size() <= 1) return;
    try {
        const auto n = session.load_park(file, prompt.data(), int(prompt.size() - 1));
        if (!n) return;
        if (std::size_t(n) >= prompt.size()) throw std::logic_error("invalid parked position");
        session.checkpoint_at(n);
        committed.mark(n);
        committed.commit(std::vector<int>(prompt.begin(), prompt.begin() + n));
        std::fprintf(stderr, "strata-nano: restored %d prompt tokens\n", n);
    } catch (const std::exception& e) {
        committed.invalidate();
        session.finish(false);   // even a partial device copy must reset before begin()
        std::fprintf(stderr, "strata-nano: skipping parked prompt: %s\n", e.what());
    }
}

// The pipe: INFO and READY, then one request at a time. The input is read on its own thread, so a STOP that comes while a request
// runs is seen at once. A STOP is for the latest GEN read before it (the server sends one request at a time and stops the one it
// sent); with no request unanswered it is ignored, so it can never end a later request.
template<class Session, class MakeSampler>
void serve(Session& session, MakeSampler make_sampler, int capacity, const std::string& conversation_key, std::istream& in,
           std::ostream& out, int every = checkpoint_every, const std::string& park = {}, bool image_rows = false) {
    if (capacity <= 0) throw std::invalid_argument("Nano context capacity must be positive");
    Committed committed(every);
    std::mutex mu;
    std::condition_variable cv;
    std::deque<std::string> lines;
    bool eof = false;
    long gens_read = 0, gens_done = 0;   // GEN lines read by the reader / answered by the loop (under mu)
    std::atomic<long> stop_for{0};        // the number of the GEN a STOP was sent for
    out << "INFO conversation_key=" << conversation_key << (image_rows ? " images=1" : "") << "\nREADY " << capacity << " stop hold\n" << std::flush;
    std::thread reader([&] {
        for (std::string line; std::getline(in, line);) {
            std::istringstream fields(line);
            std::string command;
            fields >> command;
            std::lock_guard<std::mutex> lock(mu);
            if (command == "STOP") {
                if (gens_read > gens_done) stop_for.store(gens_read);
                continue;
            }
            if (command.empty()) continue;
            if (command == "GEN") ++gens_read;
            lines.push_back(line);
            cv.notify_one();
            if (command == "QUIT") break;
        }
        std::lock_guard<std::mutex> lock(mu);
        eof = true;
        cv.notify_one();
    });
    long index = 0;
    bool try_load = !park.empty(), quit = false;
    std::size_t save_at = 0;
    for (;;) {
        std::string line;
        {
            std::unique_lock<std::mutex> lock(mu);
            cv.wait(lock, [&] { return !lines.empty() || eof; });
            if (lines.empty()) break;
            line = std::move(lines.front());
            lines.pop_front();
        }
        std::istringstream fields(line);
        std::string command;
        fields >> command;
        if (command == "QUIT") { quit = true; break; }
        const long mine = command == "GEN" ? ++index : 0;
        try {
            if (command != "GEN") throw std::invalid_argument("unknown command " + command);
            save_at = 0;
            const Request request = parse_request(fields, capacity, true, image_rows, [&](std::size_t bytes) {
                if constexpr (requires { session.check_vision_space(bytes); }) session.check_vision_space(bytes);
            });
            auto sampler = make_sampler(request.sampling);
            const auto stopped = [&] { return stop_for.load() == mine; };
            const auto t0 = Clock::now();  // count restore time in prompt_ms
            if (try_load) {
                try_load = false;
                if (!request.images && !stopped()) unpark(session, committed, park, request.prompt);
            }
            if (run_request(session, sampler, committed, request, out, stopped, t0) && !park.empty() && !request.images) {
                // A client can rewrite the generated suffix. Keep the last checkpoint strictly before the prompt
                // end so the same prompt can be sent again. An extension can start on an unmarked live position.
                const auto& marks = committed.checkpoints();
                auto end = marks.lower_bound(request.prompt.size());
                if (end != marks.begin()) save_at = *std::prev(end);
            }
        } catch (const std::exception& error) {
            std::string message(error.what());
            std::replace(message.begin(), message.end(), '\n', ' ');
            std::replace(message.begin(), message.end(), '\r', ' ');
            out << "ERR " << message << '\n' << std::flush;
        }
        if (mine) {
            std::lock_guard<std::mutex> lock(mu);
            gens_done = mine;
        }
    }
    // The loop ends only at QUIT or at the end of the input, and the reader stops at both: it is always joined.
    reader.join();
    if (quit && save_at) {
        try {
            session.save_park(park, committed.tokens(), save_at);
            std::fprintf(stderr, "strata-nano: parked %zu prompt tokens\n", save_at);
        } catch (const std::exception& e) {
            std::fprintf(stderr, "strata-nano: could not park prompt: %s\n", e.what());
        }
    }
}

} // namespace strata::nano::serve
