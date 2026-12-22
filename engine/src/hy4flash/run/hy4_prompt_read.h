// hy4_prompt_read.h - how much of a prompt stays usable when STOP (ESC in the client) or a failed SSD read ends its reading. Host rules without GPU types:
// tests/hy4flash/hy4_prompt_read_test.cpp runs them against a model of the rings.
//
// The prompt is read in passes: a chunk, or a layer span of several chunks. Between two passes the K/V, the sliding-window rings and the IndexPool rows hold
// exactly the tokens read so far, the same state as at the end of a prompt of that length. Inside a pass they do not: each layer is at another position, and
// the rows written last may already have taken the ring slots of the window the next request needs.
#pragma once
#include <cstdint>

namespace hy4 {

class PromptRead {
    int done_ = 0;
    bool in_pass_ = false, failed_ = false;

public:
    void begin_pass() { in_pass_ = true; }
    // The pass is finished and the card's stream is synchronized: the state holds tokens [0, done).
    void end_pass(int done) {
        done_ = done;
        in_pass_ = false;
    }
    void read_failed() { failed_ = true; }
    bool failed() const { return failed_; }

    // After STOP: the number of leading prompt tokens the next request may build on. 0 = read everything again: inside a pass, before the first one, after a
    // failed read (also one that was repeated with success), and with pictures, whose rows the token ids do not identify.
    int keep(bool reuse, bool pictures) const { return reuse && !pictures && !in_pass_ && !failed_ ? done_ : 0; }

    // May a failed pass over [at, at + tokens) be computed again in place? It needs the window before `at`, so the rows the failed pass wrote must not have
    // reached those ring slots. A chunk never does (the ring holds a window and a chunk); a span does, unless it starts the text.
    static bool can_repeat(int at, int tokens, int ring, int window) { return at == 0 || (int64_t)tokens + window <= ring; }
};

}  // namespace hy4
