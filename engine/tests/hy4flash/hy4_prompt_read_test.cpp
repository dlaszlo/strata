// Where a request may start on the state that earlier ones left: after STOP while a prompt was read (hy4_prompt_read.h), after rewinds, from a parked file
// (hy4_convcache_store.h) and from a window saved in RAM (hy4_window_copies.h). No GPU, no model: Card keeps for every K/V row which text it was computed from,
// with the engine's ring addressing, and counts each row that is read although it belongs to another text. Session::request follows hy4_serve.hip.h and asks
// the engine's own rules. After every request nothing wrong may have been read, and the state must hold what it says it holds.
#include <algorithm>
#include <cstdio>
#include <map>
#include <memory>
#include <new>
#include <random>
#include <vector>

#include "hy4_convcache_store.h"
#include "hy4_prompt_read.h"
#include "hy4_window_copies.h"

using namespace hy4;

static int failed;
#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "FAIL %d: %s\n", __LINE__, #x); ++failed; } } while (0)

// The memory of the saved windows is the only memory taken this way: how much of it there is, and what happens when there is none.
static size_t window_memory;
static int window_allocations_left = 1 << 30;
void* operator new[](size_t n, const std::nothrow_t&) noexcept {
    if (window_allocations_left-- <= 0) return nullptr;
    window_memory += n;
    return ::operator new[](n);
}

static int pinned_taken, pinned_given_back, pinned_refused, pinned_waits, callbacks_on_wait;  // the buffer of the windows inside a layer span
static SpanWindows::Memory pinned(const SpanWindows::Callback& slot, int buffers = 1 << 30) {
    return {[buffers](size_t n) -> uint8_t* {
                if (buffers <= 0) return ++pinned_refused, nullptr;
                ++pinned_taken;
                return new uint8_t[n];
            },
            [&slot] { callbacks_on_wait += slot != nullptr, ++pinned_waits; },
            [](uint8_t* p) {
                CHECK(pinned_waits == ++pinned_given_back);  // not before the card has finished
                delete[] p;
            }};
}

using Text = std::vector<int32_t>;
static int W, CHUNK, RING, LIMIT, MAX_CTX;
static void sizes(int window, int chunk, int context) {  // hy4_graph.hip.h
    W = window;
    CHUNK = chunk;
    RING = ((W + CHUNK + 15) / 16) * 16;
    LIMIT = RING - W - 32;  // cc_rewind_limit
    MAX_CTX = context;
}
constexpr int LAYERS = 3, SPARSE = 2;  // two sliding-window layers and a sparse one
constexpr int DRAFTS = 7;

struct Row { int pos = -1; uint64_t text = 0; };
using Rings = std::vector<Row>[SPARSE];

struct Card {
    std::vector<Row> kv[LAYERS] = {std::vector<Row>(RING), std::vector<Row>(RING), std::vector<Row>(MAX_CTX + 16)};
    std::vector<Row> pool = std::vector<Row>(MAX_CTX / 4 + 8);  // the sparse layer's IndexPool: one row for every four positions, written when the four are there
    std::vector<uint64_t> text;  // [p]: names the first p + 1 tokens of the text that is read
    long wrong = 0;              // rows read that are not this text's

    void read(const Text& t, uint64_t picture = 0) {  // a picture is not in its token ids
        text.clear();
        uint64_t h = 1 + picture;
        for (int32_t v : t) text.push_back(h = (h ^ (uint32_t)v) * 1099511628211ull);
    }
    Row& at(int layer, int pos) { return layer == SPARSE ? kv[layer][(size_t)pos] : kv[layer][(size_t)(pos % RING)]; }
    bool holds(int pos, const Row& row) const { return row.pos == pos && row.text == text[(size_t)pos]; }

    // One layer takes the tokens [p0, p0 + n): their rows are written first, then the first and the last of them look back.
    void layer(int l, int p0, int n) {
        for (int p = p0; p < p0 + n; ++p) at(l, p) = {p, text[(size_t)p]};
        for (int q : {p0, p0 + n - 1})
            for (int p = l == SPARSE ? 0 : std::max(0, q - W + 1); p <= q; ++p) wrong += !holds(p, at(l, p));
        if (l != SPARSE) return;
        for (int g = p0 / 4; g < (p0 + n) / 4; ++g) pool[(size_t)g] = {g, text[(size_t)g * 4 + 3]};
        wrong += lost_groups(p0 + n - 1);
    }
    long lost_groups(int end) const {  // of the groups that lie whole before `end`
        long lost = 0;
        for (int g = 0; g < end / 4; ++g) lost += pool[(size_t)g].pos != g || pool[(size_t)g].text != text[(size_t)g * 4 + 3];
        return lost;
    }
};

enum class End { finished, stopped, error };
struct Event {
    int stop_after = 0;     // STOP arrives while this pass runs (1 = the first): seen after it, or inside it when it is a span
    int stop_step = -1;     // where a span sees it: before this step (layer * chunks + chunk), -1 = when the first layer is done
    int fail_pass = 0;      // a cold expert read of this pass fails
    bool fail_again = false;
    int generate = 0;       // tokens generated after the prompt
};

static CcHeader geometry() {
    CcHeader h{};
    h.n_layers = LAYERS;
    h.ring = RING;
    h.window = W;
    h.swa_mask = (1u << SPARSE) - 1;
    h.row_bytes = (int)mla_cache_bytes(1, true);
    return h;
}

struct Session {
    Card card;
    Text tok;
    int fwd = 0, ring_low = 0, start = 0, passes = 0;
    int ck_pos = -1, ck_low = 0;  // the copy of the rings at the end of the last prompt
    Rings ck;
    bool reuse = true;
    int span = 0;  // HY4_LAYER_SPAN
    CcStore* disk = nullptr;
    bool stopped_prefill = false;
    bool rewound = false, from_disk = false;
    bool disk_breaks = false;  // the next read of a parked file fails halfway
    SpanWindows::Callback span_window;  // the Runner's
    WindowCopies windows;               // STRATA_HY4_WINDOW_COPIES
    SpanWindows span_windows;
    std::map<int, Text> saved;  // the tokens that were read when a window was saved, by position
    bool from_window = false;

    void save_windows(int copies, uint64_t ram = 1u << 30, int pinned_buffers = 1) {
        windows.init({{0, 1}, RING, W, sizeof(Row)}, copies, ram);
        if (windows.on() && span >= 2)
            span_windows.open(span_window, span, windows.copy_bytes(), pinned(span_window, pinned_buffers), [this](int l, int k, int end) { window_to_host(end, span_windows.chunk(k), l); });
    }

    // A managed session takes the card over and its state is not loaded, or only partly.
    void take_over() {
        fwd = 0;
        ck_pos = -1;
        windows.cut(0);
        overwrite(500);
    }

    End request(const Text& ids, Event ev = {}, bool pictures = false) {
        const End end = run(ids, ev, pictures);
        CHECK(card.wrong == 0);
        CHECK(fwd <= (int)tok.size() && (fwd > 0 || end != End::finished || pictures || !reuse));
        check_rows();
        return end;
    }

    bool save() {
        return fwd > 0 && disk->park(tok, fwd, ck_pos, {ring_low, ck_low}, [&](int fd, const CcHeader& h) {
            const CcLayout layout{h};
            std::vector<uint8_t> out(layout.file_bytes() - layout.rings_offset());
            uint8_t* to = out.data();
            auto put = [&](const std::vector<Row>& rows, int n) {
                for (int i = 0; i < n; ++i, to += h.row_bytes) std::memcpy(to, &rows[(size_t)i], sizeof(Row));
            };
            for (int l = 0; l < SPARSE; ++l) put(card.kv[l], RING);
            if (h.nring == 2)
                for (int l = 0; l < SPARSE; ++l) put(ck[l], RING);
            put(card.kv[SPARSE], h.ntok);
            to += layout.ivg_bytes(h.ntok);
            for (int g = 0; g < h.ntok / 4; ++g, to += CcLayout::POOL_B) std::memcpy(to, &card.pool[(size_t)g], sizeof(Row));
            return cc_disk::wr(fd, out.data(), out.size());
        });
    }

private:
    void window_to_host(int pos, uint8_t* host, int only_layer = -1) {
        windows.each_piece(pos, [&](int l, int slot, int rows, size_t offset) {
            if (only_layer < 0 || l == only_layer) std::memcpy(host + offset, &card.kv[l][(size_t)slot], (size_t)rows * sizeof(Row));
        });
    }

    End run(const Text& ids, Event ev, bool pictures) {
        const int T0 = (int)ids.size();
        start = 0;
        passes = 0;
        bool from_ck = false;
        if (!pictures && reuse && fwd > 0) {
            const int n = cc_common(tok.data(), fwd, ids);
            start = stopped_prefill ? cc_stopped_start(n, fwd, T0, CHUNK, W, ring_low)
                                    : std::max(0, cc_live_start(n, fwd, T0, RING, W, ring_low));
            if (!stopped_prefill && !rewound && !from_disk) CHECK(start == std::max(0, cc_live_start(n, fwd, T0, RING, W, 0)));  // without a rewind the end alone tells it
            if (ck_pos <= fwd && start != fwd) {
                const int s = cc_start_for(n, ck_pos, T0, RING, W, ck_low);
                if (s > start) {
                    start = s;
                    from_ck = true;
                }
            }
        }
        const int window = pictures ? 0 : windows.find(ids);
        from_window = window > start;
        if (from_window) {
            start = window;
            from_ck = false;
        }
        stopped_prefill = false;
        rewound |= start < fwd || from_window;
        if (disk && !pictures) {
            const CcPick pick = disk->best(ids);
            if (pick.start > start) {
                std::string err;
                const CcRestore result = disk->restore(pick, ids, err, [&](int fd, const CcHeader& h) { return load(fd, h, pick); });
                CHECK(result == (disk_breaks ? CcRestore::partial : CcRestore::restored));
                from_window = from_ck = false;
                windows.cut(0);
                ck_pos = -1;
                start = disk_breaks ? 0 : pick.start;
                ring_low = pick.low;
                from_disk = !disk_breaks;
                disk_breaks = false;
            }
        }
        if (from_ck) {
            for (int l = 0; l < SPARSE; ++l) card.kv[l] = ck[l];
            ring_low = ck_low;
        }
        if (from_window) {
            const uint8_t* host = windows.rows(start);
            windows.each_piece(start, [&](int l, int slot, int rows, size_t offset) { std::memcpy(&card.kv[l][(size_t)slot], host + offset, (size_t)rows * sizeof(Row)); });
            ring_low = std::max(0, start - W);
        }
        windows.cut(start);
        if (start == 0) {
            ring_low = 0;
            rewound = from_disk = false;
        }
        if (start == 0 || start < ck_pos) ck_pos = -1;
        tok = ids;
        static uint64_t last_picture = 0;
        const uint64_t picture = pictures ? ++last_picture : 0;
        card.read(tok, picture);
        fwd = 0;
        PromptRead reading;
        int tries = 0;
        auto save_window = [&](int pos, const uint8_t* span_window) {
            windows.save(tok, pos, ring_low, [&](uint8_t* host) {
                if (span_window) std::memcpy(host, span_window, windows.copy_bytes());
                else window_to_host(pos, host);
                saved[pos] = Text(tok.begin(), tok.begin() + pos);
            });
        };
        for (int done = start; done < T0;) {
            const int chunks = span >= 2 && !pictures && (T0 - done) / CHUNK >= 2 ? std::min((T0 - done) / CHUNK, span) : 1;
            const int step = chunks > 1 ? chunks * CHUNK : std::min(CHUNK, T0 - done);
            const bool stop = ev.stop_after == passes + 1;
            const bool fail = ev.fail_pass == passes + 1 && tries < (ev.fail_again ? 2 : 1);
            reading.begin_pass();
            const int stop_step = ev.stop_step < 0 ? chunks : ev.stop_step;
            for (int l = 0; l < LAYERS; ++l) {  // a span takes all its chunks through one layer at a time
                for (int k = 0; k < chunks; ++k) {
                    if (chunks > 1 && stop && l * chunks + k == stop_step) return stopped(reading, pictures);
                    card.layer(l, done + k * CHUNK, chunks > 1 ? CHUNK : step);
                    if (chunks > 1 && l < SPARSE && span_window) span_window(l, k, done + (k + 1) * CHUNK);
                }
                if (fail && l == 1) break;
            }
            if (fail) {
                ++tries;
                if (!reading.failed() && (chunks == 1 || PromptRead::can_repeat(done, step, RING, W))) {
                    reading.read_failed();
                    continue;
                }
                fwd = 0;  // drop_conversation
                windows.cut(0);
                return End::error;
            }
            done += step;
            ++passes;
            fwd = done;
            reading.end_pass(done);
            for (int k = 0; k + 1 < chunks; ++k) {
                const int at = done - step + (k + 1) * CHUNK;
                ring_low = cc_ring_low(ring_low, at, RING, W);
                if (!pictures && !reading.failed() && span_windows.on()) save_window(at, span_windows.chunk(k));
            }
            const int prefill_low = std::max(ring_low, done - RING);
            ring_low = cc_ring_low(ring_low, done, RING, W);
            if (!pictures && !reading.failed()) save_window(done, nullptr);
            if (done == T0 && !pictures) {
                for (int l = 0; l < SPARSE; ++l) ck[l] = card.kv[l];
                ck_pos = T0;
                ck_low = ring_low;
            }
            if (done < T0 && stop) {
                ring_low = prefill_low;
                return stopped(reading, pictures);
            }
        }
        if (reading.failed()) windows.cut(0);
        for (int i = 0; i < ev.generate; ++i) tok.push_back(200000 + i);
        card.read(tok, picture);
        if (ev.generate) {
            for (int l = 0; l < LAYERS; ++l) {
                for (int i = 0; i < ev.generate; i += DRAFTS + 1) card.layer(l, fwd + i, std::min(DRAFTS + 1, ev.generate - i));
                for (int p = fwd + ev.generate; p < fwd + ev.generate + DRAFTS; ++p) card.at(l, p) = {p, 0};  // drafts that were not accepted
            }
            fwd += ev.generate;
            card.pool[(size_t)fwd / 4] = {fwd / 4, 0};  // and the group they filled up
        }
        if (!reuse || pictures) fwd = 0;
        ring_low = cc_ring_low(ring_low, fwd, RING, W);
        if (fwd > 0 && !reading.failed()) save_window(fwd, nullptr);
        return End::finished;
    }

    End stopped(const PromptRead& reading, bool pictures) {
        if (reading.failed()) windows.cut(0);
        fwd = reading.keep(reuse, pictures);
        stopped_prefill = fwd > 0;
        tok.resize((size_t)fwd);
        return End::stopped;
    }

    void overwrite(int rows) {
        for (int l = 0; l < LAYERS; ++l)
            for (int p = 0; p < rows; ++p) card.at(l, p) = {p, 2};
        for (int g = 0; g < rows / 4; ++g) card.pool[(size_t)g] = {g, 2};
    }

    CcRestore load(int fd, const CcHeader& h, const CcPick& pick) {
        if (disk_breaks) {
            overwrite(300);
            return CcRestore::partial;
        }
        const CcLayout layout{h};
        std::vector<uint8_t> in(layout.file_bytes());
        if (!cc_disk::rd(fd, 0, in.data(), in.size())) return CcRestore::partial;
        auto get = [&](std::vector<Row>& rows, uint64_t from, int n) {
            for (int i = 0; i < n; ++i) std::memcpy(&rows[(size_t)i], in.data() + from + (uint64_t)i * h.row_bytes, sizeof(Row));
        };
        for (int l = 0; l < SPARSE; ++l) get(card.kv[l], layout.rings_offset() + pick.set * layout.ring_set_bytes() + l * layout.ring_bytes(), RING);
        get(card.kv[SPARSE], layout.sparse_offset(), pick.start);
        const uint64_t pool = layout.sparse_offset() + layout.kv_bytes(h.ntok) + layout.ivg_bytes(h.ntok);
        for (int g = 0; g < pick.start / 4; ++g) std::memcpy(&card.pool[(size_t)g], in.data() + pool + (uint64_t)g * CcLayout::POOL_B, sizeof(Row));
        return CcRestore::restored;
    }

    void check_rows() {  // what fwd, ring_low, the copy and the saved windows claim
        long lost = card.lost_groups(fwd);
        for (int p = 0; p < fwd; ++p) lost += !card.holds(p, card.at(SPARSE, p));
        for (int l = 0; l < SPARSE; ++l) {
            for (int p = ring_low; p < fwd; ++p) lost += !card.holds(p, card.at(l, p));
            for (int p = ck_low; p < std::min(ck_pos, fwd); ++p) lost += !card.holds(p, ck[l][(size_t)(p % RING)]);
        }
        CHECK(lost == 0);
        CHECK(windows.count() <= windows.limit());
        int copies = 0;
        for (auto it = saved.begin(); it != saved.end();) {
            const int pos = it->first;
            if (!windows.rows(pos)) {
                it = saved.erase(it);
                continue;
            }
            card.read(it->second);
            Text next = it->second;
            next.push_back(-1);
            CHECK(windows.find(next) == pos);
            lost = card.lost_groups(pos);
            for (int p = 0; p < pos; ++p) lost += !card.holds(p, card.at(SPARSE, p));
            int first = std::max(0, pos - W);
            windows.each_piece(pos, [&](int, int slot, int rows, size_t offset) {
                for (int i = 0; i < rows; ++i, ++first) {
                    if (first == pos) first = std::max(0, pos - W);  // the next layer
                    Row row;
                    std::memcpy(&row, windows.rows(pos) + offset + (size_t)i * sizeof(Row), sizeof(Row));
                    lost += !card.holds(first, row) || first % RING != slot + i;
                }
            });
            CHECK(lost == 0);
            ++copies;
            ++it;
        }
        CHECK(copies == windows.count());
    }
};

static Text text(int n, unsigned seed) {
    std::mt19937 rng(seed);
    Text t((size_t)n);
    for (auto& v : t) v = (int32_t)(rng() % 50000);
    return t;
}
static Text branch(const Text& t, int common, int n) {  // the first `common` tokens of t, then others
    static int32_t other = 1000000;
    Text u(t.begin(), t.begin() + common);
    while ((int)u.size() < n) u.push_back(++other);
    return u;
}

static void rules() {
    PromptRead r;
    CHECK(r.keep(true, false) == 0);  // before the first pass
    r.begin_pass();
    CHECK(r.keep(true, false) == 0);  // inside it
    r.end_pass(2048);
    CHECK(r.keep(true, false) == 2048);
    CHECK(r.keep(true, true) == 0);   // pictures
    CHECK(r.keep(false, false) == 0);  // --session-reuse 0
    r.begin_pass();
    CHECK(r.keep(true, false) == 0);  // not even the first chunk: the second may have taken its rows
    r.read_failed();
    r.begin_pass();
    r.end_pass(4096);
    CHECK(r.failed() && r.keep(true, false) == 0);  // read at the second try

    // the engine's sizes: a chunk may always be repeated, a span only at the start of the text
    for (int chunk : {256, 512, 2048, 4096}) {
        const int ring = ((512 + chunk + 15) / 16) * 16;
        CHECK(PromptRead::can_repeat(10000, chunk, ring, 512));
        CHECK(!PromptRead::can_repeat(10000, 2 * chunk, ring, 512));
        CHECK(PromptRead::can_repeat(0, 2 * chunk, ring, 512));
    }
    CHECK(!PromptRead::can_repeat(10000, 1 << 20, 2560, 512));
}

static void stopped_between_chunks() {
    const Text a = text(10 * CHUNK + 17, 1);
    // 924 shared tokens after a STOP at 1024. Re-read the affected block.
    CHECK(cc_stopped_start(924, 1024, 1436, 512, 512, 0) == 512);
    CHECK(cc_stopped_start(924, 1024, 1436, 512, 512, 1) == 0);
    CHECK(cc_stopped_start(512, 1024, 512, 512, 512, 0) == 0);
    CHECK(cc_stopped_start(1024, 1024, 1024, 512, 512, 0) == 512);
    CHECK(cc_stopped_start(1024, 1024, 1436, 512, 512, 32) == 1024);
    CHECK(cc_stopped_start(924, 1074, 1436, 512, 512, 50) == 562);
    CHECK(cc_stopped_start(924, 1074, 1436, 512, 512, 51) == 0);
    const int kept = 3 * CHUNK;
    struct { const char* what; Text next; int start; } cases[] = {
        {"the same prompt again", a, kept},
        {"the same prompt, longer", branch(a, (int)a.size(), (int)a.size() + 300), kept},
        {"another ending behind the kept part", branch(a, kept + 40, 9 * CHUNK), kept},
        {"another ending from its last token on", branch(a, kept - 1, 9 * CHUNK), kept - CHUNK},
        {"another ending as far back as the ring goes", branch(a, kept - LIMIT, 9 * CHUNK), kept - CHUNK},
        {"at the chunk boundary", branch(a, kept - CHUNK, 9 * CHUNK), kept - CHUNK},
        {"one token further back", branch(a, kept - CHUNK - 1, 9 * CHUNK), 0},
        {"another text", text(700, 2), 0},
        {"exactly the kept part", Text(a.begin(), a.begin() + kept), kept - CHUNK},
        {"less than the kept part", Text(a.begin(), a.begin() + kept - 10), kept - CHUNK},
    };
    for (const auto& c : cases) {
        Session s;
        CHECK(s.request(a, {.stop_after = 3}) == End::stopped);
        CHECK(s.fwd == kept && (int)s.tok.size() == kept && std::equal(s.tok.begin(), s.tok.end(), a.begin()));
        CHECK(s.request(c.next) == End::finished);
        if (s.start != c.start) std::fprintf(stderr, "%s: starts at %d instead of %d\n", c.what, s.start, c.start);
        CHECK(s.start == c.start);
        CHECK(s.fwd == (int)c.next.size());
    }
    // stopped again and again, each request goes on where the last one ended
    Session s;
    for (int i = 1; i <= 4; ++i) {
        CHECK(s.request(a, {.stop_after = 2}) == End::stopped);
        CHECK(s.fwd == 2 * i * CHUNK);
    }
    CHECK(s.request(a) == End::finished && s.start == 8 * CHUNK);
}

static void nothing_kept() {
    const Text a = text(10 * CHUNK + 17, 3);
    auto next_starts_at_zero = [&](Session& s) {
        CHECK(s.fwd == 0);
        CHECK(s.request(a) == End::finished);
        CHECK(s.start == 0);
    };
    {  // pictures
        Session s;
        CHECK(s.request(a, {.stop_after = 3}, true) == End::stopped);
        next_starts_at_zero(s);
    }
    {  // no reuse
        Session s;
        s.reuse = false;
        CHECK(s.request(a, {.stop_after = 3}) == End::stopped);
        next_starts_at_zero(s);
    }
    {  // a failed read that was repeated with success, then STOP; without STOP the prompt counts as before
        Session s;
        CHECK(s.request(a, {.stop_after = 4, .fail_pass = 2}) == End::stopped);
        next_starts_at_zero(s);
        CHECK(s.request(branch(a, 0, 900), {.fail_pass = 2}) == End::finished && s.fwd == 900);
    }
    {  // a read that fails twice
        Session s;
        CHECK(s.request(a, {.fail_pass = 3, .fail_again = true}) == End::error);
        next_starts_at_zero(s);
    }
    for (int pass : {1, 2}) {  // inside a span: the first (before anything was finished) and a later one
        Session s;
        s.span = 4;
        CHECK(s.request(a, {.stop_after = pass}) == End::stopped);
        CHECK(s.passes == pass - 1);
        next_starts_at_zero(s);
    }
    {  // inside a span, on top of an older state
        Session s;
        CHECK(s.request(Text(a.begin(), a.begin() + 3 * CHUNK)) == End::finished);
        s.span = 2;
        CHECK(s.request(a, {.stop_after = 1}) == End::stopped);
        CHECK(s.start == 3 * CHUNK);
        next_starts_at_zero(s);
    }
}

static void failed_span() {
    const Text a = text(10 * CHUNK, 4);
    Session s;
    s.span = 4;
    CHECK(s.request(a, {.fail_pass = 1}) == End::finished);  // at the start of the text it is read again
    Session t;
    t.span = 4;
    CHECK(t.request(a, {.fail_pass = 2}) == End::error && t.fwd == 0);  // later its window is gone
    CHECK(t.request(a) == End::finished && t.start == 0);
}

// Rows that a longer text took before a rewind left it: the end of the resident text alone does not show that they are gone.
static void rewinds(const std::string& dir) {
    const Text a = text(1000, 5);
    const Text b = branch(a, 910, 920), c = branch(b, 830, 830 + 5 * CHUNK);
    CHECK(920 - 830 <= LIMIT && 1000 - 830 > LIMIT);
    {  // two in a row
        Session s;
        s.request(a);
        s.request(b);
        CHECK(s.start == 910);
        s.request(c);
        CHECK(s.start == 0);
    }
    for (int stop : {1, 2}) {  // and STOP in the second, or between them
        Session s;
        s.request(a);
        s.request(b);
        CHECK(s.request(c, {.stop_after = stop}) == End::stopped && s.start == 0 && s.fwd == stop * CHUNK);
        s.request(c);
        CHECK(s.start == stop * CHUNK);
        Session t;
        t.request(a);
        t.request(b);
        CHECK(t.request(branch(b, 920, 920 + 5 * CHUNK), {.stop_after = stop}) == End::stopped && t.fwd == 920 + stop * CHUNK && t.ck_pos == 920);
        t.request(c);
        CHECK(t.start == 0);
    }
    {  // small steps back stay possible as long as the rows are there: 1000 - LIMIT is the last start
        Session s;
        s.request(a);
        Text t = a;
        for (int at : {980, 960, 940, 1000 - LIMIT}) {
            s.request(t = branch(t, at, at + 3));
            CHECK(s.start == at);
        }
        s.request(t = branch(t, 1000 - LIMIT - 1, 960));
        CHECK(s.start == 0);
        s.request(t = branch(t, 960 - LIMIT, 1500));  // read from the beginning: the rings are whole again
        CHECK(s.start == 960 - LIMIT);
    }
    {  // a long enough text after the rewind brings the rings back too
        Session s;
        s.request(a);
        s.request(branch(a, 910, 910 + RING));
        s.request(branch(s.tok, 910 + RING - LIMIT, 2000));
        CHECK(s.start == 910 + RING - LIMIT);
    }
    {  // a parked file says what its rings had lost
        CcStore disk;
        CHECK(disk.init(dir + "/rewinds", 1u << 30, geometry(), MAX_CTX));
        Session s;
        s.request(a);
        s.request(b, {.generate = 5});
        s.disk = &disk;
        CHECK(s.save());
        CcStore again;
        CHECK(again.init(dir + "/rewinds", 1u << 30, geometry(), MAX_CTX) && again.parked() == 1);
        Session t;
        t.disk = &again;
        t.request(branch(s.tok, 925, 1100));
        CHECK(t.start == 925);
        Session u;
        u.disk = &again;
        u.request(branch(b, 1000 - LIMIT, 1100));
        CHECK(u.start == 1000 - LIMIT);
        Session v;
        v.disk = &again;
        v.request(c);
        CHECK(v.start == 0);
        t.request(branch(t.tok, 1000 - LIMIT - 1, 1100));  // and the session that went on from it knows it as well
        CHECK(t.start == 0);
    }
}

static WindowCopies rule_only(int copies) {  // one byte per row: which copies are kept does not depend on their size
    WindowCopies w;
    w.init({{0}, RING, W, 1}, copies, 1u << 30);
    return w;
}
static void save(WindowCopies& w, const Text& t, int pos) {
    w.save(t, pos, std::max(0, pos - W), [](uint8_t*) {});
}
static std::vector<int> positions(const WindowCopies& w, int end) {
    std::vector<int> all;
    for (int p = 1; p <= end; ++p)
        if (w.rows(p)) all.push_back(p);
    CHECK((int)all.size() == w.count());
    return all;
}

static void window_memory_limit() {
    std::vector<int> layers(30);
    for (int i = 0; i < 30; ++i) layers[(size_t)i] = i;
    CHECK((WindowCopies::Shape{layers, 2560, 512, mla_cache_bytes(1, true)}.copy_bytes() == 10076160));   // x 64 = 644,874,240 bytes
    CHECK((WindowCopies::Shape{layers, 2560, 512, mla_cache_bytes(1, false)}.copy_bytes() == 17694720));  // x 64 = 1,132,462,080 bytes

    const WindowCopies::Shape shape{{0, 1}, RING, W, sizeof(Row)};
    const size_t bytes = shape.copy_bytes();
    auto taken = [&](int copies, uint64_t ram, int allocations = 1 << 30) {
        window_memory = 0;
        window_allocations_left = allocations;
        WindowCopies w;
        w.init(shape, copies, ram);
        window_allocations_left = 1 << 30;
        CHECK(window_memory == (size_t)w.limit() * bytes && w.on() == (w.limit() > 0));
        const Text t = text(401, 6);
        for (int pos = 1; pos <= 400; ++pos) save(w, t, pos);
        CHECK(window_memory == (size_t)w.limit() * bytes);  // nothing more is taken later
        CHECK(w.count() == w.limit() && w.find(t) == (w.on() ? 400 : 0));
        return w.limit();
    };
    CHECK(taken(0, 1u << 30) == 0);   // off
    CHECK(taken(-3, 1u << 30) == 0);
    CHECK(taken(5, 1u << 30) == 5);
    CHECK(taken(1000, 1u << 30) == WindowCopies::MAX_COPIES);
    CHECK(taken(8, 3 * bytes + 1) == 3);  // RAM to spare for three
    CHECK(taken(8, bytes - 1) == 0);
    CHECK(taken(8, 1u << 30, 2) == 2);    // the system gives two
    CHECK(taken(8, 1u << 30, 0) == 0);
}

static void window_thinning() {
    const Text t = text(5000, 7);
    auto kept = [&](int limit, std::vector<int> at) {
        WindowCopies w = rule_only(limit);
        for (int pos : at) save(w, t, pos);
        return positions(w, 5000);
    };
    using P = std::vector<int>;
    CHECK((kept(1, {100, 200, 300}) == P{300}));  // only the last one: there is no room for the first
    CHECK((kept(2, {100, 200}) == P{100, 200}));
    CHECK((kept(2, {100, 200, 300, 400}) == P{100, 400}));
    CHECK((kept(3, {100, 200, 300, 1000}) == P{100, 300, 1000}));  // the smallest gap: without 200
    CHECK((kept(3, {100, 900, 1000, 1100}) == P{100, 900, 1100}));
    CHECK((kept(4, {100, 200, 300, 400, 500}) == P{100, 300, 400, 500}));  // equal gaps: the oldest one between the ends
    for (int limit : {1, 2, 3, 5}) {
        // rewinds drop the later copies: the first and the last of those that are there stay, whatever comes after
        std::mt19937 rng((unsigned)limit);
        WindowCopies w = rule_only(limit);
        int first = 0, pos = 0;
        for (int i = 0; i < 4000; ++i) {
            if (rng() % 5 == 0 || pos > 4900) {
                pos = (int)(rng() % (unsigned)(pos + 1));
                w.cut(pos);
                CHECK(positions(w, 5000).empty() || positions(w, 5000).back() <= pos);
                if (w.count() == 0) first = 0;
            }
            pos += 1 + (int)(rng() % 90);
            save(w, t, pos);
            if (first == 0 || limit == 1) first = pos;
            const P now = positions(w, 5000);
            CHECK(now.front() == first && now.back() == pos && (int)now.size() <= limit);
        }
    }
}

// A window that is saved is found for exactly the requests that begin with its tokens, and leaves one token to read.
static void window_find() {
    const Text t = text(1000, 8);
    WindowCopies w = rule_only(8);
    CHECK(w.find(t) == 0);
    for (int pos : {200, 400, 600}) save(w, t, pos);
    CHECK(w.find(t) == 600);
    CHECK(w.find(Text(t.begin(), t.begin() + 600)) == 400);
    CHECK(w.find(Text(t.begin(), t.begin() + 601)) == 600);
    CHECK(w.find(branch(t, 599, 900)) == 400);
    CHECK(w.find(branch(t, 199, 900)) == 0 && w.find(branch(t, 0, 900)) == 0 && w.find({}) == 0);
    w.save(t, 800, 800 - W + 1, [](uint8_t*) { CHECK(!"the rings do not hold this window"); });
    CHECK(w.count() == 3);
    save(w, t, 600);  // nothing was read since
    CHECK(w.count() == 3);
    w.cut(400);
    CHECK(w.find(t) == 400);
    w.cut(399);
    CHECK(w.find(t) == 200);
    w.cut(0);
    CHECK(w.find(t) == 0 && w.count() == 0);
}

// Every way out gives the pinned buffer back once, after the Runner's callback is gone.
static void span_windows_owner() {
    static_assert(!std::is_copy_constructible_v<SpanWindows> && !std::is_copy_assignable_v<SpanWindows> && !std::is_move_constructible_v<SpanWindows>);
    const int before = pinned_taken - pinned_given_back;
    struct Stop {};
    SpanWindows::Callback slot;  // the Runner outlives the owner
    int calls = 0;
    auto serve = [&](int way) {  // hy4_serve_main
        SpanWindows w;
        if (way == 0) return 0;  // never opened: the switch or the spans are off
        const bool opened = w.open(slot, 4, 100, pinned(slot, way == 1 ? 0 : 1), [&](int, int k, int) { w.chunk(k)[99] = (uint8_t)++calls; });
        CHECK(opened == (way != 1) && w.on() == opened && (slot != nullptr) == opened);
        for (int request = 0; request < 3; ++request) {
            if (!opened) break;
            slot(0, 3, 0);
            if (way == 2 && request == 1) continue;  // ERR, STOP
            if (way == 3 && request == 1) return 1;  // an error that ends the engine
            if (way == 4 && request == 1) throw Stop{};
        }
        if (way == 5) CHECK(!w.open(slot, 4, 100, pinned(slot, 0), [](int, int, int) {}) && slot == nullptr);  // opened again, without memory
        if (way == 6) CHECK(w.open(slot, 8, 100, pinned(slot), [](int, int, int) {}) && slot != nullptr);
        return 0;
    };
    for (int way = 0; way <= 6; ++way) {
        try {
            serve(way);
        } catch (const Stop&) {
            CHECK(way == 4);
        }
        CHECK(slot == nullptr);
        CHECK(pinned_taken - pinned_given_back == before);
    }
    CHECK(calls == 13 && callbacks_on_wait == 0);  // the callback goes before the wait
}

// An edit far behind the reach of the rings, and everything after which a saved window must not be used any more.
static void window_sessions(const std::string& dir) {
    const Text a = text(10 * CHUNK + 17, 9);
    const int edit_position = 4 * CHUNK + 50, window_start = 4 * CHUNK;  // where the edit is, and the window before it
    const Text edit = branch(a, edit_position, 9 * CHUNK);
    auto session = [](int copies = 32, int span = 0) {
        auto s = std::make_unique<Session>();
        s->span = span;
        s->save_windows(copies);
        return s;
    };
    {  // off: nothing taken, nothing saved, read from the beginning
        window_memory = 0;
        auto s = session(0);
        s->request(a);
        CHECK(window_memory == 0 && s->windows.count() == 0);
        s->request(edit);
        CHECK(s->start == 0);
    }
    for (int span : {0, 4}) {  // chunk by chunk, and with layer spans: the chunk ends inside them count too
        auto s = session(32, span);
        s->request(a, {.generate = 9});
        CHECK(s->windows.count() == 12);  // ten chunks, the prompt, the reply
        s->request(edit);
        CHECK(s->start == window_start && s->from_window && s->ring_low <= s->fwd - W);
        s->request(branch(edit, 3 * CHUNK - 1, 6 * CHUNK));  // further back again
        CHECK(s->start == 2 * CHUNK && s->from_window);
        s->request(edit);  // that text is gone by now: only what it has in common with the last one counts
        CHECK(s->start == 2 * CHUNK && s->from_window);
        s->request(branch(s->tok, CHUNK - 1, 700));  // before the first window
        CHECK(s->start == 0);
        s->request(edit);
        CHECK(s->start == 0);
    }
    {  // the end of a reply counts too: a long tool result behind it is replaced by a short one
        auto s = session();
        s->request(a, {.generate = 3 * CHUNK});
        const Text reply = s->tok;
        const int end = (int)reply.size();
        s->request(branch(reply, end, end + 4 * CHUNK));
        CHECK(s->start == end && !s->from_window);
        s->request(branch(reply, end, end + 50));
        CHECK(s->start == end && s->from_window);
    }
    {  // rewinds in a row: a restored window reaches back no further than itself
        auto s = session();
        s->request(a);
        s->request(branch(a, edit_position, edit_position + 3));
        CHECK(s->start == window_start);
        s->request(branch(a, window_start - 1, window_start + 20));
        CHECK(s->start == 3 * CHUNK && s->from_window);
        for (int at : {3 * CHUNK - 1, 2 * CHUNK + 1, 2 * CHUNK - 1, CHUNK, CHUNK - 1}) {
            s->request(branch(a, at, at + 5));
            CHECK(s->start == at / CHUNK * CHUNK);
        }
    }
    {  // another text
        auto s = session();
        s->request(a);
        s->request(text(900, 10));
        CHECK(s->start == 0);
        s->request(edit);
        CHECK(s->start == 0);
    }
    for (bool again : {false, true}) {  // a failed read, repeated with success or not: nothing of this conversation is used
        auto s = session();
        s->request(a);
        const End end = s->request(edit, {.stop_after = again ? 0 : 3, .fail_pass = 2, .fail_again = again});
        CHECK(end == (again ? End::error : End::stopped) && s->windows.count() == 0 && s->fwd == 0);
        s->request(edit);
        CHECK(s->start == 0);
    }
    {  // pictures: neither saved nor used, and nothing older is left
        auto s = session();
        s->request(a);
        s->request(a, {}, true);
        CHECK(s->start == 0 && s->windows.count() == 0);
        s->request(edit);
        CHECK(s->start == 0);
        s->request(edit, {.stop_after = 3}, true);
        s->request(edit);
        CHECK(s->start == 0);
    }
    {  // another session's state takes the card over
        auto s = session();
        s->request(a);
        s->take_over();
        s->request(edit);
        CHECK(s->start == 0);
    }
    for (int stop : {1, 2, 3}) {  // STOP between two chunks
        auto s = session();
        s->request(a);
        CHECK(s->request(edit, {.stop_after = stop}) == End::stopped && s->start == window_start);
        s->request(branch(edit, window_start + 1, 8 * CHUNK));
        CHECK(s->start == window_start);
        s->request(branch(a, 2 * CHUNK + 1, 6 * CHUNK));
        CHECK(s->start == 2 * CHUNK && s->from_window);
    }
    for (int step = 0; step < 3 * 4; ++step) {  // STOP inside a span, in every layer: the live state is gone, the windows before the span are not
        auto s = session(32, 4);
        CHECK(s->request(a, {.stop_after = 2, .stop_step = step}) == End::stopped);
        CHECK(s->fwd == 0 && s->windows.count() == 4);
        s->request(a);
        CHECK(s->start == 4 * CHUNK && s->from_window);
        CHECK(s->request(branch(a, 2 * CHUNK + 5, 9 * CHUNK), {.stop_after = 1, .stop_step = step}) == End::stopped && s->start == 2 * CHUNK);
        s->request(edit);
        CHECK(s->start == 2 * CHUNK && s->from_window);
    }
    {  // no pinned buffer: windows at the ends of the spans only
        Session s;
        s.span = 4;
        s.save_windows(32, 1u << 30, 0);
        CHECK(!s.span_window && !s.span_windows.on());
        s.request(a);
        CHECK(s.windows.count() == 4);  // 4 and 8 chunks, 10 chunks, the prompt
        s.request(branch(a, 9 * CHUNK, 9 * CHUNK + 40));
        CHECK(s.start == 8 * CHUNK);
        s.request(branch(a, 4 * CHUNK + 3, 900));
        CHECK(s.start == 4 * CHUNK);
    }
    {  // memory for few, for one, for none: requests go on, only from further back
        for (int copies : {3, 1, 0}) {
            Session s;
            s.save_windows(8, copies * WindowCopies::Shape{{0, 1}, RING, W, sizeof(Row)}.copy_bytes());
            CHECK(s.windows.limit() == copies);
            CHECK(s.request(a) == End::finished && s.request(edit) == End::finished);
            CHECK(s.start <= window_start && s.start % CHUNK == 0 && s.from_window == (copies == 3));
        }
    }
    for (bool breaks : {false, true}) {  // a parked state is loaded, whole or in part
        CcStore disk;
        CHECK(disk.init(dir + "/windows" + (breaks ? "1" : "0"), 1u << 30, geometry(), MAX_CTX));
        auto s = session();
        s->disk = &disk;
        s->request(a);
        CHECK(s->save());
        const Text parked = s->tok;
        s->request(text(5 * CHUNK, 11));
        CHECK(s->windows.count() == 5);
        s->disk_breaks = breaks;
        s->request(branch(parked, (int)parked.size() - 3, (int)parked.size() + 40));
        CHECK(s->start == (breaks ? 0 : (int)parked.size() - 3) && s->windows.count() == (breaks ? 11 : 1));
        s->disk = nullptr;
        s->request(branch(text(5 * CHUNK, 11), 3 * CHUNK + 1, 5 * CHUNK));
        CHECK(s->start == 0);
    }
}

// The sizes of the daily profile. What counts is how much of the common beginning is read again, not how much new text follows it.
static void far_edits() {
    sizes(512, 2048, 262144);
    const Text a = text(20000, 12);
    const int common = 15000;
    const Text edit = branch(a, common, common + 700);
    struct { const char* what; int copies, span, turn; int again; } cases[] = {
        {"no saved windows", 0, 0, 20000, 15000},
        {"64 saved windows, read at once", 64, 0, 20000, 664},
        {"64 saved windows, read at once in layer spans of 8", 64, 8, 20000, 664},
        {"64 saved windows, grown in turns of 700 tokens", 64, 0, 700, 300},
        {"4 saved windows, read at once", 4, 0, 20000, 4760},
    };
    for (const auto& c : cases) {
        Session s;
        s.span = c.span;
        s.save_windows(c.copies);
        for (int end = std::min(c.turn, 20000); ; end = std::min(end + c.turn, 20000)) {
            s.request(Text(a.begin(), a.begin() + end));
            if (end == 20000) break;
        }
        s.request(edit);
        std::printf("edit 5,000 tokens back in 20,000 (%s): starts at %d, %d of the 15,000 common tokens read again\n", c.what, s.start, common - s.start);
        CHECK(common - s.start == c.again);
    }
    // the longest context, read at once: how far the last window before an edit is at most
    for (int copies : {64, 32, 16}) {
        const int context = 262144;
        const Text t(context + 1, 1);
        WindowCopies w = rule_only(copies);
        for (int pos = CHUNK; pos <= context; pos += CHUNK) save(w, t, pos);
        const std::vector<int> all = positions(w, context);
        CHECK((int)all.size() == copies && all.front() == CHUNK && all.back() == context);
        int gap = 0;
        for (size_t i = 1; i < all.size(); ++i) gap = std::max(gap, all[i] - all[i - 1]);
        std::printf("%d saved windows for 262,144 tokens: at most %d tokens apart\n", copies, gap);
        CHECK(gap <= 2 * context / (copies - 2));
    }
    sizes(64, 128, 8192);
}

// As random_sessions, with edits anywhere in any of the last texts, few and many windows, spans, STOP in every layer, take-overs and broken files.
static void random_windows(const std::string& dir) {
    std::mt19937 rng(20261222);
    long used = 0, after_stop = 0, in_a_row = 0, thinned = 0, stopped = 0, loaded = 0, broken = 0, taken_over = 0, tokens = 0;
    for (int n = 0; n < 1220; ++n) {
        const bool with_disk = n >= 1200;
        CcStore disk;
        if (with_disk) CHECK(disk.init(dir + "/random-windows" + std::to_string(n), 1u << 30, geometry(), MAX_CTX));
        Session s;
        s.span = rng() % 2 ? 2 + (int)(rng() % 4) : 0;
        s.disk = with_disk ? &disk : nullptr;
        const int limits[] = {1, 2, 3, 5, 8, 64};
        s.save_windows(limits[rng() % 6], 1u << 30, rng() % 8 != 0);
        std::vector<Text> past{text(200 + (int)(rng() % 1500), rng())};
        s.request(past[0], {.generate = (int)(rng() % 40)});
        for (int i = 0; i < 14; ++i) {
            if (s.fwd > 0) past.push_back(s.tok);
            const Text& base = past[rng() % 3 ? past.size() - 1 : rng() % past.size()];
            const int size = (int)base.size();
            const int common = rng() % 4 == 0 ? size : (int)(rng() % (unsigned)(size + 1));
            const int more = 1 + (int)(rng() % (rng() % 2 ? 30 : 6 * CHUNK));
            const Event ev{.stop_after = rng() % 3 == 0 ? 1 + (int)(rng() % 4) : 0, .stop_step = (int)(rng() % 14) - 1, .fail_pass = rng() % 12 ? 0 : 1 + (int)(rng() % 3),
                           .fail_again = rng() % 2 == 0, .generate = rng() % 2 ? (int)(rng() % 200) : 0};
            const Text next = branch(base, common, std::min(std::max(common, 1) + more, MAX_CTX - 300));
            const bool lost_live = s.fwd == 0, was_window = s.from_window;
            if (rng() % 24 == 0) {
                s.take_over();
                ++taken_over;
            }
            s.disk_breaks = with_disk && rng() % 3 == 0;
            const bool breaks = s.disk_breaks;
            const End end = s.request(next, ev, rng() % 20 == 0);
            broken += breaks && !s.disk_breaks;
            s.disk_breaks = false;
            loaded += s.from_disk;
            used += s.from_window;
            after_stop += s.from_window && lost_live;
            in_a_row += s.from_window && was_window;
            thinned += s.windows.count() == s.windows.limit();
            stopped += end == End::stopped;
            tokens += s.from_window ? s.start : 0;
            if (end != End::finished) past.push_back(next);
            if (with_disk && rng() % 3 == 0) s.save();
        }
    }
    CHECK(pinned_taken == pinned_given_back && callbacks_on_wait == 0);
    std::printf("random sessions with saved windows: %ld requests went on from one (%ld with no live state, %ld twice in a row; %ld tokens not read again), %ld at the limit, "
                "%ld stopped, %ld on a parked state, %ld broken files, %ld take-overs\n",
                used, after_stop, in_a_row, tokens, thinned, stopped, loaded, broken, taken_over);
    CHECK(used > 3000 && after_stop > 100 && in_a_row > 500 && thinned > 1000 && stopped > 1000 && loaded > 20 && broken > 5 && taken_over > 200);
}

static void random_sessions(const std::string& dir) {
    std::mt19937 rng(20261221);
    long kept = 0, resumed = 0, rewinds = 0, refused = 0, parked = 0, loaded = 0;
    for (int n = 0; n < 1520; ++n) {
        const bool with_disk = n >= 1500;  // every save waits for the disk
        CcStore disk;
        if (with_disk) CHECK(disk.init(dir + "/random" + std::to_string(n), 1u << 30, geometry(), MAX_CTX));
        auto s = std::make_unique<Session>();
        s->span = rng() % 3 == 0 ? 2 + (int)(rng() % 3) : 0;
        s->disk = with_disk ? &disk : nullptr;
        s->request(text(200 + (int)(rng() % 900), rng()), {.generate = (int)(rng() % 40)});
        Text saved;
        for (int i = 0; i < 12; ++i) {
            const Text base = with_disk && !saved.empty() && rng() % 3 == 0 ? saved : s->tok;  // back to the parked conversation now and then
            const int back = rng() % 3 == 0 ? 0 : (int)(rng() % (rng() % 2 ? 40 : LIMIT + 20));
            const int common = std::max(0, (int)base.size() - back);
            const int more = 1 + (int)(rng() % (rng() % 2 ? 30 : 5 * CHUNK));
            const Event ev{.stop_after = rng() % 2 ? 1 + (int)(rng() % 4) : 0, .fail_pass = rng() % 8 ? 0 : 1 + (int)(rng() % 3), .fail_again = rng() % 2 == 0,
                           .generate = rng() % 2 ? (int)(rng() % 40) : 0};
            const int end = s->fwd;
            const int low = s->ring_low;
            const End how = s->request(branch(base, common, std::min(common + more, MAX_CTX - 100)), ev, rng() % 16 == 0);
            kept += how == End::stopped && s->fwd > 0;
            resumed += s->start > 0;
            rewinds += s->start > 0 && s->start < end;
            refused += s->start == 0 && end > 0 && end - common <= LIMIT && common > 0 && !cc_window_held(common, W, low);
            loaded += s->from_disk;
            if (with_disk && rng() % 3 == 0 && s->save()) {
                saved = s->tok;
                ++parked;
                if (rng() % 2) {  // a restart: only the file is left
                    s = std::make_unique<Session>();
                    s->disk = &disk;
                }
            }
        }
    }
    std::printf("random sessions: %ld requests went on (%ld after a rewind), %ld stopped with chunks kept, %ld refused for lost rows, %ld parks, %ld requests on a parked state\n",
                resumed, rewinds, kept, refused, parked, loaded);
    CHECK(kept > 1000 && resumed > 5000 && rewinds > 1000 && refused > 100 && parked > 20 && loaded > 20);
}

int main() {
    sizes(64, 128, 8192);  // a small window
    const auto dir = std::filesystem::current_path() / ("hy4-prompt-read-test-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    rules();
    stopped_between_chunks();
    nothing_kept();
    failed_span();
    rewinds(dir.string());
    random_sessions(dir.string());
    window_memory_limit();
    window_find();
    window_thinning();
    span_windows_owner();
    window_sessions(dir.string());
    far_edits();
    random_windows(dir.string());
    std::filesystem::remove_all(dir);
    if (failed) return 1;
    std::puts("hy4_prompt_read_test: ok");
    return 0;
}
