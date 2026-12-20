// Expert slots on both cards for the joined Nano token (plan R4 step 7; items 8, 11, 12, 13 and section 2): the
// placement of every routed expert (experts.hpp: one 16-bit home per expert), the card memory that holds residents,
// the recorded profile that fills it, promotion during the run and the history slots lent to experts.
//
// Exactness: every place computes an expert with the same block-sum arithmetic (step 5, T1 and T3), so the
// placement, its changes, promotion and lending never change a byte of the output; nano-join-t3 checks this on whole
// tokens. A placement change takes effect only at a token boundary (commit()), with the host table and both cards'
// tables changed together, and a slot's bytes are overwritten only while no home names it.
//
//   Slots      card 0 (the 4070): an arena of `slots0` full slots, then the slots lent from the attention history;
//              card 1 (the 4060): an arena of `slots1`. Half slots (up matrix only) in pools of `half0`, `half1`.
//              Kernels reach a slot through a table of addresses on its card, so a captured graph stays valid.
//   Profile    pick counts per (routed block, expert), recorded by the engine (save_profile) or converted from a
//              recording; the initial placement gives card 0 the most picked pairs, card 1 the next (plan 2.3 and
//              the M1b replay: hits on card 0 have no hand-off).
//   Promotion  after each token, pairs that missed and whose recency-frequency score (the reference cache's,
//              half-life 128 tokens) beats the coldest resident's replace it, at most promote0 / promote1 per
//              token and card. The victim goes home to the host at once (committed at the next boundary), the new
//              expert's upload runs on a copy stream in the idle window (pump), and its home is committed at the
//              first boundary after the upload finished. Stopped while the memory guard is below the 12 GiB line.
//   Lending    the attention history is allocated for the whole capacity; whole slots are cut from the end of
//              each of the 24 planes (K, V: 512 bytes a position, index keys: 256), lent while they start at least
//              `lend_margin` positions above the current one, and taken back (their resident evicted, a pending
//              upload awaited) before any row they cover can be written (reclaim).
#pragma once

#include "experts.hpp"
#include "join_dev.hpp"

#include <cmath>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace strata::nano::join {

// ------------------------------------------------------------------------------------------- host-only logic

// A recorded profile: how often each expert of each routed block was picked.
struct Profile {
    int blocks = 28;
    std::vector<uint64_t> counts;   // blocks x 512
    explicit Profile(int b = 28) : blocks(b), counts(size_t(b) * xp::kExperts, 0) {}
    static Profile load(const std::string& path, int blocks);
    void save(const std::string& path) const;
};

// The initial placement: pairs ranked by count (ties: lower block, then lower expert), the first n0 to card 0, the
// next n1 to card 1; pairs never picked are not placed. Returns (routed block, expert, card) in rank order.
struct Pick {
    int r, e, card;
};
std::vector<Pick> rank_profile(const Profile& p, int n0, int n1);

// One lendable slot: attention block `att`, plane 0 (K), 1 (V) or 2 (index keys), its first position and byte offset.
struct Loan {
    int att = 0, plane = 0;
    int first = 0;
    uint64_t offset = 0;
};
constexpr uint64_t kPlaneRowBytes[3] = {512, 512, 256};
// Whole slots cut from the end of every plane (planes of one attention block in the order K, V, index keys).
std::vector<Loan> plan_loans(int capacity, int att_blocks);

// The recency-frequency score, kept lazily per (block, expert): value at token t = s * 2^(-(t - t0) / 128).
class Crf {
public:
    explicit Crf(int blocks) : s_(size_t(blocks) * xp::kExperts, 0.0), t_(size_t(blocks) * xp::kExperts, 0) {}
    double value(size_t i, uint64_t t) const { return s_[i] == 0.0 ? 0.0 : s_[i] * std::exp2(-double(t - t_[i]) / 128.0); }
    void touch(size_t i, uint64_t t) { s_[i] = value(i, t) + 1.0; t_[i] = t; }
    void clear() { std::fill(s_.begin(), s_.end(), 0.0); std::fill(t_.begin(), t_.end(), 0); }

private:
    std::vector<double> s_;
    std::vector<uint64_t> t_;
};

// --------------------------------------------------------------------------------------------- the pools

struct PoolOptions {
    int device0 = 0;
    int slots0 = 0;                 // full slots in card 0's arena
    int half0 = 0;                  // half slots on card 0 (control schedule only)
    int device1 = -1;               // CUDA device of card 1 (the 4060); -1: none
    int slots1 = 0, half1 = 0;
    int promote0 = 0, promote1 = 0; // promotions per token and card (0: off)
    bool lend = false;              // lend the history tail (card 0)
    int lend_margin = 4096;         // a loan starts at least this many positions above the current one
    std::string profile;            // initial placement (empty: every expert on the host)
    int staging = 4;                // pinned upload buffers (one expert each)
    bool plain = false;             // derived from Session arithmetic, full slots only
};

class Pools {
public:
    // host bytes of an expert (up then down, row-major, 3,342,336 bytes) if the host holds them, else nullptr
    using Bytes = std::function<const uint8_t*(int r, int e)>;
    // reads an expert from the model file into dst (3,342,336 bytes)
    using Read = std::function<void(int r, int e, uint8_t* dst)>;

    Pools(int routed, const PoolOptions& o, Bytes bytes, Read read);
    ~Pools();
    Pools(const Pools&) = delete;
    Pools& operator=(const Pools&) = delete;

    const PoolOptions& options() const;
    bool card1() const;                       // card 1 has slots
    bool any() const;                         // some slot exists on some card
    // Lent slots on card 0: base[att * 3 + plane] is the plane's device address. Call once, before initial().
    void add_loans(const std::vector<Loan>& loans, const std::vector<uint8_t*>& base);
    // Fills the slots from the profile (synchronous uploads); lent slots valid at position `pos` are filled too.
    void initial(const Profile& p, int pos);

    // The token boundary before a step at position p: loans that cover row p or below are taken back, loans that
    // start at p + lend_margin or above are lent, finished uploads get their homes, and both cards' home tables are
    // copied (stream0: card 0's stream for the next work, nullptr the legacy stream) if anything changed.
    void commit(int p, void* stream0);
    // Takes back every loan that covers a row below `upto` (a prompt or verify window writing ahead); returns how many.
    int reclaim(int upto);
    void unreserve();                         // after a rewind: reclaim()'s watermark goes (loans may come back)
    // lowest first position of a valid loan of (att, plane), or `capacity` if none
    int lent_floor(int att, int plane, int capacity) const;

    // The picks of one routed block of the token being evaluated (counts, scores, the token's misses).
    void observe(int r, const int32_t* picks, int n);
    // After the last routed block of a token: the promotions of this token (victims go home now, uploads queued).
    void select();
    // Stages queued uploads while `more()` says so (the idle window); returns true when the queue is empty.
    bool pump(const std::function<bool()>& more);
    bool idle() const;                        // nothing queued
    void drain();                             // stages everything and waits for the copies (control path, tests)

    // the placement (host table; valid between commits)
    const xp::Placement& placement() const;
    // Test hook (T3): replaces the whole placement by `pl` (its residents uploaded synchronously from the file);
    // promotion state is kept. Slots must be inside the pools.
    void set_placement(const xp::Placement& pl);

    // Copy a committed full slot into a pinned host staging buffer between token steps.
    bool stage_resident(int r, int e, uint8_t* dst);
    // Optional prompt split. The caller waits for card 1 before reading the
    // returned pinned rows, including on an aborted tile.
    static constexpr int kPromptRows = 1024;
    void enable_prompt1();
    const float* prompt1(int r, int rows, const int32_t* picks, const uint8_t* codes0, uint16_t* homes);
    // device side
    dev::ExpertBank bank(int card) const;
    const uint16_t* homes(int card, int r) const;   // device: the block's 512 homes on that card
    uint8_t* x_hid() const;                          // card 0 scratch 10 x 4,352
    uint8_t* x_half() const;                         // card 0 scratch 10 x 4,352
    float* x_out(int r) const;                       // card 0, per routed block 10 x 768
    volatile uint32_t* x_done() const;               // mapped [routed]
    const dev::Card1Packet* c1_packets() const;      // mapped [routed] (device address)
    const dev::Card1Packet* c1_host(int r) const;    // the same, host address
    // A nonzero generation publishes a stamp. Generation 0 is reserved for
    // synchronous host consumption after card1_wait(), without a GPU waiter.
    // Card 1, fused schedule: the block's final picks and codes go to card 1, which runs its pairs and publishes them
    // into its packet with stamp `gen` (asynchronous; the boundary on card 0 waits for the stamp).
    void dispatch1(int r, const int32_t* picks, const uint8_t* codes, uint32_t gen);
    bool card1_idle();                               // all card 1 work done (stream query)
    void card1_wait();
    // Control schedule: card 0's pairs of block r on stream0 (picks, codes on card 0) into x_out(r); card 1's pairs
    // synchronously (out: 10 x 768 host, half: 10 x 4,352 codes of its half pairs, both may be null).
    void run0(int r, const int32_t* picks_d, const uint8_t* codes_d, void* stream0);
    void run1(int r, const int32_t* picks, const uint8_t* codes, float* out, uint8_t* half);

    struct Stats {
        uint64_t prompt1_pairs = 0;
        uint64_t promotions = 0, uploads = 0, upload_bytes = 0, file_reads = 0, evictions = 0;
        uint64_t loans_taken_back = 0, loans_active = 0, residents0 = 0, residents1 = 0;
        uint64_t hits0 = 0, hits1 = 0, half_hits = 0, misses = 0;   // per pick of observe()
        uint64_t skipped_by_guard = 0;
    };
    Stats stats() const;
    // Fault injection for T11 (tests only; one switch, zero unless a test sets it): the next upload into a slot
    // (kUploadFail), the next card 1 copy of picks (kCard1Fail: dispatch1 or run1) or the next loan taken back
    // (kTakeBackFail: after the loan's upload was dropped, before its resident goes home) reports a failed transfer,
    // as an error of the call that would have made it. inject(kNoFault) disarms; fault_reached() names the fault that
    // fired since the last inject().
    enum Fault : int { kNoFault = 0, kUploadFail = 1, kCard1Fail = 2, kTakeBackFail = 3 };
    void inject(int fault);
    int fault_reached() const;
    // promotion stops while this returns false (the memory guard's 12 GiB line)
    void set_guard(std::function<bool()> ok);
    // run-time switches (T3 arms): promotions per token and card; lending (off: every loan taken back and kept back)
    void set_promotion(int promote0, int promote1);
    void set_lending(bool on);
    void save_profile(const std::string& path) const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace strata::nano::join
