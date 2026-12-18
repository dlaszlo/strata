#include "../../src/inkling2/ink_expert_transport.h"
#include "../../src/inkling2/ink_serve.h"

#include <future>
#include <stdexcept>

namespace er = strata::expert_record;
namespace et = strata::ink::expert_transport;

#define CHECK(test) do { if (!(test)) throw std::runtime_error(#test); } while (false)

void test_transport() {
    et::Ring<int, 2> ring;
    *ring.reserve(false) = 1;
    CHECK(ring.reserve(false) == nullptr);  // An open forward owns its packet.
    ring.publish();
    *ring.reserve(false) = 2;
    ring.publish();
    CHECK(ring.reserve(false) == nullptr);

    std::promise<void> entered;
    auto commit = std::async(std::launch::async, [&] {
        entered.set_value();
        *ring.reserve(true) = 3;
        ring.publish();
    });
    entered.get_future().wait();
    CHECK(*ring.take() == 1);
    CHECK(commit.wait_for(std::chrono::milliseconds(20)) == std::future_status::timeout);
    ring.release();
    commit.get();
    CHECK(*ring.take() == 2);
    ring.release();
    CHECK(*ring.take() == 3);
    ring.release();
    ring.stop();
    CHECK(ring.take() == nullptr);

    CHECK(et::phase_at(er::decode, 7, 8) == er::prompt);
    CHECK(et::phase_at(er::prompt, 8, 8) == er::decode);
    CHECK(et::phase_at(er::verify, 7, 8) == er::verify);

    et::Verify<16> verify;
    for (int i = 0; i < 8; ++i) {
        const auto row = verify.row(7, 1, 100 + i, nullptr);
        CHECK(row.phase == er::verify && row.branch == i && row.parent == i - 1);
    }
    int32_t kept[16]{};
    CHECK(verify.resolve(-1, kept) == 8);
    const int32_t tree_path[]{0, 3, 5};
    CHECK(verify.choose(3, tree_path));
    CHECK(verify.resolve(verify.rollback(102), kept) == 2);
    CHECK(kept[0] == 0 && kept[1] == 3);
    const int8_t parent = -1;
    CHECK(verify.row(8, 1, 200, &parent).parent == -1 && verify.keep == -1 && verify.rows == 1);

    et::ColdNotes<3> notes;
    CHECK(notes.push(UINT32_MAX, {"ssd", "cold", "stale"}));
    CHECK(notes.push(0, {"ssd", "cold", "wrap"}));
    CHECK(notes.push(1, {"ssd", "cold", "next"}));
    CHECK(!notes.push(2, {}));
    uint64_t lost = 0;
    er::Movement note;
    CHECK(notes.take(0, note, lost) && lost == 1 && std::string_view(note.reason) == "wrap");
    CHECK(!notes.take(0, note, lost));
    CHECK(notes.take(1, note, lost) && lost == 1 && notes.remaining() == 0);
    std::puts("transport: ring ownership/backpressure/FIFO, phase, tree rollback, doorbell wrap/loss OK");
}

void test_protocol() {
    using ink2::ParsedGen;
    using ink2::parse_gen_cmd;
    std::string error;
    ParsedGen solo, batch, positional, legacy;
    CHECK(parse_gen_cmd("GEN 8 temperature=0 rid=abc-123_4 1,2", solo, error));
    CHECK(parse_gen_cmd("BGEN 3 8 rid=abc-123_4 ckpt=0 1,2", batch, error));
    CHECK(parse_gen_cmd("GENERATE original 8 1,2", positional, error));
    CHECK(parse_gen_cmd("GEN 8 1,2", legacy, error));
    CHECK(solo.req_id == "abc-123_4" && solo.cmd == "GEN");
    CHECK(batch.req_id == solo.req_id && batch.slot == 3 && batch.no_ckpt);
    CHECK(positional.req_id == "original" && legacy.req_id.empty());
    for (const std::string line : {"GEN 8 rid= 1", "GEN 8 rid=_bad 1", "GEN 8 rid=bad/id 1",
                                  "GEN 8 rid=one rid=two 1", "GENERATE original 8 rid=other 1"}) {
        ParsedGen invalid;
        CHECK(!parse_gen_cmd(line, invalid, error));
    }
    ParsedGen longest, too_long;
    CHECK(parse_gen_cmd("GEN 8 rid=" + std::string(128, 'a') + " 1", longest, error));
    CHECK(!parse_gen_cmd("GEN 8 rid=" + std::string(129, 'a') + " 1", too_long, error));
    std::puts("protocol: GEN/BGEN rid, legacy command, positional GENERATE, invalid and duplicate keys OK");
}

// The reviewer's six operations for an elastic card slot that is loaned to KV
// and then regrown from the temporary RAM copy.
void evict_and_regrow(er::Writer& writer, uint64_t stamp) {
    constexpr int key = 104, ram_pool = 2, card_slot = 24;
    constexpr uint64_t bytes = 256;
    writer.record_movement({"reserved", "ram", "backing-enable", bytes, -1, ram_pool, key, -1, 1}, 1, 1, stamp);
    writer.record_movement({"gpu0", "ram", "loan-copy", bytes, key, ram_pool, key}, 1, 1, stamp);
    writer.record_movement({"gpu0", "kv", "loan", bytes, -1, 0, card_slot, key, 0}, 1, 1, stamp);
    writer.record_movement({"kv", "gpu0", "regrow", bytes, -1, 0, card_slot, -1, 1}, 1, 1, stamp);
    writer.record_movement({"ram", "gpu0", "refill", bytes, key, 0, card_slot}, 1, 1, stamp);
    writer.record_movement({"ram", "reserved", "backing-release", 0, -1, ram_pool, key, -1, 0}, 1, 1, stamp);
}

void capture(FILE* file, bool detailed, std::string_view scenario) {
    std::vector<int> visits{0, 1, 2, 3, 4, 5};
    for (int pass = 0; pass < 3; ++pass)
        for (int layer = 6; layer < 18; ++layer) visits.push_back(layer);
    for (int layer = 18; layer < 24; ++layer) visits.push_back(layer);

    constexpr int experts = 128, top_k = 8;
    const bool split = scenario == "split";
    er::Pool card{"static", "gpu0", "static", 256};
    er::Pool other{split ? "gpu1-static" : "peer", "gpu1", split ? "static" : "peer", 256};
    er::Pool ram{"ram-backing", "ram", "backing", 256, std::vector<int>(experts, -1)};
    ram.active.resize(experts);
    for (int layer = 0; layer < 24; ++layer) {
        card.owners.push_back(split && layer >= 12 ? -1 : layer * experts);
        if (!split) other.owners.push_back(layer * experts + 1);
        else if (layer >= 12) other.owners.push_back(layer * experts);
    }
    card.owners.push_back(104); // Keep the loan fixture independent of routed experts.
    er::Writer writer(file, detailed, experts, top_k, visits, std::vector<size_t>(24 * experts, 256),
                      {card, other, ram});
    writer.header("inkling", "host-test");

    auto step = [&](uint64_t seq, uint64_t stamp, const er::Row* rows, int n, bool verification,
                    std::string_view route_case = "full", uint64_t chunk = 1, uint64_t window = 0) {
        int totals[8]{}, tail[8]{};
        uint16_t picks[8 * top_k];
        for (int r = 0; r < n; ++r) {
            for (int k = 0; k < top_k; ++k) {
                // Branch-private experts make shifts and swapped attribution distinguishable.
                const int expert = verification ? k + r * top_k + top_k : k;
                const int lane = ((verification && k < 2) || (split && k == 1)) ? er::mapped : k == 7 ? er::staged_direct : k;
                picks[r * top_k + k] = uint16_t(expert | (lane << er::lane_shift));
            }
        }
        if (route_case == "unavailable") picks[1] = 1 | (er::unavailable << er::lane_shift);
        if (route_case == "tail" || route_case == "short-with-tail") picks[2] = er::tail_dropped;
        if (route_case == "short" || route_case == "short-with-tail") picks[3] = er::skipped;
        const std::vector<int> chunks = seq == 1 && n == 3 ? std::vector<int>{1, 3} : std::vector<int>{};
        for (int v = 0; v < static_cast<int>(visits.size()); ++v) {
            // Cross the split on each pass through the core. Physical device order is reversed.
            const int stage = split && visits[v] >= 12;
            writer.record_routes(seq, stamp, v, stage, split ? 1 - stage : 0, rows, n,
                                 picks, totals, chunks, tail, chunk, window);
        }
        writer.record_rows(seq, stamp, rows, n, totals, static_cast<int>(visits.size()), tail);
    };

    writer.begin_request(0, "test-0", 1, 1);
    if (scenario != "valid" && !split) {
        const er::Row row{0, 1, scenario == "unresolved" ? 0 : -1,
                          scenario == "unresolved" ? er::verify : er::decode};
        step(1, 2, &row, 1, scenario == "unresolved", scenario);
        writer.flush_request(0, 3);
        writer.end(0);
        return;
    }
    writer.begin_request(1, "test-1", 2, 1);
    const er::Row mixed[]{{1, 0, -1, er::prompt}, {0, 1, -1, er::decode}, {0, 2, -1, er::decode}};
    step(1, 2, mixed, 3, false, "full", 1, 1);
    evict_and_regrow(writer, 2);
    const er::Row shorter{1, 1, -1, er::prompt};
    step(2, 3, &shorter, 1, false, "tail", 3);
    writer.flush_request(0, 4);
    writer.flush_request(1, 4);

    const char* endings[]{"stop", "length", "nonfinite"};
    for (int i = 0; i < 3; ++i) {
        const int stamp = 5 + i * 5, seq = 3 + i;
        writer.begin_request(0, endings[i], 100, stamp);
        writer.record_draft(0, 100, 7, stamp + 1);
        et::Verify<16> verify;
        er::Row verification[8];
        for (int r = 0; r < 8; ++r) verification[r] = verify.row(seq, 0, 100 + r, nullptr);
        step(seq, stamp + 2, verification, 8, true, "full", 4 + i, 2 + i);
        int32_t kept[8];
        const int position = ink2::compatibility_verify_keep_position(100, i == 1 ? 5 : 3, i == 2);
        const int count = verify.resolve(verify.rollback(position), kept);
        writer.record_commit(0, seq, count, 8 - count, stamp + 3, kept);
        writer.flush_request(0, stamp + 4);
    }
    writer.end(0);
}

int main(int argc, char** argv) {
    if (argc != 4) return 2;
    const std::string_view scenario = argv[3];
    if (scenario == "valid") {
        test_transport();
        test_protocol();
    }
    FILE* file = std::fopen(argv[1], "wb");
    if (!file) return 2;
    capture(file, std::string_view(argv[2]) == "detailed", scenario);
    return std::fclose(file) != 0;
}
