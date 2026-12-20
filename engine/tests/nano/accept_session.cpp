// R4 T8 and T10 on the joined session. The standalone step-6 tree has
// neither the prompt reader nor verify rows. Report that narrower coverage.
#include "accept.hpp"
#include "join.hpp"
#if __has_include("prompt.hpp")
#include "prompt.hpp"
#endif
#if __has_include("verify.hpp")
#include "verify.hpp"
#endif

namespace {
using namespace acceptance;
void record(const Args& a, join::Session& s) {
    std::ofstream out(a.out + ".tmp", std::ios::binary);
    std::vector<float> logits(vocab);
#if __has_include("verify.hpp")
    if (a.mode == "prompt" || a.mode == "plain-prompt") {
        verify::Rows rows(s, 4);
        logits.resize(4 * vocab);
        for (int p = 0; p < sample; p += 4) {
            Routes r[4];
            rows.pass(a.ids.data() + p, 4, logits.data(), [&](const prompt::RowsView& v) {
                if (v.routed < 0) return;
                check(v.pos0 == p && v.rows == 4 && v.picks, "short prompt probe");
                for (int i = 0; i < 4; ++i) r[i].put(v.routed, v.picks + ranks * i);
            });
            rows.keep(4);
            for (int i = 0; i < 4; ++i) r[i].emit(out, a.ids[p + i], logits.data() + i * vocab);
        }
    } else
#endif
    {
        check(a.mode != "prompt" && a.mode != "plain-prompt", "multi-row T8 needs verify rows");
        for (int id : a.ids) {
            Routes row;
            s.step(id, logits.data(), [&](const join::BlockView& v) {
                if (v.routed >= 0) row.put(v.routed, v.picks);
            });
            row.emit(out, id, logits.data());
        }
    }
    out.close();
    check(bool(out) && s.position() == sample, "T8 incomplete");
    if (a.mode == "plain-card" || a.mode == "plain-card-fused") {
        const auto hits = s.stats().pools;
        check(hits.hits0 && hits.hits1 && hits.misses && !hits.half_hits, "T8 missing mixed placement");
        std::printf("T8 plain-card ranks %llu %llu host %llu\n", static_cast<unsigned long long>(hits.hits0),
                    static_cast<unsigned long long>(hits.hits1), static_cast<unsigned long long>(hits.misses));
    }
    publish(a.out);
    std::printf("T8 %s complete 128\n", a.mode.c_str());
}

int growth(const Args& a, join::Session& s, Segment& segment) {
    const bool saved = std::filesystem::exists(a.state());
    const int start = saved ? join::Session::checkpoint_position(a.state()) : 0;
    check(start >= 0 && start <= boundary, "checkpoint out of range");
    std::vector<float> first(vocab), x(vocab);
    s.step(a.ids[0], first.data());
    s.reset();
    if (saved) {
        check(start && s.load(a.state(), a.ids.data(), start) == start && s.position() == start, "prefix reuse failed");
        std::printf("T10 reused %d\n", start);
    }
#if __has_include("pools.hpp")
    // Loading a long prefix can itself reclaim slots. Only count reclamation by
    // forward prompt writes, before cancellation/replay and across all segments.
    const auto before = s.stats().pools;
#endif
    // Always interrupt after the first short prefix. Each later segment is a
    // fresh process. Stop at the penultimate input so replay needs no saved logits.
    int end = saved ? boundary : 4096;
#if __has_include("prompt.hpp")
    {
        prompt::Options options;
        options.path = prompt::Path::Auto;
        prompt::Reader reader(s, options);
        // Keep individual calls bounded even for the late indexed-attention region.
        while (s.position() < end && segment.seconds() < 260) {
            const int p = s.position(), n = std::min(end - p, 2048);
            reader.read(a.ids.data() + p, n, nullptr);
            check(s.position() == p + n, "prompt did not advance");
        }
    }
#else
    while (s.position() < end && segment.seconds() < 340) s.step(a.ids[s.position()], nullptr);
#endif
    if (start != boundary) {
        check(s.position() > start, "no growth");
        const int stop_at = s.position();
#if __has_include("pools.hpp")
        const auto after = s.stats().pools;
        check(after.loans_taken_back >= before.loans_taken_back, "loan counter reset during growth");
        std::printf("T10 growth %d..%d loans taken back %llu\n", start, stop_at - 1,
                    static_cast<unsigned long long>(after.loans_taken_back - before.loans_taken_back));
#endif
        s.save(a.state(), a.ids.data());
        if (!saved) {
            // Cancel an uncommitted continuation. Rewind and retry it, then
            // exit without committing it. The next process reuses the saved prefix.
            std::vector<float> prior(vocab);
            s.step(a.ids[stop_at], prior.data());
            check(s.load(a.state(), a.ids.data(), stop_at) == stop_at, "cancel rewind");
            s.step(a.ids[stop_at], x.data());
            check(std::memcmp(x.data(), prior.data(), vocab * sizeof(float)) == 0, "reuse after cancellation");
            std::puts("T10 cancelled row replay equal");
        }
        std::printf("PARTIAL session prefix %d\n", stop_at);
        return 75;
    }
    s.step(a.ids[boundary], x.data());
    std::vector<int> result;
    std::vector<float> last(4 * vocab);
    for (int i = 0; i < generated; ++i) {
        result.push_back(top(x.data()));
        s.step(result.back(), x.data());
        if (i >= generated - 4) std::copy(x.begin(), x.end(), last.begin() + (i - generated + 4) * vocab);
    }
    check(s.position() == capacity, "short capacity run");
#if __has_include("pools.hpp")
    check(!s.stats().pools.loans_active, "slot still lent at capacity");
#endif
    check(s.load(a.state(), a.ids.data(), boundary) == boundary, "second prefix restore failed");
    s.step(a.ids[boundary], x.data());
    for (int i = 0; i < generated; ++i) {
        check(top(x.data()) == result[i], "replay answer changed at " + std::to_string(i));
#if __has_include("verify.hpp")
        if (i == generated - 4) {
            // Every proposed row must equal its single step. Keep only the first
            // and overwrite the rejected tail by decoding it again.
            verify::Rows rows(s, 4);
            std::vector<float> y(4 * vocab);
            rows.pass(result.data() + i, 4, y.data());
            check(std::memcmp(y.data(), last.data(), y.size() * sizeof(float)) == 0, "near-capacity verify changed logits");
            rows.keep(1);
            check(s.position() == capacity - 3, "rollback length");
            std::copy_n(y.data(), vocab, x.data());
            continue;
        }
#endif
        s.step(result[i], x.data());
        if (i >= generated - 4)
            check(std::memcmp(x.data(), last.data() + (i - generated + 4) * vocab, vocab * sizeof(float)) == 0, "replay logits");
    }
    check(s.position() == capacity, "short replay");
#if __has_include("pools.hpp")
    check(!s.stats().pools.loans_active, "slot still lent after replay");
    std::puts("T10 no active loans at capacity on both passes");
#endif
    s.reset();
    check(!s.position(), "reset length");
    s.step(a.ids[0], x.data());
    check(std::memcmp(x.data(), first.data(), vocab * sizeof(float)) == 0, "reset changed first logits");
    answer(a, result);
#if __has_include("verify.hpp")
    std::puts("T10 complete 262144 twice reset verify rollback");
#else
    std::puts("T10 INCOMPLETE 262144 twice reset, verify unavailable");
    return 3;
#endif
    return 0;
}
int run(const Args& a) {
    const bool plain_card = a.mode == "plain-card-fused" || a.mode == "plain-card" || a.mode == "plain-prompt";
    const bool plain = a.mode == "plain" || plain_card;
    check(plain || a.mode == "control" || a.mode == "fused" || a.mode == "prompt" || a.mode == "pools", "bad schedule");
    check(!a.long_run || (a.mode != "prompt" && a.mode != "plain-prompt"), "verify rows are T8 only");
    Segment segment(6);
    Model m(a.model);
    join::Options o;
    o.schedule = (plain && a.mode != "plain-card-fused") || a.mode == "control" ? join::kControl : join::kFused;
    o.expert_cache_bytes = join::admit(m, 16 * kGiB, 6 * kGiB);
    o.capacity = a.long_run ? capacity : 4096;
#if __has_include("pools.hpp")
    o.arith = plain_card ? join::kPlainCard : plain ? join::kPlain : join::kBlockSum;
    if (a.mode == "pools" || plain_card) {
        if (plain_card) o.trunk.out_rows_second = 62976;
        o.pools.slots0 = 64;
        o.pools.device1 = 1;
        o.pools.slots1 = 64;
        o.pools.promote0 = 8;
        o.pools.promote1 = 4;
        o.pools.lend = true;
    }
#else
    check(!plain && a.mode != "pools", "step 7 missing");
    [](auto& opt) { if constexpr (requires { opt.expert_blocksum; }) opt.expert_blocksum = true; }(o);
#endif
    auto fetch = join::pread_fetch(m);
    join::Session s(m, fetch, o);
    fetch = {};
    if (a.long_run) return growth(a, s, segment);
    record(a, s);
    return 0;
}
} // namespace
int main(int argc, char** argv) try {
    return run(acceptance::Args(argc, argv));
} catch (const std::exception& e) {
    std::fprintf(stderr, "session: %s\n", e.what());
    return 2;
}
