// Real serve::run_request + Engine against the token step. One bounded
// invocation per schedule and arithmetic, no fixed output IDs or timing.
#include "accept.hpp"
#include "serve_engine.hpp"
#include "join_parts.hpp"
#include <bit>
#include <cstdlib>
#include <sstream>

namespace {
using namespace strata::nano;
using acceptance::check;
using Path = prompt::Path;

std::vector<uint8_t> state(join::Session& s) {
    auto bytes = s.snapshot();
    auto parts = s.parts();
    auto append = [&](const uint16_t* plane, int width) {
        const auto n = size_t(s.position()) * width * 2;
        const auto off = bytes.size();
        bytes.resize(off + n);
        parts.card->get(bytes.data() + off, plane, n);
    };
    for (int i = 0; i < 8; ++i) {
        append(parts.hist[i].k, 256);
        append(parts.hist[i].v, 256);
        append(parts.hist[i].ik, 128);
    }
    return bytes;
}
struct Capture {
    std::vector<float> logits;
    int select(const float* p) {
        logits.assign(p, p + Dims::vocab);
        return serve::end_token;
    }
};

void test(join::Session& session, const std::vector<int>& ids, bool split, const std::filesystem::path& build) {
    // Scale down the interval for the GPU test. serve_proto exercises the
    // real 8192 cuts. Long must be selected before the first checkpoint.
    prompt::Options opt;
    check(opt.path_for(96) == Path::Short && opt.path_for(97) == Path::Medium &&
          opt.path_for(8192) == Path::Medium && opt.path_for(8193) == Path::Long, "Auto thresholds");
    opt.medium_max = 128;
    opt.tile = 32;
    int routes = 0;
    bool stop = false, fault = false, cancel = false;
    opt.fault = [&](const char* site) {
        if (std::strcmp(site, "route") || ++routes != 2) return;
        if (fault) throw std::runtime_error("injected mid-prefill");
        if (cancel) stop = true;
    };
    std::map<int, std::vector<uint8_t>> states, scores;
    std::vector<float> logits(Dims::vocab);
    for (int i = 0; i < int(ids.size()); ++i) {
        bool end = i+1 == 17 || i+1 == 120 || i+1 == 128 || i+1 == int(ids.size());
        session.step(ids[i], end ? logits.data() : nullptr);
        if (end) {
            states[i+1] = state(session);
            auto* p = reinterpret_cast<uint8_t*>(logits.data());
            scores[i+1].assign(p, p + logits.size()*4);
        }
    }
    session.reset();
    serving::Engine engine(session, nullptr, opt);
    serve::Committed committed(128);
    // Replace selected tokens with the exact F32 expansions of their embedding rows.
    // A projected prompt must still match the original text-only token-step reference.
    auto project = [&](serve::Request& req) {
        const auto& model = *session.parts().m;
        std::vector<vision::Row> rows;
        for (const int pos : {1, 15, 16, 31, 32, 63, 64, 118, 119, 127, 128, 143, 144}) {
            if (pos >= int(req.prompt.size())) break;
            std::array<uint16_t, Dims::width> row;
            const auto offset = model.embedding().offset + uint64_t(req.prompt[pos]) * sizeof(row);
            check(model.file().pread_at(offset, row.data(), sizeof(row)), "cannot read test embedding");
            auto& projected = rows.emplace_back();
            for (int j = 0; j < Dims::width; ++j) projected[j] = std::bit_cast<float>(uint32_t(row[j]) << 16);
            req.prompt[pos] = vision::placeholder;
        }
        req.images = std::make_shared<const vision::Rows>(req.prompt, std::move(rows));
    };
    auto request = [&](int n, int keep, Path path, bool images = false) {
        serve::Request req;
        req.limit = 1;
        req.prompt.assign(ids.begin(), ids.begin()+n);
        if (images) project(req);
        check(committed.plan(req.prompt, req.images).keep == size_t(keep), "unexpected reuse");
        Capture sampler;
        std::ostringstream out;
        routes = 0;
        stop = false;
        serve::run_request(engine, sampler, committed, req, out, [&] { return stop; });
        check(engine.prompt_path() == path, "wrong prompt path");
        int pos = cancel ? keep : n;
        check(session.position() == pos && int(committed.tokens().size()) == pos, "position mismatch");
        if (cancel) check(stop && sampler.logits.empty() && out.str().find(" stop ") != std::string::npos, "STOP");
        else check(sampler.logits.size() == Dims::vocab &&
                   !std::memcmp(sampler.logits.data(), scores.at(n).data(), Dims::vocab * 4), "server logits");
        check(state(session) == states.at(pos), "server history or state");
    };
    request(17, 0, Path::Short);
    cancel = true;
    request(120, 17, Path::Medium);
    cancel = false;
    request(120, 17, Path::Medium);
    request(120, 119, Path::Short);
    fault = true;
    bool caught = false;
    try { request(145, 120, Path::Short); }
    catch (const std::runtime_error& e) { caught = std::string(e.what()) == "injected mid-prefill"; }
    check(caught && committed.tokens().empty() && committed.checkpoints().empty(), "fault did not invalidate");
    fault = false;
    request(145, 0, Path::Long);
    check(committed.checkpoints().count(128) == 1, "missing interval");
    request(145, 144, Path::Short);
    request(128, 0, Path::Medium);  // the checkpoint at 128 cannot supply row 127's logits
    std::puts("T2 serve: short medium long, STOP, reuse, rewind, T11 fault and retry ALL EQUAL");

    // Compare the restored last row's logits and all history bytes to the step reference. A damaged payload
    // must return to position zero and give the same result as a fresh request.
    {
        std::string dir = (build / "nano-serve-XXXXXX").string();
        check(::mkdtemp(dir.data()) != nullptr, "parking test directory");
        const auto file = dir + "/" + std::string(64, 'a') + ".nck";
        struct Cleanup {
            std::string dir, file, tmp;
            ~Cleanup() {
                std::remove(tmp.c_str());
                std::remove(file.c_str());
                ::rmdir(dir.c_str());
            }
        } cleanup{dir, file, file + ".tmp"};
        const auto prompt = committed.tokens();
        engine.save_park(file, prompt, 127);
        struct stat st{};
        check(!::lstat(file.c_str(), &st) && (st.st_mode & 0777) == 0600, "parked file permissions");
        auto restart = [&] {
            session.reset();
            committed.invalidate();
            serve::unpark(engine, committed, file, prompt);
        };
        auto changed = prompt;
        changed[0] ^= 1;
        for (const size_t size : {prompt.size(), prompt.size() - 1}) {
            session.reset();
            committed.invalidate();
            auto mismatch = size == prompt.size() ? changed : prompt;
            mismatch.resize(size);
            serve::unpark(engine, committed, file, mismatch);
            check(committed.tokens().empty() && committed.checkpoints().empty(), "unrelated or too long prefix");
            request(17, 0, Path::Short);
        }
        restart();
        request(128, 127, Path::Short);
        std::fstream f(file, std::ios::in | std::ios::out | std::ios::binary);
        f.seekg(-1, std::ios::end);
        const int last = f.get();
        f.seekp(-1, std::ios::end);
        f.put(char(last ^ 1));
        f.close();
        check(last >= 0 && bool(f), "could not damage parked payload");
        restart();
        check(committed.tokens().empty() && committed.checkpoints().empty(), "damaged checkpoint accepted");
        request(17, 0, Path::Short);
        std::puts("T2 serve: parked prefix and retry after corruption ALL EQUAL");
    }

    // Include a projected final token, adjacent rows across tile and checkpoint cuts,
    // one cancelled continuation, and a return to a text-only conversation.
    request(17, 0, Path::Short, true);
    check(*session.parts().first_image == 1, "missing projected state");
    cancel = true;
    request(120, 17, Path::Medium, true);
    cancel = false;
    request(120, 17, Path::Medium, true);
    request(120, 119, Path::Short, true);
    request(17, 0, Path::Short);
    check(*session.parts().first_image == -1, "stale projected state");
    request(145, 0, Path::Long, true);
    request(145, 144, Path::Short, true);
    std::puts("T2 serve: projected rows across short, medium, long, STOP and rewind ALL EQUAL");

    // Exercise the real decode hook (including a split tail) and full-row
    // fallback, with the same seed. The draft's prompt hook runs on reuse.
    for (int top_k : {0, 5}) {
        std::string want;
        for (int mode : {0, 1, 2}) {
            session.reset();
            sampling::CardFilter f;
            auto active = mode == 1 ? &f : nullptr;
            serving::Engine e(session, active);
            if (mode == 2) e.enable_drafting(3, 4096);
            serve::Committed c;
            serve::Request req;
            req.limit = 8;
            req.prompt.assign(ids.begin(), ids.begin()+17);
            if (mode) project(req);
            req.sampling = {1., top_k, 1., .005, 42};
            std::string generated;
            for (int i = 0; i < 2; ++i) {
                serving::Sampler sampler(req.sampling, active);
                std::ostringstream out;
                serve::run_request(e, sampler, c, req, out, [] { return false; });
                std::istringstream lines(out.str());
                for (std::string line; std::getline(lines, line);)
                    if (line.starts_with("T ")) generated += line + "\n";
                check(out.str().find("DONE 8 ") != std::string::npos, "short generated reply");
            }
            if (!mode) want = generated;
            check(!want.empty() && generated == want, "draft or card-filter mismatch");
            if (active) check(f.rows() == (top_k ? 0u : 14u), "filter dispatch count");
        }
    }
    std::printf("T9 serve: filter, top_k fallback and draft ALL EQUAL (split %d)\n", int(split));
}
} // namespace

int main(int argc, char** argv) try {
    check(argc == 5 || argc == 6, "usage: nano-serve-t2 MODEL TOKENS control|fused plain|split|plain-card [PROFILE]");
    const bool plain_card = std::string(argv[4]) == "plain-card";
    check(argc == 5 || plain_card, "profile test needs plain-card");
    bool split = plain_card || std::string(argv[4]) == "split", fused = std::string(argv[3]) == "fused";
    check((split || std::string(argv[4]) == "plain") && (fused || std::string(argv[3]) == "control"), "bad mode");
    std::ifstream input(argv[2]);
    std::vector<int> ids(145);
    for (int& token : ids) check(bool(input >> token), "short token list");
    acceptance::Segment segment(8);
    Model m(argv[1]);
    join::Options o;
    o.schedule = fused ? join::kFused : join::kControl;
    o.defer_logits = true;
    o.capacity = 4096;
    if (split) {
        o.arith = plain_card ? join::kPlainCard : join::kBlockSum;
        if (plain_card) {
            o.reuse_experts = argc == 6;
            o.prompt_device1 = o.reuse_experts;
            if (o.reuse_experts) o.pools.profile = argv[5];
            o.pools.promote0 = 8;
            o.pools.promote1 = 4;
        }
        o.pools.device1 = 1;
        o.pools.slots0 = o.pools.slots1 = 64;
        o.pools.lend = true;
        o.pools.lend_margin = 32;
        o.trunk.out_rows_second = 62976;
    }
    o.expert_cache_bytes = join::admit(m, 16 * kGiB, 6 * kGiB);
    auto fetch = join::pread_fetch(m);
    join::Session session(m, fetch, o);
    if (plain_card) {
        session.set_schedule(fused ? join::kControl : join::kFused);
        session.set_schedule(o.schedule);
    }
    if (o.reuse_experts) {
        // Start cold, before the token-step reference scan can mask the device and disk paths.
        auto medium = [&] {
            std::vector<float> logits(Dims::vocab);
            prompt::Reader reader(session, prompt::Options{});
            reader.read(ids.data(), 120, logits.data());
            return std::pair{logits, state(session)};
        };
        session.inject(join::Session::kCard1Fail, -1);
        bool failed = false;
        try { medium(); }
        catch (const std::runtime_error& e) {
            failed = session.fault_reached() == join::Session::kCard1Fail &&
                     std::string(e.what()).find("prompt card 1 picks") != std::string::npos;
        }
        check(failed, "card 1 prompt transfer fault missing");
        session.inject(join::Session::kNoFault, -1);
        session.reset();
        {
            const auto before = session.stats().prompt_disk;
            prompt::Options stopped;
            bool stop = false, caught = false;
            stopped.fault = [&](const char* site) {
                if (!std::strcmp(site, "stage-read")) stop = true;
            };
            stopped.stop = [&] { return stop; };
            prompt::Reader reader(session, stopped);
            try { reader.read(ids.data(), 120, nullptr); }
            catch (const std::runtime_error& e) { caught = std::string(e.what()) == "prompt: stopped"; }
            check(caught && stop && session.stats().prompt_disk == before, "STOP before committing disk reads");
        }
        session.reset();
        const auto cold = medium();
        const auto a = session.stats();
        check(a.pools.prompt1_pairs > 0, "no card 1 prompt work");
        check(a.prompt_device && a.prompt_disk && a.prompt_seeded, "missing cold staging source");
        session.reset();
        {
            prompt::Options stopped;
            bool stop = false, caught = false;
            stopped.fault = [&](const char* site) {
                if (!std::strcmp(site, "stage") && session.stats().pools.prompt1_pairs > a.pools.prompt1_pairs)
                    stop = true;
            };
            stopped.stop = [&] { return stop; };
            prompt::Reader reader(session, stopped);
            try { reader.read(ids.data(), 120, nullptr); }
            catch (const std::runtime_error& e) { caught = std::string(e.what()) == "prompt: stopped"; }
            check(caught && stop, "missing STOP after card 1 dispatch");
        }
        session.reset();
        const auto hot = medium();
        const auto b = session.stats();
        check(b.prompt_host > a.prompt_host, "no reuse of the prompt cache");
        check(cold.second == hot.second && !std::memcmp(cold.first.data(), hot.first.data(), Dims::vocab * 4),
              "warm prompt changed history or logits");
        std::printf("T2 prompt reuse: %llu GPU hits, %llu seeded, %llu host hits, cold and hot EQUAL\n",
                    (unsigned long long)a.prompt_device, (unsigned long long)a.prompt_seeded,
                    (unsigned long long)(b.prompt_host - a.prompt_host));
        session.reset();
    }
    test(session, ids, split, std::filesystem::path(argv[0]).parent_path());
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "nano-serve-t2 INCOMPLETE: %s\n", e.what());
    return 1;
}
