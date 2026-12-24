#include "../glimmer_sessions.hpp"
#include <filesystem>
#include <stdexcept>

namespace fs = std::filesystem;
using namespace strata::glimmer;

static void check(bool result) {
    if (!result) throw std::runtime_error("Glimmer session check failed");
}

struct Fake {
    int valid = 0;
    int batch_slots() const { return 1; }
    void invalidate_cache() { valid = 0; }
    void prefill_tokens(const int32_t*, int n, int base, const std::function<bool(int,int)>& progress) {
        check(base == valid);
        if (progress(n, n)) valid += n;
    }
    bool checkpoint(int pos, std::vector<uint8_t>&, strata::sessions::Stream* file, bool capture) {
        if (capture) return pos == valid;
        int n = valid;
        if (file && (!file->pod(n) || n != pos)) return false;
        valid = pos;
        return true;
    }
};

int main() {
    ::umask(0077);
    char path[] = "glimmer-sessions.XXXXXX";
    check(::mkdtemp(path) != nullptr);
    struct Workspace {
        fs::path dir;
        ~Workspace() { std::error_code ec; fs::remove_all(dir, ec); }
    } work{fs::absolute(path)};
    ::setenv("STRATA_SESSION_DIR", work.dir.c_str(), 1);
    ::setenv("STRATA_SESSION_ENGINE", "muse", 1);
    ::setenv("STRATA_SESSION_IDENTITY", std::string(64, '0').c_str(), 1);
    std::string tag(32, 'a'), err;
    std::ofstream(work.dir / "0.lease") << tag;
    GenCommand r;
    check(!parse_gen_command("GEN 2 session=BAD 1,2", r, err));
    check(!parse_gen_command("GEN 2 session=" + tag + " session=" + tag + " 1,2", r, err));
    check(parse_gen_command("GEN 2 session=" + tag + " 1,2", r, err));
    r.ids = {1, kPatchTokenId, 2};
    r.ids.resize(32, 3);
    const auto path1 = work.dir / "first", path2 = work.dir / "second";
    std::ofstream(path1) << "red";
    std::ofstream(path2) << "red";
    r.images = {path1.string()};
    Fake fake;
    auto request = [&](ManagedPrompt<Fake>& session, int expected) {
        PatchPlan plan;
        check(plan_patch_segments(r.ids, r.images, plan, err));
        auto tail = plan.segments.back().tokens;
        int skip = 0, base = 0;
        int done = session.begin(r, plan, tail, 4096, skip);
        check(done == expected);
        if (!done) fake.valid = done = 16;  // simulated expanded first picture
        check(session.prepare(tail, base, done, skip, [](int, int) { return true; }));
        check(tail.size() == 8 && done == base);
        return done;
    };
    int cut;
    {
        ManagedPrompt current(fake);
        r.session.clear();
        cut = request(current, 0);
        r.images[0] = path2.string();
        check(request(current, cut) == cut);
        std::ofstream(path2) << "blue";
        request(current, 0);
        current.save();
        for (auto& f : fs::directory_iterator(work.dir)) check(f.path().extension() != ".state");
        r.session = tag;
        request(current, 0);  // identical prompt, different owner
        r.session.clear();
        request(current, 0);
        check(request(current, cut) == cut);
        r.session = tag;
        check(request(current, cut) == cut);  // leased file survived ordinary requests
        r.images[0] = path1.string();
        std::ofstream(path2) << "red";
    }
    {
        ManagedPrompt current(fake);
        cut = request(current, 0);
        r.images[0] = path2.string();
        check(request(current, cut) == cut);
        current.save();
    }
    {
        ManagedPrompt current(fake);
        r.ids.push_back(4);
        check(request(current, cut) == cut + 1);
        std::ofstream(path2) << "tan";
        request(current, 0);
        current.save();
    }
    {
        ManagedPrompt current(fake);
        r.images[0] = path1.string();
        request(current, 0);
        ++r.ids[0];
        request(current, 0);
        ++r.ids[4];
        request(current, 0);
        fs::remove(work.dir / "0.lease");
        current.save();
        for (auto& f : fs::directory_iterator(work.dir)) check(f.path().extension() != ".state");
    }
}
