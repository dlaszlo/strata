#include "managed_slots.hpp"

#include <filesystem>
#include <fstream>
#include <stdexcept>

namespace fs = std::filesystem;
using strata::sessions::Slots;

struct Workspace {
    fs::path path;
    ~Workspace() { std::error_code err; fs::remove_all(path,err); }
};
static void check(bool result, const char* message) {
    if (!result) throw std::runtime_error(message);
}

int main() try {
    ::umask(0077);
    char path[] = "managed-slots.XXXXXX";
    check(::mkdtemp(path), "cannot create workspace");
    Workspace work{fs::absolute(path)};
    ::setenv("STRATA_SESSION_DIR", work.path.c_str(), 1);
    ::setenv("STRATA_SESSION_ENGINE", "inkling", 1);
    ::setenv("STRATA_SESSION_IDENTITY", std::string(64, '1').c_str(), 1);
    const std::string a(32, 'a'), b(32, 'b');
    std::ofstream(work.path / "0.lease") << a;
    std::ofstream(work.path / "1.lease") << b;
    auto put = [](auto& io) { int n = 83; return io.pod(n); };
    auto get = [](auto& io) { int n = 0; return io.pod(n) && n == 83 && !io.remaining(); };
    {
        Slots live;
        check(live.enabled() && !Slots().enabled(), "one engine at a time");
        check(!live.same_live("") && !live.select("") && live.same_live(""), "untagged RAM continuation");
        check(!live.same("") && !live.save(put) && !live.restore(get), "no disk access without a lease");
        check(!live.select("bad") && !live.same_live("") && !live.save(put), "invalid tag is isolated");
        check(!live.select(std::string(32,'d')) && !live.same_live(""), "unissued tag is isolated");
        check(live.select(a) && !live.same(b), "separate leases");
        check(!live.save([&](auto& io) { put(io); return false; }), "aborted writer");
        check(live.save(put), "save first");
        check(live.select(b) && !live.restore(get) && live.save(put), "second conversation");
        check(live.select(a) && live.restore(get) && !live.restore(get), "single use");
        check(live.save(put), "save before exception");
        try {
            live.restore([](auto&) -> bool { throw 1; });
            throw std::runtime_error("lost callback error");
        } catch (int) {}
        check(live.save(put), "save after exception");
        for (const auto& entry : fs::directory_iterator(work.path))
            if (entry.path().extension() == ".state" && entry.path().filename().string()[0] == '0')
                std::fstream(entry.path(), std::ios::in | std::ios::out).put('x');
        bool touched = false;
        check(!live.restore([&](auto&) { touched = true; return true; }) && !touched, "check before reading");
        std::ofstream(work.path / "0.ncp").put('x');
        fs::resize_file(work.path / "0.ncp", 7680ULL<<20);
        check(!live.save(put), "shared budget includes Nano");
        fs::remove(work.path / "0.ncp");
        fs::remove(work.path / "0.lease");
        check(!live.same_live(a) && !live.same_live("") && !live.save(put), "revoked owner");
    }
    {
        Slots next;
        check(next.select(b) && next.restore(get) && next.save(put), "process restart");
    }
    ::setenv("STRATA_SESSION_ENGINE", "tess", 1);
    {
        Slots other;
        check(other.select(b) && !other.restore(get) && other.save(put), "separate engines");
    }
    ::setenv("STRATA_SESSION_IDENTITY", std::string(64, '2').c_str(), 1);
    Slots changed;
    check(changed.select(b) && !changed.restore(get), "identity mismatch");
    size_t files = 0;
    for (const auto& entry : fs::directory_iterator(work.path))
        files += entry.path().extension() == ".state";
    check(files == 1, "only superseded identity retired");
} catch (const std::exception& e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
}
