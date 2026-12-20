// Host-only test of the managed session record (ink_managed.h): round trip, identity, exact prefix, pictures, damaged lengths, short records, the write budget.
// The stream here stands in for strata::sessions::Stream (../common/managed_slots.hpp): the same bytes()/pod()/remaining() calls over a buffer.
#include "ink_managed.h"

#include <cstdio>
#include <cstring>
#include <functional>
#include <string>
#include <type_traits>
#include <vector>

namespace {
int failed = 0;
#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #x); ++failed; } } while (0)

struct MemStream {
    std::vector<uint8_t>* buf;
    bool writing;
    uint64_t left;
    size_t pos = 0;
    uint64_t remaining() const { return left; }
    bool bytes(void* data, size_t n) {
        if (n > left || (!data && n)) return false;
        left -= n;
        if (writing) {
            const uint8_t* p = static_cast<const uint8_t*>(data);
            buf->insert(buf->end(), p, p + n);
        } else {
            if (pos + n > buf->size()) return false;
            std::memcpy(data, buf->data() + pos, n);
            pos += n;
        }
        return true;
    }
    bool bytes(const void* data, size_t n) { return writing && bytes(const_cast<void*>(data), n); }
    template <class T> bool pod(T& item) {
        static_assert(std::is_trivially_copyable<T>::value, "pod");
        return bytes(&item, sizeof(item));
    }
};

std::vector<int32_t> seq(int from, int n) { std::vector<int32_t> v; for (int i = 0; i < n; ++i) v.push_back(from + i); return v; }
std::vector<uint8_t> blob(size_t n, uint8_t seed) { std::vector<uint8_t> v(n); for (size_t i = 0; i < n; ++i) v[i] = static_cast<uint8_t>(seed + i * 7); return v; }
ink2::PicSpan pic(int start, int rows, uint8_t tag) { ink2::PicSpan s; s.start = start; s.rows = rows; s.digest.fill(tag); return s; }

bool write_rec(std::vector<uint8_t>& out, const std::string& id, const std::vector<int32_t>& toks, const std::vector<ink2::PicSpan>& pics,
               const std::vector<uint8_t>& payload, uint64_t budget = ~0ull) {
    out.clear();
    MemStream io{&out, true, budget};
    return ink2::managed_write(io, id, toks, pics, payload);
}
bool read_rec(std::vector<uint8_t>& in, const std::string& id, const std::vector<int32_t>& prompt, const std::vector<ink2::PicSpan>& pics, ink2::ManagedRecord& rec,
              const std::function<bool(uint64_t)>& admit = {}) {
    MemStream io{&in, false, in.size()};
    return ink2::managed_read(io, id, prompt, pics, rec, admit);
}
// the offset of the payload length field in a record without pictures
size_t len_offset(const std::string& id, size_t n_tok) { return 8 + 4 + id.size() + 4 + n_tok * 4 + 4; }
}  // namespace

int main() {
    const std::string ID = "strata-inkling-0.2;model=m;size=1;build=b;fp=00;cuda;kvdtype=1";
    std::vector<uint8_t> rec_bytes;
    ink2::ManagedRecord rec;

    // round trip: the record comes back for a prompt that continues it
    {
        const auto toks = seq(10, 600);
        const auto payload = blob(70000, 3);
        CHECK(write_rec(rec_bytes, ID, toks, {}, payload));
        CHECK(read_rec(rec_bytes, ID, seq(10, 650), {}, rec));
        CHECK(rec.tokens == toks);
        CHECK(rec.payload == payload);
        CHECK(rec.pics.empty());
    }
    // another engine, model or layout: refused
    {
        CHECK(write_rec(rec_bytes, ID, seq(10, 600), {}, blob(100, 1)));
        CHECK(!read_rec(rec_bytes, ID + "x", seq(10, 650), {}, rec));
        CHECK(!read_rec(rec_bytes, "", seq(10, 650), {}, rec));
    }
    // the prompt must be strictly longer and start with exactly these tokens
    {
        CHECK(write_rec(rec_bytes, ID, seq(10, 600), {}, blob(100, 1)));
        CHECK(!read_rec(rec_bytes, ID, seq(10, 600), {}, rec));         // equal length: nothing left to read for the logits
        CHECK(!read_rec(rec_bytes, ID, seq(10, 300), {}, rec));         // shorter
        auto other = seq(10, 650);
        other[599] = -5;                                                 // the last token of the prefix differs
        CHECK(!read_rec(rec_bytes, ID, other, {}, rec));
        other = seq(10, 650);
        other[0] = 9;                                                    // the first differs
        CHECK(!read_rec(rec_bytes, ID, other, {}, rec));
    }
    // pictures: the same ones at the same places inside the prefix; one that starts after the prefix does not count on either side
    {
        const std::vector<ink2::PicSpan> pics = {pic(20, 64, 0xA1), pic(200, 32, 0xB2), pic(700, 16, 0xC3)};
        CHECK(write_rec(rec_bytes, ID, seq(10, 600), pics, blob(100, 1)));
        CHECK(read_rec(rec_bytes, ID, seq(10, 800), pics, rec));
        CHECK(rec.pics.size() == 2);                                     // the one at 700 is outside the 600-token prefix: not written
        CHECK(read_rec(rec_bytes, ID, seq(10, 800), {pic(20, 64, 0xA1), pic(200, 32, 0xB2)}, rec));
        CHECK(!read_rec(rec_bytes, ID, seq(10, 800), {pic(20, 64, 0xA1), pic(200, 32, 0xEE)}, rec));    // another picture, same ids
        CHECK(!read_rec(rec_bytes, ID, seq(10, 800), {pic(20, 64, 0xA1)}, rec));                         // a picture missing
        CHECK(!read_rec(rec_bytes, ID, seq(10, 800), {pic(20, 64, 0xA1), pic(201, 32, 0xB2)}, rec));    // moved
        CHECK(!read_rec(rec_bytes, ID, seq(10, 800), {}, rec));                                          // a text prompt with the same ids
    }
    // a picture the prefix ends inside of counts (pics_match), on both sides
    {
        const std::vector<ink2::PicSpan> pics = {pic(580, 64, 0x55)};
        CHECK(write_rec(rec_bytes, ID, seq(10, 600), pics, blob(100, 1)));
        CHECK(read_rec(rec_bytes, ID, seq(10, 700), pics, rec));
        CHECK(!read_rec(rec_bytes, ID, seq(10, 700), {pic(580, 64, 0x56)}, rec));
    }
    // damaged lengths: a payload length beyond the record, a token count beyond the prompt, a truncated record, a different magic
    {
        CHECK(write_rec(rec_bytes, ID, seq(10, 600), {}, blob(5000, 9)));
        auto bad = rec_bytes;
        const uint64_t huge = 1ull << 39;
        std::memcpy(bad.data() + len_offset(ID, 600), &huge, sizeof huge);
        CHECK(!read_rec(bad, ID, seq(10, 650), {}, rec));
        CHECK(rec.payload.size() < (1u << 20));                         // nothing near the damaged length was allocated
        bad = rec_bytes;
        const uint32_t many = 100000;
        std::memcpy(bad.data() + 8 + 4 + ID.size(), &many, sizeof many);
        CHECK(!read_rec(bad, ID, seq(10, 650), {}, rec));
        bad = rec_bytes;
        bad.resize(bad.size() - 1);
        CHECK(!read_rec(bad, ID, seq(10, 650), {}, rec));
        bad = rec_bytes;
        bad[0] = 'X';
        CHECK(!read_rec(bad, ID, seq(10, 650), {}, rec));
    }
    // pictures out of order or overlapping are refused
    {
        CHECK(write_rec(rec_bytes, ID, seq(10, 600), {pic(200, 32, 1), pic(20, 64, 2)}, blob(100, 1)));
        CHECK(!read_rec(rec_bytes, ID, seq(10, 700), {pic(200, 32, 1), pic(20, 64, 2)}, rec));
        CHECK(write_rec(rec_bytes, ID, seq(10, 600), {pic(20, 64, 1), pic(50, 8, 2)}, blob(100, 1)));
        CHECK(!read_rec(rec_bytes, ID, seq(10, 700), {pic(20, 64, 1), pic(50, 8, 2)}, rec));
    }
    // writes: nothing for an empty state, and a budget too small fails the write (the helper then publishes nothing)
    {
        CHECK(!write_rec(rec_bytes, ID, {}, {}, blob(100, 1)));
        CHECK(!write_rec(rec_bytes, ID, seq(10, 600), {}, {}));
        CHECK(!write_rec(rec_bytes, "", seq(10, 600), {}, blob(100, 1)));
        CHECK(!write_rec(rec_bytes, ID, seq(10, 600), {}, blob(100000, 1), 50000));
        CHECK(write_rec(rec_bytes, ID, seq(10, 600), {}, blob(100000, 1), 200000));
    }
    // the file size known before the copy: exactly the record plus the helper's checksum (pictures: those starting inside the prefix)
    {
        const auto toks = seq(10, 600);
        const auto payload = blob(5000, 6);
        CHECK(write_rec(rec_bytes, ID, toks, {pic(100, 64, 1), pic(300, 64, 2), pic(700, 64, 3)}, payload));
        CHECK(rec_bytes.size() + 8 == ink2::managed_file_bytes(ID.size(), toks.size(), 2, payload.size()));
        CHECK(write_rec(rec_bytes, ID, toks, {}, payload));
        CHECK(rec_bytes.size() + 8 == ink2::managed_file_bytes(ID.size(), toks.size(), 0, payload.size()));
        CHECK(ink2::managed_file_bytes(ID.size(), 600, 0, ink2::kManagedMaxFile) > ink2::kManagedMaxFile);
    }
    // host RAM: at least 8 GiB stays available; an unknown amount refuses
    {
        const uint64_t G = 1ull << 30;
        CHECK(ink2::managed_ram_admit(0, 8 * G));
        CHECK(!ink2::managed_ram_admit(1, 8 * G));
        CHECK(ink2::managed_ram_admit(4 * G, 12 * G));
        CHECK(!ink2::managed_ram_admit(4 * G + 1, 12 * G));
        CHECK(!ink2::managed_ram_admit(0, 0));
        CHECK(!ink2::managed_ram_admit(0, 8 * G - 1));
        CHECK(!ink2::managed_ram_admit(~0ull, ~0ull));
#ifdef __linux__
        CHECK(ink2::managed_host_available() > 0);
#endif
    }
    // the read asks before it allocates the payload: a refusal leaves nothing allocated, the length it sees is the record's
    {
        const auto payload = blob(70000, 8);
        CHECK(write_rec(rec_bytes, ID, seq(10, 600), {}, payload));
        uint64_t seen = 0;
        CHECK(!read_rec(rec_bytes, ID, seq(10, 650), {}, rec, [&](uint64_t pl) { seen = pl; return false; }));
        CHECK(seen == payload.size());
        CHECK(rec.payload.empty() && rec.payload.capacity() == 0);
        CHECK(read_rec(rec_bytes, ID, seq(10, 650), {}, rec, [&](uint64_t) { return true; }));
        CHECK(rec.payload == payload);
    }
    // a large payload crosses the write pieces and comes back whole
    {
        const auto payload = blob((size_t{64} << 20) + 12345, 4);
        CHECK(write_rec(rec_bytes, ID, seq(1, 2000), {}, payload));
        CHECK(read_rec(rec_bytes, ID, seq(1, 2100), {}, rec));
        CHECK(rec.payload == payload);
    }

    if (failed) { std::fprintf(stderr, "ink_managed_test: %d failed\n", failed); return 1; }
    std::printf("ink_managed_test: ok\n");
    return 0;
}
