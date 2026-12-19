// nano-experts-t1: T1 of plan R4 4.8 for Strata's expert kernels: every expert product of a whole-model oracle
// recording, replayed through Strata's kernels, must return the expert oracle's bytes.
//
//   nano-experts-t1 --model GGUF --recording DIR --blocksum FILE [--limit N] [--card DEVICE --place 0|1]
//                   [--model-lock-fd FD] [--lock-fd FD]
//
// Locks (run_guard.hpp): nano-model.lock before the model is opened, then gpu.lock before card memory with --card;
// both held until the end. The owner's 8 GiB floor is checked before the run and every 56 records. The recording is
// checked as nano-expert-oracle checks it: meta.txt complete and naming this model file and size; experts.tsv lists
// 56 products per decode, rows in order, each decode ending at its listed offset, the total equal to meta.txt; every
// record header has the exact expected shape before anything is allocated, and names the bank the graph order puts
// there; the block-sum file holds exactly the matching headers and outputs. A --limit run checks only its records and
// ends with "T1 experts: LIMITED" and exit status 3, never PASS.
//
// DIR is a finished nano-oracle-rec folder (experts.bin: input, picks and plain output of every MUL_MAT_ID node, in
// the graph's order: for each routed block its up product, then its down product); FILE is nano-expert-oracle's
// answer for it (per record the header and the reference's block-sum output). For every record:
//   up    the recorded latent is coded (Strata's AVX2 coding) and multiplied by each picked expert's up matrix with
//         Strata's block-sum kernel, one input per weight read and three inputs per read; the sums must equal the
//         block-sum answer bit for bit
//   act   the activation of the recorded plain up output (tanh skipped for inputs not above zero, and tanh
//         everywhere) must equal the recorded input of the down product bit for bit
//   down  the recorded down input is coded and multiplied by the column-major sparse kernel and by the row-major
//         dense kernel; both must equal the block-sum answer
//   host  from the coded latent alone, run the plain AVX2 executor through both products. Compare raw up and
//         down with experts.bin and hidden codes with the coded recorded activation. Replay RmDense block-sum
//         down with those recorded codes via the half-resident interface (no card needed).
// With --card the same checks run on one card's kernels too (all picked experts in full slots of that card, homes
// with their real 16-bit numbers): k_up's sums, the codes k_up makes from them (against the host coding of the
// activated block-sum answer) and k_down's outputs. Expert matrices are read with pread and dropped from the page
// cache after use. The summary lists the expert numbers seen above 255 and whether 255, 256 and 511 occurred.
#include "experts.hpp"
#include "experts_cpu.hpp"
#include "expert_rec.hpp"
#include "model.hpp"
#include "run_guard.hpp"
#if defined(NANO_CARD)
#include "experts_card.hpp"
#endif

#include <fcntl.h>
#include <unistd.h>

#include <algorithm>
#include <cinttypes>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <memory>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

using namespace strata::nano;
using namespace strata::nano::xp;

namespace {

struct Record {
    ExpertHeader h;
    std::vector<float> in, out;
    std::vector<int32_t> ids;
};

// The exact shapes of an expert product of a span of `rows` rows: up input [768, 1, rows], down input
// [4096, 10, rows]; picks [10, rows]; outputs [4096 or 768, 10, rows]. Checked before any allocation.
void check_shape(const ExpertHeader& h, int expect_rows) {
    if (!std::memchr(h.weight, 0, sizeof h.weight)) throw std::runtime_error("unterminated expert bank name");
    const bool up = std::strstr(h.weight, "ffn_up_exps") != nullptr;
    const int64_t K = up ? kIn : kHid, M = up ? kHid : kIn, n1 = up ? 1 : kUsed, rows = expect_rows;
    const int64_t in[4] = {K, n1, rows, 1}, ids[4] = {kUsed, rows, 1, 1}, out[4] = {M, kUsed, rows, 1};
    if (h.rows != expect_rows ||
        std::memcmp(h.in_ne, in, sizeof in) != 0 || std::memcmp(h.ids_ne, ids, sizeof ids) != 0 || std::memcmp(h.out_ne, out, sizeof out) != 0)
        throw std::runtime_error(std::string("record of ") + std::string(h.weight, strnlen(h.weight, sizeof h.weight)) +
                                 " has another shape than a " + std::to_string(expect_rows) + "-row expert product");
}

// Reads one header; returns false at a clean end of file.
bool read_header(FILE* f, ExpertHeader& h) {
    const size_t got = std::fread(&h, 1, sizeof h, f);
    if (got == 0 && std::feof(f)) return false;
    if (got != sizeof h) throw std::runtime_error("truncated record header");
    return true;
}

// The body after a checked header: input and picks (recording) or nothing (block-sum answer), then the output.
void read_body(FILE* f, Record& r, bool full) {
    if (full) {
        r.in.resize(size_t(ne_count(r.h.in_ne)));
        r.ids.resize(size_t(ne_count(r.h.ids_ne)));
        if (std::fread(r.in.data(), 4, r.in.size(), f) != r.in.size() || std::fread(r.ids.data(), 4, r.ids.size(), f) != r.ids.size())
            throw std::runtime_error("truncated record");
    }
    r.out.resize(size_t(ne_count(r.h.out_ne)));
    if (std::fread(r.out.data(), 4, r.out.size(), f) != r.out.size()) throw std::runtime_error("truncated record output");
}

struct Group { int row, rows, count; uint64_t end; };

std::map<std::string, std::string> read_meta(const std::string& path) {
    std::ifstream in(path);
    if (!in) throw std::runtime_error("no " + path + ": the recording is not complete");
    std::map<std::string, std::string> m;
    std::string line;
    while (std::getline(in, line)) {
        const auto tab = line.find('\t');
        if (tab != std::string::npos) m[line.substr(0, tab)] = line.substr(tab + 1);
    }
    if (m["complete"] != "1") throw std::runtime_error(path + " does not mark the recording complete");
    return m;
}

std::vector<Group> read_groups(const std::string& path) {
    std::ifstream idx(path);
    if (!idx) throw std::runtime_error("no " + path);
    std::vector<Group> groups;
    std::string line;
    while (std::getline(idx, line)) {
        Group g{};
        unsigned long long end = 0;
        if (std::sscanf(line.c_str(), "%d\t%d\t%d\t%llu", &g.row, &g.rows, &g.count, &end) != 4 || g.count != 56 || g.rows < 1 || g.rows > 64)
            throw std::runtime_error("experts.tsv: a decode without 56 expert products: " + line);
        g.end = end;
        if (!groups.empty() && (g.row < groups.back().row + groups.back().rows || g.end <= groups.back().end))
            throw std::runtime_error("experts.tsv: decodes out of order: " + line);
        groups.push_back(g);
    }
    if (groups.empty()) throw std::runtime_error("experts.tsv is empty");
    return groups;
}

struct Reader {
    int fd;
    explicit Reader(const std::string& path) : fd(::open(path.c_str(), O_RDONLY | O_CLOEXEC)) {
        if (fd < 0) throw std::runtime_error("cannot open " + path);
    }
    ~Reader() { ::close(fd); }
    void read(uint64_t off, uint8_t* dst, size_t n) const {
        for (size_t got = 0; got < n;) {
            const ssize_t k = ::pread(fd, dst + got, n - got, off_t(off + got));
            if (k <= 0) throw std::runtime_error("short read of an expert matrix");
            got += size_t(k);
        }
        ::posix_fadvise(fd, off_t(off), off_t(n), POSIX_FADV_DONTNEED);
    }
};

struct Counts {
    uint64_t compared = 0, differ = 0;
    void add(const void* a, const void* b, size_t words) {
        for (size_t i = 0; i < words; ++i)
            differ += std::memcmp(static_cast<const char*>(a) + 4 * i, static_cast<const char*>(b) + 4 * i, 4) != 0;
        compared += words;
    }
};

}  // namespace

int main(int argc, char** argv) {
    std::string model_path, dir, bs_path;
    long limit = -1;
    int card_dev = -1, card_place = 0;
    const char *model_lock_fd = nullptr, *gpu_lock_fd = nullptr;
    for (int i = 1; i + 1 < argc; i += 2) {
        const std::string k = argv[i], v = argv[i + 1];
        if (k == "--model") model_path = v;
        else if (k == "--recording") dir = v;
        else if (k == "--blocksum") bs_path = v;
        else if (k == "--limit") limit = std::atol(v.c_str());
        else if (k == "--card") card_dev = std::atoi(v.c_str());
        else if (k == "--place") card_place = std::atoi(v.c_str());
        else if (k == "--model-lock-fd") model_lock_fd = argv[i + 1];
        else if (k == "--lock-fd") gpu_lock_fd = argv[i + 1];
        else { std::fprintf(stderr, "unknown option %s\n", k.c_str()); return 2; }
    }
    if (model_path.empty() || dir.empty() || bs_path.empty() || (card_place != 0 && card_place != 1) || limit == 0 || limit < -1) {
        std::fprintf(stderr, "usage: nano-experts-t1 --model GGUF --recording DIR --blocksum FILE [--limit N] [--card DEVICE --place 0|1]\n");
        return 2;
    }
#if !defined(NANO_CARD)
    if (card_dev >= 0) { std::fprintf(stderr, "nano-experts-t1: built without CUDA\n"); return 2; }
#endif
    try {
        // the recording first (no lock needed): meta, index, file sizes
        auto meta = read_meta(dir + "/meta.txt");
        const std::string records = dir + "/experts.bin";
        if (meta["model_file"] != std::filesystem::path(model_path).filename().string() ||
            meta["model_bytes"] != std::to_string(std::filesystem::file_size(model_path)))
            throw std::runtime_error("the recording was made with another model file (" + meta["model_file"] + ")");
        const long want_records = std::atol(meta["expert_records"].c_str());
        if (want_records <= 0 || std::to_string(std::filesystem::file_size(records)) != meta["expert_bytes"])
            throw std::runtime_error("experts.bin does not match meta.txt");
        const std::vector<Group> groups = read_groups(dir + "/experts.tsv");
        long listed = 0;
        int max_rows = 0;
        for (const Group& g : groups) { listed += g.count; max_rows = std::max(max_rows, g.rows); }
        if (listed != want_records || std::to_string(groups.back().end) != meta["expert_bytes"])
            throw std::runtime_error("experts.tsv does not add up to meta.txt");
        uint64_t want_bs = 0;   // the block-sum answer: per record the header and the output (sizes from the index)
        for (const Group& g : groups)
            want_bs += uint64_t(28) * (2 * sizeof(ExpertHeader) + uint64_t(g.rows) * kUsed * (kHid + kIn) * 4);
        if (std::filesystem::file_size(bs_path) != want_bs)
            throw std::runtime_error("the block-sum answer has " + std::to_string(std::filesystem::file_size(bs_path)) +
                                     " bytes, the recording's index asks for " + std::to_string(want_bs));

        testing::RuntimeLock model_lock("nano-model.lock", model_lock_fd);   // before the model is mapped
        // Hold one up/down pair of banks for the selected IDs only. Include raw captures, masks and codes.
        const uint64_t scratch = (64ull << 20) + uint64_t(max_rows) * kUsed * (2 * kMatrixBytes + (192ull << 10));
        testing::require_floor(nullptr, scratch + kDefaultReserve - testing::kFloor, "at admission (12 GiB reserve)");
        Model model(model_path);
        std::vector<std::string> order;   // bank names of one decode, in the graph's order
        for (const Block& bl : model.blocks())
            if (bl.ffn == Ffn::Routed) { order.push_back(bl.up_exps->name); order.push_back(bl.down_exps->name); }
        if (order.size() != 56) throw std::runtime_error("the model does not have 28 routed blocks");
        Reader rd(model_path);
        FILE* fr = std::fopen(records.c_str(), "rb");
        FILE* fb = std::fopen(bs_path.c_str(), "rb");
        if (!fr || !fb) throw std::runtime_error("cannot open the recording or the block-sum answer");
#if defined(NANO_CARD)
        const int kMaxRows = std::max(1, max_rows);
        std::unique_ptr<testing::RuntimeLock> gpu_lock;   // declared before the card: released after its memory
        std::unique_ptr<card::Card> card;
        if (card_dev >= 0) {
            gpu_lock = std::make_unique<testing::RuntimeLock>("gpu.lock", gpu_lock_fd);
            card = std::make_unique<card::Card>(card_dev, card_place, kUsed * kMaxRows, 0, kMaxRows);
        }
#endif
        Counts up_host, up3_host, act_skip, act_full, down_cm, down_rm, up_card, code_card, down_card;
        Counts plain_up, plain_codes, plain_down, dense_down;
        const auto plain = cpu::Options::plain_avx2();
        cpu::Options dense;
        dense.down = cpu::Down::RmDense;
        cpu::CpuExperts host(0, true);  // no spinning workers during disk reads
        const Placement all_host = Placement::all_host(28);
        Placement half(28);
        for (int i = 0; i < 28; ++i)
            for (int e = 0; e < kExperts; ++e) half.set(i, e, make_home(Place::Half, e));
        std::map<int32_t, std::vector<uint8_t>> up_mats;
        std::vector<BlockQ8> latent;
        std::vector<int32_t> up_ids;
        std::set<int> high;
        bool seen255 = false, seen256 = false, seen511 = false;
        long n = 0;
        Record r, b;
        std::vector<uint8_t> cm(kMatrixBytes);
        std::vector<float> prev_plain_up;
        std::string prev_up_bank;
        while (limit < 0 || n < limit) {
            if (!read_header(fr, r.h)) break;
            if (size_t(n / 56) >= groups.size()) throw std::runtime_error("more records than experts.tsv lists");
            const Group& g = groups[size_t(n / 56)];
            if (r.h.row != g.row || order[size_t(n % 56)] != std::string(r.h.weight, strnlen(r.h.weight, sizeof r.h.weight)))
                throw std::runtime_error("record " + std::to_string(n) + " is not the product experts.tsv and the graph order put there");
            check_shape(r.h, g.rows);
            if (!read_header(fb, b.h)) throw std::runtime_error("the block-sum answer ends early");
            if (std::memcmp(&r.h, &b.h, sizeof r.h) != 0) throw std::runtime_error("record " + std::to_string(n) + ": headers differ");
            if (n % 56 == 0) testing::require_floor(&model, scratch, "before a decode");
            read_body(fr, r, true);
            read_body(fb, b, false);
            if (n % 56 == 55 && uint64_t(std::ftell(fr)) != g.end)
                throw std::runtime_error("the records of row " + std::to_string(g.row) + " do not end at the listed offset");
            const Tensor* bank = model.find(r.h.weight);
            if (!bank || bank->type != kMXFP4) throw std::runtime_error(std::string("not an MXFP4 bank: ") + r.h.weight);
            const bool is_up = std::strstr(r.h.weight, "ffn_up_exps") != nullptr;
            const int K = int(r.h.in_ne[0]), rows = int(r.h.ids_ne[1]);
            const bool bcast = r.h.in_ne[1] == 1;
            for (int32_t e : r.ids) {
                if (e < 0 || e >= kExperts) throw std::runtime_error("pick outside the bank");
                if (e > 255) high.insert(e);
                seen255 |= e == 255;
                seen256 |= e == 256;
                seen511 |= e == 511;
            }
            std::map<int32_t, std::vector<uint8_t>> mats;
            for (int32_t e : r.ids)
                if (!mats.count(e)) {
                    auto& m = mats[e];
                    m.resize(kMatrixBytes);
                    rd.read(Model::expert_offset(*bank, e), m.data(), kMatrixBytes);
                }
            const int pairs = rows * kUsed;
            auto input = [&](int t, int k) {
                return r.in.data() + (size_t(t) * size_t(r.h.in_ne[1]) + size_t(bcast ? 0 : k)) * size_t(K);
            };
#if defined(NANO_CARD)
            if (card) {
                if (rows > kMaxRows) throw std::runtime_error("span wider than the card test's slots");
                std::vector<Home> homes(kExperts, make_home(Place::Host));
                int slot = 0;
                for (auto& [e, m] : mats) {
                    homes[size_t(e)] = make_home(card_place ? Place::Card1 : Place::Card0, slot);
                    card->upload_full(slot++, is_up ? m.data() : nullptr, is_up ? nullptr : m.data());
                }
                card->set_homes(homes.data());
            }
#endif
            if (is_up) {
                std::vector<BlockQ8> x(size_t(rows) * kInBlocks);
                for (int t = 0; t < rows; ++t) cpu::quantize_q8_0(input(t, 0), x.data() + size_t(t) * kInBlocks, nullptr, kInBlocks);
                std::vector<float> o(kHid);
                for (int t = 0; t < rows; ++t)
                    for (int k = 0; k < kUsed; ++k) {
                        const BlockQ8* xp[1] = {x.data() + size_t(t) * kInBlocks};
                        float* op[1] = {o.data()};
                        cpu::up_bs<1, cpu::Int::Vnni>(mats[r.ids[size_t(t) * kUsed + size_t(k)]].data(), 0, kHid, xp, op);
                        up_host.add(o.data(), b.out.data() + (size_t(t) * kUsed + size_t(k)) * kHid, kHid);
                    }
                {   // three inputs over one weight read: ranks 0, 1, 2 of row 0 each with its own matrix would not share,
                    // so the three inputs are row 0's latent against the matrices of ranks 0..2 in turn (NR = 3, same input)
                    std::vector<float> o3[3];
                    float* op[3];
                    const BlockQ8* xp[3];
                    for (int k = 0; k < 3; ++k) { o3[k].resize(kHid); op[k] = o3[k].data(); xp[k] = x.data(); }
                    for (int k = 0; k < 3; ++k) {
                        cpu::up_bs<3, cpu::Int::Signed>(mats[r.ids[size_t(k)]].data(), 0, kHid, xp, op);
                        for (int j = 0; j < 3; ++j) up3_host.add(o3[j].data(), b.out.data() + size_t(k) * kHid, kHid);
                    }
                }
                prev_plain_up = r.out;
                prev_up_bank = r.h.weight;
#if defined(NANO_CARD)
                if (card) {
                    std::vector<BlockQ8> hid(size_t(pairs) * kHidBlocks);
                    std::vector<float> dump(size_t(pairs) * kHid);
                    card->experts(r.ids.data(), rows, x.data(), hid.data(), nullptr, nullptr, dump.data());
                    up_card.add(dump.data(), b.out.data(), size_t(pairs) * kHid);
                    std::vector<float> a(kHid);
                    std::vector<BlockQ8> c(kHidBlocks);
                    for (int p = 0; p < pairs; ++p) {
                        std::memcpy(a.data(), b.out.data() + size_t(p) * kHid, kHid * 4);
                        cpu::activate<cpu::Act::Skip>(a.data(), kHid);
                        cpu::quantize_q8_0(a.data(), c.data(), nullptr, kHidBlocks);
                        static_assert(kHidCodeBytes % 4 == 0);
                        code_card.add(hid.data() + size_t(p) * kHidBlocks, c.data(), kHidCodeBytes / 4);
                    }
                }
#endif
                up_ids = r.ids;
                up_mats = std::move(mats);
                latent = std::move(x);
            } else {
                std::string want = prev_up_bank;
                const auto pos = want.find("ffn_up_exps");
                if (pos == std::string::npos || want.replace(pos, 11, "ffn_down_exps") != r.h.weight)
                    throw std::runtime_error("record " + std::to_string(n) + ": a down product without its up product before it");
                if (prev_plain_up.size() != r.in.size()) throw std::runtime_error("activation shapes differ");
                if (up_ids != r.ids) throw std::runtime_error("up and down picks differ at record " + std::to_string(n));
                std::vector<float> a = prev_plain_up, f = prev_plain_up;
                cpu::activate<cpu::Act::Skip>(a.data(), int(a.size()));
                cpu::activate<cpu::Act::Full>(f.data(), int(f.size()));
                act_skip.add(a.data(), r.in.data(), a.size());
                act_full.add(f.data(), r.in.data(), f.size());
                std::vector<BlockQ8> codes(size_t(pairs) * kHidBlocks);
                std::vector<uint32_t> nz(size_t(pairs) * kHidBlocks);
                for (int t = 0; t < rows; ++t)
                    for (int k = 0; k < kUsed; ++k) {
                        const size_t p = size_t(t) * kUsed + size_t(k);
                        cpu::quantize_q8_0(input(t, k), codes.data() + p * kHidBlocks, nz.data() + p * kHidBlocks, kHidBlocks);
                    }
                const int block = int(n % 56) / 2;
                HostTier tier(28);
                for (const auto& [e, m] : mats) {
                    tier.up[tier.at(block, e)] = up_mats.at(e).data();
                    tier.down_rm[tier.at(block, e)] = m.data();
                }
                std::vector<float> raw(prev_plain_up.size()), result(r.out.size());
                std::vector<BlockQ8> hid(codes.size());
                host.run(assign(all_host, block, r.ids.data(), rows), tier, block, rows, latent.data(), nullptr,
                         result.data(), hid.data(), plain, raw.data());
                plain_up.add(raw.data(), prev_plain_up.data(), raw.size());
                plain_codes.add(hid.data(), codes.data(), size_t(pairs) * kHidCodeBytes / 4);
                plain_down.add(result.data(), r.out.data(), result.size());
                // The independent block-sum down answer consumes the recording's plain activation.
                host.run(assign(half, block, r.ids.data(), rows), tier, block, rows, nullptr, codes.data(),
                         result.data(), nullptr, dense);
                dense_down.add(result.data(), b.out.data(), result.size());
                up_mats.clear();
                std::vector<float> o(kIn);
                for (int p = 0; p < pairs; ++p) {
                    const auto& m = mats[r.ids[size_t(p)]];
                    const BlockQ8* ap[1] = {codes.data() + size_t(p) * kHidBlocks};
                    const uint32_t* np[1] = {nz.data() + size_t(p) * kHidBlocks};
                    float* op[1] = {o.data()};
                    cpu::cm_from_rm(m.data(), cm.data());
                    cpu::down_cm_bs<1, cpu::Int::Vnni>(cm.data(), 0, cpu::kTiles, ap, np, op);
                    down_cm.add(o.data(), b.out.data() + size_t(p) * kIn, kIn);
                    cpu::down_rm_bs<1, cpu::Int::Signed, false>(m.data(), 0, kIn, ap, np, op);
                    down_rm.add(o.data(), b.out.data() + size_t(p) * kIn, kIn);
                }
#if defined(NANO_CARD)
                if (card) {
                    std::vector<float> out(size_t(pairs) * kIn);
                    card->down(r.ids.data(), rows, codes.data(), out.data());
                    down_card.add(out.data(), b.out.data(), size_t(pairs) * kIn);
                }
#endif
            }
            ++n;
            if (n % 112 == 0) std::fprintf(stderr, "%ld records\n", n);
        }
        const bool limited = limit >= 0 && n < want_records;
        if (!limited && (n != want_records || std::fgetc(fr) != EOF || std::fgetc(fb) != EOF))
            throw std::runtime_error("read " + std::to_string(n) + " records, meta.txt lists " + std::to_string(want_records));
        std::fclose(fr);
        std::fclose(fb);
        auto line = [](const char* what, const Counts& c) {
            std::printf("  %-40s %12" PRIu64 " values, %" PRIu64 " differ\n", what, c.compared, c.differ);
            return c.differ == 0 && c.compared > 0;
        };
        std::printf("%srecords %ld of %ld (%s)\n", limited ? "LIMITED (--limit): " : "", n, want_records, dir.c_str());
        bool ok = true;
        ok &= line("up, block-sum, 1 input per read", up_host);
        ok &= line("up, block-sum, 3 inputs per read", up3_host);
        ok &= line("activation, tanh only above zero", act_skip);
        ok &= line("activation, tanh everywhere", act_full);
        ok &= line("down, column-major sparse", down_cm);
        ok &= line("down, row-major dense", down_rm);
        ok &= line("executor plain AVX2 up", plain_up);
        ok &= line("executor plain hidden codes (words)", plain_codes);
        ok &= line("executor plain AVX2 down", plain_down);
        ok &= line("executor RmDense block-sum down", dense_down);
        if (card_dev >= 0) {
            std::printf("  card: device %d as place Card%d\n", card_dev, card_place);
            ok &= line("card up sums", up_card);
            ok &= line("card hidden codes (vs host coding)", code_card);
            ok &= line("card down", down_card);
        }
        std::printf("  expert numbers above 255 seen: %zu distinct; 255 %s, 256 %s, 511 %s\n", high.size(), seen255 ? "yes" : "no",
                    seen256 ? "yes" : "no", seen511 ? "yes" : "no");
        if (!ok) { std::printf("T1 experts: FAIL\n"); return 1; }
        if (limited) { std::printf("T1 experts: LIMITED (no differences in %ld of %ld records; not a T1 pass)\n", n, want_records); return 3; }
        std::printf("T1 experts: PASS\n");
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "nano-experts-t1: %s\n", e.what());
        return 1;
    }
}
