// nano-expert-oracle: the expert oracle of plan 4.2 for Mistral 5 Nano.
//
//   nano-expert-oracle --model GGUF --recording DIR --out FILE [--limit N]
//
// DIR is a finished nano-oracle-rec folder: meta.txt must say complete, name the same model file and size, and give
// the record count and bytes that experts.bin holds; experts.tsv must list 56 products for every decode. An empty or
// truncated file, a missing marker or another count is refused. --limit N replays only the first N records (a smoke
// test; the counts are then not checked and the summary says so).
//
// For every expert record of the whole-model oracle (nano-oracle-rec, format expert_rec.hpp) it loads the picked
// experts of that bank from the GGUF into a small bank and runs the reference's own MUL_MAT_ID twice on the recorded
// input, one thread:
//   plain      the bank in an ordinary CPU buffer: the arithmetic of the whole-model oracle, so its output must equal
//              the recorded output bit for bit (this proves the replay feeds the kernel what the model fed it);
//   block-sum  the bank in the CPU library's CPU_REPACK buffer: the reference's block-sum kernel, which production
//              uses (plan item 3). The kernel is asserted: the buffer type is CPU_REPACK, the bank carries the repack
//              traits, the CPU has AVX2 and the bank's rows are a multiple of 8, which selects mxfp4_8x8_q8_0
//              (ggml-cpu/repack.cpp, ggml_repack_get_optimal_repack_type).
// FILE receives, per record, the ExpertHeader and the block-sum output (f32, the recorded output's shape): T1's
// expected values for Strata's block-sum kernels. It is written as FILE.tmp and renamed only after every record
// passed and every write and the close succeeded. Links the reference's CPU-only build only.
//
// Evidence that the block-sum kernel ran, not only that it would be chosen: the CPU library logs "repack tensor ...
// with mxfp4_8x8" when it repacks a bank for that kernel; every repack arm must produce exactly one such line, and
// over the run the block-sum outputs must differ from the plain ones (a silent fallback to plain would give none).
// The records are checked against experts.tsv: each decode's 56 products in the graph's order (for every routed
// block, its up bank, then its down bank), with the decode's row and width, ending at the listed byte offset.
// Expert bytes are read with pread (no growing mapping), and the owner's 8 GiB floor is checked between records.
#include "expert_rec.hpp"
#include "model.hpp"

#include <ggml-alloc.h>
#include <ggml-backend.h>
#include <ggml-cpu.h>
#include <ggml.h>

#include <atomic>
#include <cinttypes>
#include <cstdio>
#include <fcntl.h>
#include <unistd.h>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <cstdlib>
#include <cstring>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

using namespace strata::nano;

namespace {

struct Record {
    ExpertHeader h;
    std::vector<float> in, out;
    std::vector<int32_t> ids;
};

bool read_record(FILE* f, Record& r) {
    const size_t got = std::fread(&r.h, 1, sizeof r.h, f);
    if (got == 0 && std::feof(f)) return false;
    if (got != sizeof r.h) throw std::runtime_error("truncated expert record header");
    for (int i = 0; i < 4; ++i)
        if (r.h.in_ne[i] < 1 || r.h.ids_ne[i] < 1 || r.h.out_ne[i] < 1 || r.h.in_ne[i] > (1 << 20) || r.h.out_ne[i] > (1 << 20))
            throw std::runtime_error("expert record header with an impossible shape");
    r.in.resize(size_t(ne_count(r.h.in_ne)));
    r.ids.resize(size_t(ne_count(r.h.ids_ne)));
    r.out.resize(size_t(ne_count(r.h.out_ne)));
    if (std::fread(r.in.data(), 4, r.in.size(), f) != r.in.size() || std::fread(r.ids.data(), 4, r.ids.size(), f) != r.ids.size() ||
        std::fread(r.out.data(), 4, r.out.size(), f) != r.out.size())
        throw std::runtime_error("truncated expert record");
    return true;
}

// Runs MUL_MAT_ID with the bank in `buft`; returns the output and, for the repack arm, asserts the kernel.
std::atomic<long> g_kernel_lines{0};
void log_cb(ggml_log_level, const char* text, void*) {
    if (std::strstr(text, "repack tensor") && std::strstr(text, "with mxfp4_8x8")) ++g_kernel_lines;
}

long untouched_mib() {
    std::ifstream in("/proc/meminfo");
    std::string k;
    long v = -1;
    while (in >> k) {
        if (k == "MemAvailable:") { in >> v; break; }
        std::getline(in, k);
    }
    std::ifstream st("/proc/self/status");
    long file = -1;
    while (st >> k) {
        if (k == "RssFile:") { st >> file; break; }
        std::getline(st, k);
    }
    if (v < 0 || file < 0) throw std::runtime_error("no memory sample");
    return (v - file) / 1024;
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

std::vector<float> run(ggml_backend_t cpu, ggml_backend_buffer_type_t buft, bool repack, const Record& r,
                       const std::vector<uint8_t>& bank_bytes, int64_t k, int64_t m, int64_t n_sel,
                       const std::vector<int32_t>& ids) {
    ggml_init_params wp{ggml_tensor_overhead() * 2, nullptr, true};
    ggml_context* cw = ggml_init(wp);
    ggml_tensor* w = ggml_new_tensor_3d(cw, GGML_TYPE_MXFP4, k, m, n_sel);
    ggml_backend_buffer_t wb = ggml_backend_alloc_ctx_tensors_from_buft(cw, buft);
    if (!wb) throw std::runtime_error("cannot allocate the bank");
    ggml_backend_tensor_set(w, bank_bytes.data(), 0, bank_bytes.size());
    if (repack) {
        if (std::strcmp(ggml_backend_buft_name(ggml_backend_buffer_get_type(w->buffer)), "CPU_REPACK") != 0 || !w->extra ||
            !ggml_cpu_has_avx2() || m % 8 != 0)
            throw std::runtime_error("the block-sum kernel mxfp4_8x8_q8_0 is not the one that would run");
    }

    ggml_init_params cp{ggml_tensor_overhead() * 8 + ggml_graph_overhead(), nullptr, true};
    ggml_context* cc = ggml_init(cp);
    ggml_tensor* in = ggml_new_tensor_4d(cc, GGML_TYPE_F32, r.h.in_ne[0], r.h.in_ne[1], r.h.in_ne[2], r.h.in_ne[3]);
    ggml_tensor* id = ggml_new_tensor_2d(cc, GGML_TYPE_I32, r.h.ids_ne[0], r.h.ids_ne[1]);
    ggml_set_input(in);
    ggml_set_input(id);
    ggml_tensor* out = ggml_mul_mat_id(cc, w, in, id);
    ggml_set_output(out);
    ggml_cgraph* gf = ggml_new_graph(cc);
    ggml_build_forward_expand(gf, out);
    for (int i = 0; i < 4; ++i)
        if (out->ne[i] != r.h.out_ne[i]) throw std::runtime_error("replayed output has another shape than the recorded one");
    ggml_gallocr_t ga = ggml_gallocr_new(ggml_backend_cpu_buffer_type());
    if (!ggml_gallocr_alloc_graph(ga, gf)) throw std::runtime_error("graph allocation failed");
    ggml_backend_tensor_set(in, r.in.data(), 0, r.in.size() * 4);
    ggml_backend_tensor_set(id, ids.data(), 0, ids.size() * 4);
    if (ggml_backend_graph_compute(cpu, gf) != GGML_STATUS_SUCCESS) throw std::runtime_error("compute failed");
    std::vector<float> res(r.out.size());
    ggml_backend_tensor_get(out, res.data(), 0, res.size() * 4);
    ggml_gallocr_free(ga);
    ggml_free(cc);
    ggml_backend_buffer_free(wb);
    ggml_free(cw);
    return res;
}

}  // namespace

int main(int argc, char** argv) {
    std::string model_path, dir, out_path;
    long limit = -1;
    for (int i = 1; i + 1 < argc; i += 2) {
        const std::string k = argv[i], v = argv[i + 1];
        if (k == "--model") model_path = v;
        else if (k == "--recording") dir = v;
        else if (k == "--out") out_path = v;
        else if (k == "--limit") limit = std::atol(v.c_str());
        else { std::fprintf(stderr, "unknown option %s\n", k.c_str()); return 2; }
    }
    if (model_path.empty() || dir.empty() || out_path.empty()) {
        std::fprintf(stderr, "usage: nano-expert-oracle --model GGUF --recording DIR --out FILE [--limit N]\n");
        return 2;
    }
    try {
        auto meta = read_meta(dir + "/meta.txt");
        const std::string records = dir + "/experts.bin";
        if (meta["model_file"] != std::filesystem::path(model_path).filename().string() ||
            meta["model_bytes"] != std::to_string(std::filesystem::file_size(model_path)))
            throw std::runtime_error("the recording was made with another model file (" + meta["model_file"] + ")");
        const long want_records = std::atol(meta["expert_records"].c_str());
        if (want_records <= 0) throw std::runtime_error("the recording holds no expert records");
        if (std::to_string(std::filesystem::file_size(records)) != meta["expert_bytes"])
            throw std::runtime_error("experts.bin has another size than meta.txt records");
        std::vector<Group> groups;
        {
            std::ifstream idx(dir + "/experts.tsv");
            std::string line;
            long sum = 0;
            while (std::getline(idx, line)) {
                Group g{};
                unsigned long long end = 0;
                if (std::sscanf(line.c_str(), "%d\t%d\t%d\t%llu", &g.row, &g.rows, &g.count, &end) != 4 || g.count != 56 || g.rows < 1)
                    throw std::runtime_error("experts.tsv: a decode without 56 expert products: " + line);
                g.end = end;
                if (!groups.empty() && (g.row < groups.back().row + groups.back().rows || g.end <= groups.back().end))
                    throw std::runtime_error("experts.tsv: decodes out of order: " + line);
                groups.push_back(g);
                sum += g.count;
            }
            if (sum != want_records || groups.empty() || std::to_string(groups.back().end) != meta["expert_bytes"])
                throw std::runtime_error("experts.tsv does not add up to meta.txt");
        }
        std::printf("recording %s: recorder %s, %ld expert records, untouched low %s MiB, floor breaches %s\n", dir.c_str(),
                    meta["recorder_commit"].c_str(), want_records, meta["untouched_low_mib"].c_str(), meta["floor_breaches"].c_str());
        Model model(model_path);
        std::vector<std::string> order;                     // bank names of one decode, in the graph's order
        for (const Block& b : model.blocks())
            if (b.ffn == Ffn::Routed) { order.push_back(b.up_exps->name); order.push_back(b.down_exps->name); }
        if (order.size() != 56) throw std::runtime_error("the model does not have 28 routed blocks");
        const int fd = ::open(model_path.c_str(), O_RDONLY | O_CLOEXEC);
        if (fd < 0) throw std::runtime_error("cannot open the model");
        ggml_log_set(log_cb, nullptr);
        ggml_backend_t cpu = ggml_backend_cpu_init();
        ggml_backend_cpu_set_n_threads(cpu, 1);
        ggml_backend_dev_t dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
        auto get = (ggml_backend_dev_get_extra_bufts_t) ggml_backend_reg_get_proc_address(ggml_backend_dev_backend_reg(dev),
                                                                                          "ggml_backend_dev_get_extra_bufts");
        ggml_backend_buffer_type_t repack = nullptr;
        for (ggml_backend_buffer_type_t* p = get ? get(dev) : nullptr; p && *p; ++p)
            if (!std::strcmp(ggml_backend_buft_name(*p), "CPU_REPACK")) repack = *p;
        if (!repack) throw std::runtime_error("the CPU library offers no CPU_REPACK buffer type");

        const std::string tmp = out_path + ".tmp";
        FILE* f = std::fopen(records.c_str(), "rb");
        FILE* o = std::fopen(tmp.c_str(), "wb");
        if (!f || !o) throw std::runtime_error("cannot open the record or output file");
        Record r;
        long n = 0, plain_equal = 0, blocksum_equal_plain = 0;
        uint64_t elements = 0, differ = 0;
        long repack_arms = 0;
        while ((limit < 0 || n < limit) && read_record(f, r)) {
            if (size_t(n / 56) >= groups.size()) throw std::runtime_error("more records than experts.tsv lists");
            const Group& g = groups[size_t(n / 56)];
            if (r.h.row != g.row || r.h.rows != g.rows || order[size_t(n % 56)] != r.h.weight)
                throw std::runtime_error("record " + std::to_string(n) + " (" + r.h.weight + ", row " + std::to_string(r.h.row) +
                                         ") is not the product experts.tsv and the graph order put there");
            if (n % 56 == 55 && uint64_t(std::ftell(f)) != g.end)
                throw std::runtime_error("the records of row " + std::to_string(g.row) + " do not end at the listed offset");
            if (n % 64 == 0 && untouched_mib() < 8 * 1024) throw std::runtime_error("memory floor: under 8 GiB untouched");
            const Tensor* bank = model.find(r.h.weight);
            if (!bank || bank->type != GGML_TYPE_MXFP4) throw std::runtime_error(std::string("not an MXFP4 bank: ") + r.h.weight);
            const int64_t k = int64_t(bank->shape[0]), m = int64_t(bank->shape[1]);
            const uint64_t matrix = uint64_t(k) * uint64_t(m) / 32 * 17;
            std::map<int32_t, int32_t> slot;
            for (int32_t e : r.ids) {
                if (e < 0 || e >= Dims::experts) throw std::runtime_error("pick outside the bank");
                slot.emplace(e, 0);
            }
            int32_t s = 0;
            std::vector<uint8_t> bytes(slot.size() * matrix);
            for (auto& [e, idx] : slot) {
                idx = s;
                const uint64_t off = Model::expert_offset(*bank, e);
                for (uint64_t got = 0; got < matrix;) {
                    const ssize_t k2 = ::pread(fd, bytes.data() + size_t(s) * matrix + got, matrix - got, off_t(off + got));
                    if (k2 <= 0) throw std::runtime_error("short read of an expert");
                    got += uint64_t(k2);
                }
                ++s;
            }
            std::vector<int32_t> ids(r.ids.size());
            for (size_t i = 0; i < ids.size(); ++i) ids[i] = slot[r.ids[i]];
            const auto plain = run(cpu, ggml_backend_cpu_buffer_type(), false, r, bytes, k, m, s, ids);
            const long lines_before = g_kernel_lines.load();
            const auto bsum = run(cpu, repack, true, r, bytes, k, m, s, ids);
            ++repack_arms;
            if (g_kernel_lines.load() != lines_before + 1)
                throw std::runtime_error("the CPU library did not report repacking this bank for mxfp4_8x8");
            const bool pe = std::memcmp(plain.data(), r.out.data(), plain.size() * 4) == 0;
            plain_equal += pe;
            if (!pe) std::fprintf(stderr, "record %ld (%s row %d): the plain replay differs from the recording\n", n, r.h.weight, r.h.row);
            uint64_t d = 0;
            for (size_t i = 0; i < bsum.size(); ++i) d += std::memcmp(&bsum[i], &plain[i], 4) != 0;
            blocksum_equal_plain += d == 0;
            differ += d;
            elements += bsum.size();
            if (std::fwrite(&r.h, sizeof r.h, 1, o) != 1 || std::fwrite(bsum.data(), 4, bsum.size(), o) != bsum.size())
                throw std::runtime_error("writing the block-sum output failed");
            ++n;
        }
        std::fclose(f);
        ::close(fd);
        ggml_backend_free(cpu);
        if (std::fflush(o) != 0 || std::ferror(o) || std::fclose(o) != 0) throw std::runtime_error("closing the output failed");
        if (limit < 0 && n != want_records) throw std::runtime_error("read another number of records than meta.txt gives");
        if (n == 0 || repack_arms != n || g_kernel_lines.load() != n || differ == 0)
            throw std::runtime_error("no evidence that the block-sum kernel ran (repack lines " + std::to_string(g_kernel_lines.load()) +
                                     ", differing outputs " + std::to_string(differ) + ")");
        if (plain_equal != n) throw std::runtime_error("a plain replay differs from the recording; no output published");
        std::printf("%srecords %ld: plain replay equals the recording in %ld; block-sum equals plain in %ld records, "
                    "%llu of %llu outputs differ (block-sum is another arithmetic; for information)\n",
                    limit < 0 ? "" : "SMOKE TEST (--limit, counts not checked): ", n, plain_equal,
                    blocksum_equal_plain, (unsigned long long) differ, (unsigned long long) elements);
        std::filesystem::rename(tmp, limit < 0 ? out_path : out_path + ".smoke");   // a smoke test never takes the real name
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "nano-expert-oracle: %s\n", e.what());
        return 1;
    }
}
