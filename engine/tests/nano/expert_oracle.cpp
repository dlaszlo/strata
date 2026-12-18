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
// expected values for Strata's block-sum kernels. Links the reference's CPU-only build only.
#include "expert_rec.hpp"
#include "model.hpp"

#include <ggml-alloc.h>
#include <ggml-backend.h>
#include <ggml-cpu.h>
#include <ggml.h>

#include <cinttypes>
#include <cstdio>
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
        {
            std::ifstream idx(dir + "/experts.tsv");
            std::string line;
            long rows = 0, sum = 0;
            while (std::getline(idx, line)) {
                int row = 0, n = 0, count = 0;
                if (std::sscanf(line.c_str(), "%d\t%d\t%d", &row, &n, &count) != 3 || count != 56)
                    throw std::runtime_error("experts.tsv: a decode without 56 expert products: " + line);
                ++rows;
                sum += count;
            }
            if (sum != want_records || rows == 0) throw std::runtime_error("experts.tsv does not add up to meta.txt");
        }
        std::printf("recording %s: recorder %s, %ld expert records, untouched low %s MiB, floor breaches %s\n", dir.c_str(),
                    meta["recorder_commit"].c_str(), want_records, meta["untouched_low_mib"].c_str(), meta["floor_breaches"].c_str());
        Model model(model_path);
        ggml_backend_t cpu = ggml_backend_cpu_init();
        ggml_backend_cpu_set_n_threads(cpu, 1);
        ggml_backend_dev_t dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
        auto get = (ggml_backend_dev_get_extra_bufts_t) ggml_backend_reg_get_proc_address(ggml_backend_dev_backend_reg(dev),
                                                                                          "ggml_backend_dev_get_extra_bufts");
        ggml_backend_buffer_type_t repack = nullptr;
        for (ggml_backend_buffer_type_t* p = get ? get(dev) : nullptr; p && *p; ++p)
            if (!std::strcmp(ggml_backend_buft_name(*p), "CPU_REPACK")) repack = *p;
        if (!repack) throw std::runtime_error("the CPU library offers no CPU_REPACK buffer type");

        FILE* f = std::fopen(records.c_str(), "rb");
        FILE* o = std::fopen(out_path.c_str(), "wb");
        if (!f || !o) throw std::runtime_error("cannot open the record or output file");
        Record r;
        long n = 0, plain_equal = 0, blocksum_equal_plain = 0;
        uint64_t elements = 0, differ = 0;
        while ((limit < 0 || n < limit) && read_record(f, r)) {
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
                std::memcpy(bytes.data() + size_t(s) * matrix, model.data(*bank) + uint64_t(e) * matrix, matrix);
                ++s;
            }
            std::vector<int32_t> ids(r.ids.size());
            for (size_t i = 0; i < ids.size(); ++i) ids[i] = slot[r.ids[i]];
            const auto plain = run(cpu, ggml_backend_cpu_buffer_type(), false, r, bytes, k, m, s, ids);
            const auto bsum = run(cpu, repack, true, r, bytes, k, m, s, ids);
            const bool pe = std::memcmp(plain.data(), r.out.data(), plain.size() * 4) == 0;
            plain_equal += pe;
            if (!pe) std::fprintf(stderr, "record %ld (%s row %d): the plain replay differs from the recording\n", n, r.h.weight, r.h.row);
            uint64_t d = 0;
            for (size_t i = 0; i < bsum.size(); ++i) d += std::memcmp(&bsum[i], &plain[i], 4) != 0;
            blocksum_equal_plain += d == 0;
            differ += d;
            elements += bsum.size();
            std::fwrite(&r.h, sizeof r.h, 1, o);
            std::fwrite(bsum.data(), 4, bsum.size(), o);
            ++n;
        }
        std::fclose(f);
        std::fclose(o);
        ggml_backend_free(cpu);
        if (limit < 0 && n != want_records) throw std::runtime_error("read another number of records than meta.txt gives");
        std::printf("%srecords %ld: plain replay equals the recording in %ld; block-sum equals plain in %ld records, "
                    "%llu of %llu outputs differ (block-sum is another arithmetic; for information)\n",
                    limit < 0 ? "" : "SMOKE TEST (--limit, counts not checked): ", n, plain_equal,
                    blocksum_equal_plain, (unsigned long long) differ, (unsigned long long) elements);
        return plain_equal == n ? 0 : 1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "nano-expert-oracle: %s\n", e.what());
        return 1;
    }
}
