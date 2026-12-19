// Separate binaries for the CPU-only oracle and the CUDA reference. See accept.py.
#include "accept.hpp"
#include "llama.h"
#include "ggml-cpu.h"
#include "ggml-backend.h"
#include <map>
#include <memory>

namespace {
using namespace acceptance;
#ifdef NANO_ACCEPT_CPU
constexpr bool cpu = true;
#else
constexpr bool cpu = false;
#endif

struct Capture {
    std::map<int, std::array<int32_t, ranks>> blocks;
    bool bad = false;
    static bool eval(ggml_tensor* t, bool ask, void* data) {
        auto& self = *static_cast<Capture*>(data);
        int il = -1;
        if (std::sscanf(t->name, "ffn_moe_topk-%d", &il) != 1) return false;
        if (ask) return true;
        if (il < 0 || il >= 40 || self.blocks.count(il) || t->type != GGML_TYPE_I32 ||
            t->ne[0] != ranks || ggml_nelements(t) != ranks || t->nb[0] != 4) {
            self.bad = true;
            return false;
        }
        // One token. The rank axis is contiguous even for a view of the sort.
        ggml_backend_tensor_get(t, self.blocks[il].data(), 0, ranks * sizeof(int32_t));
        return true;
    }
    Routes done() {
        check(!bad && blocks.size() == routed, "reference route trace incomplete");
        Routes row;
        int i = 0;
        for (auto& entry : blocks) row.put(i++, entry.second.data());
        blocks.clear();
        return row;
    }
};

int run(const Args& a) {
    check(a.mode == "reference" && !(cpu && a.long_run), "wrong reference arm");
    Segment segment(32); // also bound the reference's mapped working set in a memory scope
    llama_backend_init();
    bool gpu = false;
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        auto t = ggml_backend_dev_type(ggml_backend_dev_get(i));
        if (cpu) check(t == GGML_BACKEND_DEVICE_TYPE_CPU, "non-CPU backend in oracle");
        if (t == GGML_BACKEND_DEVICE_TYPE_GPU) gpu = true;
    }
    check(cpu || (gpu && llama_supports_gpu_offload()), "CUDA backend missing");
    auto mp = llama_model_default_params();
    mp.load_mode = LLAMA_LOAD_MODE_MMAP;
    mp.use_extra_bufts = false;
    llama_model_tensor_buft_override overrides[] = {{"ffn_(up|down)_exps", ggml_backend_cpu_buffer_type()}, {nullptr, nullptr}};
    mp.n_gpu_layers = cpu ? 0 : 999;
    if (!cpu) {
        mp.tensor_buft_overrides = overrides;
        mp.split_mode = LLAMA_SPLIT_MODE_NONE;
        mp.main_gpu = 0;
    }
    std::unique_ptr<llama_model, decltype(&llama_model_free)> m(llama_model_load_from_file(a.model.c_str(), mp), llama_model_free);
    check(m && llama_vocab_n_tokens(llama_model_get_vocab(m.get())) == vocab, "wrong reference model");
    Capture cap;
    auto cp = llama_context_default_params();
    if (!a.long_run) {
        cp.cb_eval = Capture::eval;
        cp.cb_eval_user_data = &cap;
    }
    cp.n_ctx = a.long_run ? capacity : 4096;
    cp.n_batch = cp.n_ubatch = a.long_run ? 512 : 1;
    cp.n_seq_max = 1;
    cp.n_threads = cp.n_threads_batch = cpu ? 1 : 6;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    cp.type_k = cp.type_v = GGML_TYPE_F16;
    std::unique_ptr<llama_context, decltype(&llama_free)> c(llama_init_from_model(m.get(), cp), llama_free);
    check(bool(c), "reference context failed");
    int p = 0;
    auto decode = [&](const int* ids, int n) {
        auto b = llama_batch_init(n, 0, 1);
        for (int j = 0; j < n; ++j) {
            b.token[j] = ids[j];
            b.pos[j] = p + j;
            b.n_seq_id[j] = 1;
            b.seq_id[j][0] = 0;
            b.logits[j] = j == n - 1;
        }
        b.n_tokens = n;  // llama_batch_init reserves capacity but starts with zero live tokens.
        const int rc = llama_decode(c.get(), b);
        llama_batch_free(b);
        check(rc == 0, "reference decode failed at " + std::to_string(p));
        p += n;
        return llama_get_logits_ith(c.get(), -1);
    };
    if (!a.long_run) {
        std::ofstream out(a.out + ".tmp", std::ios::binary);
        for (int id : a.ids) {
            const float* logits = decode(&id, 1);
            cap.done().emit(out, id, logits);
        }
        out.close();
        check(bool(out), "reference recording failed");
        publish(a.out);
        std::puts("T8 reference complete 128");
        return 0;
    }
    if (std::filesystem::exists(a.state())) {
        std::vector<int> saved(prefix);
        size_t n = 0;
        check(llama_state_seq_load_file(c.get(), a.state().c_str(), 0, saved.data(), saved.size(), &n)
              && n && n <= boundary && std::equal(saved.begin(), saved.begin() + n, a.ids.begin()), "bad reference prefix");
        p = int(n);
    }
    const int start = p;
    while (p < boundary && segment.seconds() < 325) decode(a.ids.data() + p, std::min(512, boundary - p));
    if (p < boundary || (p > start && segment.seconds() > 200)) {
        check(p > start, "no reference progress");
        check(llama_state_seq_save_file(c.get(), (a.state() + ".tmp").c_str(), 0, a.ids.data(), p) > 0, "save reference");
        publish(a.state());
        std::printf("PARTIAL reference prefix %d\n", p);
        return 75;
    }
    const float* x = decode(&a.ids[boundary], 1);
    std::vector<int> result;
    for (int i = 0; i < generated; ++i) {
        result.push_back(top(x));
        x = decode(&result.back(), 1);
    }
    check(p == capacity, "short reference");
    answer(a, result);
    std::puts("T10 reference complete 262144");
    return 0;
}
} // namespace

int main(int argc, char** argv) try {
    return run(acceptance::Args(argc, argv));
} catch (const std::exception& e) {
    std::fprintf(stderr, "reference: %s\n", e.what());
    return 2;
}
