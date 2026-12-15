// Standalone diagnostic, never linked to the engine. See README.md.
#include <llama.h>
#include <ggml-backend.h>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

struct Capture {
    std::string prefix;
    int row = 0;
    static bool eval(ggml_tensor* t, bool ask, void* opaque) {
        auto& self = *static_cast<Capture*>(opaque);
        const std::string name = t->name;
        if (ask) return name.find("nemotron_h_block_out-") == 0 || name == "result_norm" ||
            name == "attn_norm-0" || name == "mamba2_y_add_d-0" || name == "mamba_out-0" ||
            name == "ffn_moe_logits-1" || name == "ffn_moe_out-1" || name == "ffn_shexp-1" ||
            name == "ffn_moe_weights_scaled-1" || name == "attn_out-7" || name == "inp_embd";
        if (t->type != GGML_TYPE_F32 || !ggml_is_contiguous(t)) std::abort();
        std::vector<float> data(ggml_nelements(t));
        ggml_backend_tensor_get(t, data.data(), 0, ggml_nbytes(t));
        self.save(name, data.data(), data.size());
        return true;
    }
    void save(std::string name, const float* p, size_t n) {
        std::ofstream out(prefix + "/" + std::to_string(row) + "." + name, std::ios::binary);
        if (!out.write(reinterpret_cast<const char*>(p), n*sizeof(float))) std::abort();
    }
};

int main(int argc, char** argv) {
    if (argc != 5) return 2; // model, existing trace directory or "-", prompt, generated count
    llama_backend_init();
    auto mp = llama_model_default_params();
    llama_model_tensor_buft_override overrides[] = {{"ffn_(up|down)_exps", ggml_backend_cpu_buffer_type()}, {}};
    mp.tensor_buft_overrides = overrides;
    mp.n_gpu_layers = 99;
    mp.split_mode = LLAMA_SPLIT_MODE_NONE;
    mp.use_extra_bufts = false;
    auto* model = llama_model_load_from_file(argv[1], mp);
    if (!model) return 1;
    auto cp = llama_context_default_params();
    Capture capture{argv[2]};
    if (capture.prefix != "-") {
        cp.cb_eval = Capture::eval;
        cp.cb_eval_user_data = &capture;
    }
    cp.n_ctx = 512;
    cp.n_batch = cp.n_ubatch = 32;
    cp.n_threads = cp.n_threads_batch = 4;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    cp.type_k = cp.type_v = GGML_TYPE_Q8_0;
    auto* ctx = llama_init_from_model(model, cp);
    if (!ctx) return 1;
    const auto* vocab = llama_model_get_vocab(model);
    std::vector<llama_token> ids(512);
    int n = llama_tokenize(vocab, argv[3], std::string(argv[3]).size(), ids.data(), ids.size(), false, true);
    int total = n + std::atoi(argv[4]) - 1;
    if (n <= 0 || total < n || total >= 512) return 2;
    for (int i = 0; i < total; ++i) {
        capture.row = i;
        if (llama_decode(ctx, llama_batch_get_one(&ids[i], 1))) return 1;
        const float* logits = llama_get_logits_ith(ctx, -1);
        int next = std::max_element(logits, logits + 131072) - logits;
        if (cp.cb_eval) capture.save("logits", logits, 131072);
        std::cout << i << " " << ids[i] << " " << next << " " << logits[next] << std::endl;
        if (i+1 >= n) {
            if (llama_vocab_is_eog(vocab, next)) break;
            ids[i+1] = next;
        }
    }
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
}
