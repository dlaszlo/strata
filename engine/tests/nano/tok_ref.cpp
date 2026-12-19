// nano-tok-ref: the reference's tokenizer and chat template for test T7, run the way its server runs them.
//
//   nano-tok-ref MODEL < cases.jsonl > reference.jsonl
//
// The model is loaded vocabulary-only (no weight is read). Each input line is one case:
//   {"id": ..., "text": "...", "special": true|false}      llama_tokenize with add_special false
//   {"id": ..., "messages": [...], "tools": [...], "reasoning_effort": "...", "json_schema": {...},
//    "add_generation_prompt": true|false}                  a chat request
// A chat request is rendered by common_chat_templates_apply with the GGUF's own template, the reasoning effort passed
// as the server passes it (chat_template_kwargs, a JSON string), add_bos set as the server sets it (the template's
// leading BOS text is dropped and BOS is added as a token), and tokenized as tools/server/server-common.cpp
// tokenize_chat_prompt does: BOS, then every rendered part on its own, with special tokens parsed only in parts
// that do not come from the request. Output: one JSON line per case with the tokens, and for chat requests the
// rendered text and its parts.
//
// Run with CUDA_VISIBLE_DEVICES="" (the reference library is linked with its CUDA backend; no card is touched) and
// LD_LIBRARY_PATH naming the reference's library folder.
#include "chat.h"
#include "common.h"
#include "json.h"
#include "llama.h"

#include <cstdio>
#include <iostream>
#include <string>
#include <vector>

static std::string tokens_json(const std::vector<llama_token>& t) {
    std::string s = "[";
    for (size_t i = 0; i < t.size(); ++i) s += (i ? "," : "") + std::to_string(t[i]);
    return s + "]";
}

int main(int argc, char** argv) {
    if (argc != 2) { std::fprintf(stderr, "usage: nano-tok-ref MODEL < cases.jsonl\n"); return 2; }
    llama_log_set([](ggml_log_level, const char*, void*) {}, nullptr);
    llama_backend_init();
    llama_model_params mp = llama_model_default_params();
    mp.vocab_only = true;
    mp.n_gpu_layers = 0;
    llama_model* model = llama_model_load_from_file(argv[1], mp);
    if (!model) { std::fprintf(stderr, "cannot load the vocabulary\n"); return 1; }
    const llama_vocab* vocab = llama_model_get_vocab(model);
    common_chat_templates_ptr tmpls = common_chat_templates_init(model, "");
    std::string line;
    while (std::getline(std::cin, line)) {
        if (line.empty()) continue;
        common_json c = common_json::parse(line);
        common_json out = common_json::object();
        out["id"] = c.at("id");
        try {
            if (c.contains("text")) {
                const bool special = c.contains("special") && c.at("special").get<bool>();
                const auto t = common_tokenize(vocab, c.at("text").get<std::string>(), false, special);
                std::cout << "{\"id\":" << c.at("id").dump() << ",\"tokens\":" << tokens_json(t) << "}\n";
                continue;
            }
            common_chat_templates_inputs in;
            in.messages = common_chat_msgs_parse_oaicompat(c.at("messages"));
            if (c.contains("tools")) in.tools = common_chat_tools_parse_oaicompat(c.at("tools"));
            if (c.contains("reasoning_effort"))
                in.chat_template_kwargs["reasoning_effort"] = c.at("reasoning_effort").dump();
            if (c.contains("json_schema")) in.json_schema = c.at("json_schema").dump();
            in.add_generation_prompt = !c.contains("add_generation_prompt") || c.at("add_generation_prompt").get<bool>();
            in.use_jinja = true;
            in.add_bos = llama_vocab_get_add_bos(vocab);
            in.add_eos = llama_vocab_get_add_eos(vocab);
            const common_chat_params p = common_chat_templates_apply(tmpls.get(), in);
            std::vector<llama_token> tokens;
            if (llama_vocab_get_add_bos(vocab)) tokens.push_back(llama_vocab_bos(vocab));
            common_json parts = common_json::array();
            for (const auto& part : p.prompt.parts) {
                const auto t = common_tokenize(vocab, part.text, false, !part.is_input());
                tokens.insert(tokens.end(), t.begin(), t.end());
                parts.push_back({{"text", part.text}, {"input", part.is_input()}});
            }
            if (llama_vocab_get_add_eos(vocab)) tokens.push_back(llama_vocab_eos(vocab));
            out["prompt"] = p.prompt.str();
            out["parts"] = parts;
            const std::string head = out.dump();
            std::cout << head.substr(0, head.size() - 1) << ",\"tokens\":" << tokens_json(tokens) << "}\n";
        } catch (const std::exception& e) {
            out["error"] = std::string(e.what());
            std::cout << out.dump() << "\n";
        }
    }
    llama_model_free(model);
    llama_backend_free();
    return 0;
}
