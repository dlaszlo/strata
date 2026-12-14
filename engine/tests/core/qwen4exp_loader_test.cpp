// A trunk-only qwen4exp GGUF may omit geometry keys the compiled kernels already fix.
#include "gguf_fixture.hpp"
#include "strata/core/family_layout.hpp"

#include <chrono>
#include <cstdio>

int main() {
    namespace fs = std::filesystem;
    namespace core = strata::core;
    const auto& c = core::kCompiledGeometry;
    const auto id = std::chrono::steady_clock::now().time_since_epoch().count();
    const auto path = fs::temp_directory_path() / ("strata-qwen4exp-loader-" + std::to_string(id) + ".gguf");
    fixture::write(path, fixture::qwen4exp_required_keys(c, c.n_layers), {});

    core::ModelGeometry g;
    int64_t top_k = 0;
    std::string err;
    {
        const strata::GgufFile f(path.string());
        if (core::geometry_from_gguf(f, g, top_k, err)) err = core::compiled_geometry_mismatch(g);
    }
    fs::remove(path);
    if (err.empty() && (g.n_layers != c.n_layers || g.n_mtp_layers != 0 || top_k != c.n_expert_used ||
                        g.n_expert != c.n_expert || g.n_vocab != c.n_vocab)) {
        err = "unexpected trunk layers, MTP tail, experts or vocabulary";
    }
    if (!err.empty()) {
        std::fprintf(stderr, "FAIL: minimal qwen4exp metadata: %s\n", err.c_str());
        return 1;
    }
    std::puts("PASS: minimal qwen4exp metadata uses the compiled widths and has no in-file MTP tail");
    return 0;
}
