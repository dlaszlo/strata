// Check the activation quantizer's abort contract in a child process (CPU only).
#include "strata/kernels/cpu/expert.hpp"
#include "strata/kernels/cpu/expert_layout.hpp"

#include <cerrno>
#include <csignal>
#include <cstdio>
#include <sys/resource.h>
#include <sys/wait.h>
#include <unistd.h>

namespace cpu = strata::kernels::cpu;

using Quantize = void (*)(const float*, int, cpu::ActQ&);

bool aborts(const char* isa, Quantize quantize, int n) {
    const pid_t child = fork();
    if (child < 0) {
        std::perror("fork");
        return false;
    }
    if (child == 0) {
        const rlimit no_core{0, 0};
        if (setrlimit(RLIMIT_CORE, &no_core) != 0) _exit(2);
        const float input[cpu::H + cpu::QKA]{};
        cpu::ActQ output{};
        quantize(input, n, output);
        _exit(0);
    }

    int status;
    pid_t waited;
    do { waited = waitpid(child, &status, 0); } while (waited < 0 && errno == EINTR);
    if (waited < 0) {
        std::perror("waitpid");
        return false;
    }
    const bool ok = WIFSIGNALED(status) && WTERMSIG(status) == SIGABRT;
    std::printf("%s: %s width %d %s\n", ok ? "PASS" : "FAIL", isa, n, ok ? "raised SIGABRT" : "did not raise SIGABRT");
    return ok;
}

int main() {
    bool ran = false, ok = true;
    auto check = [&](const char* isa, Quantize quantize) {
        ran = true;
        const int invalid_widths[] = {cpu::H + cpu::QKA, cpu::QKA + 1, -cpu::QKA};
        for (const int n : invalid_widths) ok = aborts(isa, quantize, n) && ok;
    };
#if STRATA_TEST_X86
    if (cpu::cpu_vnni_ok()) check("AVX-512", cpu::act_quant_q8_1);
    if (cpu::cpu_avx2_ok()) check("AVX2", cpu::act_quant_q8_1_avx2);
    if (cpu::cpu_avx1_ok()) check("AVX1", cpu::act_quant_q8_1_avx1);
#else
    check("portable", cpu::act_quant_q8_1);
#endif
    if (!ran) {
        std::puts("act_quant_width_test: no supported activation quantizer on this CPU");
        return 77;
    }
    return ok ? 0 : 1;
}
