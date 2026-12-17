// tests/program/request_io_test.cpp - the serve loop's per-request file-tier I/O (strata/program/request_io.hpp).
//
// The bug this guards against: the DONE storage tags and the stderr "file tier I/O" line subtracted a baseline that
// stayed zero until the first report, so the first request carried all startup I/O (31,580 MB of OS reads for a
// 26-token prompt) and every later request carried the idle gap before it.  Four parts:
//   1. a simulated serve sequence (startup I/O, request 1, idle I/O, request 2): each request reports its own I/O;
//   2. a report without a baseline reports nothing rather than everything since startup; every IoCounters field is
//      subtracted, a counter that went backwards gives 0, the budget gauge keeps its current value;
//   3. a live FileExpertSource on a synthetic pack: the samples at_request_entry() and now() take of it hold the
//      copies made before them, so a request's difference excludes the startup and idle copies;
//   4. generate.cpp itself.  Its main() cannot run on a host without a model and a GPU, so the source is read: each
//      request baseline must be taken exactly once, inside the serve loop after the line is known to be a request
//      and before its prompt is parsed.  The DONE sample must be taken after the decode and before DONE is printed;
//      DONE's tags and the stderr line must print the difference of an end sample and the entry sample (not of
//      the entry sample and itself).  A baseline moved to startup, left out or duplicated, an end sample taken
//      before the decode, or a report that subtracts the wrong sample fails here.  (The window's content at run
//      time - nothing between the two samples but the request - is what the GPU run against /proc/<pid>/io checks.)
#include "strata/program/request_io.hpp"

#include "strata/kernels/cpu/expert.hpp"
#include "strata/kernels/cpu/expert_layout.hpp"

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <system_error>
#include <type_traits>
#include <vector>

#ifndef STRATA_GENERATE_CPP
#error "STRATA_GENERATE_CPP: the path of src/program/generate.cpp (set by CMake)"
#endif

namespace {

using strata::program::FileTierIo;
using Io = strata::core::FileExpertSource::IoCounters;

void require(bool ok, const std::string& message) {
    if (!ok) throw std::runtime_error(message);
}

constexpr size_t kWords = sizeof(Io) / sizeof(uint64_t);
static_assert(std::is_trivially_copyable_v<Io> && sizeof(Io) % sizeof(uint64_t) == 0, "IoCounters is plain uint64_t fields");
const size_t kBudgetWord = offsetof(Io, pf_budget_bytes) / sizeof(uint64_t);

uint64_t word(const Io& c, size_t i) {
    uint64_t w[kWords];
    std::memcpy(w, &c, sizeof(Io));
    return w[i];
}

void set_word(Io& c, size_t i, uint64_t v) {
    uint64_t w[kWords];
    std::memcpy(w, &c, sizeof(Io));
    w[i] = v;
    std::memcpy(&c, w, sizeof(Io));
}

FileTierIo sample(uint64_t os_bytes, uint64_t faults, uint64_t file_bytes, uint64_t crit_us) {
    FileTierIo s;
    s.proc = {true, os_bytes, faults};
    s.file_bytes = file_bytes;
    s.io.crit_us = crit_us;
    s.io.uncached_bytes = file_bytes;
    return s;
}

void test_serve_sequence() {
    // the Qwen4 run's figures: startup read 31.6 GB before READY; the first request read 3.44 MB
    const FileTierIo entry1 = sample(31'576'670'208, 500, 14'787'067'904, 28'460'584);   // = the state at READY
    const FileTierIo end1 = sample(31'580'106'752, 502, 14'787'067'904 + 1'048'576, 28'460'584 + 700);
    // between the first DONE and the second request: read-ahead finishing, the adaptive round, the pool upkeep
    const FileTierIo entry2 = sample(end1.proc.read_bytes + 40'960'000, 511, end1.file_bytes + 8'388'608, end1.io.crit_us);
    const FileTierIo end2 = sample(entry2.proc.read_bytes + 4096, 512, entry2.file_bytes + 2'097'152, entry2.io.crit_us + 50);

    const FileTierIo r1 = end1.since(entry1);
    require(r1.valid() && r1.proc.read_bytes == 3'436'544 && r1.proc.major_faults == 2 && r1.file_bytes == 1'048'576 &&
            r1.io.crit_us == 700 && r1.io.uncached_bytes == 1'048'576, "the first request included startup I/O");
    const FileTierIo r2 = end2.since(entry2);
    require(r2.valid() && r2.proc.read_bytes == 4096 && r2.proc.major_faults == 1 && r2.file_bytes == 2'097'152 &&
            r2.io.crit_us == 50, "the idle I/O before the second request was charged to it");

    // the old code: a baseline that was never taken (zero) - the report must say nothing, not 31.6 GB
    const FileTierIo zero = end1.since(FileTierIo{});
    require(!zero.valid() && zero.proc.read_bytes == 0 && zero.file_bytes == 0 && zero.io.crit_us == 0,
            "a report without a request baseline counted everything since the process started");
    require(!FileTierIo::at_request_entry(nullptr).valid() && !FileTierIo::now(nullptr).valid(),
            "a sample without a file tier was valid");
    require(!FileTierIo{}.since(entry1).valid(), "an unavailable end sample produced a delta");
    require(!entry1.since(end1).valid(), "process counters that went backwards produced a delta");
    std::cout << "request I/O: first request 3436544 B / 2 faults, next request 4096 B / 1 fault (idle 40960000 B "
                 "excluded), no baseline -> no report PASS\n";
}

void test_io_counters_since() {
    Io start, end;
    for (size_t i = 0; i < kWords; ++i) {   // every field, also one added later: word i grows by i
        set_word(start, i, 10'000 + i);
        set_word(end, i, 10'000 + 2 * i);
    }
    const Io d = end.since(start);
    for (size_t i = 0; i < kWords; ++i) {
        const uint64_t want = i == kBudgetWord ? word(end, i) : i;
        require(word(d, i) == want, "IoCounters word " + std::to_string(i) + " used the wrong baseline (" +
                                        std::to_string(word(d, i)) + ", not " + std::to_string(want) + ")");
    }
    Io back = start;
    back.crit_us = start.crit_us - 1;   // close() resets the counters: a counter below its baseline
    require(back.since(start).crit_us == 0, "a counter that went backwards wrapped around");
    std::cout << "request I/O: " << kWords << " IoCounters fields subtracted, budget kept, a reset counter gives 0 PASS\n";
}

// A live source: what at_request_entry() and now() read of a FileExpertSource.  The arithmetic above uses samples built
// by hand; this checks that the factories sample the source at all (an empty entry sample would make the request's
// difference invalid, or charge it with everything since startup).
void test_live_source() {
#if defined(__linux__)   // (Linux only, as the io-path test in file_expert_source_test)
    namespace fs = std::filesystem;
    using strata::kernels::cpu::BLOB;
    constexpr int64_t layers = 1;
    constexpr int64_t experts = 4;
    const fs::path dir = fs::current_path() /
                         ("strata-request-io-test-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    fs::create_directories(dir);
    struct Remove {
        fs::path p;
        ~Remove() { std::error_code ignored; fs::remove_all(p, ignored); }
    } remove{dir};
    std::string err;
    require(strata::kernels::cpu::expert_layout_load(dir.string(), layers, experts, err), "could not load the canonical layout: " + err);
    {
        std::vector<uint8_t> bytes((size_t) (layers * experts) * BLOB);
        for (size_t i = 0; i < bytes.size(); ++i) bytes[i] = (uint8_t) (i * 131u + 7u);
        std::ofstream out(dir / "experts.bin", std::ios::binary | std::ios::trunc);
        out.write((const char*) bytes.data(), (std::streamsize) bytes.size());
        require((bool) out, "could not write the synthetic experts.bin");
    }
    strata::core::FileExpertSource source;
    require(source.open(dir.string(), layers, experts, err), "could not map the synthetic pack: " + err);
    source.set_io_stats(true);
    std::vector<uint8_t> copy(BLOB);
    require(source.copy_blob(0, 0, copy.data()), "startup copy failed");
    const FileTierIo entry1 = FileTierIo::at_request_entry(&source);
    require(entry1.file_bytes == BLOB && entry1.io.cached_bytes + entry1.io.uncached_bytes == BLOB,
            "the request's entry sample did not hold the startup copy (at_request_entry read nothing)");
    require(source.copy_blob(0, 1, copy.data()), "request copy failed");
    const FileTierIo end1 = FileTierIo::now(&source);
    require(end1.file_bytes == 2 * BLOB, "the report's sample did not hold the request's copy (now read nothing)");
    const FileTierIo r1 = end1.since(entry1);
    require(source.copy_blob(0, 2, copy.data()), "idle copy failed");   // between the requests: in no request
    const FileTierIo entry2 = FileTierIo::at_request_entry(&source);
    require(source.copy_blob(0, 3, copy.data()), "second request copy failed");
    const FileTierIo r2 = FileTierIo::now(&source).since(entry2);
    if (entry1.valid()) {   // (no /proc/self/io: no sample, no report)
        require(r1.valid() && r1.file_bytes == BLOB && r1.io.cached_bytes + r1.io.uncached_bytes == BLOB,
                "the request's difference included the startup copy");
        require(r2.valid() && r2.file_bytes == BLOB && r2.io.cached_bytes + r2.io.uncached_bytes == BLOB,
                "the second request's difference included the idle copy");
    } else {
        require(!r1.valid() && !r2.valid(), "a report without a process sample was valid");
    }
    std::cout << "request I/O: a live source's request differences exclude the startup and idle copies PASS\n";
#endif
}

size_t count(const std::string& text, const std::string& needle) {
    size_t n = 0;
    for (size_t at = text.find(needle); at != std::string::npos; at = text.find(needle, at + needle.size())) ++n;
    return n;
}

size_t only(const std::string& text, const std::string& needle) {
    require(count(text, needle) == 1, "generate.cpp: `" + needle + "` must appear exactly once, it appears " +
                                          std::to_string(count(text, needle)) + " times");
    return text.find(needle);
}

void test_generate_takes_the_baseline_per_request() {
    std::ifstream in(STRATA_GENERATE_CPP, std::ios::binary);
    require(in.good(), std::string("cannot read ") + STRATA_GENERATE_CPP);
    std::stringstream ss;
    ss << in.rdbuf();
    const std::string src = ss.str();
    // the serve loop: the line is a request from here (GEN, GENI, BGEN, BGENI) ... its prompt is parsed from here
    const size_t is_request = only(src, "if (!is_gen) {");
    const size_t prompt = only(src, "const long long max_new =");
    require(is_request < prompt, "generate.cpp: the prompt is parsed before the request check");
    const char* baselines[] = {
        "io_start = strata::program::FileTierIo::at_request_entry(",   // OS bytes, faults, expert bytes, the io path
        "const ColdReads cold_start = cold_log ? cold_reads()",           // STRATA_COLD_OVERLAP's cold reads
        "helper_blobs_before = prefill_helper_src ? prefill_helper_src->helper_blobs()",   // STRATA_PREFILL_HELPER_SOURCE
        "helper_bytes_before = prefill_helper_src ? prefill_helper_src->helper_bytes()",
        "ck_from_pool = ck_fresh = 0;",                                   // the checkpoint pool's takes
    };
    for (const char* b : baselines) {
        const size_t at = only(src, b);
        require(at > is_request && at < prompt, std::string("generate.cpp: the request baseline `") + b +
                                                    "` is not taken at the request's entry (after the request check, "
                                                    "before the prompt is parsed)");
        // a function-static there would be taken once, at the first request (the old bug's shape)
        const size_t line = src.rfind('\n', at) + 1;
        require(src.substr(line, src.find('\n', at) - line).find("static") == std::string::npos,
                std::string("generate.cpp: the request baseline `") + b + "` is static: it is not taken per request");
    }
    // the window's end: DONE's sample after the decode and before DONE is printed, the difference between them
    const size_t decode_end =
        only(src, "const double decode_ms = std::chrono::duration<double, std::milli>(Clock::now() - d0).count();");
    const size_t done_printed = only(src, "std::printf(\"DONE %lld %lld %.1f %.1f %s");
    const size_t done_end = only(src, "const auto io_end = tag_storage ? strata::program::FileTierIo::now(&src)");
    const size_t done_delta = only(src, "const auto request_io = io_end.since(io_start);");
    require(decode_end < done_end && done_end < done_delta && done_delta < done_printed,
            "generate.cpp: DONE's storage sample is not taken after the decode and before DONE is printed");
    // the stderr line: DONE's difference, or one from a fresh end sample; no other subtraction of the entry sample
    const size_t line_delta =
        only(src, "const auto req = tag_storage ? request_io : strata::program::FileTierIo::now(&src).since(io_start);");
    require(line_delta > done_printed, "generate.cpp: the stderr I/O line's sample is taken before DONE");
    require(count(src, ".since(io_start)") == 2,
            "generate.cpp: the entry sample is subtracted " + std::to_string(count(src, ".since(io_start)")) +
                " times; only DONE's end sample and the stderr line's end sample may subtract it");
    // what is printed is those differences: DONE's tags from request_io, the stderr line from req
    for (const char* tag : {"(unsigned long long) request_io.proc.read_bytes", "(unsigned long long) request_io.proc.major_faults",
                            "(unsigned long long) request_io.file_bytes", "(unsigned long long) request_io.io.crit_us"}) {
        const size_t at = only(src, tag);
        require(at > done_delta && at < done_printed, std::string("generate.cpp: DONE's tag `") + tag + "` is not printed from the request's difference");
    }
    for (const char* field : {"const auto& ic = req.io;", "(double) req.proc.read_bytes / 1e6",
                              "(unsigned long long) req.proc.major_faults", "(double) req.file_bytes / 1e6"}) {
        const size_t at = only(src, field);
        require(at > line_delta, std::string("generate.cpp: the stderr line's `") + field + "` is not printed from its difference");
    }
    require(count(src, "- cold_start.") >= 5, "generate.cpp: the cold-read report does not subtract the entry baseline");
    require(count(src, "- helper_blobs_before") == 1 && count(src, "- helper_bytes_before") == 1,
            "generate.cpp: the helper-source report does not subtract the entry baseline");
    std::cout << "request I/O: generate.cpp takes each request baseline once, at the request's entry, and reports end "
                 "minus entry PASS\n";
}

}  // namespace

int main() {
    try {
        test_serve_sequence();
        test_io_counters_since();
        test_live_source();
        test_generate_takes_the_baseline_per_request();
    } catch (const std::exception& e) {
        std::cerr << "FAIL " << e.what() << "\n";
        return 1;
    }
    return 0;
}
