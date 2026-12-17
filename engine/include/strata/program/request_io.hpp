// include/strata/program/request_io.hpp - the serve loop's file-tier I/O for one request: a sample at the request's
// entry, a sample at its report, and the difference.  Host only: /proc reads and relaxed atomic loads, no device call.
//
// What a difference covers.  The counters are process-wide: /proc/self/io and the major faults count every thread,
// and the FileExpertSource counters are shared by every caller.  So the difference holds one request and no other
// request's prompt or decode only when nothing else runs between the two samples: a GEN / GENI without --batch, or a
// plain GEN with --batch while no batch slot decodes.  The stderr lines call that window "this request".
// With --batch and other work in the window the lines say "batch window ...":
//   - an admission (BGEN / BGENI): the slot's prompt read up to its first token or a yield, the BADM work after its
//     DONE, and the other slots' batch windows that ran during the read; the slot's own decode runs later in batch
//     windows that no window covers;
//   - a plain GEN while slots decode: its prompt read and decode, and the other slots' batch windows during its read.
// The read-ahead queue outlives a request.  It is cleared only in FileExpertSource::io_stop(), which a request's end
// does not call, so the workers go on reading what the last decode queued.  What they read before the next request's
// entry is in no report.  What is still queued or being read at that entry is counted in the next request, also in a
// "this request" window: in its OS read bytes, major faults and read-ahead counters, and in its expert bytes when the
// workers stage blobs (STRATA_IO_PF_STAGE=1) rather than fill the page cache.  The rest of the I/O between one report
// and the next entry is in no report either: the asynchronous adaptive round that lands before the next line, the
// park pools' upkeep.  Per-request sums can therefore be smaller than the process total.
#pragma once

#include "strata/core/expert_source.hpp"
#include "strata/platform/memory.hpp"

#include <cstdint>

namespace strata::program {

struct FileTierIo {
    strata::platform::ProcIo proc;                      ///< read bytes and major faults of the whole process
    strata::core::FileExpertSource::IoCounters io;      ///< the file tier's read path (counts only with io stats on)
    uint64_t file_bytes = 0;                            ///< FileExpertSource::file_read_bytes()

    bool valid() const { return proc.valid; }

    /// A request's baseline: taken once per request, after the between-request upkeep and before any prompt work.
    /// `src` null (no file tier): an invalid sample, so the request reports nothing.  Every counter is sampled, also
    /// those of a path that is off now (the request's own start may turn io prefetch on); the scheduler's budget is
    /// a gauge behind a lock and is not read.
    static FileTierIo at_request_entry(const strata::core::FileExpertSource* src) { return sample(src, false); }
    /// The counters now, for a request's report.
    static FileTierIo now(const strata::core::FileExpertSource* src) { return sample(src, true); }

    /// From `start` to this sample.  Invalid when either sample is (a report never subtracts a baseline that was not
    /// taken, which would charge the request with everything since the process started) or when the process
    /// counters went backwards.
    FileTierIo since(const FileTierIo& start) const {
        FileTierIo d;
        d.proc = proc.since(start.proc);
        if (!d.proc.valid) return FileTierIo{};
        d.io = io.since(start.io);
        d.file_bytes = file_bytes >= start.file_bytes ? file_bytes - start.file_bytes : 0;
        return d;
    }

private:
    static FileTierIo sample(const strata::core::FileExpertSource* src, bool with_budget) {
        FileTierIo s;
        if (src == nullptr) return s;
        s.proc = strata::platform::proc_io_sample();
        s.io = src->io_counters(with_budget);
        s.file_bytes = src->file_read_bytes();
        return s;
    }
};

}  // namespace strata::program
