#!/usr/bin/env python3
"""GPU-only, T13. Exercise the real Hy4 engine over its stdin/stdout protocol.

Run with a correctly linked strata-hy4 and a local Hy4 model. No HTTP listener.
Use --case boundary for a near-limit run at --context 131072 (or the context
under test). Use --case cancel with the actual --engram shard. Use --case
partial with the Linux test-only --fault-library built from the sibling .cpp.
Use --case windows --chunk 2048 --context 131072 on a setup that supports
layer spans to compare two successive edits with a fresh greedy prediction.
That case starts with KV for the full history to keep placement fixed.
"""
import argparse
from contextlib import contextmanager
from dataclasses import dataclass
import math
import os
from pathlib import Path
import queue
import random
import re
import shutil
import struct
import subprocess
import tempfile
import threading


@dataclass
class Result:
    resumed: int
    tokens: list
    top: dict
    fwd: int | None


def tokens(length, seed):
    rand = random.Random(seed)
    return [rand.randrange(1000, 5000) for _ in range(length)]


class Engine:
    def __init__(self, process, timeout):
        self.process = process
        self.timeout = timeout
        self.lines = queue.Queue()

        def read_stdout():
            for line in process.stdout:
                self.lines.put(line.rstrip())
            self.lines.put(None)

        threading.Thread(target=read_stdout, daemon=True).start()

    def send(self, command):
        self.process.stdin.write(command + "\n")
        self.process.stdin.flush()

    def read(self):
        line = self.lines.get(timeout=self.timeout)
        assert line is not None, f"engine closed stdout (status {self.process.poll()})"
        assert not line.startswith("ERR "), line
        return line

    def request(self, prompt, count=1, cancel=False):
        self.send(f"GEN {count} temperature=0 seed=1 " + ",".join(map(str, prompt)))
        resumed, emitted, sent_stop = 0, [], False
        top, fwd = {}, None
        while True:
            words = self.read().split()
            if words[0] == "RESUME":
                resumed = int(words[1])
            elif words[0] == "T":
                emitted.append(int(words[1]))
            elif words[0] == "CC_TEST_FWD":
                fwd = int(words[1])
            elif words[0] == "CC_TEST_TOP":
                assert len(words) == 9, words
                pairs = [entry.split(":") for entry in words[1:]]
                top = {int(token): float(logit) for token, logit in pairs}
                assert len(top) == 8 and all(map(math.isfinite, top.values())), top
            elif words[0] == "PP" and cancel and not sent_stop:
                assert int(words[1]) < int(words[2]), "request ended before STOP could be sent"
                self.send("STOP")
                sent_stop = True
            elif words[0] == "DONE":
                assert int(words[1]) == len(emitted) and int(words[2]) == len(prompt), words
                expected_finish = {"cancel"} if cancel else {"length", "stop"}
                assert words[5] in expected_finish, words
                return Result(resumed, emitted, top, fwd)


@contextmanager
def engine(args, work, name, *, cache=None, reuse=True, fault_offset=None, draft=False, allow_old=False,
           settings=None):
    cmd = [
        str(args.engine.resolve()), "--serve", "--model", str(args.model.resolve()),
        "--max-context", str(args.context), "--chunk", str(args.chunk), "--draft", "dfly2" if draft else "off",
        "--kv", args.kv, "--session-reuse", str(int(reuse)), "--gpus", args.gpus,
    ]
    if draft:
        cmd.extend(["--spec-fixed", "--spec-k", "7", "--spec-debug"])
    if args.ram_experts_gb is not None:
        cmd.extend(["--ram-experts-gb", str(args.ram_experts_gb)])
    if args.engram:
        cmd.extend(["--engram", str(args.engram.resolve())])
    else:
        cmd.append("--no-engram")
    if cache:
        cmd.extend(["--conversation-cache-dir", str(cache), "--conversation-cache-min-tokens", "64",
                    "--conversation-cache-gib", str(args.budget_gib)])
    env = os.environ.copy()
    env["HY4_TEST_CONVCACHE"] = "1"
    env.update(settings or {})
    if fault_offset is not None:
        env["LD_PRELOAD"] = str(args.fault_library.resolve())
        env["HY4_TEST_FAIL_CC_READ_AT"] = str(fault_offset)
    log = work / (name + ".log")
    with log.open("w") as stderr, subprocess.Popen(
        cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=stderr, text=True, env=env
    ) as process:
        client = Engine(process, args.timeout)
        try:
            first = client.read()
            assert allow_old or first == "CC_TEST_READY", first
            info = client.read() if first == "CC_TEST_READY" else first
            assert info.startswith("INFO ") and f" chunk={args.chunk} " in info, info
            assert f" drafter={'dfly2' if draft else 'none'} " in info, info
            if cache:
                assert " conversation_cache=-1" not in info, info
            # INFO lines may follow (device evidence, CUDA versions); READY lists the features after the context
            ready = client.read()
            while ready.startswith("INFO "):
                ready = client.read()
            words = ready.split()
            assert words[:2] == ["READY", str(args.context)] and "stop" in words[2:], ready
            yield client
            client.send("QUIT")
            assert process.wait(timeout=args.timeout) == 0
        except BaseException:
            if process.poll() is None:
                process.kill()
                process.wait()
            print(log.read_text(errors="replace")[-12000:])
            raise


def snapshot(cache, size):
    for path in cache.glob("*.h4cc"):
        with path.open("rb") as f:
            raw = f.read(512)
        magic, header_size, layers, ring, window, count, sets, row, _, live, _, mask = struct.unpack_from(
            "<8sI9iQ", raw
        )
        assert (magic, header_size) == (b"H4CC0003", 512), path
        if count == size:
            assert live == count and sets in (1, 2), path
            return path, layers, ring, window, count, sets, row, mask
    raise AssertionError(f"no snapshot of {size} rows in {cache}")


def compare_restored_rows(source, reparked):
    # Compare bytes carried across a restore in the same process, before any
    # suffix writes touch these rows. The last incomplete pool group is scratch.
    path_a, layers, ring, window, start, sets_a, row, mask = source
    path_b, layers_b, ring_b, window_b, count, sets_b, row_b, mask_b = reparked
    assert (layers, ring, window, row, mask) == (layers_b, ring_b, window_b, row_b, mask_b)
    assert start < count <= start + ring - window
    with path_a.open("rb") as a, path_b.open("rb") as b:
        def equal(offset_a, offset_b, size, label):
            a.seek(offset_a)
            b.seek(offset_b)
            lhs, rhs = a.read(size), b.read(size)
            assert len(lhs) == len(rhs) == size and lhs == rhs, label

        ring_a = 512 + 4 * start
        ring_b = 512 + 4 * count
        off_a = ring_a + sets_a * mask.bit_count() * ring * row
        off_b = ring_b + sets_b * mask.bit_count() * ring * row
        for layer in range(layers):
            if mask & (1 << layer):
                first = max(0, start - window)
                begin = first % ring
                nfirst = min(start - first, ring - begin)
                equal(ring_a + begin * row, ring_b + begin * row, nfirst * row, f"SWA layer {layer}")
                equal(ring_a, ring_b, (start - first - nfirst) * row, f"wrapped SWA layer {layer}")
                ring_a += ring * row
                ring_b += ring * row
                continue
            equal(off_a, off_b, start * row, f"KV layer {layer}")
            off_a += start * row
            off_b += count * row
            equal(off_a, off_b, start * 512, f"raw IndexPool layer {layer}")
            off_a += start * 512
            off_b += count * 512
            equal(off_a, off_b, (start // 4) * 256, f"completed IndexPool layer {layer}")
            off_a += (start // 4 + 1) * 256
            off_b += (count // 4 + 1) * 256


# Absolute logit units. Near ties may swap greedy IDs; both logits must still
# agree within the same tolerance. This is a diagnostic gate for these fixtures.
LOGIT_TOLERANCE = 0.125


def compare_prediction(warm, cold, label):
    assert len(warm.tokens) == len(cold.tokens) == 1, (label, warm.tokens, cold.tokens)
    left, right = warm.tokens[0], cold.tokens[0]
    assert left in warm.top and right in cold.top, (label, warm.top, cold.top)
    common = warm.top.keys() & cold.top.keys()
    assert {left, right} <= common, (label, left, right, warm.top, cold.top)
    gap_warm = max(warm.top.values()) - warm.top[right]
    gap_cold = max(cold.top.values()) - cold.top[left]
    max_delta = max(abs(warm.top[t] - cold.top[t]) for t in common)
    print(f"{label}: greedy {left}/{right}, cross-gaps {gap_warm:.5g}/{gap_cold:.5g}, "
          f"max shared top-8 logit delta {max_delta:.5g}", flush=True)
    assert max(gap_warm, gap_cold, max_delta) <= LOGIT_TOLERANCE, label


def test_live(args, work, draft=False):
    chunk = args.chunk
    n = 4 * chunk
    history = tokens(n, 100)
    extension = history + tokens(chunk, 101)
    ring = ((512 + chunk + 15) // 16) * 16
    limit = ring - 512 - 32
    warm = []
    with engine(args, work, "resident", draft=draft) as p:
        if not draft:
            for label, origin, prompt, start in (
                ("extension", history, extension, n),
                ("repeat", extension, extension, len(extension) - 1),
            ):
                p.request(origin, count=0)
                result = p.request(prompt)
                assert result.resumed == start, (label, result.resumed, start)
                warm.append((label, prompt, result))
        spec_log = work / "resident.log"
        for i, delta in enumerate((limit - 1, limit, limit + 1)):
            origin = tokens(n, 102 + i)
            before = spec_log.stat().st_size
            prior = p.request(origin, count=16 if draft else 0)
            assert prior.fwd is not None
            if draft:
                # Count test distance from committed rows, not emitted IDs.
                assert prior.fwd > n and len(prior.tokens) > 1, prior
                with spec_log.open("rb") as log:
                    log.seek(before)
                    assert b"[spec] a=" in log.read(), "origin ran no speculative verify"
            else:
                assert prior.fwd == n, prior
            shared = prior.fwd - delta
            assert 0 < shared < len(origin), (shared, prior.fwd, delta)
            suffix = tokens(delta, 106 + i)
            suffix[0] = 1000 + (origin[shared] - 999) % 4000  # force an exact branch at shared
            prompt = origin[:shared] + suffix
            result = p.request(prompt)
            start = shared if delta <= limit else 0
            label = f"{'DFly2' if draft else 'plain'} rewind distance {delta}"
            assert result.resumed == start, (label, prior.fwd, result.resumed, start)
            warm.append((label, prompt, result))
    with engine(args, work, "cold", reuse=False, draft=draft) as p:
        for label, prompt, result in warm:
            cold = p.request(prompt)
            repeat = p.request(prompt)
            assert cold.resumed == repeat.resumed == 0
            compare_prediction(repeat, cold, f"{label} cold/cold")
            compare_prediction(result, cold, f"{label} warm/cold")


def test_live_draft(args, work):
    test_live(args, work, draft=True)


def test_disk(args, work):
    chunk = args.chunk
    a, b = tokens(4 * chunk, 200), tokens(3 * chunk, 201)
    q = a + tokens(chunk, 202)
    warm = work / "warm"
    with engine(args, work, "parked", cache=warm) as p:
        p.request(a, count=0)
        assert p.request(b, count=0).resumed == 0
        path, *shape = snapshot(warm, len(a))
        saved = work / "source.h4cc"
        shutil.copyfile(path, saved)
        assert shape[5] == (656 if args.kv == "q8" else 1152)
        restored = p.request(q)
        assert restored.resumed == len(a)
    assert f"restored {len(a)} of {len(a)} parked tokens" in (work / "parked.log").read_text()
    compare_restored_rows((saved, *shape), snapshot(warm, len(q)))
    with engine(args, work, "fresh", reuse=False) as p:
        cold = p.request(q)
        assert cold.resumed == 0
        compare_prediction(restored, cold, "disk A–B–A")
    with engine(args, work, "restart", cache=warm) as p:
        restarted = p.request(q)
        assert restarted.resumed == len(q) - 1
        compare_prediction(restarted, cold, "disk restart")
    assert f"restored {len(q) - 1} of {len(q)} parked tokens" in (work / "restart.log").read_text()
    print("GPU A–B–A preserved the restored SWA window and sparse prefix byte-for-byte")


def test_partial(args, work):
    chunk = args.chunk
    a = tokens(4 * chunk, 300)
    # B has an eligible live prefix. A beats it by more than the disk threshold.
    b = a[:2 * chunk] + tokens(chunk // 2, 301)
    q = a + tokens(chunk, 302)
    ring = ((512 + chunk + 15) // 16) * 16
    second_swa = 512 + 4 * len(a) + ring * (656 if args.kv == "q8" else 1152)
    # Target a byte inside the second ring of the live set to exercise range matching.
    fault_offset = second_swa + 1
    with engine(args, work, "partial", cache=work / "cache", fault_offset=fault_offset) as p:
        p.request(a, count=0)
        p.request(b, count=0)
        parked, _, stored_ring, _, _, _, row, mask = snapshot(work / "cache", len(a))
        assert mask.bit_count() >= 2, mask
        assert second_swa == 512 + 4 * len(a) + stored_ring * row
        with (work / "partial.log").open("rb") as log:
            log.seek(0, os.SEEK_END)
            observed = p.request(q)
            restore_log = log.read()
        if b"[test] injected Hy4 cache read failure" not in restore_log:
            raise AssertionError(f"Hy4 read injector did not fire at byte {fault_offset} in {parked.name} "
                                 f"with {args.fault_library} preloaded (resumed={observed.resumed})")
        assert b"reading parked state failed" in restore_log, restore_log
        assert observed.resumed == 0 and not parked.exists(), observed
    with engine(args, work, "cold", reuse=False) as p:
        cold = p.request(q)
        assert cold.resumed == 0
        compare_prediction(observed, cold, "partial restore rollback")


def test_boundary(args, work):
    pos = args.context - 4
    a = tokens(pos, 400)
    q = a + tokens(2, 401)
    with engine(args, work, "boundary", cache=work / "cache") as p:
        assert p.request(a, count=0).resumed == 0
        assert p.request(tokens(args.chunk, 402), count=0).resumed == 0
        observed = p.request(q)
        assert observed.resumed == pos, observed
    with engine(args, work, "cold", reuse=False) as p:
        cold = p.request(q)
        assert cold.resumed == 0
        compare_prediction(observed, cold, "restore four rows below max context")


def test_cancel(args, work):
    abandoned = tokens(8 * args.chunk, 500)
    following = tokens(3 * args.chunk, 501)
    with engine(args, work, "cancel", reuse=False, allow_old=True) as p:
        stopped = p.request(abandoned, count=0, cancel=True)
        assert stopped.resumed == 0 and not stopped.tokens
        observed = p.request(following)
        assert observed.resumed == 0
    log = (work / "cancel.log").read_text()
    drain = re.findall(r"\[convcache-test\] STOP drained (\d+) pending Engram slot\(s\)", log)
    assert len(drain) == 1 and int(drain[0]) > 0, "STOP did not drain a pending Engram fetch"
    with engine(args, work, "cold", reuse=False) as p:
        cold = p.request(following)
        assert cold.resumed == 0
        compare_prediction(observed, cold, "different history after STOP")


def test_cancel_resume(args, work):
    # STOP while the prompt is read: its finished chunks stay, for the same prompt and for one that leaves it inside them.
    chunk = args.chunk
    whole = tokens(8 * chunk, 510)
    with engine(args, work, "stopped") as p:
        assert not p.request(whole, count=0, cancel=True).tokens
        same = p.request(whole)
        assert 0 < same.resumed < len(whole) and same.resumed % chunk == 0, same.resumed
    kept = same.resumed
    other = whole[:kept - 100] + tokens(chunk, 511)
    with engine(args, work, "branch") as p:
        p.request(whole, count=0, cancel=True)
        branch = p.request(other)  # how many chunks were finished differs from run to run
        assert branch.resumed <= kept - 100 and branch.resumed % chunk == 0, branch.resumed
    with engine(args, work, "cold", reuse=False) as p:
        for label, prompt, result in (("same prompt after STOP", whole, same), ("another ending after STOP", other, branch)):
            cold = p.request(prompt)
            assert cold.resumed == 0
            compare_prediction(result, cold, f"{label} (resumed at {result.resumed})")


def test_rewinds(args, work):
    # A second rewind in a row must not use ring rows that the first text took.
    chunk = args.chunk
    ring = ((512 + chunk + 15) // 16) * 16
    limit = ring - 512 - 32
    first = tokens(6 * chunk, 520)
    end = len(first) - limit // 2
    second = first[:end] + tokens(10, 521)
    third = second[:end + 10 - limit] + tokens(2 * chunk, 522)
    with engine(args, work, "rewinds") as p:
        p.request(first, count=0)
        assert p.request(second, count=0).resumed == end
        observed = p.request(third)
        assert observed.resumed == 0, observed.resumed
    with engine(args, work, "cold", reuse=False) as p:
        compare_prediction(observed, p.request(third), "second rewind in a row")


def test_windows(args, work):
    # An edit further back than the rings reach goes on from a window saved in RAM, and a second one right after it too.
    # With --chunk 2048 --context 32768 this is an edit 5,000 tokens back in 20,000: 14,336 of the 15,000 common tokens are not read again.
    chunk = args.chunk
    n = min(20000, 40 * chunk, args.context - chunk)
    history = tokens(n, 530)
    common = n - n // 4
    start = common // chunk * chunk
    edited = history[:common] + [5000] + tokens(200, 531)  # 5000 is in no history: the branch is exactly here
    again = edited[:start - 1] + [5000] + tokens(200, 532)
    # Frozen placement stops promotions, but a growing KV can still reclaim
    # adaptive expert slots. That changes rounding even with identical KV.
    # Reserve enough for the longest request plus the forward lookahead.
    fixed_kv = {"HY4_KV_INIT_SLOTS": str(min(args.context, max(32768, n + 16)))}
    results = []
    for name, span in (("chunks", "0"), ("spans", "4")):
        with engine(args, work, name, settings={**fixed_kv, "STRATA_HY4_WINDOW_COPIES": "64", "HY4_LAYER_SPAN": span}) as p:
            p.request(history, count=0)
            first, second = p.request(edited), p.request(again)
            assert (first.resumed, second.resumed) == (start, start - chunk), (name, first.resumed, second.resumed)
            results.append((name, first, second))
        log = (work / f"{name}.log").read_text()
        assert f"going on from the window saved at {start} tokens" in log, name
        assert ("pinned, for the chunk ends inside a layer span" in log) == (name == "spans"), name
        # A pinned buffer alone does not prove that the engine processed a span.
        assert ("[span] prompt:" in log) == (name == "spans"), (name, log[-2000:])
    with engine(args, work, "off", settings={**fixed_kv, "STRATA_HY4_WINDOW_COPIES": "0", "HY4_LAYER_SPAN": "0"}) as p:
        p.request(history, count=0)
        cold_first = p.request(edited)
        assert cold_first.resumed == 0, cold_first.resumed
        p.request(tokens(chunk, 533), count=0)
        cold_second = p.request(again)
        assert cold_second.resumed == 0, cold_second.resumed
    assert "[windows]" not in (work / "off.log").read_text()
    for name, first, second in results:
        compare_prediction(first, cold_first, f"edit, {name}")
        compare_prediction(second, cold_second, f"second edit in a row, {name}")
        # compare_prediction allows a near-tie. This test also requires the same greedy IDs.
        assert first.tokens == cold_first.tokens, (name, first.tokens, cold_first.tokens)
        assert second.tokens == cold_second.tokens, (name, second.tokens, cold_second.tokens)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("engine", type=Path)
    parser.add_argument("model", type=Path)
    tests = {
        "live": test_live, "live-draft": test_live_draft, "disk": test_disk, "partial": test_partial,
        "boundary": test_boundary, "cancel": test_cancel, "cancel-resume": test_cancel_resume,
        "rewinds": test_rewinds, "windows": test_windows,
    }
    parser.add_argument("--case", required=True, choices=tests)
    parser.add_argument("--engram", type=Path)
    parser.add_argument("--fault-library", type=Path)
    parser.add_argument("--kv", default="q8", choices=["q8", "fp16"])
    parser.add_argument("--gpus", default="0")
    parser.add_argument("--chunk", type=int, default=512)
    parser.add_argument("--context", type=int, default=8192)
    parser.add_argument("--budget-gib", type=float, default=8)
    parser.add_argument("--ram-experts-gb", type=float, help="override the engine's RAM expert budget (GiB)")
    parser.add_argument("--timeout", type=int, default=900, help="seconds without a pipe line")
    parser.add_argument("--work-dir", type=Path, default=Path.cwd())
    args = parser.parse_args()
    if args.chunk < 256 or args.context <= 8 * args.chunk:
        parser.error("use a chunk of at least 256 and a context larger than eight chunks")
    if args.case == "cancel" and not args.engram:
        parser.error("cancel requires --engram")
    if args.case == "partial" and not args.fault_library:
        parser.error("partial requires --fault-library")
    with tempfile.TemporaryDirectory(prefix="hy4-cc-gpu-", dir=args.work_dir) as work:
        tests[args.case](args, Path(work).resolve())


if __name__ == "__main__":
    main()
