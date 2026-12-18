#!/usr/bin/env python3
"""Exercise the Hy4 host recorder against the production CPU cold path."""

import copy
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile


ROOT = Path(__file__).resolve().parents[3]
TOOL = ROOT / "terminal/tools/replay_cache_policy.py"


def model(path):
    # Three sparse S2_K bodies. Give the activation down-scale rows fp16 1.0.
    align = 4096
    down = 3072 + 18432 * 70
    size = down + 9216 * 70
    stride = (size + align - 1) & -align
    directory = bytearray(512 * 32)
    for expert in range(512):
        struct.pack_into("<HBB4xQII", directory, expert * 32, expert, 2, 2,
                         min(expert, 2) * stride, size, down)
    sec4 = align + len(directory)
    frame = bytearray(align)
    struct.pack_into("<8sIHH", frame, 0, b"STRATA\0\1", 0, 0, 6)
    for section in range(6):
        offset, length = {3: (align, len(directory)), 4: (sec4, 3 * stride)}.get(section, (0, 0))
        struct.pack_into("<QQ32xI12x", frame, 16 + 64 * section, offset, length, section)
    with path.open("wb") as stream:
        stream.write(frame)
        stream.write(directory)
        stream.truncate(sec4 + 3 * stride)
        for expert in range(3):
            stream.seek(sec4 + expert * stride)
            stream.write(b"\0\x3c" * 1536)


def checker(path, diagnostic=None, command="check"):
    result = subprocess.run([sys.executable, "-IB", str(TOOL), command, str(path)],
                            capture_output=True, text=True, timeout=60)
    if diagnostic is not None:
        assert result.returncode == 2 and diagnostic in result.stderr, result.stderr
        print(f"caught {path.stem}: {diagnostic}")
        return
    assert result.returncode == 0, result.stderr
    return json.loads(result.stdout)


def first(records, kind, **properties):
    return next(e for e in records if e["type"] == kind and all(e.get(k) == v for k, v in properties.items()))


def mutations(records, directory, mode):
    def write(name, diagnostic, change):
        data = copy.deepcopy(records)
        change(data)
        for seq, event in enumerate(data[1:-1], 1):
            event["seq"] = seq
        data[-1]["events"] = len(data) - 2
        path = directory / f"{name}.jsonl"
        path.write_text("".join(json.dumps(e) + "\n" for e in data))
        checker(path, diagnostic)

    def drop_skips(data, field):
        first(data, "request_end")["hy4_dispatch"][field] = 0
        for event in data:
            if event["type"] == "route":
                for row in event["row_info"]:
                    row.pop(field, None)

    def receipt(data, **updates):
        first(data, "request_end")["hy4_work"].update(updates)
        data[-1]["hy4_work"].update(updates)

    write(f"{mode}-missing-cpu-skips", "Hy4 engine work differs from recorded work: cpu_skips",
          lambda d: drop_skips(d, "cpu_skips"))
    write(f"{mode}-missing-peer-tail-skips", "Hy4 engine work differs from recorded work: tail",
          lambda d: drop_skips(d, "peer_tail_skips"))
    write(f"{mode}-trailer-work", "Hy4 engine work differs from trailer",
          lambda d: d[-1]["hy4_work"].update(generated=0))
    write(f"{mode}-cold-errors", "Hy4 engine work differs from recorded work: cold_errors",
          lambda d: receipt(d, cold_errors=1))
    write(f"{mode}-too-many-generated", "Hy4 generated count differs from target work",
          lambda d: receipt(d, generated=5))
    for field in ("prompt_bytes", "prompt_copies", "decode_copies", "verify_steps", "offered", "accepted", "discarded"):
        write(f"{mode}-engine-{field}", f"Hy4 engine work differs from recorded work: {field}",
              lambda d: receipt(d, **{field: 0}))
    if mode != "detailed":
        def excessive_skips(data):
            first(data, "request_end")["hy4_dispatch"]["cpu_skips"] = 5
            receipt(data, cpu_skips=5)

        def omit_layer(data):
            forward = first(data, "forward", sequence=2)
            forward.update(visits=40, assignments=640, full_rows=0, partial=True)
            end = first(data, "request_end")
            end["counters"] = [c for c in end["counters"] if c[:2] != ["decode", 40]]
            data[-1]["assignments"] -= 16
            for event in (end, data[-1]):
                for field in ("hits", "lookups"):
                    event["engine_work"][field] -= 16

        write("too-many-skips", "Hy4 CPU skips exceed peer assignments", excessive_skips)
        write("anchor-missing", "Hy4 verify path must keep its anchor first",
              lambda d: first(d, "commit").update(accepted_path=[1, 2, 3], kept_rows=[1, 2]))
        write("layer-missing", "Hy4 target forward omitted a routed layer", omit_layer)
        return

    write("wrong-cpu-subblock", "invalid Hy4 CPU subblock geometry",
          lambda d: first(d, "route", phase="prompt", layer=10).update(cpu_subblock_rows=256))
    write("missing-cpu-skip-row", "Hy4 dispatch differs from detailed routes: cpu_skips",
          lambda d: first(d, "route", phase="prompt", layer=0)["row_info"][512].pop("cpu_skips"))
    write("cpu-skip-on-non-peer", "invalid Hy4 cpu_skips annotation for peer routes",
          lambda d: first(d, "route", phase="prompt", layer=0)["row_info"][0].update(cpu_skips=[0]))

    def omit_span(data):
        span = first(data, "movement", projection="down")
        first(data, "request_end")["movement_bytes"] -= span["bytes"]
        data.remove(span)

    write("missing-span", "Hy4 cold projection coverage", omit_span)
    write("wrong-file-offset", "Hy4 cold projection offset or timing",
          lambda d: first(d, "movement", projection="down").update(file_offset=
                first(d, "movement", projection="down")["file_offset"] + 4096))

    def oversized_read(data):
        span = first(data, "movement", projection="down")
        span["bytes"] = span["requested_bytes"] + 1
        first(data, "request_end")["movement_bytes"] += 1

    def omit_cold_hit(data):
        data.remove(first(data, "movement", reason="cold-hit"))
        first(data, "request_end")["hy4_dispatch"]["cold_hits"] = 0
        receipt(data, cold_hits=0)

    def mislabel_cold_hit(data):
        route = first(data, "route", phase="prompt", layer=0)
        route["row_info"][512]["lanes"][0] = 6
        expert = next(c for c in first(data, "request_end")["counters"] if c[:4] == ["prompt", 0, 0, 2])
        expert[10][4], expert[10][6] = 0, 2

    def wrong_eviction(data):
        demand = next(e for e in data if e.get("reason") == "cold-demand" and "evicted" in e)
        demand["evicted"] = [0, (demand["evicted"][1] + 1) % 3]

    write("oversized-read", "Hy4 cold projection offset or timing", oversized_read)
    write("missing-cold-hit", "missing or extra Hy4 cold subblock work", omit_cold_hit)
    write("wrong-cold-source", "Hy4 cold source disagrees with lane", mislabel_cold_hit)
    write("wrong-eviction", "Hy4 cold eviction has the wrong slot owner", wrong_eviction)
    write("slot-owner", "Hy4 cold hit has the wrong slot owner",
          lambda d: first(d, "movement", reason="cold-hit").update(storage_slot=
                1 - first(d, "movement", reason="cold-hit")["storage_slot"]))
    write("ready-without-copy", "ready without a pending copy",
          lambda d: d.remove(first(d, "movement", reason="hy4-decode-promote")))
    write("ready-before-copy", "Hy4 placement ready without pending copy",
          lambda d: first(d, "ready").update(ready_ns=
                first(d, "movement", reason="hy4-decode-promote")["observed_ns"] - 1))

    def duplicate_copy(data):
        pending = first(data, "movement", reason="hy4-decode-promote")
        data.insert(data.index(pending), copy.deepcopy(pending))

    write("duplicate-pending", "slot has two pending copies", duplicate_copy)
    write("wrong-projection", "Hy4 cold projection coverage",
          lambda d: first(d, "movement", projection="down").update(projection="gate"))
    write("wrong-timing", "Hy4 cold projection offset or timing",
          lambda d: first(d, "movement", projection="down").update(consumed_ns=1))
    write("engine-cpu-pairs", "Hy4 engine work differs from recorded work: cpu_pairs",
          lambda d: first(d, "request_end")["hy4_work"].update(cpu_pairs=3))
    write("wrong-verdict", "Hy4 kept rows must be a nonempty prefix",
          lambda d: first(d, "commit").update(kept_rows=[0, 1]))
    write("wrong-device", "Hy4 route has the wrong stage or primary device",
          lambda d: first(d, "route", phase="verify", layer=0).update(device=1))
    write("wrong-stage", "Hy4 route has the wrong stage or primary device",
          lambda d: first(d, "route", phase="verify", layer=0).update(stage=1))
    write("wrong-parent", "Hy4 kept rows do not follow verification parents",
          lambda d: [e["row_info"][2].update(parent=1) for e in d
                     if e["type"] == "route" and e["phase"] == "verify"])

    def resident_mislabel(data):
        route = first(data, "route", phase="verify", layer=0)
        route["row_info"][0]["lanes"][0] = 3  # Expert 19 is now installed in the card pool.
        end = first(data, "request_end")
        expert = next(c for c in end["counters"] if c[:4] == ["verify", 0, 0, 19])
        expert[6:10] = [0, 1, 0, expert[8]]
        expert[10][0], expert[10][3] = 0, 1
        for work in (end["engine_work"], data[-1]["engine_work"]):
            work["hits"] -= 1
            work["lookups"] -= 1
            work["staged"] += 1

    write("resident-mislabel", "Hy4 placement disagrees with execution lane", resident_mislabel)


def main():
    binary = Path(sys.argv[1]).resolve()
    mode, = sys.argv[3:]
    output = Path(sys.argv[2])
    output.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, STRATA_CPUEXP_COLD_IO="buffered", STRATA_CPUEXP_COLD_CACHE_MB="1",
               STRATA_CPUEXP_COLD_READERS="2", STRATA_CPUEXP_PIN="0")
    with tempfile.TemporaryDirectory(prefix="hy4-host-", dir=output) as tmp:
        directory = Path(tmp)
        shard = directory / "cpu.strata"
        model(shard)
        faults = ("duplicate", "missing-visit", "bad-fence", "drop", "ring-full", "aborted-request",
                  "failed-forward", "wrong-verify-size", "double-verify", "skip-on-card", "wave-not-ready",
                  "movement-burst")
        for fault in ("none", *faults) if mode == "detailed" else ("none",):
            trace = directory / f"{mode}-{fault}.jsonl"
            subprocess.run([str(binary), str(trace), str(shard), mode, fault],
                           check=True, env=env, timeout=40)
            if fault == "movement-burst":
                result = checker(trace)
                assert result["hy4_work"]["promotes"] == 32
                records = [json.loads(line) for line in trace.read_text().splitlines()]
                moves = [e for e in records if e.get("reason") in
                         ("hy4-decode-promote", "hy4-promote-ready", "hy4-reclaim")]
                assert len(moves) == 404 and len({e["timestamp_ns"] for e in moves}) == 1
                print("movement-burst: 32 promotions, 32 ready boundaries and 340 reclaims in one packet")
                continue
            if fault != "none":
                trailer = json.loads(trace.read_text().splitlines()[-1])
                field = "invalid_rows" if fault == "skip-on-card" else "dropped_records"
                assert trailer[field] > 0, f"{fault} did not increment {field}"
                checker(trace, "expert-use stream is incomplete")
                continue
            result = checker(trace)
            assert result["visits"] == 41 and result["top_k"] == 16 and result["assignments"] == 518 * 656 - 1
            assert result["committed_rows"] == 2 and result["rejected_rows"] == 1 and result["discarded_rows"] == 1
            work = result["hy4_work"]
            assert work["cpu_pairs"] == 4 and work["cold_reads"] == 3 and work["cpu_skips"] == 2
            assert work["tail"] == 2 and result["tail_dropped"] == 1
            assert result["engine_work"]["peer"] == 4 and result["engine_work"]["copies"] == 2
            records = [json.loads(line) for line in trace.read_text().splitlines()]
            repeated = next(c for c in first(records, "request_end")["counters"] if c[:4] == ["prompt", 0, 0, 2])
            assert repeated[4:6] == [2, 2], "CPU invocations must be counted per subblock"
            print(f"{mode}: {result['assignments']} assignments, {work['cpu_skips']} CPU skips, "
                  f"{work['tail']} CPU tail skips ({result['tail_dropped']} dropped route), 2 prompt copies")
            if mode == "detailed":
                replay = checker(trace, command="detailed")["full_capacity"][0]["totals"]
                assert replay["checked_card_assignments"] == result["assignments"]
                assert replay["pending_copies_at_end"] == 0
            mutations(records, directory, mode)


if __name__ == "__main__":
    main()
