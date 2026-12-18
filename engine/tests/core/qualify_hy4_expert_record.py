#!/usr/bin/env python3
"""Qualify one local Hy4 stdin session. Run this on the GPU test host."""

import argparse
from collections import Counter
import json
import os
from pathlib import Path
from queue import Empty, Queue
import subprocess
import sys
from threading import Thread
from time import monotonic


ROOT = Path(__file__).resolve().parents[3]
TOOL = ROOT / "terminal/tools/replay_cache_policy.py"
CASES = ("resident", "peer", "mapped", "cpu", "gather", "full", "adapt", "cold", "verify", "verify-stop", "tail")
KNOBS = ("HY4_", "STRATA_")


def require(ok, message):
    if not ok:
        raise SystemExit(message)


def config(args):
    env = {key: value for key, value in os.environ.items() if not key.startswith(KNOBS)}
    if args.mode != "off":
        env.update(STRATA_EXPERT_RECORD=str(args.output / "trace.jsonl"), STRATA_EXPERT_RECORD_MODE=args.mode)

    case = args.case
    env["HY4_GPU_GRAPH"] = str(args.graph)
    env["HY4_EXPERT_VRAM_GB"] = args.vram_gb  # the multi-card loader takes its primary budget here
    env["HY4_CPU_EXPERTS"] = "0" if case == "mapped" else "1"
    if case in ("cpu", "cold", "tail"):
        env.update(HY4_PF_MIN_T=str(args.chunk + 1), HY4_DEC_PCIE_SHARE="0")
    if case in ("gather", "full"):
        env.update(HY4_PF_MIN_T="128", HY4_DEC_PCIE_SHARE="1", HY4_PF_CPU_FRAC="0",
                   HY4_PF_BOUNCE=str(args.bounce),
                   HY4_PF_GATHER_MAX_T=str(args.chunk + (1 if case == "gather" else 0)))
    if case == "adapt":
        env.update(HY4_VCACHE_FRAC="0.35", HY4_VCACHE_MAX_SWAPS="8")
    if case == "cold":
        env.update(STRATA_CPUEXP_COLD_CACHE_MB=str(args.cold_mib), STRATA_CPUEXP_COLD_IO="direct")
    gpu_switch = "--gpus" if "," in args.gpus else "--gpu"
    argv = [] if args.nice is None else ["nice", "-n", str(args.nice)]
    argv += [str(args.engine), "--serve", "--native", str(args.model),
            gpu_switch, args.gpus, "--max-context", str(args.ctx), "--chunk", str(args.chunk),
            "--vram-experts-gb", args.vram_gb, "--ram-experts-gb", args.ram_gb]
    argv += ["--engram", str(args.engram)] if args.engram else ["--no-engram"]
    if case.startswith("verify"):
        argv += ["--draft", "dfly2", "--spec-k", "5", "--spec-fixed", "--spec-tree", "1"]
        if args.sabotage:
            argv += ["--spec-sabotage"]
        if args.dfly_override:
            argv += ["--dfly-override", str(args.dfly_override)]
    else:
        argv += ["--draft", "off"]
    if case == "tail":
        argv += ["--tail-skip", "4"]
    return argv, env


def run_session(args):
    argv, env = config(args)
    config_receipt = {"argv": argv, "env": {k: v for k, v in env.items() if k.startswith(KNOBS)
                      or k in ("CUDA_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES")}}
    (args.output / "launch.json").write_text(json.dumps(config_receipt, indent=2, sort_keys=True) + "\n")
    prompt = ",".join(args.tokens.read_text().replace(",", " ").split())
    prompt_rows = len(prompt.split(","))
    require(prompt.strip() and prompt_rows + args.generate + 16 <= args.ctx, "prompt does not fit context")
    deadline = monotonic() + args.timeout
    rid = "hy4-" + args.case
    lines = Queue()
    tokens = []

    with (args.output / "engine.stderr").open("w") as stderr, (args.output / "protocol.log").open("w") as log:
        proc = subprocess.Popen(argv, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                stderr=stderr, text=True, bufsize=1)

        def collect():
            for line in proc.stdout:
                lines.put(line.rstrip())
            lines.put(None)

        reader = Thread(target=collect, daemon=True)
        reader.start()

        def receive():
            try:
                line = lines.get(timeout=max(0, deadline - monotonic()))
            except Empty:
                raise SystemExit("Hy4 native protocol timed out") from None
            require(line is not None, "Hy4 exited before completing its protocol")
            print(line, file=log, flush=True)
            return line

        def send(command):
            proc.stdin.write(command + "\n")
            proc.stdin.flush()

        try:
            while not (line := receive()).startswith("READY "):
                require(not line.startswith("ERR "), line)
            rid_key = ""
            if not args.baseline_protocol:
                require("rid" in line.split()[2:], "READY did not advertise rid")
                for bad in ("rid=", "rid=bad.id", "rid=one rid=two"):
                    send(f"GEN 1 {bad} 1")
                    require(receive() == "ERR malformed or duplicate rid", f"accepted invalid {bad}")
                rid_key = f" rid={rid}"
            send(f"GEN {args.generate}{rid_key} temperature=0 seed=1 {prompt}")
            while not (line := receive()).startswith("DONE "):
                require(not line.startswith("ERR "), line)
                if line.startswith("T "):
                    tokens.append(int(line.split()[1]))
                    if args.case == "verify-stop" and len(tokens) == 4:
                        send("STOP")
            parts = line.split()
            require(int(parts[1]) == len(tokens) and int(parts[2]) == prompt_rows,
                    "DONE counters disagree with the protocol")
            require(parts[5] == ("cancel" if args.case == "verify-stop" else "length"),
                    f"DONE did not reach the requested finish condition: {line}")
            send("QUIT")
            require(proc.wait(timeout=max(0, deadline - monotonic())) == 0, "Hy4 failed during shutdown")
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait()
            reader.join()
            proc.stdin.close()
            proc.stdout.close()
    result = {"rid": rid, "tokens": tokens, "prompt": prompt_rows, "prompt_ms": float(parts[3]),
              "decode_ms": float(parts[4]), "finish": parts[5]}
    (args.output / "receipt.json").write_text(json.dumps(result) + "\n")
    return result


def check_trace(args, receipt):
    trace = args.output / "trace.jsonl"
    def run(command):
        result = subprocess.run([sys.executable, "-IB", str(TOOL), command, str(trace)],
                                text=True, capture_output=True, timeout=args.timeout)
        require(not result.returncode, result.stderr)
        (args.output / (command + ".json")).write_text(result.stdout)
        return json.loads(result.stdout)

    check = run("check")
    events = [json.loads(line) for line in trace.read_text().splitlines()]
    req, = [e for e in events if e["type"] == "request_end"]
    work = req["hy4_work"]
    require(req["request"] == receipt["rid"] and work["prompt"] == receipt["prompt"]
            and work["generated"] == len(receipt["tokens"]), "capture differs from native GEN/DONE")
    require(check["full_row_assignments"] == 656 and check["full_rows"] > 0, "Hy4 geometry is incomplete")
    if args.case not in ("verify", "verify-stop", "tail"):
        require(work["decode"] == len(receipt["tokens"]) - 1, "missing ordinary decode target rows")
    lanes = Counter()
    for row in req["counters"]:
        lanes.update(dict(enumerate(row[10])))
    case = args.case
    if case == "resident":
        require(lanes[0] == check["assignments"], "resident case did not execute entirely on the primary card")
    if case == "peer":
        peer_bodies = {tuple(c[1:4:2]) for c in req["counters"] if c[10][1]}
        pools = {p["tier"]: {tuple(b) for b in p["slots"]} for p in events[0]["pools"] if p["role"] == "peer"}
        for dev in args.gpus.split(",")[1:]:
            require(peer_bodies & pools.get(f"gpu{int(dev)}", set()),
                    f"peer case recorded no expert execution from the gpu{dev} pool")
    if case == "mapped":
        require(lanes[2] > 0, "mapped case recorded no GPU reads of mapped RAM")
    if case in ("cpu", "cold"):
        require(work["cpu_pairs"] > 0, "case did not exercise the CPU experts")
    if case in ("gather", "full"):
        require(lanes[3] > 0, "case did not execute staged RAM experts")
    if case == "cold":
        require(work["cold_reads"] > 0 and work["cold_hits"] > 0 and lanes[6] > 0,
                "cold case needs both cold loads and cold-cache reuse")
    if case == "adapt":
        require(work["promotes"] > 0, "adaptive case recorded no published promotions")
    if case in ("verify", "verify-stop"):
        require(work["drafts"] > 0 and work["verify"] > 0 and work["kept"] > 0 and work["rejected"] > 0,
                "verify case needs drafts, verifier rows and both verdict outcomes")
        if case == "verify-stop" and events[0].get("hy4_format") == 2:
            require(work["discarded"] > 0, "STOP did not cut any target-accepted rows in this run")
    if case == "tail":
        require(check["tail_dropped"] > 0, "tail case did not skip any routed picks")
    if args.require_branch:
        require(any(row["branch"] > 0 and row["parent"] != row["branch"] - 1
                    for event in events if event["type"] == "route" and event["phase"] == "verify"
                    for row in event["row_info"]), "no branched target verification was recorded")
    if args.mode == "detailed":
        replay = run("detailed")["full_capacity"][0]["totals"]
        require(replay["checked_card_assignments"] == check["assignments"]
                and replay["pending_copies_at_end"] == 0,
                "detailed replay did not check every assignment or drain every pending copy")
        moves = [e for e in events if e["type"] == "movement"]
        if case in ("gather", "full"):
            require(any(m["reason"] == f"prompt-stage-hy4-{case}" for m in moves),
                    "case did not use the requested prompt streaming path")
            require(work["streamed_bytes"] > 0, "case did not exercise decode staging")
            if case == "full" and args.bounce == 0:
                require(any(m["reason"] == "prompt-stage-hy4-full" and m["source"] == "pinned-arena"
                            for m in moves), "direct DMA qualification fell back to the bounce buffers")
        if case == "adapt":
            require(any(e["type"] == "ready" for e in events),
                    "adaptive case recorded no ready boundary for a pending copy")
        if case == "cold":
            reads = [m for m in moves if m["reason"] == "cold-demand-read"]
            require({m["projection"] for m in reads} >= {"gate+up", "down"}
                    and any(m["subblock"] >= 512 for m in reads),
                    "cold case did not read both projections across multiple subblocks")
    print(json.dumps(check))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=CASES)
    parser.add_argument("--mode", choices=("off", "counters", "detailed"), default="detailed")
    for option in ("engine", "model", "tokens", "output"):
        parser.add_argument("--" + option, type=lambda s: Path(s).resolve(), required=True)
    for option in ("engram", "dfly-override", "compare"):
        parser.add_argument("--" + option, type=lambda s: Path(s).resolve())
    for option in ("gpus", "vram-gb", "ram-gb"):
        parser.add_argument("--" + option, required=True)
    for option, default in (("ctx", 4096), ("chunk", 1024), ("generate", 16),
                            ("cold-mib", 128), ("timeout", 900)):
        parser.add_argument("--" + option, type=int, default=default)
    parser.add_argument("--graph", type=int, choices=(0, 1), default=1)
    parser.add_argument("--bounce", type=int, choices=(0, 1), default=1)
    parser.add_argument("--nice", type=int, choices=range(20), metavar="N",
                        help="lower engine priority for qualification, omit for overhead timing")
    parser.add_argument("--sabotage", action="store_true", help="replace proposed tokens to exercise rejection")
    parser.add_argument("--require-branch", action="store_true", help="require a branched verify target graph")
    parser.add_argument("--baseline-protocol", action="store_true",
                        help="use the pre-rid protocol for an off-mode baseline binary")
    args = parser.parse_args()
    ordinals = args.gpus.split(",")
    require(all(gpu.isascii() and gpu.isdecimal() for gpu in ordinals)
            and len({int(gpu) for gpu in ordinals}) == len(ordinals), "provide explicit, distinct GPU ordinals")
    require(args.case not in ("adapt", "resident") or len(ordinals) == 1, "case requires a single GPU")
    require(args.case != "peer" or len(ordinals) > 1, "peer case requires at least two GPUs")
    require(not args.baseline_protocol or args.mode == "off", "baseline protocol requires off mode")
    require(not args.require_branch or args.case.startswith("verify") and args.mode == "detailed",
            "branch qualification requires a detailed verify run")
    require(not args.sabotage or args.case.startswith("verify"), "sabotage requires a verify case")
    args.output.mkdir(parents=True, exist_ok=True)
    receipt = run_session(args)
    if args.mode != "off":
        check_trace(args, receipt)
    if args.compare:
        baseline = json.loads(args.compare.read_text())
        require(receipt["tokens"] == baseline["tokens"] and receipt["finish"] == baseline["finish"],
                "token or finish parity failed")
        print("Token and finish parity passed")
    print(json.dumps(receipt))


if __name__ == "__main__":
    main()
