#!/usr/bin/env python3
"""Qualify Ornith expert recording over the engine's stdin protocol on a GPU rig."""

import argparse
import json
import os
from pathlib import Path
from queue import Empty, Queue
import re
import subprocess
from threading import Thread
from time import monotonic

ROOT = Path(__file__).resolve().parents[3]
BATCH_VERIFY = {"verify", "verify-accepted"}
MULTI_CHUNK = {"multi-chunk", "multi-chunk-interleaved"}
CASES = ("primary", "mixed-stage", "cpu", "peer", "rebalance", "verify", "verify-accepted",
         "solo-verify", "multi-chunk", "multi-chunk-interleaved", "resident")
TWO_CARDS = {"peer", "rebalance"}
EXPERT_SLOTS = 64  # One quarter of Ornith's 256 experts per layer.
HYBRID_ROWS = 8
VRAM_MARGIN_MIB = 256


def require(condition, message):
    if not condition:
        raise SystemExit(message)


def check_placement(config, stderr):
    if config.case == "resident":
        require("every routed expert in VRAM (" in stderr,
                "resident case needs every routed expert in VRAM; see engine.err")
    else:
        hybrid = re.search(r"hybrid experts: (\d+) of \d+ per layer in VRAM .*?"
                           r"batch of <= (\d+) rows .*?\(([\d.]+) GiB staging\)", stderr)
        require(hybrid and int(hybrid[1]) == EXPERT_SLOTS and int(hybrid[2]) == HYBRID_ROWS
                and float(hybrid[3]) > 0, "expected fixed primary slots and streamed prompts; see engine.err")
    if config.case in TWO_CARDS:
        peer = re.search(r"CUDA1: .* on the second card \((\d+) of \d+ per layer", stderr)
        require(peer and int(peer[1]) == EXPERT_SLOTS and "CUDA1: the batch's peer share is live" in stderr,
                "expected fixed peer slots and live peer execution; see engine.err")

    # The base binary prints its chosen path but predates the placement headroom diagnostics.
    if config.baseline_protocol:
        return {}
    headroom = {}
    for card in ("primary", "peer") if config.case in TWO_CARDS else ("primary",):
        match = re.search(rf"{card} expert placement headroom: (\d+) MiB", stderr)
        require(match, f"missing {card} expert placement headroom; see engine.err")
        headroom[card] = int(match[1])
        require(headroom[card] >= VRAM_MARGIN_MIB,
                f"{card} expert placement has {headroom[card]} MiB headroom; needs {VRAM_MARGIN_MIB} MiB")
    return headroom


def recheck_chunks(config, forwards, requests, receipts):
    interleaved = config.case == "multi-chunk-interleaved"
    generated = int(receipts["batch_done"][1]) if interleaved else 1
    main_slot = requests[f"ornith-{config.case}"]["slot"]
    require(requests[f"ornith-{config.case}"]["rows"] == [4 * config.chunk, 0, 4 * config.chunk, 0],
            "multi-chunk request did not execute all four prompt/MTP pairs")
    main = [(i, f) for i, f in enumerate(forwards) if f[0] == main_slot]
    expected = [
        (main_slot, phase, start, config.chunk)
        for start in range(0, 4 * config.chunk, config.chunk)
        for phase in ("prompt", "draft")
    ]
    require([f for _, f in main] == expected, "wrong multi-chunk forward boundaries")
    for (prompt, _), (draft, _) in zip(main[::2], main[1::2]):
        require(prompt + 1 == draft, "prompt and MTP chunk packets were not consecutive")
    if interleaved:
        require(requests[f"ornith-{config.case}-lead"]["rows"] == [config.chunk, generated - 1, config.chunk, 0],
                "leading slot decode or prompt rows differ from protocol")
        for (draft, _), (next_prompt, _) in zip(main[1::2], main[2::2]):
            require(any(slot == 1 and phase == "decode" for slot, phase, _, _ in forwards[draft + 1:next_prompt]),
                    "slot 1 did not decode between consecutive slot 0 chunks")


def recheck(config, trace, receipts, output):
    command = ["python3", "-IB", str(ROOT / "terminal/tools/replay_cache_policy.py")]
    totals = json.loads(subprocess.check_output([*command, "check", str(trace)], text=True))
    require(totals["full_row_assignments"] == 320 and totals["partial_target_rows"] == 0
            and totals["dropped_records"] == 0, "wrong Ornith target coverage")
    work = totals["ornith_work"]
    prompt_chunks = 5 if config.case == "multi-chunk-interleaved" else 4 if config.case in MULTI_CHUNK else 1
    require(totals["rows"]["prompt"] == prompt_chunks * config.chunk, "wrong prompt coverage")
    require(work["check_bad"] == 0 and work["peer_prompt_refusals"] == 0, "unexpected peer fault")
    if config.case in ("primary", "mixed-stage", "resident"):
        require(work["cpu"] == work["peer"] == work["hybrid_card"] == 0,
                "primary-only case ran hybrid or peer dispatch")
    if config.case != "resident":
        require(work["stage_ram_copies"] > 0, "streamed prompt did not copy from RAM")
    else:
        require(work["stage_ram_copies"] == 0, "resident prompt copied from RAM")
    if config.case == "mixed-stage":
        require(work["stage_card_copies"] > 0, "streamed prompt did not copy primary slots")
    else:
        require(work["stage_card_copies"] == 0, "unexpected staging from primary slots")
    if config.case in {"cpu", "solo-verify"} | BATCH_VERIFY:
        require(work["cpu"] > 0 and work["peer"] == 0, "CPU hybrid path was not reached")
    if config.case in TWO_CARDS:
        require(work["cpu"] > 0 and work["peer"] > 0 and work["hybrid_card"] > 0
                and work["cpu_skips"] == work["peer"], "three-way dispatch or CPU skips were not reached")
    if config.case == "rebalance":
        require(work["primary_swaps"] > 0 and work["peer_swaps"] > 0,
                "primary or peer replacements were not reached")
    if config.case == "verify":
        require(totals["routed_draft_rows"] > 0 and totals["rejected_rows"] > 0,
                "the batch length limit did not reject a real verification row")
    if config.case not in BATCH_VERIFY:
        require(tuple(map(int, receipts["done"][3:5])) == (work["accepted"], work["offered"]),
                "verification ledger differs from engine DONE")
    if config.case == "verify-accepted":
        require(work["accepted"] > 0, "batch MTP did not keep a proposal")
    if config.case in BATCH_VERIFY:
        require(totals["committed_rows"] + totals["rows"]["decode"] == int(receipts["batch_done"][1]) - 1,
                "committed batch rows differ from emitted tokens")
    elif config.case not in MULTI_CHUNK and config.case != "solo-verify":
        require(totals["rows"]["decode"] == int(receipts["done"][0]) - 1,
                "decode work differs from emitted tokens")

    requests, commits, forwards, reasons = {}, [], [], set()
    sequence = 0
    with trace.open() as stream:
        for line in stream:
            event = json.loads(line)
            if event["type"] == "request_end":
                requests[event["request"]] = {k: event[k] for k in ("slot", "rows", "ornith_prompt_rows")}
            elif event["type"] == "commit":
                commits.append((event["committed_rows"], event["rejected_rows"]))
            elif event["type"] == "movement":
                reasons.add(event["reason"])
            elif event["type"] == "route" and config.case in MULTI_CHUNK and sequence != event["sequence"]:
                sequence = event["sequence"]
                info = event["row_info"]
                forwards.append((info[0]["slot"], info[0]["phase"], info[0]["position"], len(info)))
    expected_ids = {f"ornith-{config.case}"}
    if config.case == "multi-chunk-interleaved":
        expected_ids.add(f"ornith-{config.case}-lead")
    require(requests.keys() == expected_ids, "request did not preserve its rid")
    if config.case in MULTI_CHUNK:
        recheck_chunks(config, forwards, requests, receipts)
    if config.case == "solo-verify":
        pos = config.chunk
        offered_per_window = []
        for kept, rejected in commits:
            offered = kept + rejected - 1
            require(offered == min(2, 31 - pos % 32), "solo window did not stop at the rebalance boundary")
            offered_per_window.append(offered)
            pos += kept
        generated = int(receipts["done"][0])
        require(generated >= 40 and 0 in offered_per_window and 2 in offered_per_window,
                "solo MTP did not exercise a shortened and a full window across the rebalance boundary")
        require(generated - 1 <= totals["committed_rows"] <= generated + 1 and totals["rows"]["decode"] == 0,
                "unexpected solo decode work")
        require(totals["routed_draft_rows"] > config.chunk, "solo MTP did not run routed draft steps")

    stderr = (output / "engine.err").read_text()
    hybrid = re.search(r"hybrid experts: (\d+) of \d+ batch entries on the GPU .*?, (\d+) on the CPU pool"
                       r" in .*?, (\d+) slot replacements", stderr)
    if hybrid:
        require(tuple(map(int, hybrid.groups())) == (work["hybrid_card"], work["cpu"], work["primary_swaps"]),
                "hybrid ledger differs from engine stderr")
    elif config.case != "resident":
        require(False, "missing engine hybrid summary")
    if config.case in TWO_CARDS:
        tier = re.search(r"tier summary: (\d+) rows on card \d+, (\d+) misses to the CPU pool", stderr)
        peer = re.search(r"peer share: (\d+) batch entries on card \d+ in (\d+) layer launches", stderr)
        require(tier and tuple(map(int, tier.groups())) == (work["tier_hits"], work["tier_misses"]),
                "peer tier ledger differs from engine stderr")
        require(peer and tuple(map(int, peer.groups())) == (work["peer"], work["peer_launches"]),
                "peer execution ledger differs from engine stderr")
        if config.case == "rebalance":
            swaps = re.search(r"peer tier motion: (\d+) swap\(s\)", stderr)
            require(swaps and int(swaps[1]) == work["peer_swaps"], "peer swap ledger differs from engine stderr")
    if config.case in BATCH_VERIFY:
        verdict = re.search(r"slot 0: (\d+) of (\d+) MTP proposals accepted", stderr)
        require(verdict and tuple(map(int, verdict.groups())) == (work["accepted"], work["offered"]),
                "verification ledger differs from engine stderr")

    if config.mode == "detailed":
        replay = subprocess.check_output([*command, "detailed", str(trace), "--policies", "engine",
                                          "--scales", "1"])
        (output / "replay.json").write_bytes(replay)
        placed = json.loads(replay)["full_capacity"][0]["totals"]
        require(placed["checked_card_assignments"] == totals["assignments"] and placed["pending_copies_at_end"] == 0,
                "placement replay did not check every assignment")
        if config.case != "resident":
            require("q36-stage-ram" in reasons, "streamed prompt did not copy from RAM")
        if config.case == "mixed-stage":
            require("q36-stage-card" in reasons, "streamed prompt did not copy primary slots")
        if config.case == "rebalance":
            require({"q36-primary-swap", "q36-peer-swap"} <= reasons, "missing detailed replacements")
    receipts["completeness"] = totals


def run(config):
    output = config.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    trace = output / "expert-use.jsonl"
    # Start with a clean environment so inherited engine and CUDA controls cannot change the case.
    env = {"PATH": os.defpath, "LC_ALL": "C", "CUDA_VISIBLE_DEVICES": config.gpus,
           "STRATA_Q36_PLACE_DEBUG": "1"}
    interleaved = config.case == "multi-chunk-interleaved"
    if interleaved:
        env["STRATA_Q36_READ_WINDOWS"] = "1"
    if config.mode != "off":
        env.update(STRATA_EXPERT_RECORD=str(trace), STRATA_EXPERT_RECORD_MODE=config.mode)
    prompt_length = (4 if config.case in MULTI_CHUNK else 1) * config.chunk
    context = max(2048, prompt_length + 97)
    cmd = ["nice", "-n", "19", str(config.engine.resolve()), "--serve", "--model", str(config.model.resolve()),
           "--max-context", str(context), "--chunk", str(config.chunk), "--hybrid-rows", str(HYBRID_ROWS),
           "--kv", "int8", "--cpu-threads", "4"]
    if config.case != "resident":
        cmd += ["--expert-slots", str(EXPERT_SLOTS)]
        env["STRATA_Q36_KEEP_STAGING"] = "1"
    else:
        env.update(STRATA_Q36_KEEP_PACKED="1", STRATA_Q36_NO_MTP_CPU="1")
    if config.case == "mixed-stage":
        env["STRATA_Q36_STREAM_MIXED"] = "1"
    if config.case in TWO_CARDS:
        # Q36's cumulative stderr peer launch summary includes warmup.
        # Use a fresh ledger for the independent stderr cross-check.
        cmd += ["--peer-device", "1", "--peer-slots", str(EXPERT_SLOTS), "--peer-reserve-mib", "768", "--no-warmup"]
    if config.case == "rebalance":
        env["STRATA_Q36_PEER_SWAP_QUIET"] = "1"
    else:
        env.update(STRATA_Q36_FIXED_SLOTS="1", STRATA_Q36_PEER_FIXED="1")
    if config.case in BATCH_VERIFY:
        cmd += ["--mtp", "2", "--batch", "2", "--batch-mtp"]
    elif config.case in MULTI_CHUNK or config.case == "solo-verify":
        cmd += ["--mtp", "2"]
        if interleaved:
            cmd += ["--batch", "2"]
    if config.tokens:
        prompt = [int(token) for token in re.split(r"[,\s]+", config.tokens.read_text().strip())]
        require(len(prompt) == prompt_length, f"--tokens must contain {prompt_length} IDs for this case")
    else:
        # Fixed token IDs for the gate. Use --tokens for a different workload.
        pattern = (198, 40, 284, 220, 16, 198, 785, 471, 11, 198, 14, 17, 198, 784, 25, 198)
        prompt = [pattern[i % len(pattern)] for i in range(prompt_length)]
    budget = 1 if config.case in {"primary", "mixed-stage"} | MULTI_CHUNK else 2 if config.case == "verify" else 97

    receipt = {"case": config.case, "mode": config.mode, "gpus": config.gpus, "command": cmd,
               "environment": env, "tokens": []}
    (output / "launch.json").write_text(json.dumps(receipt, indent=2) + "\n")
    deadline = monotonic() + config.timeout
    received = Queue()
    with (output / "engine.out").open("w") as log, (output / "engine.err").open("w") as err:
        with subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=err,
                              env=env, text=True, bufsize=1) as proc:
            def read_output():
                for line in proc.stdout:
                    log.write(line)
                    received.put(line.strip())
                received.put(None)

            reader = Thread(target=read_output)
            reader.start()

            def until(prefix):
                while True:
                    try:
                        line = received.get(timeout=max(0, deadline - monotonic()))
                    except Empty:
                        raise SystemExit(f"timeout waiting for {prefix}; see {output / 'engine.err'}") from None
                    require(line is not None, f"engine exited early; see {output / 'engine.err'}")
                    if prefix != "ERR ":
                        require(not line.startswith("ERR "), line)
                    words = line.split()
                    if not words:
                        continue
                    if words[0] in ("T", "BT"):
                        receipt["tokens"].append(int(words[-1]))
                    if line.startswith(prefix):
                        return words

            try:
                ready = until("READY ")
                require(config.baseline_protocol or "rid" in ready[2:], "engine did not advertise rid")
                receipt["placement_headroom_mib"] = check_placement(config, (output / "engine.err").read_text())
                if not config.baseline_protocol:
                    for invalid in ("rid=", "rid=bad.id", "rid=one rid=two"):
                        proc.stdin.write(f"GEN 1 {invalid} 198\n")
                        proc.stdin.flush()
                        require(until("ERR ")[1:] == "bad request: malformed or duplicate rid".split(),
                                f"wrong rid rejection for {invalid}")

                def request_line(verb, budget, name, tokens):
                    ids = ",".join(map(str, tokens))
                    return f"{verb} {budget} rid={name} {ids}\n"

                def done_fields():
                    done = until("DONE ")
                    return [done[i] for i in (1, 2, 5, 6, 7, 8, 14)]

                rid = f"ornith-{config.case}"
                if interleaved:
                    # Queue both requests at once. The leading slot remains active while slot 0 reads.
                    lead = prompt[1:config.chunk] + prompt[:1]
                    proc.stdin.write(request_line("BGEN 1", 12, f"{rid}-lead", lead) +
                                     request_line("BGEN 0", budget, rid, prompt))
                    proc.stdin.flush()
                    receipt["lead_done"] = done_fields()
                    require(until("BADM ")[1:] == ["1", "1"], "leading slot did not enter decode")
                    receipt["done"] = done_fields()
                    require(until("BADM ")[1:] == ["0", "0"], "prompt slot unexpectedly entered decode")
                    receipt["batch_done"] = until("BDONE ")[1:4]
                    require(receipt["batch_done"][0] == "1", "wrong leading slot completion")
                else:
                    verb = "BGEN 0" if config.case in BATCH_VERIFY else "GEN"
                    proc.stdin.write(request_line(verb, budget, rid, prompt))
                    proc.stdin.flush()
                    receipt["done"] = done_fields()
                    if config.case in BATCH_VERIFY:
                        require(until("BADM ")[1:] == ["0", "1"], "first token stopped before batch verification")
                        receipt["batch_done"] = until("BDONE ")[1:4]
                        require(receipt["batch_done"][0] == "0", "wrong verification slot completion")
                proc.stdin.close()  # Q36 drains active slots and exits on EOF.
                require(proc.wait(timeout=max(0, deadline - monotonic())) == 0, "engine returned an error")
            finally:
                if proc.poll() is None:
                    proc.kill()
                reader.join()
    generated = int(receipt["batch_done"][1]) if "batch_done" in receipt else int(receipt["done"][0])
    require(len(receipt["tokens"]) == generated + interleaved,
            "protocol token count differs from completion")
    if config.compare:
        baseline = json.loads(config.compare.read_text())
        for field in ("tokens", "done", "batch_done"):
            require(receipt.get(field) == baseline.get(field), f"protocol parity failed for {field}")
    if config.mode != "off":
        recheck(config, trace, receipt, output)
    else:
        require(not trace.exists(), "recording off unexpectedly created a trace")
    (output / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=CASES)
    parser.add_argument("--engine", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--gpus", required=True, help="CUDA device IDs, primary first")
    parser.add_argument("--output", type=Path, required=True, help="new directory for the trace and engine logs")
    parser.add_argument("--mode", choices=("off", "counters", "detailed"), default="detailed")
    parser.add_argument("--compare", type=Path, help="receipt for an identical workload on a base or off build")
    parser.add_argument("--baseline-protocol", action="store_true", help="skip rid probes for the base binary")
    parser.add_argument("--tokens", type=Path, help="comma- or whitespace-separated prompt IDs")
    parser.add_argument("--chunk", type=int, default=256)
    parser.add_argument("--timeout", type=int, default=240)
    config = parser.parse_args()
    require(config.engine.is_file() and os.access(config.engine, os.X_OK), "--engine must be executable")
    require(config.model.is_file(), "--model must point to a local GGUF")
    gpus = config.gpus.split(",")
    require(len(gpus) == (2 if config.case in TWO_CARDS else 1)
            and all(re.fullmatch(r"[0-9]+", gpu) for gpu in gpus) and len(set(gpus)) == len(gpus),
            "supply one CUDA device ID, or two IDs in order for peer or rebalance")
    require(32 <= config.chunk <= 1800 and config.timeout > 0, "invalid qualification chunk or timeout")
    require(not config.baseline_protocol or config.mode == "off", "--baseline-protocol requires --mode off")
    require(config.case not in MULTI_CHUNK or config.mode == "detailed", "multi-chunk cases require detailed mode")
    run(config)
