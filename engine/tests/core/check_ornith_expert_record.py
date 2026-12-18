"""Check the Q36 recorder and reject broken copies of its CPU fixture."""

import copy
from contextlib import redirect_stderr
from io import StringIO
import json
from pathlib import Path
import subprocess
import sys


def main():
    executable, prefix, mode = sys.argv[1:]
    path = Path(prefix).with_suffix(".jsonl")
    tool = Path(__file__).resolve().parents[3] / "terminal/tools/replay_cache_policy.py"
    command = [sys.executable, "-IB", str(tool)]
    subprocess.run([executable, str(path), mode], check=True)

    def invoke(verb, capture, *options):
        return subprocess.run([*command, verb, str(capture), *options], text=True, capture_output=True)

    checked = invoke("check", path)
    checked.check_returncode()
    report = json.loads(checked.stdout)
    assert report["full_rows"] == 11 and report["full_row_assignments"] == 320, report
    assert report["assignments"] == 3536 and report["routed_draft_rows"] == 2, report
    assert report["committed_rows"] == 3 and report["rejected_rows"] == 1, report
    assert report["ornith_work"] == dict(hybrid_card=21, cpu=19, peer=8, peer_launches=2, tier_hits=8,
                                        tier_misses=14, tier_in=768, tier_out=256, tier_blob=288,
                                        primary_swaps=1, peer_swaps=1, peer_swap_bytes=96, prompt_layers=2,
                                        peer_prompt_refusals=0, check_rows=2, check_bad=0, offered=2, accepted=1,
                                        rejected=1, cpu_skips=6, cpu_shadow=2, stage_card_copies=1,
                                        stage_ram_copies=1, stage_card_bytes=256, stage_ram_bytes=1792,
                                        merge_bytes=1728, peer_activation_download_bytes=320), report
    print(checked.stdout.strip())

    events = [json.loads(line) for line in path.read_text().splitlines()]

    def expect_failure(result, diagnostic):
        assert result.returncode == 2 and diagnostic in result.stderr, result
        print(result.stderr.strip())

    def first(records, tag, **fields):
        return next(e for e in records if e["type"] == tag and all(e.get(k) == v for k, v in fields.items()))

    def mutation(name, edit, diagnostic, replay=False):
        entries = copy.deepcopy(events)
        edit(entries)
        for i, event in enumerate(entries[1:-1], 1):
            event["seq"] = i
        entries[-1]["events"] = len(entries) - 2
        bad = path.with_suffix(f".{name}.jsonl")
        bad.write_text("".join(json.dumps(e) + "\n" for e in entries))
        expect_failure(invoke("check", bad), diagnostic)
        if replay:
            expect_failure(invoke("detailed", bad, "--policies", "engine", "--scales", "1"), diagnostic)

    for field in ("cpu_skips", "peer", "tier_misses", "tier_blob", "primary_swaps", "peer_swap_bytes", "rejected",
                  "stage_card_bytes", "merge_bytes"):
        mutation(field, lambda entries: first(entries, "request_end")["ornith_work"].__setitem__(field, 123),
                 f"dispatch evidence: {field}")
    mutation("prompt-receipt", lambda entries: first(entries, "request_end").__setitem__("ornith_prompt_rows", 2),
             "prompt differs from engine input receipt")
    mutation("trailer", lambda entries: entries[-1]["ornith_work"].__setitem__("peer", 7), "differs from trailer")
    mutation("wrong-kept-branch", lambda entries: first(entries, "commit")["kept_rows"].__setitem__(0, 1),
             "must keep the actual verification prefix")

    drops = path.with_suffix(".drops.jsonl")
    subprocess.run([executable, str(drops), mode, "drop"], check=True)
    trailer = json.loads(drops.read_text().splitlines()[-1])
    assert trailer["dropped_records"] > 0 and not trailer["complete"], trailer
    expect_failure(invoke("check", drops), "stream is incomplete")

    for fault, diagnostic in (
        ("merge-hook", "stream is incomplete"),
        ("merge-hook-and-counter", "stream is incomplete"),
        ("verdict-hook-and-counter", "dispatch evidence: accepted"),
        ("stage-overlap", "stream is incomplete"),
    ):
        bad = path.with_suffix(f".{fault}.jsonl")
        subprocess.run([executable, str(bad), mode, fault], check=True)
        expect_failure(invoke("check", bad), diagnostic)
        print(f"{mode}: rejected producer fault {fault}")

    if mode == "detailed":
        replay = invoke("detailed", path, "--policies", "engine", "--scales", "1")
        replay.check_returncode()
        totals = json.loads(replay.stdout)["full_capacity"][0]["totals"]
        assert totals["checked_card_assignments"] == report["assignments"] and totals["pending_copies_at_end"] == 0
        # Leave the validated trace untouched and fault only the simulator's state.
        sys.path.insert(0, str(tool.parent))
        from cache_replay_sim import Replay
        from replay_cache_policy import main as replay_main

        replay_movement = Replay.observed_movement

        def ignore_primary_swap(self, event):
            if event["reason"] != "q36-primary-swap":
                replay_movement(self, event)

        Replay.observed_movement = ignore_primary_swap
        try:
            captured = StringIO()
            with redirect_stderr(captured):
                try:
                    rc = replay_main(["detailed", str(path), "--policies", "engine", "--scales", "1"])
                except SystemExit as error:
                    rc = error.code
            assert rc == 2 and "Ornith replay placement disagrees" in captured.getvalue(), captured.getvalue()
            print(captured.getvalue().strip())
        finally:
            Replay.observed_movement = replay_movement

        def hide_merge(entries):
            entries[:] = [e for e in entries if e.get("reason") != "q36-merge-upload"]
            for e in entries:
                if e["type"] == "request_end":
                    count = e["ornith_work"]["merge_bytes"]
                    e["movement_bytes"] -= count
                    e["ornith_work"]["merge_bytes"] = e["ornith_evidence"]["merge_bytes"] = 0
            entries[-1]["ornith_work"]["merge_bytes"] = 0

        mutation("hide-merge", hide_merge, "merge bytes differ from hybrid picks", replay=True)
        mutation("wrong-stage-lane",
                 lambda entries: first(entries, "route", q36_path="streamed")["row_info"][0]["lanes"].__setitem__(2, 0),
                 "placement disagrees with execution lane", replay=True)
        mutation("wrong-peer-lane",
                 lambda entries: first(entries, "route", q36_peer_planned=True)["row_info"][0]["lanes"].__setitem__(4, 4),
                 "placement disagrees with execution lane", replay=True)
        mutation("stage-bytes",
                 lambda entries: first(entries, "movement", reason="q36-stage-ram").__setitem__("bytes", 128),
                 "staging source or bytes differ")
        mutation("missing-ready", lambda entries: entries.remove(first(entries, "ready")), "unresolved Ornith copy")
        mutation("missing-visit", lambda entries: entries.remove(first(entries, "route", visit=1)),
                 "missing detailed routes for forward")
        mutation("bad-eviction",
                 lambda entries: first(entries, "movement", reason="q36-primary-swap").__setitem__("evicted", [0, 15]),
                 "invalid Ornith replacement")


if __name__ == "__main__":
    main()
