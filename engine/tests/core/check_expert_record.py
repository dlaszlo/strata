"""Check the real host producer with the replay command and known fixture outcomes."""

import json
from pathlib import Path
import subprocess
import sys


def main():
    executable, prefix, mode = sys.argv[1:]
    tool = Path(__file__).resolve().parents[3] / "terminal/tools/replay_cache_policy.py"
    for scenario in ("valid", "split", "short", "unavailable", "short-with-tail", "unresolved"):
        path = Path(f"{prefix}-{scenario}.jsonl")
        subprocess.run([executable, str(path), mode, scenario], check=True)
        run = subprocess.run([sys.executable, "-IB", str(tool), "check", str(path)],
                             capture_output=True, text=True)
        if scenario not in ("valid", "split"):
            if run.returncode != 2 or "expert-use stream is incomplete" not in run.stderr:
                raise ValueError(f"{scenario}: expected rejected capture, got {run.stdout or run.stderr}")
            # Writer invalidation itself is required in both modes.
            trailer = json.loads(path.read_text().splitlines()[-1])
            if not trailer["invalid_rows"] or trailer["complete"]:
                raise ValueError(f"{scenario}: writer must invalidate capture")
            continue
        if run.returncode:
            raise ValueError(run.stderr)
        print(run.stdout.strip(), flush=True)
        events = [json.loads(line) for line in path.read_text().splitlines()]
        requests = {e["request"]: e for e in events if e["type"] == "request_end"}
        loan = requests["test-0"]
        truth = tuple(loan[k] for k in ("loans", "refills", "admissions", "evictions", "ram_admissions"))
        if truth != (1, 1, 1, 1, 1):
            raise ValueError(f"wrong card and RAM attribution: {truth}")
        decode = next(c for c in loan["counters"] if c[0] == "decode" and c[2:4] == [0, 2])
        if decode[4:8] != [2, 1, 0, 2]:
            raise ValueError(f"wrong mapped residency or invocation count: {decode}")
        for request, count in (("stop", 3), ("length", 5), ("nonfinite", 0)):
            end = requests[request]
            if (end["committed_rows"], end["rejected_rows"]) != (count, 8 - count):
                raise ValueError(f"{request}: wrong row commitment")
            for c in end["counters"]:
                expected = (1, 0) if (c[3] - 8) // 8 < count else (0, 1)
                if tuple(c[-2:]) != expected:
                    raise ValueError(f"{request}: wrong per-expert commitment: {c}")
        print("card loans/refills/admissions=1/1/1, RAM admissions=1; stop=3/5 length=5/3 nonfinite=0/8")
        if mode == "detailed":
            if scenario == "split":
                routes = [e for e in events if e["type"] == "route"]
                if {(e["stage"], e["device"]) for e in routes} != {(0, 1), (1, 0)}:
                    raise ValueError("missing split stage or wrong physical device")
                if any(e["stage"] != int(e["layer"] >= 12) for e in routes):
                    raise ValueError("recurrent visit recorded on the wrong stage")
            replay = json.loads(subprocess.check_output([sys.executable, "-IB", str(tool), "detailed", str(path),
                                                         "--policies", "engine", "--scales", "1"], text=True))
            result = replay["full_capacity"][0]
            tiers = result["placement_by_tier"]
            if any({k: tiers[tier][k] for k in ("loan", "regrow", "admit")} != {"loan": 1, "regrow": 1, "admit": 1}
                   for tier in ("gpu0", "ram")) or result["totals"]["checked_card_assignments"] != 10704:
                raise ValueError(f"wrong replay movement or residency: {tiers}")
            demand = replay["native_demand"]
            if [x["distinct_bodies"] for x in demand["verification_windows"]] != [1536] * 3:
                raise ValueError("wrong verification window demand")
            if [x["overlap_bodies"] for x in demand["prompt_chunks"]] != [0, 168]:
                raise ValueError("wrong prompt chunk overlap")
            print("native replay: 10704 card checks, 1536 distinct bodies per verify window, 168 overlapping prompt bodies")



if __name__ == "__main__":
    main()
