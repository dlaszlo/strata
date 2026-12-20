"""Exercise the main-engine producer and the public checker on the host."""

import json
from pathlib import Path
import subprocess
import sys


def rejected(result, diagnostic):
    if result.returncode != 2 or diagnostic not in result.stderr:
        raise ValueError(f"expected {diagnostic!r}, got rc={result.returncode}: {result.stderr}")


def reject_mutations(executable, tool, path, entries, mode):
    def mutate(name, modify, diagnostic, replay=False):
        clone = json.loads(json.dumps(entries))
        modify(clone)
        for i, event in enumerate(clone[1:-1], 1):
            event["seq"] = i
        clone[-1]["events"] = len(clone) - 2
        bad_path = path.with_suffix(f".{name}.jsonl")
        bad_path.write_text("".join(json.dumps(event) + "\n" for event in clone))
        result = subprocess.run([executable, "-IB", str(tool), "check", str(bad_path)],
                                capture_output=True, text=True)
        rejected(result, diagnostic)
        print(f"mutation {name} rejected: {result.stderr.strip()}")
        if replay:
            result = subprocess.run([executable, "-IB", str(tool), "detailed", str(bad_path),
                                     "--policies", "engine", "--scales", "1"], capture_output=True, text=True)
            rejected(result, diagnostic)
            print(f"replay mutation {name} rejected: {result.stderr.strip()}")

    def kept(events):
        commit = next(event for event in events if event["type"] == "commit")
        commit["kept_rows"] = [0, 1]

    def visit(events):
        at = next(i for i, event in enumerate(events) if event["type"] == "route")
        del events[at]

    def draft(events):
        forward = next(event for event in events if "routed_draft_rows" in event)
        del forward["routed_draft_rows"]

    def movement(events):
        move = next(event for event in events if event.get("reason") == "ram-exchange")
        move["bytes"] += 1

    def lane(events):
        route = next(event for event in events if event["type"] == "route")
        route["row_info"][0]["lanes"][0] = 4

    def resident_lane(events):
        route = next(e for e in events if e["type"] == "route" and e["phase"] == "decode")
        info = route["row_info"][0]
        expert = route["rows"][0][0]
        info["lanes"][0] = 3
        end = next(e for e in events if e["type"] == "request_end")
        count = next(c for c in end["counters"] if c[:4] == [info["phase"], route["layer"], route["visit"], expert])
        count[6] -= 1
        count[7] += 1
        count[8] -= 128
        count[9] += 128
        count[10][0] -= 1
        count[10][3] += 1
        # Adjust both independent totals to isolate the placement guard.
        for work in (end["engine_work"], events[-1]["engine_work"]):
            work["lookups"] -= 1
            work["hits"] -= 1
            work["staged"] += 1

    def missing_parent(events):
        route = next(e for e in events if e["type"] == "route" and e["phase"] == "verify")
        route["row_info"][1]["parent"] = -1

    def duplicate_pending(events):
        at = next(i for i, e in enumerate(events) if e.get("pending") is not None)
        events.insert(at + 1, events[at].copy())

    def stray_ready(events):
        at = next(i for i, e in enumerate(events) if e["type"] == "ready")
        events.insert(at + 1, events[at].copy())

    def draft_picks(events):
        events[0]["version"] = 2  # Older counters have no independent engine work ledger.
        end = next(e for e in events if e["type"] == "request_end")
        source = next(c for c in end["counters"] if c[0] == "draft" and c[3] == 0)
        dest = next(c for c in end["counters"] if c[:4] == ["prompt", 0, 0, 0])
        for counter, delta in ((source, -1), (dest, 1)):
            counter[4] += delta
            counter[5] += delta
            counter[6] += delta
            counter[8] += 128 * delta
            counter[10][0] += delta

    def omit_engine_work(events):
        end = next(e for e in events if e["type"] == "request_end")
        end["engine_work"]["cpu"] -= 1

    def absent_forward(events):
        end = next(e for e in events if e["type"] == "request_end")
        end["engine_report"]["generated"] += 1

    mutate("engine-work", omit_engine_work, "engine work differs from recorded rows: cpu")
    mutate("engine-DONE", absent_forward, "recorded prompt or generated rows differ from engine DONE")
    if mode == "counters":
        mutate("draft-pick-total", draft_picks, "draft pick total differs from routed drafts")
        return
    cases = (
        ("kept-branch", kept, "per-expert counters differ"),
        ("missing-route", visit, "missing detailed routes for forward"),
        ("mixed-schedule", draft, "target and draft visits mixed in one forward"),
        ("ram-bytes", movement, "movement or tail totals differ"),
        ("executor-lane", lane, "per-expert counters differ"),
        ("missing-parent", missing_parent, "invalid verification parent"),
        ("duplicate-pending", duplicate_pending, "slot has two pending copies"),
        ("stray-ready", stray_ready, "ready without a pending copy"),
    )
    for name, modify, diagnostic in cases:
        mutate(name, modify, diagnostic)
    mutate("resident-marked-staged", resident_lane, "local card residency disagrees", replay=True)


def main():
    executable, prefix, mode = sys.argv[1:]
    tool = Path(__file__).resolve().parents[3] / "terminal/tools/replay_cache_policy.py"
    for model, layers, k in (("q4", 40, 8), ("q38", 48, 10)):
        positive = ("valid", "target-only", "superseded", "batch-context", "batch-drafts")
        negative = ("missing", "unavailable", "missing-ready", "bad-forward", "duplicate-pick", "stage-mismatch",
                    "stray-ready", "no-context")
        for scenario in (*positive, *negative):
            path = Path(f"{prefix}-{model}-{scenario}.jsonl")
            subprocess.run([executable, str(path), mode, model, scenario], check=True)
            result = subprocess.run([sys.executable, "-IB", str(tool), "check", str(path)],
                                    capture_output=True, text=True)
            if scenario in negative:
                rejected(result, "expert-use stream is incomplete")
                trailer = json.loads(path.read_text().splitlines()[-1])
                if scenario == "no-context" and trailer["dropped_records"] != 2:
                    raise ValueError("unattributed target and oversized batch did not each count a drop")
                print(f"{model} {mode} {scenario}: {result.stderr.strip()}")
                continue
            result.check_returncode()
            totals = json.loads(result.stdout)
            draft = {"target-only": 0, "batch-drafts": 6}.get(scenario, 2)
            kept = 0 if scenario == "superseded" else 2
            expected = (layers * k, 6, 2 + draft, (6 * layers + 20 + draft) * k, kept, 5 - kept)
            keys = ("full_row_assignments", "full_rows", "partial_rows", "assignments",
                    "committed_rows", "rejected_rows")
            if tuple(totals[key] for key in keys) != expected:
                raise ValueError(totals)
            entries = [json.loads(line) for line in path.read_text().splitlines()]
            if entries[0]["version"] != 3 or ("draft_visit" in entries[0]["geometry"]) != bool(draft):
                raise ValueError("unexpected envelope version")
            end = next(row for row in entries if row["type"] == "request_end" and row["slot"] == 1)
            if any(end[k] != 1 for k in ("admissions", "evictions", "promotions", "ram_admissions",
                                         "ram_evictions")):
                raise ValueError("incorrect card/RAM movement accounting")
            for c in end["counters"]:
                if c[0] == "verify" and c[3] >= 2:
                    want = (int(c[3] < k or c[3] >= 2 * k), int(k <= c[3] < 2 * k) + int(c[2] < 10 and c[3] < 2 * k))
                    if not kept:
                        want = (0, sum(want))
                    if tuple(c[-2:]) != want:
                        raise ValueError(f"incorrect verification attribution {c}")
            print(f"{model} {mode} {scenario}: {dict(zip(keys, expected))}")
            if mode == "detailed":
                if scenario == "batch-drafts":
                    routes = [e for e in entries if e["type"] == "route" and e["phase"] == "draft"]
                    if len(routes) != 3:
                        raise ValueError("missing fused draft step")
                    for step, route in enumerate(routes):
                        positions = [(r["slot"], r["position"]) for r in route["row_info"]]
                        if positions != [(3, 5 + step), (1, 2 + step)] or (
                                route["rows"] != [list(range(i * k, (i + 1) * k)) for i in (2 * step, 2 * step + 1)]):
                            raise ValueError("wrong fused draft positions or expert IDs")
                copies = [row for row in entries if row.get("reason", "").startswith("prompt-stage")]
                if [row["reason"] for row in copies] != ["prompt-stage", "prompt-stage-unused"] or any(
                        row["sequence"] != 1 or row["ready_ns"] < row["submitted_ns"] for row in copies):
                    raise ValueError("prompt copies lost their causing forward, readiness or use")
                replay = subprocess.run([sys.executable, "-IB", str(tool), "detailed", str(path),
                                         "--policies", "engine", "--scales", "1"],
                                        capture_output=True, text=True)
                if replay.returncode:
                    raise ValueError(replay.stderr)
                if json.loads(replay.stdout)["full_capacity"][0]["totals"]["checked_card_assignments"] != expected[3]:
                    raise ValueError("ordered residency check missed assignments")
            if model == "q4" and scenario == "valid":
                reject_mutations(sys.executable, tool, path, entries, mode)


if __name__ == "__main__":
    main()
