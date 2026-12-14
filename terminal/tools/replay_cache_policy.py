"""Replay expert-cache policies from a legacy routing dump or a versioned placement trace."""

import argparse
from collections import Counter, defaultdict
from fractions import Fraction
from html import escape
import json
import math
from pathlib import Path
import sys

if __name__ == "__main__" and (sys.flags.isolated or getattr(sys.flags, "safe_path", False)):
    sys.path.insert(0, str(Path(__file__).resolve().parent))

from cache_replay_engine import ENGINES
from cache_replay_sim import ALTERNATIVES, Replay, exact_pool, future_card_bounds
from cache_replay_trace import Trace, check_expert_use, read_legacy, read_profile, read_records, read_trace, require, route_groups


def legacy(args):
    """The old slot-count experiment. No physical placement or byte claims."""
    require(args.slots >= 0 and args.every >= 0 and args.swaps >= 0 and 0 <= args.decay <= 1
            and math.isfinite(args.margin) and args.margin >= 0
            and math.isfinite(args.mincand) and args.mincand >= 0, "invalid legacy policy settings")
    geometry, ranking = read_profile(args.profile)
    windows, discarded = read_legacy(args.trace, geometry)
    initial = set(ranking[:args.slots])
    resident = [set() for _ in geometry.experts]
    for layer, expert in initial:
        resident[layer].add(expert)
    usage = [Counter() for _ in geometry.experts]
    counts = Counter()
    hits = base = swaps = distinct_misses = entries = rows = 0
    for wi, window in enumerate(windows, 1):
        rows += len(window[0][1])
        for layer, group in window:
            batch = Counter(key for row in group for key in row)
            counts.update(batch)
            entries += batch.total()
            for key, count in batch.items():
                for _ in range(count):
                    usage[layer][key[1]] += 1.0
                base += count if key in initial else 0
                if key[1] in resident[layer]:
                    hits += count
                else:
                    distinct_misses += 1
        if not (args.every and args.swaps) or wi % args.every:
            continue
        proposals = []
        for layer, u in enumerate(usage):
            population = range(geometry.experts[layer]) if args.mincand == 0 else u
            hot = sorted((expert for expert in population if expert not in resident[layer] and u[expert] >= args.mincand),
                         key=lambda expert: (-u[expert], expert))
            cold = sorted(resident[layer], key=lambda expert: (u[expert], expert))
            for incoming, outgoing in zip(hot, cold):
                if u[incoming] < u[outgoing] + args.margin:
                    break
                proposals.append((u[incoming] - u[outgoing], layer, incoming, outgoing))
            for expert in u:
                u[expert] *= args.decay
        for _, layer, incoming, outgoing in sorted(proposals, key=lambda x: -x[0])[:args.swaps]:
            resident[layer].remove(outgoing)
            resident[layer].add(incoming)
            swaps += 1
    static_hits = sum(count for _, count in counts.most_common(args.slots))
    miss_entries = entries - hits
    picks = {len(row) for window in windows for _, group in window for row in group}
    print(f"windows {len(windows)} k {','.join(map(str, sorted(picks)))} tokens/window {rows / len(windows):g}")
    print(f"static oracle (top-{args.slots} by this trace's own counts): {static_hits / entries:.4f}")
    print(f"profile only, no adaptation: {base / entries:.4f}")
    print(f"policy every {args.every}, swaps {args.swaps}, decay {args.decay:.2f}: share {hits / entries:.4f}, "
          f"swaps {swaps} ({swaps / len(windows):.2f}/window); miss entries {miss_entries}, distinct misses {distinct_misses} "
          f"({100 * (1 - distinct_misses / max(1, miss_entries)) if miss_entries else 0:.1f}% fewer lookups)")
    if discarded:
        print(f"discarded incomplete legacy windows: {discarded}", file=sys.stderr)
    print("legacy estimates start from one global STRP ranking prefix and use inferred windows. "
          "Physical placement, bytes and trace completeness are unknown.",
          file=sys.stderr)
    return 0


def parse_scales(argument):
    scales = sorted({Fraction(scale) for scale in argument.split(",")} | {Fraction(1)})
    require(scales[0] >= 0 and scales[-1] <= 1, "scales must be between 0 and 1")
    return scales


def choose_policies(trace, selection):
    if trace.observed:
        require(selection in ("all", "engine"), "observed placement captures support the engine baseline")
        return ["engine"], {name: "observed placement without comparison boundaries" for name in ALTERNATIVES}
    unavailable = {}
    for name in ("fixed", "learned"):
        if not trace.rankings.get(name):
            unavailable[name] = f"missing {name} ranking"
    if not any(event.get("compare") and event["compare"].get("prompt_ready") for _, event in trace.events):
        unavailable["prompt"] = "missing prompt_ready boundary"
    if not any(event.get("compare") and event["compare"].get("schedule") for _, event in trace.events):
        unavailable["schedule"] = "missing forecast schedule"
    if not any(body.saved_ns for body in trace.bodies.values()):
        unavailable["time-per-byte"] = "missing exposed time estimates"
    if selection == "all" or "future-exact" in selection.split(","):
        try:
            exact_pool(trace, trace.pools())
        except ValueError as error:
            unavailable["future-exact"] = str(error)
    available = ["engine", *ALTERNATIVES]
    if selection == "all":
        return [name for name in available if name not in unavailable], unavailable
    requested = list(dict.fromkeys(selection.split(",")))
    for name in requested:
        require(name in available, f"unknown policy {name!r}")
        require(name not in unavailable, unavailable.get(name))
    return requested, {}


def describe_demand(trace):
    """Count-ranked locality, descriptive of the evaluation demand itself."""
    groups = defaultdict(Counter)
    for _, event in trace.events:
        if event["type"] == "route":
            for _, phases in route_groups(event, event["_route"]):
                for phase, counts in phases.items():
                    groups[phase, event["layer"], event.get("visit", 0)].update(counts)
    report = {}
    for (phase, layer, visit), counts in sorted(groups.items()):
        total = counts.total()
        ranking = sorted(counts, key=lambda key: (-counts[key], trace.bodies[key].size, key))
        sizes = {}
        hits = stored = 0
        goals = iter((50, 90, 95, 99))
        target = next(goals)
        for n, key in enumerate(ranking, 1):
            hits += counts[key]
            stored += trace.bodies[key].size
            while target is not None and 100 * hits >= target * total:
                sizes[str(target)] = {"bodies": n, "body_bytes": stored}
                target = next(goals, None)
            if target is None:
                break
        report[f"{phase}/{layer}/{visit}"] = dict(
            distinct_bodies=len(counts), unused_experts=trace.geometry.experts[layer] - len({k[1] for k in counts}),
            count_ranked_coverage=sizes,
        )
    return report


def native_chunk_and_window_demand(trace):
    """Describe observed prompt chunks and speculative windows using real engine boundaries."""
    prompt_chunks, verification_windows = [], []
    previous_prompt, working, windows = {}, {}, {}
    for _, event in trace.events:
        kind = event["type"]
        if kind == "route":
            for info, picks in zip(event["row_info"], event["_route"].rows):
                slot, phase = info["slot"], info["phase"]
                if phase == "prompt" and info.get("chunk"):
                    working.setdefault((slot, info["request"], info["chunk"]), set()).update(picks)
                if phase == "verify" and event.get("window"):
                    windows.setdefault((event["sequence"], slot), (event["window"], set()))[1].update(picks)
        elif kind == "forward":
            for (slot, request, chunk), keys in sorted(working.items()):
                overlap = previous_prompt.get(slot, set()) & keys
                prompt_chunks.append(dict(slot=slot, request=request, chunk=chunk,
                                          distinct_bodies=len(keys), body_bytes=sum(trace.bodies[k].size for k in keys),
                                          overlap_bodies=len(overlap),
                                          overlap_bytes=sum(trace.bodies[k].size for k in overlap)))
                previous_prompt[slot] = keys
            working.clear()
        elif kind == "commit":
            observation = windows.pop((event["sequence"], event["slot"]), None)
            if observation is not None:
                window, keys = observation
                verification_windows.append(dict(slot=event["slot"], request=event["request"],
                                                 sequence=event["sequence"], window=window,
                                                 committed_rows=event["committed_rows"],
                                                 rejected_rows=event["rejected_rows"], distinct_bodies=len(keys),
                                                 body_bytes=sum(trace.bodies[k].size for k in keys)))
        elif kind == "request_end":
            previous_prompt.pop(event["slot"], None)
    return dict(prompt_chunks=prompt_chunks, verification_windows=verification_windows)


def svg_curves(path, curves):
    """A portable static plot. Zero capacity remains in JSON and is omitted on the log axis."""
    tiers = list(dict.fromkeys(p["tier"] for p in curves))
    names = list(dict.fromkeys(p["policy"] for p in curves))
    colors = ("#1d4ed8", "#b91c1c", "#047857", "#7e22ce", "#a16207", "#0e7490", "#be185d", "#475569")
    width, panel = 920, 236
    height = 50 + len(tiers) * panel + 20 * math.ceil(len(names) / 3)
    x0, x1 = 74, 860
    chunks = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
              '<rect width="100%" height="100%" fill="white"/>',
              '<g font-family="sans-serif" font-size="12" fill="#172033">',
              '<text x="74" y="24" font-size="18">Expert assignment coverage by initial expert-cache bytes</text>']
    for index, tier in enumerate(tiers):
        points = [p for p in curves if p["tier"] == tier and p["capacity_bytes"] > 0]
        top = 56 + index * panel
        bottom = top + 157
        chunks.append(f'<text x="{x0}" y="{top - 8}" font-weight="bold">{escape(tier)}</text>')
        if not points:
            chunks.append(f'<text x="{x0}" y="{top + 20}">No positive capacity</text>')
            continue
        lo = math.log10(min(p["capacity_bytes"] for p in points))
        hi = math.log10(max(p["capacity_bytes"] for p in points))

        def x(size):
            return x0 + (x1 - x0) * (math.log10(size) - lo) / (hi - lo) if hi > lo else (x0 + x1) / 2

        for percent in (0, 25, 50, 75, 100):
            y = bottom - (bottom - top) * percent / 100
            chunks.append(f'<path d="M{x0},{y} H{x1}" stroke="#d3dae2"/>')
            chunks.append(f'<text x="{x0 - 8}" y="{y + 4}" text-anchor="end">{percent}%</text>')
        ticks = sorted({round(10 ** (lo + (hi - lo) * j / 4)) for j in range(5)})
        for size in ticks:
            chunks.append(f'<text x="{x(size):.2f}" y="{bottom + 17}" text-anchor="middle">{size:,}</text>')
        chunks.append(f'<text x="{(x0 + x1) / 2}" y="{bottom + 35}" text-anchor="middle">bytes (log scale)</text>')
        for n, name in enumerate(names):
            color = colors[n % len(colors)]
            series = sorted((p for p in points if p["policy"] == name), key=lambda p: p["capacity_bytes"])
            xy = [(x(p["capacity_bytes"]), bottom - (bottom - top) * p["coverage"]) for p in series]
            dash = ' stroke-dasharray="6 3"' if n >= len(colors) else ''
            if xy:
                coords = ' '.join(f'{a:.2f},{b:.2f}' for a, b in xy)
                chunks.append(f'<polyline points="{coords}" fill="none" stroke="{color}"{dash}/>')
                chunks.extend(f'<circle cx="{a:.2f}" cy="{b:.2f}" r="2" fill="{color}"/>' for a, b in xy)
    for n, name in enumerate(names):
        y = 44 + len(tiers) * panel + (n // 3) * 20
        x_label = 74 + (n % 3) * 260
        chunks.append(f'<text x="{x_label}" y="{y}" fill="{colors[n % len(colors)]}">{escape(name)}</text>')
    chunks.append('</g></svg>')
    Path(path).write_text('\n'.join(chunks) + '\n', encoding="utf-8")


def detailed(args):
    trace = read_trace(args.trace)
    require(trace.engine in ENGINES, f"unsupported engine {trace.engine!r}")
    scales = parse_scales(args.scales or ("1" if trace.observed else "0,1/4,1/2,3/4,1"))
    require(not trace.observed or scales == [Fraction(1)], "native observed placement requires --scales 1")
    require(not trace.observed or not (args.verify or args.bounds_only or args.independent),
            "observed placement supports full-capacity replay without independent policy verification or bounds")
    if args.bounds_only:
        require(not args.verify and not args.svg, "--bounds-only produces JSON without replay verification or a plot")
        print(json.dumps(dict(engine=trace.engine, geometry=trace.geometry.experts,
                              future_card_bounds=future_card_bounds(trace, scales)), indent=2))
        return 0
    policies, skipped = choose_policies(trace, args.policies)
    decays = list(dict.fromkeys(float(value) for value in args.decays.split(",")))
    require(all(math.isfinite(value) and 0 <= value <= 1 for value in decays),
            "decay factors must be finite and between 0 and 1")
    require(args.byte_tolerance >= 0 and (not args.byte_tolerance or args.tolerance_reason),
            "a nonzero byte tolerance requires --tolerance-reason")
    if args.verify:
        require("engine" in policies, "--verify requires the engine policy")
        require(any("expect" in event for _, event in trace.events), "--verify needs recorded event decisions")
        require("modeled_body_bytes" in trace.trailer.get("expect", {}),
                "--verify needs the recorded modeled_body_bytes total, excluding movement supplied as input")
    results, curves = [], []
    report_tiers = list(trace.tiers)
    ram = [tier for tier, kind in trace.tiers.items() if kind == "ram"]
    if len(ram) > 1:
        report_tiers.append("all RAM")
    scenarios = []
    for scale in scales:
        wanted = ["combined"] if args.independent and scale != 1 else None
        scenarios.append((str(scale), scale, wanted))
        if args.independent and scale != 1:
            for tier in report_tiers:
                scaled = ram if tier == "all RAM" else [tier]
                scenarios.append((str(scale), dict.fromkeys(scaled, scale), [tier]))
    for label, scale, wanted in scenarios:
        for name in policies:
            for decay in decays if name == "decayed-frequency" else (.7,):
                result = Replay(trace, name, scale, decay=decay, capture=args.decisions and scale == 1,
                                verify=name == "engine" and scale == 1,
                                byte_tolerance=args.byte_tolerance).run()
                result["scale"] = label
                result["policy"] = f"{name}:{decay:g}" if name == "decayed-frequency" else name
                for tier, metrics in result["tiers"].items():
                    if wanted is not None and tier not in wanted:
                        continue
                    curves.append(dict(tier=tier, policy=result["policy"], scale=label,
                                       capacity_bytes=metrics["initial_capacity_bytes"], coverage=metrics["coverage"],
                                       assignment_byte_coverage=metrics["hit_assignment_bytes"]
                                       / max(1, metrics["assignment_bytes"])))
                if scale == 1:
                    results.append(result)
    full_engine = next((r for r in results if r["policy"] == "engine"), None)
    checked = full_engine["totals"] if full_engine else {}
    verification = dict(
        status="matched supplied checkpoints" if checked.get("checked_events")
        and (checked.get("checked_trailer") and "modeled_body_bytes" in trace.trailer["expect"])
        else "no complete decision-and-total comparison",
        checked_events=checked.get("checked_events", 0), byte_tolerance=args.byte_tolerance,
        max_byte_error=checked.get("max_checked_byte_error") if checked.get("checked_trailer") else None,
        tolerance_reason=args.tolerance_reason or "Compared body byte counts use exact integers.",
    )
    report = dict(engine=trace.engine, geometry=trace.geometry.experts, verification=verification,
                  skipped=skipped, curves=curves, full_capacity=results,
                  future_card_bounds=[] if trace.observed else future_card_bounds(trace, scales), demand=describe_demand(trace),
                  notes=["Coverage counts ready physical bodies before dispatch. Tier coverage may overlap.",
                         "The combined tier counts each routed assignment once.",
                         "Capacity points scale each physical pool's slot prefix with its overhead retained.",
                         "Future-heuristic uses recorded future requests and makes no optimality claim.",
                         "Future-exact maximizes assignment hits on its named card under the declared comparison caps.",
                         "Future card bounds relax placement and movement caps at comparison boundaries.",
                         "Alternatives use supplied comparison opportunities and movement caps with instant copies."])
    if trace.expert_use:
        report["completeness"] = trace.completeness
        report["native_demand"] = native_chunk_and_window_demand(trace)
    if args.svg:
        svg_curves(args.svg, curves)
    print(json.dumps(report, indent=2, allow_nan=False))
    return 0


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == "check":
        parser = argparse.ArgumentParser(prog="replay_cache_policy.py check",
                                         description="Check expert-use route and counter completeness")
        parser.add_argument("trace")
        argv.pop(0)
        def run(args):
            header, events, trailer = read_records(args.trace)
            if header.get("engine") == "strata" and header.get("mode") == "detailed":
                trace = Trace(header, events, trailer)
                Replay(trace, "engine", Fraction(1)).run()
                totals = trace.completeness
            else:
                totals = check_expert_use(header, events, trailer)
            print(json.dumps(totals, indent=2))
            return 0
    elif argv and argv[0] == "detailed":
        parser = argparse.ArgumentParser(description=__doc__, prog="replay_cache_policy.py detailed")
        parser.add_argument("trace", help="versioned JSONL placement and ordered expert-use records")
        parser.add_argument("--policies", default="all", help="all applicable policies or a comma-separated list")
        parser.add_argument("--scales", help="fractions of physical slot bytes to replay")
        parser.add_argument("--bounds-only", action="store_true", help="compute only per-card future coverage bounds")
        parser.add_argument("--independent", action="store_true", help="sweep each tier while keeping the others full")
        parser.add_argument("--decays", default="0.5,0.7,0.95", help="factors for decayed-frequency")
        parser.add_argument("--verify", action="store_true", help="require recorded decisions and total body movement")
        parser.add_argument("--byte-tolerance", type=int, default=0, help="absolute tolerance per checked byte count")
        parser.add_argument("--tolerance-reason", help="reason for a nonzero byte tolerance")
        parser.add_argument("--decisions", action="store_true", help="include full-capacity decision logs")
        parser.add_argument("--svg", help="write the coverage plot with logarithmic byte axes")
        run = detailed
        argv.pop(0)
    else:
        parser = argparse.ArgumentParser(description=__doc__, epilog="Use 'detailed --help' for the versioned format.")
        parser.add_argument("trace", help="legacy --dump-routing binary")
        parser.add_argument("profile", help="STRP ranking and model geometry")
        parser.add_argument("slots", type=int)
        parser.add_argument("--every", type=int, default=4)
        parser.add_argument("--decay", type=float, default=.7)
        parser.add_argument("--swaps", type=int, default=96)
        parser.add_argument("--margin", type=float, default=1.5)
        parser.add_argument("--mincand", type=float, default=2)
        run = legacy
    args = parser.parse_args(argv)
    try:
        return run(args)
    except (OSError, KeyError, TypeError, IndexError, ValueError, ArithmeticError, AttributeError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    sys.exit(main())
