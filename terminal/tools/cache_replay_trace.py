"""Input adapters and physical placement for the offline cache replay."""

from collections import Counter
from dataclasses import dataclass, field
import json
import math
import struct
from pathlib import Path


def require(condition, message):
    if not condition:
        raise ValueError(message)


def integer(value, name, minimum=0):
    require(type(value) is int and value >= minimum, f"{name} must be an integer >= {minimum}")
    return value


def number(value, name, minimum=0):
    require(type(value) in (float, int) and math.isfinite(value) and value >= minimum,
            f"{name} must be a finite number >= {minimum}")
    return value


class Geometry:
    def __init__(self, experts):
        require(isinstance(experts, list) and experts, "geometry.experts must list experts per layer")
        self.experts = [integer(n, "experts per layer") for n in experts]
        require(any(self.experts), "geometry has no routed experts")

    def body(self, key):
        require(isinstance(key, (list, tuple)) and len(key) in (2, 3),
                "body must be [layer, expert, optional representation]")
        layer, expert = (integer(x, "body index") for x in key[:2])
        require(layer < len(self.experts) and expert < self.experts[layer],
                f"body {list(key)} outside geometry")
        if len(key) == 3:
            require(isinstance(key[2], str) and key[2], "representation must be a nonempty string")
        return tuple(key)


def read_profile(path):
    data = Path(path).read_bytes()
    require(len(data) >= 24 and data[:4] == b"STRP", f"{path}: invalid STRP header")
    version, layers, experts, slots, ranked = struct.unpack_from("<5I", data, 4)
    require(version == 1 and 0 < layers <= 65536 and 0 < experts <= 65536
            and ranked <= min(slots, layers * experts),
            f"{path}: invalid STRP version, geometry or ranked count")
    end = 24 + ranked * 4
    require(len(data) >= end, f"{path}: truncated STRP ranked list")
    geometry = Geometry([experts] * layers)
    pairs = [geometry.body(pair) for pair in struct.iter_unpack("<HH", data[24:end])]
    require(len(set(pairs)) == len(pairs), f"{path}: duplicate STRP pair")
    return geometry, pairs


def read_legacy(path, geometry):
    """Infer windows only for the old increasing-layer, layer-major dump."""
    required = {layer for layer, n in enumerate(geometry.experts) if n}
    windows, groups, current = [], [], None
    with open(path, "rb") as stream:
        while header := stream.read(8):
            require(len(header) == 8, f"{path}: truncated routing header")
            layer, picks = struct.unpack("<ii", header)
            require(layer in required and 0 < picks <= geometry.experts[layer],
                    f"{path}: invalid layer or top-k ({layer}, {picks})")
            record = stream.read(8 * picks)
            require(len(record) == 8 * picks, f"{path}: truncated routing record")
            row = tuple(geometry.body((layer, e)) for e in struct.unpack_from(f"<{picks}i", record))
            if current != layer:
                if current is not None and layer < current:
                    windows.append(groups)
                    groups = []
                groups.append((layer, []))
                current = layer
            groups[-1][1].append(row)
    if groups:
        windows.append(groups)
    require(windows, f"{path}: empty routing trace")
    complete = [window for window in windows if {layer for layer, _ in window} == required]
    require(complete, f"{path}: no complete layer-major routing windows")
    return complete, len(windows) - len(complete)


@dataclass(frozen=True)
class Body:
    size: int
    layout: str
    allocation: int
    saved_ns: dict
    pools: frozenset | None

    @property
    def ink_slot_bytes(self):
        return (self.size + 255) & ~255


@dataclass
class Slot:
    size: int
    layer: int | None
    layout: str | None
    body: tuple | None
    pinned: bool
    active: bool
    pending: tuple | None


class Pool:
    def __init__(self, spec, trace):
        self.name = spec["id"]
        self.tier = spec["tier"]
        self.role = spec.get("role", "static")
        self.ink_size_class = (trace.engine in ("inkling", "tess") and self.role == "adaptive"
                               and not trace.settings.get("ink_legacy", False))
        self.layers = frozenset(spec["layers"]) if "layers" in spec else None
        self.overhead = integer(spec.get("overhead_bytes", 0), "pool overhead bytes")
        self.spec = spec
        self.slots = []
        self.resident = {}
        self.inflight = set()
        for item in spec["slots"]:
            entry = item if isinstance(item, dict) else {"body": item}
            body = trace.key(entry.get("body"))
            pending = trace.key(entry.get("pending"))
            size = entry.get("bytes", spec.get("slot_bytes"))
            if size is None and (body or pending):
                definition = trace.bodies[body or pending]
                size = definition.ink_slot_bytes if self.ink_size_class else definition.allocation
            layer = entry.get("layer", spec.get("layer"))
            layout = entry.get("class", spec.get("class"))
            slot = Slot(integer(size, "slot bytes", 1), layer, layout, None, entry.get("pinned", False),
                        entry.get("active", True), None)
            require(type(slot.pinned) is bool and type(slot.active) is bool, "slot flags must be booleans")
            require(layer is None or (type(layer) is int and 0 <= layer < len(trace.geometry.experts)),
                    f"invalid layer restriction in {self.name}")
            require(layout is None or isinstance(layout, str), f"invalid class restriction in {self.name}")
            self.slots.append(slot)
            require(not (body and pending) and (slot.active or not (body or pending)),
                    f"invalid initial slot state in {self.name}")
            require(not slot.pinned or body is not None, f"empty or pending pinned slot in {self.name}")
            if pending:
                require(self.fits(slot, pending, trace.bodies) and pending not in self.inflight
                        and pending not in self.resident, f"invalid pending body in {self.name}")
                slot.pending = pending
                self.inflight.add(pending)
            if body:
                self.set_body(len(self.slots) - 1, body, trace.bodies)
        if self.ink_size_class:
            require(len({(s.size, s.layout) for s in self.slots}) <= 1
                    and all(s.size % 256 == 0 for s in self.slots),
                    f"Inkling pool {self.name} must describe one 256-byte rounded slot size and class")

    def accepts(self, key, bodies):
        allowed = bodies[key].pools
        return (allowed is None or self.name in allowed) and (self.layers is None or key[0] in self.layers)

    def fits(self, slot, key, bodies):
        return (self.accepts(key, bodies) and bodies[key].allocation <= slot.size
                and (not self.ink_size_class or bodies[key].ink_slot_bytes == slot.size)
                and (slot.layer is None or slot.layer == key[0])
                and (slot.layout is None or slot.layout == bodies[key].layout))

    def set_body(self, index, key, bodies):
        slot = self.slots[index]
        require(slot.active and slot.pending is None, f"inactive or pending slot {self.name}/{index}")
        if key is not None:
            require(self.fits(slot, key, bodies), f"body {key} does not fit {self.name}/{index}")
            require(key not in self.inflight and self.resident.get(key, index) == index,
                    f"duplicate body {key} in pool {self.name}")
        if slot.body is not None:
            del self.resident[slot.body]
        slot.body = key
        if key is not None:
            self.resident[key] = index

    def bytes(self):
        return self.overhead + sum(slot.size for slot in self.slots if slot.active)


@dataclass
class Route:
    rows: tuple
    weights: tuple | None
    counts: Counter


EXPERT_USE = "strata-expert-use"
PHASES = ("prompt", "decode", "draft", "verify")
EXECUTION = (
    ("gpu", "vram"), ("gpu-peer", "peer-vram"), ("gpu", "mapped-ram"),
    ("gpu", "staged-ram"), ("cpu", "ram"), ("gpu", "ssd-ring"),
    ("cpu", "ssd-ring"), ("unavailable", "unknown"), ("gpu", "device-staged-ram"),
)
RECORDER_EVENTS = ("request_begin", "request_end", "forward", "draft")


def route_groups(event, route):
    """Report one demand group per recorded MoE dispatch within a route window."""
    default = event["phase"]
    info = event.get("row_info")
    ends = event.get("dispatch_ends")
    if info is None and not ends:
        yield route.counts, {default: route.counts}
        return
    start = 0
    for end in ends or (len(route.rows),):
        phases = {}
        total = Counter()
        for i in range(start, end):
            picks = route.rows[i]
            phase = info[i]["phase"] if info else default
            phases.setdefault(phase, Counter()).update(picks)
            total.update(picks)
        yield total, phases
        start = end


@dataclass
class RequestCheck:
    name: str
    rows: Counter = field(default_factory=Counter)
    lanes: dict = field(default_factory=dict)
    invocations: Counter = field(default_factory=Counter)
    kept: Counter = field(default_factory=Counter)
    rejected: Counter = field(default_factory=Counter)
    committed_rows: int = 0
    rejected_rows: int = 0
    offered: int = 0
    accepted: int = 0
    moves: Counter = field(default_factory=Counter)


def check_movement(event, active, pools, tier_kinds):
    if "request_slots" not in event:
        return
    slots = event["request_slots"]
    require(len(slots) == len(set(slots)) and [active[s].name for s in slots] == event["requests"],
            "invalid movement request identity")
    pool = pools.get(event.get("pool"))
    if pool:
        tier = "cold" if pool.get("role") == "cold" else tier_kinds[pool["tier"]]
    else:
        tier = "cold" if event.get("destination") == "cold" else "none"
    require(tier == event["tier_kind"], "incorrect movement tier")
    capacity = event["type"] == "capacity"
    for slot in slots:
        moves = active[slot].moves
        if tier != "none":
            prefix = "" if tier == "card" else f"{tier}_"
            moves[prefix + "admissions"] += bool(event.get("admission"))
            moves[prefix + "evictions"] += "evicted" in event
        if capacity and tier == "card":
            moves["refills" if event["active"] else "loans"] += 1
        moves["promotions"] += tier == "card" and event.get("pending") is not None
        moves["useful_prefetches"] += event.get("unused") is False
        moves["movement_bytes"] += 0 if capacity else integer(event["bytes"], "movement bytes")
        reason = event["reason"]
        moves["dispatch_copies"] += reason in ("fill", "adaptive-fetch") or reason.startswith(("prompt-stage", "verify-stage-"))
        moves["prompt_device_copies"] += reason.startswith("prompt-stage") and event["destination"] == "card"


def check_expert_use(header, events, trailer):
    """Check recorder streams independently of the replay placement model."""
    version = header.get("version")
    require(header.get("format") == EXPERT_USE and version in (1, 2, 3),
            "expected strata-expert-use version 1, 2 or 3")
    engine_work = version == 3
    require(not engine_work or header.get("engine") == "strata", "engine work requires main Strata")
    require(trailer.get("complete") is True and trailer.get("dropped_records") == 0
            and trailer.get("invalid_rows") == 0, "expert-use stream is incomplete")
    mode = header.get("mode")
    require(mode in ("counters", "detailed"), "invalid recorder mode")
    detailed = mode == "detailed"
    top_k = integer(header["geometry"]["top_k"], "top_k", 1)
    layers = header["geometry"]["visit_layers"]
    geometry = Geometry(header["geometry"]["experts"])
    require(layers and all(type(n) is int and 0 <= n < len(geometry.experts) for n in layers),
            "invalid visit schedule")
    body_bytes = {geometry.body(body["id"]): integer(body["bytes"], "expert bytes", 1)
                  for body in header["bodies"]}
    tier_kinds = {tier["id"]: tier["kind"] for tier in header["tiers"]}
    pools = {p["id"]: p for p in header["pools"]}
    movement_fields = ("admissions", "evictions", "ram_admissions", "ram_evictions", "cold_admissions",
                       "cold_evictions", "loans", "refills", "promotions", "movement_bytes", "useful_prefetches")
    draft_visit = header["geometry"].get("draft_visit")
    if version == 2 or (engine_work and draft_visit is not None):
        require(type(draft_visit) is int and draft_visit == len(layers) - 1 and draft_visit > 0,
                "invalid routed draft visit")
    else:
        require(draft_visit is None, "draft visit requires version 2")
    target_visits = len(layers) - (draft_visit is not None)
    expected = target_visits * top_k
    active, pending, route_visits = {}, {}, {}
    pending_moves = set()
    engine_totals = Counter()
    routed_drafts = dense_drafts = draft_picks = 0
    rows_per_phase = Counter()
    request_count = forwards = full = rows = assignments = request_picks = committed = rejected = 0
    count, timestamp, bypassed = 0, -1, 0
    for line, event in events:
        try:
            count += 1
            require(event["seq"] == count, "sequence gap")
            stamp = integer(event["timestamp_ns"], "timestamp_ns")
            require(stamp >= timestamp, "timestamps go backwards")
            timestamp = stamp
            kind = event["type"]
            if kind == "request_begin":
                slot = integer(event["slot"], "slot")
                require(slot not in active and event["request"], "invalid or overlapping request")
                active[slot] = RequestCheck(event["request"])
            elif kind == "route":
                require(detailed, "route in counter-only capture")
                visit = integer(event["visit"], "visit")
                require(visit < len(layers) and layers[visit] == event["layer"] and visit not in route_visits,
                        "invalid, repeated or out-of-order visit")
                require(event["sequence"] == forwards + 1 and len(event["rows"]) == len(event["row_info"]),
                        "route does not match its forward")
                ends = event.get("dispatch_ends")
                chunks = event.get("chunk_ends", ends)
                for boundaries in (ends, chunks):
                    if boundaries is not None:
                        require(boundaries and all(type(n) is int and n > 0 for n in boundaries)
                                and sorted(set(boundaries)) == boundaries and boundaries[-1] == len(event["rows"]),
                                "invalid dispatch or chunk row boundaries")
                ends = set(ends or ())
                picks, invoked = [], set()
                for r, (body_ids, info) in enumerate(zip(event["rows"], event["row_info"])):
                    if r in ends:
                        invoked.clear()
                    slot, phase = info["slot"], info["phase"]
                    branch = info["branch"]
                    req = active[slot]
                    tail = integer(info.get("tail_dropped", 0), "tail-dropped picks")
                    require(req.name == info["request"] and phase in PHASES and ((phase == "draft") == (visit == draft_visit)),
                            "unmatched route request or phase")
                    require(1 <= len(body_ids) and len(body_ids) + tail == top_k
                            and len(info["lanes"]) == len(body_ids), "unexpected picks or lanes")
                    if engine_work:
                        parent = info["parent"]
                        require(len(body_ids) == len(set(body_ids)), "duplicate expert in one row")
                        require(type(branch) is int and type(parent) is int and
                                (branch == parent == -1 if phase != "verify" else
                                 branch == 0 and parent == -1 or 0 <= parent < branch),
                                "invalid verification parent")
                    for expert, lane in zip(body_ids, info["lanes"]):
                        geometry.body((layers[visit], expert))
                        require(integer(lane, "execution lane") < len(EXECUTION) and lane != 7, "invalid execution lane")
                        key = (phase, visit, expert)
                        req.lanes.setdefault(key, Counter())[lane] += 1
                        if (slot, key) not in invoked:
                            req.invocations[key] += 1
                            invoked.add((slot, key))
                        if phase == "verify":
                            window = pending.setdefault((event["sequence"], slot), {})
                            window.setdefault(branch, Counter())[key] += 1
                    picks.append((slot, phase, info["position"], branch, info.get("parent"),
                                  info.get("chunk"), len(body_ids), tail))
                route_visits[visit] = picks
            elif kind == "forward":
                forwards += 1
                n = integer(event["rows"], "forward rows", 1)
                f = integer(event["full_rows"], "full rows")
                a = integer(event["assignments"], "forward assignments")
                visits = integer(event["visits"], "visit count", 1)
                p = event["partial"]
                tail = integer(event.get("tail_dropped", 0), "tail-dropped picks")
                require(event["sequence"] == forwards and visits <= target_visits and f <= n
                        and f * expected <= a and a + tail == n * visits * top_k,
                        "forward totals differ from geometry")
                d = integer(event.get("routed_draft_rows", 0), "routed draft rows")
                require(d == 0 or (draft_visit is not None and d == n and visits == 1 and not f and not tail),
                        "invalid routed draft forward")
                routed_drafts += d
                if not p:
                    require(f == n and visits == target_visits and a == n * expected,
                            "ordinary forward is incomplete")
                if detailed:
                    require(len(route_visits) == visits and all(len(r) == n for r in route_visits.values()),
                            "missing detailed routes for forward")
                    schedule = set(route_visits)
                    require(schedule == {draft_visit} if d else schedule <= set(range(target_visits)),
                            "target and draft visits mixed in one forward")
                    first = next(iter(route_visits.values()))
                    work = [0] * n
                    row_tails = [0] * n
                    for observed in route_visits.values():
                        for j, (reference, pick) in enumerate(zip(first, observed)):
                            require(reference[:-2] == pick[:-2], "row identity changed between visits")
                            work[j] += pick[-2]
                            row_tails[j] += pick[-1]
                    require(sum(work) == a and sum(k == expected for k in work) == f and sum(row_tails) == tail,
                            "detailed picks differ from forward totals")
                    for (slot, phase, *_), dropped in zip(first, row_tails):
                        active[slot].rows[phase] += 1
                        active[slot].moves["tail_dropped"] += dropped
                    route_visits.clear()
                full += f
                rows += n
                assignments += a
                bypassed += tail
            elif kind == "commit":
                n = integer(event["committed_rows"], "committed rows")
                r = integer(event["rejected_rows"], "rejected rows")
                kept = set(event["kept_rows"])
                require(len(kept) == n and all(type(k) is int and 0 <= k < n+r for k in kept),
                        "invalid kept verification rows")
                req = active[event["slot"]]
                require(req.name == event["request"], "unmatched commit request")
                if detailed:
                    branches = pending.pop((event["sequence"], event["slot"]))
                    require(len(branches) == n + r and kept <= branches.keys(), "commit does not match routed branches")
                    for branch, picks in branches.items():
                        (req.kept if branch in kept else req.rejected).update(picks)
                req.committed_rows += n
                req.rejected_rows += r
                req.offered += n + r - 1
                req.accepted += max(0, n - 1)
                committed += n
                rejected += r
            elif kind == "draft":
                req = active[event["slot"]]
                require(req.name == event["request"] and event["assignments"] == 0, "invalid dense draft")
                dense = integer(event["rows"], "draft rows", 1)
                req.rows["draft"] += dense
                dense_drafts += dense
            elif kind == "request_end":
                slot = event["slot"]
                require(not any(s == slot for _, s in pending), "request totals differ: unresolved verification")
                req = active.pop(slot)
                require(req.name == event["request"], "unmatched request end")
                counts = dict(zip(PHASES, event["rows"], strict=True))
                require(all(type(n) is int and n >= 0 for n in counts.values()), "invalid request rows")
                if detailed or draft_visit is None:
                    require(counts["draft"] == req.rows["draft"], "draft rows differ from request")
                require(event.get("committed_rows", req.committed_rows) == req.committed_rows
                        and event.get("rejected_rows", req.rejected_rows) == req.rejected_rows,
                        "request commitment differs from commit events")
                if detailed:
                    require(all(counts[p] == req.rows[p] for p in PHASES), "request rows differ from routes")
                    require(all(event.get(key, 0) == req.moves[key] for key in (*movement_fields, "tail_dropped")),
                            "request movement or tail totals differ from detailed events")
                rows_per_phase.update(counts)
                request_count += 1
                keys = set()
                execution = Counter()
                decode_execution = Counter()
                for counter in event["counters"]:
                    phase, layer, visit, expert, picks, invocations, hit, miss, hit_b, miss_b, lanes, kept, gone = counter
                    key = (phase, visit, expert)
                    size = body_bytes[(layer, expert)]
                    require(phase in PHASES and ((phase == "draft") == (visit == draft_visit)) and key not in keys
                            and layers[visit] == layer and 0 < invocations <= picks
                            and len(lanes) == len(EXECUTION) and sum(lanes) == picks
                            and sum(lanes[:2]) == hit and hit + miss == picks
                            and hit_b == hit * size and miss_b == miss * size
                            and kept >= 0 and gone >= 0 and kept + gone == (picks if phase == "verify" else 0),
                            "inconsistent per-expert counter")
                    if detailed:
                        require(key in req.lanes and [req.lanes[key][lane] for lane in range(len(EXECUTION))] == lanes
                                and req.invocations[key] == invocations and kept == req.kept[key] and gone == req.rejected[key],
                                "per-expert counters differ from ordered routes or kept verification branches")
                    keys.add(key)
                    request_picks += picks
                    if phase == "draft":
                        draft_picks += picks
                    else:
                        execution.update(dict(enumerate(lanes)))
                        if phase in ("decode", "verify"):
                            decode_execution.update(dict(enumerate(lanes)))
                if engine_work:
                    copies = integer(event["dispatch_copies"], "dispatch copies")
                    prompt_copies = integer(event["prompt_device_copies"], "prompt device copies")
                    if detailed:
                        require(copies == req.moves["dispatch_copies"]
                                and prompt_copies == req.moves["prompt_device_copies"],
                                "dispatch copies differ from movement rows")
                    cpu = execution[4] + execution[6]
                    want = dict(lookups=execution[0] + cpu, hits=execution[0], cpu=cpu,
                                staged=sum(execution[i] for i in (2, 3, 5, 8)), peer=execution[1],
                                tail=event.get("tail_dropped", 0), copies=copies, drafts=counts["draft"],
                                offered=req.offered, accepted=req.accepted, rejected=req.offered - req.accepted)
                    work = event["engine_work"]
                    for key, value in want.items():
                        require(integer(work[key], f"engine {key}") == value,
                                f"engine work differs from recorded rows: {key} ({work[key]} vs {value})")
                    require(work.keys() == want.keys(), "unknown engine work counter")
                    engine_totals.update(work)
                    if "engine_report" in event:
                        report = event["engine_report"]
                        require(all(type(value) is int and value >= 0 for value in report.values()),
                                "invalid engine DONE counters")
                        require(counts["prompt"] == max(0, report["prompt"] - 1)
                                and counts["decode"] + req.committed_rows >= report["generated"],
                                "recorded prompt or generated rows differ from engine DONE")
                        require(report["prompt_copies"] == prompt_copies and report["accepted"] == req.accepted
                                and report["offered"] <= req.offered,
                                "recorded prompt copies or draft verdicts differ from engine DONE")
                        require(report["hits"] <= decode_execution[0]
                                and report["lookups"] <= sum(decode_execution[i] for i in (0, 4, 6))
                                and report["offload"] <= sum(decode_execution[i] for i in (1, 2, 3, 5, 8)),
                                "recorded decode lanes undercount engine DONE")
                if detailed:
                    require(keys == req.lanes.keys(), "missing per-expert counter")
            elif kind in ("movement", "capacity"):
                check_movement(event, active, pools, tier_kinds)
                if header["engine"] == "strata" and event.get("pending") is not None:
                    key = (event["pool"], event["slot"])
                    require(key not in pending_moves, "slot has two pending copies")
                    pending_moves.add(key)
            elif kind == "ready" and header["engine"] == "strata":
                key = (event["pool"], event["slot"])
                require(key in pending_moves, "ready without a pending copy")
                pending_moves.remove(key)
            elif kind not in ("ready", "round", "step", "dispatch", "cold_job"):
                raise ValueError(f"unknown recorder event {kind!r}")
        except (KeyError, ValueError, TypeError, IndexError) as error:
            raise ValueError(f"line {line}: {error}") from error
    require(not engine_work or trailer.get("engine_work") == dict(engine_totals),
            "engine work differs from trailer")
    require(draft_picks == routed_drafts * top_k, "draft pick total differs from routed drafts")
    require(not (active or pending or route_visits or pending_moves) and rows > 0 and count == trailer["events"]
            and assignments == request_picks == trailer["assignments"]
            and committed + rejected == rows_per_phase["verify"]
            and sum(rows_per_phase[p] for p in ("prompt", "decode", "verify")) + routed_drafts == rows
            and rows_per_phase["draft"] == routed_drafts + dense_drafts,
            "request, verification or assignment totals differ from trailer")
    return dict(complete=True, mode=mode, requests=request_count, forwards=forwards,
                visits=target_visits, top_k=top_k, full_row_assignments=expected, full_rows=full,
                partial_rows=rows-full, routed_draft_rows=routed_drafts, partial_target_rows=rows-full-routed_drafts,
                assignments=assignments, tail_dropped=bypassed, rows=dict(rows_per_phase),
                committed_rows=committed, rejected_rows=rejected, dropped_records=0,
                **({"engine_work": dict(engine_totals)} if engine_work else {}))


class Trace:
    def __init__(self, header, events, trailer):
        self.expert_use = header.get("format") == EXPERT_USE
        self.observed = self.expert_use and header.get("placement") == "observed"
        if self.expert_use:
            require(header.get("mode") == "detailed", "cache replay requires ordered detailed routes")
            self.completeness = check_expert_use(header, events, trailer)
        else:
            require(header.get("version") == 1 and header.get("format") == "strata-cache-replay",
                    "expected strata-expert-use or strata-cache-replay version 1 header")
            require(header.get("dropped_records") == 0 and trailer.get("dropped_records") == 0
                    and trailer.get("complete") is True, "trace must be complete with zero dropped records")
        self.geometry = Geometry(header["geometry"]["experts"])
        self.engine = header["engine"]
        self.settings = header.get("settings", {})
        self.pool_specs = [p for p in header["pools"] if not p.get("snapshot_only", False)]
        self.tiers = {}
        for tier in header["tiers"]:
            kind = tier["kind"]
            name = tier["id"]
            require(isinstance(name, str) and name and name not in ("combined", "all RAM", "storage", "scratch"),
                    f"invalid tier name {name!r}")
            require(kind in ("card", "ram") and name not in self.tiers, f"invalid or duplicate tier {name}")
            self.tiers[name] = kind
        pool_ids = set()
        for spec in self.pool_specs:
            name = spec["id"]
            require(isinstance(name, str) and name and name not in pool_ids and spec["tier"] in self.tiers,
                    f"invalid, duplicate or unplaced pool {name}")
            require(spec.get("role", "static") in ("static", "backing", "primary", "peer", "adaptive", "cold"),
                    f"invalid role for pool {name}")
            for layer in spec.get("layers", []):
                require(type(layer) is int and 0 <= layer < len(self.geometry.experts),
                        f"invalid layer in pool {name}")
            pool_ids.add(name)
        self.bodies = {}
        for definition in header["bodies"]:
            key = self.geometry.body(definition["id"])
            size = integer(definition["bytes"], "body bytes", 1)
            allocation = integer(definition.get("allocation_bytes", size), "body allocation bytes", size)
            saved = definition.get("saved_ns", {})
            for tier, value in saved.items():
                require(tier in self.tiers, f"unknown saved_ns tier {tier}")
                number(value, "saved_ns")
            pools = frozenset(definition["pools"]) if "pools" in definition else None
            require(pools is None or pools <= pool_ids, f"unknown eligible pool for {key}")
            require(key not in self.bodies, f"duplicate body {key}")
            layout = definition.get("class", "")
            require(isinstance(layout, str), f"invalid class for {key}")
            self.bodies[key] = Body(size, layout, allocation, saved, pools)
        self.body_keys = {key: key for key in self.bodies}
        self.rankings = {name: [self.key(key) for key in ranking]
                         for name, ranking in header.get("rankings", {}).items()}
        for name, ranking in self.rankings.items():
            require(None not in ranking and len(set(ranking)) == len(ranking), f"invalid {name} ranking")
        if self.rankings.get("learned"):
            session = header.get("session")
            training = header.get("learned_sessions", [])
            require(isinstance(session, str) and session and isinstance(training, list) and training
                    and all(isinstance(item, str) and item for item in training) and session not in training,
                    "learned ranking needs named training sessions disjoint from the evaluation session")
        self.events = events
        self.trailer = trailer
        require(trailer.get("events") == len(events), "event count differs from trace trailer")
        time = -1
        first_seq = header.get("first_seq")
        if first_seq is not None:
            integer(first_seq, "first event sequence")
        assignments = 0
        self.dispatches = 0
        for offset, (line, event) in enumerate(events):
            try:
                kind = event["type"]
                require(kind in ("route", "dispatch", "round", "step", "ready", "capacity", "movement",
                                 "commit", "cold_job", *RECORDER_EVENTS),
                        f"unsupported event type {kind!r}")
                if first_seq is not None:
                    require(integer(event["seq"], "event sequence") == first_seq + offset,
                            "missing or out-of-order event sequence")
                if "timestamp_ns" in event:
                    stamp = integer(event["timestamp_ns"], "timestamp_ns")
                    require(stamp >= time, "timestamps go backwards")
                    time = stamp
                if kind == "route":
                    route = self.route(event)
                    event["_route"] = route
                    del event["rows"]
                    event.pop("weights", None)
                    assignments += route.counts.total()
                    self.dispatches += 1
                if "compare" in event:
                    require(event["compare"] is False or isinstance(event["compare"], dict),
                            "compare must be an object or false")
            except (KeyError, TypeError, ValueError) as error:
                raise ValueError(f"line {line}: {error}") from error
        require(self.dispatches and assignments == trailer.get("assignments"),
                "routed assignment count differs from trace trailer or no routes were recorded")

    def key(self, key):
        if key is None:
            return None
        pair = self.geometry.body(key)
        require(pair in self.bodies, f"undeclared body {list(pair)}")
        return self.body_keys[pair]

    def route(self, event):
        layer = integer(event["layer"], "route layer")
        require(layer < len(self.geometry.experts), "route layer outside geometry")
        phase = event.get("phase")
        require(phase in PHASES or (self.expert_use and phase == "mixed" and event.get("row_info")),
                "invalid route phase")
        integer(event.get("visit", 0), "visit")
        rows = tuple(tuple(self.key([layer, expert] if type(expert) is int else expert) for expert in row)
                     for row in event["rows"])
        require(rows and all(rows) and all(key and key[0] == layer for row in rows for key in row),
                "empty route or inconsistent route layer")
        weights = event.get("weights")
        if weights is not None:
            require(len(weights) == len(rows) and all(len(w) == len(r) for w, r in zip(weights, rows)),
                    "weights must match rows")
            require(all(type(w) in (float, int) and math.isfinite(w) for row in weights for w in row), "invalid weight")
        return Route(rows, weights, Counter(key for row in rows for key in row))

    def pools(self):
        return {spec["id"]: Pool(spec, self) for spec in self.pool_specs}


def read_records(path):
    """Read JSON Lines with line numbers, including the header and trailer."""
    def records(stream):
        for line, text in enumerate(stream, 1):
            if text.strip():
                try:
                    record = json.loads(text)
                    require(isinstance(record, dict), "record must be an object")
                except ValueError as error:
                    raise ValueError(f"line {line}: {error}") from error
                yield line, record

    with open(path, encoding="utf-8") as stream:
        entries = list(records(stream))
    require(len(entries) >= 3, "missing header, events or trailer")
    header, trailer = entries[0][1], entries[-1][1]
    require(header.get("type") == "header" and trailer.get("type") == "end", "missing header or end record")
    return header, entries[1:-1], trailer


def read_trace(path):
    return Trace(*read_records(path))
