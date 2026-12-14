"""Input adapters and physical placement for the offline cache replay."""

from collections import Counter, defaultdict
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
    cpu_rows = event.get("cpu_subblock_rows")
    if cpu_rows:
        dispatches = defaultdict(dict)
        for i, (row, meta) in enumerate(zip(route.rows, info)):
            for key, lane in zip(row, meta["lanes"]):
                block = i // cpu_rows if lane in (4, 6) else -1
                dispatches[block].setdefault(meta["phase"], Counter())[key] += 1
        for phases in dispatches.values():
            total = Counter()
            for counts in phases.values():
                total.update(counts)
            yield total, phases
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
    discarded_rows: int = 0
    verify_steps: int = 0
    offered: int = 0
    accepted: int = 0
    moves: Counter = field(default_factory=Counter)
    ornith: Counter = field(default_factory=Counter)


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


class Hy4Check:
    """Reconcile the CPU wave and placement ledger with actual target dispatches."""

    skip_fields = ("cpu_skips", "peer_tail_skips")

    def __init__(self, header, body_bytes, format_version):
        self.format_version = format_version
        self.body_bytes = body_bytes
        self.pools = {p["id"]: p for p in header["pools"]}
        self.ram = {tuple(b) for b in self.pools["hy4-ram"]["slots"]}
        self.mapped = {tuple(b) for b in self.pools["hy4-mapped"]["slots"]}
        local = self.pools["hy4-local"]
        self.device = int(local["tier"].removeprefix("gpu"))
        self.static = {tuple(b) for b in local["slots"]}
        self.peers = {tuple(b) for p in header["pools"] if p["role"] == "peer" for b in p["slots"]}
        self.adaptive = self.owners("hy4-adaptive")
        self.cold = self.owners("hy4-cold")
        self.file = set(body_bytes) - self.ram - self.mapped - self.static - self.peers
        self.placement = []
        self.moves = {}
        self.reads = defaultdict(list)
        self.staged = defaultdict(set)
        self.expected = {}
        self.totals = Counter()

    def owners(self, pool):
        return [tuple(b) if b is not None else None for b in self.pools[pool]["slots"]]

    def route(self, event, active):
        require(event["stage"] == 0 and event["device"] == self.device,
                "Hy4 route has the wrong stage or primary device")
        self.placement.append((event["observed_ns"], event))
        for r, (ids, info) in enumerate(zip(event["rows"], event["row_info"], strict=True)):
            if any(field in info for field in self.skip_fields):
                peers = {e for e, lane in zip(ids, info["lanes"], strict=True) if lane == 1}
                for field in self.skip_fields:
                    skipped = info.get(field, [])
                    require(isinstance(skipped, list)
                            and all(type(e) is int and e in peers for e in skipped)
                            and len(set(skipped)) == len(skipped),
                            f"invalid Hy4 {field} annotation for peer routes")
                    peers.difference_update(skipped)
                    active[info["slot"]].moves[field] += len(skipped)
            for e, lane in zip(ids, info["lanes"], strict=True):
                key = event["layer"], e
                if key in self.file:
                    index = event["sequence"], r // 512 * 512, key
                    require(lane in (4, 6) and self.expected.setdefault(index, lane) == lane,
                            "cold body has conflicting execution lanes in a subblock")

    def movement(self, event, active):
        reason = event["reason"]
        slots = event["request_slots"]
        move_fields = {}
        if reason.startswith("cold-"):
            require(len(slots) == 1, "cold work must belong to one request")
            key = tuple(event["body"])
            subblock = integer(event["subblock"], "cold subblock")
            wave = integer(event["wave"], "cold wave")
            slot = integer(event["storage_slot"], "cold slot")
            require(subblock % 512 == 0 and key in self.file and event["visit"] == key[0]
                    and slot < len(self.cold), "invalid Hy4 cold subblock or slot")
            index = event["sequence"], subblock, key
            if reason in ("cold-demand", "cold-hit"):
                require(index not in self.moves and (reason == "cold-hit") == (wave == 0),
                        "duplicate Hy4 cold use or wrong wave")
                self.moves[index] = event
                self.placement.append((event["observed_ns"], event))
                if reason == "cold-demand":
                    move_fields = {"cold_reads": 1, "cold_bytes": self.body_bytes[key]}
                else:
                    move_fields = {"cold_hits": 1}
            else:
                require(reason == "cold-demand-read", "unexpected Hy4 cold read priority")
                self.reads[index].append(event)
        elif reason.startswith(("prompt-stage-hy4-", "hy4-decode-stage")):
            key = tuple(event["body"]) if "body" in event else None
            self.staged[event["sequence"], event["visit"]].add(key)
            if reason == "hy4-decode-stage":
                move_fields = {"streamed_bytes": event["bytes"], "decode_copies": 1}
            else:
                move_fields = {"prompt_bytes": event["bytes"]}
        elif reason in ("hy4-decode-promote", "hy4-prefill-promote", "hy4-reclaim", "hy4-promote-ready"):
            if reason != "hy4-promote-ready":
                self.placement.append((event["observed_ns"], event))
            if reason == "hy4-promote-ready" or ("install" in event and reason != "hy4-reclaim"):
                move_fields = {"promotes": 1}
        for slot in slots:
            active[slot].moves.update(move_fields)

    def verify_io(self):
        require(self.moves.keys() == self.expected.keys() and self.reads.keys() <= self.moves.keys(),
                "missing or extra Hy4 cold subblock work")
        for index, m in self.moves.items():
            spans = self.reads.get(index, ())
            hit = m["reason"] == "cold-hit"
            require(self.expected[index] == (4 if hit else 6), "Hy4 cold source disagrees with lane")
            total, up = m["aligned_bytes"], m["gate_up_bytes"]
            require(0 < up <= total and total >= self.body_bytes[index[2]],
                    "invalid Hy4 cold aligned coverage")
            sizes = [] if hit else [total] if up == total else [up, total - up]
            names = [] if hit else ["body"] if up == total else ["gate+up", "down"]
            require([r["requested_bytes"] for r in spans] == sizes and [r["projection"] for r in spans] == names,
                    "Hy4 cold projection coverage differs from submitted spans")
            end_offset = spans[0]["file_offset"] if spans else 0
            ready = m["observed_ns"]
            for i, read in enumerate(spans):
                body_bytes = self.body_bytes[index[2]]
                minimum = min(up, body_bytes) if i == 0 else body_bytes - up
                require(minimum <= read["bytes"] <= sizes[i] and read["wave"] == m["wave"] and read["storage_slot"] == m["storage_slot"]
                        and read["file_offset"] == end_offset
                        and ready <= read["submitted_ns"] <= read["completed_ns"] <= read["ready_ns"]
                        <= read["consumed_ns"] and read["readiness_upper_bound"] is True and (i != 0 or read["consumed_ns"] == m["consumed_ns"]),
                        "Hy4 cold projection offset or timing differs from its wave")
                end_offset += read["requested_bytes"]
                ready = read["completed_ns"]

    def verify_placement(self):
        ready = {b for b in self.adaptive if b is not None}
        pending = {}
        for _, event in sorted(self.placement, key=lambda x: x[0]):
            if event["type"] == "route":
                staged = self.staged[event["sequence"], event["visit"]]
                for ids, info in zip(event["rows"], event["row_info"]):
                    for e, lane in zip(ids, info["lanes"]):
                        key = event["layer"], e
                        if key in self.static or key in ready:
                            allowed = lane == 0
                        elif key in self.peers:
                            allowed = lane == 1
                        elif key in self.mapped:
                            allowed = lane == 2
                        elif key in self.ram:
                            allowed = lane == (3 if key in staged else 4)
                        else:
                            allowed = key in self.file and lane in (4, 6)
                        require(allowed, f"Hy4 placement disagrees with execution lane for routed body {key}")
            elif event["type"] == "ready":
                slot = event["slot"]
                require(slot in pending, "Hy4 placement ready without pending copy")
                self.adaptive[slot] = pending.pop(slot)
                ready.add(self.adaptive[slot])
            elif event["reason"].startswith("cold-"):
                slot = event["storage_slot"]
                key = tuple(event["body"])
                if event["reason"] == "cold-hit":
                    require(self.cold[slot] == key, "Hy4 cold hit has the wrong slot owner")
                else:
                    require(self.cold[slot] == (tuple(event["evicted"]) if "evicted" in event else None),
                            "Hy4 cold eviction has the wrong slot owner")
                    self.cold[slot] = key
            else:
                slot = event["slots"][0] if event["type"] == "capacity" else event["slot"]
                old = self.adaptive[slot]
                require(slot not in pending and old == (tuple(event["evicted"]) if "evicted" in event else None),
                        "Hy4 adaptive slot mutation disagrees with current owner")
                ready.discard(old)
                self.adaptive[slot] = None
                if "pending" in event:
                    pending[slot] = tuple(event["pending"])
                elif "install" in event:
                    self.adaptive[slot] = tuple(event["install"])
                    ready.add(self.adaptive[slot])
        require(not pending, "Hy4 placement ended with pending copies")

    def request(self, event, req, counts, cpu, peer, detailed):
        observed = event["hy4_dispatch"]
        fields = {"cold_reads", "cold_hits", "cold_bytes", "streamed_bytes", "promotes"}
        if self.format_version == 2:
            fields.update(("prompt_bytes", "decode_copies"))
            require(observed.keys() == fields.union(self.skip_fields), "missing Hy4 dispatch counters")
        else:
            # Early unversioned captures without skip evidence can reconcile only zero skips.
            require(observed.keys() in (fields, fields.union(self.skip_fields)), "missing Hy4 dispatch counters")
        cpu_skips, peer_tail_skips = (integer(observed.get(k, 0), f"Hy4 dispatch {k}") for k in self.skip_fields)
        require(cpu_skips + peer_tail_skips <= peer, "Hy4 CPU skips exceed peer assignments")
        if detailed:
            require(all(observed[k] == req.moves[k] for k in fields),
                    "Hy4 dispatch counters differ from detailed movements")
            for key, value in zip(self.skip_fields, (cpu_skips, peer_tail_skips)):
                require(value == req.moves[key], f"Hy4 dispatch differs from detailed routes: {key}")
        work = event["hy4_work"]
        expected = dict(counts, kept=req.committed_rows, rejected=req.rejected_rows,
                        cpu_pairs=cpu, cpu_skips=cpu_skips, cold_errors=0,
                        tail=event["tail_dropped"] + peer_tail_skips, **{k: observed[k] for k in fields})
        expected["drafts"] = expected.pop("draft")
        if self.format_version == 2:
            expected.update(prompt_copies=event["prompt_device_copies"], offered=req.offered,
                            accepted=req.accepted, discarded=req.discarded_rows, verify_steps=req.verify_steps)
        for key, value in expected.items():
            require(integer(work[key], f"Hy4 {key}") == value,
                    f"Hy4 engine work differs from recorded work: {key}")
        generated = integer(work["generated"], "Hy4 generated")
        require(work.keys() == expected.keys() | {"generated"}
                and generated <= counts["decode"] + req.committed_rows + 1,
                "Hy4 generated count differs from target work")
        self.totals.update(work)


ORNITH_FIELDS = frozenset((
    "hybrid_card", "cpu", "peer", "peer_launches", "tier_hits", "tier_misses", "tier_in", "tier_out",
    "tier_blob", "primary_swaps", "peer_swaps", "peer_swap_bytes", "prompt_layers",
    "peer_prompt_refusals", "check_rows", "check_bad", "offered", "accepted", "rejected", "cpu_skips",
    "cpu_shadow", "stage_card_copies", "stage_ram_copies", "stage_card_bytes", "stage_ram_bytes", "merge_bytes",
    "peer_activation_download_bytes",
))


class OrnithCheck:
    def __init__(self, header, geometry, body_bytes):
        self.body_bytes = body_bytes
        self.geometry = geometry
        settings = header["geometry"]
        self.merge_row_bytes = None
        if "n_embd" in settings:
            n_embd = integer(settings["n_embd"], "Ornith embedding width", 1)
            self.merge_row_bytes = (n_embd + 1) * settings["top_k"] * 4
        self.pools = {p["id"]: p for p in header["pools"]}
        self.slots = {}
        self.owners = {"primary": set(), "peer": set(), "backing": set()}
        self.primary = {}
        self.primary_slot = {}
        for name, pool in self.pools.items():
            role = pool["role"]
            layer = integer(pool["layer"], "Ornith pool layer")
            require(layer < len(geometry.experts) and role in self.owners, "invalid Ornith pool role or layer")
            if role == "primary":
                require(layer not in self.primary and pool["tier"].startswith("gpu"), "invalid Ornith primary pool")
                self.primary[layer] = pool
            for slot, owner in enumerate(pool["slots"]):
                key = geometry.body(owner)
                require(key[0] == layer and key not in self.owners[role], "invalid Ornith slot owner")
                self.slots[name, slot] = key
                self.owners[role].add(key)
                if role == "primary":
                    self.primary_slot[key] = slot
        self.pending = {}
        self.stage = {}
        self.native = Counter()
        self.lanes = Counter()

    def movement(self, event, active):
        reason = event["reason"]
        slots = event["request_slots"]
        require(len(slots) == 1, "Ornith movement must have one work owner")
        work = active[slots[0]].ornith
        count_bytes = integer(event["bytes"], "Ornith copy bytes")
        if reason in ("q36-stage-card", "q36-stage-ram"):
            layer, expert = self.geometry.body(event["body"])
            count = integer(event["body_count"], "Ornith staged expert count", 1)
            require(layer == event["visit"] and expert + count <= self.geometry.experts[layer],
                    "invalid Ornith staging range")
            keys = {(layer, i) for i in range(expert, expert + count)}
            is_card = reason == "q36-stage-card"
            name = "stage_card" if is_card else "stage_ram"
            work[name + "_copies"] += 1
            work[name + "_bytes"] += count_bytes
            require(event["source"] == ("card" if is_card else "ram") and event["destination"] == "card",
                    "invalid Ornith staging direction")
            owners = self.owners["primary" if is_card else "backing"]
            require(keys <= owners and count_bytes == count * self.primary[layer]["slot_bytes"],
                    "Ornith staging source or bytes differ from placement")
            if is_card:
                first_slot = self.primary_slot[layer, expert]
                require(all(self.primary_slot[layer, expert + i] == first_slot + i for i in range(count)),
                        "Ornith staging copy crosses noncontiguous primary slots")
            staged = self.stage.setdefault((event["sequence"], layer), {})
            require(not (keys & staged.keys()), "Ornith staging range overlaps another copy")
            staged.update(dict.fromkeys(keys, event))
        elif reason in ("q36-primary-swap", "q36-peer-swap"):
            ref = event["pool"], event["slot"]
            remote = reason == "q36-peer-swap"
            role = "peer" if remote else "primary"
            key = self.geometry.body(event["body"])
            old = self.geometry.body(event["evicted"])
            require(self.pools[ref[0]]["role"] == role and self.slots[ref] == old
                    and old[0] == key[0] == event["visit"] and key in self.owners["backing"]
                    and key not in self.owners[role] and ref not in self.pending
                    and count_bytes == self.body_bytes[key], "invalid Ornith replacement")
            require(event.get("pending" if remote else "install") == event["body"],
                    "Ornith replacement publication disagrees with copy stream")
            self.owners[role].remove(old)
            if remote:
                self.pending[ref] = key
                work["peer_swaps"] += 1
                work["peer_swap_bytes"] += count_bytes
            else:
                self.slots[ref] = key
                self.owners[role].add(key)
                del self.primary_slot[old]
                self.primary_slot[key] = ref[1]
                work["primary_swaps"] += 1
        elif reason in ("q36-peer-input", "q36-peer-output"):
            work["tier_in" if reason == "q36-peer-input" else "tier_out"] += count_bytes
        elif reason == "q36-peer-refusal":
            work["peer_prompt_refusals"] += 1
        elif reason in ("q36-peer-check", "q36-peer-check-bad"):
            work["check_rows" if reason == "q36-peer-check" else "check_bad"] += integer(
                event.get("units", 0), "Ornith peer diagnostic rows")
        elif reason == "q36-merge-upload":
            work["merge_bytes"] += count_bytes
        else:
            require(reason == "q36-peer-activation-download", "unknown Ornith movement")
            work["peer_activation_download_bytes"] += count_bytes

    def ready(self, event):
        ref = event["pool"], event["slot"]
        key = self.pending.pop(ref)
        self.slots[ref] = key
        self.owners["peer"].add(key)

    def route(self, event, active):
        layer, path = event["layer"], event["q36_path"]
        require(path in ("resident", "prompt", "streamed", "hybrid"), "invalid Ornith dispatch")
        planned, compare, reference = (event[name] for name in
                                      ("q36_peer_planned", "q36_peer_compare", "q36_cpu_reference"))
        require(all(type(flag) is bool for flag in (planned, compare, reference))
                and (not planned or path == "hybrid") and (planned or not (compare or reference)),
                "invalid Ornith peer dispatch")
        require(event["device"] == int(self.primary[layer]["tier"][3:]), "wrong Ornith primary device")
        work = active[event["row_info"][0]["slot"]].ornith
        work["prompt_layers"] += path in ("prompt", "streamed")
        staged = self.stage.pop((event["sequence"], layer), {})
        if path == "streamed":
            require(len(staged) == self.geometry.experts[layer], "missing Ornith prompt staging copies")
        else:
            require(not staged, "unexpected Ornith prompt staging copies")
        peer = set()
        peers = 0
        merged = False
        used = set()
        for ids, info in zip(event["rows"], event["row_info"]):
            for expert, lane in zip(ids, info["lanes"]):
                key = (layer, expert)
                on_card = key in self.owners["primary"]
                if path == "streamed":
                    move = staged[key]
                    used.add(tuple(move["body"]))
                    expected = 0 if move["source"] == "card" else 3
                elif path == "hybrid":
                    on_peer = key in self.owners["peer"]
                    expected = 1 if planned and on_peer and (not on_card or compare) else 0 if on_card else 4
                else:
                    require(on_card, "resident Ornith dispatch is missing a primary slot")
                    expected = 0
                require(lane == expected, f"Ornith placement disagrees with execution lane for {key}")
                if lane == 1:
                    peers += 1
                    peer.add(key)
                if path == "hybrid":
                    work["hybrid_card"] += lane == 0
                    work["cpu"] += lane == 4
                    work["tier_misses"] += lane == 4 and planned
                    merged |= lane in (1, 4)
        if merged and self.merge_row_bytes is not None:
            work["merge_from_picks"] += len(event["rows"]) * self.merge_row_bytes
        if compare and peers:
            work["peer_comparisons"] += 1
        for move in staged.values():
            require(move["unused"] == (tuple(move["body"]) not in used), "wrong Ornith staging consumption")
        work["peer"] += peers
        work["tier_hits"] += peers
        work["peer_launches"] += peers > 0
        work["tier_blob"] += sum(self.body_bytes[key] for key in peer)
        work["cpu_shadow" if reference else "cpu_skips"] += peers

    def request_end(self, event, req, execution, detailed):
        work, evidence = event["ornith_work"], event["ornith_evidence"]
        require(work.keys() == evidence.keys() == ORNITH_FIELDS, "invalid Ornith work counters")
        for key in sorted(ORNITH_FIELDS):
            value = integer(work[key], f"Ornith {key}")
            require(integer(evidence[key], f"Ornith evidence {key}") == value,
                    f"Ornith work differs from dispatch evidence: {key}")
            if detailed:
                require(req.ornith[key] == value, f"Ornith work differs from ordered observations: {key}")
        if detailed:
            if self.merge_row_bytes is not None:
                require(work["merge_bytes"] == req.ornith["merge_from_picks"],
                        "Ornith merge bytes differ from hybrid picks")
            if not req.ornith["peer_comparisons"]:
                require(work["cpu_shadow"] == work["check_rows"],
                        "Ornith CPU reference rows differ from peer checks")
        require(work["offered"] == req.offered and work["accepted"] == req.accepted
                and work["rejected"] == req.rejected_rows,
                "Ornith work differs from verification verdicts")
        require(work["primary_swaps"] + work["peer_swaps"] == event["admissions"] == event["evictions"],
                "Ornith replacements differ from movement counters")
        self.native.update(work)
        self.lanes.update(execution)

    def finish(self, trailer):
        require(not self.pending and not self.stage, "unresolved Ornith copy")
        require(trailer["ornith_work"] == dict(self.native), "Ornith request work differs from trailer")
        w = self.native
        require(w["cpu"] == self.lanes[4] and w["peer"] == w["tier_hits"] == self.lanes[1]
                and w["cpu_skips"] + w["cpu_shadow"] == self.lanes[1] and w["hybrid_card"] <= self.lanes[0]
                and w["tier_misses"] <= w["cpu"] and w["check_bad"] <= w["check_rows"]
                and not (self.lanes.keys() - {0, 1, 3, 4}),
                "Ornith engine counters differ from execution lanes")



def check_expert_use(header, events, trailer):
    """Check recorder streams independently of the replay placement model."""
    version = header.get("version")
    require(header.get("format") == EXPERT_USE and version in (1, 2, 3),
            "expected strata-expert-use version 1, 2 or 3")
    engine = header.get("engine")
    engine_work = version == 3 and engine in ("strata", "hy4")
    hy4_native = engine == "hy4"
    hy4_format = header.get("hy4_format", 1 if hy4_native else None)
    require((type(hy4_format) is int and hy4_format in (1, 2)) if hy4_native
            else "hy4_format" not in header, "unknown Hy4 expert-use format")
    require(version != 3 or engine in ("strata", "hy4", "ornith"), "unknown version 3 engine")
    require(not hy4_native or engine_work, "Hy4 requires version 3")
    require(engine != "ornith" or version == 3, "Ornith requires version 3")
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
    hy4_check = Hy4Check(header, body_bytes, hy4_format) if hy4_native else None
    if hy4_native:
        require(top_k == 16 and layers == list(range(41)) and geometry.experts == [512] * 41,
                "invalid Hy4 routing geometry")
    ornith = OrnithCheck(header, geometry, body_bytes) if engine == "ornith" else None
    tier_kinds = {tier["id"]: tier["kind"] for tier in header["tiers"]}
    pools = {p["id"]: p for p in header["pools"]}
    movement_fields = ("admissions", "evictions", "ram_admissions", "ram_evictions", "cold_admissions",
                       "cold_evictions", "loans", "refills", "promotions", "movement_bytes", "useful_prefetches")
    draft_visit = header["geometry"].get("draft_visit")
    if version == 2 or (version == 3 and draft_visit is not None):
        require(type(draft_visit) is int and draft_visit == len(layers) - 1 and draft_visit > 0,
                "invalid routed draft visit")
    else:
        require(draft_visit is None, "draft visit requires version 2")
    target_visits = len(layers) - (draft_visit is not None)
    expected = target_visits * top_k
    active, pending, route_visits = {}, {}, {}
    pending_moves = set()
    engine_totals = Counter()
    hy4_parents = {}
    routed_drafts = dense_drafts = draft_picks = 0
    rows_per_phase = Counter()
    request_count = forwards = full = rows = assignments = request_picks = committed = rejected = discarded = 0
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
                cpu_rows = event.get("cpu_subblock_rows")
                if hy4_native:
                    require(cpu_rows == 512 and not ends, "invalid Hy4 CPU subblock geometry")
                else:
                    require(cpu_rows is None, "CPU subblock geometry requires Hy4")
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
                    if version == 3:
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
                        dispatch = r // cpu_rows if cpu_rows and lane in (4, 6) else -1
                        if (slot, key, dispatch) not in invoked:
                            req.invocations[key] += 1
                            invoked.add((slot, key, dispatch))
                        if phase == "verify":
                            window = pending.setdefault((event["sequence"], slot), {})
                            window.setdefault(branch, Counter())[key] += 1
                    picks.append((slot, phase, info["position"], branch, info.get("parent"),
                                  info.get("chunk"), len(body_ids), tail))
                if ornith:
                    ornith.route(event, active)
                route_visits[visit] = picks
                if hy4_check:
                    hy4_check.route(event, active)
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
                if ornith:
                    require(not tail and (d == n or f == n), "Ornith forward lost target picks")
                routed_drafts += d
                if hy4_native:
                    require(visits == 41, "Hy4 target forward omitted a routed layer")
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
                    if hy4_native and first[0][1] == "verify":
                        hy4_parents[event["sequence"]] = {pick[3]: pick[4] for pick in first}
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
                kept_path = event["kept_rows"]
                accepted_path = kept_path
                if hy4_format == 2:
                    accepted_path = event["accepted_path"]
                    require(1 <= n <= len(accepted_path) and kept_path == accepted_path[:n],
                            "Hy4 kept rows must be a nonempty prefix of the accepted path")
                cut = len(accepted_path) - n
                executed = n + r + cut
                accepted_path_ids = set(accepted_path)
                kept = set(kept_path)
                require(len(kept_path) == len(kept) == n and len(accepted_path_ids) == len(accepted_path)
                        and all(type(k) is int and 0 <= k < executed for k in accepted_path),
                        "invalid kept verification rows")
                req = active[event["slot"]]
                require(req.name == event["request"], "unmatched commit request")
                if hy4_native:
                    require(not accepted_path or accepted_path[0] == 0, "Hy4 verify path must keep its anchor first")
                if detailed:
                    if hy4_native:
                        parents = hy4_parents.pop(event["sequence"])
                        require(all(parents[child] == parent for parent, child in zip(accepted_path, accepted_path[1:])),
                                "Hy4 kept rows do not follow verification parents")
                    branches = pending.pop((event["sequence"], event["slot"]))
                    require(len(branches) == executed and accepted_path_ids <= branches.keys(),
                            "commit does not match routed branches")
                    for branch, picks in branches.items():
                        if branch in kept:
                            req.kept.update(picks)
                        elif branch not in accepted_path_ids:
                            req.rejected.update(picks)
                req.committed_rows += n
                req.rejected_rows += r
                req.discarded_rows += cut
                req.verify_steps += 1
                req.offered += executed - 1
                req.accepted += max(0, n + cut - 1)
                if ornith:
                    require(n > 0 and kept == set(range(n)), "Ornith must keep the actual verification prefix")
                    req.ornith.update(offered=n+r-1, accepted=n-1, rejected=r)
                committed += n
                rejected += r
                discarded += cut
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
                if hy4_format == 2:
                    require(event["discarded_rows"] == req.discarded_rows, "Hy4 discarded rows differ from commit events")
                if detailed:
                    require(all(counts[p] == req.rows[p] for p in PHASES), "request rows differ from routes")
                    require(all(event.get(key, 0) == req.moves[key] for key in (*movement_fields, "tail_dropped")),
                            "request movement or tail totals differ from detailed events")
                rows_per_phase.update(counts)
                request_count += 1
                keys = set()
                execution = Counter()
                decode_execution = Counter()
                cut_picks = 0
                ornith_execution = Counter()
                ornith_picks = Counter()
                ornith_kept = Counter()
                for counter in event["counters"]:
                    phase, layer, visit, expert, picks, invocations, hit, miss, hit_b, miss_b, lanes, kept, gone = counter
                    key = (phase, visit, expert)
                    size = body_bytes[(layer, expert)]
                    require(phase in PHASES and ((phase == "draft") == (visit == draft_visit)) and key not in keys
                            and layers[visit] == layer and 0 < invocations <= picks
                            and len(lanes) == len(EXECUTION) and sum(lanes) == picks
                            and sum(lanes[:2]) == hit and hit + miss == picks
                            and hit_b == hit * size and miss_b == miss * size
                            and kept >= 0 and gone >= 0
                            and (kept + gone <= picks if phase == "verify" and hy4_format == 2
                                 else kept + gone == (picks if phase == "verify" else 0)),
                            "inconsistent per-expert counter")
                    if phase == "verify":
                        cut_picks += picks - kept - gone
                    if detailed:
                        require(key in req.lanes and [req.lanes[key][lane] for lane in range(len(EXECUTION))] == lanes
                                and req.invocations[key] == invocations and kept == req.kept[key] and gone == req.rejected[key],
                                "per-expert counters differ from ordered routes or kept verification branches")
                    keys.add(key)
                    request_picks += picks
                    if ornith:
                        ornith_execution.update({i: lane for i, lane in enumerate(lanes) if lane})
                        ornith_picks[phase, visit] += picks
                        if phase == "verify":
                            ornith_kept[visit] += kept
                    if phase == "draft":
                        draft_picks += picks
                    else:
                        execution.update(dict(enumerate(lanes)))
                        if phase in ("decode", "verify"):
                            decode_execution.update(dict(enumerate(lanes)))
                if engine_work:
                    require(cut_picks <= req.discarded_rows * expected, "too many discarded verification picks")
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
                    if hy4_check:
                        hy4_check.request(event, req, counts, cpu, execution[1], detailed)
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
                if ornith:
                    require(integer(event["ornith_prompt_rows"], "Ornith processed prompt rows") == counts["prompt"],
                            "Ornith recorded prompt differs from engine input receipt")
                    for phase, n in counts.items():
                        visits = (() if draft_visit is None else (draft_visit,)) if phase == "draft" else range(target_visits)
                        require(all(ornith_picks[phase, v] == n * top_k for v in visits),
                                "Ornith assignment count differs from phase and visit rows")
                    require(all(ornith_kept[v] == req.committed_rows * top_k for v in range(target_visits)),
                            "Ornith kept assignment count differs from verdict")
                    ornith.request_end(event, req, ornith_execution, detailed)
                if detailed:
                    require(keys == req.lanes.keys(), "missing per-expert counter")
            elif kind in ("movement", "capacity"):
                check_movement(event, active, pools, tier_kinds)
                if hy4_check:
                    hy4_check.movement(event, active)
                if ornith:
                    require(kind == "movement", "unexpected Ornith capacity event")
                    ornith.movement(event, active)
                if engine_work and event.get("pending") is not None:
                    key = (event["pool"], event["slot"])
                    require(key not in pending_moves, "slot has two pending copies")
                    pending_moves.add(key)
            elif kind == "ready" and ornith:
                ornith.ready(event)
            elif kind == "ready" and engine_work:
                if hy4_check:
                    hy4_check.placement.append((event["ready_ns"], event))
                key = (event["pool"], event["slot"])
                require(key in pending_moves, "ready without a pending copy")
                pending_moves.remove(key)
            elif kind not in ("ready", "round", "step", "dispatch", "cold_job"):
                raise ValueError(f"unknown recorder event {kind!r}")
        except (KeyError, ValueError, TypeError, IndexError) as error:
            raise ValueError(f"line {line}: {error}") from error
    if hy4_check:
        require(trailer.get("hy4_work") == dict(hy4_check.totals), "Hy4 engine work differs from trailer")
        if detailed:
            hy4_check.verify_io()
            hy4_check.verify_placement()
    require(not engine_work or trailer.get("engine_work") == dict(engine_totals),
            "engine work differs from trailer")
    if ornith:
        ornith.finish(trailer)
    require(draft_picks == routed_drafts * top_k, "draft pick total differs from routed drafts")
    require(not (active or pending or route_visits or pending_moves) and rows > 0 and count == trailer["events"]
            and assignments == request_picks == trailer["assignments"]
            and committed + rejected + discarded == rows_per_phase["verify"]
            and sum(rows_per_phase[p] for p in ("prompt", "decode", "verify")) + routed_drafts == rows
            and rows_per_phase["draft"] == routed_drafts + dense_drafts,
            "request, verification or assignment totals differ from trailer")
    return dict(complete=True, mode=mode, requests=request_count, forwards=forwards,
                visits=target_visits, top_k=top_k, full_row_assignments=expected, full_rows=full,
                partial_rows=rows-full, routed_draft_rows=routed_drafts, partial_target_rows=rows-full-routed_drafts,
                assignments=assignments, tail_dropped=bypassed, rows=dict(rows_per_phase),
                committed_rows=committed, rejected_rows=rejected, dropped_records=0,
                **({"engine_work": dict(engine_totals)} if engine_work else {}),
                **({"hy4_work": dict(hy4_check.totals)} if hy4_check else {}),
                **({"discarded_rows": discarded} if hy4_format == 2 else {}),
                **({"ornith_work": dict(ornith.native)} if ornith else {}))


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
