"""Input adapters and physical placement for the offline cache replay."""

from collections import Counter
from dataclasses import dataclass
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


class Trace:
    def __init__(self, header, events, trailer):
        require(header.get("version") == 1 and header.get("format") == "strata-cache-replay",
                "expected strata-cache-replay version 1 header")
        require(header.get("dropped_records") == 0 and trailer.get("dropped_records") == 0
                and trailer.get("complete") is True, "trace must be complete with zero dropped records")
        self.geometry = Geometry(header["geometry"]["experts"])
        self.engine = header["engine"]
        self.settings = header.get("settings", {})
        self.pool_specs = header["pools"]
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
                                 "commit", "cold_job"),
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
        require(event.get("phase") in ("prompt", "decode", "draft", "verify"), "invalid route phase")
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


def read_trace(path):
    """Read the v1 adapter envelope. The first and last records are header and end."""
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
    return Trace(header, entries[1:-1], trailer)
