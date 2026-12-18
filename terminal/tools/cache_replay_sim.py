"""Placement, movement accounting, policy comparisons and verification."""

from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict, deque
from fractions import Fraction
from itertools import accumulate, combinations
import math

from cache_replay_cold import ColdRings
from cache_replay_engine import EnginePolicy
from cache_replay_trace import EXECUTION, integer, require, route_groups


ALTERNATIVES = ("initial", "fixed", "learned", "prompt", "lru", "frequency", "decayed-frequency",
                "schedule", "dynamic", "time-per-byte", "future-heuristic", "future-exact")


def comparison(event):
    return event.get("compare", {} if event["type"] == "round" else False)


def comparison_limits(trace, compare):
    limit = integer(compare.get("max_admissions", trace.settings.get("compare_admissions", 96)),
                    "comparison admissions")
    budget = integer(compare.get("max_bytes", trace.settings.get("compare_bytes", 2**63 - 1)),
                     "comparison byte limit")
    return limit, budget


def future_card_bounds(trace, scales):
    """Bound comparison-policy card hits by relaxing placement between changes."""
    cards = {tier for tier, kind in trace.tiers.items() if kind == "card"}
    if not cards:
        return []
    capacity = dict.fromkeys(((tier, scale) for tier in trace.tiers if tier in cards for scale in scales), 0)
    overhead, slots = Counter(), {}
    for pool in trace.pools().values():
        if pool.tier not in cards:
            continue
        overhead[pool.tier] += pool.overhead
        total = sum(slot.size for slot in pool.slots)
        used = 0
        eligible = []
        for slot in pool.slots:
            used += slot.size
            points = [(pool.tier, scale) for scale in scales if used <= total * scale]
            eligible.append(points)
            if slot.active:
                for point in points:
                    capacity[point] += slot.size
        slots[pool.name] = pool.slots, eligible

    initial = capacity.copy()
    demand, hits = Counter(), Counter()
    assignments = 0
    sizes = {key: body.allocation for key, body in trace.bodies.items()}
    uniform = len(set(sizes.values())) <= 1

    def finish_segment():
        if not demand or not any(capacity.values()):
            demand.clear()
            return
        if uniform:
            # Equal-size bodies reduce to taking the largest counts that fit.
            size = next(iter(sizes.values()))
            counts = list(accumulate(sorted(demand.values(), reverse=True), initial=0))
            for point, budget in capacity.items():
                hits[point] += counts[min(budget // size, len(demand))]
        else:
            # Exact densities keep the fractional-knapsack bound valid at ties.
            ranked = sorted(demand, key=lambda key: Fraction(demand[key], sizes[key]), reverse=True)
            byte_prefix = list(accumulate((sizes[key] for key in ranked), initial=0))
            hit_prefix = list(accumulate((demand[key] for key in ranked), initial=0))
            for point, budget in capacity.items():
                n = bisect_right(byte_prefix, budget) - 1
                hits[point] += hit_prefix[n]
                if n < len(ranked):
                    key = ranked[n]
                    # The attainable hits are integers, so floor the fractional tail.
                    hits[point] += (budget - byte_prefix[n]) * demand[key] // sizes[key]
        demand.clear()

    for _, event in trace.events:
        kind = event["type"]
        if kind == "route":
            counts = event["_route"].counts
            demand.update(counts)
            assignments += counts.total()
        if (comparison(event) is not False or kind in ("capacity", "ready")
                or (kind == "cold_job" and event.get("shared", False))):
            finish_segment()
        if kind == "capacity" and event["pool"] in slots:
            pool_slots, eligible = slots[event["pool"]]
            active = event["active"]
            require(type(active) is bool, "capacity active flag must be a boolean")
            for index in event["slots"]:
                slot = pool_slots[integer(index, "slot index")]
                if slot.active != active:
                    slot.active = active
                    for point in eligible[index]:
                        capacity[point] += slot.size if active else -slot.size
    finish_segment()
    return [dict(tier=tier, scale=str(scale), initial_capacity_bytes=initial[tier, scale] + overhead[tier],
                 assignments=assignments, assignment_hits_upper_bound=hits[tier, scale],
                 assignment_coverage_upper_bound=hits[tier, scale] / max(1, assignments))
            for tier, scale in capacity]


def exact_pool(trace, pools):
    """Delimit the state space before promising an exact bound."""
    movable = [pool for pool in pools.values() if pool.role in ("primary", "adaptive", "peer")]
    require(len(movable) == 1, "future-exact requires one mutable pool")
    pool = movable[0]
    require(trace.tiers[pool.tier] == "card", "future-exact requires a card pool")
    require(all(p is pool or p.tier != pool.tier for p in pools.values()),
            "future-exact requires the card pool to have no other pools on its tier")
    slots = [slot for slot in pool.slots if slot.active]
    require(not any(slot.pinned or slot.pending for slot in slots), "future-exact requires movable ready slots")
    require(len({(slot.size, slot.layer, slot.layout) for slot in slots}) <= 1,
            "future-exact requires interchangeable slots")
    require(not any(e["type"] in ("capacity", "ready", "movement", "cold_job") for _, e in trace.events),
            "future-exact requires constant capacity, instant copies and no exogenous movement")
    keys = sorted({key for _, e in trace.events if e["type"] == "route" for key in e["_route"].counts
                   if slots and pool.fits(slots[0], key, trace.bodies)} | pool.resident.keys())
    slots_count = min(len(slots), len(keys))
    require(len(keys) <= 16, "future-exact is limited to 16 relevant bodies")
    require(len({trace.bodies[key].size for key in keys}) <= 1, "future-exact requires equal transfer sizes")
    state_count = sum(math.comb(len(keys), n) for n in range(slots_count + 1))
    boundaries = sum(comparison(event) is not False for _, event in trace.events)
    require(state_count <= 256 and state_count**2 * boundaries <= 2_000_000,
            "future-exact fixture exceeds the search limit")
    return pool, keys, slots_count


def exact_schedule(trace, pools):
    """Enumerate all reachable resident sets, maximizing hits on the mutable card."""
    pool, keys, capacity = exact_pool(trace, pools)
    states = [frozenset(state) for n in range(capacity + 1) for state in combinations(keys, n)]
    start = frozenset(pool.resident)
    byte_size = trace.bodies[keys[0]].size if keys else 1
    front = {start: 0}
    segment = Counter()
    history = []
    for sequence, (_, event) in enumerate(trace.events):
        if event["type"] == "route":
            segment.update(event["_route"].counts)
        settings = comparison(event)
        if settings is False:
            continue
        cap, budget = comparison_limits(trace, settings)
        cap = min(cap, budget // byte_size)
        points = {state: n + sum(segment[key] for key in state) for state, n in front.items()}
        preds = {}
        front = {}
        ordered = sorted(points, key=lambda state: (-points[state], tuple(sorted(state))))
        for state in states:
            for old in ordered:
                if len(state - old) <= cap:
                    front[state], preds[state] = points[old], old
                    break
        history.append((sequence, preds))
        segment.clear()
    target = max(front, key=lambda state: front[state] + sum(segment[key] for key in state))
    optimal_hits = front[target] + sum(segment[key] for key in target)
    plan = {}
    for sequence, preds in reversed(history):
        plan[sequence] = target
        target = preds[target]
    return pool, plan, optimal_hits


class Replay:
    def __init__(self, trace, policy, scale, *, decay=.7, capture=False, verify=False,
                 byte_tolerance=0):
        self.trace, self.name = trace, policy
        self.pools = trace.pools()
        self.by_tier = {tier: [p for p in self.pools.values() if p.tier == tier] for tier in trace.tiers}
        self.ram_tiers = [tier for tier, kind in trace.tiers.items() if kind == "ram"]
        self.report_tiers = [*self.by_tier, *(["all RAM"] if len(self.ram_tiers) > 1 else []), "combined"]
        self.counterfactual = any(value != 1 for value in scale.values()) if isinstance(scale, dict) else scale != 1
        self.verify, self.byte_tolerance = verify, byte_tolerance
        self.capture = [] if capture else None
        self.summary = Counter()
        self.summary.update({key: 0 for key in ("movement_bytes", "modeled_body_bytes", "recorded_movement_bytes")})
        self.by_path = Counter()
        self.placement_by_tier = defaultdict(Counter)
        self.execution = Counter()
        self.tallies = defaultdict(Counter)
        self.slices = defaultdict(lambda: defaultdict(Counter))
        self.current = []
        self.pending_exchanges = {}
        self.staged = Counter()
        self.excluded = set()
        for pool in self.pools.values():
            fraction = scale.get(pool.tier, 1) if isinstance(scale, dict) else scale
            if fraction != 1:
                # Sweep each actual pool independently, retaining the physical slot order.
                budget = sum(slot.size for slot in pool.slots) * fraction
                for i, slot in enumerate(pool.slots):
                    budget -= slot.size
                    if budget < 0:
                        self.excluded.add((pool.name, i))
                        if slot.active:
                            if slot.pending:
                                pool.inflight.remove(slot.pending)
                                slot.pending = None
                            pool.set_body(i, None, trace.bodies)
                            slot.active = False
        for item in trace.settings.get("pending_exchanges", []):
            gpu, gi = self.slot_ref(item)
            ram = self.pools[item["ram_pool"]]
            ri = integer(item["ram_slot"], "RAM exchange slot")
            out = trace.key(item["out"])
            if self.counterfactual and ((gpu.name, gi) in self.excluded or (ram.name, ri) in self.excluded):
                continue
            require(gpu.slots[gi].pending and ram.slots[ri].body and out is not None
                    and gpu.slots[gi].pending == ram.slots[ri].body,
                    "invalid initial pending RAM exchange")
            self.pending_exchanges[gpu.name, gi] = ram, ri, out
            self.staged[ram.tier, out] += 1
        self.start_bytes = self.capacities()
        self.cold = ColdRings(self)
        self.policy = EnginePolicy(self) if policy == "engine" else Alternative(self, decay)

    def capacities(self):
        caps = {tier: sum(p.bytes() for p in pools) for tier, pools in self.by_tier.items()}
        caps["combined"] = sum(caps.values())
        if "all RAM" in self.report_tiers:
            caps["all RAM"] = sum(caps[tier] for tier in self.ram_tiers)
        return caps

    def tier_members(self, tier):
        return {key for pool in self.by_tier[tier] for key in pool.resident}

    def backing(self, key, *, include_cold=True):
        return next((p for tier in self.ram_tiers for p in self.by_tier[tier]
                     if (include_cold or p.role != "cold") and key in p.resident), None)

    def source(self, key):
        if ram := self.backing(key):
            return ram.tier
        for (tier, body), count in self.staged.items():
            if key == body and count:
                return tier
        return "storage"

    def decision(self, kind, **fields):
        self.current.append(dict(kind=kind, **{
            field: list(value) if isinstance(value, tuple) else value for field, value in fields.items()
        }))
        self.summary[kind] += 1
        if self.trace.observed and kind in ("loan", "regrow", "admit", "evict") and "pool" in fields:
            self.placement_by_tier[self.pools[fields["pool"]].tier][kind] += 1

    def movement(self, source, destination, size, reason, key=None, *, recorded=False):
        require(isinstance(source, str) and source and isinstance(destination, str) and destination
                and isinstance(reason, str) and reason, "invalid movement source, destination or reason")
        size = integer(size, "movement bytes")
        self.by_path[source, destination, reason] += size
        self.summary["movement_bytes"] += size
        self.summary["recorded_movement_bytes" if recorded else "modeled_body_bytes"] += size
        self.decision("move", source=source, destination=destination, bytes=size, reason=reason, body=key)

    def admit(self, pool, i, key, *, source=None, defer=False):
        slot = pool.slots[i]
        require(not slot.pinned and slot.active and slot.pending is None and
                pool.fits(slot, key, self.trace.bodies) and key not in pool.resident and key not in pool.inflight,
                f"ineligible admission of {key} into {pool.name}/{i}")
        old = slot.body
        if old is not None:
            self.decision("evict", pool=pool.name, slot=i, body=old)
        self.movement(source or self.source(key), pool.tier, self.trace.bodies[key].size, "admit", key)
        if defer:
            pool.set_body(i, None, self.trace.bodies)
            slot.pending = key
            pool.inflight.add(key)
            self.decision("submit", pool=pool.name, slot=i, body=key)
        else:
            pool.set_body(i, key, self.trace.bodies)
            self.decision("admit", pool=pool.name, slot=i, body=key)

    def stage_exchange(self, pool, i, key, ram):
        old = pool.slots[i].body
        ri = ram.resident[key]
        require(ram.fits(ram.slots[ri], old, self.trace.bodies), "RAM exchange slot cannot hold evicted body")
        self.movement(pool.tier, ram.tier, self.trace.bodies[old].size, "exchange", old)
        self.pending_exchanges[pool.name, i] = ram, ri, old
        self.staged[ram.tier, old] += 1

    def commit_exchange(self, pool, i):
        if (exchange := self.pending_exchanges.pop((pool.name, i), None)) is not None:
            ram, ri, old = exchange
            self.finish_exchange(ram, ri, old)
            self.staged[ram.tier, old] -= 1

    def finish_exchange(self, ram, i, key):
        old = ram.slots[i].body
        ram.set_body(i, key, self.trace.bodies)
        self.decision("evict", pool=ram.name, slot=i, body=old)
        self.decision("admit", pool=ram.name, slot=i, body=key)

    def ready(self, pool, i):
        require(i < len(pool.slots), f"unknown ready slot {pool.name}/{i}")
        slot = pool.slots[i]
        if self.counterfactual and slot.pending is None:
            return
        key = slot.pending
        require(key is not None, f"no pending copy for {pool.name}/{i}")
        self.commit_exchange(pool, i)
        pool.inflight.remove(key)
        slot.pending = None
        pool.set_body(i, key, self.trace.bodies)
        self.decision("admit", pool=pool.name, slot=i, body=key)

    def slot_ref(self, event):
        pool = self.pools[event["pool"]]
        index = integer(event["slot"], "slot index")
        require(index < len(pool.slots), f"unknown slot {pool.name}/{index}")
        return pool, index

    def capacity(self, event):
        pool = self.pools[event["pool"]]
        active = event["active"]
        require(type(active) is bool, "capacity active flag must be a boolean")
        for i in event["slots"]:
            _, i = self.slot_ref({"pool": pool.name, "slot": i})
            if (pool.name, i) in self.excluded:
                continue
            slot = pool.slots[i]
            require(not slot.pinned and not slot.pending, f"capacity change on pinned or pending slot {pool.name}/{i}")
            if slot.active == active:
                continue
            if not active and slot.body:
                self.decision("evict", pool=pool.name, slot=i, body=slot.body)
                pool.set_body(i, None, self.trace.bodies)
            slot.active = active
            self.decision("regrow" if active else "loan", pool=pool.name, slot=i)
        if isinstance(self.policy, Alternative) and self.name == "dynamic":
            self.policy.trim_dynamic(pool.tier)
        if self.name == "engine" and self.trace.engine == "hy4" and pool is self.policy.hy_pool:
            self.policy.refresh_hy_slots()

    def observed_movement(self, event):
        self.movement(event["source"], event["destination"], event["bytes"], event["reason"],
                      self.trace.key(event.get("body")), recorded=True)
        if event.get("late", False):
            self.summary["late_bytes"] += event["bytes"]
        if event.get("unused", False):
            self.summary["unused_bytes"] += event["bytes"]
        # Exogenous refills/evictions are inputs, such as a cold wave determined by the executor.
        if self.name == "engine" and ("install" in event or "pending" in event):
            pool, i = self.slot_ref(event)
            if (pool.name, i) in self.excluded:
                return
            slot = pool.slots[i]
            require(not slot.pinned and slot.pending is None, "refill requires a mutable available slot")
            key = self.trace.key(event.get("install"))
            pending = self.trace.key(event.get("pending"))
            require(not (key and pending), "a movement cannot install both a pending and a ready body")
            if slot.body is not None:
                self.decision("evict", pool=pool.name, slot=i, body=slot.body)
            pool.set_body(i, key, self.trace.bodies)
            if key is not None:
                self.decision("admit", pool=pool.name, slot=i, body=key)
            if pending is not None:
                require(pool.fits(slot, pending, self.trace.bodies) and pending not in pool.inflight
                        and pending not in pool.resident, "ineligible pending refill")
                slot.pending = pending
                pool.inflight.add(pending)
                self.decision("submit", pool=pool.name, slot=i, body=pending)
            if pool.role == "cold" and (key or pending):
                self.cold.touch(pool, i)

    def observe(self, event, route):
        suffix = f'{event["layer"]}/{event.get("visit", 0)}'
        for counts, phases in route_groups(event, route):
            for key, count in counts.items():
                size = self.trace.bodies[key].size
                hit_tiers = {tier for tier, pools in self.by_tier.items()
                             if any(key in pool.resident for pool in pools) or self.staged[tier, key]}
                if self.name == "dynamic":
                    hit_tiers.update(tier for tier, members in self.policy.dynamic.items() if key in members)
                if hit_tiers:
                    hit_tiers.add("combined")
                if "all RAM" in self.report_tiers and any(tier in hit_tiers for tier in self.ram_tiers):
                    hit_tiers.add("all RAM")
                for tier in self.report_tiers:
                    tallies = [(self.tallies[tier], count)]
                    for phase, phase_counts in phases.items():
                        if key in phase_counts:
                            tallies.append((self.slices[f"{phase}/{suffix}"][tier], phase_counts[key]))
                    for tally, assignments in tallies:
                        tally["assignments"] += assignments
                        tally["assignment_bytes"] += assignments * size
                        tally["distinct_invocations"] += 1
                        tally["distinct_bytes"] += size
                        if tier in hit_tiers:
                            tally["hits"] += assignments
                            tally["hit_assignment_bytes"] += assignments * size
                            tally["distinct_hits"] += 1
                            tally["hit_distinct_bytes"] += size
            self.summary["dispatches"] += 1
        self.summary["assignments"] += route.counts.total()

    def check(self, expected, actual, label):
        """Compare an exact expected decision list or a subset of named counters."""
        if isinstance(expected, dict) and isinstance(actual, dict):
            for key, value in expected.items():
                self.check(value, actual.get(key, 0), f"{label}.{key}")
        elif isinstance(expected, list) and isinstance(actual, list):
            require(len(expected) == len(actual), f"{label}: expected {expected!r}, predicted {actual!r}")
            for i, (left, right) in enumerate(zip(expected, actual)):
                if isinstance(left, dict) and isinstance(right, dict):
                    require(left.keys() == right.keys(), f"{label}[{i}]: expected {left!r}, predicted {right!r}")
                self.check(left, right, f"{label}[{i}]")
        elif type(expected) is int and type(actual) is int and label.rsplit(".", 1)[-1].endswith("bytes"):
            require(abs(expected - actual) <= self.byte_tolerance,
                    f"{label}: expected {expected}, predicted {actual} (tolerance {self.byte_tolerance} bytes)")
            self.summary["max_checked_byte_error"] = max(self.summary["max_checked_byte_error"], abs(expected - actual))
        else:
            require(expected == actual, f"{label}: expected {expected!r}, predicted {actual!r}")

    def check_ornith_lane(self, event, key, lane, pools):
        on_primary = any(key in pool.resident for pool in pools["primary"])
        path = event["q36_path"]
        if path == "hybrid":
            on_peer = event["q36_peer_planned"] and any(key in pool.resident for pool in pools["peer"])
            expected = 1 if on_peer and (not on_primary or event["q36_peer_compare"]) else 0 if on_primary else 4
            matches = lane == expected
        elif path == "streamed" and lane == 3:
            # RAM streaming may also copy an expert that has a primary slot.
            matches = any(key in pool.resident for pool in pools["backing"])
        else:
            matches = lane == 0 and on_primary
        require(matches, f"Ornith replay placement disagrees with execution lane for routed body {key}")

    def run(self):
        events = self.trace.events
        native_main = self.trace.observed and self.trace.engine in ("strata", "hy4")
        ink = self.trace.observed and self.trace.engine in ("inkling", "tess")
        layer_stages, stage_devices = {}, {}
        ornith = self.trace.observed and self.trace.engine == "ornith"
        ornith_pools = defaultdict(lambda: defaultdict(list))
        if ornith:
            for pool in self.pools.values():
                ornith_pools[pool.spec["layer"]][pool.role].append(pool)
        if native_main:
            # Main Strata drains whole forward packets. The placement observation
            # clock preserves the order of per-stage routes and published copies.
            def placement_time(entry):
                event = entry[1]
                if event["type"] == "ready":
                    return event.get("ready_ns", event["timestamp_ns"])
                return event.get("observed_ns", event["timestamp_ns"])
            events = sorted(events, key=placement_time)
        for sequence, (line, event) in enumerate(events):
            self.current = []
            kind = event["type"]
            try:
                if kind == "route":
                    route = event["_route"]
                    self.observe(event, route)
                    if self.name == "engine" and not self.trace.observed:
                        self.policy.route(event, route)
                    if self.name == "engine" and "row_info" in event:
                        cards = [pool for pool in self.pools.values() if self.trace.tiers[pool.tier] == "card"]
                        # Inkling names its pools by logical stage, even when the GPUs
                        # are reversed. Older v1 captures can lack both routing fields.
                        ink_stage = ink and ("stage" in event or "device" in event)
                        if ink_stage:
                            stage = integer(event.get("stage"), "Inkling stage")
                            device = integer(event.get("device"), "Inkling device")
                            require(layer_stages.setdefault(event["layer"], stage) == stage,
                                    "Inkling layer changed stage between visits")
                            require(stage_devices.setdefault(stage, device) == device,
                                    "Inkling stage changed device between visits")
                            require(self.trace.tiers.get(f"gpu{stage}") == "card", "unknown Inkling stage")
                        for row, info in zip(route.rows, event["row_info"]):
                            for key, lane in zip(row, info["lanes"]):
                                self.execution[EXECUTION[lane]] += 1
                                if self.trace.observed:
                                    if native_main:
                                        local = f"gpu{event['device']}"
                                        on_local = any(pool.tier == local and key in pool.resident for pool in cards)
                                        if lane == 1:
                                            require(any(pool.tier != local and key in pool.resident for pool in cards),
                                                    f"peer lane has no resident body {key}")
                                        else:
                                            require(on_local == (lane == 0),
                                                    f"local card residency disagrees with execution lane for routed body {key}")
                                    elif ornith:
                                        self.check_ornith_lane(event, key, lane, ornith_pools[event["layer"]])
                                    else:
                                        resident = any(key in pool.resident for pool in cards)
                                        require(resident == (lane < 2), f"card snapshot disagrees with routed body {key}")
                                        if ink_stage and resident:
                                            local = f"gpu{stage}"
                                            require(any((p.tier == local) == (lane == 0) and key in p.resident
                                                        for p in cards), f"wrong Inkling stage for routed body {key}")
                                    self.summary["checked_card_assignments"] += 1
                elif kind == "capacity":
                    self.capacity(event)
                elif kind == "ready":
                    ready = [self.slot_ref(ref) for ref in event.get("slots", [event])]
                    if self.name != "engine":
                        ready = [(p, i) for p, i in ready if p.slots[i].pending]
                    for pool, index in ready:
                        self.commit_exchange(pool, index)
                    for pool, index in ready:
                        self.ready(pool, index)
                elif kind == "movement" and (self.name == "engine" or event.get("shared", False)):
                    self.observed_movement(event)
                elif kind == "cold_job" and (self.name == "engine" or event.get("shared", False)):
                    self.cold.event(event)
                elif kind == "dispatch" and self.name == "engine":
                    executor, source = event["executor"], event["source"]
                    require(isinstance(executor, str) and executor and isinstance(source, str) and source,
                            "dispatch requires executor and source")
                    self.execution[executor, source] += integer(event["assignments"], "dispatch assignments", 1)
                elif kind == "commit":
                    for field in ("committed_rows", "rejected_rows"):
                        if field in event:
                            self.summary[field] += integer(event[field], field)
                    if "accepted_path" in event:
                        self.summary["discarded_rows"] += len(event["accepted_path"]) - event["committed_rows"]
                    if self.name == "engine":
                        self.policy.commit(event)
                elif kind in ("round", "step") and self.name == "engine" and not self.trace.observed:
                    self.policy.control(event)
                if self.name != "engine":
                    self.policy.event(sequence, event)
                if self.verify and "expect" in event:
                    self.check(event["expect"], self.current, "decisions")
                    self.summary["checked_events"] += 1
                if self.capture is not None and self.current:
                    self.capture.append(dict(line=line, decisions=self.current))
            except (KeyError, IndexError, TypeError, ValueError) as error:
                raise ValueError(f"line {line} ({kind}): {error}") from error
        if self.name == "engine":
            require(not self.policy.deferred, "trace ended before deferred Ornith routes were committed or rejected")
        self.summary["pending_copies_at_end"] = sum(len(pool.inflight) for pool in self.pools.values())
        if self.verify and "expect" in self.trace.trailer:
            self.check(self.trace.trailer["expect"], self.summary, "totals")
            self.summary["checked_trailer"] = 1
        return self.result()

    def result(self):
        def coverage(tally):
            tally = dict(tally)
            for name in ("hits", "hit_assignment_bytes", "distinct_hits", "hit_distinct_bytes"):
                tally.setdefault(name, 0)
            tally["coverage"] = tally["hits"] / max(1, tally.get("assignments", 0))
            return tally

        occupied = {}
        for tier, pools in self.by_tier.items():
            keys = [key for pool in pools for key in pool.resident]
            if self.name == "dynamic":
                keys.extend(self.policy.dynamic[tier])
            occupied[tier] = keys
        occupied["combined"] = [key for keys in occupied.values() for key in keys]
        if "all RAM" in self.report_tiers:
            occupied["all RAM"] = [key for tier in self.ram_tiers for key in occupied[tier]]
        end_bytes = self.capacities()
        allocated = Counter()
        for tier, pools in self.by_tier.items():
            allocated[tier] = sum(slot.size for p in pools for slot in p.slots if slot.body is not None)
            if self.name == "dynamic":
                allocated[tier] += sum(self.trace.bodies[key].allocation for key in self.policy.dynamic[tier])
        allocated["combined"] = sum(allocated.values())
        if "all RAM" in self.report_tiers:
            allocated["all RAM"] = sum(allocated[tier] for tier in self.ram_tiers)
        tiers = {}
        for tier in self.report_tiers:
            keys = occupied[tier]
            body_bytes = sum(self.trace.bodies[key].size for key in keys)
            unique_bytes = sum(self.trace.bodies[key].size for key in set(keys))
            leaf = coverage(self.tallies[tier])
            tiers[tier] = dict(leaf, initial_capacity_bytes=self.start_bytes[tier],
                               final_capacity_bytes=end_bytes[tier], resident_bytes=body_bytes,
                               resident_padding_bytes=allocated[tier] - body_bytes,
                               duplicated_bytes=body_bytes - unique_bytes)
        return dict(
            policy=self.name, tiers=tiers, totals=dict(self.summary),
            movement=[dict(source=s, destination=d, reason=r, bytes=n)
                      for (s, d, r), n in sorted(self.by_path.items())],
            **({"placement_by_tier": {tier: dict(counts) for tier, counts in self.placement_by_tier.items()}}
               if self.trace.observed else {}),
            observed_dispatch=[dict(executor=e, source=s, assignments=n)
                               for (e, s), n in sorted(self.execution.items())],
            by_phase_layer_visit={name: {tier: coverage(tally) for tier, tally in result.items()}
                                  for name, result in sorted(self.slices.items())},
            **({"optimal_card_hits": self.policy.exact_hits, "optimized_tier": self.policy.exact_pool.tier}
               if self.name == "future-exact" else {}),
            **({"decisions": self.capture} if self.capture is not None else {}),
        )


class Alternative:
    def __init__(self, replay, decay):
        self.r, self.trace, self.name = replay, replay.trace, replay.name
        self.freq, self.last = Counter(), {}
        self.visits = defaultdict(Counter)
        self.prompt = defaultdict(Counter)
        self.future = defaultdict(deque)
        self.dynamic = defaultdict(set)
        self.decay = decay
        self.mutable = [p for p in replay.pools.values() if p.role in ("primary", "adaptive", "peer")]
        self.ordinal = 0
        if self.name == "future-exact":
            self.exact_pool, self.exact_plan, self.exact_hits = exact_schedule(self.trace, replay.pools)
        if self.name == "dynamic":
            for pool in self.mutable:
                for i, slot in enumerate(pool.slots):
                    if slot.body is not None and not slot.pinned:
                        self.dynamic[pool.tier].add(slot.body)
                        pool.set_body(i, None, self.trace.bodies)
        if self.name in ("fixed", "learned"):
            ranking = self.trace.rankings[self.name]
            self.load_ranking(ranking)
        if self.name == "future-heuristic":
            for sequence, (_, event) in enumerate(self.trace.events):
                if event["type"] == "route":
                    for key in event["_route"].counts:
                        self.future[key].append(sequence)

    def load_ranking(self, ranking):
        # Greedily fill restricted slots in rank order, preserving fixed residents.
        for pool in self.mutable:
            assigned = set(pool.resident)
            empty = [i for i, slot in enumerate(pool.slots) if slot.active and not slot.pinned and not slot.pending]
            for i in empty:
                if pool.slots[i].body is not None:
                    assigned.remove(pool.slots[i].body)
                    pool.set_body(i, None, self.trace.bodies)
            assigned.update(self.r.tier_members(pool.tier))
            for key in ranking:
                if key in assigned or key in pool.inflight:
                    continue
                for i in empty:
                    if pool.fits(pool.slots[i], key, self.trace.bodies):
                        pool.set_body(i, key, self.trace.bodies)
                        assigned.add(key)
                        empty.remove(i)
                        break
                if not empty:
                    break

    def event(self, sequence, event):
        if self.name == "future-exact":
            if sequence in self.exact_plan:
                self.apply_exact(self.exact_plan[sequence])
            return
        if self.name in ("initial", "fixed", "learned"):
            return
        if event["type"] == "route":
            counts = event["_route"].counts
            self.freq.update(counts)
            if self.name == "lru":
                for row in event["_route"].rows:
                    for key in row:
                        self.ordinal += 1
                        self.last[key] = self.ordinal
            if self.name == "schedule":
                self.visits[event["layer"], event.get("visit", 0)].update(counts)
            if self.name == "future-heuristic":
                for key in counts:
                    self.future[key].popleft()
            if self.name == "prompt" and event["phase"] == "prompt":
                self.prompt[event.get("request", "")].update(counts)
        compare = comparison(event)
        if compare is False:
            return
        require(isinstance(compare, dict), "compare must be an object or false")
        if self.name == "prompt" and not compare.get("prompt_ready", False):
            return
        if self.name == "schedule" and not compare.get("schedule"):
            return
        limit, budget = comparison_limits(self.trace, compare)
        if self.name == "dynamic":
            self.dynamic_round(limit, budget)
        else:
            self.slot_round(event, compare, limit, budget)
        if self.name == "decayed-frequency":
            for key in self.freq:
                self.freq[key] *= self.decay

    def apply_exact(self, target):
        pool = self.exact_pool
        for i, slot in enumerate(pool.slots):
            if slot.body is not None and slot.body not in target:
                self.r.decision("evict", pool=pool.name, slot=i, body=slot.body)
                pool.set_body(i, None, self.trace.bodies)
        incoming = iter(sorted(target - pool.resident.keys()))
        for i, slot in enumerate(pool.slots):
            if slot.active and slot.body is None:
                if (key := next(incoming, None)) is None:
                    break
                self.r.admit(pool, i, key)

    def scores(self, event, compare, tier):
        if self.name == "lru":
            return {key: last + 1 for key, last in self.last.items()}
        if self.name == "prompt":
            return self.prompt.get(event.get("request", ""), Counter())
        if self.name == "schedule":
            scores = Counter()
            for distance, visit in enumerate(compare["schedule"], 1):
                for key, count in self.visits[tuple(visit)].items():
                    scores[key] += count / distance
            return scores
        if self.name == "future-heuristic":
            return {key: 1 / (positions[0] + 1) for key, positions in self.future.items() if positions}
        if self.name == "time-per-byte":
            return {key: count * self.trace.bodies[key].saved_ns.get(tier, 0) / self.trace.bodies[key].allocation
                    for key, count in self.freq.items()}
        return self.freq

    def slot_round(self, event, compare, limit, budget):
        for pool in self.mutable:
            scores = self.scores(event, compare, pool.tier)
            resident = self.r.tier_members(pool.tier)
            candidates = sorted((key for key, score in scores.items()
                                 if score > 0 and key not in resident and key not in pool.inflight),
                                key=lambda key: (-scores[key], key))
            victims = dict(sorted(((i, scores.get(slot.body, 0)) for i, slot in enumerate(pool.slots)
                                   if slot.active and not slot.pinned and not slot.pending), key=lambda x: x[1]))
            for key in candidates:
                if not limit or not victims:
                    break
                size = self.trace.bodies[key].size
                if size > budget:
                    continue
                for i, score in victims.items():
                    slot = pool.slots[i]
                    if score >= scores[key]:
                        break
                    if pool.fits(slot, key, self.trace.bodies):
                        self.r.admit(pool, i, key)
                        del victims[i]
                        budget -= size
                        limit -= 1
                        break

    def dynamic_bytes(self, tier):
        return sum(slot.size for pool in self.mutable if pool.tier == tier for slot in pool.slots
                   if slot.active and not slot.pinned and not slot.pending)

    def trim_dynamic(self, tier):
        members = self.dynamic[tier]
        used = sum(self.trace.bodies[key].allocation for key in members)
        available = self.dynamic_bytes(tier)
        for key in sorted(members, key=lambda key: (self.freq[key] / self.trace.bodies[key].allocation, key)):
            if used <= available:
                break
            members.remove(key)
            used -= self.trace.bodies[key].allocation
            self.r.decision("evict", pool=tier, body=key)

    def dynamic_round(self, limit, budget):
        if not limit or not budget:
            return
        bodies = self.trace.bodies
        score = {key: count / bodies[key].allocation for key, count in self.freq.items()}
        candidates = sorted(score, key=lambda key: (-score[key], key))
        for tier in self.r.by_tier:
            available = self.dynamic_bytes(tier)
            if not available:
                continue
            members = self.dynamic[tier]
            fixed = self.r.tier_members(tier)
            pools = [p for p in self.mutable if p.tier == tier]
            victims = sorted(members, key=lambda key: (score.get(key, 0), key))
            prefix_bytes = list(accumulate((bodies[key].allocation for key in victims), initial=0))
            used = prefix_bytes[-1]
            first = 0
            # A body admitted this round scores at least as high as every later candidate.
            for key in candidates:
                if not limit:
                    return
                body = bodies[key]
                if (key in members or key in fixed or body.size > budget or body.allocation > available
                        or not any(p.accepts(key, self.trace.bodies) for p in pools)):
                    continue
                need = body.allocation - (available - used)
                if need > 0:
                    end = bisect_left(prefix_bytes, prefix_bytes[first] + need, lo=first + 1)
                    if end == len(prefix_bytes) or score.get(victims[end - 1], 0) >= score[key]:
                        continue
                    for old in victims[first:end]:
                        members.remove(old)
                        self.r.decision("evict", pool=tier, body=old)
                    used -= prefix_bytes[end] - prefix_bytes[first]
                    first = end
                members.add(key)
                used += body.allocation
                budget -= body.size
                limit -= 1
                self.r.movement(self.r.source(key), tier, body.size, "admit", key)
                self.r.decision("admit", pool=tier, body=key)
