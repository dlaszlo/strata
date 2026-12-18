"""Engine decision rules for the offline cache replay. All copies are simulated."""

from collections import Counter, OrderedDict, defaultdict
from heapq import nsmallest
import math
import struct

from cache_replay_trace import integer, number, require


ENGINES = ("strata", "strata-fill", "inkling", "tess", "hy4", "ornith", "comet")


def f32(value):
    return struct.unpack("<f", struct.pack("<f", value))[0]


def score_map(trace, entries, convert=float):
    result = Counter()
    for key, value in entries:
        body = trace.key(key)
        require(body is not None and body not in result, "invalid or repeated body in an initial score ledger")
        result[body] = convert(number(value, "initial score"))
    return result


def free_slots(pool):
    return [i for i, slot in enumerate(pool.slots) if slot.active and not slot.pinned and slot.pending is None]


def count_picks(ledger, counts, round_score=float):
    for key, count in counts.items():
        value = ledger[key]
        for _ in range(count):
            value = round_score(value + 1.0)
        ledger[key] = value


class EnginePolicy:
    def __init__(self, replay):
        self.r = replay
        self.trace = replay.trace
        self.cfg = self.trace.settings
        self.engine = self.trace.engine
        ink = self.engine in ("inkling", "tess")
        convert = f32 if ink or self.engine == "strata" else float
        self.scores = score_map(self.trace, self.cfg.get("scores", []), convert)
        if self.engine == "hy4" and "hy4_ranks" in self.cfg:
            require("scores" not in self.cfg, "supply Hy4 ranks or effective scores")
            for key, rank in self.cfg["hy4_ranks"]:
                self.scores[self.trace.key(key)] = 2 / (1 + .12 * integer(rank, "Hy4 expert rank"))
        self.ink_device = score_map(self.trace, self.cfg.get("ink_device", []), f32)
        self.ink_previous = score_map(self.trace, self.cfg.get("ink_previous_snapshot", []), f32)
        self.ink_batch = score_map(self.trace, self.cfg.get("ink_batch", []), f32)
        self.ink_snapshot = (score_map(self.trace, self.cfg["ink_snapshot"], f32)
                             if "ink_snapshot" in self.cfg else None)
        self.ink_age = integer(self.cfg.get("ink_snapshot_age", 0), "ink snapshot age")
        self.ink_rows = integer(self.cfg.get("ink_rows_since", 0), "ink rows since snapshot")
        self.ink_promo_step = integer(self.cfg.get("ink_promo_step", 0), "Inkling promotion step")
        self.hy_steps = integer(self.cfg.get("hy4_steps", 0), "Hy4 steps")
        self.hy_scale = number(self.cfg.get("hy4_inverse_scale", 1), "Hy4 inverse scale", 1)
        self.hy_cursor = integer(self.cfg.get("hy4_cursor", 0), "Hy4 scan cursor")
        if self.engine == "hy4":
            pools = self.pools("adaptive")
            require(len(pools) <= 1, "Hy4 expects one adaptive VRAM pool")
            self.hy_pool = pools[0] if pools else None
            self.hy_card_residents = ([p.resident for p in replay.by_tier[self.hy_pool.tier]]
                                      if self.hy_pool else [])
            self.refresh_hy_slots()
        self.comet_groups = {p.name: CometGroup(replay, p) for p in replay.pools.values()
                             if self.engine == "comet" and p.role == "adaptive"}
        self.deferred = {}
        self.body_layers = defaultdict(list)
        for key in self.trace.bodies:
            self.body_layers[key[0]].append(key)

    def pools(self, role):
        return [p for p in self.r.pools.values() if p.role == role]

    def decay(self, factor, single=False):
        for key in self.scores:
            value = self.scores[key] * factor
            self.scores[key] = f32(value) if single else value

    def route(self, event, route):
        ledger = event.get("ledger")
        if ledger == "ignore":
            return
        if self.engine == "strata":
            count_picks(self.scores, route.counts, f32)
        elif self.engine == "strata-fill":
            for pool in self.pools("primary"):
                available = [i for i in free_slots(pool) if pool.slots[i].body is None]
                for key in route.counts:
                    if key in pool.resident or key in pool.inflight:
                        continue
                    for i in available:
                        if pool.fits(pool.slots[i], key, self.trace.bodies):
                            self.r.admit(pool, i, key)
                            available.remove(i)
                            break
        elif self.engine in ("inkling", "tess"):
            require(ledger in (None, "device", "batch"), f"invalid Inkling ledger {ledger!r}")
            counts = self.ink_batch if ledger == "batch" else self.ink_device
            count_picks(counts, route.counts, f32)
        elif self.engine == "hy4":
            self.hy_route(event, route)
        elif self.engine == "ornith":
            if ledger == "commit":
                dispatch = event["dispatch"]
                require(dispatch not in self.deferred, f"duplicate pending dispatch {dispatch!r}")
                self.deferred[dispatch] = route
            else:
                count_picks(self.scores, route.counts)
        elif self.engine == "comet" and event.get("cache_lookup", True):
            layer = event["layer"]
            groups = [g for g in self.comet_groups.values() if g.pool.layers is None or layer in g.pool.layers]
            require(len(groups) == 1, f"Comet lookup for layer {layer} needs exactly one matching group")
            groups[0].lookup(event, route)

    def commit(self, event):
        if self.engine != "ornith":
            return
        for dispatch, kept in event.get("kept", []):
            route = self.deferred.pop(dispatch)
            require(len(kept) == len(set(kept)), "repeated committed row")
            for i in kept:
                i = integer(i, "committed row")
                require(i < len(route.rows), f"invalid committed row for dispatch {dispatch!r}")
                for key in route.rows[i]:
                    self.scores[key] += 1.0

    def control(self, event):
        if event["type"] == "step":
            if self.engine in ("inkling", "tess"):
                self.ink_step(event)
            elif self.engine == "hy4":
                self.hy_step(event)
        elif event["type"] == "round":
            if self.engine == "strata":
                self.strata_round(event)
            elif self.engine in ("inkling", "tess") and not self.cfg.get("ink_legacy", False):
                self.ink_round()
            elif self.engine == "hy4":
                self.hy_prompt()
            elif self.engine == "ornith":
                mode = event.get("mode", "both")
                require(mode in ("both", "primary", "peer"), "invalid Ornith round mode")
                if mode != "peer":
                    self.ornith_primary(event)
                if mode != "primary":
                    self.ornith_peer(event)

    def strata_round(self, event):
        pools = self.pools("primary")
        if event.get("mode") == "observed":
            # The recorder supplies the actual asynchronous movements separately.
            if event.get("snapshot_taken", False):
                self.decay(f32(self.cfg.get("decay", 0.7)), single=True)
            return
        if any(p.inflight for p in pools) and not event.get("snapshot_taken", False):
            return
        # The request thread decays live counters after taking the ranking snapshot.
        scores = self.scores.copy()
        self.decay(f32(self.cfg.get("decay", 0.7)), single=True)
        if any(p.inflight for p in pools):
            return
        cap = integer(event.get("max_swaps", self.cfg.get("swaps", 96)), "Strata swaps")
        for pool in self.pools("peer"):
            if pool.spec.get("remote_opt", False):
                self.strata_peer(pool, scores, cap, event, remote=True)
        blocked = {self.trace.key(key) for key in event.get("blocked", [])}
        other_cards = {key for p in self.r.pools.values() if p.role != "primary"
                       and self.trace.tiers[p.tier] == "card" for key in p.resident}
        resident = {key for p in pools for key in p.resident}
        margin = f32(self.cfg.get("margin", 1.5))
        candidates = self.strata_candidates(scores, blocked | other_cards | resident,
                                            f32(self.cfg.get("usage_floor", 2)))
        swaps = []
        for pool in pools:
            swaps.extend(self.strata_pairs(pool, scores, candidates, margin))
        exchange_cap = integer(self.cfg.get("exchange_slots", 0), "exchange slots")
        selected = sorted(swaps, key=lambda row: (-row[0], row[1][0], row[1]))[:cap]
        if event.get("layer_order", False):
            selected.sort(key=lambda row: row[1][0])
        staged = []
        admitted = set()
        for _, key, pool, i in selected:
            if key in admitted or key in pool.resident or key in pool.inflight:
                continue
            victim = pool.slots[i].body
            ram_pool = self.cfg.get("exchange_pool")
            ram = self.r.pools[ram_pool] if ram_pool else self.r.backing(key)
            has_victim = victim in ram.resident if ram_pool else self.r.backing(victim) is not None
            exchange = self.cfg.get("ram_exchange", False) and ram and key in ram.resident and not has_victim
            if exchange:
                if not exchange_cap:
                    continue
                exchange_cap -= 1
                self.r.stage_exchange(pool, i, key, ram)
            staged.append((key, pool, i))
            admitted.add(key)
        defer = event.get("defer", True)
        for key, pool, i in staged:
            self.r.admit(pool, i, key, defer=defer)
        if not defer:
            for _, pool, i in staged:
                self.r.commit_exchange(pool, i)
        for pool in self.pools("peer"):
            if not pool.spec.get("remote_opt", False):
                peer_cap = integer(pool.spec.get("swaps", cap), "Strata peer swaps")
                self.strata_peer(pool, scores, peer_cap, event, remote=False)

    @staticmethod
    def strata_candidates(scores, excluded, floor):
        return sorted((key for key, score in scores.items() if score >= floor and key not in excluded),
                      key=lambda key: (-scores[key], key))

    def strata_pairs(self, pool, scores, candidates, margin, primary_cold=None):
        by_layer = defaultdict(list)
        for i in free_slots(pool):
            if (key := pool.slots[i].body) is not None:
                by_layer[key[0]].append((scores[key], key, i))
        for layer in by_layer:
            by_layer[layer] = {i: score for score, _, i in sorted(by_layer[layer])
                               if primary_cold is None or score <= primary_cold.get(layer, math.inf)}
        for key in candidates:
            remaining = by_layer.get(key[0], {})
            for i, score in remaining.items():
                if scores[key] < f32(score + margin):
                    break
                if pool.fits(pool.slots[i], key, self.trace.bodies):
                    yield f32(scores[key] - score), key, pool, i
                    del remaining[i]
                    break

    def strata_peer(self, pool, scores, cap, event, *, remote):
        if pool.inflight or not cap:
            return
        resident = {key for p in self.r.pools.values() if self.trace.tiers[p.tier] == "card"
                    for key in p.resident.keys() | p.inflight}
        cold = None
        if remote:
            cold = {}
            for p in self.pools("primary"):
                for key in p.resident:
                    cold[key[0]] = min(cold.get(key[0], math.inf), scores[key])
        candidates = self.strata_candidates(scores, resident, 2)
        swaps = sorted(self.strata_pairs(pool, scores, candidates, 1.5, cold),
                       key=lambda row: (-row[0], row[1]))[:cap]
        if event.get("layer_order", False) and not remote:
            swaps.sort(key=lambda row: row[1][0])
        for _, key, _, i in swaps:
            self.r.admit(pool, i, key, defer=not remote and event.get("defer", True))

    def ink_step(self, event):
        if self.cfg.get("ink_legacy", False):
            self.ink_legacy_step(event)
            return
        self.ink_rows += integer(event["rows"], "Inkling step rows", 1)
        if self.ink_snapshot is not None:
            self.ink_age += 1
            if self.ink_age >= 2:
                self.ink_round()
        every = integer(self.cfg.get("round_rows", 4), "Inkling round rows", 1)
        if self.ink_snapshot is None and self.ink_rows >= every:
            self.ink_snapshot = self.ink_device.copy()
            self.ink_age = self.ink_rows = 0

    def ink_legacy_step(self, event):
        if integer(event["rows"], "Inkling step rows", 1) != 1 or not self.pools("adaptive"):
            return
        self.ink_promo_step += 1
        warm = self.ink_promo_step <= 32
        if self.ink_promo_step % (4 if warm else 16):
            return
        wants = [self.trace.key(key) for key in event["wants"][:64]]
        cold = {self.trace.key(key) for key in event.get("cold", [])}
        for pool in self.pools("adaptive"):
            victims = sorted(free_slots(pool), key=lambda i: self.ink_device[pool.slots[i].body]
                             if pool.slots[i].body else -1)
            limit = 16 if warm else 4
            for key in sorted(wants, key=lambda key: -self.ink_device[key]):
                if not limit or not victims:
                    break
                if key in pool.resident:
                    continue
                i = victims[0]
                old = pool.slots[i].body
                if old is not None and self.ink_device[old] >= self.ink_device[key]:
                    break
                if self.r.backing(key) is None and key not in cold:
                    continue
                if not pool.fits(pool.slots[i], key, self.trace.bodies):
                    continue
                self.r.admit(pool, i, key, source="scratch" if key in cold else None)
                victims.pop(0)
                # Slots are rescanned in index order for each candidate, including newly installed entries.
                victims.append(i)
                victims.sort(key=lambda j: (self.ink_device[pool.slots[j].body]
                             if pool.slots[j].body else -1, j))
                limit -= 1
        for key in self.ink_device:
            self.ink_device[key] = f32(self.ink_device[key] * f32(.97 if wants else .94))

    def ink_round(self):
        if self.ink_snapshot is None:
            counts = self.ink_device.copy()
        else:
            counts, self.ink_snapshot = self.ink_snapshot, None
        for key in counts.keys() | self.ink_batch.keys():
            increment = f32(f32(counts[key] - self.ink_previous[key]) + self.ink_batch[key])
            if increment > 0:
                self.scores[key] = f32(self.scores[key] + increment)
        self.ink_previous = counts
        self.ink_batch.clear()
        adaptive = self.pools("adaptive")
        total = sum(len(p.slots) for p in adaptive)
        floor = f32(self.cfg.get("usage_floor", 1))
        margin = f32(self.cfg.get("margin", 1))
        for pool in adaptive:
            if not pool.slots:
                continue
            slot = pool.slots[0]
            population = [key for key, body in self.trace.bodies.items()
                          if body.ink_slot_bytes == slot.size and pool.accepts(key, self.trace.bodies)
                          and (slot.layout is None or body.layout == slot.layout)]
            if not population:
                continue
            cap = integer(pool.spec.get("swaps", max(1, int(16 * len(pool.slots) / max(1, total) + .5))),
                          "Inkling class swaps")
            share = len(pool.resident) / len(population)
            cap = min(cap, 16) if share < .125 else min(cap, 32) if share < .25 else cap
            fixed = {key for p in self.r.pools.values() if p.tier == pool.tier for key in p.resident}
            candidates = sorted((key for key in population if key not in fixed and self.scores[key] >= floor),
                                key=lambda key: (-self.scores[key], key))
            victims = sorted(free_slots(pool), key=lambda i: self.scores[pool.slots[i].body]
                             if pool.slots[i].body is not None else -1)
            for key, i in list(zip(candidates, victims))[:cap]:
                old = pool.slots[i].body
                if old is not None and self.scores[key] <= f32(self.scores[old] + margin):
                    break
                self.r.admit(pool, i, key)
        self.decay(f32(self.cfg.get("decay", .95)), single=True)

    def refresh_hy_slots(self):
        self.hy_active = [i for i, slot in enumerate(self.hy_pool.slots) if slot.active] if self.hy_pool else []

    def hy_step(self, event):
        if not self.hy_active or self.cfg.get("frozen", False):
            return
        self.hy_steps += 1
        decay = self.cfg.get("decay", .985 if self.cfg["small_cache"] else .965)
        self.hy_scale /= decay ** min(4, integer(event["rows"], "Hy4 step rows", 1))
        if self.hy_scale > 1e12:
            self.decay(1 / self.hy_scale)
            self.hy_scale = 1

    def hy_route(self, event, route):
        frozen = self.cfg.get("frozen", False)
        if event["phase"] == "prompt":
            if event.get("ledger") == "prompt-unconditional" or (len(self.hy_active) > 1 and not frozen):
                for row in route.rows:
                    for key in row:
                        self.scores[key] += self.hy_scale
            return
        if not self.hy_active or frozen:
            return
        pool = self.hy_pool
        small = self.cfg["small_cache"]
        ring = integer(self.cfg.get("promotion_ring", 32), "Hy4 promotion ring", 1)
        warm = self.hy_steps < 32
        swaps = integer(self.cfg.get("swaps", 2 if small else 8), "Hy4 max swaps")
        max_c = min(ring, max(swaps, 32) if warm else swaps)
        candidates = [None] * max_c
        values = [0.] * max_c
        for row_index, row in enumerate(route.rows):
            for pick, key in enumerate(row):
                weight = 1. if route.weights is None else .5 + 4 * max(0., f32(route.weights[row_index][pick]))
                self.scores[key] += weight * self.hy_scale
                if (not max_c or any(key in ready for ready in self.hy_card_residents) or key in pool.inflight
                        or self.r.backing(key, include_cold=False) is None
                        or not pool.accepts(key, self.trace.bodies)):
                    continue
                if key in candidates:
                    values[candidates.index(key)] = self.scores[key]
                else:
                    pos = min(range(max_c), key=values.__getitem__)
                    if self.scores[key] > values[pos]:
                        candidates[pos], values[pos] = key, self.scores[key]
        if not max_c:
            return
        for i in event.get("ready_after_scoring", []):
            self.r.ready(pool, integer(i, "Hy4 ready slot"))
        # The engine uses selection swaps, which can move equal-score entries.
        for a in range(max_c):
            for b in range(a + 1, max_c):
                if values[b] > values[a]:
                    values[a], values[b] = values[b], values[a]
                    candidates[a], candidates[b] = candidates[b], candidates[a]
        candidates = [key for key in candidates if key is not None]
        if not candidates:
            return
        staged = {self.trace.key(key) for key in event.get("scratch", [])}
        h2d = min(8 if warm else 4, ring - len(pool.inflight))
        want = sum(key in staged for key in candidates) + min(h2d, sum(key not in staged for key in candidates))
        if not want:
            return
        active = self.hy_active
        first = self.hy_cursor % len(active)
        n = min(len(active), integer(self.cfg.get("scan_slots", 1536), "Hy4 scan slots", 1))
        end = first + n
        scan = active[first:end] + active[:max(0, end - len(active))]
        self.hy_cursor = end % len(active)
        victims = nsmallest(want, (i for i in scan if not pool.slots[i].pinned and pool.slots[i].pending is None),
                            key=lambda i: self.scores[pool.slots[i].body] if pool.slots[i].body is not None else -1)
        vi = 0
        for key in candidates:
            if vi == len(victims):
                break
            i = victims[vi]
            old = pool.slots[i].body
            score = self.scores[old] if old is not None else -1
            d2d = key in staged
            hyst = (1.02 if d2d else 1.05) if warm else (1.35 if d2d else 1.65) if small else (1.08 if d2d else 1.12)
            if not warm and small and score >= 0 and self.scores[key] < 2 * self.hy_scale:
                continue
            if self.scores[key] <= score * hyst or (not d2d and h2d <= 0):
                continue
            if not pool.fits(pool.slots[i], key, self.trace.bodies):
                continue
            self.r.admit(pool, i, key, source="scratch" if d2d else None,
                         defer=not d2d and event.get("defer", True))
            h2d -= not d2d
            vi += 1

    def hy_prompt(self):
        pool = self.hy_pool
        if len(self.hy_active) <= 1 or self.cfg.get("frozen", False):
            return
        for i, slot in enumerate(pool.slots):
            if slot.pending:
                self.r.ready(pool, i)
        victims = sorted(free_slots(pool), key=lambda i: self.scores[pool.slots[i].body]
                         if pool.slots[i].body is not None else -1)
        resident = self.r.tier_members(pool.tier)
        candidates = sorted((key for key in self.scores if key not in resident
                             and self.r.backing(key, include_cold=False)
                             and pool.accepts(key, self.trace.bodies)),
                            key=lambda key: (self.scores[key], key), reverse=True)
        cap = max(128, 3 * sum(s.active for s in pool.slots) // 4)
        for key, i in list(zip(candidates, victims))[:cap]:
            old = pool.slots[i].body
            if self.scores[key] <= (self.scores[old] if old is not None else -1) * 1.05:
                break
            if pool.fits(pool.slots[i], key, self.trace.bodies):
                self.r.admit(pool, i, key)

    def ornith_primary(self, event):
        if event.get("warming") or self.cfg.get("fixed_primary", False):
            return
        left = integer(event.get("max_swaps", self.cfg.get("swaps", 8)), "Ornith swaps")
        peers = {key for pool in self.pools("peer") for key in pool.resident}
        for layer, n in enumerate(self.trace.geometry.experts):
            if left <= 0:
                break
            for pool in self.pools("primary"):
                slots = [i for i, slot in enumerate(pool.slots) if slot.active and slot.layer == layer]
                if not 0 < len(slots) < n:
                    continue
                order = sorted((key for key in self.body_layers[layer] if pool.accepts(key, self.trace.bodies)),
                               key=lambda key: (-self.scores[key], key))[:len(slots)]
                victims = iter(sorted((i for i in slots if not pool.slots[i].pinned),
                                      key=lambda i: self.scores[pool.slots[i].body]))
                for key in order:
                    if left <= 0:
                        break
                    if key in pool.resident or key in peers:
                        continue
                    i = next(victims, None)
                    if i is None or self.scores[pool.slots[i].body] >= self.scores[key]:
                        break
                    self.r.admit(pool, i, key)
                    left -= 1
                for key in self.body_layers[layer]:
                    if key in self.scores:
                        self.scores[key] *= .5

    def ornith_peer(self, event):
        if event.get("warming") or event.get("rows_deferred") or self.cfg.get("fixed_peer", False):
            return
        cap = min(integer(event.get("max_swaps", self.cfg.get("swaps", 8)), "Ornith swaps"),
                  integer(self.cfg.get("peer_swaps", 4), "Ornith peer swaps per layer"))
        budget = integer(self.cfg.get("peer_swap_bytes", 512 << 20), "Ornith peer swap bytes")
        primary = {key for pool in self.pools("primary") for key in pool.resident}
        for pool in self.pools("peer"):
            for layer in range(len(self.trace.geometry.experts)):
                if not cap:
                    return
                victims = sorted((i for i in free_slots(pool) if pool.slots[i].layer == layer),
                                 key=lambda i: self.scores[pool.slots[i].body])
                candidates = sorted((key for key in self.body_layers[layer]
                                     if self.scores[key] > 0 and key not in primary and pool.accepts(key, self.trace.bodies)
                                     and key not in pool.resident), key=lambda key: (-self.scores[key], key))
                count = 0
                for key, i in zip(candidates, victims):
                    if count >= cap or self.scores[key] <= self.scores[pool.slots[i].body]:
                        break
                    self.r.admit(pool, i, key)
                    count += 1
                    budget -= self.trace.bodies[key].size
                if budget <= 0:
                    return


class CometGroup:
    """The reference cache's CRF lists and per-layer CPU miss carry."""

    def __init__(self, replay, pool):
        self.r, self.pool = replay, pool
        trace = replay.trace
        spec = pool.spec
        self.crf = score_map(trace, spec.get("crf", []), f32)
        self.last = {trace.key(key): integer(t, "Comet last use", -1) for key, t in spec.get("last_use", [])}
        self.clock = Counter(dict(spec.get("clock", [])))
        self.carry = Counter(dict(spec.get("cpu_carry", [])))
        self.share = integer(spec.get("cpu_share_q", 0), "Comet fixed-point CPU share")
        self.zero = integer(spec.get("zero_slots", 0), "Comet zero slots")
        require(self.share <= 65536 and self.zero <= 64, "invalid Comet CPU share or zero slots")
        self.lists = [OrderedDict() for _ in range(8)]
        order = spec.get("slot_order", list(range(len(pool.slots))))
        require(sorted(order) == list(range(len(pool.slots))), "Comet slot_order must list all group slots")
        self.classes = {}
        for i in order:
            c = self.class_of(pool.slots[i].body)
            self.classes[i] = c
            self.lists[c][i] = None

    def class_of(self, key):
        return min(7, int(math.log2(max(1, self.crf[key]))))

    def move(self, i, key):
        del self.lists[self.classes[i]][i]
        c = self.class_of(key)
        self.lists[c][i] = None
        self.classes[i] = c

    def victim(self, selected):
        best, best_score = None, -1
        for c, indices in enumerate(self.lists):
            for i in indices:
                slot = self.pool.slots[i]
                if not slot.active or slot.pinned or slot.pending or slot.body in selected:
                    continue
                if slot.body is None:
                    return i
                key = slot.body
                age = self.clock[key[0]] - self.last.get(key, -1)
                score = math.ldexp(age, -c)
                if score > best_score:
                    best, best_score = i, score
                break
        require(best is not None, "no eligible victim in Comet group")
        return best

    def lookup(self, event, route):
        layer = event["layer"]
        active = sum(slot.active for slot in self.pool.slots)
        if self.r.counterfactual and min(route.counts.total(), self.r.trace.geometry.experts[layer]) > active:
            return
        if len(route.counts) > active:
            require(self.r.counterfactual, "Comet lookup selects more distinct experts than its group can hold")
            return
        misses = []
        for key in route.counts:
            age = self.clock[layer] - self.last.get(key, -1)
            exponent = f32(-age / 128)
            self.crf[key] = f32(f32(self.crf[key] * f32(2 ** exponent)) + 1)
            self.last[key] = self.clock[layer]
            if key in self.pool.resident:
                self.move(self.pool.resident[key], key)
            else:
                misses.append(key)
        if event.get("has_cpu", False) and len(self.pool.resident) == active:
            acc = len(misses) * self.share + self.carry[layer]
            self.carry[layer] = acc & 0xffff
            count = min(acc >> 16, len(misses))
            if count:
                misses.sort(key=lambda key: (self.crf[key], key))
                used = [0] * len(route.rows)
                i = 0
                while i < count:
                    key = misses[i]
                    rows = [r for r, row in enumerate(route.rows) if key in row]
                    mask = 0
                    for r in rows:
                        mask |= used[r]
                    z = (mask ^ (mask + 1)).bit_length() - 1
                    if z >= self.zero:
                        count -= 1
                        misses[i], misses[count] = misses[count], misses[i]
                        continue
                    for r in rows:
                        used[r] |= 1 << z
                    self.r.decision("cpu", pool=self.pool.name, slot=active + z, body=key)
                    i += 1
                misses = misses[count:]
        for key in sorted(misses):
            i = self.victim(route.counts)
            self.r.admit(self.pool, i, key)
            self.move(i, key)
        self.clock[layer] += len(route.rows)
