"""Cold expert rings from an already dispatched job or prefill chunk."""

from collections import Counter

from cache_replay_engine import f32
from cache_replay_trace import integer, require


class ColdRings:
    def __init__(self, replay):
        self.r = replay
        self.ticks = {}
        self.clock = {}
        for pool in replay.pools.values():
            if pool.role == "cold":
                ticks = pool.spec.get("ticks", [0] * len(pool.slots))
                require(len(ticks) == len(pool.slots), f"{pool.name}: one tick is required per cold slot")
                self.ticks[pool.name] = [integer(tick, "cold LRU tick") for tick in ticks]
                self.clock[pool.name] = max(ticks, default=0)

    def touch(self, pool, i):
        self.clock[pool.name] += 1
        self.ticks[pool.name][i] = self.clock[pool.name]

    def locate(self, pool, key):
        if key in pool.resident:
            return pool.resident[key]
        if key in pool.inflight:
            return next(i for i, slot in enumerate(pool.slots) if slot.pending == key)
        return None

    def load(self, pool, i, key, size):
        if self.r.counterfactual and i is None:
            self.r.movement("storage", "scratch", size, "cold-read", key)
            return
        require(i is not None, f"{pool.name}: all cold slots are pinned or busy")
        old = pool.slots[i].body
        if old is not None:
            self.r.decision("evict", pool=pool.name, slot=i, body=old)
        self.r.movement("storage", pool.tier, size, "cold-read", key)
        self.r.decision("admit", pool=pool.name, slot=i, body=key)
        pool.set_body(i, key, self.r.trace.bodies)
        self.touch(pool, i)

    def victim(self, pool, key, locked, prefer_empty):
        available = [i for i, slot in enumerate(pool.slots) if slot.active and not slot.pinned
                     and i not in locked and slot.pending is None and pool.fits(slot, key, self.r.trace.bodies)]
        return min(available, default=None, key=lambda i: (
            prefer_empty and pool.slots[i].body is not None, self.ticks[pool.name][i], i))

    def event(self, event):
        pool = self.r.pools[event["pool"]]
        require(pool.role == "cold", f"{pool.name}: a cold_job requires a cold pool")
        locked = {integer(slot, "cold pin slot") for slot in event.get("locked_slots", [])}
        require(all(i < len(pool.slots) for i in locked), f"{pool.name}: unknown locked slot")
        mode = event["mode"]
        if mode == "hy4":
            self.hy4(event, pool, locked)
        elif mode == "inkling":
            self.inkling(event, pool, locked)
        else:
            raise ValueError(f"unknown cold_job mode {mode!r}")

    def hy4(self, event, pool, locked):
        keys = [self.r.trace.key(key) for key in event["keys"]]
        require(None not in keys and len(set(keys)) == len(keys), "cold_job keys must be distinct bodies")
        warm, missed = set(), []
        for key in sorted(keys):
            i = self.locate(pool, key)
            if i is None:
                missed.append(key)
            else:
                self.touch(pool, i)
                warm.add(i)
                self.r.decision("cold-hit", pool=pool.name, slot=i, body=key)
        if "rows" in event:
            scores = Counter()
            rows = event["rows"]
            for t, row in enumerate(rows):
                decay = f32(2 ** (-(len(rows) - 1 - t) / 128))
                for key in row:
                    key = self.r.trace.key(key)
                    scores[key] = f32(scores[key] + decay)
            missed.sort(key=lambda key: (scores[key], key))
        cap = max(1, sum(slot.active for slot in pool.slots) // 2)
        start = 0
        while start < len(missed):
            wave = []
            pinned = locked | warm
            for key in missed[start:start + cap]:
                i = self.victim(pool, key, pinned, prefer_empty=False)
                if i is None and (wave or warm):
                    break
                self.load(pool, i, key, self.r.trace.bodies[key].size)
                if i is not None:
                    wave.append(i)
                    pinned.add(i)
                self.r.decision("cold-wave-member", pool=pool.name, body=key)
                start += 1
            if wave:
                self.r.decision("cold-wave", pool=pool.name, slots=wave)
            # If no reads could start beside the current wave, release it and issue again.
            warm = set(wave)

    def inkling(self, event, pool, locked):
        sizes = {self.r.trace.key(key): integer(size, "aligned cold read bytes", 1)
                 for key, size in event["read_bytes"]}
        last = set()
        for chunk in event["chunks"]:
            wave = set()
            for item in chunk:
                key = self.r.trace.key(item)
                i = self.locate(pool, key)
                if i is None:
                    i = self.victim(pool, key, locked | last | wave, prefer_empty=True)
                    require(sizes[key] >= self.r.trace.bodies[key].size, "cold read shorter than body")
                    self.load(pool, i, key, sizes[key])
                else:
                    self.touch(pool, i)
                    self.r.decision("cold-hit", pool=pool.name, slot=i, body=key)
                if i is not None:
                    wave.add(i)
            self.r.decision("cold-wave", pool=pool.name, slots=sorted(wave))
            last = wave
