"""CPU-only tests for routing replay and its physical byte accounting."""

from fractions import Fraction
import json
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import unittest
from xml.etree import ElementTree

from cache_replay_sim import Replay, future_card_bounds
from cache_replay_trace import Trace, check_expert_use, read_legacy, read_profile, read_trace


TOOLS = Path(__file__).resolve().parent
FIXTURE = TOOLS / "testdata" / "cache-replay-strata.jsonl"


def pool(name, tier, role, slots, size=10, **extra):
    return dict(id=name, tier=tier, role=role, slots=slots, slot_bytes=size, **extra)


def route(layer, rows, phase="decode", **extra):
    return dict(type="route", layer=layer, rows=rows, phase=phase, **extra)


def trace(engine, pools, events, *, sizes=((10,) * 5,), class_of=None, settings=None, **extra):
    bodies = [
        dict(id=[layer, expert], bytes=size, **({"class": class_of(expert)} if class_of else {}))
        for layer, experts in enumerate(sizes) for expert, size in enumerate(experts)
    ]
    header = dict(type="header", format="strata-cache-replay", version=1, dropped_records=0,
                  engine=engine, geometry={"experts": [len(s) for s in sizes]}, bodies=bodies,
                  pools=pools, settings=settings or {}, **extra)
    header["tiers"] = [dict(id=tier, kind="ram" if tier.startswith("ram") else "card")
                       for tier in dict.fromkeys(p["tier"] for p in pools)]
    trailer = dict(type="end", complete=True, dropped_records=0, events=len(events),
                   assignments=sum(len(row) for event in events if event["type"] == "route" for row in event["rows"]))
    return Trace(header, list(enumerate(events, 2)), trailer)


def promote_log(result):
    return [(d["pool"], d.get("slot"), d["body"]) for event in result["decisions"] for d in event["decisions"]
            if d["kind"] == "admit"]


class EngineReplayTest(unittest.TestCase):
    def simulate(self, source, policy="engine", *, verify=False, decay=.7):
        return Replay(source, policy, 1, capture=True, verify=verify, decay=decay).run()

    def test_strata_exchange_loan_and_pending_visibility(self):
        result = self.simulate(read_trace(FIXTURE), verify=True)
        self.assertEqual(result["totals"]["checked_events"], 4)
        self.assertEqual(result["totals"]["modeled_body_bytes"], 20)
        self.assertEqual(result["totals"]["recorded_movement_bytes"], 36)
        self.assertEqual(result["totals"]["movement_bytes"], 56)
        self.assertEqual(result["totals"]["max_checked_byte_error"], 0)
        self.assertEqual([result["tiers"][t]["hits"] for t in ("card-a", "card-b", "ram", "combined")],
                         [1, 1, 4, 6])
        self.assertEqual(result["by_phase_layer_visit"]["verify/0/0"]["ram"]["hits"], 2)
        self.assertEqual(result["by_phase_layer_visit"]["verify/0/0"]["card-a"]["hits"], 0)
        self.assertEqual(result["observed_dispatch"], [dict(executor="card-a", source="card-a", assignments=1)])

    def test_strata_rejects_bad_recorded_bytes(self):
        source = read_trace(FIXTURE)
        source.trailer["expect"]["modeled_body_bytes"] += 1
        with self.assertRaisesRegex(ValueError, "expected 21, predicted 20"):
            self.simulate(source, verify=True)
        matched = Replay(source, "engine", 1, verify=True, byte_tolerance=1).run()
        self.assertEqual(matched["totals"]["max_checked_byte_error"], 1)

    def test_strata_fill_preserves_full_layer_even_when_other_layer_has_room(self):
        source = trace("strata-fill", [pool("a", "card", "primary", [
            {"layer": 0, "body": None}, {"layer": 1, "body": None}])], [
            route(0, [[1], [2]]), route(0, [[1], [2]]), route(1, [[0]]), route(1, [[0]]),
        ], sizes=((10, 10, 10), (10,)))
        result = self.simulate(source)
        self.assertEqual(promote_log(result), [("a", 0, [0, 1]), ("a", 1, [1, 0])])
        self.assertEqual(result["tiers"]["card"]["hits"], 2)
        self.assertNotIn("evict", result["totals"])

    def test_strata_primary_and_peer_admit_disjoint_candidates(self):
        source = trace("strata", [
            pool("a", "card-a", "primary", [[0, 0]]),
            pool("b", "card-b", "peer", [[0, 1]]),
        ], [route(0, [[2]] * 5 + [[3]] * 4), {"type": "round", "defer": False}],
            settings={"swaps": 1})
        result = self.simulate(source)
        self.assertEqual(promote_log(result), [("a", 0, [0, 2]), ("b", 0, [0, 3])])
        self.assertEqual(result["totals"]["movement_bytes"], 20)

    def test_strata_primary_excludes_only_landed_peer_copies(self):
        for landed in (False, True):
            with self.subTest(landed=landed):
                events = [route(0, [[2]] * 5 + [[3]] * 4), {"type": "round"},
                          {"type": "ready", "pool": "a", "slot": 0}]
                if landed:
                    events.append({"type": "ready", "pool": "b", "slot": 0})
                events += [route(0, [[3]] * 4), {"type": "round"}]
                source = trace("strata", [
                    pool("a", "card-a", "primary", [[0, 0]]),
                    pool("b", "card-b", "peer", [[0, 1]]),
                ], events, settings={"swaps": 1})
                result = self.simulate(source)
                submitted = [(e["line"], d["pool"], d["slot"], d["body"])
                             for e in result["decisions"] for d in e["decisions"] if d["kind"] == "submit"]
                expected = [(3, "a", 0, [0, 2]), (3, "b", 0, [0, 3])]
                # peer.has checks only res_. For a pending peer, 4*.7+4 >= 5*.7+1.5.
                if not landed:
                    expected.append((6, "a", 0, [0, 3]))
                self.assertEqual(submitted, expected)

    def test_strata_exact_primary_margin_uses_pre_decay_snapshot(self):
        # 2.0 equals 0.5 + 1.5. The pre-decay score also exactly meets the floor.
        source = trace("strata", [pool("a", "card", "primary", [[0, 0]])], [
            route(0, [[1], [1]]), {"type": "round", "defer": False},
        ], settings={"scores": [[[0, 0], .5]]})
        self.assertEqual(promote_log(self.simulate(source)), [("a", 0, [0, 1])])

    def test_strata_peer_needs_its_own_margin(self):
        source = trace("strata", [
            pool("a", "card-a", "primary", [[0, 0]]), pool("b", "card-b", "peer", [[0, 1]]),
        ], [route(0, [[1], [2], [2]]), {"type": "round", "defer": False},
            route(0, [[2], [2]]), {"type": "round", "defer": False}],
            settings={"scores": [[[0, 0], 10]]})
        # In round 1, 2 < 1+1.5; in round 2, 3.4 >= .7+1.5.
        result = self.simulate(source)
        self.assertEqual([e["line"] for e in result["decisions"]], [5])
        self.assertEqual(promote_log(result), [("b", 0, [0, 2])])

    def test_strata_observed_round_uses_recorded_moves_and_decays_only_on_snapshot(self):
        source = trace("strata", [pool("a", "card", "primary", [[0, 0]])], [
            route(0, [[1]] * 4),
            {"type": "round", "mode": "observed", "snapshot_taken": True},
            {"type": "round", "mode": "observed"},
            {"type": "movement", "source": "storage", "destination": "card", "bytes": 10,
             "reason": "async-admit", "pool": "a", "slot": 0, "pending": [0, 2]},
            {"type": "ready", "pool": "a", "slot": 0},
            route(0, [[1, 2]], ledger="ignore"),
        ], settings={"decay": .5})
        replay = Replay(source, "engine", 1, capture=True)
        result = replay.run()
        self.assertEqual(replay.policy.scores[0, 1], 2)
        self.assertEqual(promote_log(result), [("a", 0, [0, 2])])
        self.assertEqual(result["totals"]["recorded_movement_bytes"], 10)
        self.assertEqual(result["totals"]["modeled_body_bytes"], 0)

    def test_float32_counters_round_each_pick(self):
        starts = [[[0, 0], 0.23304393887519836], [[0, 1], 0.03492284566164017]]
        # Repeated binary32 additions yield bits 40e77518 / 40c11e16.
        # A single addition of 7 / 6 would instead give 40e77519 / 40c11e17.
        expected = [float.fromhex("0x1.ceea30p+2"), float.fromhex("0x1.823c2cp+2")]
        for engine, ledger, setting, field in (
            ("strata", None, "scores", "scores"),
            ("inkling", "device", "ink_device", "ink_device"),
            ("tess", "batch", "ink_batch", "ink_batch"),
        ):
            with self.subTest(engine=engine, ledger=ledger):
                source = trace(engine, [], [route(0, [[0]] * 7 + [[1]] * 6, ledger=ledger)],
                               settings={setting: starts})
                replay = Replay(source, "engine", 1)
                replay.run()
                counts = getattr(replay.policy, field)
                self.assertEqual([counts[0, 0], counts[0, 1]], expected)

    def test_strata_exchange_limit_excludes_additional_swaps(self):
        source = trace("strata", [
            pool("a", "card", "primary", [[0, 0], [0, 1]]),
            pool("back", "ram", "backing", [[0, 2], [0, 3]]),
        ], [route(0, [[2]] * 5 + [[3]] * 4), {"type": "round", "defer": False}],
            settings={"swaps": 2, "ram_exchange": True, "exchange_slots": 1})
        result = self.simulate(source)
        self.assertEqual(promote_log(result), [("a", 0, [0, 2]), ("back", 0, [0, 0])])
        self.assertEqual(result["totals"]["modeled_body_bytes"], 20)

    def test_inkling_snapshots_and_size_classes(self):
        for engine in ("inkling", "tess"):
            with self.subTest(engine=engine):
                source = trace(engine, [
                    pool("small", "card", "adaptive", [[0, 0]], 256, **{"class": "s"}),
                    pool("large", "card", "adaptive", [[0, 3]], 512, **{"class": "l"}),
                    pool("host", "ram", "backing", [[0, e] for e in range(5)], 512),
                ], [
                    route(0, [[1], [1]], visit=2),
                    {"type": "step", "rows": 2},
                    route(0, [[2], [2], [2]], visit=3),
                    {"type": "step", "rows": 1},
                    {"type": "capacity", "pool": "large", "slots": [0], "active": False},
                    {"type": "capacity", "pool": "large", "slots": [0], "active": True},
                    route(0, [[4]], "verify", ledger="batch"),
                    {"type": "step", "rows": 1},
                    route(0, [[1, 4]]),
                ], sizes=((248, 248, 248, 260, 260),), class_of=lambda e: "s" if e < 3 else "l",
                    settings={"round_rows": 2})
                result = self.simulate(source)
                self.assertEqual(promote_log(result), [("small", 0, [0, 1]), ("large", 0, [0, 4])])
                self.assertEqual(result["totals"]["modeled_body_bytes"], 508)
                self.assertEqual(result["tiers"]["card"]["hits"], 2)
                self.assertEqual(result["tiers"]["combined"]["hits"], 8)

    def test_inkling_and_tess_derive_class_from_rounded_payload_size(self):
        for engine in ("inkling", "tess"):
            with self.subTest(engine=engine):
                source = trace(engine, [
                    pool("big", "card", "adaptive", [[0, 3]], 512),
                    pool("host", "ram", "backing", [[0, e] for e in range(5)], 512),
                ], [route(0, [[0]] * 3), {"type": "step", "rows": 4},
                    {"type": "step", "rows": 1}, {"type": "step", "rows": 1},
                    route(0, [[4]] * 2), {"type": "round"}],
                    sizes=((256, 256, 256, 512, 257),))
                result = self.simulate(source)
                # The first snapshot can only promote expert 0 in a 256-byte pool.
                # Expert 4 uses 512 bytes after rounding, so it wins the second round.
                self.assertEqual([e["line"] for e in result["decisions"]], [7])
                self.assertEqual(promote_log(result), [("big", 0, [0, 4])])
                self.assertEqual(result["totals"]["modeled_body_bytes"], 257)

    def test_inkling_legacy_uses_recorded_wants_on_cadence(self):
        source = trace("inkling", [
            pool("a", "card", "adaptive", [[0, 0]]),
            pool("host", "ram", "backing", [[0, 1]]),
        ], [
            route(0, [[1], [1]]),
            {"type": "step", "rows": 1, "wants": [[0, 1]]},
            route(0, [[1]]),
        ], settings={"ink_legacy": True, "ink_promo_step": 3})
        self.assertEqual(promote_log(self.simulate(source)), [("a", 0, [0, 1])])

    def test_inkling_legacy_decay_depends_on_wants(self):
        for wants, expected in (([], 9.399999618530273), ([[0, 0]], 9.700000762939453)):
            with self.subTest(wants=wants):
                source = trace("inkling", [pool("a", "card", "adaptive", [[0, 0]])],
                               [route(0, [[0]], ledger="ignore"), {"type": "step", "rows": 1, "wants": wants}],
                               settings={"ink_legacy": True, "ink_promo_step": 3,
                                         "ink_device": [[[0, 0], 10]]})
                replay = Replay(source, "engine", 1)
                replay.run()
                # step_promote multiplies by binary32 .94f with no wants, .97f otherwise.
                self.assertEqual(replay.policy.ink_device[0, 0], expected)

    def test_hy4_decode_distinguishes_scratch_copy_and_pending_h2d(self):
        source = trace("hy4", [
            pool("v", "card", "adaptive", [[0, 0], None]),
            pool("back", "ram", "backing", [[0, 0], [0, 1], [0, 2]]),
        ], [
            route(0, [[1, 2]], weights=[[1, .25]], scratch=[[0, 1]]),
            route(0, [[1, 2]], ledger="ignore"),
            {"type": "ready", "pool": "v", "slot": 0},
            route(0, [[1, 2]], ledger="ignore"),
        ], settings={"small_cache": True, "scores": [[[0, 0], 1]]})
        result = self.simulate(source)
        self.assertEqual(promote_log(result), [("v", 1, [0, 1]), ("v", 0, [0, 2])])
        self.assertEqual([(m["source"], m["bytes"]) for m in result["movement"]], [("ram", 10), ("scratch", 10)])
        self.assertEqual(result["tiers"]["card"]["hits"], 3)
        self.assertEqual(result["tiers"]["combined"]["hits"], 6)
        self.assertEqual(result["tiers"]["combined"]["duplicated_bytes"], 20)

    def test_hy4_resident_lookup_tracks_ready_refill_and_new_active_slot(self):
        source = trace("hy4", [
            pool("v", "card", "adaptive", [[0, 0], {"active": False}]),
            pool("static", "card", "static", [[0, 4]]),
            pool("back", "ram", "backing", [[0, e] for e in range(1, 5)]),
        ], [
            route(0, [[0, 4]]),
            {"type": "capacity", "pool": "v", "slots": [0], "active": False},
            {"type": "capacity", "pool": "v", "slots": [1], "active": True},
            route(0, [[1]]),
            {"type": "ready", "pool": "v", "slot": 1},
            route(0, [[1]]),
            {"type": "movement", "source": "ram", "destination": "card", "bytes": 10,
             "reason": "refill", "pool": "v", "slot": 1, "install": [0, 2]},
            route(0, [[2]]),
        ], settings={"small_cache": True})
        result = self.simulate(source)
        self.assertEqual(promote_log(result), [("v", 1, [0, 1]), ("v", 1, [0, 2])])
        self.assertEqual(result["totals"]["submit"], 1)
        self.assertEqual(result["tiers"]["card"]["hits"], 4)

    def test_hy4_prompt_rebalances_across_layers(self):
        source = trace("hy4", [
            pool("v", "card", "adaptive", [[0, 0], [0, 1]]),
            pool("back", "ram", "backing", [[0, 0], [0, 1], [1, 0], [1, 1]]),
        ], [
            route(1, [[0], [1], [1]], "prompt"), {"type": "round"},
        ], sizes=((10, 10), (10, 10)), settings={"small_cache": True})
        self.assertEqual(promote_log(self.simulate(source)), [("v", 0, [1, 1]), ("v", 1, [1, 0])])

    def test_hy4_small_cache_h2d_hysteresis_is_stricter_than_scratch(self):
        for scratch, expected in (([], []), ([[0, 1]], [("v", 0, [0, 1])])):
            with self.subTest(scratch=scratch):
                source = trace("hy4", [pool("v", "card", "adaptive", [[0, 0]]),
                                       pool("back", "ram", "backing", [[0, 1]])],
                               [route(0, [[1]], scratch=scratch, defer=False)],
                               settings={"small_cache": True, "hy4_steps": 32,
                                         "scores": [[[0, 0], 10], [[0, 1], 13]]})
                # One pick raises the candidate to 14. It beats 13.5 for D2D, but falls short of 16.5 for H2D.
                self.assertEqual(promote_log(self.simulate(source)), expected)

    def test_hy4_frozen_prompt_scoring_on_the_unconditional_path(self):
        source = trace("hy4", [pool("v", "card", "adaptive", [[0, 0], [0, 1]])], [
            route(0, [[2]], "prompt"), route(0, [[3]], "prompt", ledger="ignore"),
            route(0, [[4], [4]], "prompt", ledger="prompt-unconditional"),
        ], settings={"frozen": True, "small_cache": True, "hy4_inverse_scale": 3})
        replay = Replay(source, "engine", 1)
        replay.run()
        self.assertEqual(replay.policy.scores, {(0, 4): 6})

    def test_hy4_cold_wave_pins_hits_and_streams_cooler_demand_first(self):
        source = trace("hy4", [pool("cold", "ram", "cold", [[0, 0], [0, 1], [0, 2], None],
                                     ticks=[5, 7, 6, 0])], [
            route(0, [[4], [3], [3], [0], [1]], "prompt"),
            {"type": "cold_job", "pool": "cold", "mode": "hy4",
             "keys": [[0, 0], [0, 1], [0, 3], [0, 4]],
             "rows": [[[0, 4]], [[0, 3]], [[0, 3]], [[0, 0]], [[0, 1]]]},
            route(0, [[2, 4]]),
            {"type": "cold_job", "pool": "cold", "mode": "hy4", "keys": [[0, 2], [0, 4]]},
        ])
        result = self.simulate(source)
        self.assertEqual(promote_log(result), [("cold", 3, [0, 4]), ("cold", 2, [0, 3]), ("cold", 0, [0, 2])])
        self.assertEqual(result["totals"]["modeled_body_bytes"], 30)
        self.assertEqual(result["totals"]["cold-hit"], 3)
        self.assertEqual(result["totals"]["cold-wave"], 2)

    def test_hy4_cold_wave_cannot_reuse_the_only_slot_outside_three_hits(self):
        source = trace("hy4", [pool("cold", "ram", "cold", [[0, 0], [0, 1], [0, 2], None])], [
            route(0, [[0], [1], [2], [3], [4]], "prompt"),
            {"type": "cold_job", "pool": "cold", "mode": "hy4", "keys": [[0, i] for i in range(5)]},
        ])
        result = self.simulate(source)
        # Slots 0–2 are initially pinned. cold_issue pins slot 3 for expert 3 and
        # stops. The hit wave then releases 0–2, and slot 0 is the least recently used.
        self.assertEqual(promote_log(result), [("cold", 3, [0, 3]), ("cold", 0, [0, 4])])
        self.assertEqual([d["slots"] for e in result["decisions"] for d in e["decisions"]
                          if d["kind"] == "cold-wave"], [[3], [0]])
        self.assertEqual(result["totals"]["modeled_body_bytes"], 20)

    def test_inkling_cold_chunks_keep_dma_slots_pinned_and_use_aligned_bytes(self):
        source = trace("inkling", [pool("cold", "ram", "cold", [[0, 0], [0, 1], None],
                                         ticks=[1, 3, 0])], [
            route(0, [[0, 2], [2, 1], [4]], "prompt"),
            {"type": "cold_job", "pool": "cold", "mode": "inkling",
             "chunks": [[[0, 0], [0, 2]], [[0, 2], [0, 1]], [[0, 4]]],
             "read_bytes": [[[0, 2], 16], [[0, 4], 24]]},
        ])
        result = self.simulate(source)
        self.assertEqual(promote_log(result), [("cold", 2, [0, 2]), ("cold", 0, [0, 4])])
        self.assertEqual(result["totals"]["cold-hit"], 3)
        self.assertEqual(result["totals"]["modeled_body_bytes"], 40)

    def test_ornith_commit_then_primary_then_peer(self):
        source = trace("ornith", [
            pool("primary", "card-a", "primary", [{"layer": 0, "body": [0, 0]}]),
            pool("peer", "card-b", "peer", [{"layer": 0, "body": [0, 1]}]),
            pool("host", "ram", "backing", [[0, e] for e in range(5)]),
        ], [
            route(0, [[2, 4], [2, 0], [2, 0], [3, 1]], "verify", ledger="commit", dispatch="v"),
            {"type": "commit", "kept": [["v", [0, 1, 2]]], "committed_rows": 3, "rejected_rows": 1},
            {"type": "round", "max_swaps": 1},
            route(0, [[0, 2]], "decode"),
        ])
        result = self.simulate(source)
        self.assertEqual(promote_log(result), [("primary", 0, [0, 2]), ("peer", 0, [0, 0])])
        self.assertEqual(result["totals"]["movement_bytes"], 20)
        self.assertEqual(result["totals"]["rejected_rows"], 1)

    def test_ornith_primary_halves_usage_for_the_next_round(self):
        source = trace("ornith", [pool("a", "card", "primary", [[0, 0]], layer=0)], [
            route(0, [[0]] * 10), {"type": "round", "mode": "primary"},
            route(0, [[1]] * 7), {"type": "round", "mode": "primary"},
        ])
        # The old score falls from 10 to 5, so 7 wins the second round.
        result = self.simulate(source)
        self.assertEqual([e["line"] for e in result["decisions"]], [5])
        self.assertEqual(promote_log(result), [("a", 0, [0, 1])])

    def test_ornith_double_counters_add_each_pick_for_direct_and_committed_rows(self):
        # 2**53 + 1 ties and rounds back to 2**53; adding a batch of two would advance.
        source = trace("ornith", [], [
            route(0, [[0], [0]]),
            route(0, [[1, 1], [1, 1]], ledger="commit", dispatch="v"),
            {"type": "commit", "kept": [["v", [0]]]},
        ], settings={"scores": [[[0, 0], 2**53], [[0, 1], 2**53]]})
        replay = Replay(source, "engine", 1)
        replay.run()
        self.assertEqual(replay.policy.scores, {(0, 0): 2**53, (0, 1): 2**53})

    def test_comet_counts_distinct_hits_and_cpu_carry(self):
        source = trace("comet", [pool("c", "card", "adaptive", [None, None],
                                      cpu_share_q=32768, zero_slots=2, layers=[0])], [
            route(0, [[0, 1]], has_cpu=True), route(0, [[1, 2]], has_cpu=True),
            route(0, [[1, 3]], has_cpu=True), route(0, [[1, 1]], has_cpu=True),
            route(1, [[0]], cache_lookup=False),
        ], sizes=((10, 10, 10, 10), (10,)))
        result = self.simulate(source)
        self.assertEqual(promote_log(result), [("c", 0, [0, 0]), ("c", 1, [0, 1]), ("c", 0, [0, 2])])
        self.assertEqual(result["totals"]["cpu"], 1)
        self.assertEqual(result["totals"]["modeled_body_bytes"], 30)
        self.assertEqual(result["tiers"]["card"]["hits"], 4)
        self.assertEqual(result["tiers"]["card"]["distinct_hits"], 3)

    def test_comet_victim_is_the_maximum_class_adjusted_age(self):
        source = trace("comet", [pool("c", "card", "adaptive", [[0, 0], [0, 1]], layers=[0],
                                      crf=[[[0, 0], 4], [[0, 1], 1]], clock=[[0, 10]],
                                      last_use=[[[0, 0], 2], [[0, 1], 5]])],
                       [route(0, [[2]])])
        # The older resident has effective age 8/4=2; expert 1 has 5/1=5.
        self.assertEqual(promote_log(self.simulate(source)), [("c", 1, [0, 2])])

    def test_multi_ram_union_does_not_double_count(self):
        source = trace("strata", [
            pool("pinned", "ram-pinned", "backing", [[0, 0]]),
            pool("pageable", "ram-pageable", "backing", [[0, 0]]),
        ], [route(0, [[0], [1]])])
        result = self.simulate(source)
        self.assertEqual(result["tiers"]["all RAM"]["hits"], 1)
        self.assertEqual(result["tiers"]["all RAM"]["duplicated_bytes"], 10)
        self.assertEqual(result["tiers"]["combined"]["initial_capacity_bytes"], 20)

    def test_recorded_prefetch_becomes_a_hit_only_after_ready(self):
        source = trace("strata", [pool("a", "card", "primary", [None])], [
            {"type": "movement", "pool": "a", "slot": 0, "source": "storage", "destination": "card",
             "reason": "prefetch", "bytes": 10, "pending": [0, 0]},
            route(0, [[0]]),
            {"type": "ready", "slots": [{"pool": "a", "slot": 0}]},
            route(0, [[0]]),
        ])
        result = self.simulate(source)
        self.assertEqual(result["tiers"]["card"]["hits"], 1)
        self.assertEqual(result["totals"]["recorded_movement_bytes"], 10)
        self.assertEqual(result["totals"]["modeled_body_bytes"], 0)
        self.assertEqual(result["totals"]["pending_copies_at_end"], 0)

    def test_lru_and_decayed_counts_can_choose_different_residents(self):
        def replay(policy, decay=.7):
            source = trace("strata", [
                pool("p", "card", "primary", [[0, 0]]),
            ], [
                route(0, [[1]] * 4),
                {"type": "round", "compare": {"max_admissions": 0}},
                route(0, [[2]] * 2),
                {"type": "round", "compare": {"max_admissions": 1}},
                route(0, [[1, 2]]),
            ])
            return promote_log(self.simulate(source, policy, decay=decay))
        self.assertEqual(replay("frequency"), [("p", 0, [0, 1])])
        self.assertEqual(replay("lru"), [("p", 0, [0, 2])])
        self.assertEqual(replay("decayed-frequency", .25), [("p", 0, [0, 2])])
        self.assertEqual(replay("decayed-frequency", .95), [("p", 0, [0, 1])])

    def test_dynamic_can_reallocate_across_classes_under_same_byte_limit(self):
        source = trace("strata", [
            pool("a", "card", "primary", [[0, 0]], 8, layer=0, **{"class": "s"}),
            pool("b", "card", "adaptive", [[0, 1]], 12, layer=0, **{"class": "l"}),
        ], [
            route(0, [[2], [2], [3], [3], [3]]),
            {"type": "round", "compare": {"max_admissions": 2, "max_bytes": 16}},
            route(0, [[2, 3]]),
        ], sizes=((8, 12, 8, 8),), class_of=lambda e: "l" if e == 1 else "s")
        dynamic = self.simulate(source, "dynamic")
        constrained = self.simulate(source, "frequency")
        self.assertEqual(dynamic["tiers"]["card"]["hits"], 2)
        self.assertEqual(constrained["tiers"]["card"]["hits"], 1)
        self.assertEqual(dynamic["totals"]["movement_bytes"], 16)
        self.assertEqual(dynamic["tiers"]["card"]["initial_capacity_bytes"], 20)

    def test_dynamic_can_evict_two_victims_for_one_body(self):
        source = trace("strata", [pool("a", "card", "primary", [[0, 0], [0, 1]], 5)], [
            route(0, [[2]] * 4 + [[3]] * 2), {"type": "round"}, route(0, [[2, 3]]),
        ], sizes=((5, 5, 10, 5),))
        # Both candidates have density .4. Expert 2 wins the tie and takes both
        # original slots' worth of bytes. Expert 3 cannot evict it at equal density.
        result = self.simulate(source, "dynamic")
        self.assertEqual(promote_log(result), [("card", None, [0, 2])])
        self.assertEqual(result["totals"]["evict"], 2)
        self.assertEqual(result["totals"]["movement_bytes"], 10)
        self.assertEqual(result["tiers"]["card"]["hits"], 1)

    def test_future_card_bound_takes_most_used_bodies_per_segment(self):
        source = trace("strata", [pool("p", "card", "primary", [[0, 0], [0, 1]])], [
            route(0, [[0], [1], [1], [2], [2], [2]], compare={"max_admissions": 0}),
            route(0, [[3], [3], [3], [4], [4]]),
        ])
        half, full = future_card_bounds(source, [Fraction(1, 2), Fraction(1)])
        self.assertEqual([half["assignment_hits_upper_bound"], full["assignment_hits_upper_bound"]], [6, 10])
        self.assertEqual(full["assignments"], 11)
        self.assertEqual(self.simulate(source, "frequency")["tiers"]["card"]["hits"], 3)

    def test_future_card_bound_fractional_tail_and_capacity_changes(self):
        source = trace("strata", [pool("p", "card", "primary", [None], 5, overhead_bytes=4)], [
            route(0, [[0]] * 7 + [[1]] * 8),
            {"type": "capacity", "pool": "p", "slots": [0], "active": False},
            route(0, [[1]] * 9),
            {"type": "capacity", "pool": "p", "slots": [0], "active": True},
            route(0, [[2]] * 5),
        ], sizes=((3, 4, 5),))
        zero, full = future_card_bounds(source, [Fraction(0), Fraction(1)])
        # Five usable bytes buy all 7 hits of expert 0 and at most 2/4 of 8 hits
        # of expert 1. The loaned segment yields zero, then the final segment yields 5.
        self.assertEqual(full["assignment_hits_upper_bound"], 16)
        self.assertEqual(full["assignments"], 29)
        self.assertEqual(full["initial_capacity_bytes"], 9)
        self.assertEqual(zero["assignment_hits_upper_bound"], 0)

    def test_exact_future_bound_obeys_admission_and_byte_budgets(self):
        def run(budget):
            source = trace("strata", [pool("p", "card", "primary", [[0, 0], [0, 1]])], [
                route(0, [[0]]),
                {"type": "round", "compare": {"max_admissions": 1, "max_bytes": budget}},
                route(0, [[2], [2], [3]]),
                {"type": "round", "compare": {"max_admissions": 1, "max_bytes": 10}},
                route(0, [[3], [3], [3]]),
            ])
            return self.simulate(source, "future-exact")
        fitted, starved = run(10), run(9)
        self.assertEqual(fitted["tiers"]["card"]["hits"], 6)
        self.assertEqual(starved["tiers"]["card"]["hits"], 4)
        self.assertEqual(fitted["optimal_card_hits"], 6)
        self.assertEqual(fitted["totals"]["modeled_body_bytes"], 20)


class InkExpertPolicyVectors(unittest.TestCase):
    """Known outcomes from engine/tests/core/ink_expert_policy_test.cpp."""

    def simulate(self, n_keys, owners, events, pinned=0, cap=96):
        pools = [pool("tier", "card", "adaptive",
                      [None if key is None else [0, key] for key in owners], 256, swaps=cap)]
        if pinned:
            pools.append(pool("pinned", "card", "static", [[0, key] for key in range(pinned)], 256))
        source = trace("inkling", pools, events, sizes=((256,) * n_keys,),
                       settings={"decay": .7, "margin": 1.5, "usage_floor": 2})
        replay = Replay(source, "engine", 1, capture=True)
        return replay, replay.run()

    def test_hot_outsider_replaces_a_cold_movable_expert(self):
        replay, result = self.simulate(100, range(4, 8), [
            route(0, [[50]] * 10 + [[5]] * 6 + [[6], [7], [4]] * 3 + [[0]] * 20),
            {"type": "round"},
        ], pinned=4)
        self.assertEqual(promote_log(result), [("tier", 0, [0, 50])])
        self.assertNotIn((0, 4), replay.pools["tier"].resident)
        self.assertEqual(set(replay.pools["pinned"].resident), {(0, e) for e in range(4)})

    def test_usage_floor(self):
        _, result = self.simulate(100, [0, 1], [route(0, [[60]]), {"type": "round"}])
        self.assertEqual(promote_log(result), [])

    def test_minimum_gain_then_decay(self):
        _, result = self.simulate(100, [0, 1], [
            route(0, [[0], [1]] * 5 + [[70]] * 6), {"type": "round"},
            route(0, [[70]] * 4), {"type": "round"},
        ])
        self.assertEqual([e["line"] for e in result["decisions"]], [5])
        self.assertEqual(promote_log(result), [("tier", 0, [0, 70])])

    def test_caps_for_small_medium_and_large_cards(self):
        for resident, n_hot, cap, expected in ((50, 40, 96, 16), (100, 140, 96, 16),
                                                (200, 140, 96, 32), (300, 140, 96, 96),
                                                (300, 140, 8, 8), (400, 140, 96, 96)):
            with self.subTest(resident=resident, cap=cap):
                _, result = self.simulate(1000, range(resident), [
                    route(0, [[e] for e in range(500, 500 + n_hot)] * 10), {"type": "round"},
                ], cap=cap)
                self.assertEqual(promote_log(result), [("tier", i, [0, 500 + i]) for i in range(expected)])

    def test_old_favourite_fades(self):
        replay, result = self.simulate(100, [0], [
            route(0, [[0]] * 10), *[{"type": "round"} for _ in range(6)],
            route(0, [[80]] * 4), {"type": "round"},
        ])
        self.assertEqual(promote_log(result), [("tier", 0, [0, 80])])
        self.assertLess(replay.policy.scores[0, 0], 1.5)

    def test_empty_slots_go_to_the_hottest_candidates(self):
        replay, result = self.simulate(100, [None] * 3, [
            route(0, [[10]] * 3 + [[11]] * 9 + [[12]] * 5 + [[13]] * 4), {"type": "round"},
        ])
        self.assertEqual(promote_log(result), [("tier", 0, [0, 11]), ("tier", 1, [0, 12]), ("tier", 2, [0, 13])])
        self.assertNotIn("evict", result["totals"])
        self.assertEqual(len(replay.pools["tier"].resident), 3)

    def test_slots_stay_bijective_over_fifty_rounds(self):
        events = []
        seed = 12345
        for _ in range(50):
            picks = []
            for _ in range(400):
                seed = (seed * 1664525 + 1013904223) & 0xffffffff
                picks.append([(seed >> 8) % 300])
            events += [route(0, picks), {"type": "round"}]
        replay, result = self.simulate(300, range(10, 70), events, pinned=10)
        owners = dict(enumerate(range(10, 70)))
        for item in result["decisions"]:
            for decision in item["decisions"]:
                kind = decision["kind"]
                if kind == "evict":
                    self.assertEqual(owners.pop(decision["slot"]), decision["body"][1])
                elif kind == "admit":
                    self.assertNotIn(decision["slot"], owners)
                    owners[decision["slot"]] = decision["body"][1]
            self.assertEqual(set(owners), set(range(60)))
            self.assertEqual(len(set(owners.values()) - set(range(10))), 60)
        self.assertEqual(replay.pools["tier"].resident, {(0, e): i for i, e in owners.items()})

    def test_dead_slot_is_skipped_until_revived_empty(self):
        loan = {"type": "capacity", "pool": "tier", "slots": [3], "active": False}
        replay, result = self.simulate(100, range(4), [
            loan, loan, route(0, [[key] for key in range(50, 55)] * 10), {"type": "round"},
            dict(loan, active=True), route(0, [[60]] * 10), {"type": "round"},
        ])
        self.assertEqual(promote_log(result),
                         [("tier", 0, [0, 50]), ("tier", 1, [0, 51]), ("tier", 2, [0, 52]),
                          ("tier", 3, [0, 60])])
        self.assertEqual(result["totals"]["loan"], 1)
        self.assertEqual(replay.pools["tier"].slots[3].body, (0, 60))


class ExpertUseTest(unittest.TestCase):
    @staticmethod
    def capture(mode="detailed"):
        header = dict(type="header", format="strata-expert-use", version=1, mode=mode,
                      placement="observed", engine="inkling", first_seq=1,
                      geometry=dict(experts=[2], top_k=1, visit_layers=[0]),
                      bodies=[dict(id=[0, e], bytes=256) for e in range(2)],
                      tiers=[dict(id="gpu0", kind="card")],
                      pools=[pool("mutable-card", "gpu0", "adaptive", [[0, 0]], 256)])
        events = [
            dict(type="request_begin", request="r", slot=0, prompt_length=1),
            dict(type="draft", request="r", slot=0, rows=8, assignments=0),
            route(0, [[0], [1]], "verify", sequence=1, visit=0, row_info=[
                dict(request="r", slot=0, position=1, branch=0, lanes=[0], phase="verify"),
                dict(request="r", slot=0, position=2, branch=1, lanes=[4], phase="verify"),
            ]),
            dict(type="forward", sequence=1, rows=2, visits=1, full_rows=2, assignments=2, partial=False),
            dict(type="commit", sequence=1, request="r", slot=0, committed_rows=1, rejected_rows=1, kept_rows=[0]),
            dict(type="request_end", request="r", slot=0, rows=[0, 0, 8, 2], counters=[
                ["verify", 0, 0, 0, 1, 1, 1, 0, 256, 0, [1, 0, 0, 0, 0, 0, 0, 0, 0], 1, 0],
                ["verify", 0, 0, 1, 1, 1, 0, 1, 0, 256, [0, 0, 0, 0, 1, 0, 0, 0, 0], 0, 1],
            ]),
        ]
        if mode == "counters":
            del events[2]
        trailer = dict(type="end", complete=True, events=len(events), assignments=2,
                       dropped_records=0, invalid_rows=0)
        return header, [(n+1, dict(event, seq=n, timestamp_ns=n)) for n, event in enumerate(events, 1)], trailer

    def test_native_records_feed_replay_and_completeness(self):
        bundle = self.capture()
        checked = check_expert_use(*bundle)
        self.assertEqual((checked["full_row_assignments"], checked["assignments"]), (1, 2))
        self.assertEqual((checked["committed_rows"], checked["rejected_rows"]), (1, 1))
        self.assertEqual(checked["rows"]["draft"], 8)
        sim = Replay(Trace(*bundle), "engine", 1, capture=True, verify=False).run()
        self.assertEqual(sim["tiers"]["gpu0"]["hits"], 1)
        self.assertEqual(sim["observed_dispatch"], [
            dict(executor="cpu", source="ram", assignments=1),
            dict(executor="gpu", source="vram", assignments=1),
        ])

    def test_inkling_split_residency_follows_stage_not_device(self):
        for stage in (0, 1):
            header, events, trailer = self.capture()
            header["tiers"].append(dict(id="gpu1", kind="card"))
            route_event = next(e for _, e in events if e["type"] == "route")
            route_event.update(stage=stage, device=1 - stage)
            replay = Replay(Trace(header, events, trailer), "engine", 1, capture=True, verify=False)
            if stage == 0:
                replay.run()
            else:
                with self.assertRaisesRegex(ValueError, "wrong Inkling stage"):
                    replay.run()

    def test_counter_only_completeness_without_replay(self):
        bundle = self.capture("counters")
        self.assertEqual(check_expert_use(*bundle)["full_rows"], 2)
        with self.assertRaisesRegex(ValueError, "requires ordered detailed routes"):
            Trace(*bundle)

    def test_native_completeness_rejects_bad_totals_and_loss(self):
        for kind, field, value, message in (
            ("end", "dropped_records", 1, "incomplete"),
            ("route", "seq", 12, "sequence gap"),
            ("route", "visit", 4, "invalid, repeated"),
            ("forward", "assignments", 1, "differ from geometry"),
            ("commit", "kept_rows", [2], "invalid kept"),
        ):
            with self.subTest(field=field):
                header, events, trailer = self.capture()
                target = trailer if kind == "end" else next(e for _, e in events if e["type"] == kind)
                target[field] = value
                with self.assertRaisesRegex(ValueError, message):
                    check_expert_use(header, events, trailer)

    def test_completeness_rejects_missing_commit_and_partial_full_claim(self):
        header, events, trailer = self.capture()
        del events[4]
        for i, (_, event) in enumerate(events, 1):
            event["seq"] = i
        trailer["events"] -= 1
        with self.assertRaisesRegex(ValueError, "totals differ"):
            check_expert_use(header, events, trailer)
        header, events, trailer = self.capture()
        events[3][1]["full_rows"] = 1
        with self.assertRaisesRegex(ValueError, "ordinary forward is incomplete"):
            check_expert_use(header, events, trailer)


class ReplayCliTest(unittest.TestCase):
    def cli(self, *args):
        return subprocess.run([sys.executable, "-IB", str(TOOLS / "replay_cache_policy.py"), *map(str, args)],
                              capture_output=True, text=True, check=False)

    def test_cli_curves_all_policies_and_log_plot(self):
        with tempfile.TemporaryDirectory(dir=TOOLS) as temp:
            svg = Path(temp) / "coverage.svg"
            run = self.cli("detailed", FIXTURE, "--verify", "--independent", "--scales", "0,1/2,1", "--svg", svg)
            self.assertEqual(run.returncode, 0, run.stderr)
            report = json.loads(run.stdout)
            self.assertEqual(report["verification"]["status"], "matched supplied checkpoints")
            self.assertEqual(report["verification"]["max_byte_error"], 0)
            self.assertEqual(len(report["future_card_bounds"]), 6)
            self.assertEqual(len(report["curves"]), 168)
            self.assertIn("future-exact", report["skipped"])
            self.assertEqual(set(report["skipped"]), {"future-exact"})
            self.assertEqual({r["policy"] for r in report["full_capacity"]}, {
                "engine", "initial", "fixed", "learned", "prompt", "lru", "frequency", "decayed-frequency:0.5",
                "decayed-frequency:0.7", "decayed-frequency:0.95", "schedule", "dynamic", "time-per-byte",
                "future-heuristic",
            })
            self.assertIn("log scale", svg.read_text())
            self.assertTrue(ElementTree.parse(svg).getroot().tag.endswith("svg"))

    def test_cli_rejects_dropped_records_and_leaked_training(self):
        with tempfile.TemporaryDirectory(dir=TOOLS) as temp:
            path = Path(temp) / "bad.jsonl"
            text = FIXTURE.read_text()
            path.write_text(text.replace('"dropped_records":0', '"dropped_records":1', 1))
            run = self.cli("detailed", path, "--verify")
            self.assertEqual(run.returncode, 2)
            self.assertIn("trace must be complete with zero dropped records", run.stderr)
            path.write_text(text.replace('"synthetic-training"', '"synthetic-eval"'))
            run = self.cli("detailed", path)
            self.assertEqual(run.returncode, 2)
            self.assertIn("training sessions disjoint from the evaluation session", run.stderr)

    def test_cli_can_report_only_the_future_card_bounds(self):
        run = self.cli("detailed", FIXTURE, "--scales", "1", "--bounds-only")
        self.assertEqual(run.returncode, 0, run.stderr)
        report = json.loads(run.stdout)
        self.assertEqual(set(report), {"engine", "geometry", "future_card_bounds"})
        self.assertEqual({point["tier"] for point in report["future_card_bounds"]}, {"card-a", "card-b"})

    def test_legacy_cli_infers_geometry_and_accepts_variable_top_k(self):
        with tempfile.TemporaryDirectory(dir=TOOLS) as temp:
            profile = Path(temp) / "ranking.bin"
            binary = Path(temp) / "routes.bin"
            profile.write_bytes(struct.pack("<4s5I4H", b"STRP", 1, 2, 3, 2, 2, 0, 0, 1, 0))
            def record(layer, expert):
                return struct.pack("<iiif", layer, 1, expert, 0)

            binary.write_bytes(record(0, 1) * 2 + struct.pack("<4i2f", 1, 2, 0, 1, 0., 0.)
                               + record(0, 1) + record(1, 0))
            run = self.cli(binary, profile, 2, "--every", 1, "--swaps", 1)
            self.assertEqual(run.returncode, 0, run.stderr)
            self.assertIn("windows 2 k 1,2", run.stdout)
            self.assertIn("share 0.5000, swaps 1", run.stdout)
            self.assertIn("Physical placement, bytes", run.stderr)
            self.assertIn("global STRP ranking prefix", run.stderr)
            geometry, _ = read_profile(profile)
            binary.write_bytes(record(0, 0)[:-1])
            with self.assertRaisesRegex(ValueError, "truncated routing record"):
                read_legacy(binary, geometry)

    def test_shipped_profiles_keep_their_own_geometry(self):
        for file in ("expert-profile.bin", "qwen4_strp_ranks.bin"):
            with self.subTest(file=file):
                geometry, ranking = read_profile(TOOLS.parent / "data" / file)
                self.assertEqual(len(ranking), sum(geometry.experts))
        self.assertNotEqual(read_profile(TOOLS.parent / "data" / "expert-profile.bin")[0].experts,
                            read_profile(TOOLS.parent / "data" / "qwen4_strp_ranks.bin")[0].experts)


if __name__ == "__main__":
    unittest.main()
