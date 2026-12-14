# Offline expert-cache replay

Run the tool locally with Python 3.10 or later. It reads files and writes results without starting an engine.

```sh
python3 -I terminal/tools/replay_cache_policy.py ROUTES.bin PROFILE.bin SLOTS --every 4 --decay 0.7
python3 -I terminal/tools/replay_cache_policy.py detailed terminal/tools/testdata/cache-replay-strata.jsonl \
    --verify --svg coverage.svg > coverage.json
python3 -m unittest discover -s terminal/tools -p test_replay_cache_policy.py
```

The first command still accepts `--swaps`, `--margin` and `--mincand`. It reads the geometry from the STRP header
and accepts a different top-k in each record. Its starting set is a single global prefix of the STRP ranking.
Engines place experts by layer, stage and available tier space. The legacy command infers a window when the layer number falls and reports how
many incomplete windows it discarded. A single-layer dump has no such boundary. Use the detailed format
for loop visits, partial forwards, speculative work, and actual slot and byte accounting.

## Detailed input

`strata-cache-replay` version 1 is the replay adapter's JSON Lines format. The expert-use recorder can emit this
envelope or convert its records to it. The envelope carries the initial placement and effective policy settings,
ordered route and dispatch records, movement and readiness, and commit and capacity boundaries. Each physical body
is `[layer, expert]` or `[layer, expert, "representation"]`. Representations have independent identity and can
have different sizes. Record which representation a dispatch used.

The first line has `type: "header"`, `format: "strata-cache-replay"`, `version: 1` and `dropped_records: 0`.
It also contains these fields.

| Field | Contents |
| --- | --- |
| `engine` | `strata`, `strata-fill`, `inkling`, `tess`, `hy4`, `ornith` or `comet`. Comet refers to the reference cache. |
| `geometry.experts` | Expert count for each layer, including zero for dense layers. IDs are zero-based. |
| `bodies` | Each body's `id`, exact payload `bytes`, optional minimum `allocation_bytes` including alignment, optional layout `class`, optional list of eligible `pools`, and optional `saved_ns` map by tier for the time-based comparison. |
| `tiers` | Physical `id` and `kind` of each card and RAM tier. Use distinct IDs for different RAM pools if reporting them separately. |
| `pools` | Arena `id`, `tier`, `role`, and ordered `slots`. Roles are `static`, `backing`, `primary`, `peer`, `adaptive` and `cold`. Optional `overhead_bytes` accounts for fixed arena storage such as tables, zero slots, or alignment tails. |
| `slots` | A body ID, null for an empty slot, or an object with `body`, `bytes`, `layer`, `class`, `active`, `pinned`, and `pending`. A slot with `pending` has the incoming body ID and no ready body. Omit unset fields. Set `pinned` for an immovable body. A pool can supply defaults for `slot_bytes`, `layer` and `class`, and a `layers` allowlist. |
| `settings` | Effective policy settings and initial counters. Defaults follow the modeled source paths. Capture overrides, scores and outstanding state at the same boundary as the slot owners. |
| `rankings` | Optional `fixed` and `learned` placement lists in decreasing priority. With `learned`, supply a `session` ID for evaluation and a list `learned_sessions` for training. The reader checks for overlapping IDs. Keep records from different requests of the same training session on the training side. |
| `first_seq` | Optional first event sequence number. If supplied, every subsequent event needs the next `seq`. |

Use one event per line in causal dispatch order. Preserve the recorder's monotonic `timestamp_ns`, `request`,
`sequence`, `device`, `stage`, `position`, `visit`, `chunk`, `window` and `branch` as applicable. A route
is one cache decision unit for one layer and visit. The optional fields label recorded work. Policy boundaries and
ready events control visibility.

| Event | Required data and behavior |
| --- | --- |
| `route` | `phase` is `prompt`, `decode`, `draft` or `verify`. Supply `layer` and ordered `rows`. Each row contains expert indices or full body IDs. Optional parallel `weights` preserve router weights. `ledger: "ignore"` keeps actual routed work in coverage while skipping an engine counter update. Set it where that fused path does not update the engine policy. |
| `dispatch` | Optional observed `executor`, `source` and `assignments`. Reported as observed execution data separately from cache residency. Include the relevant route identifiers when the recorder has them. |
| `round` | A decision boundary called by the engine. Supply it even for a round with zero moves. Engine-specific fields can override the cap or indicate why a round was skipped. |
| `step` | Supply `rows` for an Inkling/Tess snapshot or Hy4 decay step. Emit the engine's actual step boundaries. |
| `ready` | Give a `pool` and `slot`, or a `slots` array of those objects if the engine publishes a batch of completions together. For a Hy4 poll inside candidate selection, give slot IDs in the route's `ready_after_scoring` instead. |
| `capacity` | Supply `pool`, changed `slots` by index, and their new `active` state. A loan or reclaim evicts the affected bodies. Regrowth makes the slots available for fills. |
| `movement` | A recorded movement that replay does not choose, such as a loan refill or asynchronous prefetch. Supply `source`, `destination`, `reason` and real `bytes`. Optional `body`, `late`, `unused`, and lifecycle timestamps preserve provenance. To update placement, supply `pool`, `slot` and either `install` for an immediately visible body or `pending` for an asynchronous copy. A matching `ready` publishes a pending body. Use `install: null` for an eviction alone. `shared: true` includes the traffic in comparison totals. Use `expect` or trailer totals to check modeled admissions. |
| `cold_job` | An observed cold-store dispatch that the replay divides into reads and slot updates. For `mode: "hy4"`, supply `pool`, distinct eligible `keys` and, for prompt subblocks, ordered `rows` of full body IDs for prompt-end scoring. For `mode: "inkling"`, supply ordered `chunks` of full body IDs and `read_bytes` as pairs of body ID and aligned storage read length. Both accept `locked_slots` for externally pinned slots. Emit one record per Hy4 subblock or Inkling staging sequence. This event adds movement, not routed assignments. |
| `commit` | Supply optional `committed_rows` and `rejected_rows` counters. For deferred Ornith routes, set `ledger: "commit"` on the route and give it a unique `dispatch` ID. The commit supplies `kept` pairs of dispatch ID and selected row indices. Include an empty list for a fully rejected dispatch. |

The last line has `type: "end"`, `complete: true`, `dropped_records: 0`, and the recorder's independent
`events` and `assignments` totals. A truncation, dropped record, assignment mismatch or unresolved deferred Ornith
route fails the replay. A recorder should also validate its own coverage of execution paths and full-row routing
counts. Envelope validation cannot find a route that the recorder and its totals both missed.

### Engine state

#### Initial snapshot for T17

Take placement and counters at the same causal boundary, before the first recorded route. For a cold capture,
take the state after the startup fills have been published. If warm-up ran before recording, take the live state
at the recording boundary and include pending operations and their later ready events. Use the actual owners and
capacity from the following publication points.

| Engine | Snapshot point |
| --- | --- |
| Strata and Strata fill-only | In `generate.cpp`, after the [primary profile fill](../engine/src/program/generate.cpp#L10604), [stage fills](../engine/src/program/generate.cpp#L10796) and [peer and remote initialization](../engine/src/program/generate.cpp#L11039). When a RAM complement is active, wait for the successful [`pin_cache_complement` call](../engine/src/program/generate.cpp#L12906) or its fallback. [`make_cache_complement_plan`](../engine/src/core/expert_source.cpp#L4054) precedes budget cuts and loan reservations, so capture the final RAM map. With fill-only and an empty start record the constructed empty slots. |
| Inkling and Tess (CUDA) | After `tier_plan` and `tier_alloc` establish the class owners, the loader copies the bodies and publishes the tables. Take the snapshot after that publication in [`ink_runner.cuh` for the native loader](../engine/src/inkling2/cuda/ink_runner.cuh#L1370) or [the alternate loader](../engine/src/inkling2/cuda/ink_runner.cuh#L2483). Include the actual legacy promotion ring when selected, and any cold-store slots and ticks. |
| Hy4 | After [`Runner::vcache_init`](../engine/src/hy4flash/run/hy4_graph.hip.h#L717) synchronizes the startup copies and uploads `d_experts`. Capture `vslots`, `vram_flag`, `vscore` and the effective size of the arena, with the live RAM and cold stores. If later startup work releases slots, take the snapshot after that change. |
| Ornith | At the end of [`place_experts`](../engine/src/qwen35/q36_engine.cu#L4529), after [`open_peer_tier`](../engine/src/qwen35/q36_engine.cu#L4392) and the primary slot-table uploads. Capture each layer's `hy` owners and scores, the peer owners and the host backing. |
| Comet reference | At the end of `llama_moe_cache::impl::impl` in the reference `src/llama-moe-cache.cpp` (lines 586–608), once the allocated group slot maps have been initialized. A cold capture starts with empty cache slots. A warm capture needs their live owners, class order, clocks and CPU carry. |

- Main Strata reads the actual GPU slot table and RAM complement in the snapshot. Roles `primary` and `peer`
  distinguish stage-local adaptive slots and peer slots. Set `remote_opt: true` in the relevant peer pool for the
  remote helper's earlier round. Supply effective `swaps`, `margin` and `decay`. A round can supply `max_swaps`,
  `blocked` body IDs for fetch/pinning restrictions, and `layer_order: true` for layered publication. Set
  `ram_exchange` and `exchange_slots` for a complement. `exchange_pool` selects the exact RAM complement pool
  when several RAM copies are tracked. Copies stay pending by default. Give `settings.pending_exchanges` entries
  with `pool`, `slot`, `ram_pool`, `ram_slot` and `out` for captured in-flight exchanges. A round recorded after a
  usage snapshot took place can use `snapshot_taken: true` if earlier pending moves still block it.
  The model picks blocking rounds. For `--adapt-async` or the automatic switch, record the effective cap and
  the actual submissions as `movement` with `pending`, followed by `ready`. The async path caps non-arena
  rounds at `min(adapt_swaps, 192)` and can drop a chosen swap when its slot has moved since the snapshot
  ([cap](../engine/src/program/generate.cpp#L16555), [stale-slot check](../engine/src/program/generate.cpp#L16807)).
  Use `mode: "observed"` on an async round so replay uses those events for placements. Set
  `snapshot_taken: true` on that round when the engine decayed the live ledger. Capture the RAM
  copyback and publication events too if the path exchanges bodies. Use `ledger: "ignore"` on routes outside the
  [`expert_pool_dispatch_multi` increments](../engine/src/core/expert_source.cpp#L5544) when they leave the
  adaptive ledger untouched.
- Inkling and Tess use one `adaptive` pool per measured size class, with the class's effective `swaps`.
  The class size is the effective expert payload passed to `tier_plan`, rounded up to 256 bytes.
  Use the rounded `slot_bytes` even for empty slots. A layout label is optional.
  Preserve the size-class slot order so shrink and regrow address the same slots. The state can include
  `scores`, `round_rows`, `ink_device`, `ink_previous_snapshot`, `ink_batch`, `ink_snapshot`, `ink_snapshot_age`
  and `ink_rows_since`. Score and counter arrays use pairs of body ID and value. Set `ledger: "batch"` for
  host batch accounting. The legacy promotion path uses `ink_legacy: true` and recorded `wants` at a promotion
  step. Cold pool specs can supply the initial LRU `ticks` in slot order. For legacy SSD-backed promotion,
  record the [`demand_wait` fill and the optional GPU copyback](../engine/src/inkling2/cuda/ink_hybrid.cuh#L2496)
  as `movement` events with the affected cold pool, slot, final body and actual bytes. Put those updates
  in causal order around the promotion step. For a warm `demand_wait` touch, emit an Inkling `cold_job` with
  one chunk containing that body and an empty `read_bytes` list. When a copyback transfers bytes without
  changing the ring, omit `install`. The modeled admission covers the upload from scratch to the card.
- Hy4 takes the actual static, adaptive, RAM and cold placement. Give the effective `small_cache`, `frozen`,
  `swaps`, and `decay` for the adaptive arena. Supply initial `scores` or `hy4_ranks` as body-value pairs.
  A warm capture can supply `hy4_steps`, `hy4_inverse_scale` and `hy4_cursor`. Supply `scratch` on decode routes
  where the miss-sharing path already staged bodies. An H2D promotion is pending by default. A scratch promotion
  is ready for subsequent work. For a warm promotion ring use pending slot owners and the real ready boundaries.
  Use `ledger: "ignore"` when the prompt path bypasses scoring, including `pf_use_gather(T)` in
  [the CPU-tail path](../engine/src/hy4flash/run/hy4_graph.hip.h#L2634). Set `ledger: "prompt-unconditional"`
  for [the host-index path without the CPU pass](../engine/src/hy4flash/run/hy4_graph.hip.h#L2622), which adds
  usage even when the arena is frozen.
- Ornith uses actual primary index placement and the ranked peer complement. Use slot `layer` for every primary
  and peer slot. Record `mode: "primary"`, `"peer"` or `"both"` at boundaries. The peer uses the score ledger left
  by the primary round. Supply any effective `peer_swaps`, `peer_swap_bytes`, `fixed_primary` and `fixed_peer`.
- Comet uses one `adaptive` pool per reference layout group. Supply the layer list, slot owners, slot order within
  LRU classes (`slot_order`), and the starting `crf`, `last_use`, `clock` and `cpu_carry` for a warm snapshot.
  The fixed-point `cpu_share_q` and `zero_slots` are per pool. Give `has_cpu` at a lookup and
  `cache_lookup: false` for observed bypasses. The reference `MCT1` stream omits bypasses and full placement
  metadata. Adapt its recorded lookups together with captured state for a cache-only diagnostic. CRF uses
  float32 arithmetic in the reference, including its platform's `exp2f`. Replay rounds the exponent and
  decay to float32. A library rounding difference near a class boundary can change the victim.

## Reading the results

The JSON contains one point per policy, capacity and tier. Coverage samples **ready physical bodies before dispatch**.
A body can contribute to multiple tier curves. The combined curve counts a routed assignment only once. If several
RAM tiers are named, `all RAM` is their union. `assignment_byte_coverage` weights each assignment by its payload
size. Distinct invocations count each body once per dispatch. The demand section also gives count-ranked body
coverage thresholds by phase, layer and visit. These thresholds describe the input demand in hindsight.

Capacity points take a prefix of each pool's physical slots at the requested fraction of its provisioned
slot bytes. Fixed overhead still counts. The initial active slots set the plotted bytes, and later loans and
regrowth follow the trace. Use `--independent` for per-tier sweeps with the other tiers held at full capacity.
The combined curve still scales the hierarchy together. The SVG uses a logarithmic byte axis and the JSON
retains zero-capacity points. Slot-prefix sweeps retain the captured settings. A new engine launch at a different
memory budget could choose a different layout or cadence.

`initial` freezes load-time ranking choices. `fixed` and `learned` seed ranked layouts in legal slots.
`prompt` uses that request's observed prompt counts once a comparison boundary sets `prompt_ready: true`.
`lru`, `frequency`, and `decayed-frequency` use the recorded history at a boundary. Set `--decays` for
different time scales. `schedule` uses per-visit history and the comparison boundary's forecast `schedule`
as an ordered list of `[layer, visit]` pairs. `dynamic` lets movable classes and layers share each card's
byte budget while preserving body eligibility and static placements. `time-per-byte` ranks by observed
frequency times the supplied exposed-time saving, divided by allocated bytes.

Use a `compare` object on a decision boundary with `max_admissions` and `max_bytes` to describe the common
comparison budget. By default, recorded rounds offer a comparison boundary. Set `compare: false` to suppress it.
Alternative policies have immediate copy visibility and use the explicitly supplied opportunities and movement caps.
When comparing counterfactuals, specify equivalent repeat opportunities and limits and interpret timing
differences with the engine. `future-heuristic` ranks by next recorded use with the same comparison caps and
eligibility. `future-exact` enumerates reachable resident sets for a small, constant-capacity, equal-sized,
single mutable card pool. It maximizes assignment hits on that card under the declared comparison opportunities
and byte and admission caps. The JSON reports when a comparison lacks its required inputs or falls outside
the exact solver's limits. Use `--policies` and `--scales 1` to narrow long runs.

`future_card_bounds` gives a separate upper bound on assignment hits and coverage for each card and capacity.
It counts demand between comparison opportunities and recorded changes that can affect residency. With equal
allocations it adds the largest demand counts that fit in the card's usable slot bytes. With unequal sizes it
allows buying a fraction of the last body in hits-per-byte order and rounds the hit bound down to an integer.
The relaxation ignores slot eligibility, starting placement and movement costs.
The bound applies to the comparison policies at their declared cadence. Engine paths that admit between those
boundaries can change residency more often. Use `detailed TRACE --bounds-only` to calculate the bounds
without running the replay policies.

## Validation and limits

Attach independent observed ordered decisions as an event's `expect` list and aggregate counters as the trailer's
`expect` object. The included [fixture](../terminal/tools/testdata/cache-replay-strata.jsonl) shows both.
Use `--verify` to require both decisions and a `modeled_body_bytes` checkpoint. `recorded_movement_bytes`
accounts for externally supplied movement. Their sum is `movement_bytes`. These are logical expert-body or
specified storage-read bytes. Capture control-table uploads, implicit reads, allocator padding, OS readahead,
bus-level transactions and other unrelated traffic separately. Use `--decisions` to inspect event-level output.
A byte tolerance applies per checked byte count and defaults to exact equality. To allow a difference, supply
`--tolerance-reason` with `--byte-tolerance`. Decision identity and order always require exact equality.

Several C++ orderings leave equal-score candidates or victims unordered. Replay uses a stable expert or slot
order in those cases. A different tied choice can change later hit rates, so there is no defensible fixed byte
tolerance for such a divergence. The recorder needs the effective decision ordering or a separately justified
tie-aware comparison. The same applies to missing counter deltas, graph eligibility, and ready events. Capture
actual prompt-loan boundaries, cold subblocks, executor choice, asynchronous prefetches, failed reads, and scratch
refills. Replay uses them as causal inputs where the source makes them depend on allocation, scheduling, I/O or
hardware. Byte comparison does not test the original model's arithmetic, kernels, overlap, or elapsed time.

The JSONL fixture checks self-consistency through the format, CLI and verification code. The policy tests use
known outcomes from the Inkling C++ tests and hand-derived engine cases. Real engine parity requires a complete
expert-use capture with independent movement counters, an initial placement snapshot, and copy-ready events.
