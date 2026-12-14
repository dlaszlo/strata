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

## Native Inkling and Tess captures

The CUDA Inkling engine writes the same versioned expert-use stream for Inkling SQ-20 and Tess NVFP4.
Set `STRATA_EXPERT_RECORD` to an output file. The default mode is `counters`.
Set `STRATA_EXPERT_RECORD_MODE=detailed` to also keep ordered routes and movement records.
Leave `STRATA_EXPERT_RECORD` unset for measurement with recording disabled.

```sh
python3 -I terminal/tools/replay_cache_policy.py check expert-use.jsonl
python3 -I terminal/tools/replay_cache_policy.py detailed expert-use.jsonl --policies engine --scales 1
```

The first command checks either mode. The second requires a detailed capture.
It reconstructs observed card and RAM placement at full capacity by applying recorded publications.
The native report also gives distinct body counts and bytes per verification window and overlap between
consecutive prompt chunks of a request.

**Follow-up: native Inkling policy replay qualification.** Capture independently checkable wants and decisions
at policy rounds, route ledger mode, and the cold ring's ordered submit, completion, use and replacement events.
Use those records to qualify `--verify`, alternative policies, capacity sweeps, future-informed bounds and
cross-session comparisons. Applying captured publications tests residency accounting. Independent policy
qualification requires enough inputs to predict those publications and traffic before comparing them to the trace.

### Expert-use version 1

Each UTF-8 JSON Lines file starts with a `header` carrying `format: "strata-expert-use"`, `version: 1`,
`mode`, engine and model build, model geometry, effective packed body sizes, initial pools and policy scores.
The geometry lists each physical layer's expert count, top-k and the physical layer executed at each visit.
Both model families use the `inkling` adapter. Each event has a file sequence `seq` and a host monotonic
`timestamp_ns` in nanoseconds. A forward's `sequence` identifies that forward. A route's `chunk` is the first
input chunk it covers. Each row has its own chunk ID, including micro-chunks in the macro and layer-major
prefill paths. `window` is present for a macro or layer-major prefill window or a speculative target forward.
For multi-slot verification, use the window and slot together. The row or movement timestamp and the file
timestamp can differ because transport and publication are asynchronous.

| Record | Contents |
| --- | --- |
| `request_begin`, `request_end` | Native request ID and slot. The end record contains phase row totals in prompt, decode, draft, verify order, partial rows, per-expert counters, and movement totals. CLI benchmarks use `bench-<slot>`. |
| `forward` | Target rows, executed visits, full rows, assignments and tail-dropped picks. Tail drops and reduced passes explain partial work. |
| `route` | Physical layer, visit, stage, GPU ordinal and ordered routes. `row_info` gives each row's request, slot, position, phase, branch and parent. Its parallel `lanes` list gives actual executor and source. Positions and indices are zero-based. `dispatch_ends` gives exclusive row ends for separate MoE dispatches. `chunk_ends` gives the micro-chunk boundaries when they share one dispatch. |
| `draft`, `commit` | Dense drafter rows and zero routed assignments. A commit names the verification window, kept branch indices and committed and rejected target-row counts. A rollback trims the kept path. |
| `step`, `round` | Observed policy cadence and decision boundaries. The matching movement records carry the selected bodies. |
| `movement`, `ready`, `capacity` | Source, destination, reason, bytes, optional body, slot and evicted body, and participating requests. `observed_ns` is the host timestamp where available. `pending` and `ready` give stream-ordered publication. Capacity events report the tier and slots changed. SSD demand records include the cold slot. Prefetch records indicate use, lateness or eviction before use. |

Each per-expert counter is an array containing phase, layer, visit, expert, picks, distinct dispatch invocations,
resident picks, missing picks, resident bytes, missing bytes, an array of lane counts, committed verify picks,
and rejected verify picks. The lane order is card, peer card, GPU reading mapped RAM, GPU staging RAM,
CPU reading RAM, GPU staging from the SSD ring, CPU reading from the SSD ring, unavailable, and GPU copying RAM
inside the graph. Resident means the body was ready on a card when it was selected. Demand bytes are the effective
body payload size times assignments. Movement bytes report body uploads, actual batched bounce-copy size, or
successful aligned SSD demand-read bytes as applicable. Shared movement appears once in the detailed stream and
counts for each request participating in that dispatch.

Request totals for admissions, evictions, loans and refills refer to card pools. RAM backing and the observed
SSD ring have their own admissions and evictions. Replay also reports placement decisions by tier.

Detailed H2D uploads report `submitted_ns`, `ready_ns` and `completed_ns`. A blocking stream marker or
an existing synchronization supplies a host-observed upper bound on completion and body readiness. Device
copies inside a captured graph use the enclosing forward's lower bound on submission and upper bound on
readiness and completion. These are host observations. The corresponding bound flags identify those fields.
SSD demand can also report `consumed_ns`.

The last line is an `end` record with `complete`, `events`, `assignments`, `invalid_rows`, and `dropped_records`.
The dropped count measures producer records, including entire forward packets that could not enter the bounded
queue, and recorded failures. An incomplete trailer, missing sequence, or unexplained count discrepancy fails the
checker. One normal full target row has [E] 48 × 8 = 384 picks. The checker reconciles forward totals with the
per-request histograms. Detailed captures also check the visit schedule, ordered row identities, per-expert kept and rejected picks, distinct dispatch invocations, and movement totals.

The initial snapshot is taken after the loader has published its tables and the startup placement probe has
finished. It includes the static table owners, actual adaptive or legacy ring slot owners, live RAM copies and
the SSD ring's owners, pending bodies and LRU ticks where applicable. The cold ring is marked `snapshot_only`
because background prefetch completion and replacement are outside the causal placement replay. SSD demand and
prefetch observations appear when demand uses a prefetch, or when demand, another prefetch or a copyback evicts it. The capture records these evictions online. Resident unused prefetches at shutdown, route weights, CPU cache prefetch effectiveness and bus-level traffic remain unmeasured.

### Harness run layout

Give each engine launch a unique path such as `traces/expert-use-<launch_id>.jsonl` in its prepared run directory.
Keep the stream beside the harness artifacts. For Inkling text commands sent to a recorder-capable engine, append
` rid=<engine_request_id>` to the `GEN` or `BGEN` head before writing the token list. The accepted form is
`[A-Za-z0-9][A-Za-z0-9_-]{0,127}`. The command's standard token, completion and cancellation messages retain
their ordinary ID rules. `GENERATE` continues to use its positional ID.

The harness should use `getattr(cancel, "_strata_request_id", None)`, the value
`measurement.native_dispatch` writes to `input_dispatched.engine_request_id`. Append the key at both
head builders in the batch generator and at the final head in the direct generator, after any prefill override.
Pass the same head to `native_dispatch`. Guard the addition with `self.inkling_engine` and the measured launch's
recorder capability. Join on native `request`, slot and the launch ID that owns the file. The same request
can produce several legs through yielding or retries. Use native `request_begin.seq` and harness dispatch
order within that join when inspecting those legs. The launch-scoped artifact should carry its path, version,
mode, trailer record count and drop count. Each event writer keeps its own counts.

### GPU qualification

Use local model paths in `SQ20` and `TESS`, the device's CMake CUDA architecture in `CUDA_ARCHS`,
and a quiet card. These commands start standalone CLI benchmarks.

```sh
cmake -S engine -B engine/build/t17-cuda -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DSTRATA_ENABLE_CUDA=ON -DSTRATA_BUILD_TESTS=OFF -DCMAKE_CUDA_ARCHITECTURES="$CUDA_ARCHS"
cmake --build engine/build/t17-cuda --target strata-inkling
bin=engine/build/t17-cuda/src/inkling2/strata-inkling
out=engine/build/t17-qualification
mkdir -p "$out"
unset STRATA_INK_TRACE STRATA_EXPERT_RECORD STRATA_EXPERT_RECORD_MODE
export STRATA_INK_TAIL_SKIP=off STRATA_INK_EXACT=0

for family in sq20 tess; do
  model=$SQ20
  if [ "$family" = tess ]; then model=$TESS; fi
  STRATA_EXPERT_RECORD="$out/$family.jsonl" STRATA_EXPERT_RECORD_MODE=detailed \
    "$bin" --bench --native "$model" --gpu 0 --parallel 1 --max-context 4096 \
    --draft off --prompt-len 256 --gen 64
  python3 -I terminal/tools/replay_cache_policy.py check "$out/$family.jsonl"
  python3 -I terminal/tools/replay_cache_policy.py detailed "$out/$family.jsonl" \
    --policies engine --scales 1 > "$out/$family-replay.json"
done
```

With a full GPU context and no clamping, each check should report [E] 320 full rows, 0 partial rows,
122,880 assignments and 0 drops. Replay should check all 122,880 assignment residency observations.
Repeat with a measured lower `--vram-experts-gb` that causes a RAM spill, then with `STRATA_INK_EXACT=1`
on a configuration that supports device staging. On a two-card qualification run use the known working
`--gpus 2 --layer-split` settings for that model. For an SSD run use a model and configuration supporting
`--ssd-experts`. The latter runs exercise placement and execution paths that the first command may not select.

For speculation use the local compatible drafter in `DRAFTER`. A corpus of token IDs selected for the target
model can be passed in `STRATA_INK_BENCH_CORPUS`.

```sh
STRATA_EXPERT_RECORD="$out/spec.jsonl" STRATA_EXPERT_RECORD_MODE=detailed \
  "$bin" --bench --native "$SQ20" --dspark "$DRAFTER" --gpu 0 --parallel 1 \
  --max-context 4096 --draft on --prompt-len 256 --gen 128
python3 -I terminal/tools/replay_cache_policy.py check "$out/spec.jsonl"
```

Confirm drafting and verification actually ran. Each dense draft block contributes draft rows and zero expert
assignments. Committed plus rejected verification rows should equal the recorded verification rows.
Use a corpus that produces at least one rejection to exercise that check.

For overhead, set `BASE_BIN` to an engine built from `927ac779f` with the same CUDA toolkit, architecture
and release flags. Set `HYBRID_VRAM_GB` to an expert budget that gives the SQ-20 run CPU expert work.
Use the same model, corpus, effective placement, context, chunk size and lane for all three measured modes.
Recording allocates a route buffer per stage and eight pinned readback buffers after placement. For a
48-visit, top-8 stage with capacity 8,704, that is [E] 6,684,672 bytes of device scratch and 53,477,376 bytes of
pinned payload, plus metadata. Discard a timing group if those allocations shift its effective placement.
The loop warms the workload once per binary and reverses the order on alternate runs.

```bash
unset STRATA_EXPERT_RECORD STRATA_EXPERT_RECORD_MODE STRATA_INK_TRACE
export STRATA_INK_EXACT=0 STRATA_INK_TAIL_SKIP=off
for config in sq20 tess sq20-hybrid; do
  model=$SQ20
  spill=()
  if [[ $config == tess ]]; then model=$TESS; fi
  if [[ $config == sq20-hybrid ]]; then spill=(--vram-experts-gb "${HYBRID_VRAM_GB:?}"); fi
  args=(--bench --native "$model" --gpu 0 --parallel 1 --max-context 4096
        --draft off --prompt-len 2048 --gen 512 "${spill[@]}")
  "$BASE_BIN" "${args[@]}" > "$out/$config-base-warm.log" 2>&1
  "$bin" "${args[@]}" > "$out/$config-new-warm.log" 2>&1
  for i in {1..8}; do
    modes=(base off counters)
    if ((i % 2 == 0)); then modes=(counters off base); fi
    for mode in "${modes[@]}"; do
      log="$out/$config-$i-$mode.log"
      timing=(/usr/bin/time -f 'user_s=%U system_s=%S wall_s=%e')
      case $mode in
        base) "${timing[@]}" "$BASE_BIN" "${args[@]}" > "$log" 2>&1 ;;
        off) "${timing[@]}" "$bin" "${args[@]}" > "$log" 2>&1 ;;
        counters)
          capture="$out/$config-$i-counters.jsonl"
          STRATA_EXPERT_RECORD="$capture" STRATA_EXPERT_RECORD_MODE=counters \
            "${timing[@]}" "$bin" "${args[@]}" > "$log" 2>&1
          python3 -I terminal/tools/replay_cache_policy.py check "$capture"
          ;;
      esac
    done
  done
done
```

For each model and each phase, report the median paired time overhead and spread. Use
`100 × (throughput_base / throughput_off − 1)` for the disabled build and
`100 × (throughput_off / throughput_counters − 1)` for the recorder. The ordinary-counter target is below 1%
for both prefill and decode. Report process CPU time with the hybrid pairs. The recorder's packet and CUDA
completion waits block. The drain uses CPU while decoding packets, aggregating counters and writing files.
Time detailed capture separately. For numerical parity, run the direct CLI with `INK_LOGITS_HASH=1` and the
same prompt IDs in both modes. Compare token output and `[logits-hash]` lines.

## Detailed input

`strata-cache-replay` version 1 remains the replay adapter's JSON Lines format for policy verification and fixtures.
This envelope carries the initial placement and effective policy settings,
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

#### Initial snapshots for policy verification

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
