"""Interpret native configuration evidence from one engine start."""
import re


def argument(args, *flags):
    # This is a view of the written options. Native INFO/READY owns the effective values.
    for i in range(len(args) - 1, -1, -1):
        flag, sep, value = str(args[i]).partition("=")
        if flag in flags:
            if sep:
                return value
            return args[i + 1] if i + 1 < len(args) else None
    return None


def number(value):
    if isinstance(value, str) and value.isdecimal():
        return int(value)
    return value


def named_settings(args, cfg=None, env=None):
    cfg = cfg or {}
    grow = next((flag == "--kv-grow" for flag in reversed(args)
                 if flag in ("--kv-grow", "--no-kv-grow")), None)
    if env is not None and (grow_env := str(env.get("STRATA_KV_GROW", ""))):
        grow = grow_env[0] != "0"
    return {
        "prefill.chunk_tokens": number(argument(args, "--chunk", "--prefill")),
        "kv.grow": grow,
        "kv.format": argument(args, "--kv"),
        "context.tokens": number(argument(args, "--max-context", "--max-ctx", "--context")),
        "batch.slots": cfg.get("parallel", number(argument(args, "--batch", "--slots", "--parallel"))),
        "drafting": cfg.get("drafting") or argument(args, "--draft") or ("mtp" if "--mtp" in args else None),
    }


# Each match supplies an engine ordinal and a count, including explicit zeros.
EXPERT_PLACEMENT_LINES = (
    ("strata generate: layer split: ", r"CUDA(\d+) runs layers \d+-\d+, expert cache (\d+) slots \("),
    ("strata generate: CUDA", r"CUDA(\d+): (\d+) additional experts, .* results return through pinned host rows$"),
    ("strata generate: peer GPU ", r"peer GPU (\d+): (\d+) experts, .*; with the primary's "),
    ("[load] multi-GPU experts ", r"\bGPU(\d+)=(\d+)/"),
    ("[InkCUDA] Loaded ", r" GPU(\d+)\(L\d+\.\.\d+,(\d+)exp\)"),
    ("strata-q36: CUDA", r"CUDA(\d+): (\d+) experts, .* GiB on the second card \("),
    ("strata-q36: expert split: ", r", \d+ on card (\d+) \((\d+) pairs,"),
    ("strata-q36: tier: ", r", card (\d+) \d+ per layer \([^,]*, (\d+) pairs\); P2P "),
)


def _expert_placement(line: str, primary: str) -> list[tuple[str, int]]:
    for prefix, pattern in EXPERT_PLACEMENT_LINES:
        if line.startswith(prefix) and (pairs := re.findall(pattern, line)):
            return [(gpu, int(count)) for gpu, count in pairs]
    if match := re.fullmatch(r"strata generate: expert cache (\d+) slots, .* GiB of VRAM; policy is", line):
        return [(primary, int(match[1]))]
    if match := re.match(r"\[load\] experts 4-tier: (\d+) static VRAM \([^)]*\) \+ (\d+) adaptive VRAM slots ", line):
        return [(primary, int(match[1]) + int(match[2]))]
    if line.startswith("[InkCUDA] Loaded ") and (match := re.search(r", experts=(\d+) VRAM / \d+ host \(", line)):
        # The native .strata load on one card names no ordinal: it is the primary.
        return [(primary, int(match[1]))]
    if line.startswith("[InkCUDA] Loaded ") and (match := re.search(
            r", experts=(\d+) GPU(\d+) \+ (\d+) GPU(-?\d+) / \d+ host \(", line)):
        count, gpu, peer_count, peer_gpu = match.groups()
        # A one-card load through this path uses GPU-1 for the absent peer.
        counts = [(gpu, int(count))]
        if peer_gpu != "-1":
            counts.append((peer_gpu, int(peer_count)))
        return counts
    if match := re.fullmatch(r"strata-q36: CUDA(\d+): card 0 holds every (?:main layer's )?expert"
                             r"(?: \(the tier serves main layers only\))?, nothing to place on the second card", line):
        return [(match[1], 0)]
    if match := re.fullmatch(r"\[load\] peer GPU(\d+) free .*; placing 0 experts on GPU\1", line):
        return [(match[1], 0)]
    if re.fullmatch(r"\[load\] low-VRAM GPU .*: trunk .* in pinned mapped host RAM -> 0 VRAM expert slots", line):
        return [(primary, 0)]
    return []


def device_expert_counts(engine):
    """Routed experts per card as the engine reports them (device_experts_<n>, strata-inkling and the qwen35moe engine
    in a measured run): {ordinal: count}, explicit zeros included."""
    counts = {}
    for key, value in engine.items():
        if match := re.fullmatch(r"device_experts_(\d+)", str(key)):
            value = number(value)
            if type(value) is int and value >= 0:
                counts[int(match[1])] = value
    return counts


def observe_settings(info, ready, native, log_text, protocol, log_path, protocol_path, native_path):
    from serve.server_parts.engines import parse_device_stages, parse_engine_stage_line

    values, allocations = {}, []
    info_refs, ready_ref, q36_slots = {}, protocol_path, None
    for lineno, line in enumerate(protocol, 1):
        ref = f"{protocol_path}:{lineno}"
        if line.startswith("INFO "):
            info_refs.update((pair.partition("=")[0], ref) for pair in line.split()[1:])
            if match := re.fullmatch(r"INFO expert_slots=(\d+) experts=\d+ expert_cache_mib=\d+", line.strip()):
                # Qwen3.6 reports the primary's main-layer slots in this exact INFO line.
                q36_slots = (int(match[1]), ref)
        elif line.startswith("READY"):
            ready_ref = ref

    def put(feature, value, evidence, reason="native_reported", *, eligible=None, detail=None):
        values[feature] = {"effective": value, "eligible": eligible, "executed": None,
                           "reason_code": reason, "detail": detail,
                           "evidence": evidence if isinstance(evidence, list) else [evidence]}

    def reported(feature, *keys):
        for key in keys:
            if key in info:
                put(feature, info[key], info_refs.get(key, protocol_path))
                return

    native_drafter = None
    if native:
        for group in ("engine", "budgets"):
            for key, value in native[group].items():
                put(f"native.{group}.{key}", value, native_path)
        for path in native["paths"]:
            selected = path["selected"]
            put(f"native.path.{path['area']}.{path['name']}", selected, native_path,
                "native_selected" if selected else "native_declined", eligible=selected,
                detail=path.get("reason"))
            if (path["area"], path["name"]) == ("kv", "grow"):
                values["kv.grow"] = dict(values["native.path.kv.grow"])
        budgets, engine = native["budgets"], native["engine"]
        if "prefill_chunk_cap" in budgets:
            put("prefill.chunk_tokens", budgets["prefill_chunk_cap"], native_path)
        if "kv_format" in engine:
            put("kv.format", engine["kv_format"], native_path)
        if "batch_slots" in budgets:
            put("batch.slots", budgets["batch_slots"], native_path)
        if (native_drafter := engine.get("effective_drafter")) is not None:
            put("drafting", native_drafter, native_path, eligible=native_drafter != "off")
        elif engine.get("drafter") == "mtp":
            put("drafting", "mtp", native_path)
    reported("prefill.chunk_tokens", "chunk", "prefill_cap", "prefill_chunk_cap", "prompt_chunk")
    reported("kv.format", "kv_dtype", "kv")
    reported("batch.slots", "batch_slots")
    draft_key = "drafting" if "drafting" in info else "drafter"
    draft = info.get(draft_key)
    if native_drafter is None and draft in ("dflash2", "dspark", "mtp", "dfly", "dfly2", "lookup", "none", "off"):
        draft = {"dspark": "dflash2", "none": "off"}.get(draft, draft)
        put("drafting", draft, info_refs.get(draft_key, protocol_path), eligible=draft != "off")
    if ready and "max_context" in ready:
        put("context.tokens", ready["max_context"], ready_ref)
    vision = ready is not None and "vision_reader" in ready
    if vision and ready["vision_reader"] is not None:
        put("vision.reader", ready["vision_reader"], ready_ref)
    elif info.get("vision_reader") in ("gpu", "cpu"):
        reported("vision.device", "vision_reader")

    engine_info = {**info, **(native or {}).get("engine", {})}
    primary = next((match[1] for key, stage in engine_info.items() if stage in (0, "0")
                    and (match := re.fullmatch(r"device_stage_(\d+)", key))), "0")
    experts = {}
    retry = placement = None
    for lineno, line in enumerate(log_text.splitlines(), 1):
        evidence = f"{log_path}:{lineno}"
        if vision:
            if line.startswith("strata-vision: own tower ") and (match := re.search(r", on the (CPU|GPU)\b", line)):
                put("vision.device", match[1].lower(), evidence)
            continue
        if line.startswith("[cublas-pf]"):
            if " cuBLAS enabled" in line:
                put("prefill.cublas", True, evidence, eligible=True)
            elif "disabled" in line:
                put("prefill.cublas", False, evidence, eligible=False)
        if match := re.fullmatch(r"strata generate: primary device from STRATA_PRIMARY_DEVICE: CUDA(\d+)", line):
            primary = match[1]
        for gpu, count in _expert_placement(line, primary):
            experts[f"CUDA{gpu}"] = (count, evidence)
        stage_plan = parse_engine_stage_line(line.removesuffix(" (overlapped: STRATA_SPLIT_OVERLAP=1)"))
        if stage_plan:
            put("placement.stages", stage_plan, evidence)
        if found := re.search(r"global KV = (\d+) VRAM \+ (\d+) mapped host tokens", line):
            gpu, host = map(int, found.groups())
            placement = {"gpu_tokens": gpu, "host_tokens": host, "evidence": evidence}
            allocations.append(placement)
        elif found := re.search(r"working buffers at chunk (\d+).*retrying with chunk (\d+)", line):
            before, after = map(int, found.groups())
            retry = evidence
            allocations.append({"chunk_tokens": before, "retry_chunk_tokens": after, "evidence": evidence})
            placement = None
        elif found := re.search(r"\[InkCUDA\] memory: .*\(max_batch=(\d+)\)", line):
            put("prefill.chunk_tokens", int(found[1]), evidence,
                "workspace_allocation_retry" if retry else "native_reported", eligible=True)
        if "--kv-grow is off" in line:
            put("kv.grow", False, evidence, "native_declined", eligible=False, detail=line)
        elif "elastic K/V:" in line and "cells in VRAM" in line:
            put("kv.grow", True, evidence, eligible=True)
        if "K / V cache --kv fp8 (int8)" in line:
            put("kv.format", "scaled_int8", evidence, "representation_alias")
        if native_drafter is None:
            if "DFlash2 drafter on (" in line:
                put("drafting", "dflash2", evidence, eligible=True)
            elif (("MTP block loaded" in line or "strata mtp: draft layer loaded" in line)
                  and values.get("drafting", {}).get("effective") not in ("dflash2", "dfly", "dfly2")):
                put("drafting", "mtp", evidence, eligible=True)

    if not vision:
        # An engine that reports its cards itself wins over its log lines: its count is the card's share at READY,
        # 0 for a card that was asked for and does no work (a peer tier whose compute share could not start).
        for gpu, count in device_expert_counts(engine_info).items():
            experts[f"CUDA{gpu}"] = (count, info_refs.get(f"device_experts_{gpu}", native_path or protocol_path))
        if "placement.stages" not in values and (stage_plan := parse_device_stages(engine_info)):
            put("placement.stages", stage_plan, list(dict.fromkeys(
                info_refs.get(f"device_layers_{row['engine_ordinal']}", native_path or protocol_path) for row in stage_plan)))
        # The startup manifest's total combines multiple caches and omits the peer tier.
        # The primary count also covers an empty cache, which emits no allocation line.
        primary_slots = (native or {}).get("budgets", {}).get("expert_slots_primary")
        if type(primary_slots) is int and primary_slots >= 0:
            experts.setdefault(f"CUDA{primary}", (primary_slots, native_path))
        elif type(info.get("expert_slots_primary")) is int and info["expert_slots_primary"] >= 0:
            experts.setdefault(f"CUDA{primary}", (info["expert_slots_primary"],
                                                   info_refs.get("expert_slots_primary", protocol_path)))
        elif q36_slots is not None:
            experts.setdefault("CUDA0", q36_slots)
    if experts:
        counts = {gpu: count for gpu, (count, _) in experts.items()}
        evidence = list(dict.fromkeys(ref for _, ref in experts.values()))
        put("placement.expert_counts", counts, evidence)
    if retry and "prefill.chunk_tokens" in values:
        values["prefill.chunk_tokens"]["reason_code"] = "workspace_allocation_retry"
        values["prefill.chunk_tokens"]["evidence"].append(retry)
    if ready and placement is not None:
        for tier in ("gpu_tokens", "host_tokens"):
            put(f"kv.{tier}", placement[tier], placement["evidence"], eligible=True)
    return values, allocations
