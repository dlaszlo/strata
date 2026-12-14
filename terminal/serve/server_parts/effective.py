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


def observe_settings(info, ready, native, log_text, protocol, log_path, protocol_path, native_path):
    from serve.server_parts.engines import parse_engine_stage_line

    values, allocations = {}, []
    info_refs, ready_ref = {}, protocol_path
    for lineno, line in enumerate(protocol, 1):
        ref = f"{protocol_path}:{lineno}"
        if line.startswith("INFO "):
            info_refs.update((pair.partition("=")[0], ref) for pair in line.split()[1:])
        elif line.startswith("READY"):
            ready_ref = ref

    def put(feature, value, evidence, reason="native_reported", *, eligible=None, detail=None):
        values[feature] = {"effective": value, "eligible": eligible, "executed": None,
                           "reason_code": reason, "detail": detail, "evidence": [evidence]}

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
        if line.startswith("[load] multi-GPU experts"):
            per_device = {f"CUDA{gpu}": int(count) for gpu, count in re.findall(r"GPU(\d+)=(\d+)/", line)}
            if per_device:
                put("placement.expert_counts", per_device, evidence)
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

    if retry and "prefill.chunk_tokens" in values:
        values["prefill.chunk_tokens"]["reason_code"] = "workspace_allocation_retry"
        values["prefill.chunk_tokens"]["evidence"].append(retry)
    if ready and placement is not None:
        for tier in ("gpu_tokens", "host_tokens"):
            put(f"kv.{tier}", placement[tier], placement["evidence"], eligible=True)
    return values, allocations
