"""Opt-in input evidence for a harness run. Each server owns its event stream."""
from contextvars import ContextVar
from functools import wraps
import hashlib
import json
import mmap
import os
from pathlib import Path
import re
import sys
import subprocess
import threading
import time

import serve.server_parts.buildcheck as buildcheck
from serve.server_parts.core import input_record
from serve.server_parts.effective import named_settings, observe_settings
from serve.server_parts.http_api import split_joined_args
from strata_control import user_args


REQUEST_ID_HEADER = "X-Strata-Measurement-Request-Id"
INPUT_HEADERS = ("Content-Type", "Accept", "OpenAI-Beta", "Anthropic-Version", "Anthropic-Beta")
CLOCK = {"origin": "host_monotonic_unspecified_epoch", "unit": "ns"}
REQUEST_ID = re.compile(r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,127}")
RUN_ID = re.compile(r"[0-9]{8}T[0-9]{6}\.[0-9]{6}Z-[0-9a-f]{32}")
ACTIVE_REQUEST = ContextVar("measurement_request", default=None)
SECRET = re.compile(r"api.?key|access.?token|password|secret|credential|authorization|cookie|attest.?key", re.I)
ENGINE_ENV = re.compile(r"^(STRATA_|FNX_|CUDA_|NVIDIA_|HIP_|HSA_|ROCM_|ROCR_|SYCL_|ONEAPI_|ZE_|OMP_|MKL_|OPENBLAS_|"
                        r"MALLOC_|GGML_|VECLIB_|GOMP_|KMP_|GGUF_|DYLD_|LD_|PATH$|TEMP$|TMP|HF_HUB_OFFLINE$|"
                        r"TRANSFORMERS_OFFLINE$)")


def json_bytes(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")


def setting_snapshot(value):
    if isinstance(value, dict):
        return {key: "<redacted>" if SECRET.search(key) else setting_snapshot(item)
                for key, item in value.items()}
    if isinstance(value, list):
        return [setting_snapshot(item) for item in value]
    if isinstance(value, float) and not (-float("inf") < value < float("inf")):
        return str(value)
    return value


def server_options(argv):
    out, redact_next = [], False
    for arg in argv:
        if redact_next:
            out.append("<redacted>")
        elif arg.startswith("--api-key="):
            out.append("--api-key=<redacted>")
        else:
            out.append(arg)
        redact_next = arg == "--api-key"
    return out


class EventWriteError(OSError):
    pass


def observe(method):
    """Keep late evidence failures out of the serving path."""
    @wraps(method)
    def attempt(self, *args, **kwargs):
        try:
            return method(self, *args, **kwargs)
        except Exception as error:
            if not isinstance(error, EventWriteError):
                self.writer.drop_record()
            try:
                identity = getattr(self, "request_id", getattr(self, "id", None))
                print(f"[strata] measurement {method.__name__} failed for {identity}: {error}",
                      file=sys.stderr, flush=True)
            except OSError:
                pass
    return attempt


def event_envelope(event, sequence, run_id, source, payload, *, monotonic_ns,
                   attempt_id=None, request_id=None, engine_request_id=None,
                   slot=None, pass_index=None, segment_index=None):
    # The harness ships independently. Keep this envelope compatible with bench/dev/runctl.py.
    return {
        "schema_version": 1, "event_id": f"evt-{sequence:07d}", "event": event,
        "sequence": sequence, "run_id": run_id, "attempt_id": attempt_id,
        "request_id": request_id, "engine_request_id": engine_request_id,
        "slot": slot, "pass_index": pass_index, "segment_index": segment_index,
        "monotonic_ns": monotonic_ns, "source": source, "payload": payload,
    }


def run_path(run_dir):
    root = Path(run_dir).absolute()
    seal = root / "SEALED"
    if (root.resolve() != root or root.parent.name != "v1" or not RUN_ID.fullmatch(root.name)
            or not root.is_dir() or seal.exists() or seal.is_symlink()):
        raise ValueError("invalid or sealed measurement run directory")
    plan = root / "plan.json"
    if plan.is_symlink():
        raise ValueError("measurement plan is a symlink")
    if plan.exists() and json.loads(plan.read_bytes()).get("dry_run") is True:
        raise ValueError("cannot launch a measurement server in a dry-run directory")
    return root


def inkling_rid_supported(pid, *, proc=Path("/proc")):
    """Recognize the running Inkling binary with the expert recorder and GEN/BGEN rid parser."""
    # Both strings were introduced by the recorder change. Inspect the running executable so replacing the
    # configured file cannot change the capability of a process that has already started.
    try:
        with (proc / str(pid) / "exe").open("rb") as stream, mmap.mmap(stream.fileno(), 0, access=mmap.ACCESS_READ) as data:
            return data.find(b"STRATA_EXPERT_RECORD\0") >= 0 and data.find(b"bad rid\0") >= 0
    except (OSError, ValueError):
        return False


def conversation_cache_args(run_dir, args, supports):
    """Keep all writable conversation storage owned by the current run."""
    root = run_path(run_dir)
    cache = root / "work" / "conversations"
    if cache.resolve() != cache or not cache.is_dir():
        raise ValueError("measurement requires a private conversation directory")
    state = root / "config" / "conversation-cache.json"
    if state.resolve() != state:
        raise ValueError("unsafe measurement conversation cache receipt")
    mode = json.loads(state.read_bytes())["conversation_cache"] if state.exists() else None
    result = list(args)
    routed = False
    for flag in ("--conversation-spill-dir", "--conversation-cache-dir"):
        if flag in result:
            i = result.index(flag)
            if result.count(flag) > 1 or i + 1 == len(result) or result[i + 1].startswith("--"):
                raise ValueError(f"ambiguous measurement conversation option: {flag}")
            result[i + 1] = str(cache)
            routed = True
        elif supports(flag) and (flag == "--conversation-spill-dir" or mode in ("warm", "restore")):
            result.extend((flag, str(cache)))
            routed = True
    if mode in ("warm", "restore") and not routed:
        raise ValueError("engine has no writable conversation snapshot path")
    return result


def preflight_probe(executable, environment):
    directory = os.environ.get("STRATA_MEASUREMENT_RUN_DIR")
    if not directory:
        return
    run = run_path(directory)
    context_path = run / "config/build-check.json"
    if not context_path.is_file():
        return
    context = json.loads(context_path.read_bytes())
    policy = context["policy"]
    report = buildcheck.check_linkage(executable, policy, toolkit_root=context.get("toolkit_root"),
                                      env=environment, prepared=context.get("initial"))
    if policy is None and any(n.startswith(("libcudart.so", "libcublas.so"))
                              for n in (report["elf"] or {}).get("needed", [])):
        report["reasons"].append(buildcheck.finding("BUILD_POLICY_MISSING", "CUDA probe needs an approved policy"))
    if report["reasons"]:
        refuse_build(run, report["reasons"])
        raise buildcheck.Refused(report)


def refuse_build(run, reasons):
    try:
        with (run / "provenance/runtime-refusal.json").open("xb") as stream:
            stream.write(json_bytes(reasons))
    except FileExistsError:
        pass


class Measurement:
    def __init__(self, run_dir, attempt_id, *, clock=time.monotonic_ns):
        self.run_dir = run_path(run_dir)
        if not REQUEST_ID.fullmatch(attempt_id):
            raise ValueError("invalid measurement attempt ID")
        self.attempt_id = attempt_id
        self.clock = clock
        self.lock = threading.Lock()
        self.sequence = self.dropped = 0
        self.closed = False
        self.capture_sequence = 0
        self.launch_sequence = 0
        self.launches = {}
        self.requested_settings = {}
        context = self.run_dir / "config/build-check.json"
        self.build_context = json.loads(context.read_bytes()) if context.is_file() else None
        self.builds = {}
        self.config_env_keys = set()
        self.seen_requests = set()
        events, traces = self.run_dir / "events", self.run_dir / "traces"
        if any(path.is_symlink() or not path.is_dir() for path in (events, traces)):
            raise ValueError("measurement requires a prepared run directory")
        self.artifacts = traces / "inputs"
        self.artifacts.mkdir(mode=0o700, exist_ok=True)
        if self.artifacts.is_symlink():
            raise ValueError("measurement inputs directory is a symlink")
        name = "engine.jsonl" if attempt_id == "engine-01" else f"{attempt_id}.jsonl"
        self.events = events / name
        with self.events.open("xb"):
            pass
        self.record("measurement_started", {"clock": CLOCK})

    @classmethod
    def from_environment(cls):
        directory = os.environ.get("STRATA_MEASUREMENT_RUN_DIR")
        if directory:
            return cls(directory, os.environ.get("STRATA_MEASUREMENT_ATTEMPT_ID", "engine-01"))
        return None

    def request(self, request_id):
        with self.lock:
            valid = request_id is not None and REQUEST_ID.fullmatch(request_id) and request_id not in self.seen_requests
            if not valid:
                while True:
                    self.capture_sequence += 1
                    capture_id = f"capture-{self.capture_sequence:06d}"
                    if capture_id not in self.seen_requests:
                        break
                reason = "missing" if request_id is None else "invalid_or_duplicate"
                request_id = capture_id
            else:
                reason = "client_header"
            self.seen_requests.add(request_id)
        return MeasurementRequest(self, request_id, reason)

    def record(self, event, payload, **identity):
        with self.lock:
            if self.closed:
                raise EventWriteError("measurement trace already closed")
            try:
                sequence = self.sequence + 1
                row = event_envelope(event, sequence, self.run_dir.name, "strata-server", payload,
                                     monotonic_ns=self.clock(), attempt_id=self.attempt_id, **identity)
                wire = json_bytes(row) + b"\n"
                with self.events.open("ab") as stream:
                    if stream.write(wire) != len(wire):
                        raise OSError("short event write")
            except Exception as error:
                self.dropped += 1
                raise EventWriteError(str(error)) from error
            self.sequence = sequence

    def drop_record(self):
        with self.lock:
            self.dropped += 1

    def close(self):
        with self.lock:
            self.closed = True
            path = self.run_dir / "traces" / f"{self.events.stem}.summary.json"
            with path.open("xb") as stream:
                stream.write(json_bytes({"record_count": self.sequence, "dropped_records": self.dropped}))

    def artifact(self, data, media_type):
        digest = hashlib.sha256(data).hexdigest()
        path = self.artifacts / digest
        with self.lock:
            try:
                with path.open("xb") as stream:
                    stream.write(data)
            except FileExistsError:
                if path.is_symlink() or path.read_bytes() != data:
                    raise ValueError(f"measurement artifact collision: {digest}") from None
        return {"path": path.relative_to(self.run_dir).as_posix(), "sha256": digest,
                "size_bytes": len(data), "media_type": media_type}

    def requested_config(self, cfg, config_bytes, path, argv):
        args, overrides = {"args": cfg.get("args")}, {"args": cfg.get("user_args")}
        split_joined_args(args, announce=False)
        split_joined_args(overrides, announce=False)
        merged = user_args.merge(args["args"], overrides["args"])
        env = {**os.environ, **(cfg.get("env") or {})}
        self.requested_settings = named_settings(merged, cfg, env)
        if isinstance(cfg.get("vision"), dict):
            self.requested_settings["vision.device"] = "gpu" if cfg["vision"].get("gpu") else "cpu"
        self.config_env_keys.update(cfg.get("env") or {})
        plan = self.run_dir / "plan.json"
        self.record("configuration_requested", {
            "config": setting_snapshot(cfg), "argv": server_options(argv), "path": path,
            "sha256": hashlib.sha256(config_bytes).hexdigest() if path else None,
            "intervention": json.loads(plan.read_bytes()).get("intervention") if plan.is_file() else None,
        })

    def normalized_config(self, stage, cfg, **details):
        self.config_env_keys.update(cfg.get("env") or {})
        self.record("configuration_normalized", {"stage": stage, "config": setting_snapshot(cfg),
                                                 **setting_snapshot(details)})

    def preflight(self, exe, cwd=None, env=None, *, role="main"):
        if self.build_context is None:
            return None
        context = self.build_context
        path = (Path(cwd or ".") / exe).resolve()
        policy = context["policy"]
        prepared = self.builds.get(str(path), context.get("initial"))
        report = buildcheck.check_linkage(path, policy if role != "vision" else None,
                                          toolkit_root=context.get("toolkit_root"), env=env, prepared=prepared)
        if (policy is None or role == "vision") and any(
                n.startswith(("libcudart.so", "libcublas.so")) for n in (report["elf"] or {}).get("needed", [])):
            if role == "vision" and policy is not None:
                report = buildcheck.check_linkage(path, policy, toolkit_root=context.get("toolkit_root"),
                                                  env=env, prepared=prepared)
            else:
                report["reasons"].append(buildcheck.finding("BUILD_POLICY_MISSING", "CUDA engine needs an approved policy"))
        if report["reasons"]:
            self.refuse(report["reasons"])
            raise buildcheck.Refused(report)
        self.builds[str(path)] = report
        return report

    def verify_inputs(self, argv, cwd):
        if self.build_context is None:
            return []
        index = json.loads((self.run_dir / "provenance/model-files.json").read_bytes())["files"]
        options = set(self.build_context.get("model_options", ()))
        observed = []
        for i, arg in enumerate(argv):
            flag, equal, value = arg.partition("=")
            if flag not in options:
                continue
            if not equal and (i + 1 == len(argv) or argv[i + 1].startswith("--")):
                if flag == "--vision":
                    continue
                raise ValueError(f"{flag} is missing its input path")
            path = (Path(cwd or ".") / (value if equal else argv[i + 1])).resolve()
            members = ([identity for filename, identity in index.items() if Path(filename).is_relative_to(path)]
                       if path.is_dir() else [index.get(str(path))])
            if not members or any(entry is None for entry in members):
                self.refuse([buildcheck.finding("MODEL_INPUT_UNVERIFIED", f"launch selected an unprepared file: {path}")])
                raise ValueError(f"unprepared model input: {path}")
            for item in members:
                try:
                    unchanged = list(buildcheck.stamp(Path(item["path"]).stat())) == item["stamp"]
                except OSError:
                    unchanged = False
                if not unchanged:
                    self.refuse([buildcheck.finding("MODEL_INPUT_UNVERIFIED", f"prepared file changed: {item['path']}")])
                    raise ValueError(f"prepared model input changed: {item['path']}")
            observed.append({"option": flag, "path": str(path), "sha256": [item["sha256"] for item in members]})
        return observed

    def refuse(self, reasons):
        with self.lock:
            refuse_build(self.run_dir, reasons)

    def launch(self, role, *, reason):
        with self.lock:
            self.launch_sequence += 1
            launch_id = f"{self.attempt_id}-{self.launch_sequence:04d}"
            attempt = LaunchAttempt(self, launch_id, role, reason)
            self.launches[launch_id] = attempt
        return attempt


class LaunchAttempt:
    def __init__(self, writer, launch_id, role, reason):
        self.writer, self.id, self.role, self.reason = writer, launch_id, role, reason
        self.logs = writer.run_dir / "logs"
        if self.logs.is_symlink() or not self.logs.is_dir():
            raise ValueError("measurement requires a private logs directory")
        self.native = self.logs / f"native-{self.id}.json"
        self.reserve(self.native)
        self.raw_stderr = self.logs / f"stderr-{self.id}.log"
        self.argv = []
        self.stdout = []
        self.native_digest = None
        self.native_stamp = None
        self.snapshot_lock = threading.Lock()
        self.draft_counts = True
        self.build = None
        self.loaded = []
        self.runtime_devices = []
        self.pid = None
        self.process_start_id = None

    @staticmethod
    def reserve(path):
        # Native write() uses a sibling temporary file and atomic rename.
        scratch = path.with_name(path.name + ".tmp")
        if scratch.exists() or scratch.is_symlink():
            raise ValueError("native manifest temporary path already exists")
        with path.open("xb"):
            pass

    def environment(self, env):
        return {**(os.environ if env is None else env), "STRATA_MANIFEST": str(self.native),
                "STRATA_MEASURE_STORAGE": "1"}

    def record(self, event, **payload):
        self.writer.record(event, {"launch_id": self.id, "role": self.role, **payload})

    def starting(self, argv, cwd, env, cpus, nice, log, offset, normalized_args, *, pinned=False):
        self.build = self.writer.preflight(argv[0], cwd, env, role=self.role)
        inputs = self.writer.verify_inputs(argv, cwd)
        self.argv, self.log, self.offset, self.env = argv, log, offset, env
        self.normalized_args = normalized_args
        relevant = {key: value for key, value in env.items()
                    if ENGINE_ENV.match(key) or key in self.writer.config_env_keys}
        self.record("engine_launch", reason_code=self.reason, argv=server_options(argv), cwd=os.path.abspath(cwd or "."),
                    environment=setting_snapshot(relevant), cpu_affinity_requested=cpus,
                    cpu_affinity_pinned=pinned, nice=nice, log=log, log_offset=offset,
                    normalized_args=server_options(normalized_args), model_inputs=inputs,
                    build_report=self.writer.artifact(json_bytes(self.build), "application/json") if self.build else None)

    @observe
    def spawned(self, pid):
        cpus = None
        if hasattr(os, "sched_getaffinity"):
            try:
                cpus = sorted(os.sched_getaffinity(pid))
            except OSError:
                pass
        self.pid = pid
        try:
            start = (Path("/proc") / str(pid) / "stat").read_text().rsplit(")", 1)[1].split()[19]
        except (OSError, IndexError):
            start = None
        self.process_start_id = start
        self.record("engine_spawned", pid=pid, cpu_affinity=cpus, process_start_id=start)

    def verify_runtime(self, stage, native=None, info=None, *, proc=Path("/proc")):
        if self.build is None or self.pid is None:
            return
        policy = self.writer.build_context["policy"] if self.build["expected_libraries"] else None
        engine = {**(info or {}), **(native or {}).get("engine", {})}
        devices = buildcheck.runtime_devices(engine, self.argv) or self.runtime_devices
        self.runtime_devices = devices
        reasons = []
        try:
            libraries = buildcheck.loaded_libraries(
                self.pid, self.build["executable"], policy, expected=self.build["expected_libraries"],
                previous=self.loaded, process_start_id=self.process_start_id, proc=proc)
            if policy and policy.get("verify_loaded_libraries"):
                reasons = buildcheck.check_loaded_libraries(libraries, policy, self.build["expected_libraries"])
        except (OSError, ValueError, IndexError, subprocess.SubprocessError) as error:
            libraries = []
            reasons = [buildcheck.finding("LOADED_LIBRARIES_UNVERIFIED", str(error))]
        self.record("runtime_verified", stage=stage, libraries=libraries,
                    devices=devices, status="refused" if reasons else "accepted", reasons=reasons,
                    cuda_compile_version=engine.get("cuda_compile_version"),
                    cuda_runtime_version=engine.get("cuda_runtime_version"))
        self.loaded = libraries
        if reasons:
            self.writer.refuse(reasons)
            raise buildcheck.Refused({"reasons": reasons})

    @observe
    def exited(self, code):
        self.record("engine_exited", exit_code=code)

    def publish(self, filename, data):
        path = self.logs / filename
        with path.open("xb") as stream:
            stream.write(data)
        return path.relative_to(self.writer.run_dir).as_posix()

    @observe
    def finish(self, status, *, info=None, ready=None, stages=(), exit_code=None, detail=None):
        from serve.server_parts.engines import start_log_text

        limit = 2 << 20
        log_text = start_log_text(self.log, self.offset, limit + 1)
        truncated = len(log_text.encode("utf-8")) > limit
        log_path = self.publish(f"engine-{self.id}.log", log_text.encode("utf-8"))
        protocol_path = self.publish(f"protocol-{self.id}.log", "".join(self.stdout).encode("utf-8"))
        native, native_path = None, None
        if self.native.stat().st_size:
            self.native_stamp = self.manifest_stamp()
            data = self.native.read_bytes()
            native_path = self.publish(f"native-{self.id}-startup.json", data)
            try:
                document = json.loads(data)
                if (document.get("manifest_version") == 1 and document.get("stage") == "ready"
                        and isinstance(document.get("engine"), dict) and isinstance(document.get("budgets"), dict)
                        and isinstance(document.get("paths"), list)
                        and all(isinstance(row, dict) and {"area", "name", "selected"} <= row.keys()
                                and type(row["selected"]) is bool for row in document["paths"])):
                    native = document
                    self.native_digest = hashlib.sha256(data).hexdigest()
            except (ValueError, AttributeError):
                pass
        values, allocations = observe_settings(info or {}, ready, native, "" if truncated else log_text,
                                                self.stdout, log_path, protocol_path, native_path)
        info = info or {}
        if info.get("arch") == "hy4flash" and info.get("backend") == "hip":
            self.draft_counts = False  # This protocol's DONE draft fields are placeholders.
        requested = self.writer.requested_settings
        if self.role == "vision":
            normalized = {"vision.device": "gpu" if "--gpu" in self.normalized_args else "cpu"}
            launched = {"vision.device": "gpu" if "--gpu" in self.argv else "cpu"}
        else:
            normalized = named_settings(self.normalized_args, env=self.env)
            launched = named_settings(self.argv, env=self.env)
        features = [{"feature": key, "requested": requested.get(key), "normalized": normalized.get(key),
                     "launched": launched.get(key), "effective": None, "eligible": None, "executed": None,
                     "reason_code": "native_evidence_missing", "evidence": [], **values.get(key, {}),
                     "attempt": self.id} for key in sorted(launched.keys() | values.keys())]
        self.ready_native = native
        self.record("engine_effective", status=status, exit_code=exit_code, detail=detail,
                    info=info, ready=ready, stages=values.get("placement.stages", {}).get("effective", stages),
                    startup_log=log_path, startup_log_truncated=truncated,
                    protocol=protocol_path,
                    native_manifest=native_path, native_manifest_status="ready" if native else
                    "unusable" if native_path else "missing", features=features, allocations=allocations)

    @observe
    def snapshot(self):
        if self.native_digest is None:
            return
        with self.snapshot_lock:
            stamp = self.manifest_stamp()
            if stamp == self.native_stamp:
                return
            data = self.native.read_bytes()
            digest = hashlib.sha256(data).hexdigest()
            if digest != self.native_digest:
                # The native manifest belongs to the process. Concurrent requests cannot claim these decisions as their own.
                self.record("native_manifest_changed", artifact=self.writer.artifact(data, "application/json"))
                self.native_digest = digest
            self.native_stamp = stamp

    def manifest_stamp(self):
        stat = self.native.stat()
        return stat.st_ino, stat.st_mtime_ns, stat.st_size


class MeasurementRequest:
    def __init__(self, writer, request_id, id_source):
        self.writer = writer
        self.request_id = request_id
        self.id_source = id_source
        self.pass_index = -1
        self.segment_index = 0
        self.images = []

    @observe
    def record(self, event, payload, **identity):
        self.writer.record(event, payload, request_id=self.request_id, **identity)

    @observe
    def received(self, body, path, headers):
        self.record("input_received", {
            "client_request": self.writer.artifact(body, "application/json"),
            "path": path, "method": "POST",
            "request_id_source": self.id_source,
            "headers": {name.lower(): headers[name] for name in INPUT_HEADERS if name in headers},
        })

    @observe
    def template_history(self, messages):
        try:
            wire = json_bytes(messages)
        except ValueError as error:
            self.record("input_history_unrecordable", {"reason": type(error).__name__})
            return
        self.record("input_history_normalized", {
            "messages": self.writer.artifact(wire, "application/json"),
        })

    @observe
    def external_input(self, *, rendered_prompt=None, renderer=None, template=None, prepared_ids=None,
                       dispatched_ids=None, expanded_ids=None, expanded_count=None):
        """Record only the observations exposed by an external server's adapter."""
        summary = input_record(rendered_prompt=rendered_prompt, prepared_ids=prepared_ids,
                               dispatched_ids=dispatched_ids, expanded_ids=expanded_ids,
                               expanded_count=expanded_count)
        if rendered_prompt is not None:
            summary["rendered_prompt"] = self.writer.artifact(rendered_prompt, "text/plain")
        if template is not None:
            renderer = {**(renderer or {}), "template": self.writer.artifact(template, "text/plain")}
        for field, ids in (("prepared_ids", prepared_ids), ("dispatched_ids", dispatched_ids),
                           ("expanded_ids", expanded_ids)):
            if ids is not None:
                summary[field] = self.tokens(ids)
        self.record("external_input_observed", {**summary, "renderer": renderer})

    @observe
    def rendered(self, template, prompt, ids, kwargs, calls, plain):
        source = getattr(template, "source", None)
        implementation = type(template)
        renderer = {"implementation": f"{implementation.__module__}.{implementation.__qualname__}",
                    "version": getattr(template, "renderer_version", None),
                    "template_arguments": calls or None, "service_arguments": kwargs,
                    "literal_ranges": list(plain)}
        artifact = self.writer.artifact
        if source is not None:
            renderer["template"] = artifact(getattr(template, "source_bytes", source.encode("utf-8")), "text/plain")
        wire = prompt.encode("utf-8")
        self.record("input_rendered", {
            "renderer": renderer,
            "rendered_prompt": artifact(wire, "text/plain"), "rendered_ids": self.tokens(ids),
        })

    def tokens(self, ids):
        if ids is None:
            return None
        return {**self.writer.artifact(json_bytes(list(ids)), "application/json"), "count": len(ids)}

    @observe
    def picture(self, original, normalized, settings):
        artifact = self.writer.artifact
        self.images.append({"original": artifact(original, "application/octet-stream"),
                            "normalized": artifact(normalized, "application/octet-stream"),
                            "settings": settings})

    @observe
    def prepared(self, ids, *, forced, thinking, max_new, image_mode, image_settings):
        images = self.images[:]
        self.images.clear()
        self.record("input_prepared", {
            "prepared_ids": self.tokens(ids), "forced_prefix": forced,
            "thinking": thinking, "max_completion_tokens": max_new,
            "images": images, "image_mode": image_mode, "image_settings": image_settings,
            "expanded_ids": self.tokens(ids) if image_mode == "server_expanded" else None,
            "expanded_status": "observed" if image_mode == "server_expanded" else
            "unknown" if image_mode == "native_expansion" else "not_applicable",
        })

    @observe
    def generation(self, ids, max_new, engine_request_id):
        self.pass_index += 1
        self.segment_index = 0
        self.record("generation_input", {"generation_ids": self.tokens(ids), "max_completion_tokens": max_new},
                    engine_request_id=engine_request_id, pass_index=self.pass_index)

    @observe
    def dispatched(self, ids, max_new, engine_request_id, generation, slot, head, native_images, launch_id, sampling=None):
        command, *args = head.split()
        attempt = self.writer.launches.get(launch_id)
        if attempt is not None:
            attempt.snapshot()
        self.record("input_dispatched", {
            "dispatched_ids": self.tokens(ids), "command": command, "engine_generation": generation,
            "launch_id": launch_id, "native_keys": [arg for arg in args if "=" in arg],
            "max_completion_tokens": max_new, "expanded_ids": None,
            "sampling": {key: value for key, value in (sampling or {}).items() if key in
                         ("temperature", "top_p", "top_k", "min_p", "seed", "reasoning_effort", "thinking", "stop")}
            if sampling is not None else None,
            "expanded_status": "unknown" if native_images else "not_applicable",
        }, engine_request_id=engine_request_id, slot=slot, pass_index=self.pass_index,
            segment_index=self.segment_index)
        self.segment_index += 1

    @observe
    def native_result(self, line, engine_request_id, generation, slot, launch_id, metrics, outcome):
        attempt = self.writer.launches.get(launch_id)
        if attempt is not None and not attempt.draft_counts:
            metrics = {key: value for key, value in metrics.items() if key not in ("drafts_offered", "drafts_accepted")}
        self.record("native_request_result", {"launch_id": launch_id, "engine_generation": generation,
                                             "line": line.rstrip(), "metrics": metrics, "outcome": outcome},
                    engine_request_id=engine_request_id, slot=slot, pass_index=self.pass_index,
                    segment_index=self.segment_index - 1)
        if attempt is not None:
            attempt.snapshot()

    @observe
    def retry(self, engine_request_id, reason, **details):
        self.record("generation_retry", {"reason_code": reason, **details}, engine_request_id=engine_request_id,
                    pass_index=self.pass_index)

    def native_image_count(self, line, engine_request_id, generation, slot):
        fields = line.rstrip("\n").split(" ")
        if len(fields) not in (3, 5) or any(not re.fullmatch(r"[0-9]+", field) for field in fields[1:]):
            return
        # Inkling includes grid dimensions before the count. The other engines send just index and count.
        self.record("native_image_tokens_reported", {
            "engine_generation": generation, "image_index": int(fields[1]), "image_token_count": int(fields[-1]),
            "expanded_ids": None,
        }, engine_request_id=engine_request_id, slot=slot, pass_index=self.pass_index,
            segment_index=self.segment_index - 1)


def native_dispatch(cancel, ids, max_new, generation, slot, head, sampling=None, launch_id=None):
    observed = getattr(cancel, "_strata_measurement", None)
    if observed is not None:
        sampling = sampling or {}
        observed.dispatched(ids, max_new, getattr(cancel, "_strata_request_id", None), generation,
                            slot, head, bool(sampling.get("strata_hy4_images") or
                                            sampling.get("strata_inkling_images")), launch_id, sampling)


def note_native_result(cancel, line, generation, slot, launch_id, last):
    observed = getattr(cancel, "_strata_measurement", None)
    if observed is None:
        return
    if line.startswith("BDONE "):
        fields = line.split()
        outcome = fields[3] if len(fields) > 3 else None
        drafts = next((field.partition("=")[2].split(":") for field in fields[5:]
                       if field.startswith("drafts=")), [])
        metrics = {"drafts_offered": int(drafts[0])} if len(drafts) == 2 and drafts[0].isdigit() else {}
        if len(fields) > 2 and fields[2].isdigit():
            metrics["generated"] = int(fields[2])
    else:
        outcome = last.get("finish")
        metrics = {key: last[key] for key in ("generated", "drafts_offered", "drafts_accepted", "prompt_read", "prompt_ms", "decode_ms", "chunk", "experts_streamed")
                   if key in last}
    if match := re.search(r" cublas_prefill=([0-9]+):([0-9]+)(?:\s|$)", line):
        metrics.update(cublas_prefill_calls=int(match[1]), cublas_prefill_captures=int(match[2]))
    observed.native_result(line, getattr(cancel, "_strata_request_id", None), generation, slot, launch_id, metrics, outcome)


def note_native_image_count(cancel, line, generation, slot):
    observed = getattr(cancel, "_strata_measurement", None)
    if observed is not None:
        observed.native_image_count(line, getattr(cancel, "_strata_request_id", None), generation, slot)


def note_picture(original, normalized, **settings):
    observed = ACTIVE_REQUEST.get()
    if observed is not None:
        observed.picture(original, normalized, settings)
