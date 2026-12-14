"""Opt-in input evidence for a harness run. Each server owns its event stream."""
from contextvars import ContextVar
from functools import wraps
import hashlib
import json
import os
from pathlib import Path
import re
import sys
import threading
import time

from serve.server_parts.core import input_record


REQUEST_ID_HEADER = "X-Strata-Measurement-Request-Id"
INPUT_HEADERS = ("Content-Type", "Accept", "OpenAI-Beta", "Anthropic-Version", "Anthropic-Beta")
CLOCK = {"origin": "host_monotonic_unspecified_epoch", "unit": "ns"}
REQUEST_ID = re.compile(r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,127}")
RUN_ID = re.compile(r"[0-9]{8}T[0-9]{6}\.[0-9]{6}Z-[0-9a-f]{32}")
ACTIVE_REQUEST = ContextVar("measurement_request", default=None)


def json_bytes(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")


def observe(method):
    """Keep request evidence failures out of the serving path."""
    @wraps(method)
    def attempt(self, *args, **kwargs):
        try:
            return method(self, *args, **kwargs)
        except Exception as error:
            try:
                print(f"[strata] measurement {method.__name__} failed for {self.request_id}: {error}",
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


class Measurement:
    def __init__(self, run_dir, attempt_id, *, clock=time.monotonic_ns):
        self.run_dir = run_path(run_dir)
        if not REQUEST_ID.fullmatch(attempt_id):
            raise ValueError("invalid measurement attempt ID")
        self.attempt_id = attempt_id
        self.clock = clock
        self.lock = threading.Lock()
        self.sequence = 0
        self.capture_sequence = 0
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
            sequence = self.sequence + 1
            row = event_envelope(event, sequence, self.run_dir.name, "strata-server", payload,
                                 monotonic_ns=self.clock(), attempt_id=self.attempt_id, **identity)
            with self.events.open("ab") as stream:
                stream.write(json_bytes(row) + b"\n")
            self.sequence = sequence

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
    def dispatched(self, ids, max_new, engine_request_id, generation, slot, command, native_images):
        self.record("input_dispatched", {
            "dispatched_ids": self.tokens(ids), "command": command, "engine_generation": generation,
            "max_completion_tokens": max_new, "expanded_ids": None,
            "expanded_status": "unknown" if native_images else "not_applicable",
        }, engine_request_id=engine_request_id, slot=slot, pass_index=self.pass_index,
            segment_index=self.segment_index)
        self.segment_index += 1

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


def native_dispatch(cancel, ids, max_new, generation, slot, head, sampling=None):
    observed = getattr(cancel, "_strata_measurement", None)
    if observed is not None:
        sampling = sampling or {}
        observed.dispatched(ids, max_new, getattr(cancel, "_strata_request_id", None), generation,
                            slot, head.split()[0], bool(sampling.get("strata_hy4_images") or
                                                        sampling.get("strata_inkling_images")))


def note_native_image_count(cancel, line, generation, slot):
    observed = getattr(cancel, "_strata_measurement", None)
    if observed is not None:
        observed.native_image_count(line, getattr(cancel, "_strata_request_id", None), generation, slot)


def note_picture(original, normalized, **settings):
    observed = ACTIVE_REQUEST.get()
    if observed is not None:
        observed.picture(original, normalized, settings)
