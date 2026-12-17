"""Opt-in live Comet smoke test. Run with the machine's GPU lock held."""

import http.client
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time

import pytest


TERMINAL = Path(__file__).resolve().parents[1]
MY_MODEL = "comet-60b-a12b"
START_SECONDS = 360
REQUEST_SECONDS = 180


def _log_tail(path: Path) -> str:
    if not path.is_file():
        return ""
    with path.open("rb") as handle:
        handle.seek(max(0, path.stat().st_size - 4000))
        return handle.read().decode("utf-8", errors="replace")


def _wait_ready(proc: subprocess.Popen, ready_path: Path) -> int:
    deadline = time.monotonic() + START_SECONDS
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            pytest.fail(f"Strata exited during startup with status {proc.returncode}")
        try:
            ready = json.loads(ready_path.read_text(encoding="utf-8"))
        except (FileNotFoundError, json.JSONDecodeError):
            time.sleep(0.1)
            continue
        assert ready["pid"] == proc.pid and ready["bound_host"] == "127.0.0.1"
        assert ready["model_id"] == MY_MODEL and ready["model_state"] == "ready"
        port = ready["bound_port"]
        assert isinstance(port, int) and 1024 <= port <= 65535 and port != 8093
        return port
    pytest.fail(f"Strata did not become ready within {START_SECONDS} seconds")


def _stream_result(response: http.client.HTTPResponse, deadline: float) -> tuple[str, str]:
    assert response.getheader("Content-Type", "").startswith("text/event-stream")
    parts, finish = [], None
    while time.monotonic() < deadline:
        line = response.readline()
        if not line:
            pytest.fail("stream ended without a [DONE] event")
        if not line.startswith(b"data: "):
            continue
        payload = line[6:].strip()
        if payload == b"[DONE]":
            assert finish in ("stop", "length")
            return "".join(parts), finish
        event = json.loads(payload)
        assert "error" not in event, event
        assert event["model"] == MY_MODEL
        for choice in event["choices"]:
            finish = choice["finish_reason"] or finish
            assert not choice["delta"].get("reasoning_content")
            parts.append(choice["delta"].get("content") or "")
    pytest.fail(f"stream exceeded {REQUEST_SECONDS} seconds")


def _chat(port: int, stream: bool) -> tuple[str, str]:
    body = {"model": MY_MODEL, "messages": [
        {"role": "user", "content": "Számold ki: 2 + 2. Csak az eredményt írd le."},
    ], "temperature": 0, "max_tokens": 16, "stream": stream,
        "chat_template_kwargs": {"enable_thinking": False}}
    deadline = time.monotonic() + REQUEST_SECONDS
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=REQUEST_SECONDS)
    try:
        conn.request("POST", "/v1/chat/completions", json.dumps(body), {"Content-Type": "application/json"})
        with conn.getresponse() as response:
            assert response.status == 200, (response.status, response.read(4000))
            if stream:
                return _stream_result(response, deadline)
            payload = json.load(response)
    finally:
        conn.close()
    assert time.monotonic() <= deadline, f"response exceeded {REQUEST_SECONDS} seconds"
    assert payload["model"] == MY_MODEL
    assert payload["usage"]["prompt_tokens"] > 0 and payload["usage"]["completion_tokens"] > 0
    choice = payload["choices"][0]
    assert choice["message"]["role"] == "assistant"
    assert not choice["message"].get("reasoning_content")
    assert choice["finish_reason"] in ("stop", "length")
    return choice["message"]["content"], choice["finish_reason"]


def test_comet_live(tmp_path):
    binary = os.environ.get("STRATA_TEST_COMET_EXE")
    if not binary:
        pytest.skip("set STRATA_TEST_COMET_EXE to opt in to live GPU testing")
    model = os.environ.get("STRATA_TEST_COMET_GGUF")
    assert model and Path(model).is_file(), "STRATA_TEST_COMET_GGUF must point to the local model"
    assert Path(binary).is_file(), "STRATA_TEST_COMET_EXE must point to the native engine"
    extra = json.loads(os.environ.get("STRATA_TEST_COMET_ARGS", "[]"))
    assert isinstance(extra, list) and all(isinstance(arg, str) for arg in extra)
    ready, config = tmp_path / "ready.json", tmp_path / "config.json"
    engine_log, server_log = tmp_path / "engine.log", tmp_path / "server.log"
    config.write_text(json.dumps({
        "arch": "comet", "backend": "cuda", "model_name": MY_MODEL,
        "exe": str(Path(binary).resolve()), "log": str(engine_log), "cwd": str(tmp_path),
        "args": ["--model", str(Path(model).resolve()), "--ctx", "512", *extra],
    }), encoding="utf-8")
    env = dict(os.environ, XDG_STATE_HOME=str(tmp_path / "state"), STRATA_KEEP_LEFTOVERS="1",
               STRATA_DROP_CACHE_ON_EXIT="0")
    for key in ("STRATA_API_KEY", "STRATA_MEASUREMENT_RUN_DIR", "STRATA_RUNTIME_PROFILE", "STRATA_LIFELINE"):
        env.pop(key, None)
    with server_log.open("wb") as log:
        proc = subprocess.Popen([
            sys.executable, str(TERMINAL / "serve" / "server.py"), "--engine", "strata",
            "--config", str(config), "--host", "127.0.0.1", "--port", "0", "--offline",
            "--ready-file", str(ready),
        ], cwd=tmp_path, env=env, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)
        try:
            port = _wait_ready(proc, ready)
            plain, finish = _chat(port, stream=False)
            streamed, stream_finish = _chat(port, stream=True)
            assert re.search(r"\b4\b", plain), plain
            assert (streamed, stream_finish) == (plain, finish)
        except BaseException:
            print(f"Strata server log tail:\n{_log_tail(server_log)}\nComet engine log tail:\n{_log_tail(engine_log)}")
            raise
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=45)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=10)
