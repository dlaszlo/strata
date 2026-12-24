"""Opt-in live test. Run with the server interpreter, from the checkout root.

    terminal/.venv/bin/python terminal/tools/check_managed_restart.py hy4 models/hy4-flash/run-dual.json

Needs an idle machine, an installed model and a local filesystem with O_TMPFILE.
The supplied profile stays unchanged. Two real server processes share fresh leases.
"""
import argparse
import base64
from contextlib import contextmanager
import http.client
import json
import os
from pathlib import Path
import secrets
import signal
import socket
import struct
import subprocess
import sys
import tempfile
import time
import zlib

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from serve import nc_sessions


def picture(rgb):
    """Same dimensions and image token count, different pixels."""
    def chunk(name, data):
        return struct.pack(">I", len(data)) + name + data + struct.pack(">I", zlib.crc32(name + data))
    header = struct.pack(">2I5B", 128, 128, 8, 2, 0, 0, 0)
    data = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header)
    data += chunk(b"IDAT", zlib.compress((b"\0" + rgb * 128) * 128)) + chunk(b"IEND", b"")
    return "data:image/png;base64," + base64.b64encode(data).decode("ascii")


def call(port, endpoint, payload=None):
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=600)
    try:
        connection.request("POST" if payload else "GET", "/v1/" + endpoint,
                           json.dumps(payload) if payload else None, {"Content-Type": "application/json"})
        response = connection.getresponse()
        data = response.read()
        if response.status != 200:
            raise RuntimeError((response.status, data[:512]))
        return json.loads(data)
    finally:
        connection.close()


@contextmanager
def serve(profile, env):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    command = [sys.executable, "-B", "terminal/serve/server.py", "--engine", "strata",
               "--config", str(profile), "--host", "127.0.0.1", "--port", str(port), "--offline"]
    process = subprocess.Popen(command, env=env)
    try:
        deadline = time.monotonic() + 600
        while process.poll() is None and time.monotonic() < deadline:
            try:
                call(port, "models")
            except ConnectionRefusedError:
                time.sleep(0.25)
                continue
            yield port
            return
        raise RuntimeError("Strata did not start")
    finally:
        if process.poll() is None:
            process.send_signal(signal.SIGINT)
            process.wait(timeout=120)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("family", choices=nc_sessions.ENGINES)
    parser.add_argument("profile", type=Path)
    parser.add_argument("--text", action="store_true", help="exercise text without a picture")
    parser.add_argument("--long", action="store_true", help="use 8192 repeated words to cross sliding windows")
    opts = parser.parse_args()
    cfg = json.loads(opts.profile.read_text(encoding="utf-8"))
    if {"STRATA_SESSION_ENGINE", "STRATA_SESSION_DIR"}.intersection(cfg.get("env") or {}):
        parser.error("the test must supply its own private session directory and engine family")
    tag = secrets.token_hex(16)
    images = not opts.text and opts.family != "comet"

    other_tag = secrets.token_hex(16)

    def run(port, what, changed=False, other=False, continued=False, expect_hit=False,
            untagged=False, use_image=images):
        text = " data" * (8192 if opts.long else 640) + " Answer with one word."
        parts = [{"type": "text", "text": text}]
        if use_image:
            url = picture(b"\x00\x00\xff" if changed else b"\xff\x00\x00")
            parts.insert(0, {"type": "image_url", "image_url": {"url": url}})
        elif changed:
            parts[0]["text"] = "Changed" + text
        messages = [{"role": "user", "content": parts}]
        if continued:
            messages += [{"role": "assistant", "content": "Ready."},
                         {"role": "user", "content": "Continue."}]
        request = {
            "model": cfg["model_name"], "temperature": 0, "max_tokens": 4,
            "messages": messages,
        }
        if not untagged:
            request["prompt_cache_key"] = "nc-" + (other_tag if other else tag)
        reply = call(port, "chat/completions", request)
        usage = reply["usage"]
        cached = usage["prompt_tokens_details"]["cached_tokens"]
        print(f"{what} cached {cached} of {usage['prompt_tokens']}", flush=True)
        # A miss may reuse the text before the picture. The repeated
        # suffix can only be reused after a matching image.
        if not 0 <= cached <= usage["prompt_tokens"] or (cached >= 256) != expect_hit:
            raise RuntimeError(f"{what}: unexpected prefix length {cached}")
        return reply["choices"][0]["message"]
    with tempfile.TemporaryDirectory(prefix=".check-restart-", dir=opts.profile.parent) as tmp:
        folder = Path(tmp)
        with nc_sessions.locked(tmp) as fd:
            nc_sessions.write(fd, "0.lease", tag.encode())
            nc_sessions.write(fd, "1.lease", other_tag.encode())
        env = dict(os.environ, STRATA_SESSION_ENGINE=opts.family, STRATA_SESSION_DIR=str(folder.resolve()))
        with serve(opts.profile, env) as port:
            for use_image in ([False, True] if images else [False]):
                kind = "picture" if use_image else "text"
                run(port, f"untagged {kind}", untagged=True, use_image=use_image)
                run(port, f"untagged {kind} follow-up", untagged=True, use_image=use_image,
                    continued=True, expect_hit=True)
                run(port, f"untagged changed {kind}", untagged=True, use_image=use_image, changed=True)
            run(port, "untagged original", untagged=True)
            cold = run(port, "cold")
            if any(p.suffix in (".state", ".ncp") for p in folder.iterdir()):
                raise RuntimeError("untagged prompt produced a checkpoint file")
            run(port, "another lease", other=True)
        files = list(folder.glob("*.state")) + list(folder.glob("*.ncp"))
        if len(files) != 2 or any(path.stat().st_mode & 0o777 != 0o600 for path in files):
            raise RuntimeError(f"expected two private checkpoints, found {len(files)}")
        with serve(opts.profile, env) as port:
            warm = run(port, "restored", expect_hit=True)
            print(f"same generated message: {cold == warm}", flush=True)
            run(port, "continued", continued=True, expect_hit=True)
            run(port, "changed on disk", changed=True, other=True)
            run(port, "changed in memory", other=True)
            run(port, "lease to untagged", untagged=True)
            run(port, "lease after untagged", other=True, expect_hit=True)
            with nc_sessions.locked(tmp) as fd:
                nc_sessions.retire(fd, 1)
            run(port, "revoked lease", other=True)
            run(port, "revoked to untagged", untagged=True)
        with nc_sessions.locked(tmp) as fd:
            for i in (0, 1):
                nc_sessions.retire(fd, i)
        if any(p.suffix in (".state", ".ncp", ".lease") for p in folder.iterdir()):
            raise RuntimeError("retired checkpoint or lease left behind")
        print("PASS", opts.family, "pictures" if images else "text")


if __name__ == "__main__":
    main()
