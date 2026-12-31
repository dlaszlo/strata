"""End-to-end tests of serve/server.py driving tools/nano_fake_engine.py (the `strata-nano --serve` protocol of engine/src/nano/serve.hpp),
with Nano's real chat template on a small Nano-shaped GGUF (serve/test_nano.py write_nano_gguf):

- a reasoning + answer turn, and a call; the GEN line (the maker's sampling, no hold unless a budget is asked)
- the next turn sends the model's own tokens back: the engine reports the whole earlier conversation reused (DONE's `reused`, the
  usage's cached tokens), even where the model wrote "ab" as two tokens (the canonical encoding merges them)
- the reasoning budget: hold=N:35 on the GEN line, and the wrap-up closes the reasoning with [/THINK]
- a json_schema request writes the schema into [MODEL_SETTINGS]
- a forced call (tool_choice) is opened after the reasoning, never inside it, and with no blank line before [TOOL_CALLS]
- logprobs are refused before anything is sent; an engine that reports another conversation key (or none) is not used, at the
  first start and at every later one (a load after /unload); --lazy is refused

    python -m pytest serve/test_nano_serve_e2e.py
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import time
import unittest
import urllib.error
import urllib.request
from pathlib import Path

TERMINAL = Path(__file__).resolve().parents[1]
for p in (TERMINAL, TERMINAL / "tools"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from serve import nano_kind  # noqa: E402
from serve.test_nano import write_nano_gguf  # noqa: E402
from serve.test_nemochonk_serve_e2e import _free_port, post_error, post_json  # noqa: E402


class Harness:
    def __init__(self, tmp: Path, scripts: list[str], *, env: dict | None = None, cfg_extra: dict | None = None, ctx: int = 4096):
        self.tmp = tmp
        self.model = write_nano_gguf(tmp / "NemoChonk-Nano.gguf")
        self.tok, _ = nano_kind.load_assets(self.model)
        self.record_path = tmp / "gens.log"
        script_path = tmp / "scripts.json"
        script_path.write_text(json.dumps([self.encode(s) for s in scripts]), encoding="utf-8")
        fake = TERMINAL / "tools" / "nano_fake_engine.py"
        self.exe = tmp / "strata-nano"
        self.exe.write_text(f'#!/bin/sh\nexec "{sys.executable}" "{fake}" "$@"\n', encoding="utf-8")
        self.exe.chmod(0o755)
        self.port = _free_port()
        cfg = {"exe": str(self.exe), "arch": "nano", "model_name": "mistral-5-nano",
               "args": ["--model", str(self.model), "--ctx", str(ctx), "--script", str(script_path), "--record", str(self.record_path),
                        "--checkpoint-every", "8"],
               "host": "127.0.0.1", "port": self.port, "open_browser": False}
        cfg.update(cfg_extra or {})
        self.cfg_path = tmp / "run.json"
        self.cfg_path.write_text(json.dumps(cfg), encoding="utf-8")
        self.env = env or {}
        self.proc = None
        self.output = ""
        self.base = f"http://127.0.0.1:{self.port}"

    def encode(self, s: str) -> list[int]:
        """A script: the text with its control tokens; "a|b" writes a and b as separate tokens (the model's own split)."""
        out = []
        for part in s.split("|"):
            out += self.tok.encode(part, parse_special=True)
        return out

    def start(self, *extra):
        env = os.environ.copy()
        env["PYTHONPATH"] = str(TERMINAL)
        env["STRATA_DATA_DIR"] = str(self.tmp / "data")
        env["XDG_RUNTIME_DIR"] = str(self.tmp)          # the server takes Nano's lock pair: test locks, never the machine's real ones
        env.update(self.env)
        self.proc = subprocess.Popen([sys.executable, str(TERMINAL / "serve" / "server.py"), "--engine", "strata", "--config",
                                      str(self.cfg_path), "--host", "127.0.0.1", "--port", str(self.port), "--no-api-key", *extra],
                                     stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env)
        deadline = time.time() + 40.0
        while time.time() < deadline:
            try:
                with urllib.request.urlopen(self.base + "/health", timeout=1.0) as r:
                    if r.status == 200:
                        return self
            except Exception:
                if self.proc.poll() is not None:
                    self.output = self.proc.stdout.read() if self.proc.stdout else ""
                    raise RuntimeError(f"server exited early ({self.proc.returncode}):\n{self.output}")
                time.sleep(0.1)
        raise RuntimeError("server did not become healthy in time")

    def stop(self):
        if self.proc is not None and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.proc.kill()

    def gens(self):
        """The GEN lines the engine got: [(key words, prompt ids)]."""
        out = []
        if self.record_path.exists():
            for line in self.record_path.read_text(encoding="utf-8").splitlines():
                parts = line.split()
                out.append((parts[2:-1], [int(x) for x in parts[-1].split(",")]))
        return out

    def text(self, ids):
        return self.tok.decode(ids)


def chat(h, messages, **extra):
    return post_json(h.base + "/v1/chat/completions", {"model": "mistral-5-nano", "messages": messages, "max_tokens": 64, **extra})


@unittest.skipUnless(os.name == "posix", "the Nano harness uses executable shell scripts and flock")
class Serve(unittest.TestCase):
    def harness(self, scripts, **kw):
        d = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(d.cleanup)
        h = Harness(Path(d.name), list(scripts), **kw)
        h.start()
        self.addCleanup(h.stop)
        return h

    def test_a_reasoning_and_answer_turn(self):
        h = self.harness(["[THINK]plan[/THINK]ok</s>"])
        r = chat(h, [{"role": "user", "content": "hi"}])
        msg = r["choices"][0]["message"]
        self.assertEqual(msg["content"], "ok")
        self.assertEqual(msg.get("reasoning_content"), "plan")
        self.assertEqual(r["choices"][0]["finish_reason"], "stop")
        words, prompt = h.gens()[0]
        self.assertEqual(prompt[0], 1)
        self.assertEqual(h.tok.decode(prompt[1:]), '[MODEL_SETTINGS]{"reasoning_effort": "high"}[/MODEL_SETTINGS][INST]hi[/INST]')
        self.assertIn("temperature=1.0", words)
        self.assertIn("min_p=0.005", words)
        self.assertFalse(any(w.startswith("hold=") for w in words))

    def test_the_gen_line_and_the_lock_pair(self):
        """The real GEN line for explicit sampling (Nano's own keys, in the engine's order), and the pair the server took and keeps."""
        import fcntl
        h = self.harness(["ok</s>"])
        chat(h, [{"role": "user", "content": "hi"}], temperature=0.7, top_p=0.9, min_p=0.05, top_k=40, seed=7)
        line = h.record_path.read_text(encoding="utf-8").splitlines()[0].split()
        self.assertEqual(line[:2], ["GEN", "64"])
        self.assertEqual(line[2:-1], ["temperature=0.7", "top_p=0.9", "min_p=0.05", "top_k=40", "seed=7"])
        # mixed values on the real pipe: a number written as text is read as that number (the server's general rule); a
        # fractional top_k, a boolean top_p and a fractional seed are refused before anything reaches the engine
        sent = lambda **bad: post_json(h.base + "/v1/chat/completions", {"model": "mistral-5-nano", "max_tokens": 8,
                                                                           "messages": [{"role": "user", "content": "hi"}], **bad})
        last = lambda: h.record_path.read_text(encoding="utf-8").splitlines()[-1].split()[2:-1]
        sent(seed="7")
        self.assertEqual(last(), ["temperature=1.0", "top_p=1.0", "min_p=0.005", "seed=7"])
        sent(min_p="0.1")
        self.assertEqual(last(), ["temperature=1.0", "top_p=1.0", "min_p=0.1"])
        for bad in ({"top_k": 3.5}, {"top_p": True}, {"temperature": 0.2, "top_k": 40, "seed": -1.5}):
            code, _ = post_error(h.base + "/v1/chat/completions", {"model": "mistral-5-nano", "max_tokens": 8,
                                                                   "messages": [{"role": "user", "content": "hi"}], **bad})
            self.assertEqual(code, 400, bad)
        self.assertEqual(len(h.record_path.read_text(encoding="utf-8").splitlines()), 3)
        for name in ("nano-model.lock", "gpu.lock"):     # held by the server for its lifetime (test locks under the harness's runtime folder)
            fd = os.open(h.tmp / name, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o644)
            try:
                with self.assertRaises(BlockingIOError):
                    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            finally:
                os.close(fd)

    def test_a_call(self):
        h = self.harness(["[THINK]t[/THINK][TOOL_CALLS]get_time[ARGS]{\"zone\": \"UTC\"}</s>"])
        r = chat(h, [{"role": "user", "content": "time?"}], tools=[{"type": "function", "function": {
            "name": "get_time", "parameters": {"type": "object", "properties": {"zone": {"type": "string"}}}}}])
        calls = r["choices"][0]["message"]["tool_calls"]
        self.assertEqual([(c["function"]["name"], json.loads(c["function"]["arguments"])) for c in calls], [("get_time", {"zone": "UTC"})])
        self.assertEqual(r["choices"][0]["finish_reason"], "tool_calls")

    def test_the_next_turn_sends_the_models_own_tokens_back(self):
        h = self.harness(["[THINK]a|b[/THINK]o|k</s>", "ok</s>"])
        first = [{"role": "user", "content": "q"}]
        r = chat(h, first)
        msg = r["choices"][0]["message"]
        self.assertEqual((msg["content"], msg.get("reasoning_content")), ("ok", "ab"))
        r2 = chat(h, first + [{"role": "assistant", "content": "ok", "reasoning_content": "ab"}, {"role": "user", "content": "next"}])
        (_, p1), (_, p2) = h.gens()[:2]
        made = h.encode("[THINK]a|b[/THINK]o|k</s>")
        self.assertEqual(p2[:len(p1) + len(made)], p1 + made)          # the model's split, not the canonical "ab"
        # the engine kept everything it had committed (the prompt and the reply but its last token)
        self.assertEqual(r2["usage"]["prompt_tokens_details"]["cached_tokens"], len(p1) + len(made) - 1)

    def test_the_reasoning_budget(self):
        h = self.harness(["[THINK]x|x|x|x|x|x|x|x", "ok</s>"])
        r = chat(h, [{"role": "user", "content": "q"}], reasoning_budget_tokens=3, max_tokens=512)   # (room for the wrap-up: one token a byte here)
        words, _ = h.gens()[0]
        self.assertIn("hold=3:35", words)
        _, second = h.gens()[1]
        self.assertTrue(h.tok.decode(second).endswith("[THINK]xx\n\nI have thought about this long enough; time to give my answer.\n[/THINK]"))
        self.assertEqual(r["choices"][0]["message"]["content"], "ok")

    def test_a_schema_goes_into_the_settings(self):
        h = self.harness(['{"n": 1}</s>'])
        schema = {"type": "object", "properties": {"n": {"type": "integer"}}, "required": ["n"]}
        r = chat(h, [{"role": "user", "content": "q"}], response_format={"type": "json_schema", "json_schema": {"name": "x", "schema": schema}})
        self.assertEqual(json.loads(r["choices"][0]["message"]["content"]), {"n": 1})
        _, prompt = h.gens()[0]
        settings = json.dumps({"json_schema": schema, "reasoning_effort": "high"}, ensure_ascii=False)
        self.assertEqual(h.tok.decode(prompt[1:]), "[MODEL_SETTINGS]" + settings + "[/MODEL_SETTINGS][INST]q[/INST]")

    def test_a_forced_call_opens_after_the_reasoning(self):
        tools = [{"type": "function", "function": {"name": "get_time", "parameters": {"type": "object", "properties": {}}}}]
        for first in ("[THINK]plan[/THINK]Sure", "Sure"):
            with self.subTest(first=first):
                h = self.harness([first + "</s>", "{}</s>"])
                r = chat(h, [{"role": "user", "content": "q"}], tools=tools, tool_choice="required")
                calls = r["choices"][0]["message"].get("tool_calls") or []
                self.assertEqual([c["function"]["name"] for c in calls], ["get_time"])
                _, second = h.gens()[1]
                text = h.tok.decode(second)
                # opened where the reasoning ended (or at the first answer token), never inside it, with no blank line
                self.assertTrue(text.endswith("[/INST][THINK]plan[/THINK][TOOL_CALLS]get_time[ARGS]" if first.startswith("[THINK]")
                                              else "[/INST]S[TOOL_CALLS]get_time[ARGS]"), text)
                h.stop()

    def test_logprobs_are_refused_before_anything_is_sent(self):
        h = self.harness(["ok</s>"])
        code, body = post_error(h.base + "/v1/chat/completions", {"model": "mistral-5-nano", "messages": [{"role": "user", "content": "q"}],
                                                                  "logprobs": True, "top_logprobs": 2})
        self.assertEqual(code, 400)
        self.assertEqual(h.gens(), [])

    def test_an_engine_with_another_key_is_not_used(self):
        d = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(d.cleanup)
        h = Harness(Path(d.name), ["ok</s>"], env={"NANO_FAKE_KEY": "f" * 64})
        with self.assertRaises(RuntimeError) as e:
            h.start()
        self.addCleanup(h.stop)
        self.assertIn("conversation key", str(e.exception))


    def test_a_reloaded_engine_must_report_its_key_too(self):
        d = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(d.cleanup)
        key_file = Path(d.name) / "key.txt"                     # absent: the first start reports the key it was given
        h = Harness(Path(d.name), ["ok</s>"], env={"NANO_FAKE_KEY_FILE": str(key_file)})
        h.start()
        self.addCleanup(h.stop)
        self.assertEqual(chat(h, [{"role": "user", "content": "q"}])["choices"][0]["message"]["content"], "ok")
        control = {"Content-Type": "application/json"}
        for told in ("none", "f" * 64):
            with self.subTest(told=told):
                req = urllib.request.Request(h.base + "/unload", data=b"{}", headers=control, method="POST")
                with urllib.request.urlopen(req, timeout=30) as r:
                    self.assertIn(json.loads(r.read())["status"], ("unloaded", "not loaded"))   # (after a refused load: not loaded)
                key_file.write_text(told, encoding="utf-8")
                before = len(h.gens())
                code, body = post_error(h.base + "/v1/chat/completions", {"model": "mistral-5-nano", "max_tokens": 8,
                                                                          "messages": [{"role": "user", "content": "q"}]})
                self.assertEqual(code, 503)
                self.assertIn("conversation key", json.dumps(body))
                self.assertEqual(len(h.gens()), before)          # nothing was sent to the refused engine
        key_file.unlink()                                       # the right key again: the next load serves
        self.assertEqual(chat(h, [{"role": "user", "content": "q"}])["choices"][0]["message"]["content"], "ok")

    def test_config_and_shared_efforts_take_every_word_the_app_accepts(self):
        for word, level in (("xhigh", "max"), ("max", "max"), ("medium", "high"), ("off", "low")):
            with self.subTest(word=word):
                h = self.harness(["ok</s>", "ok</s>"], cfg_extra={"reasoning_effort": word})
                chat(h, [{"role": "user", "content": "q"}])
                self.assertIn(f'"reasoning_effort": "{level}"', h.tok.decode(h.gens()[-1][1]))
                req = urllib.request.Request(h.base + "/settings", data=json.dumps({"defaults": {"reasoning_effort": word}}).encode(),
                                             headers={"Content-Type": "application/json"}, method="POST")
                with urllib.request.urlopen(req, timeout=30) as r:
                    self.assertEqual(json.loads(r.read())["defaults"], {"reasoning_effort": level})
                h.stop()

    def test_lazy_is_refused(self):
        d = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(d.cleanup)
        h = Harness(Path(d.name), ["ok</s>"])
        with self.assertRaises(RuntimeError) as e:
            h.start("--lazy")
        self.addCleanup(h.stop)
        self.assertIn("--lazy is not supported", str(e.exception))


@unittest.skipUnless(os.name == "posix", "the Nano harness uses executable shell scripts and flock")
class Pictures(unittest.TestCase):
    """Run the HTTP server and both pipes without a GPU, torch, or weights."""

    def harness(self, scripts, *, capable=True, enabled=True):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        tmp = Path(directory.name)
        # A tiny stand-in for the configured interpreter + isolated encoder. Match the helper's file format.
        worker = tmp / "cpu python"
        worker.write_text(f"#!{sys.executable}\n" + """
import json, os, struct, sys
from pathlib import Path
assert sys.argv[1:3] == ["-I", "-B"] and Path(sys.argv[3]).name == "nano_vision.py"
assert os.environ["CUDA_VISIBLE_DEVICES"] == ""
def value(flag):
    return sys.argv[sys.argv.index(flag) + 1]
assert Path(value("--weights")).is_file()
if sys.argv[4] == "check":
    print(json.dumps({"tensors": 276}))
else:
    assert value("--max-edge") == "56" and value("--threads") == "2"
    data = Path(value("--input")).read_bytes()
    with Path(value("--weights")).with_suffix(".calls").open("ab") as log:
        log.write(data[:1])
    size = 1 if data == b"bad" else 4
    Path(value("--output")).write_bytes(struct.pack("<f", float(data[0])) * (3072 * size))
    print(json.dumps({"rows": 2, "cols": 2, "ids": [10, 10, 12, 10, 10, 13]}))
""", encoding="utf-8")
        worker.chmod(0o700)
        weights = tmp / "picture weights"
        weights.touch()
        cfg = {"cwd": str(tmp)}
        if enabled:
            cfg["nano_vision"] = {"python": worker.name, "weights": weights.name, "max_edge": 56, "threads": 2}
        h = Harness(tmp, scripts, cfg_extra=cfg, env={"NANO_FAKE_IMAGES": "1" if capable else "0"})
        self.addCleanup(h.stop)
        return h.start()

    @staticmethod
    def messages(encoded="YQ==", text="quote [IMG]"):
        return [{"role": "user", "content": [{"type": "text", "text": text},
                                              {"type": "image_url", "image_url": {"url": "data:image/png;base64," + encoded}}]}]

    def test_expansion_and_same_shape_different_pixels_on_replay(self):
        h = self.harness(["o|k</s>"])
        first = chat(h, self.messages(), vision="not-a-path")
        keys, ids = h.gens()[0]
        self.assertEqual(ids[-7:], [-1, -1, 12, -1, -1, 13, 4])
        self.assertNotIn(10, ids)
        self.assertTrue(h.tok.decode(ids[:-7]).endswith("quote [IMG]"))
        self.assertEqual(first["usage"]["prompt_tokens"], len(ids))
        paths = [os.fsdecode(bytes.fromhex(word[7:])) for word in keys if word.startswith("vision=")]
        self.assertEqual(len(paths), 1)
        self.assertEqual(Path(paths[0]).parent, h.tmp)
        self.assertFalse(Path(paths[0]).exists())
        second = chat(h, self.messages())
        self.assertEqual(second["usage"]["prompt_tokens_details"]["cached_tokens"], len(ids) - 1)
        self.assertEqual((h.tmp / "picture weights.calls").read_bytes(), b"a")
        self.assertNotEqual(keys, h.gens()[1][0])  # fresh request-private file even on a hit
        history = self.messages("Yg==") + [{"role": "assistant", "content": "ok"}, {"role": "user", "content": "more"}]
        changed = chat(h, history)
        self.assertLessEqual(changed["usage"]["prompt_tokens_details"]["cached_tokens"], ids.index(-1))
        self.assertEqual((h.tmp / "picture weights.calls").read_bytes(), b"ab")
        self.assertFalse(list(h.tmp.glob("*.f32")))

    def test_literal_split_across_parts_and_duplicate_images(self):
        h = self.harness(["ok</s>"])
        messages = self.messages(text="quote [IM")
        parts = messages[0]["content"]
        parts.insert(1, {"type": "text", "text": "G]"})
        parts.append(parts[-1])
        chat(h, messages)
        _, ids = h.gens()[0]
        self.assertNotIn(10, ids)
        self.assertTrue(h.tok.decode(ids[:-13]).endswith("quote [IMG]"))
        self.assertEqual(ids[-13:], [-1, -1, 12, -1, -1, 13] * 2 + [4])
        self.assertEqual((h.tmp / "picture weights.calls").read_bytes(), b"a")

    def test_file_survives_a_hold_then_is_removed(self):
        h = self.harness(["[THINK]x|x|x|x", "ok</s>"])
        chat(h, self.messages(), reasoning_budget_tokens=3, max_tokens=512)
        keys = [[k for k in words if k.startswith("vision=")] for words, _ in h.gens()]
        self.assertEqual(len(keys), 2)
        self.assertTrue(keys[0])
        self.assertEqual(keys[0], keys[1])
        self.assertFalse(list(h.tmp.glob("*.f32")))

    def test_tool_history_argument_named_like_a_picture(self):
        h = self.harness(["ok</s>"])
        history = [{"role": "user", "content": "check"},
                   {"role": "assistant", "tool_calls": [{"id": "one", "type": "function",
                    "function": {"name": "check", "arguments": '{"[IMG]":"quote"}'}}]},
                   {"role": "tool", "tool_call_id": "one", "content": "done"}]
        chat(h, history + self.messages(text="next"))
        _, ids = h.gens()[0]
        self.assertNotIn(10, ids)
        self.assertIn('"[IMG]"', h.tok.decode(ids[:-7]))
        self.assertEqual(ids[-7:], [-1, -1, 12, -1, -1, 13, 4])

    def test_bad_image_or_oversize_prompt_leaves_no_file(self):
        h = self.harness(["ok</s>"])
        for messages in (self.messages("YmFk"), self.messages(text="x" * 4100)):
            code, _ = post_error(h.base + "/v1/chat/completions", {"model": "mistral-5-nano", "messages": messages})
            self.assertEqual(code, 400)
            self.assertFalse(list(h.tmp.glob("*.f32")))
        self.assertFalse(h.gens())
        chat(h, self.messages())
        self.assertEqual((h.tmp / "picture weights.calls").read_bytes(), b"baa")  # refused prompts never populate the cache

    def test_picture_support_requires_both_configuration_and_engine(self):
        with self.assertRaisesRegex(RuntimeError, "images=1"):
            self.harness(["ok</s>"], capable=False)
        h = self.harness(["ok</s>"], enabled=False)
        code, _ = post_error(h.base + "/v1/chat/completions", {"model": "mistral-5-nano", "messages": self.messages()})
        self.assertEqual(code, 400)
        self.assertFalse(h.gens())


if __name__ == "__main__":
    unittest.main()
