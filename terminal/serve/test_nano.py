"""Unit tests of Mistral 5 Nano's server kind (serve/nano_kind.py), its dialect (serve/nano_dialect.py) and the engine stand-in's reuse
rule (tools/nano_fake_engine.py, the same rule as engine/src/nano/serve.hpp).

They run on a small Nano-shaped GGUF written here (the real vocabulary's 1,000 control ids, the maker's chat template from
tests/data/nano, byte tokens and a few merges).  The real model's header is read only when STRATA_TEST_NANO_GGUF names it; the test
then takes the model lock (${XDG_RUNTIME_DIR:-/run/user/<uid>}/nano-model.lock) for the read.

    python -m pytest serve/test_nano.py
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

TERMINAL = Path(__file__).resolve().parents[1]
for p in (TERMINAL, TERMINAL / "tools"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import strata_tokenizer  # noqa: E402
from gguf_writer import GGUFWriter  # noqa: E402

from serve import nano_dialect, nano_kind, nano_pictures  # noqa: E402
from serve.frontend import ChatTemplate, RENDER_CALLS, literal_tags, unmark_think_literals  # noqa: E402

TEMPLATE = TERMINAL / "tests" / "data" / "nano" / "chat_template.jinja"
SPECIALS = {0: "<unk>", 1: "<s>", 2: "</s>", 3: "[INST]", 4: "[/INST]", 5: "[AVAILABLE_TOOLS]", 6: "[/AVAILABLE_TOOLS]",
            7: "[TOOL_RESULTS]", 8: "[/TOOL_RESULTS]", 9: "[TOOL_CALLS]", 10: "[IMG]", 11: "<pad>",
            12: "[IMG_BREAK]", 13: "[IMG_END]", 17: "[SYSTEM_PROMPT]",
            18: "[/SYSTEM_PROMPT]", 32: "[ARGS]", 33: "[CALL_ID]", 34: "[THINK]", 35: "[/THINK]", 36: "[MODEL_SETTINGS]",
            37: "[/MODEL_SETTINGS]"}
MERGES = (("a", "b"), ("o", "k"))
TOOLS = [{"type": "function", "function": {"name": "get_time", "description": "The time.",
                                           "parameters": {"type": "object", "properties": {"zone": {"type": "string"}}}}}]


def write_nano_gguf(path: Path, *, pre: str = "tekken-num3", template: str | None = None, add_bos: bool = True) -> Path:
    """A Nano-shaped GGUF header: ids 0..999 control tokens (the named ones at their real ids), then the 256 byte tokens, then MERGES."""
    b2u = strata_tokenizer.bytes_to_unicode()
    tokens = [SPECIALS.get(i, f"<SPECIAL_{i}>") for i in range(1000)] + [b2u[b] for b in range(256)]
    types = [3] * 1000 + [1] * 256
    merges = []
    for a, b in MERGES:
        merges.append(f"{a} {b}")
        tokens.append(a + b)
        types.append(1)
    w = GGUFWriter()
    w.add("general.architecture", "nemochonk")
    w.add("tokenizer.ggml.model", "gpt2")
    w.add("tokenizer.ggml.pre", pre)
    w.add("tokenizer.ggml.tokens", tokens)
    w.add("tokenizer.ggml.token_type", types, "array:i32")
    w.add("tokenizer.ggml.merges", merges)
    w.add("tokenizer.ggml.bos_token_id", 1, "u32")
    w.add("tokenizer.ggml.eos_token_id", 2, "u32")
    w.add("tokenizer.ggml.padding_token_id", 11, "u32")
    w.add("tokenizer.ggml.unknown_token_id", 0, "u32")
    w.add("tokenizer.ggml.add_bos_token", add_bos)
    w.add("tokenizer.chat_template", TEMPLATE.read_text(encoding="utf-8") if template is None else template)
    return w.write(path)


class Tmp(unittest.TestCase):
    def setUp(self):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.tmp = Path(d.name)


def assets(tmp: Path):
    return nano_kind.load_assets(write_nano_gguf(tmp / "nano.gguf"))


class ProjectionCache(Tmp):
    def setUp(self):
        super().setUp()
        self.calls = []
        self.weights = self.tmp / "weights"
        self.weights.touch()
        self.cfg = {"nano_vision": {"weights": str(self.weights), "python": sys.executable}}
        self.tok, self.template = assets(self.tmp)
        self.projections = self.tmp / "projections"

        def encode(command, *args, cancel=None):
            if command == "check":
                return {}
            options = dict(zip(args[::2], args[1::2]))
            data = options["--input"].read_bytes()
            self.calls.append(data)
            options["--output"].write_bytes(data[:1] * nano_pictures.ROW_BYTES)
            return {"rows": 1, "cols": 1, "ids": [10, 13]}

        helper = patch.object(nano_pictures.NanoPictures, "_run", side_effect=encode)
        helper.start()
        self.addCleanup(helper.stop)
        self.restart()

    def restart(self):
        with patch.dict(os.environ, XDG_RUNTIME_DIR=str(self.tmp)):
            self.reader = nano_pictures.NanoPictures(self.cfg, self.tok)

    def enable_session(self):
        self.cfg["nano_vision"]["session_cache"] = True
        self.cfg["nano_park_dir"] = str(self.tmp)
        self.restart()

    def picture(self, data, *, success=True):
        ids, path, pending = self.reader.build([10], ["same path"], lambda _: data)
        try:
            self.assertEqual(ids, [-1, 13])
            self.assertEqual(Path(path).read_bytes(), data[:1] * nano_pictures.ROW_BYTES)
            if success:
                self.reader.remember(path, pending)
        finally:
            Path(path).unlink()

    def native_service(self, *, vision=True):
        from serve import frontend, server
        engine = server.MockEngine(self.tok, ["ok"])
        engine.nemochonk_engine = True
        engine.info = {"images": 1, "image_rows": 1}
        native = ChatTemplate(TERMINAL / "data" / "nemochonk-chat_template.jinja")
        svc = server.Service(engine, self.tok, native, vision=self.reader if vision else None)
        self.addCleanup(frontend.use_family, frontend._FAMILY)
        svc.set_family("nemochonk")
        self.addCleanup(svc.drop_embeddings)
        return svc

    def test_native_nemochonk_projects_only_real_picture_markers(self):
        from serve import server
        svc = self.native_service()
        image = {"type": "image", "source": "data:image/png;base64,YQ=="}
        messages = [{"role": "user", "content": [
            {"type": "text", "text": "literal [IM"}, {"type": "text", "text": "G]"}, image]}]
        with patch.object(server.Vision, "load", return_value=b"a"):
            ids, _, _ = svc.prepare(messages, TOOLS, {"reasoning_effort": "high"}, 8)
        self.assertEqual(ids[0], 1)
        self.assertEqual(ids.count(-1), 1)
        self.assertEqual(ids[ids.index(-1) + 1], 13)
        self.assertNotIn(10, ids)
        self.assertEqual(Path(svc.embeddings.path).read_bytes(), b"a" * nano_pictures.ROW_BYTES)
        self.assertFalse(svc.embeddings.hy4)
        self.assertEqual(self.calls, [b"a"])

    def test_native_text_identical_with_and_without_projection(self):
        from serve import frontend, nemochonk_dialect as dialect, nemochonk_kind
        self.addCleanup(dialect.set_default, dialect.default_effort())
        plain, projected = self.native_service(vision=False), self.native_service()
        self.assertEqual(projected.family, "nemochonk")
        self.assertEqual(projected.stop_ids, plain.stop_ids)
        self.assertIs(projected.parser_cls, frontend.NemochonkOutputParser)
        messages = [{"role": "user", "content": "what is [IMG]?"}]
        for config, default in [({}, "high"), ({"reasoning_effort": "max"}, "max")]:
            dialect.set_default(nemochonk_kind.default_effort(config))
            for effort in (None, "low", "high", "max", "none", "medium", "xhigh"):
                kwargs = {"reasoning_effort": effort} if effort else {}
                with self.subTest(default=default, effort=effort):
                    actual = projected.encode_prompt(messages, TOOLS, kwargs)
                    self.assertEqual(actual, plain.encode_prompt(messages, TOOLS, kwargs))
                    if not effort:
                        self.assertEqual(actual, plain.encode_prompt(messages, TOOLS, {"reasoning_effort": default}))
        self.assertEqual(self.calls, [])

    def test_native_tool_pictures_stay_in_message_order(self):
        from serve import server
        svc = self.native_service()
        svc.engine.spawn = ("strata-nemochonk", ["--serve", "--image-rows"])
        messages = [{"role": "user", "content": "inspect"}]
        for label in ("b", "a"):
            messages.append({"role": "tool", "tool_call_id": label, "content": [
                {"type": "text", "text": "[IMG]"},
                {"type": "image", "source": label}]})
        with patch.object(server.Vision, "load", side_effect=lambda src, **kw: src.encode()), \
                patch.object(server.Vision, "normalize"):
            ids, _, _ = svc.prepare(messages, None, {}, 8)
        self.assertEqual(ids.count(-1), 2)
        self.assertEqual(self.calls, [b"b", b"a"])
        self.assertNotIn(10, ids)
        with self.assertRaisesRegex(ValueError, "user and tool"):
            svc.encode_prompt([{**messages[1], "role": "system"}], None, {})

    def test_native_projected_route_plain_text_and_json(self):
        from serve import server
        svc = self.native_service()
        self.assertTrue(svc.nemochonk)
        messages = [{"role": "user", "content": "literal [IMG]"}]
        kw = {"reasoning_effort": "high"}
        plain, _, _ = svc.prepare(messages, None, kw, 8)
        self.assertEqual(plain[0], 1)
        self.assertNotIn(10, plain)
        self.assertNotIn(-1, plain)
        self.assertIsNone(svc.embeddings.path)
        messages, _ = server.format_for(svc, {"type": "json_object"}, messages, kw)
        from serve import nemochonk_dialect
        self.assertEqual(kw["json_schema"], nemochonk_dialect.JSON_OBJECT_SCHEMA)
        structured, _, _ = svc.prepare(messages, None, kw, 8)
        self.assertNotEqual(plain, structured)
        self.assertNotIn(-1, structured)
        self.assertIsNone(svc.embeddings.path)
        self.assertEqual(self.calls, [])

    @unittest.skipUnless(sys.platform == "linux", "the native projected-row reader needs Linux")
    def test_native_session_cache_is_opt_in_and_private(self):
        from serve import nemochonk_kind
        args = ["--park", "private/session.ncp"]
        self.cfg["cwd"] = str(self.tmp)
        folder = self.tmp / "private"
        folder.mkdir(mode=0o700)
        self.assertNotIn("nano_park_dir", nemochonk_kind.image_reader_config(self.cfg, args))
        self.cfg["nano_vision"]["session_cache"] = True
        with self.assertRaisesRegex(ValueError, "private"):
            nemochonk_kind.image_reader_config(self.cfg, [])
        self.cfg = nemochonk_kind.image_reader_config(self.cfg, args)
        self.assertEqual(Path(self.cfg["nano_park_dir"]), folder)
        self.restart()
        self.picture(b"a")
        self.restart()
        self.picture(b"a")
        self.assertEqual(self.calls, [b"a"])
        folder.chmod(0o750)
        with self.assertRaisesRegex(ValueError, "private"):
            nemochonk_kind.image_reader_config(self.cfg, args)

    @unittest.skipUnless(sys.platform == "linux", "private launcher slots use Linux locks")
    def test_native_managed_projections_follow_lease_lifetime(self):
        from serve import nc_sessions, nemochonk_kind
        self.cfg["nano_vision"]["session_cache"] = True
        self.cfg = nemochonk_kind.image_reader_config(self.cfg, ["--park-dir", str(self.tmp)])
        tag = "b" * 32
        with nc_sessions.locked(self.tmp) as fd:
            nc_sessions.write(fd, "1.lease", tag.encode())
        self.restart()
        self.addCleanup(self.reader._input_guard.close)
        for i in range(2):
            ids, path, pending = self.reader.build([10], ["image"], lambda _: b"a")
            try:
                self.assertEqual(ids, [-1, 13])
                self.reader.remember_scoped(path, pending, tag)
                self.assertFalse(self.reader._cache)
                self.assertEqual(len(list(self.projections.glob("*.f32"))), 1)
            finally:
                Path(path).unlink()
        self.assertEqual(self.calls, [b"a"])
        self.reader.remember_scoped(None, {}, tag)
        self.assertFalse(list(self.projections.iterdir()))
        ids, path, pending = self.reader.build([10], ["image"], lambda _: b"b")
        try:
            with nc_sessions.locked(self.tmp) as fd:
                nc_sessions.retire(fd, 1)
                nc_sessions.write(fd, "1.lease", b"c" * 32)
            self.reader.remember_scoped(path, pending, tag)
            self.assertFalse(list(self.projections.iterdir()))
        finally:
            Path(path).unlink()

    @unittest.skipUnless(sys.platform == "linux", "private launcher slots use Linux locks")
    def test_resume_requires_this_run_and_an_existing_child(self):
        import hashlib
        from serve import nc_sessions
        headers = {"X-Strata-Run": "a" * 64, "X-Session-Id": "child"}
        with nc_sessions.locked(self.tmp) as fd:
            nc_sessions.write(fd, ".run", b"a" * 64)
            for i in [0, 1]:
                nc_sessions.write(fd, f"{i}.lease", str(i).encode() * 32)
                nc_sessions.write(fd, f"{i}.route", hashlib.sha256(b"child").hexdigest().encode())
        self.assertEqual(nc_sessions.resumed_child(self.tmp, headers), "nc-" + "1" * 32)
        for key in headers:
            self.assertFalse(nc_sessions.resumed_child(self.tmp, {**headers, key: "b" * 64}))
        with nc_sessions.locked(self.tmp) as fd:
            nc_sessions.retire(fd, 1)
        self.assertFalse(nc_sessions.resumed_child(self.tmp, headers))

    def test_only_success_is_cached_and_content_weights_and_settings_must_match(self):
        self.picture(b"a", success=False)
        self.picture(b"a")
        self.picture(b"a")
        self.picture(b"b")
        replacement = self.tmp / "replacement"
        replacement.touch()
        replacement.replace(self.weights)
        self.picture(b"b")
        self.reader.threads += 1
        self.picture(b"b")
        self.assertEqual(self.calls, [b"a", b"a", b"b", b"b", b"b"])

    def test_byte_and_entry_limits_evict_least_recently_used(self):
        for limit in ({"CACHE_ENTRIES": 2}, {"CACHE_BYTES": 2 * nano_pictures.ROW_BYTES}):
            self.reader._cache.clear()
            self.calls.clear()
            with self.subTest(limit=limit), patch.multiple(nano_pictures, **limit):
                for data in (b"a", b"b", b"a", b"c", b"a", b"b"):
                    self.picture(data)
                self.assertEqual(self.calls, [b"a", b"b", b"c", b"b"])
                self.assertEqual(len(self.reader._cache), 2)

    def test_cache_hit_rechecks_row_budget_and_cleans_up(self):
        self.picture(b"a")
        with patch.object(nano_pictures, "MAX_ROWS", 1), self.assertRaisesRegex(ValueError, "at most"):
            self.reader.build([10, 10], [b"a", b"a"], bytes)
        self.assertEqual(self.calls, [b"a"])
        self.assertFalse(list(self.tmp.glob("*.f32")))

    @unittest.skipUnless(os.name == "posix", "private Nano folders require POSIX ownership and permissions")
    def test_session_needs_flag_and_private_park_folder(self):
        self.cfg["nano_park_dir"] = str(self.tmp)
        self.restart()
        self.picture(b"a")
        self.assertFalse(self.projections.exists())
        self.cfg.pop("nano_park_dir")
        self.cfg["nano_vision"]["session_cache"] = True
        self.restart()
        self.picture(b"a")
        self.assertFalse(self.projections.exists())
        self.tmp.chmod(0o755)
        self.enable_session()
        self.picture(b"a")
        self.assertFalse(self.projections.exists())
        self.tmp.chmod(0o700)
        elsewhere = self.tmp / "elsewhere"
        elsewhere.mkdir(mode=0o700)
        self.projections.symlink_to(elsewhere, target_is_directory=True)
        self.restart()
        self.picture(b"a")
        self.assertFalse(list(elsewhere.iterdir()))

    @unittest.skipUnless(os.name == "posix", "private Nano folders require POSIX ownership and permissions")
    def test_session_survives_restart_but_invalidates_on_config_weights_or_helper_changes(self):
        self.enable_session()
        image = b"a private screenshot"
        self.picture(image, success=False)
        self.assertFalse(list(self.projections.glob("*.f32")))
        self.picture(image)
        self.restart()
        self.picture(image)
        self.assertEqual(self.calls, [image, image])
        entry, = self.projections.iterdir()
        self.assertNotIn(image, entry.read_bytes())
        self.assertEqual(entry.stat().st_mode & 0o777, 0o600)
        self.assertEqual(self.projections.stat().st_mode & 0o777, 0o700)
        self.cfg["nano_vision"]["max_edge"] = 56
        self.restart()
        self.picture(image)
        self.weights.write_bytes(b"changed")
        self.restart()
        self.picture(image)
        with patch.object(nano_pictures, "HELPER", self.weights):
            self.restart()
            self.picture(image)
        self.assertEqual(self.calls, [image] * 5)

    @unittest.skipUnless(os.name == "posix", "private Nano folders require POSIX ownership and permissions")
    def test_projection_cache_misses_after_encoder_upgrade(self):
        self.enable_session()
        self.reader._versions = ["3.13", "2.10"]
        self.picture(b"a")
        self.restart()
        self.reader._versions = ["3.13", "2.11"]
        self.picture(b"a")
        self.picture(b"a")
        self.assertEqual(self.calls, [b"a", b"a"])

    @unittest.skipUnless(os.name == "posix", "private Nano folders require POSIX ownership and permissions")
    def test_session_rejects_bad_keys_dimensions_sizes_checksums_and_unsafe_files(self):
        self.enable_session()
        self.picture(b"a")
        entry, = self.projections.iterdir()
        good = entry.read_bytes()
        broken_grid = good[:32] + bytes(8) + good[40:]
        for bad in (b"", bytes(32) + good[32:], broken_grid, good[:-1], good + b"x",
                    good[:40] + b"b" + good[41:], good[:-1] + bytes([good[-1] ^ 1])):
            entry.write_bytes(bad)
            self.restart()
            self.picture(b"a")
            self.assertEqual(entry.read_bytes(), good)
        entry.chmod(0o644)
        self.restart()
        self.picture(b"a")
        self.assertEqual(len(self.calls), 9)
        entry.chmod(0o600)
        entry.rename(self.tmp / "target")
        entry.symlink_to(self.tmp / "target")
        self.restart()
        self.picture(b"a")
        self.assertEqual(len(self.calls), 10)
        self.assertTrue(entry.is_symlink())
        self.assertEqual((self.tmp / "target").read_bytes(), good)

    @unittest.skipUnless(os.name == "posix", "private Nano folders require POSIX ownership and permissions")
    def test_session_limits_include_headers(self):
        self.enable_session()
        with patch.object(nano_pictures, "CACHE_ENTRIES", 2):
            for data in (b"a", b"b", b"c"):
                self.picture(data)
            self.assertEqual(len(list(self.projections.iterdir())), 2)
        with patch.object(nano_pictures, "CACHE_BYTES", 2 * nano_pictures.ROW_BYTES):
            self.picture(b"d")
            self.assertEqual(len(list(self.projections.iterdir())), 1)
            self.assertLessEqual(sum(p.stat().st_size for p in self.projections.iterdir()), nano_pictures.CACHE_BYTES)


# ---------------------------------------------------------------------------------------------------- run config

class EngineArgs(Tmp):
    def cfg(self, **kw):
        exe = self.tmp / "strata-nano"
        exe.write_bytes(b"engine v1")
        model = write_nano_gguf(self.tmp / "nano.gguf")
        cfg = {"arch": "nano", "exe": str(exe), "args": ["--model", str(model), "--ctx", "262144"]}
        cfg.update(kw)
        return cfg

    def test_the_args_pass_checked(self):
        self.assertEqual(nano_kind.engine_args(self.cfg()), self.cfg()["args"])
        self.assertTrue(nano_kind.is_nano(self.cfg()))

    def test_refusals(self):
        bad = [dict(args=["--ctx", "8"]), dict(args=["--model", "m", "--model", "m", "--ctx", "8"]),
               dict(args=["--model", "m", "--ctx", "262145"]), dict(args=["--model", "m", "--ctx", "0"]),
               dict(args=["--model", "m", "--ctx", "8", "--conversation-key", "ab"]), dict(exe="component:strata-nano"),
               dict(vision=True), dict(parallel=2), dict(replicas=2), dict(lazy_load=True), dict(nano_history="no")]
        for kw in bad:
            with self.subTest(kw=kw), self.assertRaises(ValueError):
                nano_kind.engine_args(self.cfg(**kw))

    def test_history_switch(self):
        self.assertTrue(nano_kind.history_on(self.cfg()))
        self.assertFalse(nano_kind.history_on(self.cfg(nano_history=False)))

    def test_cpu_vision_settings(self):
        opts = {"python": "python", "weights": "vision.safetensors"}
        cfg = self.cfg()
        self.assertEqual(nano_kind.engine_args({**cfg, "nano_vision": opts}), cfg["args"])
        for bad in (None, True, {}, {"python": "p"}, {**opts, "max_edge": 27}, {**opts, "max_edge": 1541},
                    {**opts, "threads": 0}, {**opts, "threads": True}, {**opts, "image": "untrusted"},
                    {**opts, "session_cache": 1}):
            with self.subTest(bad=bad), self.assertRaisesRegex(ValueError, "nano_vision"):
                nano_kind.engine_args({**cfg, "nano_vision": bad})

    def test_cpu_vision_matches_sources_in_template_order(self):
        calls = [{"role": "assistant", "tool_calls": [{"id": key, "function": {"name": key}} for key in ("a", "b")]}]
        results = [{"role": "tool", "tool_call_id": key, "content": [{"type": "text", "text": key or "missing"},
                                                                      {"type": "image", "source": key or "missing"}]}
                   for key in ("unknown", "b", None, "a")]
        ordered = nano_pictures.ordered_sources(calls + results, [10] * len(results))
        self.assertEqual(ordered, ["a", "b", "unknown", "missing"])
        _, template = assets(self.tmp)
        actual = template.render(calls + results, **template.nano_specials)
        self.assertTrue(actual.endswith("".join(f"[TOOL_RESULTS]{key}[IMG][/TOOL_RESULTS]" for key in ordered)))
        with self.assertRaisesRegex(ValueError, "ambiguous"):
            nano_pictures.ordered_sources(calls * 2 + results, [10] * len(results))
        with self.assertRaisesRegex(ValueError, "do not match"):
            nano_pictures.ordered_sources(calls + results, [10])
        with self.assertRaisesRegex(ValueError, "at most"):
            nano_pictures.ordered_sources(results * (nano_pictures.MAX_ROWS // len(results) + 1), [])

    def test_the_conversation_key_covers_every_arithmetic_switch(self):
        cfg = self.cfg()
        exe = cfg["exe"]
        base = nano_kind.conversation_key(cfg, exe, {})
        self.assertEqual(base, nano_kind.conversation_key(cfg, exe, {"HOME": "/elsewhere"}))     # an unrelated variable: same key
        changed = [nano_kind.conversation_key(self.cfg(args=cfg["args"] + ["--tile", "64"]), exe, {}),
                   nano_kind.conversation_key(cfg, exe, {"STRATA_NANO_ANY": "1"}),
                   nano_kind.conversation_key(cfg, exe, {"CUDA_VISIBLE_DEVICES": "1,0"})]
        Path(exe).write_bytes(b"engine v2")
        changed.append(nano_kind.conversation_key(cfg, exe, {}))
        Path(exe).write_bytes(b"engine v1")
        with open(cfg["args"][1], "ab") as fh:
            fh.write(b"\0")
        changed.append(nano_kind.conversation_key(cfg, exe, {}))
        self.assertEqual(len({base, *changed}), 6)
        args = nano_kind.with_conversation_key(cfg["args"], cfg, exe, {})
        self.assertEqual(args[-2:], ["--conversation-key", changed[-1]])

    @unittest.skipUnless(os.name == "posix", "private Nano folders require POSIX ownership and permissions")
    def test_parking_is_scoped_to_private_folder_and_key(self):
        cfg = self.cfg(nano_park_dir=str(self.tmp))
        args = nano_kind.with_conversation_key(cfg["args"], cfg, cfg["exe"], {})
        self.assertEqual(args[-2:], ["--park", str(self.tmp.resolve() / (args[-3] + ".nck"))])
        with self.assertRaisesRegex(ValueError, "nano_park_dir"):
            nano_kind.engine_args({**cfg, "args": cfg["args"] + ["--park", "other"]})
        self.tmp.chmod(0o755)
        with self.assertRaisesRegex(ValueError, "private directory"):
            nano_kind.with_conversation_key(cfg["args"], cfg, cfg["exe"], {})

    def test_inherited_lock_descriptors(self):
        cfg = self.cfg()
        exe = cfg["exe"]
        with open(os.devnull, "rb") as a, open(os.devnull, "rb") as b:
            fds = (a.fileno(), b.fileno())
            args = cfg["args"] + ["--model-lock-fd", str(fds[0]), "--lock-fd", str(fds[1])]
            self.assertEqual(nano_kind.inherited_fds(args), fds)
            # the numbers are plumbing: the conversation key does not change with them
            self.assertEqual(nano_kind.conversation_key(self.cfg(args=args), exe, {}), nano_kind.conversation_key(cfg, exe, {}))
            with self.assertRaises(ValueError):
                nano_kind.inherited_fds(cfg["args"] + ["--model-lock-fd", str(fds[0])])
        with self.assertRaises(OSError):
            nano_kind.inherited_fds(cfg["args"] + ["--model-lock-fd", "1000000", "--lock-fd", "1000001"])
        self.assertEqual(nano_kind.inherited_fds(cfg["args"]), ())

    @unittest.skipUnless(sys.platform == "linux", "lock inheritance checks require /proc/self/fd")
    def test_held_lock_descriptors(self):
        import fcntl
        cfg = self.cfg()
        with tempfile.TemporaryDirectory() as run:
            old = os.environ.get("XDG_RUNTIME_DIR")
            os.environ["XDG_RUNTIME_DIR"] = run
            try:
                m = os.open(os.path.join(run, "nano-model.lock"), os.O_WRONLY | os.O_CREAT | os.O_APPEND)
                g = os.open(os.path.join(run, "gpu.lock"), os.O_WRONLY | os.O_CREAT | os.O_APPEND)
                args = cfg["args"] + ["--model-lock-fd", str(m), "--lock-fd", str(g)]
                with self.assertRaises(ValueError):          # free locks are refused, not taken
                    nano_kind.held_lock_fds(args)
                fcntl.flock(m, fcntl.LOCK_EX)
                fcntl.flock(g, fcntl.LOCK_EX)
                self.assertEqual(nano_kind.held_lock_fds(args), (m, g))
                with self.assertRaises(ValueError):          # the pair the wrong way round
                    nano_kind.held_lock_fds(cfg["args"] + ["--model-lock-fd", str(g), "--lock-fd", str(m)])
                with self.assertRaises(ValueError):          # a GPU lock held without the model lock: refused, never waited under
                    nano_kind.take_lock_pair(0.05, say=lambda _: None)
                os.close(m)
                os.close(g)
                m2, g2 = nano_kind.take_lock_pair(0.05, say=lambda _: None)   # free: taken in order
                os.close(m2)
                os.close(g2)
            finally:
                if old is None:
                    os.environ.pop("XDG_RUNTIME_DIR", None)
                else:
                    os.environ["XDG_RUNTIME_DIR"] = old

    def test_the_engine_must_echo_its_key(self):
        class Engine:
            closed = False

            def __init__(self, told):
                self.spawn = ("exe", ["--serve", "--conversation-key", "00ab"], None, None, None, False, None)
                self.info = {} if told is None else {"conversation_key": told}

            def close(self):
                self.closed = True

        nano_kind.check_engine_key(Engine("00ab"))
        for told in (None, "ffff", 171):
            e = Engine(told)
            with self.subTest(told=told), self.assertRaises(SystemExit):
                nano_kind.check_engine_key(e)
            self.assertTrue(e.closed)
        digits = Engine(12)                 # INFO reads an all-digit value as a number: 0012 comes back as 12
        digits.spawn = ("exe", ["--conversation-key", "0012"], None, None, None, False, None)
        nano_kind.check_engine_key(digits)


# ---------------------------------------------------------------------------------------------------- assets, template

class Assets(Tmp):
    def test_the_header_gives_tokenizer_and_template(self):
        tok, template = assets(self.tmp)
        self.assertEqual(nano_kind.stop_ids(tok), {2})
        self.assertEqual(template.nano_specials, {"bos_token": "<s>", "eos_token": "</s>"})
        self.assertTrue(template._is_nano)

    def test_a_header_that_is_not_nano_is_refused(self):
        for kw in (dict(pre="tekken"), dict(template="{{ messages }}"), dict(add_bos=False)):
            with self.subTest(kw=kw), self.assertRaises(ValueError):
                nano_kind.load_assets(write_nano_gguf(self.tmp / "x.gguf", **kw))

    @unittest.skipUnless(os.environ.get("STRATA_TEST_NANO_GGUF"), "STRATA_TEST_NANO_GGUF names the real model")
    @unittest.skipUnless(os.name == "posix", "the model lock requires flock")
    def test_the_real_header(self):
        import fcntl
        lock = Path(os.environ.get("XDG_RUNTIME_DIR") or f"/run/user/{os.getuid()}") / "nano-model.lock"
        with open(lock, "ab") as fh:
            fcntl.flock(fh, fcntl.LOCK_EX)
            tok, template = nano_kind.load_assets(Path(os.environ["STRATA_TEST_NANO_GGUF"]))
        self.assertEqual(template.source, TEMPLATE.read_text(encoding="utf-8"))
        self.assertEqual(nano_kind.stop_ids(tok), {2})


def render(template, messages, tools=None, **kw):
    return template.render(messages, tools=nano_dialect.template_tools(tools),
                           **nano_dialect.template_kwargs(kw, template.nano_specials))


class Template(Tmp):
    def setUp(self):
        super().setUp()
        self.tok, self.template = assets(self.tmp)

    def test_nano_and_nemochonk_keep_their_own_settings_for_the_same_tags(self):
        pack = ChatTemplate(TERMINAL / "tests" / "data" / "nemochonk" / "chat_template.jinja")
        messages = [{"role": "user", "content": "q"}]
        schema = {"type": "object"}
        calls = []
        token = RENDER_CALLS.set(calls)
        try:
            nano = render(self.template, messages, reasoning_effort="none", json_schema=schema)
            nemo = pack.render(messages, reasoning_effort="none", json_schema=schema)
        finally:
            RENDER_CALLS.reset(token)
        self.assertEqual(nano, '<s>[MODEL_SETTINGS]{"json_schema": {"type": "object"}, "reasoning_effort": "low"}[/MODEL_SETTINGS][INST]q[/INST]')
        self.assertEqual(nemo, '<s>[MODEL_SETTINGS]{"json_schema": {"type": "object"}}[/MODEL_SETTINGS][INST]q[/INST][THINK][/THINK]')
        self.assertEqual(len(calls), 2)
        self.assertEqual(calls[0]["json_schema"], schema)
        self.assertEqual(json.loads(calls[1]["model_settings"]), {"json_schema": schema})

    def test_one_bos_and_the_settings(self):
        text = render(self.template, [{"role": "user", "content": "hi"}])
        self.assertEqual(text, '<s>[MODEL_SETTINGS]{"reasoning_effort": "high"}[/MODEL_SETTINGS][INST]hi[/INST]')
        ids = self.tok.encode(text, parse_special=True)
        self.assertEqual(ids.count(1), 1)
        self.assertEqual(ids[0], 1)

    def test_effort_words(self):
        for word, level in (("none", "low"), ("minimal", "low"), ("low", "low"), ("medium", "high"), ("high", "high"),
                            ("xhigh", "max"), ("max", "max")):
            with self.subTest(word=word):
                text = render(self.template, [{"role": "user", "content": "q"}], reasoning_effort=word)
                self.assertIn(f'"reasoning_effort": "{level}"', text)
        self.assertIn('"low"', render(self.template, [{"role": "user", "content": "q"}], enable_thinking=False))
        with self.assertRaises(ValueError):
            nano_dialect.normalize_effort("extreme")

    def test_schema_and_tools(self):
        schema = {"type": "object", "properties": {"n": {"type": "integer"}}}
        text = render(self.template, [{"role": "user", "content": "q"}], TOOLS, json_schema=schema)
        settings = json.dumps({"json_schema": schema, "reasoning_effort": "high"}, ensure_ascii=False)
        self.assertIn("[MODEL_SETTINGS]" + settings + "[/MODEL_SETTINGS]", text)
        self.assertIn("[AVAILABLE_TOOLS]", text)
        self.assertIn('"name": "get_time"', text)
        bare = render(self.template, [{"role": "user", "content": "q"}], [t["function"] for t in TOOLS])
        self.assertEqual(bare, render(self.template, [{"role": "user", "content": "q"}], TOOLS))

    def test_control_text_inside_the_schema_stays_text(self):
        """The maker's library (mistral_common 1.13.1) encodes the settings JSON with the plain encoder between the two delimiter tokens."""
        literals = literal_tags(self.tok.control_tokens)
        schema = {"type": "object", "properties": {"[THINK]": {"type": "string", "description": "say [/MODEL_SETTINGS] [INST]"}}}
        kw, changed = nano_dialect.mark_settings({"json_schema": schema}, literals)
        self.assertTrue(changed)
        text, plain = unmark_think_literals(render(self.template, [{"role": "user", "content": "q"}], **kw), literals)
        ids = self.tok.encode(text, parse_special=True, plain=plain)
        settings = json.dumps({"json_schema": schema, "reasoning_effort": "high"}, ensure_ascii=False)
        self.assertEqual(ids[:2], [1, 36])
        end = ids.index(37)
        self.assertEqual(ids[2:end], self.tok.encode(settings, parse_special=False))
        self.assertEqual(ids[end:end + 2], [37, 3])
        self.assertEqual(nano_dialect.mark_settings({"json_schema": {"type": "object"}}, literals)[1], False)


# ---------------------------------------------------------------------------------------------------- the reply

def run_parser(pieces, *, tools=TOOLS, reason="stop"):
    """pieces: (text, is_special) per token."""
    parser = nano_dialect.NanoOutputParser(tools=[t["function"] for t in tools] if tools else None, stream_tools=True)
    events = []
    for text, special in pieces:
        events += parser.feed_token(text, is_special=special)
    events += parser.finish(reason)
    return parser, events


def joined(events, kind):
    return "".join(e.text for e in events if e.kind == kind)


def calls(events):
    return [(e.call.name, e.call.arguments) for e in events if e.kind == "tool_call"]


class Reply(unittest.TestCase):
    def test_reasoning_answer_call(self):
        _, ev = run_parser([("[THINK]", True), ("plan", False), ("[/THINK]", True), ("Sure.", False), ("[TOOL_CALLS]", True),
                            ("get_time", False), ("[ARGS]", True), ('{"zone": ', False), ('"UTC"}', False)])
        self.assertEqual(joined(ev, "reasoning"), "plan")
        self.assertEqual(joined(ev, "content"), "Sure.")
        self.assertEqual(calls(ev), [("get_time", {"zone": "UTC"})])

    def test_two_calls(self):
        _, ev = run_parser([("[TOOL_CALLS]", True), ("get_time", False), ("[ARGS]", True), ("{}", False),
                            ("[TOOL_CALLS]", True), ("get_time", False), ("[ARGS]", True), ('{"zone": "CET"}', False)])
        self.assertEqual(calls(ev), [("get_time", {}), ("get_time", {"zone": "CET"})])

    def test_tags_spelled_by_ordinary_tokens_are_text(self):
        _, ev = run_parser([("[THINK]", False), ("x", False), ("[TOOL_CALLS]", False), ("get_time", False)])
        self.assertEqual(joined(ev, "content"), "[THINK]x[TOOL_CALLS]get_time")
        self.assertEqual(calls(ev), [])

    def test_prose_that_spells_a_call_is_no_call(self):
        prose = '<tool_call>\n{"name": "get_time", "arguments": {}}\n</tool_call>'
        for text in (prose, "```json\n" + prose + "\n```"):
            with self.subTest(text=text):
                _, ev = run_parser([(text, False)])
                self.assertEqual(calls(ev), [])
                self.assertEqual(joined(ev, "content"), text)

    def test_a_cut_call_is_not_completed(self):
        cases = [[("[TOOL_CALLS]", True), ("get_time", False)],                                   # cut before [ARGS]
                 [("[TOOL_CALLS]", True), ("get_time", False), ("[ARGS]", True), ('{"zone": "UTC"}', False)]]   # args whole, cut by length
        for pieces in cases:
            with self.subTest(pieces=pieces):
                _, ev = run_parser(pieces, reason="length")
                self.assertEqual(calls(ev), [])
        _, ev = run_parser([("[TOOL_CALLS]", True), ("get_time", False)], reason="stop")      # a name with no [ARGS]: no invented {}
        self.assertEqual(calls(ev), [])

    def test_reasoning_now_and_clean(self):
        parser = nano_dialect.NanoOutputParser()
        parser.feed_token("[THINK]", is_special=True)
        self.assertTrue(parser.reasoning_now)
        self.assertTrue(parser.clean)              # the budget may close the reasoning here
        parser.feed_token("[/THINK]", is_special=True)
        self.assertFalse(parser.reasoning_now)

    def test_text_form(self):
        parser = nano_dialect.NanoOutputParser(tools=[t["function"] for t in TOOLS], stream_tools=True)
        ev = []
        for chunk in ("[TH", "INK]r[/THINK]ok[TOOL_", "CALLS]get_time[ARGS]{}"):
            ev += parser.feed(chunk)
        ev += parser.finish("stop")
        self.assertEqual((joined(ev, "reasoning"), joined(ev, "content"), calls(ev)), ("r", "ok", [("get_time", {})]))

    def test_force_text(self):
        self.assertEqual(nano_dialect.force_text("<tool_call>\n<function=get_time>\n"), "[TOOL_CALLS]get_time[ARGS]")
        self.assertEqual(nano_dialect.force_text("<tool_call>\n"), "[TOOL_CALLS]")
        self.assertIsNone(nano_dialect.force_text(None))


# ---------------------------------------------------------------------------------------------------- formats, sampling, history

class Formats(unittest.TestCase):
    def test_json_object_is_one_object(self):
        msgs = [{"role": "user", "content": "q"}]
        out, validator, schema = nano_kind.prepare_format({"type": "json_object"}, msgs)
        self.assertIs(out, msgs)
        self.assertEqual(schema, {"type": "object"})
        self.assertTrue(list(validator.iter_errors([1, 2])))
        self.assertFalse(list(validator.iter_errors({"a": 1})))

    def test_json_schema_goes_into_the_settings(self):
        schema = {"type": "object", "properties": {"a": {"type": "integer"}}, "required": ["a"]}
        msgs = [{"role": "user", "content": "q"}]
        out, validator, got = nano_kind.prepare_format({"type": "json_schema", "json_schema": {"name": "x", "schema": schema}}, msgs)
        self.assertEqual(got, schema)
        self.assertIs(out, msgs)                                  # no instruction text added to the messages
        self.assertTrue(list(validator.iter_errors([])))          # not one object: rejected with or without jsonschema
        from serve import structured
        if structured.jsonschema_modules():                        # the schema itself is checked only with jsonschema installed
            self.assertTrue(list(validator.iter_errors({})))

    def test_no_format(self):
        self.assertEqual(nano_kind.prepare_format(None, ["m"]), (["m"], None, None))

    def test_refusals(self):
        for req in ({"logprobs": True}, {"frequency_penalty": 0.5}, {"repetition_penalty": 1.1}):
            with self.subTest(req=req), self.assertRaises(ValueError):
                nano_kind.refuse(req)
        nano_kind.refuse({"frequency_penalty": 0, "presence_penalty": 0.0})

    def test_the_sampling_tables_agree(self):
        from serve.server_parts import http_api
        self.assertEqual(http_api.MODEL_CARD_SAMPLING["nano"], nano_kind.MODEL_CARD_SAMPLING)
        self.assertEqual(http_api.FAMILY_MODEL_NAMES["nano"], nano_kind.MODEL_NAME)
        self.assertEqual(nano_kind.sampling_keys({"temperature": 1.0, "top_p": 1.0, "min_p": 0.005, "top_k": True}),
                         " temperature=1.0 top_p=1.0 min_p=0.005")


class History(Tmp):
    def test_the_models_own_split_comes_back(self):
        tok, template = assets(self.tmp)
        hist = nano_kind.NanoHistory(tok, 4096)
        a, b = tok.encode("a", parse_special=False)[0], tok.encode("b", parse_special=False)[0]
        prompt = tok.encode(render(template, [{"role": "user", "content": "q"}]), parse_special=True)
        output = [34, a, b, 35, a, b, 2]                       # [THINK]a b[/THINK]a b</s>: "ab" written as two tokens, twice
        hist.remember(prompt, output)
        text = render(template, [{"role": "user", "content": "q"}, {"role": "assistant", "content": "ab", "reasoning_content": "ab"},
                                 {"role": "user", "content": "next"}])
        canonical = tok.encode(text, parse_special=True)
        self.assertEqual(canonical[:len(prompt)], prompt)
        self.assertNotEqual(canonical[len(prompt):len(prompt) + len(output)], output)     # the canonical encoding merges "ab"
        restored = hist.restore(canonical)
        self.assertEqual(restored[:len(prompt) + len(output)], prompt + output)


# ---------------------------------------------------------------------------------------------------- the engine stand-in's reuse rule

def load_fake():
    import importlib.util
    spec = importlib.util.spec_from_file_location("nano_fake_engine", TERMINAL / "tools" / "nano_fake_engine.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def seq(n, base):
    return list(range(base, base + n))


class FakeEngineReuse(unittest.TestCase):
    """The cases of engine/tests/nano/serve_proto.cpp, on the Python stand-in: the two must not drift apart."""

    def setUp(self):
        self.Committed = load_fake().Committed

    def test_reuse_plan(self):
        c = self.Committed(8)
        p1 = seq(20, 100)
        self.assertEqual(c.run(p1, [7, 8, 9, 2]), 0)
        self.assertEqual(len(c.tokens), 23)
        self.assertEqual(c.marks, {8, 16, 19, 20})
        self.assertEqual(c.plan(p1 + [7, 8, 9, 2, 50]), (23, False))
        edit = list(p1)
        edit[13] = 1
        self.assertEqual(c.plan(edit), (8, True))
        self.assertEqual(c.plan(p1 + [7, 99]), (20, True))
        self.assertEqual(c.plan(seq(5, 100))[0], 0)
        self.assertEqual(c.plan(p1), (19, True))

    def test_edited_chain(self):
        c = self.Committed(8)
        c.run(seq(5, 100), [2])
        second = seq(7, 100)
        second[1] = 1
        self.assertEqual(c.run(second, [2]), 0)
        self.assertEqual(c.marks, {6, 7})
        third = list(second)
        third[5] = 2
        self.assertEqual(c.plan(third), (0, True))
        d = self.Committed(8)
        d.run(seq(7, 100), [40, 41, 42, 2])
        self.assertIn(8, d.marks)
        branch = d.tokens[:8] + [77, 5]
        self.assertEqual(d.plan(branch), (8, True))

    def test_mark_cap_and_peak(self):
        d = self.Committed(8)
        q = seq(3, 100)
        for turn in range(4):
            d.run(q, [60 + turn, 2])
            q = d.tokens + [200 + 10 * turn + i for i in range(4)]
        self.assertEqual(sum(1 for m in d.marks if m % 8), load_fake().PROMPT_MARKS_KEPT)
        e = self.Committed(8)
        p = seq(17, 100)
        for n in (3, 6, 17):
            e.run(p[:n], [2])
        self.assertEqual(e.marks, {3, 5, 6, 8, 16, 17})


if __name__ == "__main__":
    unittest.main()
