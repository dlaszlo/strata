"""Private launcher grants survive model swaps, never reassignment."""
import os
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from serve import nc_sessions as slots


@unittest.skipUnless(sys.platform == "linux", "managed Linux slots")
class ManagedSessions(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.env = dict(STRATA_SESSION_ENGINE="tess", STRATA_SESSION_DIR=str(self.root))
        self.exe = self.root / "engine"
        self.exe.write_bytes(b"engine")

    def identity(self, *args):
        return slots.engine_env(self.exe, args, self.root, self.env)["STRATA_SESSION_IDENTITY"]

    def test_automatic_budget_cannot_change_managed_identity(self):
        from serve import server
        with patch.dict(os.environ, self.env), patch.object(server, "engine_has_text", return_value=True):
            for family in ("qwen4", "qwen4one", "ornith"):
                os.environ["STRATA_SESSION_ENGINE"] = family
                args = ["--serve"]
                expected = args if family == "ornith" else [*args, "--conversation-cache-mib", "0"]
                self.assertEqual(server.conversation_cache_budget_args(args, str(self.exe)), expected)
                explicit = [*args, "--conversation-cache-mib", "2048"]
                self.assertEqual(server.conversation_cache_budget_args(explicit, str(self.exe)), explicit)

    def test_native_nano_env_supplies_engine_and_picture_reader(self):
        from serve import nemochonk_kind, server
        self.env["STRATA_SESSION_ENGINE"] = "nano"
        args = ["--model", "model.gguf", "--deterministic"]
        cfg = dict(arch="nemochonk", exe="strata-nemochonk", args=args.copy())
        with patch.dict(os.environ, self.env):
            effective = server.engine_args(cfg)
            self.assertEqual(effective, args + ["--park-dir", str(self.root)])
            self.assertEqual(cfg["args"], args)
            self.assertEqual(server.engine_args(cfg), effective)
            cfg["nano_vision"] = dict(python="python", weights="vision.safetensors", session_cache=True)
            with_images = server.engine_args(cfg)
            reader = nemochonk_kind.image_reader_config(cfg, with_images)
            self.assertTrue(reader["_nc_sessions"])
            self.assertEqual(reader["nano_park_dir"], str(self.root))
            self.assertIn("--image-rows", with_images)
            slots.engine_env(cfg["exe"], with_images, ".", self.env)
            with self.assertRaisesRegex(ValueError, "native NemoChonk"):
                slots.engine_env("strata", with_images, ".", self.env)
            self.root.chmod(0o750)
            with self.assertRaisesRegex(OSError, "unsafe"):
                slots.engine_env(cfg["exe"], effective, ".", self.env)

    def test_native_nano_direct_and_managed_settings_are_exclusive(self):
        from serve import nemochonk_kind
        self.env["STRATA_SESSION_ENGINE"] = "nano"
        base = ["--model", "model.gguf", "--deterministic"]
        with patch.dict(os.environ, {}, clear=True):
            self.assertEqual(nemochonk_kind.engine_args({"args": base}), base)
            for flag in ("--park", "--park-dir"):
                args = base + [flag, "private"]
                self.assertEqual(nemochonk_kind.engine_args({"args": args}), args)
                with self.assertRaisesRegex(ValueError, "choose STRATA_SESSION_DIR"):
                    nemochonk_kind.engine_args({"args": args, "env": self.env})
            for env in ({"STRATA_SESSION_ENGINE": "nano"}, {"STRATA_SESSION_DIR": str(self.root)},
                        dict(self.env, STRATA_SESSION_DIR="relative"), dict(self.env, STRATA_SESSION_ENGINE="tess")):
                with self.subTest(env=env), self.assertRaisesRegex(ValueError, "STRATA_SESSION_ENGINE=nano"):
                    nemochonk_kind.engine_args({"args": base, "env": env})
            with self.assertRaisesRegex(ValueError, "deterministic"):
                nemochonk_kind.engine_args({"args": base[:-1], "env": self.env})

    def test_identity(self):
        model = self.root / "model.gguf"
        model.write_bytes(b"weights")
        key = self.identity("--native", model)
        self.assertEqual(key, self.identity("--native", model))
        self.assertNotEqual(key, self.identity("--native", model, "--kv", "fp8"))
        self.env["CUDA_VISIBLE_DEVICES"] = "0,1"
        self.assertNotEqual(key, self.identity("--native", model))
        del self.env["CUDA_VISIBLE_DEVICES"]
        model.write_bytes(b"new")
        self.assertNotEqual(key, self.identity("--native", model))

    def test_muse_identity_includes_draft_projector_and_runtime(self):
        self.env["STRATA_SESSION_ENGINE"] = "muse"
        draft, projector = self.root / "draft.gguf", self.root / "vision.gguf"
        args = ("--draft", draft, "--mmproj", projector)
        draft.write_bytes(b"draft")
        projector.write_bytes(b"vision")
        initial = self.identity(*args)
        draft.write_bytes(b"different draft")
        changed = self.identity(*args)
        self.assertNotEqual(initial, changed)
        projector.write_bytes(b"different projector")
        current = self.identity(*args)
        self.assertNotEqual(changed, current)
        self.env["GLIMMER_DRAFT_DEVICE"] = "tail"
        self.assertNotEqual(current, self.identity(*args))

    def test_hy4_host_cache_capacity_only(self):
        self.env.update(STRATA_SESSION_ENGINE="hy4", STRATA_CPUEXP_COLD_CACHE_MB="1280")
        key = self.identity()
        self.env["STRATA_CPUEXP_COLD_CACHE_MB"] = "256"
        self.assertEqual(key, self.identity())
        self.env["STRATA_HY4_DEC_COLD_GPU"] = "1"
        ring = self.identity()
        self.assertNotEqual(key, ring)
        self.env["STRATA_CPUEXP_COLD_CACHE_MB"] = "1280"
        self.assertNotEqual(ring, self.identity())

    def test_retire_conversation_across_models(self):
        with slots.locked(self.root) as fd:
            for i in [0, 1]:
                slots.write(fd, f"{i}.lease", str(i).encode()*32)
                slots.write(fd, f"{i}.ncp", b"nano")
                for family in slots.STATE_ENGINES:
                    slots.write(fd, f"{i}.{family}." + "a"*64 + "." + "b"*16 + ".state", b"state")
            slots.retire(fd, 1)
            self.assertFalse(any(name.startswith("1.") for name in os.listdir(fd)))
            self.assertEqual(sum(name.startswith("0.") for name in os.listdir(fd)), 2 + len(slots.STATE_ENGINES))

    def test_interrupted_writer(self):
        import fcntl
        temp = "." + ("0.qwen4." + "a"*64)[:64] + "." + "1"*16 + ".tmp"
        with slots.locked(self.root) as fd:
            slots.write(fd, temp, b"partial")
            slots.write(fd, ".unrelated.tmp", b"unrelated")
        with (self.root / "engine.lock").open("ab") as guard:
            guard_path = self.root / "engine.lock"
            guard_path.chmod(0o600)
            fcntl.flock(guard, fcntl.LOCK_EX)
            with self.assertRaises(BlockingIOError):
                self.identity()
            self.assertTrue((self.root / temp).exists())
        self.identity()
        self.assertFalse((self.root / temp).exists())
        self.assertTrue((self.root / ".unrelated.tmp").exists())
