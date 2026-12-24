"""Private launcher grants survive model swaps, never reassignment."""
import os
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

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
        from unittest.mock import patch
        from serve import server
        with patch.dict(os.environ, self.env), patch.object(server, "engine_has_text", return_value=True):
            for family in ("qwen4", "qwen4one", "ornith"):
                os.environ["STRATA_SESSION_ENGINE"] = family
                args = ["--serve"]
                expected = args if family == "ornith" else [*args, "--conversation-cache-mib", "0"]
                self.assertEqual(server.conversation_cache_budget_args(args, str(self.exe)), expected)
                explicit = [*args, "--conversation-cache-mib", "2048"]
                self.assertEqual(server.conversation_cache_budget_args(explicit, str(self.exe)), explicit)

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
                for family in slots.ENGINES:
                    slots.write(fd, f"{i}.{family}." + "a"*64 + "." + "b"*16 + ".state", b"state")
            slots.retire(fd, 1)
            self.assertFalse(any(name.startswith("1.") for name in os.listdir(fd)))
            self.assertEqual(sum(name.startswith("0.") for name in os.listdir(fd)), 2 + len(slots.ENGINES))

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
