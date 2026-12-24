"""The Pi cache operates on requests, independent of Pi or server lifetimes."""
from concurrent.futures import ThreadPoolExecutor
import os
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from serve import nc_sessions as slots


@unittest.skipUnless(sys.platform == "linux", "managed Linux slots")
class PiSessions(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)

    def request(self, key):
        grant, pin = slots.cached_lease(self.root, key)
        if pin:
            pin.close()
        return grant

    def test_invalid_key_or_directory(self):
        for bad in ["nc-" + "0"*32, None, "", "x"*1025, [], "\ud800"]:
            self.assertIsNone(self.request(bad))
        self.root.chmod(0o755)
        self.assertIsNone(self.request("chat"))
        self.assertFalse(list(self.root.iterdir()))

    def test_lru_hit_preserves_a_evicts_b_and_prunes_only_unused_images(self):
        initial = [self.request(k) for k in "ABCD"]
        self.assertEqual(len(set(initial)), 4)
        self.assertEqual(self.request("A"), initial[0])
        with slots.locked(self.root) as fd:
            for index in slots.SLOTS:
                slots.write(fd, f"{index}.ncp", b"nano")
                for family in slots.STATE_ENGINES:
                    slots.write(fd, f"{index}.{family}." + "a"*64 + "." + "b"*16 + ".state", b"state")
            slots.write(fd, "1.images", b"x"*32 + b"y"*32)
            slots.write(fd, "2.images", b"y"*32)
        folder = self.root / "projections"
        folder.mkdir(mode=0o700)
        for key in [b"x", b"y"]:
            (folder / (key.hex()*32 + ".f32")).touch(mode=0o600)
        fresh = self.request("E")
        self.assertNotIn(fresh, initial)
        self.assertEqual([p.name for p in folder.iterdir()], ["79"*32 + ".f32"])
        with slots.locked(self.root) as fd:
            self.assertIsNone(slots.owner(fd, initial[1][3:]))
            self.assertEqual(slots.owner(fd, fresh[3:]), 1)
            self.assertEqual(sorted(n for n in os.listdir(fd) if n.startswith("1.")), ["1.lease", "1.pi"])
            for index in [0, 2, 3]:
                self.assertEqual(slots.owner(fd, initial[index][3:]), index)
                self.assertEqual(slots.read(fd, f"{index}.ncp", 4), b"nano")
        self.assertNotEqual(self.request("B"), initial[1])

    def test_concurrent_requests_for_one_key_and_manual_grant(self):
        with slots.locked(self.root) as fd:
            slots.write(fd, "0.lease", b"a"*32)
            slots.write(fd, "0.ncp", b"manual")
        with ThreadPoolExecutor(8) as pool:
            same = list(pool.map(self.request, ["A"]*12))
        self.assertIsNotNone(same[0])
        self.assertEqual(len(set(same)), 1)
        self.assertEqual(len(list(self.root.glob("*.lease"))), 2)
        for key in "BCDEF":
            self.assertIsNotNone(self.request(key))
        self.assertEqual((self.root / "0.lease").read_bytes(), b"a"*32)
        self.assertEqual((self.root / "0.ncp").read_bytes(), b"manual")

    def test_all_busy_then_first_available(self):
        pins = []
        for key in "ABCD":
            grant, pin = slots.cached_lease(self.root, key)
            self.addCleanup(pin.close)
            pins.append(pin)
        self.assertIsNone(self.request("E"))
        self.assertEqual(self.request("D"), grant)
        pins[2].close()
        with slots.locked(self.root) as fd:
            old = slots.read(fd, "2.lease", 32)
        self.assertIsNotNone(self.request("E"))
        self.assertNotEqual((self.root / "2.lease").read_bytes(), old)

    def test_changed_lease_never_evicted_by_stale_mapping(self):
        self.request("A")
        with slots.locked(self.root) as fd:
            for index in slots.SLOTS:
                slots.write(fd, f"{index}.lease", str(index).encode()*32)
        self.assertIsNone(self.request("A"))
        self.assertIsNone(self.request("B"))
        self.assertEqual((self.root / "0.lease").read_bytes(), b"0"*32)

    def test_http_to_gen_across_two_server_processes(self):
        from serve.test_nemochonk_serve_e2e import Harness, post_json
        env = dict(STRATA_SESSION_ENGINE="nano", STRATA_SESSION_DIR=str(self.root),
                   STRATA_KEEP_LEFTOVERS="1")
        headers = {"X-Strata-Checkpoints": "lru"}
        body = {"messages": [{"role": "user", "content": "Say hello"}], "prompt_cache_key": "chat-A"}
        for run in range(2):
            work = self.root / str(run)
            work.mkdir()
            with Harness(work, ["Hello</s>"], env=env, extra_args=["--deterministic"],
                         model_file_name="nano.gguf") as server:
                url = server.base + "/v1/chat/completions"
                post_json(url, body)
                self.assertFalse(any(t.startswith("session=") for t in server.gens()[0][0]))
                post_json(url, body, headers=headers)
                if run == 0:
                    lease = (self.root / "0.lease").read_text()
                self.assertIn("session=" + lease, server.gens()[1][0])
                post_json(url, dict(body, prompt_cache_key="nc-" + "f"*32), headers=headers)
                self.assertIn("session=" + "f"*32, server.gens()[2][0])
                self.assertEqual(len(list(self.root.glob("*.lease"))), 1)
            self.assertEqual((self.root / "0.lease").read_text(), lease)
