"""CPU-only tests for step 11. No model, native executable or lock."""
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

spec = importlib.util.spec_from_file_location("nano_accept_scores", Path(__file__).with_name("accept.py"))
a = importlib.util.module_from_spec(spec)
spec.loader.exec_module(a)


class Fixtures(unittest.TestCase):
    def test_positions(self):
        class Tokenizer:
            tokens = [None, "<s>", "</s>"]

            def encode(self, text, **_):
                return [1 if c == "$" else ord(c) for c in text]

        class Template:
            def render(self, messages, **_):
                return "$" + messages[0]["content"] + "#"

        ids = a.fixture(Tokenizer(), Template())
        self.assertEqual((ids[0], ids[-1], len(ids)), (1, ord("#"), 262016))
        for p, name, value in a.FACTS:
            self.assertIn(name + " warehouse code is " + value, "".join(map(chr, ids[p:p+60])))

    def test_answer(self):
        self.assertEqual(a.codes("[THINK]other[/THINK] 48217 93504 71683"), ["48217", "93504", "71683"])
        for bad in ("", "48217 93504", "48217 93504 71683 99999", "[THINK]48217 93504 71683"):
            with self.assertRaises(ValueError):
                a.codes(bad)

    @unittest.skipUnless(importlib.util.find_spec("numpy"), "scoring uses numpy")
    def test_tail_and_provenance(self):
        import numpy as np
        with tempfile.TemporaryDirectory() as d, patch.object(a, "N", 4), patch.object(a, "VOCAB", 6):
            paths = {name: Path(d) / name for name in ("cpu", "cuda", "strata")}
            report = Path(d) / "report.json"
            ids = [1, 2, 3, 4]
            data = np.zeros(4, dtype=[("id", "<i4"), ("pick", "<i4", (28, 10)), ("x", "<f4", (6,))])
            data["id"] = ids
            data["pick"] = np.arange(10)
            for path in paths.values():
                data.tofile(path)
            data["x"][:, 1] = 1
            data["pick"][:, 0, 0] = 18
            data.tofile(paths["cuda"])
            a.score(paths, ids, report)
            r = json.loads(report.read_text())
            self.assertEqual(len(r["positions"]), 4)
            self.assertEqual(r["stats"]["cpu_cuda"]["changed_sets"], 4)
            self.assertEqual(r["stats"]["cpu_strata"]["max"], 0.)
            data["x"][:, 1] = 0
            data["x"][-1, 1] = 1.5
            data.tofile(paths["strata"])
            with self.assertRaisesRegex(ValueError, "exceeded"):
                a.score(paths, ids, report)
            exceeded = json.loads(report.read_text())["exceeded"]
            self.assertIn("max", exceeded)
            self.assertNotIn("mean", exceeded)
            with self.assertRaisesRegex(ValueError, "bad tokens"):
                a.score(paths, ids[::-1], report)
            paths["cuda"].write_bytes(b"")
            with self.assertRaisesRegex(ValueError, "short"):
                a.score(paths, ids, report)


if __name__ == "__main__":
    unittest.main()
