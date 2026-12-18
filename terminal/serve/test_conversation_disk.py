"""The total disk cap for parked conversations across models (serve/conversation_disk.py, run config "conversation_disk_total_gb")."""
from __future__ import annotations

import os
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from serve import conversation_disk as cd  # noqa: E402

GIB = 1 << 30
MIB = 1 << 20
INK_A = "conv-0000000000000001.inc"
INK_B = "conv-0000000000000002.inc"
HY4_A = "0123456789abcdef-0011223344556677.h4cc"


class Disk(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)
        self.env = {"XDG_STATE_HOME": str(self.tmp / "state"), "LOCALAPPDATA": str(self.tmp / "state")}
        from strata_control import paths
        self.root = paths.state_base(self.env) / "conversations"
        self.clock = 1_000_000

    def file(self, folder: Path, name: str, size: int) -> Path:
        """A sparse file of `size` bytes, each one newer than the one before."""
        folder.mkdir(parents=True, exist_ok=True)
        p = folder / name
        with open(p, "wb") as f:
            f.truncate(size)
        self.clock += 10
        os.utime(p, (self.clock, self.clock))
        return p

    def held(self, *folders) -> int:
        return sum(p.stat().st_size for f in folders for p in Path(f).iterdir() if p.is_file())

    def bound(self, cfg, args, kind, exe=None):
        return cd.bound(cfg, args, exe, kind=kind, announce=False, environ=self.env)


class Setting(Disk):
    def test_no_setting_no_change(self):
        a = self.file(self.root / "ink", INK_A, 9 * GIB)
        args = ["--native", "m", "--conversation-cache-dir", str(self.root / "ink"), "--conversation-cache-gb", "8"]
        for cfg in ({}, {cd.KEY: 0}, {cd.KEY: None}, {cd.KEY: True}, {cd.KEY: "4"}, {cd.KEY: -1}):
            with self.subTest(cfg=cfg):
                self.assertIsNone(cd.total_bytes(cfg))
                self.assertIs(self.bound(cfg, args, "inkling"), args)
        self.assertTrue(a.exists())

    def test_value_in_gib(self):
        self.assertEqual(cd.total_bytes({cd.KEY: 2}), 2 * GIB)
        self.assertEqual(cd.total_bytes({cd.KEY: 0.5}), GIB // 2)


class Trim(Disk):
    def test_only_conversation_files_count_and_active_writes_survive(self):
        folder = self.root / "shared"
        keep = [self.file(folder, name, GIB) for name in
                ("notes.txt", "conv-report.inc", "notes.h4cc", "other.tmp")]
        old = self.file(folder, "0123456789abcdef.h4cc", GIB)
        current = self.file(folder, HY4_A, GIB)
        writing = self.file(folder, HY4_A + ".123.456.tmp", GIB)
        self.assertEqual(cd.trim([folder], GIB), GIB)
        self.assertFalse(old.exists() or current.exists())
        self.assertTrue(writing.exists() and all(p.exists() for p in keep))

    def test_oldest_first_across_models(self):
        a1 = self.file(self.root / "ink", INK_A, 3 * GIB)
        t1 = self.file(self.root / "tess", INK_A, 3 * GIB)
        a2 = self.file(self.root / "ink", INK_B, 3 * GIB)
        t2 = self.file(self.root / "tess", INK_B, 3 * GIB)
        held = cd.trim(cd.shared_folders(self.env), 7 * GIB)
        self.assertEqual(held, 6 * GIB)
        self.assertEqual([p.exists() for p in (a1, t1, a2, t2)], [False, False, True, True])

    def test_a_file_being_written_is_counted_but_kept(self):
        tmp = self.file(self.root / "ink", INK_A + ".tmp", 4 * GIB)
        old = self.file(self.root / "ink", INK_A, 2 * GIB)
        new = self.file(self.root / "tess", INK_A, 2 * GIB)
        self.assertEqual(cd.trim(cd.shared_folders(self.env), 6 * GIB), 6 * GIB)
        self.assertEqual([p.exists() for p in (tmp, old, new)], [True, False, True])

    def test_under_the_cap_nothing_goes(self):
        a = self.file(self.root / "ink", INK_A, GIB)
        self.assertEqual(cd.trim(cd.shared_folders(self.env), 2 * GIB), GIB)
        self.assertTrue(a.exists())


class Inkling(Disk):
    def args(self, model="ink", gb=None):
        a = ["--native", "m", "--conversation-cache-dir", str(self.root / model)]
        return a + (["--conversation-cache-gb", gb] if gb is not None else [])

    def test_own_cap_is_what_the_others_leave(self):
        self.file(self.root / "tess", INK_A, 5 * GIB)
        self.file(self.root / "ink", INK_A, 2 * GIB)
        out = self.bound({cd.KEY: 8}, self.args(gb="8"), "inkling")
        self.assertEqual(out[-2:], ["--conversation-cache-gb", "3.000"])
        self.assertEqual(self.held(self.root / "tess", self.root / "ink"), 7 * GIB)

    def test_the_engine_default_counts_when_no_cap_flag(self):
        self.file(self.root / "tess", INK_A, 3 * GIB)
        out = self.bound({cd.KEY: 8}, self.args(), "inkling")
        self.assertEqual(out[-2:], ["--conversation-cache-gb", "5.000"])
        out = self.bound({cd.KEY: 20}, self.args(), "inkling")
        self.assertEqual(out, self.args())          # 17 GiB left is more than the engine's own 8

    def test_over_the_total_the_oldest_go_then_the_cap(self):
        old = self.file(self.root / "tess", INK_A, 6 * GIB)
        mine = self.file(self.root / "ink", INK_A, 4 * GIB)
        new = self.file(self.root / "tess", INK_B, 3 * GIB)
        out = self.bound({cd.KEY: 8}, self.args(gb="8"), "inkling")
        self.assertEqual([p.exists() for p in (old, mine, new)], [False, True, True])
        self.assertEqual(out[-2:], ["--conversation-cache-gb", "5.000"])

    def test_no_room_no_disk_parking(self):
        self.file(self.root / "tess", INK_A, 2 * GIB)
        out = self.bound({cd.KEY: 2}, self.args(gb="8"), "inkling")
        self.assertEqual(out, ["--native", "m"])


class Hy4(Disk):
    def test_last_directory_and_budget_are_effective_to_the_byte(self):
        unused = self.tmp / "unused"
        untouched = self.file(unused, HY4_A, 3 * GIB)
        self.file(self.root / "ink", INK_A, GIB + 1)
        args = ["--conversation-cache-dir", str(unused), "--conversation-cache-gib", "0.5",
                "--conversation-cache-dir", str(self.tmp / "actual"), "--conversation-cache-gib", "40"]
        out = self.bound({cd.KEY: 2}, args, "hy4")
        self.assertTrue(untouched.exists())
        self.assertEqual(out[:-1], args[:-1])
        self.assertEqual(int(float(out[-1]) * GIB), GIB - 1)

    def test_relative_cache_directory_uses_the_engine_working_directory(self):
        cwd = self.tmp / "engine"
        parked = self.file(cwd / "cache", HY4_A, 2 * GIB)
        args = ["--native", "h", "--conversation-cache-dir", "cache"]
        out = self.bound({cd.KEY: 1, "cwd": str(cwd)}, args, "hy4")
        self.assertFalse(parked.exists())
        self.assertEqual(out, args + ["--conversation-cache-gib", "1.000"])

    def test_own_folder_outside_the_state_folder(self):
        own = self.tmp / "hy4" / "resident-rewind"
        self.file(self.root / "ink", INK_A, 3 * GIB)
        self.file(own, HY4_A, GIB)
        args = ["--native", "h", "--conversation-cache-dir", str(own), "--conversation-cache-gib", "40"]
        out = self.bound({cd.KEY: 4}, args, "hy4")
        self.assertEqual(out[-2:], ["--conversation-cache-gib", "1.000"])
        args1 = ["--native", "h", "--conversation-cache-dir", str(own), "--conversation-cache-gib", "1"]
        self.assertEqual(self.bound({cd.KEY: 4}, args1, "hy4"), args1)

    def test_no_dir_nothing_to_bound(self):
        args = ["--native", "h"]
        self.assertEqual(self.bound({cd.KEY: 4}, args, "hy4"), args)


class Spill(Disk):
    def exe(self, takes=True) -> str:
        p = self.tmp / "strata"
        p.write_bytes(b"\x7fELF ... " + (b"--conversation-spill-mib" if takes else b"") + b" ...")
        return str(p)

    def test_the_tier_gets_what_the_others_leave(self):
        self.file(self.root / "ink", INK_A, 3 * GIB)
        out = self.bound({cd.KEY: 4}, ["--pack", "p"], "strata", self.exe())
        self.assertEqual(out, ["--pack", "p", "--conversation-spill-mib", str(GIB // MIB)])

    def test_a_large_total_keeps_the_engine_default(self):
        self.file(self.root / "ink", INK_A, 3 * GIB)
        self.assertEqual(self.bound({cd.KEY: 100}, ["--pack", "p"], "strata", self.exe()), ["--pack", "p"])

    def test_no_room_turns_the_tier_off(self):
        self.file(self.root / "ink", INK_A, 4 * GIB)
        out = self.bound({cd.KEY: 4}, ["--pack", "p"], "strata", self.exe())
        self.assertEqual(out[-2:], ["--conversation-spill-mib", "0"])

    def test_the_persons_lower_value_and_off_stay(self):
        for v in ("0", "512"):
            args = ["--pack", "p", "--conversation-spill-mib", v]
            self.assertEqual(self.bound({cd.KEY: 4}, args, "strata", self.exe()), args)

    def test_an_engine_without_the_flag_is_left_alone(self):
        self.file(self.root / "ink", INK_A, 3 * GIB)
        self.assertEqual(self.bound({cd.KEY: 4}, ["--pack", "p"], "strata", self.exe(takes=False)), ["--pack", "p"])


class ServerStart(unittest.TestCase):
    """serve.server.engine_args applies the cap after the kind's own builder, and changes nothing without the setting."""

    def run_it(self, cfg, kind_of):
        from unittest import mock
        from serve import server
        got = {}

        def fake_bound(cfg, args, exe, *, kind, announce=True, environ=None):
            got["kind"] = kind
            return args + ["bounded"]
        with mock.patch.object(server, "_engine_args", return_value=["--a"]), \
                mock.patch.object(server.conversation_disk, "bound", side_effect=fake_bound), \
                mock.patch.object(server.comet_kind, "is_comet", return_value=kind_of == "comet"), \
                mock.patch.object(server.qwen4_kind, "is_strata_build", return_value=kind_of == "q4lite"), \
                mock.patch.object(server.hy4_kind, "is_hy4", return_value=kind_of == "hy4"), \
                mock.patch.object(server.inkling_kind, "is_inkling", return_value=kind_of == "inkling"), \
                mock.patch.object(server.ling32_kind, "is_ling32", return_value=False):
            return server.engine_args(cfg, "exe"), got.get("kind")

    def test_without_the_setting_the_args_are_the_builders(self):
        for k in ("inkling", "hy4", "strata", "comet"):
            self.assertEqual(self.run_it({}, k), (["--a"], None))

    def test_with_the_setting_each_kind(self):
        for k, want in (("inkling", "inkling"), ("hy4", "hy4"), ("strata", "strata"), ("comet", None), ("q4lite", None)):
            with self.subTest(k=k):
                args, kind = self.run_it({cd.KEY: 8}, k)
                self.assertEqual(kind, want)
                self.assertEqual(args, ["--a", "bounded"] if want else ["--a"])


if __name__ == "__main__":
    unittest.main()
