"""Offline tests of the Inkling request ID on the native serve line and in measurement events."""

from contextlib import ExitStack
import io
import json
import os
from pathlib import Path
import tempfile
import threading
from types import SimpleNamespace
import unittest
from unittest import mock

from serve import server
from serve.server_parts.measurement import Measurement, inkling_rid_supported


RECORDER = b"\0STRATA_EXPERT_RECORD\0"
PARSER = b"\0bad rid\0"
RID = "A1_measured-request"
PATHS = (
    (0, 2, False, "GEN 2 temperature=0.5 seed=42"),
    (2, 2, False, "GEN 2 temperature=0.5 seed=42"),
    (2, 1, False, "BGEN 0 1 temperature=0.5 seed=42 slot_read=1"),
    (0, 0, True, "GEN 0 prefill=1"),
)


class InklingMeasurementRequestID(unittest.TestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        tmp = Path(stack.enter_context(tempfile.TemporaryDirectory()))
        self.proc_dir = tmp / "proc"
        self.pid = 123456789
        self.exe = self.proc_dir / str(self.pid) / "exe"
        self.exe.parent.mkdir(parents=True)
        self.run_dir = tmp / "v1" / ("20261214T000000.000000Z-" + "0" * 32)
        for directory in ("events", "logs", "traces"):
            (self.run_dir / directory).mkdir(parents=True)
        stack.enter_context(mock.patch.dict(os.environ, {}, clear=True))
        stack.enter_context(mock.patch.object(server, "COALESCE_PREFILL", 0))
        stack.enter_context(mock.patch.object(server, "end_leftover_engines"))
        stack.enter_context(mock.patch.object(server, "narrate_start"))
        stack.enter_context(mock.patch.object(server.oomd_pacer, "make_room", return_value=0))
        stack.enter_context(mock.patch.object(server.oomd_pacer, "start"))
        stack.enter_context(mock.patch.object(server.StrataEngine, "_pump"))
        self.probe = stack.enter_context(mock.patch.object(
            server, "inkling_rid_supported",
            side_effect=lambda pid: inkling_rid_supported(pid, proc=self.proc_dir),
        ))

    def start_engine(self, batch, measurement, markers):
        if markers is not None:
            self.exe.write_bytes(markers)
        native = SimpleNamespace(
            pid=self.pid, poll=lambda: None, stdin=io.StringIO(),
            stdout=io.StringIO(f"INFO batch_slots={batch} slot_read=1\nREADY 4096 stop hold holdb\n"),
        )
        self.addCleanup(native.stdin.close)
        self.addCleanup(native.stdout.close)
        args = ["--parallel", str(batch)] if batch else []
        with mock.patch.object(server, "popen", return_value=native):
            engine = server.StrataEngine("strata-inkling", args, measurement=measurement,
                                         env={"STRATA_ENGINE_NICE": "0"})
        engine.pump.join()
        if measurement is not None:
            self.addCleanup(engine.log.close)
        return engine

    def dispatch(self, engine, max_new, prefill, head, measurement, rid=RID):
        stdin = engine.proc.stdin
        stdin.seek(0)
        stdin.truncate()
        if max_new:
            engine.lines.put("T 30\n")
        engine.lines.put(f"DONE {int(bool(max_new))} 2 0.0 0.0 length\n")
        if head.startswith("BGEN "):
            engine.lines.put("BADM 0 0\n")
        cancel = threading.Event()
        cancel._strata_request_id = rid
        if measurement is not None:
            cancel._strata_measurement = measurement.request("client-id")
            cancel._strata_measurement.generation([10, 20], max_new, rid)
        self.assertEqual(list(engine.generate([10, 20], max_new, {"temperature": 0.5, "seed": 42}, cancel,
                                              prefill_only=prefill)), [30] if max_new else [])
        return stdin.getvalue()

    def test_measurement_off_sends_original_lines(self):
        for batch, max_new, prefill, head in PATHS:
            with self.subTest(head=head, batch=batch):
                engine = self.start_engine(batch, None, RECORDER + PARSER)
                self.assertEqual(self.dispatch(engine, max_new, prefill, head, None), f"{head} 10,20\n")
        self.probe.assert_not_called()

    def test_measured_capable_engine_sends_and_records_id(self):
        measurement = Measurement(self.run_dir, "engine-01")
        for batch, max_new, prefill, head in PATHS:
            with self.subTest(head=head, batch=batch):
                engine = self.start_engine(batch, measurement, RECORDER + PARSER)
                line = self.dispatch(engine, max_new, prefill, head, measurement)
                self.assertEqual(line, f"{head} rid={RID} 10,20\n")
        dispatches = [event for event in map(json.loads, measurement.events.read_text().splitlines())
                      if event["event"] == "input_dispatched"]
        self.assertEqual(len(dispatches), len(PATHS))
        for event, (_, _, _, head) in zip(dispatches, PATHS):
            command, *args = head.split()
            payload = event["payload"]
            self.assertEqual(payload["command"], command)
            self.assertEqual(payload["native_keys"], [arg for arg in args if "=" in arg] + [f"rid={RID}"])
            self.assertEqual(event["engine_request_id"], RID)
            self.assertIn(payload["launch_id"], measurement.launches)

    def test_measured_old_engine_sends_original_lines(self):
        measurement = Measurement(self.run_dir, "engine-01")
        for batch, max_new, prefill, head in PATHS:
            with self.subTest(head=head, batch=batch):
                engine = self.start_engine(batch, measurement, b"old Inkling")
                self.assertEqual(self.dispatch(engine, max_new, prefill, head, measurement), f"{head} 10,20\n")

    def test_missing_or_incomplete_capability_fails_closed(self):
        measurement = Measurement(self.run_dir, "engine-01")
        for markers in (None, b"", RECORDER, PARSER, b"STRATA_EXPERT_RECORD_MODE\0" + PARSER):
            with self.subTest(markers=markers):
                engine = self.start_engine(0, measurement, markers)
                head = "GEN 2 temperature=0.5 seed=42"
                self.assertEqual(self.dispatch(engine, 2, False, head, measurement), f"{head} 10,20\n")

    def test_tagged_batch_line_cannot_reach_a_replacement_process(self):
        measurement = Measurement(self.run_dir, "engine-01")
        engine = self.start_engine(2, measurement, RECORDER + PARSER)
        send = engine._send
        with io.StringIO() as replacement_stdin:
            def replace_then_send(line, **kwargs):
                engine.proc = SimpleNamespace(stdin=replacement_stdin)
                send(line, **kwargs)

            head = "BGEN 0 1 temperature=0.5 seed=42 slot_read=1"
            with mock.patch.object(engine, "_send", side_effect=replace_then_send):
                line = self.dispatch(engine, 1, False, head, measurement)
            self.assertEqual(line, f"{head} rid={RID} 10,20\n")
            self.assertEqual(replacement_stdin.getvalue(), "")

    def test_unsafe_id_refused_before_any_write(self):
        measurement = Measurement(self.run_dir, "engine-01")
        for batch, max_new, prefill, head in PATHS:
            engine = self.start_engine(batch, measurement, RECORDER + PARSER)
            for rid in ("A\nSTOP", "A\r", "A B", "A\tB", "A\0B", "Aé", "-A", "", "a" * 129, 42):
                with self.subTest(head=head, batch=batch, rid=rid):
                    with self.assertRaisesRegex(ValueError, "invalid Inkling measurement request ID"):
                        self.dispatch(engine, max_new, prefill, head, measurement, rid)
                    self.assertEqual(engine.proc.stdin.getvalue(), "")
                    self.assertFalse(any(engine.slot_busy))
        self.assertNotIn('"event":"input_dispatched"', measurement.events.read_text())
