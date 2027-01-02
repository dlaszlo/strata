"""A complete Inkling tool call followed by one closing brace too many (`{"name":..,"args":{..}}}`, seen from Inkling-2-Mini
SQ-10 in a two-call reply) was handed to the client as arguments {"raw": "<the whole call>"}: the tool then failed on its
missing argument, and the next prompt showed the model a call with a "raw" argument, which it went on to imitate.

    python -m pytest serve/test_inkling_stray_brace.py
"""
from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from serve import inkling_dialect  # noqa: E402


def call(result):
    kind, text = result
    assert kind == "call"
    body = text[len("<tool_call>\n"):-len("\n</tool_call>")]
    return json.loads(body.replace("<\\/", "</"))


class StrayBrace(unittest.TestCase):
    def test_a_complete_call_with_one_brace_too_many_keeps_its_arguments(self):
        got = call(inkling_dialect._parse_tool_body("read_file", '{"name":"read_file","args":{"path":"lisp.py"}}}', "tool_json", closed=True))
        self.assertEqual(got, {"name": "read_file", "arguments": {"path": "lisp.py"}})

    def test_a_valid_call_is_unchanged(self):
        got = call(inkling_dialect._parse_tool_body("read_file", '{"name":"read_file","args":{"path":"a}b.py"}}', "tool_json", closed=True))
        self.assertEqual(got, {"name": "read_file", "arguments": {"path": "a}b.py"}})

    def test_text_after_the_call_is_not_guessed_at(self):
        body = '{"name":"read_file","args":{"path":"a.py"}} and {"then": 1}'
        kind, text = inkling_dialect._parse_tool_body("read_file", body, "tool_json", closed=True)
        self.assertEqual(kind, "unread")
        self.assertIn(body, text)

    def test_a_cut_call_stays_unread(self):
        body = '{"name":"run_shell","args":{"command":"cat > a.py <<EOF'
        kind, text = inkling_dialect._parse_tool_body("run_shell", body, "tool_json", closed=False, cut=True)
        self.assertEqual(kind, "unread")
        self.assertIn(body, text)


if __name__ == "__main__":
    unittest.main()
