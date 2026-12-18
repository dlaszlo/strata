"""I1 "amberamber": under greedy decoding Inkling-2-Mini sometimes closes its answer and opens a second message
(`amber<|end_message|><|message_model|><|content_thinking|>...`) and answers again.  The chat template never puts a message after a
text message unless it is a tool call.  `inkling_text_ends_reply` (off by default) ends the reply to a request without tools when its
first text message closes.  Off: the reply is the same as before, byte for byte.

    python -m pytest serve/test_inkling_text_ends_reply.py
"""
from __future__ import annotations

import sys
import threading
import unittest
from unittest import mock
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from serve.frontend import ChatTemplate, InklingOutputParser  # noqa: E402
from serve.server import ByteTokenizer, Service  # noqa: E402

TEMPLATE = ROOT / "tests" / "data" / "inkling" / "chat_template.jinja"


class InkTokenizer(ByteTokenizer):
    SPECIALS = ["<|endoftext|>", "<|content_model_end_sampling|>", "<|message_model|>", "<|message_user|>", "<|message_system|>",
                "<|message_tool|>", "<|content_thinking|>", "<|content_text|>", "<|content_xml|>", "<|content_invoke_tool_json|>",
                "<|end_message|>"]


class TypedInkTokenizer(InkTokenizer):
    """With token types, as the real pack has: the server reads the channel tags token by token (feed_token)."""

    @property
    def tokens(self):
        return [chr(b) for b in range(256)] + list(self.SPECIALS)

    @property
    def token_types(self):
        return [1] * 256 + [3] * len(self.SPECIALS)


TWICE = ("<|message_model|><|content_text|>amber<|end_message|>"
         "<|message_model|><|content_thinking|>The user asked for one word.<|end_message|>"
         "<|message_model|><|content_text|>amber<|end_message|><|content_model_end_sampling|>")
ONCE = "<|message_model|><|content_text|>amber<|end_message|><|content_model_end_sampling|>"
THINK_THEN_TEXT = ("<|message_model|><|content_thinking|>one word<|end_message|>"
                   "<|message_model|><|content_text|>amber<|end_message|>"
                   "<|message_model|><|content_text|>amber<|end_message|><|content_model_end_sampling|>")
QUOTED = "<|message_model|><|content_text|>a<|end_message|> b<|end_message|><|content_model_end_sampling|>"   # (an <|end_message|> quoted in the answer)


class ScriptEngine:
    inkling_engine = True
    batch = 0
    can_hold = False
    can_hold_batch = False
    max_context = 65536

    def __init__(self, tok, script):
        self.tok, self.script = tok, script
        self.last = {}
        self.sent: list[int] = []
        self.end = tok.encode("<|content_model_end_sampling|>", parse_special=True)

    def generate(self, ids, max_new, sampling, cancel, embeddings=None):
        row = {"prompt": len(ids), "sent": 0, "finish": "length"}
        for t in self.tok.encode(self.script, parse_special=True)[:max_new]:
            row["sent"] += 1
            self.sent.append(t)
            if t in self.end:
                row["finish"] = "stop"
                self.last = dict(row)
                yield t
                return
            yield t
        self.last = dict(row)


def run(tok_cls, script, on, tools=(), env=None):
    tok = tok_cls()
    engine = ScriptEngine(tok, script)
    svc = Service(engine, tok, ChatTemplate(TEMPLATE))
    assert svc.inkling and svc.parser_cls is InklingOutputParser
    if on is not None:
        svc.inkling_text_ends_reply = on
    ids = tok.encode("<|message_user|><|content_text|>Colour?<|end_message|>", parse_special=True)
    content, reasoning, events, done = "", "", [], None
    for kind, payload in svc.run(ids, False, list(tools), 4000, {"temperature": 0}, threading.Event()):
        if kind == "event":
            events.append((payload.kind, payload.text))
            if payload.kind == "content":
                content += payload.text or ""
            elif payload.kind == "reasoning":
                reasoning += payload.text or ""
        elif kind == "done":
            done = payload
    return {"content": content, "reasoning": reasoning, "events": events, "finish": done["finish"],
            "tokens": done.get("completion_tokens"), "sent": list(engine.sent)}


class TextEndsReply(unittest.TestCase):
    TOOLS = [{"name": "read_file", "description": "read a file", "parameters": {"type": "object", "properties": {}}}]

    def test_off_by_default(self):
        tok = InkTokenizer()
        self.assertFalse(Service(ScriptEngine(tok, ONCE), tok, ChatTemplate(TEMPLATE)).inkling_text_ends_reply)

    def test_on_ends_at_the_first_text_message(self):
        for cls in (InkTokenizer, TypedInkTokenizer):
            with self.subTest(tokenizer=cls.__name__):
                off = run(cls, TWICE, False)
                self.assertEqual(off["content"].count("amber"), 2, off)       # the I1 reply as served today
                on = run(cls, TWICE, True)
                self.assertEqual((on["content"], on["reasoning"], on["finish"]), ("amber", "", "stop"))
                opener = len(cls().encode("<|message_model|><|content_text|>amber<|end_message|><|message_model|>", parse_special=True))
                self.assertEqual(len(on["sent"]), opener)                     # the engine was stopped at the second message's opener

    def test_on_after_thinking_keeps_the_thinking_and_the_first_answer(self):
        for cls in (InkTokenizer, TypedInkTokenizer):
            with self.subTest(tokenizer=cls.__name__):
                on = run(cls, THINK_THEN_TEXT, True)
                self.assertEqual((on["content"], on["reasoning"], on["finish"]), ("amber", "one word", "stop"))

    def test_on_a_normal_end_is_unchanged(self):
        for cls in (InkTokenizer, TypedInkTokenizer):
            for script in (ONCE, QUOTED):
                with self.subTest(tokenizer=cls.__name__, script=script[:40]):
                    self.assertEqual(run(cls, script, True), run(cls, script, False))

    def test_on_with_tools_is_unchanged(self):
        for cls in (InkTokenizer, TypedInkTokenizer):
            with self.subTest(tokenizer=cls.__name__):
                self.assertEqual(run(cls, TWICE, True, tools=self.TOOLS), run(cls, TWICE, False, tools=self.TOOLS))

    def test_off_is_the_default_reply(self):
        for cls in (InkTokenizer, TypedInkTokenizer):
            for script in (TWICE, ONCE, THINK_THEN_TEXT, QUOTED):
                with self.subTest(tokenizer=cls.__name__, script=script[:40]):
                    self.assertEqual(run(cls, script, None), run(cls, script, False))

    def test_the_environment_switch(self):
        for text, want in (("1", True), ("on", True), ("true", True), ("0", False), ("", False)):
            with mock.patch.dict("os.environ", {"STRATA_INKLING_TEXT_ENDS_REPLY": text}):
                tok = InkTokenizer()
                self.assertEqual(Service(ScriptEngine(tok, ONCE), tok, ChatTemplate(TEMPLATE)).inkling_text_ends_reply, want, text)


if __name__ == "__main__":
    unittest.main()
