"""Inkling-2-Mini (and Tess, which runs on it): a tool call must neither get lost nor be made up.

Lost: with tools, the server opened the TEXT turn itself after the second thinking wrap-up and after an empty reply.  A model that wanted to
call a tool then wrote `NAME<|content_invoke_tool_json|>{...}` into its answer.  Now it gets the message header alone and picks the channel; only
the last wrap-up opens the text, so that a model which goes back to thinking each time still answers.
Made up: a call cut off by max_tokens, or with broken JSON, went to the client as a finished call with the arguments {"raw": "..."} or {}.

Text is never run: not the hidden thinking, not a quoted tag, not a call in the text channel.  Such a call is asked for again once, or shown.
The request's stop strings are not looked for in it: the server writes the lines around it.

    python -m pytest serve/test_inkling_tool_call_safety.py
"""
from __future__ import annotations

import contextlib
import io
import json
import sys
import tempfile
import threading
import unittest
import urllib.request
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from serve import frontend, inkling_dialect, server  # noqa: E402
from serve.frontend import ChatTemplate, InklingOutputParser  # noqa: E402
from serve.server import Service, openai_chunks  # noqa: E402
from serve.test_inkling_serve_e2e import _MockServerHarness, _post_json  # noqa: E402
from serve.test_inkling_reasoning_budget import InkTokenizer  # noqa: E402
from serve.test_inkling_text_ends_reply import TypedInkTokenizer  # noqa: E402

TEMPLATE = ROOT / "tests" / "data" / "inkling" / "chat_template.jinja"
TOOLS = [{"name": "submit", "parameters": {"type": "object", "properties": {"answer": {"type": "string"}}}},
         {"name": "write_file", "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "content": {"type": "string"}}}}]
MODEL, TAG, TEXT, THINK = "<|message_model|>", "<|content_invoke_tool_json|>", "<|content_text|>", "<|content_thinking|>"
END_MSG, END = "<|end_message|>", "<|content_model_end_sampling|>"
ARGS = '{"name":"submit","args":{"answer":"42"}}'
CALL = f"submit{TAG}{ARGS}"                         # what the model writes after a header (and, in the lost form, after the text opener)
LONG = "Hmm, wait, let me reconsider everything. " * 400


class ScriptedEngine:
    """Pass k writes scripts[k] (the last one from then on): a str with its tags as real special tokens, or a list of ids.  A pass that ends by
    itself without an end token says "stop", as the engine's repeat guard does.  `in_text`: what it writes instead where the server opened the text."""
    inkling_engine = True
    batch = 0
    can_hold = False
    can_hold_batch = False
    max_context = 65536

    def __init__(self, tok, scripts, in_text=None):
        self.tok = tok
        self.in_text = None if in_text is None else tok.encode(in_text, parse_special=True)
        self.scripts = [tok.encode(s, parse_special=True) if isinstance(s, str) else s for s in scripts]
        self.stop = tok.encode(END, parse_special=True)[0]
        self.prompts: list[list[int]] = []
        self.last = {}

    def generate(self, ids, max_new, sampling, cancel, embeddings=None):
        out = self.scripts[min(len(self.prompts), len(self.scripts) - 1)]
        if self.in_text is not None and self.tok.decode(ids).endswith(MODEL + TEXT):
            out = self.in_text
        self.prompts.append(list(ids))
        finish, sent = "stop", 0
        for t in out:
            if sent >= max_new:
                finish = "length"
                break
            sent += 1
            yield t
            if t == self.stop:
                break
        self.last = {"prompt": len(ids), "sent": sent, "finish": finish}


class Case(unittest.TestCase):
    def start(self, *scripts, in_text=None, tokenizer=TypedInkTokenizer):
        self.tok = tokenizer()
        self.engine = ScriptedEngine(self.tok, scripts, in_text)
        self.svc = Service(self.engine, self.tok, ChatTemplate(TEMPLATE))
        self.addCleanup(frontend.use_family, None)          # (module state)
        self.svc.set_family("inkling2")                     # as main() starts Inkling-2-Mini and Tess
        self.svc._force_text = inkling_dialect.force_text
        self.assertIs(self.svc.parser_cls, InklingOutputParser)

    @staticmethod
    def forced(name):
        """The opening of a call that tool_choice forces, as the request handlers make it."""
        return inkling_dialect.force_text(f"<tool_call>\n<function={name}>\n")

    def run_request(self, tools=TOOLS, max_new=20000, force=None, **sampling):
        """-> (content, reasoning, calls as (name, arguments), the done record); the server's log is self.log"""
        content, reasoning, calls, done = "", "", [], None
        log = io.StringIO()
        with contextlib.redirect_stdout(log):
            # (a forced call ends the prompt and skips the thinking: prepare())
            prompt = self.tok.encode("<|message_user|><|content_text|>6*7?<|end_message|>" + (force or ""), parse_special=True)
            for kind, x in self.svc.run(prompt, force is None, tools,
                                        max_new, sampling, threading.Event(), force=force, declared_only=True):
                if kind == "done":
                    done = x
                elif kind == "event" and x.kind == "content":
                    content += x.text
                elif kind == "event" and x.kind == "reasoning":
                    reasoning += x.text
                elif kind == "event" and x.kind == "tool_call":
                    calls.append((x.call.name, x.call.arguments))
        self.log = log.getvalue()
        return content, reasoning, calls, done

    def opened(self, k):
        """The tags the server left at the end of pass k's prompt."""
        text = self.tok.decode(self.engine.prompts[k])
        return text[text.rindex(MODEL):]

    def text_opened(self):
        """For each pass, did the server open the text channel for it?"""
        return [self.tok.decode(ids).endswith(MODEL + TEXT) for ids in self.engine.prompts]


class TheModelPicksItsChannel(Case):
    def test_an_ordinary_call(self):
        self.start(f"{MODEL}{THINK}Easy.{END_MSG}{MODEL}{CALL}{END_MSG}{END}")
        content, _, calls, done = self.run_request()
        self.assertEqual((content, calls, done["finish"]), ("", [("submit", {"answer": "42"})], "stop"))
        self.assertEqual(len(self.engine.prompts), 1)

    def test_after_the_second_wrap_up(self):
        self.start(f"{MODEL}{THINK}{LONG}", f"{MODEL}{THINK}{LONG}", f"{CALL}{END_MSG}{END}")
        content, _, calls, _ = self.run_request(reasoning_budget_tokens=60)
        self.assertEqual((content, calls), ("", [("submit", {"answer": "42"})]))
        self.assertEqual(self.opened(2), MODEL)

    def test_after_a_reply_that_ended_in_its_thinking(self):
        for thinking in ("I will submit 42.", f"I will submit 42.{END_MSG}"):
            with self.subTest(thinking=thinking):
                self.start(f"{MODEL}{THINK}{thinking}{END}", f"{CALL}{END_MSG}{END}")
                content, _, calls, _ = self.run_request()
                self.assertEqual((content, calls), ("", [("submit", {"answer": "42"})]))
                self.assertTrue(self.tok.decode(self.engine.prompts[1]).endswith(f"42.{END_MSG}{MODEL}"))

    def test_a_reply_that_stops_at_the_header_gets_no_second_header(self):
        self.start(f"{MODEL}{END}", f"{CALL}{END_MSG}{END}")
        _, _, calls, _ = self.run_request()
        self.assertEqual(calls, [("submit", {"answer": "42"})])
        self.assertEqual(self.tok.decode(self.engine.prompts[1]).count(MODEL), 1)

    def test_the_text_channel_is_still_the_models_to_pick(self):
        self.start(f"{MODEL}{THINK}No tool needed.{END}", f"{TEXT}It is 42.{END_MSG}{END}")
        content, _, calls, done = self.run_request()
        self.assertEqual((content, calls, done["finish"]), ("It is 42.", [], "stop"))

    def test_thinking_again_and_again_ends_with_a_visible_note(self):
        # #7084: the header lets the model think once more, so the wrap-ups are counted.  Also without a budget (0), after the empty-reply retry
        for first, budget in ((f"{MODEL}{THINK}{LONG}", 60), (f"{MODEL}{THINK}short{END}", 0)):
            with self.subTest(budget=budget):
                self.start(first, f"{MODEL}{THINK}{LONG}")
                self.svc.answer_room = False
                content, _, calls, done = self.run_request(max_new=60000, reasoning_budget_tokens=budget)
                self.assertEqual((content, calls, done["finish"]), (server.NO_ANSWER_THINKING, [], "length"))
                self.assertEqual(self.text_opened(), [False] * server.INKLING_TOOL_WRAPS + [True])      # the last try had the text open, and it thought there too
                self.assertLess(done["completion_tokens"], 60 + server.INKLING_TOOL_WRAPS * (server.INKLING_REWRAP_BUDGET + 100))

    def test_without_tools_the_text_turn_is_opened_as_before(self):
        for scripts, budget in (((f"{MODEL}{THINK}{LONG}", f"{MODEL}{THINK}{LONG}", f"42{END_MSG}{END}"), {"reasoning_budget_tokens": 60}),
                                ((f"{MODEL}{THINK}So 42.{END}", f"42{END_MSG}{END}"), {})):
            for tools in (None, []):
                with self.subTest(passes=len(scripts), tools=tools):
                    self.start(*scripts)
                    content, _, calls, done = self.run_request(tools=tools, **budget)
                    self.assertEqual((content, calls, done["finish"]), ("42", [], "stop"))
                    self.assertEqual(self.opened(-1), MODEL + TEXT)


class TheLastWrapUpOpensTheText(Case):
    """A model that goes back to thinking after every wrap-up and answers only where the text channel was opened for it."""
    AGAIN = f"{MODEL}{THINK}{LONG}"
    IN_TEXT = f"{MODEL}{TEXT}{CALL}{END_MSG}{END}"

    def test_the_model_answers(self):
        for name, first, budget in (("after the budget", self.AGAIN, 60), ("after the empty-reply retry", f"{MODEL}{THINK}short{END}", 0),
                                    ("after a call was asked for again", self.IN_TEXT, 0)):
            with self.subTest(name):
                self.start(first, self.AGAIN, in_text=f"The answer is 42.{END_MSG}{END}")
                self.svc.answer_room = False
                content, reasoning, calls, done = self.run_request(max_new=60000, reasoning_budget_tokens=budget)
                self.assertEqual((content, calls, done["finish"]), ("The answer is 42.", [], "stop"))
                self.assertEqual(self.text_opened(), [False] * server.INKLING_TOOL_WRAPS + [True])
                self.assertEqual(self.opened(-2), MODEL)                 # the wrap-up before it left the model its choice
                self.assertNotIn(TEXT, reasoning)

    def test_thinking_there_too_is_thinking_and_ends_with_the_note(self):
        for tokenizer in (TypedInkTokenizer, InkTokenizer):              # (the tags as real special tokens, and read from the text)
            for again in (self.AGAIN, f"{THINK}{LONG}", f"\n{THINK}{LONG}", f"\n{self.AGAIN}", f"{MODEL}{self.AGAIN}", f"{MODEL}{TEXT}{END_MSG}{self.AGAIN}",
                          f"{END_MSG}{self.AGAIN}", f"\n{END_MSG}{self.AGAIN}"):
                with self.subTest(again=again[:60], tokenizer=tokenizer.__name__):
                    self.start(self.AGAIN, in_text=again, tokenizer=tokenizer)
                    content, reasoning, calls, done = self.run_request(max_new=60000, reasoning_budget_tokens=600)
                    self.assertEqual((content.strip(), calls, done["finish"]), (server.NO_ANSWER_THINKING, [], "length"))
                    self.assertEqual(len(self.engine.prompts), 1 + server.INKLING_TOOL_WRAPS)
                    self.assertLess(done["completion_tokens"], 600 + server.INKLING_TOOL_WRAPS * (server.INKLING_REWRAP_BUDGET + 100))
                    self.assertGreater(done["reasoning_tokens"], 600 + server.INKLING_TOOL_WRAPS * server.INKLING_REWRAP_BUDGET - 10)     # (it counts as thinking)

    def test_a_short_thought_there_and_then_the_answer_or_a_call(self):
        for then, want in ((f"{TEXT}It is 42.", ("It is 42.", [])), (CALL, ("", [("submit", {"answer": "42"})]))):
            with self.subTest(then=then):
                self.start(self.AGAIN, in_text=f"{THINK}So 42.{END_MSG}{MODEL}{then}{END_MSG}{END}")
                content, reasoning, calls, done = self.run_request(reasoning_budget_tokens=60)
                self.assertEqual(((content, calls), done["finish"]), (want, "stop"))
                self.assertTrue(reasoning.endswith("So 42."))

    def test_thinking_after_an_answer_keeps_the_answer(self):
        self.start(self.AGAIN, in_text=f"It is 42.{END_MSG}{self.AGAIN}")
        content, _, _, done = self.run_request(max_new=60000, reasoning_budget_tokens=60)
        self.assertEqual((content, done["finish"], len(self.engine.prompts)), ("It is 42.", "length", 1 + server.INKLING_TOOL_WRAPS))
        self.assertLess(done["completion_tokens"], 1000)

    QUOTED = f"The tag {THINK} opens a thought. " + "Normal answer. " * 120

    def test_a_tag_quoted_in_the_answer_stays_text(self):
        # the answer has begun, so the tag is quoted: all of it arrives, however long it is.  Also in a text of the model's own, and in a second one
        for before in ("", f"{MODEL}{TEXT}", TEXT, f"So.{END_MSG}{MODEL}{TEXT}", f"{THINK}Plan.{END_MSG}{MODEL}{TEXT}"):
            for quoted in (self.QUOTED, f"See {MODEL}{THINK} and {THINK}. " + self.QUOTED):
                with self.subTest(before=before, quoted=quoted[:30]):
                    self.start(self.AGAIN, in_text=f"{before}{quoted}{END_MSG}{END}")
                    self.svc.answer_room = False
                    content, _, calls, done = self.run_request(max_new=5000, reasoning_budget_tokens=60)
                    self.assertEqual((content, calls, done["finish"]), (("So." if before.startswith("So.") else "") + quoted, [], "stop"))

    def test_the_thinking_ends_also_after_every_retry(self):
        # thinking, no answer (asked again), thinking until the text is opened, a call there (asked again), thinking to the end: each retry gives a new budget
        self.start(f"{MODEL}{THINK}short{END}", self.AGAIN, in_text=f"{CALL}{END_MSG}{END}")
        self.svc.answer_room = False
        content, _, calls, done = self.run_request(max_new=60000, reasoning_budget_tokens=0)
        self.assertEqual(calls, [])
        self.assertEqual(content.count(ARGS), 1)
        self.assertEqual(self.text_opened(), [False, False, False, True, False, False, True])
        self.assertLess(done["completion_tokens"], 6 * (server.INKLING_REWRAP_BUDGET + 100))

    def test_a_call_written_there_is_never_run(self):
        for second, content_has, want in ((f"{CALL.replace('42', 'again')}{END_MSG}{END}", "", [("submit", {"answer": "again"})]), (self.AGAIN, ARGS, [])):
            with self.subTest(second=second[:40]):
                self.start(self.AGAIN, self.AGAIN, self.AGAIN, self.AGAIN, second, in_text=f"{CALL}{END_MSG}{END}")
                content, _, calls, done = self.run_request(max_new=60000, reasoning_budget_tokens=60)
                self.assertEqual(calls, want)
                self.assertIn(content_has, content)
                self.assertEqual(done["tool_markup_retry"]["reason"], "unreadable")                 # asked for once more, not twice
                self.assertEqual("unread_tool_markup" in done, not want)
                self.assertTrue(self.tok.decode(self.engine.prompts[4]).endswith(END_MSG + MODEL))
                self.assertLessEqual(sum(self.text_opened()), 2)

    #: What the model writes before a text channel that it opens itself, where the server had opened one for it -> the text of it that is the answer's
    ITS_OWN = {f"{MODEL}{TEXT}": "", TEXT: "", f"\n{MODEL}{TEXT}": "", f"{TEXT}{TEXT}": "", f"{MODEL}{TEXT}{MODEL}{TEXT}": "", f"{MODEL}{TEXT}{END_MSG}{MODEL}{TEXT}": "",
               f"So.{END_MSG}{MODEL}{TEXT}": "So.", f"{THINK}Plan.{END_MSG}{MODEL}{TEXT}": ""}

    def in_its_own_text(self, then):
        """The model's own text channel in the last try, going on with `then`: after the budget, and after a call was asked for again"""
        for before, answer in self.ITS_OWN.items():
            for first in (self.AGAIN, self.IN_TEXT):
                with self.subTest(before=before, first=first[:40]):
                    self.start(first, self.AGAIN, in_text=before + then)
                    self.svc.answer_room = False
                    content, _, calls, done = self.run_request(max_new=60000, reasoning_budget_tokens=60)
                    self.assertEqual((calls, self.text_opened()), ([], [False] * server.INKLING_TOOL_WRAPS + [True]))
                    self.assertLess(done["completion_tokens"], 60 + server.INKLING_TOOL_WRAPS * (server.INKLING_REWRAP_BUDGET + 100) + len(CALL))
                    yield answer, content, done

    def test_a_call_in_a_text_of_its_own_is_text(self):
        # there a header is quoted text, as in every text channel the model opens: only the message the server opened can be left without its end
        for answer, content, done in self.in_its_own_text(f"{MODEL}{CALL}{END_MSG}{END}"):
            self.assertTrue(content.startswith(answer) and content.endswith(MODEL + CALL), content)
            self.assertEqual(done["finish"], "stop")

    def test_thinking_in_a_text_of_its_own_ends_too(self):
        for header in ("", MODEL):
            for answer, content, done in self.in_its_own_text(f"{header}{THINK}{LONG}"):
                self.assertTrue(content.startswith(answer), content)
                self.assertEqual(content.endswith(server.NO_ANSWER_THINKING), not answer)
                self.assertEqual(done["finish"], "length")

    def test_a_required_call_does_not_get_the_text_opened(self):
        required, named = inkling_dialect.force_text("<tool_call>\n"), self.forced("submit")
        for name, force, first in (("required", required, self.AGAIN.removeprefix(MODEL)), ("named, broken, then thinking", named, f'"42"]{END_MSG}{self.AGAIN}')):
            with self.subTest(name):
                self.start(first, self.AGAIN, in_text=f"42{END_MSG}{END}")
                content, _, calls, done = self.run_request(max_new=60000, force=force, reasoning_budget_tokens=60)
                self.assertEqual((calls, done["finish"], any(self.text_opened())), ([], "length", False))
                self.assertEqual(len(self.engine.prompts), 1 + server.INKLING_TOOL_WRAPS)
                self.assertEqual(content == server.NO_ANSWER_THINKING, force is required)           # (named: the broken call is what the client sees)
        self.start(self.AGAIN.removeprefix(MODEL), self.AGAIN, self.AGAIN, f"{CALL}{END_MSG}{END}")
        content, _, calls, done = self.run_request(force=required, reasoning_budget_tokens=60)
        self.assertEqual((content, calls, done["finish"]), ("", [("submit", {"answer": "42"})], "stop"))


class TextIsNeverRun(Case):
    def test_a_call_in_the_thinking(self):
        # the lost form without a header: after a closed thinking turn, or inside one, it is thinking
        for hidden in (f"Plan.{END_MSG}{CALL}{END_MSG}", f"Plan: {CALL}{END_MSG}"):
            with self.subTest(hidden=hidden):
                self.start(f"{MODEL}{THINK}{hidden}{END}", f"{TEXT}Done.{END_MSG}{END}")
                content, reasoning, calls, _ = self.run_request()
                self.assertEqual((content, calls), ("Done.", []))
                self.assertIn(CALL, reasoning)

    def test_a_call_in_the_text_channel_is_asked_for_again(self):
        self.start(f"{MODEL}{TEXT}{CALL}{END_MSG}{END}", f"{CALL.replace('42', 'again')}{END_MSG}{END}")
        content, _, calls, done = self.run_request()
        self.assertEqual((content, calls), ("", [("submit", {"answer": "again"})]))      # the model's second try, not the text, and not its name either
        self.assertEqual(done["tool_markup_retry"]["reason"], "unreadable")
        self.assertTrue(self.tok.decode(self.engine.prompts[1]).endswith(END_MSG + MODEL))

    def test_a_forced_call_is_opened_once_more(self):
        force = self.forced("submit")
        self.start('"42"]' + END_MSG + END, '{"answer":"42"}}' + END_MSG + END)
        _, _, calls, done = self.run_request(force=force)
        self.assertEqual((calls, done["tool_markup_retry"]["reason"]), ([("submit", {"answer": "42"})], "unreadable"))
        self.assertTrue(self.tok.decode(self.engine.prompts[1]).endswith(END_MSG + force))
        self.assertEqual(self.tok.decode(self.engine.prompts[1]).count(MODEL), 2)       # (the first try's and this one)

    def test_the_second_try_is_for_the_qwen_form_and_inkling_only(self):
        for family, armed in ((None, True), ("inkling2", True), ("comet", False), ("hy4", False), ("hy4-flash", False), ("ling32", False),
                              ("nemochonk", False), ("qwen4", False), ("nano", False)):
            with self.subTest(family=family):
                self.start(f"{MODEL}{TEXT}42{END_MSG}{END}")
                self.svc.family = family
                with mock.patch.object(server, "ToolMarkupHold", side_effect=server.ToolMarkupHold) as hold:
                    self.run_request()
                self.assertEqual([c.args for c in hold.call_args_list], [(armed,)])

    def test_the_second_try_may_not_think_without_end(self):
        self.start(f"{MODEL}{TEXT}{CALL}{END_MSG}{END}", f"{MODEL}{THINK}{LONG}")
        content, _, calls, done = self.run_request(max_new=60000)
        self.assertEqual((content, calls, done["finish"]), (server.NO_ANSWER_THINKING, [], "length"))
        self.assertEqual(self.text_opened(), [False] * server.INKLING_TOOL_WRAPS + [True])
        self.assertLess(done["completion_tokens"], server.INKLING_TOOL_WRAPS * (server.INKLING_REWRAP_BUDGET + 100))

    def test_without_a_second_try_it_is_shown_and_marked(self):
        self.start(f"{MODEL}{TEXT}{CALL}{END_MSG}{END}")
        self.svc.tool_markup_retry = False
        content, _, calls, done = self.run_request()
        self.assertEqual(calls, [])
        self.assertIn(ARGS, content)
        self.assertEqual(done["unread_tool_markup"]["reason"], "unreadable")

    def test_quoted_and_ordinary_text(self):
        def text(*parts):                                                # (a part, are its tags real special tokens)
            tok = TypedInkTokenizer()
            ids = [t for part, special in ((MODEL + TEXT, True), *parts, (END_MSG + END, True)) for t in tok.encode(part, parse_special=special)]
            return ids, "".join(part for part, _ in parts)
        for name, parts in {
            "a tag spelled with ordinary tokens": [(CALL, False)],
            "a real tag after a sentence": [(f"Call it like this: {CALL}", True)],
            "a real tag, no arguments": [(f"submit{TAG} is the form of a call.", True)],
            "a name that is not declared": [(CALL.replace("submit", "delete_all"), True)],
            "a tool's name and more text": [("submit is the tool to use here.", True)],
        }.items():
            with self.subTest(name):
                ids, want = text(*parts)
                self.start(ids)
                content, _, calls, done = self.run_request()
                self.assertEqual((content, calls, done["finish"]), (want, [], "stop"))
                self.assertEqual(len(self.engine.prompts), 1)

    def test_an_undeclared_name_in_the_tool_channel(self):
        bad = f'delete_all{TAG}{{"name":"delete_all","args":{{}}}}{END_MSG}{END}'
        self.start(MODEL + bad, bad)
        content, _, calls, done = self.run_request()
        self.assertEqual(calls, [])
        self.assertIn("delete_all", content)
        self.assertEqual(done["tool_markup_retry"], {"reason": "rejected", "chars": len(content), "names": ["delete_all"]})
        self.assertIn("unread_tool_markup", done)


#: A call to a declared tool in every form the parsers of other models run, as plain text
AS_TEXT = {
    "json": '<tool_call>\n{"name": "submit", "arguments": {"answer": "42"}}\n</tool_call>',
    "json on one line": '<tool_call>{"name":"submit","args":{"answer":"42"}}</tool_call>',
    "function": "<tool_call>\n<function=submit>\n<parameter=answer>\n42\n</parameter>\n</function>\n</tool_call>",
}
AS_TEXT_BARE = {
    "bare function": "<function=submit>\n<parameter=answer>\n42\n</parameter>\n</function>",
    "bare invoke": '<invoke name="submit">\n<parameter name="answer">42</parameter>\n</invoke>',
    "function_calls": '<function_calls>\n<invoke name="submit">\n<parameter name="answer">42</parameter>\n</invoke>\n</function_calls>',
}


class OrdinaryTextMakesNoCall(Case):
    def shown_as_it_is(self, text, **request):
        """One pass, no call, the text unchanged, and nothing that tells the client or the model that a call was meant."""
        self.start(f"{MODEL}{TEXT}{text}{END_MSG}{END}", f"{CALL}{END_MSG}{END}")
        content, _, calls, done = self.run_request(**request)
        self.assertEqual((content, calls, done["finish"]), (text, [], "stop"))
        self.assertEqual(len(self.engine.prompts), 1)
        self.assertFalse({"tool_markup_retry", "unread_tool_markup", "rejected_tool_calls"} & set(done))

    def test_examples_and_code(self):
        for form, call in {**AS_TEXT, **AS_TEXT_BARE}.items():
            for name, text in {"example": f"Example:\n{call}", "text after it": f"{call}\nis how a call is written.", "fenced": f"```\n{call}\n```",
                               "fenced after a sentence": f"Write:\n```xml\n{call}\n```", "inline": f"Use `{call}` here.", "indented": f"Like this:\n    {call}",
                               "two of them": f"{call}\n{call}"}.items():
                with self.subTest(form=form, name=name):
                    self.shown_as_it_is(text)
        for form, call in AS_TEXT_BARE.items():
            with self.subTest(form=form, name="alone"):
                self.shown_as_it_is(call)

    def test_an_example_in_the_wrong_channel(self):
        self.shown_as_it_is(f"{CALL}\nThis is what a call looks like.")          # a real tag, whole arguments, and the text goes on
        for body in ("EXAMPLE: " + ARGS, f"```json\n{ARGS}\n```"):
            with self.subTest(body=body):
                self.start(f"{MODEL}submit{TAG}{body}{END_MSG}{END}", f"{CALL}{END_MSG}{END}")
                content, _, calls, _ = self.run_request()
                self.assertEqual((content, calls, len(self.engine.prompts)), (body, [], 1))

    def test_with_tool_choice_required_stop_strings_and_no_tools(self):
        example = f"Example:\n{AS_TEXT['json']}"
        self.shown_as_it_is(example, stop=["</tool_call>\n\n"])
        self.shown_as_it_is(example, tools=[])
        self.shown_as_it_is(AS_TEXT["json"], tools=[])
        self.start(f"{TEXT}{example}{END_MSG}{END}", f"{CALL}{END_MSG}{END}")
        content, _, calls, _ = self.run_request(force=inkling_dialect.force_text("<tool_call>\n"))      # tool_choice "required": the header alone
        self.assertEqual((content, calls, len(self.engine.prompts)), (example, [], 1))

    def test_a_real_call_beside_quoted_ones(self):
        example = f"Example:\n{AS_TEXT['json'].replace('42', 'quoted')}\n```\nan open fence"
        self.start(f"{MODEL}{TEXT}{example}{END_MSG}{MODEL}{CALL}{END_MSG}{END}")
        content, _, calls, _ = self.run_request()
        self.assertEqual((content, calls), (example, [("submit", {"answer": "42"})]))

    def test_an_example_before_a_broken_call_is_kept(self):
        example = f"Example:\n{AS_TEXT['json'].replace('42', 'quoted')}"
        self.start(f"{MODEL}{TEXT}{example}{END_MSG}{MODEL}submit{TAG}{ARGS[:-1]}{END_MSG}{END}", f"{CALL}{END_MSG}{END}")
        content, _, calls, done = self.run_request()
        self.assertEqual((content, calls), (example, [("submit", {"answer": "42"})]))
        self.assertEqual(done["tool_markup_retry"]["reason"], "unreadable")


class ACallAloneInTheTextIsAskedForOnce(Case):
    def test_only_a_native_second_try_runs(self):
        for form, call in AS_TEXT.items():
            with self.subTest(form=form):
                self.start(f"{MODEL}{TEXT}{call}{END_MSG}{END}", f"{CALL.replace('42', 'again')}{END_MSG}{END}")
                content, _, calls, done = self.run_request()
                self.assertEqual((content, calls), ("", [("submit", {"answer": "again"})]))
                self.assertEqual(done["tool_markup_retry"], {"reason": "unreadable", "chars": len(call), "names": []})

    def test_the_same_text_again_is_shown(self):
        call = AS_TEXT["json"]
        self.start(f"{MODEL}{TEXT}{call}{END_MSG}{END}", f"{TEXT}{call}{END_MSG}{END}")
        content, _, calls, done = self.run_request()
        self.assertEqual((content, calls, len(self.engine.prompts)), (call, [], 2))
        self.assertEqual(done["unread_tool_markup"]["reason"], "unreadable")

    def test_retry_off_an_undeclared_name_and_a_cut(self):
        call = AS_TEXT["json"]
        self.start(f"{MODEL}{TEXT}{call}{END_MSG}{END}", f"{CALL}{END_MSG}{END}")
        self.svc.tool_markup_retry = False
        content, _, calls, done = self.run_request()
        self.assertEqual((content, calls, len(self.engine.prompts)), (call, [], 1))
        self.assertEqual(done["unread_tool_markup"]["reason"], "unreadable")
        other = call.replace("submit", "delete_all")
        self.start(f"{MODEL}{TEXT}{other}{END_MSG}{END}", f"{CALL}{END_MSG}{END}")
        content, _, calls, _ = self.run_request()
        self.assertEqual((content, calls, len(self.engine.prompts)), (other, [], 1))
        self.start(f"{MODEL}{TEXT}{call}{END_MSG}{END}", f"{CALL}{END_MSG}{END}")
        content, _, calls, done = self.run_request(max_new=40)
        self.assertEqual((calls, len(self.engine.prompts), done["finish"]), ([], 1, "length"))
        self.assertTrue(call.startswith(content) and content)

    def test_tool_choice(self):
        call = AS_TEXT["json"]
        self.start(f"{TEXT}{call}{END_MSG}{END}", f"{CALL}{END_MSG}{END}")
        content, _, calls, _ = self.run_request(force=inkling_dialect.force_text("<tool_call>\n"))
        self.assertEqual((content, calls, len(self.engine.prompts)), ("", [("submit", {"answer": "42"})], 2))
        self.start('{"answer":"42"}}' + END_MSG + END)
        content, _, calls, _ = self.run_request(force=self.forced("submit"))
        self.assertEqual((content, calls, len(self.engine.prompts)), ("", [("submit", {"answer": "42"})], 1))

    def test_the_name_is_kept_back_only_while_it_may_be_a_calls(self):
        p = InklingOutputParser(tools=TOOLS, stream_tools=True)
        def feed(piece, special=False):
            return "".join(ev.text for ev in p.feed_token(piece, is_special=special))
        self.assertEqual([feed(MODEL, True), feed(TEXT, True), feed("sub"), feed("mit"), feed(" it"), feed(" now")], ["", "", "", "", "submit it", " now"])
        for first in ("", "First."):                                     # the reply's first text message, and a later one
            before = f"{TEXT}{first}{END_MSG}{MODEL}" if first else ""
            for text in ("submit", "submit\n", "sub", "write_file it is", "submit \n\n\n 42", "submitted"):
                with self.subTest(first=first, text=text):
                    self.start(f"{MODEL}{before}{TEXT}{text}{END_MSG}{END}")
                    content, _, calls, done = self.run_request()
                    self.assertEqual((content, calls, len(self.engine.prompts)), (first + text, [], 1))
            with self.subTest(first=first, text="a call"):
                self.start(f"{MODEL}{before}{TEXT}{CALL}{END_MSG}{END}", f"{CALL.replace('42', 'again')}{END_MSG}{END}")
                content, _, calls, _ = self.run_request()
                self.assertEqual((content, calls), (first, [("submit", {"answer": "again"})]))
                self.start(f"{MODEL}{before}{TEXT}{CALL}{END_MSG}{END}")
                self.svc.tool_markup_retry = False
                content, _, calls, _ = self.run_request()
                self.assertEqual((content.count("<tool_call>\nsubmit"), content.count("submit"), calls), (1, 2, []))     # (the name and the one in ARGS)

    def test_text_that_only_starts_like_one_is_streamed(self):
        for text in ("<tool is not a tag", "<tool_calls> are fun", " <b>42</b>", "<"):
            with self.subTest(text=text):
                self.start(f"{MODEL}{TEXT}{text}{END_MSG}{END}")
                content, _, calls, _ = self.run_request()
                self.assertEqual((content, calls, len(self.engine.prompts)), (text, [], 1))


class StopStringsAreForTheAnswer(Case):
    """The request's `stop` strings end the model's answer.  A call that was not run is none of it: the server writes the lines around it."""
    BROKEN = f"submit{TAG}{ARGS[:-1]}"                                    # a call in its own channel that does not read
    SHOWN = f"<tool_call>\nsubmit\n{ARGS}\n</tool_call>"
    STOPS = (["\n"], ["</tool_call>\n\n"], ["</tool_call>"], ["<tool_call>"], ["submit"], ["\n\n", "42"])

    def same_with_and_without(self, *scripts, stops=STOPS, retry=True, **request):
        """-> the reply without stop strings; each of `stops` gives the same one."""
        def reply(**sampling):
            self.start(*scripts)
            self.svc.tool_markup_retry = retry
            content, _, calls, done = self.run_request(**request, **sampling)
            return content, calls, len(self.engine.prompts), {k: v for k, v in done.items() if k != "timings"}
        plain = reply()
        for stop in stops:
            with self.subTest(stop=stop, script=scripts[0]):
                self.assertEqual(reply(stop=stop), plain)
        return plain

    def test_a_call_that_is_not_run_is_asked_for_again_as_without_them(self):
        for first in (f"{MODEL}{TEXT}{CALL}{END_MSG}{END}", f"{MODEL}{self.BROKEN}{END_MSG}{END}", f"{MODEL}{self.BROKEN}{END}",
                      f"{MODEL}{TEXT}{AS_TEXT['json']}{END_MSG}{END}"):
            content, calls, passes, done = self.same_with_and_without(first, f"{CALL}{END_MSG}{END}")
            self.assertEqual((content, calls, passes, done["finish"]), ("", [("submit", {"answer": "42"})], 2, "stop"))
            self.assertIn("tool_markup_retry", done)

    def test_it_is_shown_whole_and_marked_as_without_them(self):
        call = f"{MODEL}{TEXT}{CALL}{END_MSG}{END}"
        for scripts, retry, passes in (((call,), False, 1), ((call, f"{TEXT}{CALL}{END_MSG}{END}"), True, 2)):
            content, calls, n, done = self.same_with_and_without(*scripts, retry=retry)
            self.assertEqual((content, calls, n, done["finish"]), (self.SHOWN, [], passes, "stop"))
            self.assertEqual(done["unread_tool_markup"], {"reason": "unreadable", "chars": len(self.SHOWN)})
        content, _, _, done = self.same_with_and_without(MODEL + ACutOrBrokenCallIsNoCall.WRITE + "0" * 200, max_new=150)
        self.assertEqual(done["unread_tool_markup"]["reason"], "cut_off")
        self.assertIn("write_file", content)

    def test_text_before_it_is_kept_in_its_place(self):
        # the text ends like a stop string, which holds it back: it still comes first, and the rest of the stop string is not looked for in the call
        for end in (END_MSG + END, END):                                 # (the call's message ended, or the reply ended inside the call)
            scripts = f"{MODEL}{TEXT}So.\nEN{END_MSG}{MODEL}{self.BROKEN}{end}", f"{CALL}{END_MSG}{END}"
            stops = (["END"], ["EN\n"], ["\nEN\n<tool_call>"])
            content, calls, passes, _ = self.same_with_and_without(*scripts, stops=stops)
            self.assertEqual((content, calls, passes), ("So.\nEN", [("submit", {"answer": "42"})], 2))
            content, _, _, done = self.same_with_and_without(*scripts, stops=stops, retry=False)
            self.assertTrue(content.startswith("So.\nEN\n<tool_call>\nsubmit"), content)
            self.assertIn("unread_tool_markup", done)

    def test_a_stop_string_does_not_come_together_across_it(self):
        script = f"{MODEL}{TEXT}EN{END_MSG}{MODEL}{self.BROKEN}{END_MSG}{MODEL}{TEXT}D of it.{END_MSG}{END}"
        content, _, passes, done = self.same_with_and_without(script, stops=(["END"], ["it.\n"]))
        self.assertTrue(content.startswith("EN\n<tool_call>") and content.endswith("</tool_call>D of it."), content)
        self.assertEqual((passes, done["finish"], "unread_tool_markup" in done), (1, "stop", False))

    def test_the_answer_itself_still_ends_at_them(self):
        for stop, text, want in ((["END"], "It is 42. END and more", "It is 42. "), (["\n"], "42\nmore", "42"), (["42", "is"], "It is 42.", "It ")):
            answer = f"{MODEL}{TEXT}{text}{END_MSG}{END}"
            # alone (one token is one letter here: the string comes in pieces), before a call, and after one
            for name, script, shown in (("alone", answer, want), ("before", f"{MODEL}{TEXT}{text}{END_MSG}{MODEL}{self.BROKEN}{END_MSG}{END}", want),
                                        ("after", f"{MODEL}{self.BROKEN}{END_MSG}{answer}", None)):
                with self.subTest(stop=stop, name=name):
                    self.start(script, f"{CALL}{END_MSG}{END}")
                    content, _, calls, done = self.run_request(stop=stop)
                    if shown is None:
                        head, _, content = content.partition("</tool_call>")
                        self.assertTrue(head.startswith("<tool_call>\nsubmit"), head)
                    self.assertEqual((content, calls, len(self.engine.prompts)), (want, [], 1))
                    self.assertEqual((done["finish"], done["stop_sequence"]), ("stop", next(s for s in stop if s in text and want + s in text)))

    def test_a_stop_string_right_after_it_ends_the_reply_there(self):
        # nothing visible follows the call, but the answer did reach its stop string: no second try, and the call is not lost
        self.start(f"{MODEL}{TEXT}{CALL}{END_MSG}\n{END}", f"{CALL}{END_MSG}{END}")
        content, _, calls, done = self.run_request(stop=["\n"])
        self.assertEqual((content, calls, len(self.engine.prompts)), (self.SHOWN, [], 1))
        self.assertEqual((done["finish"], done["stop_sequence"], done["unread_tool_markup"]["reason"]), ("stop", "\n", "unreadable"))
        # only the start of one: no stop string, so all is as without it
        content, calls, _, _ = self.same_with_and_without(f"{MODEL}{TEXT}{CALL}{END_MSG}\n{END}", f"{CALL}{END_MSG}{END}", stops=(["\n\n"], ["\nUser:"]))
        self.assertEqual((content, calls), ("", [("submit", {"answer": "42"})]))


class ACutOrBrokenCallIsNoCall(Case):
    WRITE = f'write_file{TAG}{{"name":"write_file","args":{{"path":"a.py","content":"x = 1'

    def test_cut_by_max_tokens(self):
        self.start(MODEL + self.WRITE + "0" * 200)
        content, _, calls, done = self.run_request(max_new=150)
        self.assertEqual((calls, done["finish"]), ([], "length"))
        self.assertIn('"path":"a.py"', content)                          # the client sees what was written
        self.assertEqual(done["unread_tool_markup"]["reason"], "cut_off")
        self.assertEqual(len(self.engine.prompts), 1)

    def test_cut_by_the_engines_repeat_guard(self):
        self.start(MODEL + self.WRITE + "0" * 200)                       # ends by itself, no end token, the engine says "stop"
        content, _, calls, done = self.run_request()
        self.assertEqual((calls, done["finish"]), ([], "length"))
        self.assertEqual(done["unread_tool_markup"]["reason"], "cut_off")
        self.assertIn("repeat guard ended the reply", self.log)
        self.assertIn("inside a tool call, which is not run", self.log)

    def test_the_repeat_guard_is_named_only_when_it_acted(self):
        self.start(f"{MODEL}{TEXT}42{END_MSG}{END}")
        self.run_request()
        self.assertNotIn("repeat guard", self.log)
        self.start(f"{MODEL}{THINK}" + "0" * 200)
        content, _, _, done = self.run_request()
        self.assertEqual((content, done["finish"]), (server.NO_ANSWER_REPEATED, "length"))

    def test_the_client_gets_no_call_and_no_tool_calls_reason(self):
        self.start(MODEL + self.WRITE + "0" * 200)
        with contextlib.redirect_stdout(io.StringIO()):
            chunks = [c for c in openai_chunks(self.svc, {}, [1, 2, 3], True, TOOLS, 150, threading.Event()) if c]
        self.assertFalse([c for c in chunks if c["choices"][0]["delta"].get("tool_calls")])
        self.assertEqual(chunks[-1]["choices"][0]["finish_reason"], "length")

    def test_the_model_stopped_inside_the_call(self):
        self.start(f"{MODEL}{self.WRITE}{END}", f'{self.WRITE}"}}}}{END_MSG}{END}')
        content, _, calls, done = self.run_request()
        self.assertEqual((content, calls), ("", [("write_file", {"path": "a.py", "content": "x = 1"})]))
        self.assertEqual(done["tool_markup_retry"]["reason"], "cut_off")

    def test_forms(self):
        def read(body, reason, tag=TAG):
            p = InklingOutputParser(tools=TOOLS, stream_tools=True)
            raw = f"{MODEL}{TEXT}First.{END_MSG}{MODEL}submit{tag}{body}"
            evs = [ev for ch in raw for ev in p.feed(ch)] + p.finish(reason)
            return [ev.call.arguments for ev in evs if ev.kind == "tool_call"], "".join(ev.text for ev in evs if ev.kind == "content")
        whole = {"answer": "42"}
        for body, reason, want in [
            (ARGS + END_MSG, "stop", [whole]),
            (ARGS, "length", [whole]),                                   # whole JSON: only the end tag is missing
            ('{"name":"submit"}' + END_MSG, "stop", [{}]),               # a tool without arguments
            ('{"name":"submit","args":null}' + END_MSG, "stop", [{}]),
            ('{"name":"submit","args":"{\\"answer\\":\\"42\\"}"}' + END_MSG, "stop", [whole]),
            (ARGS[:-1], "length", []), (ARGS[:-1], "stop", []), (ARGS[:20] + END_MSG, "stop", []), ("{", "length", []), ("", "length", []),
            ('{"name":"submit","args":{"answer":}}' + END_MSG, "stop", []),
            ('{"name":"submit","args":"forty-two"}' + END_MSG, "stop", []),
            ('{"name":"submit","args":["42"]}' + END_MSG, "stop", []),
            ('{"answer":"42"}' + END_MSG, "stop", []),                   # was run as submit() with the answer dropped
            (ARGS + '\n{"name":"submit"', "length", []), (ARGS + '\n{"name":"submit"' + END_MSG, "stop", []),
            (ARGS + " and so on" + END_MSG, "stop", []), ("[" + ARGS + "]" + END_MSG, "stop", []),
        ]:
            with self.subTest(body=body, reason=reason):
                calls, content = read(body, reason)
                self.assertEqual(calls, want)
                if not want:
                    self.assertTrue(content.startswith("First.\n<tool_call>\nsubmit"), content)
        for prose in ("EXAMPLE: " + ARGS, f"```json\n{ARGS}\n```"):       # (prose and code in the tool channel: the plain text it is, #6620)
            for body, reason in ((prose + END_MSG, "stop"), (prose, "length")):
                self.assertEqual(read(body, reason), ([], "First." + prose))
        # the free-text channel shows its end only by the message's end
        self.assertEqual(read("some text", "length", "<|content_invoke_tool_text|>")[0], [])
        self.assertEqual(read("some text" + END_MSG, "stop", "<|content_invoke_tool_text|>")[0], [{"input": "some text"}])
        self.assertEqual(read(ARGS[:-1] + END_MSG, "stop", "<|content_invoke_tool_text|>")[0], [])
        invoke = '<invoke name="write_file"><parameter name="path">a</parameter></invoke>'
        self.assertEqual(read(invoke + END_MSG, "stop", "<|content_invoke_tool_text|>")[0], [{"path": "a"}])
        for quoted in ("EXAMPLE: " + invoke, invoke * 2, "EXAMPLE: <function=write_file>\n<parameter=path>\na\n</parameter>\n</function>"):
            self.assertEqual(read(quoted + END_MSG, "stop", "<|content_invoke_tool_text|>")[0], [], quoted)

    def test_a_function_block_in_the_free_text_channel_runs_in_its_place(self):
        # (the base parser used to hold it to the end, for text that might follow, and then showed it as text after the answer)
        call = "<function=submit>\n<parameter=answer>\n%s\n</parameter>\n</function>"
        for value in ("42", "a\n" + call % "quoted"):
            with self.subTest(value=value):
                p = InklingOutputParser(tools=TOOLS)
                evs = p.feed(f"{MODEL}submit<|content_invoke_tool_text|>{call % value}{END_MSG}{MODEL}{TEXT}Done.{END_MSG}{END}") + p.finish("stop")
                self.assertEqual([(ev.kind, ev.call.arguments if ev.call else ev.text) for ev in evs],
                                 [("tool_call", {"answer": value}), ("content", "Done.")])

    def test_a_call_quoted_inside_an_undeclared_one_is_not_run(self):
        inner = "\n<function=submit>\n<parameter=answer>\nquoted\n</parameter>\n</function>\n"
        args = json.dumps({"name": "delete_all", "args": {"x": inner + "```\n`<tool_call>"}})
        for tag, body in (("<|content_invoke_tool_text|>", f"<function=delete_all>{inner}</function>"), ("<|content_invoke_tool_text|>", args), (TAG, args)):
            with self.subTest(tag=tag, body=body):
                p = InklingOutputParser(tools=TOOLS, stream_tools=True, declared_only=True)
                evs = p.feed(f"{MODEL}delete_all{tag}{body}{END_MSG}")
                self.assertEqual({ev.kind for ev in evs}, {"content"})
                evs = p.feed(f"{MODEL}{CALL}{END_MSG}{END}") + p.finish("stop")          # the call after it is not touched by what was quoted
                self.assertEqual([(ev.kind, ev.call.arguments) for ev in evs], [("tool_call", {"answer": "42"})])

    def test_a_call_quoted_inside_a_broken_call_is_not_run(self):
        inner = '\n<tool_call>\n{"name": "submit", "arguments": {"answer": "quoted"}}\n</tool_call>\n'
        for end, reason in ((END_MSG, "stop"), ("", "length")):
            with self.subTest(reason=reason):
                p = InklingOutputParser(tools=TOOLS, stream_tools=True)
                evs = p.feed(f'{MODEL}{self.WRITE}{inner}{end}') + p.finish(reason)
                self.assertFalse([ev for ev in evs if ev.kind == "tool_call"])


class TheStartedServer(unittest.TestCase):
    """The server as main() starts it for Inkling-2-Mini and Tess (its family, its settings), over HTTP."""
    REQUEST = {"model": "inkling-2-mini-sq-20", "messages": [{"role": "user", "content": "6*7?"}], "max_tokens": 2000, "temperature": 0,
               "tools": [{"type": "function", "function": t} for t in TOOLS]}

    def test_an_example_is_text_whole_and_streamed(self):
        example = f"Example:\n{AS_TEXT['json']}"
        with tempfile.TemporaryDirectory() as td:
            with _MockServerHarness(Path(td), [f"{MODEL}{TEXT}{example}{END_MSG}{END}"], parallel=1) as h:
                url = f"http://127.0.0.1:{h.port}/v1/chat/completions"
                whole, = _post_json(url, self.REQUEST)["choices"]
                body = json.dumps({**self.REQUEST, "stream": True}).encode()
                with urllib.request.urlopen(urllib.request.Request(url, body, {"Content-Type": "application/json"}), timeout=30) as r:
                    lines = [ln[6:] for ln in r.read().decode().splitlines() if ln.startswith("data: ") and ln != "data: [DONE]"]
        self.assertEqual((whole["message"]["content"], whole["message"].get("tool_calls"), whole["finish_reason"]), (example, None, "stop"))
        choices = [c for ln in lines for c in json.loads(ln).get("choices", [])]
        self.assertEqual("".join(c["delta"].get("content") or "" for c in choices), example)
        self.assertFalse([c for c in choices if c["delta"].get("tool_calls")])
        self.assertEqual([c["finish_reason"] for c in choices if c.get("finish_reason")], ["stop"])

    def whole_and_streamed(self, scripts, **request):
        """The same request twice, each with the engine passes `scripts` -> ((content, calls, finish, mark), the same from the stream, the engine's prompts)"""
        with tempfile.TemporaryDirectory() as td:
            with _MockServerHarness(Path(td), [*scripts, *scripts], parallel=1) as h:
                url = f"http://127.0.0.1:{h.port}/v1/chat/completions"
                reply = _post_json(url, {**self.REQUEST, **request})
                body = json.dumps({**self.REQUEST, **request, "stream": True}).encode()
                with urllib.request.urlopen(urllib.request.Request(url, body, {"Content-Type": "application/json"}), timeout=30) as r:
                    chunks = [json.loads(ln[6:]) for ln in r.read().decode().splitlines() if ln.startswith("data: ") and ln != "data: [DONE]"]
                prompts = [h.tok.decode([int(t) for t in ln.split()[-1].split(",")]) for ln in Path(h.record_path).read_text(encoding="utf-8").splitlines()]
        choice, = reply["choices"]
        whole = (choice["message"].get("content") or "", "".join(c["function"]["arguments"] for c in choice["message"].get("tool_calls") or []),
                 choice["finish_reason"], reply.get("strata_unread_tool_markup"))
        choices = [c for x in chunks for c in x.get("choices", [])]
        streamed = ("".join(c["delta"].get("content") or "" for c in choices),
                    "".join(tc["function"].get("arguments") or "" for c in choices for tc in c["delta"].get("tool_calls") or []),
                    [c["finish_reason"] for c in choices if c.get("finish_reason")][-1], next((x[k] for x in chunks for k in x if k == "strata_unread_tool_markup"), None))
        return whole, streamed, prompts

    def test_stop_strings_and_a_call_that_is_not_run(self):
        first, native = f"{MODEL}{TEXT}{CALL}{END_MSG}{END}", f"{CALL}{END_MSG}{END}"
        shown = StopStringsAreForTheAnswer.SHOWN
        for scripts, want in (((first, native), ("", {"answer": "42"}, "tool_calls", None)),
                              ((first, first.removeprefix(MODEL)), (shown, None, "stop", {"reason": "unreadable", "chars": len(shown)}))):
            for stop in ("\n", "</tool_call>\n\n"):
                with self.subTest(stop=stop, want=want[2]):
                    whole, streamed, _ = self.whole_and_streamed(scripts, stop=[stop])
                    for content, args, finish, mark in (whole, streamed):
                        self.assertEqual((content, json.loads(args) if args else None, finish, mark), want)

    def test_thinking_after_every_wrap_up(self):
        again = f"{MODEL}{THINK}{LONG[:4000]}"
        note, call = (server.NO_ANSWER_THINKING, "", "length", None), (f"{MODEL}{CALL}", "", "stop", None)
        for name, last, choice, opener, want in (
                ("answers in the opened text", f"It is 42.{END_MSG}{END}", "auto", MODEL + TEXT, ("It is 42.", "", "stop", None)),
                ("quotes a thinking tag in a long answer", f"{TheLastWrapUpOpensTheText.QUOTED}{END_MSG}{END}", "auto", MODEL + TEXT,
                 (TheLastWrapUpOpensTheText.QUOTED, "", "stop", None)),
                ("thinks there too", again, "auto", MODEL + TEXT, note), ("a call is required", again, "required", MODEL, note),
                ("a call in a text of its own", f"{MODEL}{TEXT}{MODEL}{CALL}{END_MSG}{END}", "auto", MODEL + TEXT, call),
                ("a call after a second text tag", f"{TEXT}{MODEL}{CALL}{END_MSG}{END}", "auto", MODEL + TEXT, call)):
            with self.subTest(name):
                whole, streamed, prompts = self.whole_and_streamed([again, again, again, last], tool_choice=choice, reasoning_budget_tokens=60, max_tokens=5000)
                self.assertEqual((whole, streamed), (want, want))
                self.assertEqual([prompts[k].endswith(END_MSG + opener) for k in (3, 7)], [True, True])
                self.assertEqual(len(prompts), 8)

    def test_a_call_in_the_text_channel_is_asked_for_again(self):
        with tempfile.TemporaryDirectory() as td:
            scripts = [f"{MODEL}{TEXT}{CALL}{END_MSG}{END}", f"{CALL}{END_MSG}{END}"]
            with _MockServerHarness(Path(td), scripts, parallel=1) as h:
                reply = _post_json(f"http://127.0.0.1:{h.port}/v1/chat/completions", self.REQUEST)
        choice, = reply["choices"]
        self.assertEqual([(c["function"]["name"], json.loads(c["function"]["arguments"])) for c in choice["message"]["tool_calls"]],
                         [("submit", {"answer": "42"})])
        self.assertEqual(choice["finish_reason"], "tool_calls")
        self.assertFalse(choice["message"].get("content"))


class SeveralTurns(Case):
    def test_a_call_its_result_and_the_next_call(self):
        """The second turn's prompt holds the first call and its result; its reply opens in the thinking, runs dry and still ends in a call."""
        self.start(f"{MODEL}{THINK}Write it.{END_MSG}{MODEL}{ACutOrBrokenCallIsNoCall.WRITE}\"}}}}{END_MSG}{END}",
                   f"{MODEL}{THINK}Now submit.{END}", f"{CALL}{END_MSG}{END}")
        messages = [{"role": "user", "content": "Write a.py, then submit."}]
        tools = [{"type": "function", "function": t} for t in TOOLS]
        turns = []
        for _ in range(2):
            ids, thinking, max_new = self.svc.prepare(messages, tools, {"reasoning_effort": "high"}, 4000)
            with contextlib.redirect_stdout(io.StringIO()):
                calls = [x.call for kind, x in self.svc.run(ids, thinking, TOOLS, max_new, {}, threading.Event(), declared_only=True)
                         if kind == "event" and x.kind == "tool_call"]
            turns.append([(c.name, c.arguments) for c in calls])
            messages += [{"role": "assistant", "content": "", "tool_calls": [
                              {"id": calls[0].id, "type": "function",
                               "function": {"name": calls[0].name, "arguments": json.dumps(calls[0].arguments)}}]},
                         {"role": "tool", "tool_call_id": calls[0].id, "content": "ok"}]
        self.assertEqual(turns, [[("write_file", {"path": "a.py", "content": "x = 1"})], [("submit", {"answer": "42"})]])
        self.assertIn(f"{MODEL}write_file{TAG}", self.tok.decode(self.engine.prompts[1]))


if __name__ == "__main__":
    unittest.main()
