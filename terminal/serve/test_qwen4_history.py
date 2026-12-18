"""Qwen4's generated-token history ("qwen4_history": true; ENGINE-FIXES 16): the next agent turn's prompt keeps the engine's held prefix.

The vendored template (tests/data/qwen4/chat_template.jinja) writes an earlier assistant turn as '<think>' + reasoning|trim + '</think>' +
content|trim, while the model wrote whitespace around both.  Without the history the next prompt leaves the held prefix (prompt + generated IDs)
right after '<think>'; with it, the longest common prefix (LCP) covers the whole recorded turn.  A toy byte-level tokenizer with Qwen4's
special tokens stands in for the model's: the check is about token positions, not about the vocabulary.  No engine.

    python -m pytest serve/test_qwen4_history.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

TERMINAL = Path(__file__).resolve().parents[1]
for p in (TERMINAL, TERMINAL / "tools"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from serve import frontend, qwen4_kind, server  # noqa: E402
from strata_tokenizer import BYTE_TO_UNICODE, Tokenizer  # noqa: E402

SPECIALS = [("<|im_start|>", 3), ("<|im_end|>", 3), ("<|endoftext|>", 3), ("<think>", 4), ("</think>", 4), ("<tool_call>", 4), ("</tool_call>", 4)]
USER = {"role": "user", "content": "List the files."}


def lcp(a, b):
    n = 0
    for x, y in zip(a, b):
        if x != y:
            break
        n += 1
    return n


@pytest.fixture()
def svc():
    base = list(BYTE_TO_UNICODE.values())
    # one whole word with no merges: the model may emit it, the tokenizer never chooses it (a noncanonical split)
    tok = Tokenizer(base + ["Ġlisting"] + [s for s, _ in SPECIALS], [], [1] * 257 + [t for _, t in SPECIALS], "qwen4")
    template = frontend.ChatTemplate(TERMINAL / "tests" / "data" / "qwen4" / "chat_template.jinja")
    assert template._is_qwen4
    previous = frontend._FAMILY
    frontend.use_family("qwen4")
    s = server.Service(server.MockEngine(tok, "hello"), tok, template)
    s.comet_history = qwen4_kind.assistant_history(tok, 1 << 16)
    yield s
    frontend.use_family(previous)


def generated(tok, reasoning, answer):
    """The IDs the model wrote after the generation prompt's '<think>', its end token included."""
    sp = tok.special_tokens
    return tok.encode(reasoning) + [sp["</think>"]] + tok.encode(answer) + [sp["<|im_end|>"]]


def plain_and_restored(svc, messages, kwargs=None):
    memo, svc.comet_history = svc.comet_history, None
    try:
        plain = svc.encode_prompt(messages, None, dict(kwargs or {}))
    finally:
        svc.comet_history = memo
    return plain, svc.encode_prompt(messages, None, dict(kwargs or {}))


CALL = "\n\n<tool_call>\n<function=bash>\n<parameter=command>\nls\n</parameter>\n</function>\n</tool_call>"
CALLED = {"role": "assistant", "reasoning_content": "I will run ls.", "content": "",
          "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "bash", "arguments": {"command": "ls"}}}]}
RESULT = {"role": "tool", "tool_call_id": "c1", "content": "a.txt"}


def test_an_agent_turn_keeps_the_thinking(svc):
    """The agent loop's case after a thinking-budget wrap-up: the server wrote '\n</think>\n\n', the template trims both.
    Qwen4's engine resumes only from a saved state, so the whole turn must come back, the call included."""
    tok = svc.tok
    start = svc.encode_prompt([USER], None, {})
    assert tok.decode(start).endswith("<|im_start|>assistant\n<think>")
    out = generated(tok, "I will run ls.\n\nI have thought about this long enough; time to give my answer.\n", CALL)
    held = start + out                                    # what the engine holds after the turn
    svc.comet_history.remember(start, out)
    called = {**CALLED, "reasoning_content": "I will run ls.\n\nI have thought about this long enough; time to give my answer."}
    plain, ids = plain_and_restored(svc, [USER, called, RESULT])
    assert lcp(plain, held) < len(held) - 10             # without the history: it leaves inside the turn
    assert lcp(ids, held) == len(held)                    # with it: the whole turn, its <|im_end|> included
    assert ids[len(held):] == plain[len(plain) - (len(ids) - len(held)):]   # what follows is the template's
    assert tok.decode(ids).replace("\n", "") == tok.decode(plain).replace("\n", "")   # only trimmed whitespace differs


def test_a_noncanonical_split_comes_back(svc):
    """The model spelled a word in bytes where the tokenizer takes the whole word: the re-encoded history differs from the held IDs."""
    tok = svc.tok
    spelled = [tok.encode(c)[0] for c in " listing"]
    start = svc.encode_prompt([USER], None, {})
    out = tok.encode("The user wants a") + spelled + tok.encode(".") + [tok.special_tokens["</think>"]] + tok.encode(CALL.strip()) \
        + [tok.special_tokens["<|im_end|>"]]
    assert tok.decode(spelled) == " listing" and tok.encode(" listing") == [256]   # "Ġlisting", after the 256 byte tokens
    held = start + out
    svc.comet_history.remember(start, out)
    called = {**CALLED, "reasoning_content": "The user wants a listing."}
    plain, ids = plain_and_restored(svc, [USER, called, RESULT])
    assert lcp(plain, held) == len(start) + len(tok.encode("The user wants a"))
    assert lcp(ids, held) == len(held)


def test_a_whole_answer_turn_comes_back(svc):
    """The template keeps the thinking of earlier turns (preserve_thinking defaults to true): a finished answer followed by
    a new user turn comes back whole, the thinking and the answer."""
    tok = svc.tok
    start = svc.encode_prompt([USER], None, {})
    out = generated(tok, "\nThe user wants a listing.\n", "\n\nHere they are.")
    held = start + out
    svc.comet_history.remember(start, out)
    nxt = [USER, {"role": "assistant", "reasoning_content": "The user wants a listing.", "content": "Here they are."},
           {"role": "user", "content": "Thanks."}]
    plain, ids = plain_and_restored(svc, nxt)
    assert lcp(plain, held) == len(start)
    assert lcp(ids, held) == len(held)                    # the whole turn, its <|im_end|> included


def test_an_edited_thinking_is_encoded_as_the_template_writes_it(svc):
    tok = svc.tok
    start = svc.encode_prompt([USER], None, {})
    svc.comet_history.remember(start, generated(tok, "\nI will run ls.\n", CALL))
    edited = {**CALLED, "reasoning_content": "I will run ls -l."}
    plain, ids = plain_and_restored(svc, [USER, edited, RESULT])
    assert ids == plain


def test_an_edited_earlier_history_is_encoded_as_the_template_writes_it(svc):
    tok = svc.tok
    start = svc.encode_prompt([USER], None, {})
    svc.comet_history.remember(start, generated(tok, "\nI will run ls.\n", CALL))
    other = {"role": "user", "content": "List the files!"}
    plain, ids = plain_and_restored(svc, [other, CALLED, RESULT])
    assert ids == plain


def test_reasoning_dropped_by_the_template_is_not_replaced(svc):
    """With preserve_thinking false the template writes '<think></think>' for a turn before the last user turn: nothing matches."""
    tok = svc.tok
    kw = {"preserve_thinking": False}
    start = svc.encode_prompt([USER], None, dict(kw))
    svc.comet_history.remember(start, generated(tok, "\nThe user wants a listing.\n", "\n\nHere they are."))
    nxt = [USER, {"role": "assistant", "reasoning_content": "The user wants a listing.", "content": "Here they are."},
           {"role": "user", "content": "Thanks."}]
    plain, ids = plain_and_restored(svc, nxt, kw)
    assert "<think></think>Here they are." in tok.decode(plain)
    assert ids == plain


def test_the_wrap_up_keeps_its_newlines_for_qwen4(svc):
    """The Comet history drops the wrap-up's trailing newlines (its template writes the answer right after </think>); Qwen4's
    trims the answer itself, so its wrap-up stays the model's."""
    assert svc.comet_history.trim is True


def test_off_by_default():
    import inspect
    src = inspect.getsource(server)
    assert 'cfg.get("qwen4_history") is True' in src
