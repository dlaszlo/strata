"""Mistral 5 Nano's text spelling: the reasoning levels its template takes, and its output read into the form serve's parser reads.

Nano's chat template (the GGUF's `tokenizer.chat_template`, the same text as the reference's `models/templates/mistralai-NemoChonk.jinja`)
writes the request's settings once, before the first user turn, as `[MODEL_SETTINGS]{"reasoning_effort": "high"}[/MODEL_SETTINGS]`, with
a `json_schema` first when the request asks for one.  Its reasoning levels are `low`, `high` and `max` (default `high`); any other value is a
template error.  There is no generation prompt: the prompt ends with `[/INST]` (or `[/TOOL_RESULTS]`), and the model writes its reply

    [THINK]reasoning[/THINK]answer[TOOL_CALLS]NAME[ARGS]{json}[TOOL_CALLS]NAME2[ARGS]{json}</s>

where each part may be missing.  `[THINK]`, `[/THINK]`, `[TOOL_CALLS]` and `[ARGS]` are single control tokens; the reply ends at `</s>`
(id 2).  The template renders the history back the same way: a message's `reasoning_content` as `[THINK]...[/THINK]`, then its content,
then its calls, then `</s>`.

`NanoDialect` cuts the reply into ("reasoning" | "text" | "call", text) pieces as it streams: the reasoning goes out as reasoning events,
the answer as content events as it is (it never reaches a call reader, so prose that spells `<tool_call>{...}</tool_call>` or a fenced
JSON call stays prose: only the model's [TOOL_CALLS] token starts a call), and each call goes to serve's JSON parser as
`<tool_call>\\n{"name": NAME, "arguments": ARGS}\\n</tool_call>` (the arguments as the model wrote them, so a long file write still
streams).  A call is closed only by the next [TOOL_CALLS], a [THINK], or a natural end of the reply: one cut by the token limit (or
written without [ARGS]) is never completed here, so the JSON parser reports it as the unfinished call it is.  Fed token by token
(`feed_token`), only real control tokens are structure: a reply that writes the letters "[THINK]" as ordinary tokens keeps them as text.

The reasoning level: a client may name any of the server's words; `EFFORT` puts each on one of Nano's three.  Nano has no "off": the
template refuses it and the model decides itself whether it writes a [THINK] block.  `none`/`off`/`minimal` therefore mean the lowest
level, `low` (open question for the owner, logged with the step-10 work).
"""
from __future__ import annotations

import json

THINK, THINK_END, CALLS, ARGS = "[THINK]", "[/THINK]", "[TOOL_CALLS]", "[ARGS]"
TAGS = (THINK, THINK_END, CALLS, ARGS)
#: the control tokens the reply's structure is made of (the server feeds these to `feed_token` as structure)
SPECIAL_TAGS = frozenset(TAGS)
LEVELS = ("low", "high", "max")
DEFAULT_LEVEL = "high"                                     # the template's own default
EFFORT = {"none": "low", "off": "low", "false": "low", "disabled": "low", "minimal": "low", "no_think": "low",
          "low": "low", "medium": "high", "high": "high", "xhigh": "max", "max": "max", "maximum": "max"}
#: what closes the reasoning when its budget is spent: the same sentence the other families get, Nano's close token, and no newline after it
#: (the template writes the answer right after [/THINK])
WRAP_UP = "\n\nI have thought about this long enough; time to give my answer.\n" + THINK_END
#: the schema of a json_object request: the OpenAI meaning (one JSON object), the same as serve's validator (structured.py).  (The maker's
#: library writes `{"anyOf": [{"type": "object"}, {"type": "array"}]}` for it; an array answer would then fail the validator.)
JSON_OBJECT_SCHEMA = {"type": "object"}


def normalize_effort(value) -> str:
    """A client's or a config's level -> one of LEVELS.  ValueError names the words this model takes."""
    if value is False:
        return "low"
    key = str(value).strip().lower()
    if key not in EFFORT:
        raise ValueError(f"unknown reasoning effort {value!r}: use low, high or max (none, off and minimal mean low; medium means high)")
    return EFFORT[key]


def effort_kwargs(value) -> dict:
    if value is None or value == "":
        return {}
    return {"reasoning_effort": normalize_effort(value)}


def template_kwargs(kwargs: dict, specials: dict) -> dict:
    """The keyword arguments Nano's template reads: its level, the request's schema, and the BOS/EOS strings (the template writes BOS
    itself, so this is the only BOS of a prompt).  `enable_thinking: false` (the generic "thinking off") is Nano's lowest level."""
    kw = dict(kwargs or {})
    level = kw.pop("reasoning_effort", None)
    if kw.pop("enable_thinking", None) is False and level in (None, ""):
        level = "low"
    out = {k: v for k, v in kw.items() if k in ("json_schema", "add_generation_prompt")}
    out["reasoning_effort"] = normalize_effort(level) if level not in (None, "") else DEFAULT_LEVEL
    out["bos_token"], out["eos_token"] = specials["bos_token"], specials["eos_token"]
    return out


def template_tools(tools):
    """The server keeps a request's tools as their function objects; Nano's template reads `tool.function` (the OpenAI form), so each
    goes back into that wrapper."""
    if not tools:
        return tools
    return [t if isinstance(t, dict) and isinstance(t.get("function"), dict) else {"type": "function", "function": t} for t in tools]


def force_text(force):
    """forced_call's opening of the call a reply must make (the Qwen spelling) in Nano's: `<tool_call>\\n<function=NAME>\\n` ->
    `[TOOL_CALLS]NAME[ARGS]`, `<tool_call>\\n` (any call) -> `[TOOL_CALLS]`.  Written into the prompt and read back through the parser."""
    if not isinstance(force, str):
        return force
    import re
    m = re.fullmatch(r"<tool_call>\n(?:<function=([^>\n]+)>\n)?", force)
    if not m:
        return force
    return CALLS + (m.group(1) + ARGS if m.group(1) else "")


class NanoDialect:
    """Stateful: one per reply.  States: text (the answer), think (inside [THINK]), name (after [TOOL_CALLS]), args (after [ARGS])."""

    def __init__(self):
        self.state = "text"
        self.buf = ""                # text form only: a possible tag still arriving
        self.name = ""
        self.open_call = False       # a translated call is open (its closing is written at the next call or the end)
        self.calls = 0

    # ------------------------------------------------------------------ pieces
    def _emit(self, chunk: str, out: list) -> None:
        if not chunk:
            return
        if self.state == "think":
            out.append(("reasoning", chunk))
        elif self.state == "name":
            self.name += chunk
        elif self.state == "args":
            out.append(("call", chunk))
        else:
            out.append(("text", chunk))

    def _close_call(self, out: list, whole: bool = True) -> None:
        """The open call ends.  `whole`: the model ended it (the next [TOOL_CALLS], a [THINK], a natural end); False (cut by the token
        limit): it stays open.  A call with no [ARGS] gets no invented arguments: its opening goes out with nothing after it, so the JSON
        parser sees a call that does not parse (closed) or that never ended (cut)."""
        if self.state == "name":
            self._open(out)
        if self.open_call and whole:
            out.append(("call", "}\n</tool_call>"))
            self.open_call = False

    def _open(self, out: list) -> None:
        self.calls += 1
        self.open_call = True
        out.append(("call", '<tool_call>\n{"name": ' + json.dumps(self.name.strip(), ensure_ascii=False) + ', "arguments": '))
        self.name = ""

    def _tag(self, tag: str, out: list) -> None:
        s = self.state
        if tag == THINK and s in ("text", "think"):
            self.state = "think"
        elif tag == THINK_END and s == "think":
            self.state = "text"
        elif tag == CALLS:
            self._close_call(out)
            self.state, self.name = "name", ""
        elif tag == ARGS and s == "name":
            self._open(out)
            self.state = "args"
        elif tag == THINK and s == "args":
            self._close_call(out)
            self.state = "think"
        else:                          # a tag where it means nothing (a stray [/THINK] in the answer): dropped, as the parser drops a stray </think>
            pass

    # ------------------------------------------------------------------ text form
    def _split(self):
        best, which = -1, None
        for t in TAGS:
            i = self.buf.find(t)
            if i >= 0 and (best < 0 or i < best):
                best, which = i, t
        if best >= 0:
            return best, which, -1
        j = self.buf.find("[", max(0, len(self.buf) - max(len(t) for t in TAGS) + 1))
        while j >= 0:
            if any(t.startswith(self.buf[j:]) for t in TAGS):
                return -1, None, j
            j = self.buf.find("[", j + 1)
        return -1, None, -1

    def feed(self, text: str = "", final: bool = False, whole: bool = True) -> list[tuple[str, str]]:
        """Text in (tags may be split across calls), typed pieces out.  `final`: the reply ended (`whole`: naturally, not cut)."""
        self.buf += text
        out: list[tuple[str, str]] = []
        while True:
            i, tag, hold = self._split()
            if tag is None:
                end = len(self.buf) if (hold < 0 or final) else hold
                chunk, self.buf = self.buf[:end], self.buf[end:]
                self._emit(chunk, out)
                break
            chunk, self.buf = self.buf[:i], self.buf[i + len(tag):]
            self._emit(chunk, out)
            self._tag(tag, out)
        if final:
            self._close_call(out, whole)
            self.state = "text"
        return out

    # ------------------------------------------------------------------ token form
    def feed_token(self, piece: str, *, is_special: bool) -> list[tuple[str, str]]:
        """One token's text.  Only a control token (`is_special`) is structure; ordinary tokens are text even when they spell a tag."""
        out: list[tuple[str, str]] = []
        if self.buf:                   # (text fed before through feed(): what it held is text now)
            pending, self.buf = self.buf, ""
            self._emit(pending, out)
        if is_special and piece in SPECIAL_TAGS:
            self._tag(piece, out)
        else:
            self._emit(piece, out)
        return out


def _parser_base():
    from serve.frontend import JsonOutputParser
    return JsonOutputParser


class NanoOutputParser(_parser_base()):
    """serve's parser for Nano: the dialect above in front of the JSON parser.  The JSON parser starts in its answer state
    (`thinking=False`), because Nano's prompt never opens the reasoning: the model's own [THINK] does, and its reasoning goes out as
    reasoning events directly; so does the answer text, as content.  The JSON parser reads only the calls the dialect opened from real
    [TOOL_CALLS] tokens.  The server's reasoning budget reads `reasoning_now`; its wrap-up writes `wrap_up`; a forced call is opened only
    outside the reasoning (`reasoning_now` false)."""

    special_tags = SPECIAL_TAGS

    def __init__(self, thinking: bool = True, tools: list[dict] | None = None, stream_tools: bool = False,
                 recover: bool = False, declared_only: bool = False, deferred: bool = False):
        super().__init__(thinking=False, tools=tools, stream_tools=stream_tools, recover=True,
                         declared_only=declared_only, deferred=deferred)
        self._dialect = NanoDialect()
        self.wrap_up = WRAP_UP

    @property
    def reasoning_now(self) -> bool:
        return self._dialect.state == "think"

    @property
    def clean(self) -> bool:
        return super().clean and not self._dialect.buf and self._dialect.state in ("text", "think")

    def _dispatch(self, pieces) -> list:
        from serve.frontend import Event
        out = []
        for kind, chunk in pieces:
            if not chunk:
                continue
            if kind == "reasoning":
                out.append(Event("reasoning", chunk))
            elif kind == "text":
                out.append(Event("content", chunk))
            else:
                out.extend(super().feed(chunk))
        return out

    def feed(self, delta: str) -> list:
        return self._dispatch(self._dialect.feed(delta))

    def feed_token(self, piece: str, *, is_special: bool) -> list:
        return self._dispatch(self._dialect.feed_token(piece, is_special=is_special))

    def finish(self, reason: str | None = None) -> list:
        whole = reason in (None, "stop", "eos")
        return self._dispatch(self._dialect.feed("", final=True, whole=whole)) + super().finish(reason)


def mark_settings(kwargs: dict, tags: dict) -> tuple[dict, bool]:
    """The request's `json_schema` with every control token's text in it (keys and values alike: a property named "[THINK]", a description
    that quotes "[/MODEL_SETTINGS]") swapped for serve's literal marks, so the rendered [MODEL_SETTINGS] JSON encodes as ordinary text between
    the two delimiters, as the maker's library encodes it (mistral_common 1.13.1: the settings JSON through the plain encoder, the two
    delimiter tokens added apart).  -> (kwargs, whether anything was marked); the caller turns the marks back into plain-text spans."""
    schema = (kwargs or {}).get("json_schema")
    if schema is None:
        return kwargs, False
    from serve.frontend import _mark

    def deep(v):
        if isinstance(v, str):
            return _mark(v, tags)
        if isinstance(v, dict):
            return {_mark(k, tags) if isinstance(k, str) else k: deep(x) for k, x in v.items()}
        if isinstance(v, list):
            return [deep(x) for x in v]
        return v

    marked = deep(schema)
    if marked == schema:
        return kwargs, False
    return {**kwargs, "json_schema": marked}, True
