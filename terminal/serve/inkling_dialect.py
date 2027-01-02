"""Inkling-2-Mini's wire dialect, translated to Strata's OutputParser / JsonOutputParser form.

Inkling-2-Mini renders its assistant output with explicit channel tokens:
    <|message_model|><|content_thinking|> ... <|end_message|>
    <|message_model|><|content_text|> ... <|end_message|>
    <|message_model|>NAME<|content_invoke_tool_json|>{"name":"NAME","args":{...}}<|end_message|>
    <|message_model|>NAME<|content_invoke_tool_text|>...<|end_message|>
    <|content_model_end_sampling|>

`InklingDialect.feed()` streams these tokens into:
    <think>...</think>
    plain text
    <tool_call>\n{"name": "NAME", "arguments": {...}}\n</tool_call>

Using JSON inside `<tool_call>...</tool_call>` (read by InklingOutputParser -> JsonOutputParser) preserves
arbitrary XML special characters (`<`, `>`, `&`, `</parameter>`), nested quotes, booleans/numbers/arrays,
and multiline code losslessly while reusing all downstream OpenAI / Anthropic / Responses / MCP streaming!

Only the tool channels make a call (chunk kind `"call"`).  The answer's text (`"content"`) is never looked at for one, whatever it
quotes.  A call that cannot be read (cut off, broken JSON, or written alone in the text channel) is its own kind, `"unread"`: the
client sees it as text and the server may ask the model to write it again, but it is never run.
"""
from __future__ import annotations

import json
import os
import re

MSG_MODEL = "<|message_model|>"
CONTENT_THINK = "<|content_thinking|>"
CONTENT_TEXT = "<|content_text|>"
CONTENT_TOOL_ERROR = "<|content_tool_error|>"   # a text block the model can open (id 200022): read as text, not shown as a tag
CONTENT_TOOL_JSON = "<|content_invoke_tool_json|>"
CONTENT_TOOL_TEXT = "<|content_invoke_tool_text|>"
CONTENT_XML = "<|content_xml|>"
END_MSG = "<|end_message|>"
END_SAMPLING = "<|content_model_end_sampling|>"
ENDOFTEXT = "<|endoftext|>"

ALL_CHANNEL_TAGS = frozenset((
    MSG_MODEL, CONTENT_THINK, CONTENT_TEXT, CONTENT_TOOL_ERROR, CONTENT_TOOL_JSON, CONTENT_TOOL_TEXT,
    CONTENT_XML, END_MSG, END_SAMPLING, ENDOFTEXT,
))
_HEADER_TAGS = (CONTENT_THINK, CONTENT_TEXT, CONTENT_TOOL_ERROR, CONTENT_TOOL_JSON, CONTENT_TOOL_TEXT, CONTENT_XML, END_MSG, END_SAMPLING, ENDOFTEXT, MSG_MODEL)
_IDLE_TAGS = (MSG_MODEL, CONTENT_THINK, CONTENT_TEXT, CONTENT_TOOL_ERROR, CONTENT_TOOL_JSON, CONTENT_TOOL_TEXT, CONTENT_XML, END_MSG, END_SAMPLING, ENDOFTEXT)
_THINK_TAGS = (END_MSG, CONTENT_TEXT, CONTENT_TOOL_ERROR, END_SAMPLING, ENDOFTEXT)
_TEXT_TAGS = (END_MSG, END_SAMPLING, ENDOFTEXT)
_OPENED_TEXT_TAGS = (*_TEXT_TAGS, MSG_MODEL, CONTENT_THINK, CONTENT_TEXT)
_TOOL_TAGS = (END_MSG, END_SAMPLING, ENDOFTEXT)
_AFTER_END_TAGS = (MSG_MODEL, CONTENT_THINK, CONTENT_TEXT, CONTENT_TOOL_ERROR, CONTENT_TOOL_JSON, CONTENT_TOOL_TEXT, CONTENT_XML, END_MSG, END_SAMPLING, ENDOFTEXT)
_MAX_TAG = max(len(t) for t in _HEADER_TAGS)
_MAX_HEADER_CHARS = 128
_MAX_THINK_ACC = 65536


def _safe_json_call(name: str, arguments) -> str:
    """Serialize a tool call as `<tool_call>\\n{...}\\n</tool_call>` with `</` escaped as `<\\/` so literal `</tool_call>` in args never breaks framing."""
    payload = json.dumps({"name": name, "arguments": arguments}, ensure_ascii=False).replace("</", "<\\/")
    return f"<tool_call>\n{payload}\n</tool_call>"


def _unread_call(name: str, body: str, *, closed: bool) -> str:
    """A call that cannot be run, as the text shown instead: `<tool_call>`, the tool's name, what the model wrote, and the closer only when the model
    closed the call (`dead_markup_tail` then says "unreadable", else "cut_off")."""
    written = "\n".join(part for part in (name.strip(), body.strip()) if part).replace("</", "<\\/")
    return f"<tool_call>\n{written}" + ("\n</tool_call>" if closed else "")


_CALL_OPEN, _CALL_CLOSE = "<tool_call>", "</tool_call>"


def _only_tags(text: str) -> bool:
    """Nothing but channel tags and blank space."""
    for tag in ALL_CHANNEL_TAGS:
        text = text.replace(tag, "")
    return not text.strip()


def _opens_with_call(text: str) -> bool:
    """So far `text` is one `<tool_call>` block and nothing else, or the start of one."""
    text = text.lstrip()
    if not text.startswith(_CALL_OPEN):
        return _CALL_OPEN.startswith(text)
    end = text.find(_CALL_CLOSE)
    return end < 0 or not text[end + len(_CALL_CLOSE):].strip()


def _named_tool(text: str) -> str:
    """The tool a `<tool_call>` block at the start of `text` names, "" for none."""
    m = re.match(r'\s*<tool_call>\s*(?:<function=([^<>\n]+)>|\{[^{}]*?"name"\s*:\s*"([^"\\\n]+)")', text)
    return (m.group(1) or m.group(2)).strip() if m else ""


def _json_call(header_name: str, obj) -> str | None:
    """The call a JSON tool body makes; None when it is no object, or its arguments are none."""
    if not isinstance(obj, dict):
        return None
    name = str(obj.get("name") or header_name).strip()
    if "args" in obj or "arguments" in obj:
        args = obj["args"] if "args" in obj else obj["arguments"]
        if args is None:
            args = {}
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except ValueError:
                return None
    elif "name" in obj or not obj:
        args = {k: v for k, v in obj.items() if k != "name"}
    else:
        return None                     # neither a name nor arguments: running it would drop what the model wrote
    return _safe_json_call(name, args) if name and isinstance(args, dict) else None


def _parse_tool_body(header_name: str, body: str, kind: str, *, closed: bool, cut: bool = False) -> tuple[str, str]:
    """A tool channel's body as a typed chunk: ("call", the call), ("unread", the call as text) when it may not be run, or ("content", text) when it is
    prose, an example or code instead of a call: that is shown and not asked for again.
    `closed`: the model ended the message.  `cut`: the output ended inside it (max tokens, a cancel), so only a body that shows its own end is whole."""
    raw = body.strip()
    fallback_name = header_name.strip()
    unread = ("unread", _unread_call(fallback_name, body, closed=closed))
    if kind == "tool_json":
        try:
            obj = json.loads(raw)               # the whole body or nothing: an object found inside other text may be a quoted one
        except ValueError:
            obj = None
            # A complete, closed call sometimes has an extra closing brace.
            # Never extract a call embedded in prose or repair a cut response.
            if closed and not cut and raw.startswith("{"):
                try:
                    first, end = json.JSONDecoder().raw_decode(raw)
                    if not raw[end:].strip(" \t\r\n}]"):
                        obj = first
                except ValueError:
                    pass
        call = _json_call(fallback_name, obj)
        if call:
            return "call", call
        if raw and raw[0] not in '{["<':
            return "content", raw               # prose in the tool channel (#6620)
        if closed and not raw and fallback_name:
            return "call", _safe_json_call(fallback_name, {})
        return unread
    # tool_text / content_xml: check if it is JSON or XML `<function=...>` / raw text
    if raw.startswith("{"):
        try:
            call = _json_call(fallback_name, json.loads(raw))
        except ValueError:
            call = None
        if call:
            return "call", call
        if re.match(r'\{\s*"name"\s*:', raw):
            return unread                       # a call's JSON that is broken, not free text for the tool
    if cut:
        return unread                           # free text does not show where it ends
    if any(tag in raw for tag in ("<function=", "<tool_call", "<invoke")):
        # one call and nothing else, as above; with text around it, it may be a quoted one
        if not raw.startswith(("<function=", "<function_calls>", "<tool_call", "<invoke")):
            return "content", raw
        if raw.startswith("<function="):
            return ("call", f"<tool_call>\n{raw}\n</tool_call>") if raw.endswith("</function>") else unread
        m_call = re.fullmatch(r'(?:<function_calls>\s*)?<(?:tool_call|invoke)\b[^>]*\bname=["\']([^"\']+)["\'][^>]*>(.*?)</(?:tool_call|invoke)>'
                              r'(?:\s*</function_calls>)?', raw, re.S)
        if not m_call or "<tool_call" in m_call.group(2) or "<invoke" in m_call.group(2):
            return unread
        xname = m_call.group(1).strip()
        xbody = m_call.group(2)
        xargs = {
            pm.group(1).strip(): pm.group(2)
            for pm in re.finditer(r'<(?:param|parameter)\b[^>]*\bname=["\']([^"\']+)["\'][^>]*>(.*?)</(?:param|parameter)>', xbody, re.S)
        }
        if xname:
            return "call", _safe_json_call(xname, xargs)
    if fallback_name:
        return "call", _safe_json_call(fallback_name, {"input": raw} if raw else {})
    return "content", raw


class InklingDialect:
    """Stateful streaming translator: one instance per assistant reply.  `names`: the tools the request declared."""

    def __init__(self, names=(), *, parse_tools: bool = True):
        self.state = "idle"          # idle | header | think | think_end | text | text_end | tool_json | tool_text | text_call
        self.names = frozenset(names if parse_tools else ())
        self._message = ""           # the start of the text message being written (see `text_call` in feed_token)
        self._held = "" if self.names else None         # the start of a text message, kept back (see _emit_text); None once it was sent
        self.text_opened = False     # the server opened this text message, not the model: a model that writes a header or a thinking tag first of all leaves it
        self.thinks_in_text = False  # the text message being written began with a real thinking tag: the model thinks on there.  It stays text
        self.buf = ""
        self.header_acc = ""
        self.tool_acc = ""
        self._think_acc = ""
        self._end_ws = ""
        self._emitted_visible = False
        self.calls = 0
        self._in_think = False
        self.parse_tools = parse_tools

    def _tags_for(self):
        if self.state == "idle":
            return _IDLE_TAGS
        if self.state == "think":
            return _THINK_TAGS
        if self.state == "header":
            return _HEADER_TAGS
        if self.state == "text":
            return _OPENED_TEXT_TAGS if self.text_opened and not self._message.strip() else _TEXT_TAGS
        if self.state in ("think_end", "text_end"):
            return _AFTER_END_TAGS
        return _TOOL_TAGS

    def _split(self, tags):
        best, which = -1, None
        for t in tags:
            i = self.buf.find(t)
            if i >= 0 and (best < 0 or i < best):
                best, which = i, t
        if best >= 0:
            return best, which, -1
        start = max(0, len(self.buf) - _MAX_TAG + 1)
        j = self.buf.find("<|", start)
        while j >= 0:
            tail = self.buf[j:]
            if any(t.startswith(tail) for t in tags):
                return -1, None, j
            j = self.buf.find("<|", j + 1)
        if self.buf.endswith("<") and any(t.startswith("<") for t in tags):
            return -1, None, len(self.buf) - 1
        return -1, None, -1

    def feed_channels(self, text: str = "", final: bool = False, reason: str | None = None) -> list[tuple[str, str]]:
        """Stream raw Inkling-2-Mini output into typed `("reasoning" | "content" | "call" | "unread", text)` chunks.
        Tool invocations are emitted as `"call"`, `<tool_call>\\n{...}\\n</tool_call>` JSON frames, a call that cannot be read as
        `"unread"`.  Only a `"call"` may be parsed as one; the other kinds are text."""
        self.buf += text
        out: list[tuple[str, str]] = []
        while True:
            tags = self._tags_for()
            i, tag, hold = self._split(tags)
            if tag is None:
                end = len(self.buf) if (hold < 0 or final) else hold
                chunk, self.buf = self.buf[:end], self.buf[end:]
                self._emit_typed(chunk, out)
                break
            chunk, self.buf = self.buf[:i], self.buf[i + len(tag):]
            self._emit_typed(chunk, out)
            if tag in self._tags_for():
                self._handle_tag_typed(tag, out)
            else:
                self._emit_typed(tag, out)
        if final:
            self._finish_typed(out, reason=reason)
        return out

    def feed_token(self, piece: str, *, is_special: bool) -> list[tuple[str, str]]:
        """Token-aware streaming entry point (#6675): ordinary BPE tokens (`is_special=False`) are emitted as
        literal text in the current channel and can never trigger structural channel transitions even when they
        spell `<|message_model|>`, `<|content_thinking|>`, or `<|end_message|>`. Real special channel tokens
        (`is_special=True`) drive the state machine directly.

        `text_call`: a REAL tool tag inside a text message that so far is nothing but a declared tool's name.  The model meant a call and wrote it in
        the wrong channel.  It stays text and is never run; it is only marked as unread, so the server can ask for the call again."""
        out: list[tuple[str, str]] = []
        if not piece:
            return out
        if self.buf:
            pending, self.buf = self.buf, ""
            self._emit_typed(pending, out)
        if is_special and piece in ALL_CHANNEL_TAGS:
            # A real model header can open a new message after thinking even
            # when its terminator is missing. A tool tag alone cannot.
            if piece in self._tags_for() or (piece == MSG_MODEL and self.state == "think"):
                self._handle_tag_typed(piece, out)
            elif piece == CONTENT_TOOL_JSON and self.state == "text" and self._message.strip() in self.names:
                self.header_acc, self.tool_acc, self.state = self._message.strip(), "", "text_call"
            else:
                if piece == CONTENT_THINK and self.state == "text" and _only_tags(self._message):       # (after real text the tag is quoted)
                    self.thinks_in_text = True
                self._emit_typed(piece, out)
            return out
        self._emit_typed(piece, out)
        return out

    def feed(self, text: str = "", final: bool = False, reason: str | None = None) -> str:
        """Stream raw Inkling-2-Mini output into `<think>...</think>` + text + `<tool_call>...</tool_call>` string."""
        parts: list[str] = []
        for kind, chunk in self.feed_channels(text, final=final, reason=reason):
            if kind == "reasoning":
                if not self._in_think:
                    parts.append("<think>")
                    self._in_think = True
                parts.append(chunk)
            else:
                if self._in_think:
                    parts.append("</think>")
                    self._in_think = False
                parts.append(chunk)
        if final and self._in_think:
            parts.append("</think>")
            self._in_think = False
        return "".join(parts)

    def _append_think(self, chunk: str) -> None:
        if chunk and len(self._think_acc) < _MAX_THINK_ACC:
            self._think_acc += chunk[:_MAX_THINK_ACC - len(self._think_acc)]

    def _note_message(self, chunk: str) -> None:
        if len(self._message) <= _MAX_HEADER_CHARS:
            self._message += chunk[:_MAX_HEADER_CHARS + 1]

    def _emit(self, kind: str, text: str, out: list[tuple[str, str]]) -> None:
        out.append((kind, text))
        self._emitted_visible = self._emitted_visible or bool(text.strip())

    def _emit_unread(self, text: str, out: list[tuple[str, str]]) -> None:
        self._emit("unread", ("\n" if self._emitted_visible else "") + text, out)

    def _emit_text(self, chunk: str, out: list[tuple[str, str]]) -> None:
        """The answer's text, sent as it is written.  Only a message that starts like a call in the wrong channel is kept back until it ends (_end_text) or
        goes on as something else: a declared tool's name (`text_call` in feed_token; no longer than the name and a line break), or, as the whole reply, a
        `<tool_call>` block.  With other text around it, that is an example."""
        self._note_message(chunk)
        if self._held is not None:
            self._held += chunk
            start = self._held.strip()
            if (any(name.startswith(start) and len(self._held) <= len(name) + 2 for name in self.names)
                    or not self._emitted_visible and _opens_with_call(self._held)):
                return
            chunk, self._held = self._held, None
        self._emit("content", chunk, out)

    def _end_text(self, out: list[tuple[str, str]]) -> None:
        held, self._held = self._held, "" if self.names else None
        if held:
            self._emit("unread" if _named_tool(held) in self.names else "content", held, out)

    def _emit_typed(self, chunk: str, out: list[tuple[str, str]]) -> None:
        if not chunk:
            return
        if self.state == "think":
            # The thinking goes out as it is written (the reasoning channel: reasoning_content, thinking blocks, reasoning items).
            out.append(("reasoning", chunk))
            return
        elif self.state == "think_end":
            # Lookahead after <|end_message|> in thinking (#6675): only another structural tag confirms end-of-thinking;
            # ordinary text means <|end_message|> was quoted inside thinking, so stay in think without leaking!
            if not chunk.strip():
                self._end_ws += chunk
                return
            out.append(("reasoning", END_MSG + self._end_ws + chunk))
            self._end_ws = ""
            self.state = "think"
            return
        elif self.state == "text_end":
            # Lookahead after <|end_message|> in visible text (#6675): ordinary text means <|end_message|> was quoted
            # literally in the answer, so restore it verbatim and continue in text state!
            if not chunk.strip():
                self._end_ws += chunk
                return
            self._emit_text(END_MSG + self._end_ws + chunk, out)
            self._end_ws = ""
            self.state = "text"
            return
        elif self.state == "idle":
            self._emit_text(chunk, out)
            if chunk.strip():
                self.state = "text"
        elif self.state == "text":
            self._emit_text(chunk, out)
        elif self.state == "header":
            self.header_acc += chunk
            # A real Inkling tool-name header is short and single-line; if newlines or >128 chars arrive without a
            # `<|content_*|>` tag, the model omitted `<|content_text|>` and is writing plain text (#6620).
            if "\n" in self.header_acc or len(self.header_acc) > _MAX_HEADER_CHARS:
                self._emit_text(self.header_acc, out)
                self.header_acc = ""
                self.state = "text"
        elif self.state in ("tool_json", "tool_text"):
            self.tool_acc += chunk
        elif self.state == "text_call":
            self.tool_acc += chunk
            if self.tool_acc.lstrip()[:1] not in ("", "{"):
                # no arguments follow: the text is about the tag, and goes on as the text it is
                literal, self.header_acc, self.tool_acc, self.state = CONTENT_TOOL_JSON + self.tool_acc, "", "", "text"
                self._emit_typed(literal, out)

    def _emit_tool_body(self, out: list[tuple[str, str]], *, closed: bool, cut: bool = False) -> None:
        kind, rendered = _parse_tool_body(self.header_acc, self.tool_acc, self.state, closed=closed, cut=cut)
        if kind == "unread":
            self._emit_unread(rendered, out)
        elif rendered:
            self.calls += kind == "call"
            self._emit(kind, rendered, out)

    def _emit_text_call(self, out: list[tuple[str, str]], *, closed: bool) -> None:
        body = self.tool_acc.strip()
        try:
            goes_on = body[json.JSONDecoder().raw_decode(body)[1]:].strip()
        except ValueError:
            goes_on = ""
        if goes_on:                             # whole arguments and then more text: the answer shows what a call looks like
            self._emit_text(CONTENT_TOOL_JSON + self.tool_acc, out)
        else:
            self._held = None                   # the name is in the call's text
            self._emit_unread(_unread_call(self.header_acc, self.tool_acc, closed=closed), out)

    def _close_channel_typed(self, out: list[tuple[str, str]]) -> None:
        if self.state == "text_call":
            self._emit_text_call(out, closed=True)
            self.tool_acc = ""
            self.header_acc = ""
        self._end_text(out)
        self._message = ""
        self.thinks_in_text = False
        if self.state in ("tool_json", "tool_text"):
            self._emit_tool_body(out, closed=True)
            self.tool_acc = ""
            self.header_acc = ""
        elif self.state == "header":
            if self.header_acc:
                self._emit_text(self.header_acc, out)
                self._end_text(out)
            self.header_acc = ""
        elif self.state in ("think", "think_end"):
            self._think_acc = ""
            self._end_ws = ""
        elif self.state == "text_end":
            self._end_ws = ""

    def _handle_tag_typed(self, tag: str, out: list[tuple[str, str]]) -> None:
        self.text_opened = False                # from here on it is the model's own message or channel
        if tag in (END_SAMPLING, ENDOFTEXT):
            self._close_channel_typed(out)
            self.state = "idle"
            return
        if tag == END_MSG:
            if self.state == "think":
                self._end_ws = ""
                self.state = "think_end"
                return
            if self.state == "think_end":
                # Second <|end_message|> after a quoted one inside thinking: keep absorbing the first and hold the second
                out.append(("reasoning", END_MSG + self._end_ws))
                self._end_ws = ""
                return
            if self.state == "text":
                self._end_ws = ""
                self.state = "text_end"
                return
            if self.state == "text_end":
                # Adjacent quoted + real <|end_message|> in visible text (#6675): emit the first, hold the second
                self._emit_text(END_MSG + self._end_ws, out)
                self._end_ws = ""
                return
            self._close_channel_typed(out)
            self.state = "idle"
            return
        if tag == MSG_MODEL:
            self._close_channel_typed(out)
            self.state = "header"
            self.header_acc = ""
            return
        if tag == CONTENT_THINK:
            self._close_channel_typed(out)
            self.header_acc = ""
            self._think_acc = ""
            self.state = "think"
            return
        if tag in (CONTENT_TEXT, CONTENT_TOOL_ERROR):
            if self.state in ("think", "think_end", "text_end"):
                self._close_channel_typed(out)
            self.header_acc = ""
            self._message = ""
            self.state = "text"
            return
        if tag == CONTENT_TOOL_JSON:
            if self.state in ("think", "think_end", "text_end"):
                self._close_channel_typed(out)
            if not self.parse_tools:
                if self.header_acc:
                    out.append(("content", self.header_acc))
                    self.header_acc = ""
                out.append(("content", tag))
                self._emitted_visible = True
                self.state = "text"
                return
            self.state = "tool_json"
            self.tool_acc = ""
            return
        if tag in (CONTENT_TOOL_TEXT, CONTENT_XML):
            if self.state in ("think", "think_end", "text_end"):
                self._close_channel_typed(out)
            if not self.parse_tools:
                if self.header_acc:
                    out.append(("content", self.header_acc))
                    self.header_acc = ""
                out.append(("content", tag))
                self._emitted_visible = True
                self.state = "text"
                return
            self.state = "tool_text"
            self.tool_acc = ""
            return

    def _finish_typed(self, out: list[tuple[str, str]], reason: str | None = None) -> None:
        if self.state == "text_call":
            self._emit_text_call(out, closed=False)
        self._end_text(out)
        if self.state == "header" and self.header_acc:
            self._emit_text(self.header_acc, out)
            self._end_text(out)
        elif self.state in ("tool_json", "tool_text") and (self.tool_acc.strip() or self.header_acc.strip()):
            self._emit_tool_body(out, closed=False, cut=reason not in (None, "stop"))
        self._message = ""
        self.header_acc = ""
        self.tool_acc = ""
        self._think_acc = ""
        self._end_ws = ""
        self.state = "idle"

    @property
    def call_open(self) -> bool:
        """The model is writing a call: its message has not ended."""
        return self.state in ("tool_json", "tool_text", "text_call")

    @property
    def text_held(self) -> bool:
        """The whole answer so far is kept back (see _emit_text): it is not empty."""
        return bool(self._held and self._held.strip() and not self._emitted_visible)

    def next_message(self) -> str:
        """What ends the message the model left open, if it did, and starts its next one with the header alone: the model
        picks the channel itself, a call's or the text's."""
        if self.state == "header" and not self.header_acc:
            return ""                           # the header is there already
        left_open = self.state in ("think", "text", "header")
        return (END_MSG if left_open else "") + MSG_MODEL


# #6734: what the server writes into the model's hidden thinking when its budget (reasoning_budget_tokens) is spent: a short
# sentence and the block's own end.  The model then opens its next turn itself (`<|message_model|>` and the text, or a call).
# The Qwen wrap-up ends in `</think>`, which Inkling does not use.
REASONING_WRAP_UP = "\n\nI have thought about this long enough; time to give my answer.<|end_message|>"


def force_text(force):
    """Translate Qwen-style forced tool call opener into Inkling-2-Mini's native invocation prefix."""
    if not isinstance(force, str):
        return force
    m = re.fullmatch(r"<tool_call>\n(?:<function=([^>\n]+)>\n)?", force)
    if not m:
        return force
    name = m.group(1) or ""
    if name:
        return f'{MSG_MODEL}{name}{CONTENT_TOOL_JSON}{{"name":{json.dumps(name)},"args":'
    return MSG_MODEL


def translate(text: str) -> str:
    return InklingDialect().feed(text, final=True)


# ---- thinking levels: the template's own (chat_template.jinja: "Thinking effort level: <number>") ----
# The model is designed for these levels: 0 = no thinking, then the more the higher.  A request's reasoning_effort / enable_thinking / thinking
# block reaches the template as the word below (None -> the default level).  Like robertkarl/UnbiasedStrata (MIT): none, 0 or enable_thinking
# false is level 0; every other level goes through to the template.
EFFORT_LEVEL = {"none": 0.0, "minimal": 0.1, "low": 0.2, "medium": 0.7, "high": 0.9, "xhigh": 0.99, "max": 0.99}
DEFAULT_EFFORT = os.environ.get("STRATA_INKLING_EFFORT", "low").strip().lower() or "low"
EFFORT = {
    "none": "none", "off": "none", "no_think": "none", "disabled": "none", "false": "none", "0": "none", "0.0": "none",
    "minimal": "minimal", "min": "minimal", "low": "low", "medium": "medium", "med": "medium", "high": "high", "auto": "high", "default": "high",
    "xhigh": "xhigh", "max": "max", "maximum": "max",
}


def normalize_effort(value=None):
    """A client's effort -> the template's word (or a number in (0, 0.99]).  None / "" -> the default level.  ValueError for anything else."""
    if value is None or (isinstance(value, str) and not value.strip()):
        return DEFAULT_EFFORT if DEFAULT_EFFORT in EFFORT_LEVEL else "low"
    if value is False:
        return "none"
    if value is True:
        return normalize_effort(None)
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        if value <= 0:
            return "none"
        if value > 0.99:
            return "max"
        return float(value)
    key = str(value).strip().lower()
    if key in EFFORT:
        return EFFORT[key]
    try:
        return normalize_effort(float(key))
    except ValueError:
        raise ValueError(f"unknown reasoning effort {value!r}: use none, minimal, low, medium, high or max (or a number from 0 to 0.99)") from None


def effort_of(kwargs: dict | None):
    """The level a request's kwargs ask for: (the template's word or number, its number).  enable_thinking false is level 0."""
    kwargs = kwargs or {}
    word = "none" if kwargs.get("enable_thinking") is False else normalize_effort(kwargs.get("reasoning_effort"))
    return word, (EFFORT_LEVEL[word] if isinstance(word, str) else float(word))


def thinking_on(kwargs: dict | None) -> bool:
    return effort_of(kwargs)[1] > 0.0


def template_kwargs(kwargs: dict) -> dict:
    """Kwargs for Inkling-2-Mini's chat_template.jinja: the request's level (the default when it names none) as reasoning_effort."""
    out = dict(kwargs)
    out.pop("thinking_mode", None)
    word, level = effort_of(out)
    out["reasoning_effort"] = word
    out["enable_thinking"] = level > 0.0
    return out


# ---- #7241 (opt-in, the config's "effort_position": "end"): the thinking level at the tail ----
# The template writes `Thinking effort level: X` right after the tool declarations, so a request at another level starts differently and the engine reads
# the whole conversation again.  With the option the HISTORY is rendered at the one constant level (the default) and a request at another level adds the
# same system turn the template writes, at the END, right before the answer.  Needs an Inkling engine that checkpoints in front of that turn
# (--tail-role-token, as the main engine's #458); without it the option is off.  A later line only BLENDS with the header level (the reporter's
# numbers: header 0.9 + tail 0.2 gave 485 thinking tokens between 253 at 0.2 and 712 at 0.9), so this is not the default and not the same answers.
TAIL_ROLE_TEXT = "<|message_system|>"                                # the token that opens the trailing turn: the engine's --tail-role-token
EFFORT_TAIL_TURN = "<|message_system|><|content_text|>Thinking effort level: {}<|end_message|>"     # the template's own line


TAIL_TURN_MAX_TOKENS = 64      # the engine looks for the trailing turn within the last this many tokens (ink_serve.h kTailTurnMaxTokens)
TAIL_TURN_AFTER = 16           # ... and only after the first this many (the head's own level / tool turns are not a tail)


def ckpt_position(ids: list[int], tail_role_token: int = -1) -> int:
    """Where the engine takes the prompt-end checkpoint of `ids` (ink_serve.h prompt_ckpt_position): the last token's place, prompt_len - 1, or - with
    `--tail-role-token T` and a turn that opens with T within the last 64 tokens (after the first 16) - one token in front of that turn, so the
    checkpoint holds the conversation whichever level the next request asks for.  The engine reuses a checkpoint only when its `ids[:position]` start
    the next prompt, so serve's slot choice has to use this same position, not prompt_len - 1 (the prompt of a request at a non-default level ends
    with the level turn; the next request's history does not)."""
    n = len(ids)
    at = n - 1
    if tail_role_token is None or tail_role_token < 0:
        return at
    i = n - 1
    while i > TAIL_TURN_AFTER and n - i <= TAIL_TURN_MAX_TOKENS:
        if ids[i] == tail_role_token:
            return min(at, i - 1)
        i -= 1
    return at


def tail_role_token_of(args) -> int:
    """The id after `--tail-role-token` in an engine's arguments, -1 when there is none."""
    args = list(args or [])
    if "--tail-role-token" in args:
        try:
            return int(args[args.index("--tail-role-token") + 1])
        except (IndexError, ValueError):
            return -1
    return -1


def level_text(level: float) -> str:
    """The level as the template prints it: "0" for none, else the number (0.2, 0.9, 0.99)."""
    return "0" if level == 0.0 else str(float(level))


def effort_tail(kwargs: dict | None) -> tuple[str, str]:
    """(the level word the history is rendered at, the trailing turn) for the effort-at-the-end option.  The history is always rendered at the
    default level (STRATA_INKLING_EFFORT, low unless set); a request at that level has no trailing turn and renders exactly as without the option."""
    base = normalize_effort(None)
    _, base_level = effort_of({"reasoning_effort": base})
    _, level = effort_of(kwargs)
    if level == base_level:
        return base, ""
    return base, EFFORT_TAIL_TURN.format(level_text(level))


def prepare_messages(messages: list[dict], *, has_tools: bool = False, thinking: bool = False) -> list[dict]:
    """Canonicalize assistant tool_call arguments from JSON strings to dicts so Inkling-2-Mini's chat_template.jinja
    never raises `tool call arguments must be a parsed object, not a JSON string`.

    With `has_tools` at level 0 (no `thinking`) the history also gets the empty thinking turn `finish_prompt` forces (see
    `_mark_forced_thinking`); pass the same `has_tools` and `thinking` to `finish_prompt`, which takes the marker out again.
    With thinking on nothing is appended to the prompt, so nothing is replayed either."""
    out = []
    for m in messages:
        if not isinstance(m, dict) or not m.get("tool_calls"):
            out.append(m)
            continue
        new_calls = []
        changed = False
        for tc in m["tool_calls"]:
            if not isinstance(tc, dict) or not isinstance(tc.get("function"), dict):
                new_calls.append(tc)
                continue
            fn = dict(tc["function"])
            args = fn.get("arguments")
            if isinstance(args, str):
                changed = True
                try:
                    parsed = json.loads(args) if args.strip() else {}
                    fn["arguments"] = parsed if isinstance(parsed, dict) else {"value": parsed}
                except ValueError:
                    fn["arguments"] = {"raw": args}
            elif args is None:
                changed = True
                fn["arguments"] = {}
            new_calls.append({**tc, "function": fn})
        out.append({**m, "tool_calls": new_calls} if changed else m)
    return _mark_forced_thinking(out) if (has_tools and not thinking) else out


# A private-use marker, put in an assistant message's `reasoning_content` and removed again by `finish_prompt`.
_EMPTY_THINK_MARK = "\ue000strata-inkling-empty-thinking\ue001"


def _mark_forced_thinking(messages: list[dict]) -> list[dict]:
    """With tools, `finish_prompt` ends every prompt with an empty thinking turn and the model answers after it. When
    that answer comes back in the history, the template leaves the turn out (it renders a thinking turn only for a
    non-empty `reasoning_content`), so the next prompt stops matching the previous one right before the answer and the
    engine reads the whole conversation again on every turn of an agent.  Give each earlier assistant turn that has no
    thinking of its own a marker as its `reasoning_content`: the template then writes the thinking turn where the model
    wrote it, from the structure of the messages, and `finish_prompt` empties the marker.  Left alone: the last message
    (a prefilled reply), a named assistant, an assistant turn with neither text nor tool calls, and everything when
    a message already contains the marker."""
    if not messages or _EMPTY_THINK_MARK in json.dumps(messages, ensure_ascii=False, default=str):
        return messages
    last = len(messages) - 1
    out = []
    for i, m in enumerate(messages):
        if (i != last and isinstance(m, dict) and m.get("role") == "assistant" and not m.get("reasoning_content")
                and not m.get("name") and (m.get("tool_calls") or m.get("content"))):
            m = {**m, "reasoning_content": _EMPTY_THINK_MARK}
        out.append(m)
    return out


def finish_prompt(prompt: str, *, has_tools: bool = False, forced: bool = False, thinking: bool = False) -> str:
    """Append an explicit non-thinking turn opener to a rendered Inkling-2-Mini prompt (#6612, #6620, #6627).

    Inkling-2-Mini's `chat_template.jinja` ends at `<|end_message|>` with no assistant opener, so even with
    `Thinking effort level: 0` the model still generates `<|message_model|><|content_thinking|>...<|end_message|>`
    (burning `max_tokens`, causing empty replies, and breaking multi-turn prefix reuse).
    - Without tools: append `<|message_model|><|content_text|>` so generation starts directly in visible text
      and matches the next turn's rendered assistant prefix verbatim.
    - With tools: append an empty thinking turn `<|message_model|><|content_thinking|><|end_message|>` so the
      model immediately selects either `<|message_model|><|content_text|>` or a tool invocation without wasting
      tokens or looping inside hidden thinking.
    With `thinking` (a level above 0) nothing is appended: the model opens its own thinking turn, then its answer or a call.
    Idempotent if the prompt already carries an opener or when a forced tool-call opener will be appended.
    """
    if _EMPTY_THINK_MARK in prompt:
        prompt = prompt.replace(_EMPTY_THINK_MARK, "")
    if not prompt or forced or thinking:
        return prompt
    empty_think = f"{MSG_MODEL}{CONTENT_THINK}{END_MSG}"
    if prompt.endswith((CONTENT_TEXT, CONTENT_TOOL_JSON, CONTENT_TOOL_TEXT, empty_think)):
        return prompt
    if prompt.endswith(MSG_MODEL):
        return prompt + (f"{CONTENT_THINK}{END_MSG}" if has_tools else CONTENT_TEXT)
    return prompt + (empty_think if has_tools else f"{MSG_MODEL}{CONTENT_TEXT}")
