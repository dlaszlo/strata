"""Opt-in native Comet server profile."""
from __future__ import annotations

import hashlib
import math
import threading
from array import array
from collections import OrderedDict
from pathlib import Path


def is_comet(cfg: dict) -> bool:
    return cfg.get("arch") == "comet"


def engine_args(cfg: dict) -> list[str]:
    # Native placement flags are supplied directly in the profile.
    raw = cfg.get("args")
    if not isinstance(raw, list) or not all(isinstance(s, str) and s for s in raw):
        raise ValueError("Comet args must be an array of nonempty strings")
    args = raw.copy()
    for flag in ("--model", "--ctx"):
        if args.count(flag) != 1 or args.index(flag) + 1 == len(args) or args[args.index(flag) + 1].startswith("--"):
            raise ValueError(f"Comet args require one {flag} with a value")
    ctx = args[args.index("--ctx") + 1]
    if not ctx.isascii() or not ctx.isdecimal() or not 1 <= int(ctx) <= 262144:
        raise ValueError("Comet --ctx must be an integer from 1 to 262144")
    exe = cfg.get("exe")
    if not isinstance(exe, str) or not exe or exe.startswith("component:"):
        raise ValueError("Comet needs an explicit path to strata-comet in exe")
    if cfg.get("vision") or cfg.get("split_serve") or cfg.get("replicas") or cfg.get("parallel", 1) != 1:
        raise ValueError("Comet serves text on one engine with one concurrent request")
    # StrataEngine supplies --serve before the rest of the arguments.
    return [arg for arg in args if arg != "--serve"]


def load_assets(model: Path):
    """Read the tokenizer and template from the same GGUF the engine will open."""
    from gguf_reader import GGUFFile
    from strata_tokenizer import Tokenizer
    from serve.frontend import ChatTemplate

    md = GGUFFile(model).metadata
    if md.get("general.architecture") != "nemotron_h_moe" or md.get("tokenizer.ggml.pre") != "pixtral":
        raise ValueError("Comet needs a nemotron_h_moe GGUF with the pixtral tokenizer")
    source = md.get("tokenizer.chat_template")
    if not isinstance(source, str) or not source.strip():
        raise ValueError("the Comet GGUF does not carry its chat template")
    tok = Tokenizer.from_gguf_metadata(md)
    if tok.special_ids.get("eos") != 11 or tok.special_tokens.get("<|im_end|>") != 11 or tok.special_tokens.get("</s>") != 2:
        raise ValueError("the Comet GGUF must declare end tokens </s> (2) and <|im_end|> (11)")
    return tok, ChatTemplate(source=source, comet=True)


def sampling_keys(sampling: dict) -> str:
    keys = []
    for key in ("temperature", "top_p", "min_p", "top_k", "seed"):
        value = sampling.get(key)
        if type(value) is int or (key not in ("top_k", "seed") and type(value) is float and math.isfinite(value)):
            keys.append(f" {key}={value}")
    return "".join(keys)


class AssistantHistory:
    """Keep noncanonical assistant token splits for one service (Comet; Qwen4 with trim=True).

    The API can resend the same bytes with different token boundaries. Match
    the entire preceding token history, then the whole segment and its closing
    marker. No substring searches or replacement of template control tokens.

    trim=True is for a template that writes each segment trimmed (Qwen4:
    '<think>' + reasoning|trim + '</think>' + content|trim): the segment the
    next request carries is the encoding of the generated text without its
    leading and trailing whitespace, and it is replaced by the generated IDs,
    whitespace included, so the engine's held prefix matches again.  An engine
    with recurrent layers (Qwen4) resumes only from a saved state, so the whole
    turn has to match, the calls included: hence `markup`.
    """

    def __init__(self, tok, capacity, *, thinking="<|im_start|>assistant\n<think>\n",
                 direct="<|im_start|>assistant\n<think></think>", trim=False, markup=()):
        self.tok = tok
        self.capacity = capacity
        self.trim = trim
        self.entries = OrderedDict()
        self.lock = threading.Lock()
        # markup: special tokens the template writes inside a segment from the message's own fields (Qwen4's
        # <tool_call> / </tool_call> around the calls after the answer).  A segment may hold them; the recorded
        # encoding then has to match the template's rendering of the calls token for token.
        self.controls = frozenset(tok.special_tokens.values()) - frozenset(tok.special_tokens[m] for m in markup)
        self.markup = bool(markup)
        self.end = tok.special_tokens["</think>"]
        self.eos = tok.special_tokens["<|im_end|>"]
        self.thinking = tok.encode(thinking, parse_special=True)
        self.direct = tok.encode(direct, parse_special=True)

    def clear(self):
        with self.lock:
            self.entries.clear()

    @staticmethod
    def _key(prefix):
        return len(prefix), hashlib.sha256(array("I", prefix)).digest()

    def _record(self, prefix, segment, marker):
        if not segment or not self.controls.isdisjoint(segment):
            return
        try:
            text = self.tok.decode(segment, errors="strict")
            if self.trim:
                text = text.strip()   # what the template writes (jinja's trim is str.strip)
            # with markup the text is encoded as the template's is (special tokens parsed); a special token
            # other than the markup in the result means the segment is not recorded (the check below)
            canonical = self.tok.encode(text, parse_special=True) if self.markup else self.tok.encode(text)
            if self.tok.decode(canonical, errors="strict") != text or not self.controls.isdisjoint(canonical):
                return
        except (UnicodeError, KeyError):
            return
        key = self._key(prefix)
        with self.lock:
            self.entries.pop(key, None)
            if segment == canonical:
                return
            # At most one context of packed IDs on each side, and at most
            # 32 splits to inspect. Eviction just restores normal encoding.
            self.entries[key] = (array("I", canonical), array("I", segment), marker)
            while len(self.entries) > 32 or sum(len(a) + len(b) for a, b, _ in self.entries.values()) > 2 * self.capacity:
                self.entries.popitem(last=False)

    def remember(self, prompt, output):
        if prompt[-len(self.thinking):] == self.thinking and self.end in output:
            cut = output.index(self.end)
            self._record(prompt, output[:cut], self.end)
            prompt = prompt + output[:cut+1]
            output = output[cut+1:]
        elif prompt[-len(self.direct):] != self.direct:
            return
        if output and output[-1] == self.eos:
            self._record(prompt, output[:-1], self.eos)

    def restore(self, ids):
        with self.lock:
            spans = sorted(self.entries.items())
        result = ids
        for (start, digest), (canonical, original, marker) in spans:
            end = start + len(canonical)
            if end >= len(result) or result[end] != marker:
                continue
            if self._key(result[:start])[1] != digest or array("I", result[start:end]) != canonical:
                continue
            updated = result[:start] + original.tolist() + result[end:]
            if len(updated) >= self.capacity:
                return ids
            result = updated
        return result


def refuse(req: dict) -> None:
    from serve.server_parts.core import top_logprobs

    if top_logprobs(req) is not None:
        raise ValueError("logprobs: Comet does not support token log probabilities")
    for key, neutral in (("frequency_penalty", 0), ("presence_penalty", 0), ("repetition_penalty", 1)):
        value = req.get(key)
        if type(value) in (int, float) and value != neutral:
            raise ValueError(f"{key}: Comet does not support token penalties")
