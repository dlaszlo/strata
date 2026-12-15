"""Opt-in native Comet server profile."""
from __future__ import annotations

import math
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


def refuse(req: dict) -> None:
    from serve.server_parts.core import top_logprobs

    if top_logprobs(req) is not None:
        raise ValueError("logprobs: Comet does not support token log probabilities")
    for key, neutral in (("frequency_penalty", 0), ("presence_penalty", 0), ("repetition_penalty", 1)):
        value = req.get(key)
        if type(value) in (int, float) and value != neutral:
            raise ValueError(f"{key}: Comet does not support token penalties")
