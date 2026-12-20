"""The server kind of Mistral 5 Nano (`arch: "nano"` in the run config), on the native engine program `strata-nano`.

What this side owns (plan strata/reviews/NANO-STRATA-PLAN-R4.md, step 10 and rules 13 and 15 of 5.1):

- the run config: `engine_args` checks the engine's arguments (one `--model`, one `--ctx` of at most 262,144, an explicit engine
  program, one request at a time, optional CPU pictures through `nano_vision`);
- the tokenizer and template: `load_assets` reads both from the same GGUF the engine opens and refuses a file that is not Nano's
  (architecture `nemochonk`, pre-tokenizer `tekken-num3`, BOS 1, end token `</s>` 2, padding `<pad>` 11, the reply's control tokens);
- the end of a reply: `</s>` (2) only.  Padding (11) is never a stop: Comet's 11 is `<|im_end|>`, Nano's is `<pad>`;
- sampling: the maker's values (`MODEL_CARD_SAMPLING`: temperature 1.0, top_p 1.0, min_p 0.005) when a request names none; the keys the
  engine takes (`sampling_keys`) and what it refuses (`refuse`);
- the history: `NanoHistory` keeps the token splits the model wrote where the template would encode the same text otherwise, so a
  conversation sent back is token-identical to what the engine committed and its state can be reused;
- structured output: `prepare_format` puts the request's schema into the template's [MODEL_SETTINGS] as the maker's library does
  (owner decision 2026-12-18: "JSON schema = mistral_common"), and keeps the server's validator of the answer;
- the conversation identity: `conversation_key` digests everything that can change the engine's arithmetic, so a committed or saved
  state is reused only by an engine that computes exactly as the one that wrote it.

The engine line protocol (the same pipe as Comet's, engine/src/comet/serve.hpp; the engine side is engine/src/nano/serve.hpp, the test
stand-in terminal/tools/nano_fake_engine.py):

    start   strata-nano --serve --model M.gguf --ctx N --conversation-key HEX [engine options]
    engine  INFO key=value ...              (optional; INFO conversation_key=HEX echoes the key it was given)
            READY <ctx> stop hold           (`stop`: STOP ends a request; `hold`: GEN takes hold=N:ID)
    server  GEN <max_new> [temperature=T] [top_p=P] [min_p=M] [top_k=K] [seed=S] [hold=N:ID] [vision=HEX] <id,id,...>
    engine  PP <read> <total> <ms>          (prompt progress, at least at the first and last tile)
            T <id>                          (one per generated token; the last one may be </s>)
            DONE <generated> <prompt> <prompt_ms> <decode_ms> <finish> <accepted> <offered> <reused>
              finish: eos (</s>), length, hold (N tokens of the hold passed without ID), stop (STOP), nonfinite
              reused: prompt tokens taken from the committed state (prefix reuse or a checkpoint), not read again
            ERR <message>                   (instead of DONE; the engine stays ready)
    server  STOP                            (ends the running request at the next token; DONE ... stop follows)
            QUIT

Reuse and rewind live in the engine (plan item 22, later work): it keeps the committed state of the last conversation, recurrent
checkpoints every 8,192 positions and one near the end of each prompt, and on a new GEN takes the longest committed prefix it can
restore (the nearest checkpoint at or below the shared prefix for the recurrent state; the attention history is cut, not recomputed).
The interface is `strata::nano::serve::Session` in engine/src/nano/serve.hpp; the server's part is to send token-identical prompts
(the history above) and the conversation key.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import stat
import threading
from collections import OrderedDict
from pathlib import Path

from serve import nano_dialect
from serve.comet_kind import AssistantHistory

ARCH = "nano"
MODEL_NAME = "mistral-5-nano"
MAX_CTX = 262144
END_ID, PAD_ID, BOS_ID = 2, 11, 1
#: the maker's recommended sampling (model card of mistralai/NemoChonk-Nano-95B-A7B-Preview): the same for every reasoning level
MODEL_CARD_SAMPLING = {"thinking": {"temperature": 1.0, "top_p": 1.0, "min_p": 0.005},
                       "instruct": {"temperature": 1.0, "top_p": 1.0, "min_p": 0.005}}
#: the control tokens a Nano tokenizer must have as single special tokens: the template's and the reply's structure
CONTROL_TOKENS = ("<s>", "</s>", "<pad>", "[INST]", "[/INST]", "[SYSTEM_PROMPT]", "[/SYSTEM_PROMPT]", "[AVAILABLE_TOOLS]",
                  "[/AVAILABLE_TOOLS]", "[TOOL_RESULTS]", "[/TOOL_RESULTS]", "[TOOL_CALLS]", "[ARGS]", "[THINK]", "[/THINK]",
                  "[MODEL_SETTINGS]", "[/MODEL_SETTINGS]")
#: run-config keys of this kind (registered in app/host/server/run-config-check.mjs): "nano_history": false turns the history off
CONFIG_KEYS = ("nano_history", "nano_vision")
KEY_FLAG = "--conversation-key"
#: Engine options proven not to change a bit of any result (T3/T4 identity checks of the plan, passed on the engine that has them).
#: Only these stay out of the conversation key; every other option is in it.  Empty until such a check has passed.
IDENTITY_NEUTRAL_ARGS: frozenset[str] = frozenset()
#: The lock pair a launcher already holds (nano-model.lock, then gpu.lock), handed to the engine as inherited descriptors: the
#: launcher takes the locks before the server reads the model file's tokenizer, and the engine checks that each descriptor holds
#: its lock.  Process plumbing, not arithmetic: outside the conversation key (the numbers differ from launch to launch).
LOCK_FD_ARGS = ("--model-lock-fd", "--lock-fd")
#: Environment names outside STRATA_NANO_* that the key covers: the cards the engine sees and their order.  The engine's own switches
#: are STRATA_NANO_* names (a Nano switch that changes the arithmetic must be one, or an option); all of them are in the key.
IDENTITY_ENV = ("CUDA_VISIBLE_DEVICES", "CUDA_DEVICE_ORDER")


def is_nano(cfg: dict | None) -> bool:
    return isinstance(cfg, dict) and cfg.get("arch") == ARCH


def _flag_value(args: list[str], flag: str) -> str:
    if args.count(flag) != 1 or args.index(flag) + 1 == len(args) or args[args.index(flag) + 1].startswith("--"):
        raise ValueError(f"Nano args require one {flag} with a value")
    return args[args.index(flag) + 1]


def engine_args(cfg: dict) -> list[str]:
    """The engine's arguments from the run config, checked; `--serve` is added by the server in front of them."""
    raw = cfg.get("args")
    if not isinstance(raw, list) or not all(isinstance(s, str) and s for s in raw):
        raise ValueError("Nano args must be an array of nonempty strings")
    args = [a for a in raw if a != "--serve"]
    _flag_value(args, "--model")
    ctx = _flag_value(args, "--ctx")
    if not ctx.isascii() or not ctx.isdecimal() or not 1 <= int(ctx) <= MAX_CTX:
        raise ValueError(f"Nano --ctx must be an integer from 1 to {MAX_CTX}")
    if "--image-rows" in args:
        raise ValueError("use nano_vision to enable image rows")
    if "--park" in args:
        raise ValueError("use nano_park_dir for a key-bound park file")
    if KEY_FLAG in args:
        raise ValueError(f"{KEY_FLAG} is computed by the server from the engine's settings; leave it out of args")
    exe = cfg.get("exe")
    if not isinstance(exe, str) or not exe or exe.startswith("component:"):
        raise ValueError("Nano needs an explicit path to strata-nano in exe")
    if cfg.get("vision") or cfg.get("split_serve") or cfg.get("replicas") or cfg.get("parallel", 1) != 1:
        raise ValueError("Nano uses one engine with one concurrent request and takes pictures through nano_vision")
    if "nano_vision" in cfg:
        from serve.nano_pictures import settings
        settings(cfg)
    if cfg.get("lazy_load"):
        raise ValueError("Nano starts its engine at once (lazy_load is not supported): the engine's conversation key is checked at start")
    if "nano_history" in cfg and type(cfg["nano_history"]) is not bool:
        raise ValueError("nano_history must be true or false")
    return args


def inherited_fds(args: list[str]) -> tuple[int, ...]:
    """The lock descriptors the engine is to inherit: both of LOCK_FD_ARGS or neither, each an open descriptor of this process."""
    named = [a for a in LOCK_FD_ARGS if a in args]
    if not named:
        return ()
    if len(named) != len(LOCK_FD_ARGS):
        raise ValueError("--model-lock-fd and --lock-fd go together")
    fds = []
    for a in LOCK_FD_ARGS:
        v = _flag_value(args, a)
        if not v.isascii() or not v.isdecimal():
            raise ValueError(f"{a} must be a descriptor number")
        fd = int(v)
        os.fstat(fd)                                     # open in this process, or OSError
        fds.append(fd)
    return tuple(fds)


def _lock_file(name: str) -> str:
    return os.path.join(os.environ.get("XDG_RUNTIME_DIR") or f"/run/user/{os.getuid()}", name)


def native_lock_fds(pair: str | None) -> tuple[int, ...]:
    """A local launcher can retain both reservations until the native child exits."""
    if pair is None:
        return ()
    model, gpu = pair.split(",")
    return held_lock_fds(["--model-lock-fd", model, "--lock-fd", gpu])


def held_lock_fds(args: list[str]) -> tuple[int, ...]:
    """inherited_fds, and each descriptor checked: it is that lock file (nano-model.lock, gpu.lock under XDG_RUNTIME_DIR) and this
    process holds its lock (a fresh open of the file cannot get it, flock on the descriptor itself succeeds at once)."""
    fds = inherited_fds(args)
    for fd, name in zip(fds, ("nano-model.lock", "gpu.lock")):
        held_lock_fds_one(fd, _lock_file(name))
    return fds


#: how long a server with no handed pair waits for it at start
LOCK_WAIT_MINUTES = 120


def _held_inherited(path: str) -> int | None:
    """A descriptor this process inherited that already holds the lock at `path` (a launcher that keeps gpu.lock for the server's
    lifetime and passes its descriptor on, as interactive/strata-pi does today), or None."""
    try:
        names = os.listdir("/proc/self/fd")
    except OSError:
        return None
    try:
        want = os.stat(path)
    except OSError:
        return None
    for name in names:
        fd = int(name)
        try:
            if not os.path.samestat(os.fstat(fd), want):
                continue
            held_lock_fds_one(fd, path)
            return fd
        except (OSError, ValueError):
            continue
    return None


def held_lock_fds_one(fd: int, path: str) -> None:
    """`fd` is `path` and this process holds its lock: a fresh open cannot take it, the descriptor itself can."""
    import fcntl
    if not os.path.samestat(os.fstat(fd), os.stat(path)):
        raise ValueError(f"descriptor {fd} is not {path}")
    probe = os.open(path, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o644)
    try:
        fcntl.flock(probe, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        pass
    else:
        fcntl.flock(probe, fcntl.LOCK_UN)
        raise ValueError(f"descriptor {fd} does not hold {path} (the lock is free)")
    finally:
        os.close(probe)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise ValueError(f"descriptor {fd} does not hold {path} (another process does)") from None


def take_lock_pair(minutes: float, say=print) -> tuple[int, int]:
    """nano-model.lock, then gpu.lock, for a server started with neither: the model lock is waited for in the kernel's queue (bounded
    by an alarm), the GPU lock only tried; when it is busy the model lock is released again and the pair queued for again after 2 s.
    A gpu.lock this process already holds through an inherited descriptor (with no model lock handed) is refused: waiting for the
    model lock under the GPU lock would invert the order. Both descriptors stay open (the server
    keeps the pair for its lifetime and hands it to each engine start). Main thread only (SIGALRM)."""
    import fcntl
    import signal
    import time
    if _held_inherited(_lock_file("nano-model.lock")) is not None:
        raise ValueError("this server holds nano-model.lock through an inherited descriptor that was not handed on (an outer flock?): "
                         "waiting for it would wait on itself. A launcher hands both locks on with " + " and ".join(LOCK_FD_ARGS))
    if _held_inherited(_lock_file("gpu.lock")) is not None:
        raise ValueError("this server holds gpu.lock without nano-model.lock (an inherited descriptor): it never waits for the model "
                         "lock under the GPU lock. A launcher takes nano-model.lock first, then gpu.lock, and hands both on with "
                         + " and ".join(LOCK_FD_ARGS))
    model = os.open(_lock_file("nano-model.lock"), os.O_WRONLY | os.O_APPEND | os.O_CREAT | os.O_CLOEXEC, 0o644)
    gpu = os.open(_lock_file("gpu.lock"), os.O_WRONLY | os.O_APPEND | os.O_CREAT | os.O_CLOEXEC, 0o644)
    until = time.monotonic() + minutes * 60
    def expire(*_):
        raise TimeoutError                               # (a handler that returns would let Python restart the flock, PEP 475)
    previous = signal.signal(signal.SIGALRM, expire)
    say(f"waiting for nano-model.lock and gpu.lock (at most {minutes:g} min)")
    try:
        while True:
            left = until - time.monotonic()
            if left <= 0:
                raise ValueError("the lock pair (nano-model.lock, gpu.lock) was not free in time")
            signal.setitimer(signal.ITIMER_REAL, left)
            try:
                fcntl.flock(model, fcntl.LOCK_EX)
                got = True
            except TimeoutError:
                got = False
            finally:
                signal.setitimer(signal.ITIMER_REAL, 0)
            if got:
                try:
                    fcntl.flock(gpu, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    say("holding nano-model.lock and gpu.lock")
                    return model, gpu
                except BlockingIOError:
                    fcntl.flock(model, fcntl.LOCK_UN)
            time.sleep(2)
    except BaseException:
        os.close(model)
        os.close(gpu)
        raise
    finally:
        signal.signal(signal.SIGALRM, previous)


def model_path(cfg: dict) -> Path:
    args = engine_args(cfg)
    return Path(cfg.get("cwd") or ".") / args[args.index("--model") + 1]


def load_assets(model: Path):
    """The tokenizer and the chat template, read from the GGUF the engine will open (its header only)."""
    from gguf_reader import GGUFFile
    from strata_tokenizer import Tokenizer

    md = GGUFFile(model).metadata
    if md.get("general.architecture") != "nemochonk" or md.get("tokenizer.ggml.pre") != "tekken-num3":
        raise ValueError("Nano needs a nemochonk GGUF with the tekken-num3 tokenizer")
    source = md.get("tokenizer.chat_template")
    if not isinstance(source, str) or "[MODEL_SETTINGS]" not in source:
        raise ValueError("the Nano GGUF does not carry its chat template")
    if md.get("tokenizer.ggml.add_bos_token") is not True:
        raise ValueError("the Nano GGUF must say that BOS is added (the template writes it)")
    tok = Tokenizer.from_gguf_metadata(md)
    ids = tok.special_ids
    if (ids.get("bos"), ids.get("eos"), ids.get("padding")) != (BOS_ID, END_ID, PAD_ID):
        raise ValueError(f"the Nano GGUF must declare BOS {BOS_ID}, end {END_ID} and padding {PAD_ID}")
    controls = set(tok.control_tokens)
    missing = [t for t in CONTROL_TOKENS if t not in controls]
    if missing:
        raise ValueError(f"the Nano GGUF lacks the control token(s) {', '.join(missing)}")
    if tok.special_tokens["</s>"] != END_ID or tok.special_tokens["<pad>"] != PAD_ID or tok.special_tokens["<s>"] != BOS_ID:
        raise ValueError("the Nano GGUF's <s>, </s> and <pad> are not its BOS, end and padding ids")
    return tok, nano_template(source, tok)


def nano_template(source: str, tok):
    from serve.frontend import ChatTemplate
    template = ChatTemplate(source=source, nano=True)
    template.nano_specials = {"bos_token": tok.tokens[BOS_ID], "eos_token": tok.tokens[END_ID]}
    return template


def stop_ids(tok) -> set[int]:
    """The ids that end a Nano reply: </s> alone."""
    end = tok.special_tokens.get("</s>")
    if end != END_ID:
        raise ValueError("not a Nano tokenizer: </s> is not id 2")
    return {END_ID}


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
        raise ValueError("logprobs: Nano does not support token log probabilities")
    for key, neutral in (("frequency_penalty", 0), ("presence_penalty", 0), ("repetition_penalty", 1)):
        value = req.get(key)
        if type(value) in (int, float) and value != neutral:
            raise ValueError(f"{key}: Nano does not support token penalties")


def prepare_format(response_format, messages, with_tools: bool = False):
    """(messages, validator, schema): the request's format as Nano's maker encodes it.  The schema goes into the template's
    [MODEL_SETTINGS] (the caller puts it in the template's `json_schema`), the messages stay as they are (no instruction text is
    added), and the server's validator of the answer is kept.  `json_object` is one JSON object (the OpenAI meaning), as the validator checks."""
    from serve.structured import prepare_format as checked

    _, validator = checked(response_format, [], with_tools=with_tools)     # the same checks and validator as every other model
    if validator is None:
        return messages, None, None
    kind = response_format.get("type")
    schema = nano_dialect.JSON_OBJECT_SCHEMA if kind == "json_object" else response_format["json_schema"]["schema"]
    return messages, validator, schema


class NanoHistory(AssistantHistory):
    """The token splits of the replies the model wrote, kept for the prompts that send them back.

    A reply follows the prompt's last control token ([/INST] after a user turn, [/TOOL_RESULTS] after tool results) and is cut by its
    own control tokens into the parts the template renders back between the same tokens: the reasoning ([THINK] ... [/THINK]), the
    answer (up to [TOOL_CALLS] or </s>), each call's name ([TOOL_CALLS] ... [ARGS]) and arguments (up to the next [TOOL_CALLS] or
    </s>).  A part is kept when its text encodes to other tokens than the model wrote; a prompt that carries the same text after the
    same tokens gets the model's own tokens back (AssistantHistory.restore: the whole preceding prefix must match, then the part, then
    its closing token).  Anything else (an edited answer, a renamed call, reformatted arguments) encodes as usual."""

    def __init__(self, tok, capacity):
        self.tok = tok
        self.capacity = capacity
        # The template preserves whitespace and opens calls with separate
        # control tokens. Each recorded part is plain text, including arguments.
        self.trim = False
        self.markup = False
        self.entries = OrderedDict()
        self.lock = threading.Lock()
        st = tok.special_tokens
        self.controls = frozenset(st.values())
        self.openers = frozenset((st["[/INST]"], st["[/TOOL_RESULTS]"]))
        self.markers = frozenset(st[t] for t in ("[THINK]", "[/THINK]", "[TOOL_CALLS]", "[ARGS]", "</s>"))

    def remember(self, prompt, output):
        # Expanded image rows use -1. Only the engine can compare their vectors.
        if -1 in prompt:
            return
        if not prompt or prompt[-1] not in self.openers:
            return
        start = 0
        for i, t in enumerate(output):
            if t in self.markers:
                if i > start:
                    self._record(prompt + output[:start], output[start:i], t)
                start = i + 1
            elif t in self.controls:          # a control token the template never renders back: the rest cannot match
                return


def history_on(cfg: dict) -> bool:
    return cfg.get("nano_history") is not False


# ------------------------------------------------------------------------------------------------ conversation identity

def _file_identity(path) -> dict:
    p = Path(path)
    st = p.stat()
    return {"name": p.name, "size": st.st_size, "mtime_ns": st.st_mtime_ns}


def _exe_digest(exe) -> str:
    h = hashlib.sha256()
    with open(exe, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def identity(cfg: dict, exe, env: dict) -> dict:
    """What the conversation key digests: the engine program's bytes, the model file (name, size, change time), every engine option
    except those in IDENTITY_NEUTRAL_ARGS (with its value; the model's own path only by the file identity above, so a moved project
    keeps no stale key), every STRATA_NANO_* environment name with its value, and the cards the engine sees."""
    args = engine_args(cfg)
    model = args[args.index("--model") + 1]
    opts, i = [], 0
    while i < len(args):
        a = args[i]
        has_value = i + 1 < len(args) and not args[i + 1].startswith("--")
        value = args[i + 1] if has_value else None
        i += 2 if has_value else 1
        if a in IDENTITY_NEUTRAL_ARGS or a in LOCK_FD_ARGS or a == "--model":
            continue
        opts.append([a, value])
    envs = {k: v for k, v in sorted((env or {}).items()) if k.startswith("STRATA_NANO_") or k in IDENTITY_ENV}
    return {"version": 1, "engine": _exe_digest(exe), "model": _file_identity(Path(cfg.get("cwd") or ".") / model),
            "options": opts, "env": envs}


def conversation_key(cfg: dict, exe, env: dict) -> str:
    raw = json.dumps(identity(cfg, exe, env), sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(raw.encode("ascii")).hexdigest()


def with_conversation_key(args: list[str], cfg: dict, exe, env: dict) -> list[str]:
    key = conversation_key(cfg, exe, env)
    launch = [*args, KEY_FLAG, key]
    if "nano_vision" in cfg:
        launch.append("--image-rows")
    # The caller owns this private, session-scoped directory. It must not be a
    # shared cache across users. A new process still checks every prefix token.
    if cfg.get("nano_park_dir"):
        folder = Path(cfg["nano_park_dir"])
        if not folder.is_absolute():
            raise ValueError("resolve nano_park_dir before starting Nano")
        st = folder.lstat()
        if not stat.S_ISDIR(st.st_mode) or st.st_uid != os.getuid() or st.st_mode & 0o077:
            raise ValueError("Nano parking needs a private directory owned by this user")
        launch.extend(["--park", str(folder.resolve() / (key + ".nck"))])
    return launch


def key_problem(engine) -> str | None:
    """None when the engine reported (INFO conversation_key=...) the key it was started with; else what is wrong.  Run on every fresh
    READY (StrataEngine.ready_check): a restarted engine is checked as the first one was."""
    args = list(getattr(engine, "spawn", (None, []))[1] or [])
    given = args[args.index(KEY_FLAG) + 1] if KEY_FLAG in args[:-1] else None
    if given is None:
        return f"the Nano engine was started without {KEY_FLAG}"
    told = (getattr(engine, "info", None) or {}).get("conversation_key")
    if told is None or str(told).zfill(len(given)) != given:          # (INFO reads an all-digit value as a number)
        return (f"the Nano engine reports conversation key {told}, not the {given} it was started with: its saved conversations "
                "could be reused by other arithmetic, so it is not used")
    if getattr(engine, "nano_vision_enabled", False) is True and (getattr(engine, "info", None) or {}).get("images") != 1:
        return "nano_vision needs a Nano engine that reports images=1"
    return None


def check_engine_key(engine) -> None:
    """The first start: an engine with the wrong key (or none) is ended and the server does not start."""
    problem = key_problem(engine)
    if problem:
        try:
            engine.close()
        except Exception:                                   # noqa: BLE001 - the start is refused either way
            pass
        raise SystemExit(f"[strata] {problem}")
