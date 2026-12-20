"""A stand-in for `strata-nano --serve`: the Nano engine line protocol (serve/nano_kind.py, engine/src/nano/serve.hpp) with canned replies.

For tests of serve against the Nano protocol before the engine exists.  It checks the request lines the way the engine must (a bad key, a
prompt that does not fit, a hold the engine did not offer: ERR), records every GEN line in --record FILE, and replays the token ids of
--script FILE (a JSON list of ids, or a list of such lists, one per request in turn, the last one repeating).  It also keeps the committed
token history the way the engine will (the prompt and every generated token but the last, which is the next request's first input) and
reports in DONE's `reused` field how much of a new prompt the engine could take from it: the whole shared prefix when the new prompt
extends the committed tokens, else the nearest recurrent checkpoint really taken on the committed branch at or below the shared prefix:
the multiples of --checkpoint-every (default 8192) that reading or generation passed, and a prompt's end and the position before it for
the last two prompts; 0 is the empty state.  The rule is engine/src/nano/serve.hpp's Committed (the tests run the same cases on both).
A test reads that number to see whether the server sent the model's own tokens back.  A STOP is for the latest GEN read before it, and
is ignored when no request is unanswered.

    nano_fake_engine.py --serve --model M.gguf --ctx 8192 --conversation-key HEX --script ids.json --record gens.txt [--delay S]

Environment (tests): NANO_FAKE_CAPS="stop hold" (what READY offers; default both), NANO_FAKE_KEY (the key INFO reports; default the one
given), NANO_FAKE_KEY_FILE (when the file exists, the key a start reports is its text, read at each start; "none": no key),
NANO_FAKE_EOS (the end id, default 2), NANO_FAKE_THINK (the id that opens the reasoning, default 34).
"""
from __future__ import annotations

import json
import math
import os
import stat
import sys
import threading
import time

VALUE_FLAGS = {"--model", "--ctx", "--conversation-key", "--script", "--record", "--delay", "--checkpoint-every"}


def say(line: str) -> None:
    sys.stdout.write(line + "\n")
    sys.stdout.flush()


def parse_args(argv):
    opts, extra, i = {}, [], 0
    while i < len(argv):
        a = argv[i]
        if a in ("--serve", "--image-rows"):
            opts[a] = True
            i += 1
            continue
        if not a.startswith("--"):
            say(f"ERR unexpected argument {a}")
            sys.exit(2)
        if a in VALUE_FLAGS:
            if i + 1 >= len(argv):
                say(f"ERR {a} needs a value")
                sys.exit(2)
            if a in opts:
                say(f"ERR {a} given twice")
                sys.exit(2)
            opts[a] = argv[i + 1]
            i += 2
            continue
        # an engine option this stand-in does not model: kept, with its value when one follows
        has_value = i + 1 < len(argv) and not argv[i + 1].startswith("--")
        extra.append((a, argv[i + 1] if has_value else None))
        i += 2 if has_value else 1
    return opts, extra


def parse_gen(line: str, ctx: int, can_hold: bool, images=False):
    """-> (limit, sampling dict, hold (after, end) or None, prompt ids); ValueError with the engine's message."""
    parts = line.split()
    if len(parts) < 3:
        raise ValueError("GEN needs a token limit and a prompt")
    limit = int(parts[1])
    if limit < 0:
        raise ValueError("token limit must be nonnegative")
    sampling, hold = {}, None
    path = None
    for word in parts[2:-1]:
        key, eq, value = word.partition("=")
        if not eq:
            raise ValueError("unexpected argument after prompt")
        if key == "vision":
            if not images or path is not None:
                raise ValueError("invalid vision argument")
            path = os.fsdecode(bytes.fromhex(value))
        elif key == "hold":
            if not can_hold or hold is not None:
                raise ValueError("invalid hold")
            after, _, end = value.partition(":")
            hold = (int(after), int(end))
            if hold[0] <= 0 or hold[1] < 0:
                raise ValueError("invalid hold")
        elif key in ("temperature", "top_p", "min_p"):
            x = float(value)
            if not math.isfinite(x) or (key == "top_p" and not 0 < x <= 1) or (key == "min_p" and not 0 <= x <= 1):
                raise ValueError(f"invalid {key}")
            sampling[key] = x
        elif key in ("top_k", "seed"):
            sampling[key] = int(value)
        else:
            raise ValueError(f"unsupported sampling option {key}")
    prompt = [int(x) for x in parts[-1].split(",")]
    if not prompt or any(t < 0 and not (t == -1 and path) for t in prompt):
        raise ValueError("GEN needs a nonempty prompt")
    if len(prompt) > ctx:
        raise ValueError("prompt exceeds context capacity")
    if limit > ctx - len(prompt):
        raise ValueError("prompt and token limit exceed context capacity")
    if path:
        count = prompt.count(-1)
        if not 1 <= count <= 8192:
            raise ValueError("bad Nano image count")
        try:
            with os.fdopen(os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK), "rb") as f:
                info = os.fstat(f.fileno())
                if (not stat.S_ISREG(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o077
                        or info.st_nlink != 1 or info.st_size != count * 3072 * 4):
                    raise ValueError("invalid Nano image file")
                # Compare the actual row bytes for reuse, including on a second GEN after a hold.
                prompt = [f.read(3072 * 4) if t == -1 else t for t in prompt]
        except OSError as e:
            raise ValueError("missing Nano image file") from e
    return limit, sampling, hold, prompt


PROMPT_MARKS_KEPT = 4


class Committed:
    """The token history the engine's state stands for, and the recurrent checkpoints really taken on it (serve.hpp Committed)."""

    def __init__(self, every: int):
        self.every = every
        self.tokens: list[int] = []
        self.marks: set[int] = set()
        self.extra: list[int] = []          # prompt marks, oldest first

    def plan(self, prompt: list[int]) -> tuple[int, bool]:
        n = 0
        for a, b in zip(self.tokens, prompt):
            if a != b:
                break
            n += 1
        n = min(n, len(prompt) - 1)          # the last prompt token is always read: it gives the first logits
        if n == len(self.tokens):            # the new prompt extends the committed state: everything is kept
            return n, False
        return max([m for m in self.marks if m <= n] + [0]), True

    def mark(self, position: int) -> None:
        if position == 0 or position in self.marks:
            return
        self.marks.add(position)
        if position % self.every:
            self.extra.append(position)
            while len(self.extra) > PROMPT_MARKS_KEPT:
                self.marks.discard(self.extra.pop(0))

    def run(self, prompt: list[int], made: list[int]) -> int:
        """One request that ended well: the plan applied, the checkpoints of reading and generation taken; returns `reused`."""
        keep, rewind = self.plan(prompt)
        if rewind:
            self.tokens = self.tokens[:keep]
            self.marks = {m for m in self.marks if m <= keep}
            self.extra = [m for m in self.extra if m <= keep]
        for p in range(keep + 1, len(prompt) + 1):
            if p % self.every == 0 or p + 1 == len(prompt) or p == len(prompt):
                self.mark(p)
        self.tokens = prompt + made[:-1]
        for p in range(len(prompt) + 1, len(self.tokens) + 1):
            if p % self.every == 0:
                self.mark(p)
        return keep


def main(argv=None) -> int:
    opts, extra = parse_args(list(sys.argv[1:] if argv is None else argv))
    if "--serve" not in opts:
        say("ERR this stand-in only serves")
        return 2
    for need in ("--model", "--ctx", "--conversation-key"):
        if need not in opts:
            say(f"ERR {need} is required")
            return 2
    ctx = int(opts["--ctx"])
    key = opts["--conversation-key"]
    caps = (os.environ.get("NANO_FAKE_CAPS") if "NANO_FAKE_CAPS" in os.environ else "stop hold").split()
    can_stop, can_hold = "stop" in caps, "hold" in caps
    eos = int(os.environ.get("NANO_FAKE_EOS") or 2)
    think = int(os.environ.get("NANO_FAKE_THINK") or 34)
    delay = float(opts.get("--delay", 0))
    scripts = []
    if "--script" in opts:
        data = json.loads(open(opts["--script"], encoding="utf-8").read())
        scripts = data if data and isinstance(data[0], list) else [data]
    record = open(opts["--record"], "a", encoding="utf-8") if "--record" in opts else None
    committed = Committed(int(opts.get("--checkpoint-every", 8192)))
    told = os.environ.get("NANO_FAKE_KEY") or key
    key_file = os.environ.get("NANO_FAKE_KEY_FILE")
    if key_file and os.path.exists(key_file):        # read at each start: a test changes what a restarted process says
        told = open(key_file, encoding="utf-8").read().strip()
    images = "--image-rows" in opts and os.environ.get("NANO_FAKE_IMAGES", "1") == "1"
    say(f"INFO engine=nano-fake ctx={ctx}" + (f" conversation_key={told}" if told != "none" else "") +
        f" options={len(extra)} images={int(images)}")
    say(f"READY {ctx}" + (" stop" if can_stop else "") + (" hold" if can_hold else ""))
    lines: list[str] = []
    cv = threading.Condition()
    eof = []
    count = {"read": 0, "done": 0, "stop_for": 0}      # GEN lines read / answered, and the GEN a STOP was sent for

    def reader():
        for line in sys.stdin:
            with cv:
                if line.startswith("STOP"):
                    if can_stop and count["read"] > count["done"]:
                        count["stop_for"] = count["read"]
                    continue
                if line.startswith("GEN"):
                    count["read"] += 1
                lines.append(line)
                cv.notify()
        with cv:
            eof.append(True)
            cv.notify()

    threading.Thread(target=reader, daemon=True).start()
    n_req = index = 0
    while True:
        with cv:
            while not lines and not eof:
                cv.wait()
            if not lines:
                return 0
            line = lines.pop(0)
        if line.startswith("QUIT"):
            return 0
        if not line.strip():
            continue
        if not line.startswith("GEN"):
            say(f"ERR unknown command {line.split()[0]}")
            continue
        index += 1

        def stopped(mine=index):
            with cv:
                return count["stop_for"] == mine

        try:
            if record:
                record.write(line)
                record.flush()
            try:
                limit, _sampling, hold, prompt = parse_gen(line, ctx, can_hold, images)
            except ValueError as e:
                say(f"ERR {e}")
                continue
            script = scripts[min(n_req, len(scripts) - 1)] if scripts else [eos]
            n_req += 1
            t0 = time.monotonic()
            reused = committed.plan(prompt)[0]
            say(f"PP {len(prompt)} {len(prompt)} {(time.monotonic() - t0) * 1000:.0f}")
            prompt_ms = (time.monotonic() - t0) * 1000
            t1 = time.monotonic()
            made: list[int] = []
            finish = "length"
            holding = hold is not None
            for tok in script:
                if len(made) >= limit:
                    break
                if stopped():
                    finish = "stop"
                    break
                say(f"T {tok}")
                made.append(tok)
                if tok == eos:
                    finish = "eos"
                    break
                if len(made) == 1 and tok != think:
                    holding = False          # the hold counts reasoning only: a reply that does not open [THINK] has none
                if hold is not None and tok == hold[1]:
                    holding = False
                if len(made) == limit:
                    break
                if holding and len(made) == hold[0]:
                    finish = "hold"
                    break
                if delay:
                    time.sleep(delay)
            else:
                if stopped() and len(made) < limit:
                    finish = "stop"
            committed.run(prompt, made)
            say(f"DONE {len(made)} {len(prompt)} {prompt_ms:.1f} {(time.monotonic() - t1) * 1000:.1f} {finish} 0 0 {reused}")
        finally:
            with cv:
                count["done"] = index


if __name__ == "__main__":
    sys.exit(main())
