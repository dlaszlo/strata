"""A total disk cap for parked conversations, across models (run config "conversation_disk_total_gb", in GiB as the engines' own
"GB" caps; absent or 0: no total cap, each engine keeps only its own).

Each engine caps its own conversation files: Inkling's `--conversation-cache-gb` (default 8, one folder per model under
`<state>/conversations/`, kept across restarts), Hy4's `--conversation-cache-gib` (default 40 GiB, the folder its
`--conversation-cache-dir` names) and the Strata engine's SSD tier `--conversation-spill-mib` (default min(32 GiB, a quarter of
the free disk), a folder of the engine process, removed when it ends).  Each cap holds for one model, so two Inkling models
kept 16 GB between them.  The total cap bounds them together, at every engine start:

1. The conversation files of every model folder under `<state>/conversations/` and of this start's own folder are counted; while
   they hold more than the total, the oldest (by modification time) is removed.  A running engine whose file is removed reads
   that conversation's prompt again: Inkling and Hy4 drop an entry whose file cannot be read.
2. This start's own cap becomes the smaller of its own and what the total leaves after the other folders' files.  When less
   than MIN_BYTES is left, this start parks nothing on disk.

Files being written (`*.tmp`) are counted but never removed.  The Strata engine's SSD tier is not counted for other starts (its
folder belongs to the running process and goes when it ends); only its own cap is bounded."""
from __future__ import annotations

import os
import re
from pathlib import Path

KEY = "conversation_disk_total_gb"
MIN_BYTES = 64 << 20                  # less room than this: no disk parking for this start (the engines' own floor for a useful file)
INKLING_DEFAULT_BYTES = 8 << 30        # --conversation-cache-gb's default (the engine reads its "GB" as GiB: inkling2/ink_main.cpp)
HY4_DEFAULT_BYTES = 40 << 30           # --conversation-cache-gib's default (hy4flash/run/hy4_serve.hip.h cc_gib)
SPILL_DEFAULT_MAX = 32 << 30           # the SSD tier's default is at most this (core/conversation_spill.hpp spill_default_budget)

# Match the files actually published by ink_conv_disk.h and hy4_convcache_store.h.
# Older Hy4 writers omitted the fingerprint and the temporary writer ID.
_PARK = re.compile(
    r"conv-[0-9a-f]{16}\.inc(?:\.tmp)?|"
    r"[0-9a-f]{16}(?:-[0-9a-f]{16})?\.h4cc(?:\.[0-9]+\.-?[0-9]+\.tmp|\.tmp)?"
)


def total_bytes(cfg: dict) -> int | None:
    """The run config's total cap in bytes; None: no total cap (absent, 0, or not a number)."""
    v = (cfg or {}).get(KEY)
    if isinstance(v, bool) or not isinstance(v, (int, float)) or v <= 0:
        return None
    return int(v * (1 << 30))       # GiB, as the engines read their own "GB" caps


def _files(folder: Path) -> list[tuple[float, int, Path]]:
    """Return only engine conversation files. A custom cache directory can contain unrelated data."""
    out = []
    try:
        entries = list(os.scandir(folder))
    except OSError:
        return out
    for e in entries:
        try:
            if _PARK.fullmatch(e.name) and e.is_file(follow_symlinks=False):
                st = e.stat(follow_symlinks=False)
                out.append((st.st_mtime, st.st_size, Path(e.path)))
        except OSError:
            continue
    return out


def shared_folders(environ=None) -> list[Path]:
    """The per-model conversation folders under Strata's state folder (`<state>/conversations/<model>`)."""
    from strata_control import paths
    root = paths.state_base(environ) / "conversations"
    try:
        return sorted(Path(e.path) for e in os.scandir(root) if e.is_dir(follow_symlinks=False))
    except OSError:
        return []


def trim(folders: list[Path], cap: int, say=None) -> int:
    """Remove the oldest files of `folders` until they hold at most `cap` bytes (a `.tmp` file is counted, never removed).
    Returns the bytes they hold afterwards."""
    seen, files = set(), []
    for f in folders:
        key = os.path.normcase(os.path.abspath(f))
        if key in seen:
            continue
        seen.add(key)
        files += _files(Path(f))
    held = sum(size for _, size, _ in files)
    removed = 0
    for mtime, size, path in sorted(files, key=lambda x: (x[0], str(x[2]))):
        if held <= cap:
            break
        if path.name.endswith(".tmp"):
            continue
        try:
            path.unlink()
        except OSError:
            continue
        held -= size
        removed += 1
    if removed and say:
        say(f"conversation files on disk: removed the {removed} oldest so all models keep at most {cap / (1 << 30):g} GB "
            f"(\"{KEY}\")")
    return held


def _same(a: Path, b: Path) -> bool:
    return os.path.normcase(os.path.abspath(a)) == os.path.normcase(os.path.abspath(b))


def room(cap: int, own: Path | None, environ=None, say=None) -> int:
    """Step 1 and the bytes the total leaves for this start's own folder `own` (None: a start whose folder is not counted)."""
    shared = shared_folders(environ)
    folders = shared + ([own] if own is not None and not any(_same(own, f) for f in shared) else [])
    trim(folders, cap, say)
    others = sum(size for f in folders if own is None or not _same(f, own) for _, size, _ in _files(f))
    return max(0, cap - others)


def _value_index(args: list, flag: str) -> int | None:
    # The native parsers assign on every occurrence. The last one wins.
    return next((i + 1 for i in range(len(args) - 2, -1, -1) if args[i] == flag), None)


def _value(args: list, flag: str):
    i = _value_index(args, flag)
    return str(args[i]) if i is not None else None


def _without(args: list, flags: tuple) -> list:
    out, i = [], 0
    while i < len(args):
        if args[i] in flags:
            i += 2 if i + 1 < len(args) else 1
            continue
        out.append(args[i])
        i += 1
    return out


def _set(args: list, flag: str, value: str) -> list:
    i = _value_index(args, flag)
    if i is not None:
        return args[:i] + [value] + args[i + 1:]
    return args + [flag, value]


def _engine_takes(exe: str | None, flag: str) -> bool:
    try:
        with open(str(exe), "rb") as f:
            return flag.encode() in f.read()
    except (OSError, TypeError):
        return False


def bound(cfg: dict, args: list, exe: str | None, *, kind: str, announce: bool = True, environ=None) -> list:
    """The engine's arguments with the total cap applied (unchanged when the run config sets none).  `kind`: "inkling",
    "hy4" or "strata" (the engine program with the SSD tier); any other engine parks nothing on disk."""
    cap = total_bytes(cfg)
    if cap is None:
        return args
    args = [str(a) for a in args]
    say = (lambda text: print(f"[strata] {text}", flush=True)) if announce else None
    if kind in ("inkling", "hy4") and (directory := _value(args, "--conversation-cache-dir")):
        # The engine interprets a relative --conversation-cache-dir in its own cwd.
        own = Path(cfg.get("cwd") or ".") / directory
        if kind == "inkling":
            flag, unit, default = "--conversation-cache-gb", 1 << 30, INKLING_DEFAULT_BYTES
        else:
            flag, unit, default = "--conversation-cache-gib", 1 << 30, HY4_DEFAULT_BYTES
        try:
            mine = int(float(_value(args, flag)) * unit) if _value(args, flag) is not None else default
        except ValueError:
            return args                                      # (the engine refuses its own bad value; nothing to bound)
        left = room(cap, own, environ, say)
        if left < MIN_BYTES:
            if say:
                say(f"conversation cache on disk: off for this start: the other models' files use the whole \"{KEY}\" "
                    f"({cap / (1 << 30):g} GB)")
            return _without(args, ("--conversation-cache-dir", flag))
        if left < mine:
            if say:
                say(f"conversation cache on disk: up to {left / (1 << 30):.2f} GB for this model (\"{KEY}\" {cap / (1 << 30):g} GB "
                    "across models)")
            # Both readers convert GiB back to bytes. Rounding to 0.001 GiB
            # can grant more bytes than remain in the shared budget.
            value = str(left / unit) if left % unit else f"{left // unit}.000"
            return _set(args, flag, value)
        return args
    if kind == "strata" and _engine_takes(exe, "--conversation-spill-mib"):
        own_v = _value(args, "--conversation-spill-mib")
        try:
            mine = int(own_v) << 20 if own_v is not None else SPILL_DEFAULT_MAX
        except ValueError:
            return args
        if own_v is not None and mine <= 0:
            return args                                      # the person turned the tier off
        left = room(cap, None, environ, say)
        if left < mine:
            mib = left >> 20 if left >= MIN_BYTES else 0
            if say:
                say(f"conversation cache SSD tier: up to {mib} MiB (\"{KEY}\" {cap / (1 << 30):g} GB across models)")
            return _set(args, "--conversation-spill-mib", str(mib))
        return args
    return args
