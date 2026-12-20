"""Opt-in CPU picture reader for strata-nano. The server needs no torch imports.

The helper takes one private copy of an image and writes F32 vectors. Only a
server-created file containing the vectors in prompt order goes to the engine.
"""
from __future__ import annotations

from collections import OrderedDict
from contextlib import contextmanager, ExitStack
import hashlib
from itertools import groupby
import json
import os
from pathlib import Path
import re
import stat
import struct
import subprocess
import tempfile
import time

from serve.server_parts.engines import ClientGone
from serve.server_parts.measurement import note_picture
from strata_control.childenv import quiet_crash_env

HELPER = Path(__file__).resolve().parents[1] / "tools" / "nano_vision.py"
IMG, BREAK, END = 10, 12, 13
ROW_BYTES = 3072 * 4
MAX_ROWS = 8192
MAX_EDGE = 1540
PATCH = 28
CACHE_BYTES = 96 << 20
CACHE_ENTRIES = 16
HEADER = struct.Struct("<32sII")  # key, rows, columns. The file ends with SHA256(header + F32 data).


def settings(cfg: dict) -> dict:
    options = cfg["nano_vision"]
    if not isinstance(options, dict) or set(options) - {"python", "weights", "max_edge", "threads", "session_cache"}:
        raise ValueError("nano_vision takes python, weights, max_edge, threads and session_cache")
    if type(options.get("session_cache", False)) is not bool:
        raise ValueError("nano_vision.session_cache must be true or false")
    for key in ("python", "weights"):
        if not isinstance(options.get(key), str) or not options[key].strip():
            raise ValueError(f"nano_vision.{key} must name a file")
    edge = options.get("max_edge", MAX_EDGE)
    if type(edge) is not int or not PATCH <= edge <= MAX_EDGE:
        raise ValueError(f"nano_vision.max_edge must be an integer from {PATCH} to {MAX_EDGE}")
    threads = options.get("threads", 6)
    if type(threads) is not int or threads <= 0:
        raise ValueError("nano_vision.threads must be a positive integer")
    cwd = Path(cfg.get("cwd") or ".").absolute()
    # Keep the interpreter's venv path. Resolving a symlink can select system Python.
    return {"python": cwd / options["python"], "weights": cwd / options["weights"],
            "max_edge": edge, "threads": threads, "session_cache": options.get("session_cache", False)}


def template_messages(messages, *, native=False):
    """Nano reads only the type of an image. Avoid scanning base64 for literal control tokens.

    The template joins adjacent text parts without a separator, so mark their literals together
    too. Otherwise the two text parts "[IM" and "G]" would produce a real picture token.
    """
    out = []
    for message in messages:
        content = message.get("content")
        if isinstance(content, list):
            if native:
                pictures = any(p.get("type") == "image" for p in content)
                if pictures and message.get("role") not in ("user", "tool"):
                    raise ValueError("NemoChonk takes pictures in user and tool messages")
                if not pictures and message.get("role") == "tool":
                    out.append(message)  # Keep the native template's ordinary JSON form.
                    continue
            parts = []
            for kind, group in groupby(content, key=lambda part: part.get("type")):
                if kind == "text":
                    parts.append({"type": "text", "text": "".join(p.get("text", "") for p in group)})
                elif kind == "image":
                    parts.extend({"type": "image"} for _ in group)
                else:
                    parts.extend(group)
            message = {**message, "content": parts}
        out.append(message)
    return out


def native_tool_results(marked):
    """The pinned template writes a string tool result verbatim, but a list as JSON.
    Insert real markers only after literal tags in the text parts have been escaped.
    """
    out = []
    for message in marked:
        parts = message.get("content")
        if (message.get("role") == "tool" and isinstance(parts, list)
                and any(p.get("type") == "image" for p in parts)):
            if any(p.get("type") not in ("image", "text") for p in parts):
                raise ValueError("a pictured NemoChonk tool result must contain only text and images")
            content = "".join("[IMG]" if p["type"] == "image" else p["text"] for p in parts)
            message = {**message, "content": content}
        out.append(message)
    return out


def ordered_sources(messages, ids):
    """Within a tool group Nano writes matches in call order, then unmatched results in input order."""
    from serve.frontend import images_of
    ordered = []
    calls = []
    for role, turns in groupby(messages, key=lambda message: message.get("role")):
        group = list(turns)
        if role == "assistant":
            calls = [call["id"] for m in group for call in m.get("tool_calls") or [] if call.get("id")]
        elif role == "tool":
            if any(not isinstance(key, str) for key in calls) or len(set(calls)) != len(calls):
                raise ValueError("ambiguous tool-call IDs in Nano picture history")
            ordered.extend(m for key in calls for m in group if m.get("tool_call_id") == key)
            ordered.extend(m for m in group if m.get("tool_call_id") not in calls)
            calls = []
            continue
        ordered.extend(group)
    sources = images_of(ordered)
    check_sources(sources, ids)
    return sources


def check_sources(sources, ids):
    # Every picture needs at least one vector. Refuse impossible requests before fetching URLs.
    if len(sources) > MAX_ROWS:
        raise ValueError(f"Nano takes at most {MAX_ROWS} image vectors per prompt")
    if ids.count(IMG) != len(sources):
        raise ValueError("the Nano prompt and its images do not match")


class NanoPictures:
    def __init__(self, cfg, tokenizer):
        opts = settings(cfg)
        self.weights = opts["weights"]
        self.python = opts["python"]
        self.max_edge = opts["max_edge"]
        self.threads = opts["threads"]
        self._cache = OrderedDict()  # only accessed during Nano's single FIFO turn
        park = cfg.get("nano_park_dir")
        self.park = Path(park) if opts["session_cache"] and park and os.name == "posix" else None
        self.dir = Path(os.environ.get("XDG_RUNTIME_DIR") or self.weights.parent).absolute()
        self.managed_sessions = bool(self.park and cfg.get("_nc_sessions"))
        if self.managed_sessions:
            from serve import nc_sessions
            self._input_guard, self.dir = nc_sessions.input_workspace(self.park)
        if not self.weights.is_file() or not self.python.is_file() or not os.access(self.python, os.X_OK):
            raise ValueError("nano_vision needs a readable weights file and an executable Python interpreter")
        for marker, token in (("[IMG]", IMG), ("[IMG_BREAK]", BREAK), ("[IMG_END]", END)):
            if tokenizer.special_tokens.get(marker) != token:
                raise ValueError(f"nano_vision needs {marker} at token {token}")
        self._versions = self._run("check").get("versions")

    def _run(self, command, *args, cancel=None):
        if cancel is not None and cancel.is_set():
            raise ClientGone()
        env = {**os.environ, "CUDA_VISIBLE_DEVICES": "", "HF_HUB_OFFLINE": "1",
               "OMP_NUM_THREADS": str(self.threads), "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": str(self.threads)}
        cmd = [self.python, "-I", "-B", HELPER, command, "--weights", self.weights, *args]
        with subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                              stderr=subprocess.PIPE, env=quiet_crash_env(env)) as proc:
            try:
                deadline = time.monotonic() + 300
                while True:
                    if cancel is not None and cancel.is_set():
                        raise ClientGone()
                    if time.monotonic() >= deadline:
                        raise ValueError("Nano CPU image encoding timed out")
                    try:
                        result, errors = proc.communicate(timeout=0.25)
                        break
                    except subprocess.TimeoutExpired:
                        continue
            finally:
                if proc.poll() is None:
                    proc.kill()
                    proc.communicate()
        if proc.returncode:
            # Only the operator's startup diagnostic may include local paths.
            if command == "check":
                raise ValueError(f"nano_vision check failed: {errors[-500:].decode('utf-8', 'replace')}")
            raise ValueError("Nano's CPU encoder could not read this image")
        try:
            info = json.loads(result)
        except ValueError:
            raise ValueError("invalid reply from Nano's CPU image encoder") from None
        if not isinstance(info, dict):
            raise ValueError("invalid reply from Nano's CPU image encoder")
        return info

    def _identity(self):
        st = self.weights.stat()
        identity = ("nano-f32-v2", str(self.python), self._versions, self.max_edge, self.threads, str(self.weights),
                    st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns,
                    hashlib.sha256(HELPER.read_bytes()).hexdigest())
        return hashlib.sha256(json.dumps(identity).encode()).digest()

    @contextmanager
    def _session_dir(self):
        """Pin the private session and cache directories for each operation, including eviction."""
        import fcntl
        if not self.park.is_absolute() or self.park.resolve(strict=True) != self.park:
            raise OSError("unresolved Nano park directory")
        with ExitStack() as stack:
            fd = None
            for name in (self.park, "projections"):
                if fd is not None:
                    try:
                        os.mkdir(name, 0o700, dir_fd=fd)
                    except FileExistsError:
                        pass
                fd = os.open(name, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=fd)
                stack.callback(os.close, fd)
                st = os.fstat(fd)
                if st.st_uid != os.getuid() or st.st_mode & 0o077:
                    raise OSError("unsafe Nano projection directory")
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            yield fd

    @staticmethod
    def _check_private(st):
        if not stat.S_ISREG(st.st_mode) or st.st_uid != os.getuid() or st.st_mode & 0o077 or st.st_nlink != 1:
            raise OSError("unsafe Nano projection file")

    def _session_read(self, key):
        if self.park is None:
            return None
        try:
            with self._session_dir() as folder:
                fd = os.open(key.hex() + ".f32", os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=folder)
                with os.fdopen(fd, "rb") as source:
                    st = os.fstat(fd)
                    self._check_private(st)
                    header = source.read(HEADER.size)
                    saved, rows, cols = HEADER.unpack(header)
                    self._grid(rows, cols, MAX_ROWS)
                    size = rows * cols * ROW_BYTES
                    if saved != key or st.st_size != HEADER.size + size + 32 or st.st_size > CACHE_BYTES:
                        return None
                    vectors = source.read(size)
                    check = hashlib.sha256(header)
                    check.update(vectors)
                    if len(vectors) == size and source.read(33) == check.digest():
                        os.utime(fd)
                        return rows, cols, vectors
        except (OSError, ValueError, RuntimeError, struct.error):
            pass  # A missing, unsafe or damaged session entry is a miss.
        return None

    def _session_write(self, key, rows, cols, vectors):
        size = HEADER.size + len(vectors) + 32
        if self.park is None or size > CACHE_BYTES:
            return
        name = key.hex() + ".f32"
        try:
            with self._session_dir() as folder:
                entries = []
                for other in os.listdir(folder):
                    if other != ".pending" and not re.fullmatch(r"[0-9a-f]{64}\.f32", other):
                        continue
                    st = os.stat(other, dir_fd=folder, follow_symlinks=False)
                    self._check_private(st)
                    if other == ".pending":
                        os.unlink(other, dir_fd=folder)  # interrupted writer, under the exclusive lock
                    elif other != name:
                        entries.append((st.st_mtime_ns, other, st.st_size))
                entries.sort(reverse=True)
                while len(entries) >= CACHE_ENTRIES or sum(e[2] for e in entries) + size > CACHE_BYTES:
                    os.unlink(entries.pop()[1], dir_fd=folder)
                fd = os.open(".pending", os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600, dir_fd=folder)
                try:
                    with os.fdopen(fd, "wb") as target:
                        header = HEADER.pack(key, rows, cols)
                        check = hashlib.sha256(header)
                        check.update(vectors)
                        target.write(header)
                        target.write(vectors)
                        target.write(check.digest())
                    os.replace(".pending", name, src_dir_fd=folder, dst_dir_fd=folder)
                except BaseException:
                    os.unlink(".pending", dir_fd=folder)
                    raise
        except (OSError, ValueError, RuntimeError):
            pass  # Session storage is optional, even if a swap is in progress.

    def remember_scoped(self, path, pictures, tag):
        from serve import nc_sessions
        if not tag:
            return
        try:
            with nc_sessions.locked(self.park) as fd:
                if not nc_sessions.update_images(fd, tag, pictures) or not pictures:
                    return
                stat = os.fstatvfs(fd)
                if stat.f_bavail * stat.f_frsize < (4 << 30) + CACHE_BYTES:
                    return
                self.remember(path, pictures)
        except OSError:
            import sys
            print("[nc] projection cache maintenance failed", file=sys.stderr)

    def remember(self, path, pictures):
        """Publish only after a successful generation. Queued requests retain offsets, never vectors."""
        try:
            with open(path, "rb") as source:
                for key, (rows, cols, offset, publish) in pictures.items():
                    if key in self._cache:
                        self._cache.move_to_end(key)
                        continue
                    size = rows * cols * ROW_BYTES
                    if size > CACHE_BYTES:
                        continue
                    while (len(self._cache) >= CACHE_ENTRIES or
                           sum(len(entry[2]) for entry in self._cache.values()) + size > CACHE_BYTES):
                        self._cache.popitem(last=False)
                    source.seek(offset)
                    vectors = source.read(size)
                    if len(vectors) == size:
                        if not getattr(self, "managed_sessions", False):
                            self._cache[key] = (rows, cols, vectors)
                        if publish:
                            self._session_write(key, rows, cols, vectors)
        except OSError:
            pass  # Cache maintenance must not fail the completed request.

    def _grid(self, rows, cols, remaining):
        if not all(type(n) is int and 0 < n <= (self.max_edge + PATCH - 1) // PATCH for n in (rows, cols)):
            raise ValueError("invalid Nano image grid")
        if rows * cols > remaining:
            raise ValueError(f"Nano takes at most {MAX_ROWS} image vectors per prompt")
        ids = ([IMG] * cols + [BREAK]) * rows
        ids[-1] = END
        return ids

    def build(self, ids, sources, load, cancel=None):
        """Expand only the template's [IMG] tokens. The caller owns the returned private file."""
        marks = [i for i, t in enumerate(ids) if t == IMG]
        if len(marks) != len(sources) or not marks:
            raise ValueError("the Nano prompt and its images do not match")
        out, last, remaining = [], 0, MAX_ROWS - len(marks)
        identity = self._identity()
        pictures = {}
        if getattr(self, "managed_sessions", False):
            from serve import nc_sessions
            nc_sessions.check_input_room(self.dir)
        fd, path = tempfile.mkstemp(prefix="strata-nano-", suffix=".f32", dir=self.dir)
        try:
            with os.fdopen(fd, "w+b") as target, tempfile.TemporaryDirectory(dir=self.dir) as tmp:
                src, dst = Path(tmp) / "image", Path(tmp) / "rows"
                for pos, source in zip(marks, sources):
                    if cancel is not None and cancel.is_set():
                        raise ClientGone()
                    data = load(source)
                    key = hashlib.sha256(identity + hashlib.sha256(data).digest()).digest()
                    publish = False
                    offset = target.tell()
                    remaining += 1  # consume this picture's reservation, keeping one row per later picture
                    if key in self._cache:
                        rows, cols, vectors = self._cache[key]
                    elif key in pictures:
                        rows, cols, earlier, publish = pictures[key]
                        target.seek(earlier)
                        vectors = target.read(rows * cols * ROW_BYTES)
                        target.seek(offset)
                    elif (saved := self._session_read(key)) is not None:
                        rows, cols, vectors = saved
                    else:
                        publish = True
                        src.write_bytes(data)
                        info = self._run("encode", "--input", src, "--output", dst,
                                         "--max-edge", str(self.max_edge), "--threads", str(self.threads), cancel=cancel)
                        rows, cols = info.get("rows"), info.get("cols")
                        if (info.get("ids") != self._grid(rows, cols, remaining) or dst.is_symlink()
                                or not dst.is_file() or dst.stat().st_size != rows * cols * ROW_BYTES):
                            raise ValueError("the Nano image tokens and vectors do not match")
                        vectors = dst.read_bytes()
                        dst.unlink()
                    grid = self._grid(rows, cols, remaining)
                    if len(vectors) != rows * cols * ROW_BYTES:
                        raise ValueError("the Nano image tokens and vectors do not match")
                    remaining -= rows * cols
                    note_picture(data, data, normalization="mistral_common", max_edge=self.max_edge,
                                 rows=rows, cols=cols, token_count=len(grid))
                    out.extend(ids[last:pos])
                    out.extend(-1 if token == IMG else token for token in grid)
                    last = pos + 1
                    pictures.pop(key, None)
                    pictures[key] = (rows, cols, offset, publish)
                    target.write(vectors)
                out.extend(ids[last:])
            if self._identity() != identity:
                raise ValueError("Nano image weights changed during projection")
            return out, path, pictures
        except BaseException:
            Path(path).unlink(missing_ok=True)
            raise
