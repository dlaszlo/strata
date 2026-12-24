"""Private managed engine slots. Only the local launcher issues or revokes leases."""
from contextlib import contextmanager
import hashlib
import hmac
import os
import re
import stat

SLOTS = range(4)


def ticket(sampling):
    value = (sampling or {}).get("prompt_cache_key")
    if isinstance(value, str) and re.fullmatch("nc-[0-9a-f]{32}", value):
        return value[3:]
    return ""


@contextmanager
def locked(root):
    import fcntl
    fd = os.open(root, os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        private(os.fstat(fd), directory=True)
        fcntl.flock(fd, fcntl.LOCK_EX)
        yield fd
    finally:
        os.close(fd)


def private(st, directory=False):
    valid = stat.S_ISDIR(st.st_mode) if directory else stat.S_ISREG(st.st_mode) and st.st_nlink == 1
    if not valid or st.st_uid != os.getuid() or st.st_mode & 0o077:
        raise OSError("unsafe session object")


def read(fd, name, limit):
    try:
        handle = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=fd)
    except FileNotFoundError:
        return b""
    with os.fdopen(handle, "rb") as source:
        private(os.fstat(handle))
        data = source.read(limit + 1)
        if len(data) > limit:
            raise OSError("invalid slot record")
        return data


def remove(fd, name):
    try:
        private(os.stat(name, dir_fd=fd, follow_symlinks=False))
        os.unlink(name, dir_fd=fd)
    except FileNotFoundError:
        pass


def write(fd, name, data):
    tmp = ".slot-pending"
    remove(fd, tmp)
    handle = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600, dir_fd=fd)
    try:
        with os.fdopen(handle, "wb") as target:
            target.write(data)
        os.replace(tmp, name, src_dir_fd=fd, dst_dir_fd=fd)
    finally:
        remove(fd, tmp)


def owner(fd, tag):
    if re.fullmatch("[0-9a-f]{32}", tag):
        for slot in SLOTS:
            if read(fd, f"{slot}.lease", 32) == tag.encode():
                return slot
    return None


def prune(fd):
    """Keep shared projections only while some live conversation references them."""
    import fcntl
    keep = set()
    for slot in SLOTS:
        if read(fd, f"{slot}.lease", 32):
            keys = read(fd, f"{slot}.images", 8192 * 32)
            keep.update(keys[i:i+32].hex() + ".f32" for i in range(0, len(keys), 32))
    try:
        folder = os.open("projections", os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=fd)
    except FileNotFoundError:
        return
    try:
        private(os.fstat(folder), directory=True)
        fcntl.flock(folder, fcntl.LOCK_EX)
        for name in os.listdir(folder):
            if name == ".pending" or (re.fullmatch(r"[a-f0-9]{64}\.f32", name) and name not in keep):
                remove(folder, name)
    finally:
        os.close(folder)


def retire(fd, slot):
    if slot not in SLOTS:
        raise ValueError("invalid slot")
    remove(fd, f"{slot}.lease")  # disable publication before freeing anything
    remove(fd, f"{slot}.route")
    for name in os.listdir(fd):
        match = _STATE.fullmatch(name)
        if (match and int(match[1]) == slot) or pending_slot(name) == slot:
            remove(fd, name)
    remove(fd, f"{slot}.ncp")
    remove(fd, f"{slot}.images")


def update_images(fd, tag, pictures):
    slot = owner(fd, tag)
    if slot is None:
        return False
    if pictures:
        write(fd, f"{slot}.images", b"".join(pictures))
    else:
        remove(fd, f"{slot}.images")
    prune(fd)
    return True

def resumed_child(root, headers):
    """Retained Pi children can reopen outside the original extension runtime."""
    sid = headers.get("X-Session-Id", "")
    secret = headers.get("X-Strata-Run", "")
    if not sid or len(sid) > 256 or not re.fullmatch("[a-f0-9]{64}", secret):
        return ""
    try:
        with locked(root) as fd:
            if not hmac.compare_digest(read(fd, ".run", 64), secret.encode()):
                return ""
            digest = hashlib.sha256(sid.encode()).hexdigest().encode()
            for slot in (1, 2, 3):
                if read(fd, f"{slot}.route", 64) == digest:
                    key = read(fd, f"{slot}.lease", 32)
                    if re.fullmatch(b"[a-f0-9]{32}", key):
                        return "nc-" + key.decode()
    except OSError:
        pass
    return ""


def input_workspace(root):
    """Pin one HTTP producer and clean only its interrupted image inputs."""
    import fcntl
    with locked(root) as fd:
        guard = os.fdopen(os.open("inputs.lock", os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW | os.O_NONBLOCK,
                                  0o600, dir_fd=fd), "r+b")
        try:
            private(os.fstat(guard.fileno()))
            fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
            folder = root / "inputs"
            folder.mkdir(mode=0o700, exist_ok=True)
            with locked(folder) as inputs:
                for name in os.listdir(inputs):
                    if re.fullmatch(r"strata-nano-[a-z0-9_]{8}\.f32", name):
                        remove(inputs, name)
                    elif re.fullmatch(r"tmp[a-z0-9_]{8}", name):
                        with locked(folder / name) as scratch:
                            for part in ("image", "rows"):
                                remove(scratch, part)
                        os.rmdir(name, dir_fd=inputs)
            prune(fd)
            return guard, folder
        except BaseException:
            guard.close()
            raise


def check_input_room(folder):
    # The server builds one request at a time under _turn. Its output
    # (96 MiB), one raw input (32 MiB), and one encoder result (<36 MiB)
    # fit alongside two queued outputs, the 96 MiB projection cache,
    # a pending projection and slot metadata within the 512 MiB reserve.
    total = sum(path.lstat().st_size for path in folder.iterdir())
    stat = os.statvfs(folder)
    if total > (192 << 20) or stat.f_bavail * stat.f_frsize < (4 << 30) + (166 << 20):
        raise ValueError("insufficient private workspace for another Nano image request")


# Each engine serializes its own state. The launcher owns the lifetime of
# the conversation and the engine never receives a pathname from a request.
STATE_ENGINES = ("qwen4", "qwen4one", "ornith", "hy4", "comet", "tess", "inkling", "muse")
ENGINES = (*STATE_ENGINES, "nano")  # Native Nano stores N.ncp.
_STATE = re.compile(r"([0-3])\.(" + "|".join(STATE_ENGINES) + r")\.[a-f0-9]{64}\.[a-f0-9]{16}\.state")
# core/conversation_file.cpp truncates the final name to 64 bytes.
_PENDING = re.compile(r"\.(([0-3])\.qwen4(?:one)?\.[a-f0-9]+)\.[a-f0-9]{16}\.tmp")


def pending_slot(name):
    match = _PENDING.fullmatch(name)
    return int(match[2]) if match and len(match[1]) == 64 else None


def engine_env(exe, args, cwd, env):
    """Check storage ownership and compute an identity for .state writers."""
    import fcntl
    import json
    from pathlib import Path
    root = env["STRATA_SESSION_DIR"]
    family = env.get("STRATA_SESSION_ENGINE")
    if family not in ENGINES or not os.path.isabs(root):
        raise ValueError("invalid managed engine or session directory")
    if family == "nano":
        from serve import nemochonk_kind
        if not nemochonk_kind.is_nemochonk_exe(exe) or ("--park-dir", root) not in zip(args, args[1:]):
            raise ValueError("STRATA_SESSION_ENGINE=nano requires the native NemoChonk engine and matching --park-dir")
    with locked(root) as fd:
        # A previous Qwen4 process may have died before publishing its file.
        guard = os.open("engine.lock", os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW | os.O_NONBLOCK,
                        0o600, dir_fd=fd)
        try:
            private(os.fstat(guard))
            fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
            for name in os.listdir(fd):
                if pending_slot(name) is not None:
                    remove(fd, name)
        finally:
            os.close(guard)

    if family == "nano":
        return env  # The native .ncp reader checks its own model and layout.
    base = Path(cwd or ".")
    digest = hashlib.sha256()
    with (base / exe).open("rb") as stream:
        while chunk := stream.read(1024 * 1024):
            digest.update(chunk)
    files = {}

    def record(path):
        st = path.stat()
        files[str(path)] = (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns)

    argv = list(map(str, args))
    inputs = {"--model", "--native", "--native-dense-gguf", "--ple-gguf", "--pack",
              "--engram", "--expert-profile", "--profile", "--mtp", "--draft", "--draft-model",
              "--mtp-draft-vocab", "--mmproj", "--vision", "--cvec"}
    for i, arg in enumerate(argv):
        key, sep, value = arg.partition("=")
        if key in inputs and sep:
            path = base / value
        elif i and argv[i-1] in inputs and not arg.startswith("-"):
            path = base / arg
        else:
            continue
        if path.is_file():
            record(path)
            shard = re.fullmatch(r"(.+)-[0-9]{5}-of-([0-9]{5})\.gguf", path.name)
            if shard:
                for other in path.parent.glob("*-of-" + shard[2] + ".gguf"):
                    if other.name.startswith(shard[1] + "-"):
                        record(other)
        elif path.is_dir() and str(path) != root and (key if sep else argv[i-1]) in {"--pack", "--mtp", "--draft-model"}:
            for other in path.rglob("*"):
                if other.is_file():
                    record(other)
    opts = {k: v for k, v in env.items() if k.startswith(("CUDA_", "HIP_", "STRATA_", "GLIMMER_"))
            and not k.startswith(("STRATA_OWNER_", "STRATA_SESSION_", "STRATA_MEASUREMENT_"))}
    if family == "hy4" and env.get("STRATA_HY4_DEC_COLD_GPU", "0") == "0":
        # The launcher adjusts the CPU file cache to available RAM. Its
        # capacity only changes SSD hits. With GPU staging it can also size
        # a pinned ring, so keep it in that configuration's identity.
        opts.pop("STRATA_CPUEXP_COLD_CACHE_MB", None)
    digest.update(json.dumps([family, argv, files, opts], sort_keys=True).encode())
    return dict(env, STRATA_SESSION_IDENTITY=digest.hexdigest())
