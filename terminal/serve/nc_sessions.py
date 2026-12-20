"""Private native Nano slots. Only the local launcher issues or revokes leases."""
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
