"""Linux, real model. Run from a private workspace with enough RAM for the model.

python3 tools/nemochonk_park_check.py <strata-nemochonk> <model.gguf> [placement flags...]

Pass the same GPU, slot and profile flags as in the intended --serve command.
This starts four fresh processes and uses a temporary private directory.
"""
import contextlib
import fcntl
import os
from pathlib import Path
import subprocess
import sys
import tempfile


def run(argv, park, prompts, locks):
    requests = "".join("GEN 24 temperature=0 seed=42 " + ",".join(map(str, ids)) + "\n"
                       for ids in prompts)
    # EOF drains the queue before saving. Sending QUIT alongside GEN cancels it.
    result = subprocess.run([*argv, "--park", str(park)], input=requests, text=True,
                            stdout=subprocess.PIPE, timeout=450, pass_fds=locks, check=True)
    records, tokens = [], []
    for line in result.stdout.splitlines():
        fields = line.split()
        if line.startswith("ERR"):
            raise RuntimeError(line)
        if line.startswith("T "):
            tokens.append(int(fields[1]))
        if line.startswith("DONE "):
            if len(tokens) != int(fields[1]) or not tokens or fields[5] not in ("stop", "length"):
                raise RuntimeError(line)
            records.append((int(fields[8]), tokens))
            tokens = []
    if len(records) != len(prompts) or tokens:
        raise RuntimeError("incomplete generation")
    if park.is_symlink() or park.stat().st_mode & 0o777 != 0o600 or park.stat().st_size <= 32:
        raise RuntimeError("missing or non-private checkpoint")
    print("Reused", [reuse for reuse, _ in records], flush=True)
    return records


def check(argv, root, locks):
    path = root / "text.ncp"
    long = list(range(1024, 1216))
    short = long[:128]
    changed = [2026, *long[1:]]
    # Save the shorter prefix last. Its checkpoint is at 64. The 192-token
    # continuation must also agree with a full read after a process restart.
    # A supervisor may hold a session lock on the directory throughout.
    with contextlib.ExitStack() as stack:
        directory = os.open(root, os.O_DIRECTORY)
        stack.callback(os.close, directory)
        fcntl.flock(directory, fcntl.LOCK_EX | fcntl.LOCK_NB)
        ref, before = run(argv, path, [long, short], locks)
    resumed, live = run(argv, path, [long, long], locks)
    if ref[0] or resumed != (64, ref[1]) or live != (128, ref[1]):
        raise RuntimeError("extended or live response differs from the cold reference")
    with path.open("r+b") as checkpoint:
        checkpoint.seek(-1, os.SEEK_END)
        byte = checkpoint.read(1)
        checkpoint.seek(-1, os.SEEK_END)
        checkpoint.write(bytes([byte[0] ^ 1]))
    recovered, = run(argv, path, [long], locks)
    if recovered != ref:
        raise RuntimeError("corrupt checkpoint accepted or fallback differs")
    other, again = run(argv, path, [changed, short], locks)
    if other[0] or again != (0, before[1]):
        raise RuntimeError("reused a different conversation or lost repeatability")
    print("PASS: cold, extended, live, corrupted and changed-prefix cases")


if __name__ == "__main__":
    if len(sys.argv) < 3 or "--park" in sys.argv[3:]:
        raise SystemExit(__doc__)
    args = [sys.argv[1], "--serve", "--model", sys.argv[2], "--ctx", "4096", "--chunk", "256",
            "--deterministic", "--reuse-load-buffers", "--expert-profile", "off", *sys.argv[3:]]
    runtime = Path(os.environ.get("XDG_RUNTIME_DIR") or f"/run/user/{os.getuid()}")
    with contextlib.ExitStack() as stack:
        fds = []
        for name in ("nano-model.lock", "gpu.lock"):
            lock = stack.enter_context((runtime / name).open("ab"))
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            fds.append(lock.fileno())
        folder = stack.enter_context(tempfile.TemporaryDirectory(dir=".", prefix=".nc-check-"))
        check(args, Path(folder), tuple(fds))
