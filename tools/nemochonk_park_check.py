"""Linux, real model. Run from a private workspace with enough RAM for the model.

python3 tools/nemochonk_park_check.py <strata-nemochonk> <model.gguf> [placement flags...]

Pass the same GPU, slot and profile flags as in the intended --serve command.
This starts four fresh processes (five with projected images) and uses a temporary private directory.
Add --image-rows to exercise projection checkpoints with synthetic data instead.
"""
import contextlib
import fcntl
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile


def run(argv, park, prompts, locks, sessions=None):
    def gen(index, prompt):
        rows = ""
        if isinstance(prompt, tuple):
            prompt, source = prompt
            rows = "vision=" + os.fsencode(source).hex() + " "
        ticket = f"session={sessions[index]} " if sessions and sessions[index] else ""
        return "GEN 24 temperature=0 seed=42 " + ticket + rows + ",".join(map(str, prompt)) + "\n"

    requests = "".join(gen(i, prompt) for i, prompt in enumerate(prompts))
    # EOF drains the queue before saving. Sending QUIT alongside GEN cancels it.
    cmd = [*argv, "--park", str(park)] if park else argv
    result = subprocess.run(cmd, input=requests, text=True,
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
    if park and (park.is_symlink() or park.stat().st_mode & 0o777 != 0o600 or park.stat().st_size <= 32):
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


def check_images(argv, root, locks):
    path = root / "images.ncp"
    a, b = root / "a.f32", root / "b.f32"
    for src, value in [(a, 0.125), (b, -0.125)]:
        with src.open("xb") as f:
            os.fchmod(f.fileno(), 0o600)
            f.write(struct.pack("<f", value) * (4 * 3072))
    text = [1, 2026, 1024, 1025]
    ids = [1, -1, -1, 12, -1, -1, 13, 2026, 1024, 1025]
    extended = ids + [1200, 1300]
    # The last text batch starts with the image end marker at position 6.
    plain, base_b, base_ext, base_a = run(
        argv, path, [text, (ids, b), (extended, a), (ids, a)], locks)
    if [plain[0], base_b[0], base_ext[0], base_a[0]] != [0, 0, 0, 6]:
        raise RuntimeError("live image prefix mismatch")
    # A text-only side request must not consume the image restore opportunity.
    title, restored, other = run(argv, path, [text, (extended, a), (ids, b)], locks)
    if title != plain or restored != (6, base_ext[1]) or other != base_b:
        raise RuntimeError("image extension or same-size replacement differs")
    changed, = run(argv, path, [(ids, a)], locks)
    if changed != (0, base_a[1]):
        raise RuntimeError("same-sized image with different contents reused on disk")
    after, = run(argv, path, [text], locks)
    if after != plain:
        raise RuntimeError("text reused image state")
    cold, live, replacement = run(argv, None, [(ids, a), (extended, a), (ids, b)], locks)
    if cold != (0, base_a[1]) or live != restored or replacement != base_b:
        raise RuntimeError("live image reuse without --park differs")
    print("PASS: live and persisted images, extension, replacement and text")


def check_sessions(argv, root, locks):
    """Four owners, two images, non-stack returns and two actual restarts."""
    keys = [f"{i + 1:032x}" for i in range(4)]
    for i, key in enumerate(keys):
        with (root / f"{i}.lease").open("xb") as f:
            os.fchmod(f.fileno(), 0o600)
            f.write(key.encode())
    images = []
    for i in range(2):
        path = root / f"{i}.f32"
        with path.open("xb") as f:
            os.fchmod(f.fileno(), 0o600)
            f.write(struct.pack("<f", (1 if i else -1) * 0.125) * (4 * 3072))
        images.append(([1, -1, -1, 12, -1, -1, 13, 2026, 1024, 1025], path))
    prompts = [list(range(1024, 1216)), *images, list(range(2048, 2240))]
    cuts = [128, 6, 6, 128]
    opts = [*argv, "--image-rows", "--park-dir", str(root)]
    def sequence(order):
        return run(opts, None, [prompts[i] for i in order], locks, [keys[i] for i in order])
    order = [0, 1, 2, 3, 1, 2, 3, 0]
    cold = sequence(order)
    for i in range(4):
        if cold[i][0] or cold[i + 4] != (cuts[order[i + 4]], cold[order[i + 4]][1]):
            raise RuntimeError("crossing sessions changed tokens or missed a checkpoint")
    files = [root / f"{i}.ncp" for i in range(4)]
    if not all(p.is_file() and p.stat().st_mode & 0o777 == 0o600 for p in files):
        raise RuntimeError("expected four private checkpoints")
    with files[3].open("r+b") as f:
        f.seek(-1, os.SEEK_END)
        last = f.read(1)
        f.seek(-1, os.SEEK_END)
        f.write(bytes([last[0] ^ 1]))
    # A same-size replacement B->C must not match. A malformed ticket
    # cannot select a slot. A damaged fourth checkpoint must recompute.
    second = run(opts, None, [prompts[i] for i in [0, 2, 2, 3, 0]], locks,
                 [keys[0], keys[1], keys[2], keys[3], "../0"])
    for result, i, reused in zip(second, [0, 2, 2, 3, 0], [128, 0, 6, 0, 0]):
        if result != (reused, cold[i][1]):
            raise RuntimeError("restart or replacement differs from cold reference")
    # Stop the first generation after restoring A. The transferred slot
    # must be empty while live, then eligible for saving again on exit.
    with subprocess.Popen(opts, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                          text=True, pass_fds=locks) as proc:
        proc.stdin.write(f"GEN 1024 temperature=0 session={keys[0]} " +
                         ",".join(map(str, prompts[0])) + "\n")
        proc.stdin.flush()
        sent = False
        for line in proc.stdout:
            if line.startswith("ERR"):
                proc.kill()
                raise RuntimeError(line)
            if line.startswith("T ") and not sent:
                if files[0].exists():
                    proc.kill()
                    raise RuntimeError("live slot still present on disk")
                proc.stdin.write("STOP\n")
                proc.stdin.flush()
                sent = True
            if line.startswith("DONE "):
                break
        proc.stdin.close()
        if proc.wait(timeout=60) or not sent or " stopped " not in line or not files[0].exists():
            raise RuntimeError("lost checkpoint after STOP")
    # Consume A, then revoke B. The old ticket cannot read or write it.
    files[1].unlink()
    (root / "1.lease").unlink()
    last = run(opts, None, [prompts[0], prompts[1]], locks, [keys[0], keys[1]])
    if last != [(128, cold[0][1]), cold[1]] or files[1].exists():
        raise RuntimeError("revocation failed")
    print("PASS: crossing, images, restart, corruption, malformed and retired leases")


if __name__ == "__main__":
    managed = "--sessions" in sys.argv
    if managed:
        sys.argv.remove("--sessions")
    if len(sys.argv) < 3 or {"--park", "--park-dir"}.intersection(sys.argv[3:]):
        raise SystemExit(__doc__)
    args = [sys.argv[1], "--serve", "--model", sys.argv[2], "--ctx", "4096", "--chunk", "256",
            "--deterministic", "--reuse-load-buffers", "--expert-profile", "off", *sys.argv[3:]]
    runtime = Path(os.environ.get("XDG_RUNTIME_DIR") or f"/run/user/{os.getuid()}")
    with contextlib.ExitStack() as stack:
        fds = []
        for name in ("nano-model.lock", "gpu.lock"):
            lock = stack.enter_context((runtime / name).open("ab"))
            fcntl.flock(lock, fcntl.LOCK_EX)
            fds.append(lock.fileno())
        folder = stack.enter_context(tempfile.TemporaryDirectory(dir=".", prefix=".nc-check-"))
        test = check_sessions if managed else check_images if "--image-rows" in args else check
        test(args, Path(folder), tuple(fds))
