"""Opt-in CUDA check. Run with the machine's GPU lock held.

python rewind.py path/to/strata-glimmer --model MODEL [--draft DRAFT] [--gpus 2]
"""
import os
import subprocess
import sys


def check(exe, args, extra):
    env = dict(os.environ, GLIMMER_REWIND_TOKENS=str(extra))
    cmd = [exe, *args, "--serve", "--capacity", "8192", "--kv", "q8_0",
           "--prefill-chunk", "512", "--suffix", "0"]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                          text=True, env=env) as proc:
        def wait_for(tag):
            for line in proc.stdout:
                if line.startswith("ERR"):
                    raise RuntimeError(line.strip())
                if line.startswith(tag):
                    return
            raise RuntimeError("no " + tag)

        def request(ids, reuse=True, cancel=False):
            prompt = ",".join(map(str, ids))
            print(f"GEN 12 temperature=0 ignore_eos=1 cache_prompt={int(reuse)} {prompt}",
                  file=proc.stdin, flush=True)
            tokens = []
            stopped = False
            for line in proc.stdout:
                if line.startswith("ERR"):
                    raise RuntimeError(line.strip())
                if cancel and not stopped and line.startswith("PP "):
                    print("STOP", file=proc.stdin, flush=True)
                    stopped = True
                if line.startswith("T "):
                    tokens.append(int(line.split()[1]))
                if line.startswith("DONE "):
                    if cancel:
                        if not stopped or tokens or line.split()[5] != "cancel":
                            raise RuntimeError("did not stop during prefill: " + line.strip())
                        return
                    if len(tokens) != 12:
                        raise RuntimeError("short generation")
                    return int(line.split()[8]), tokens
            raise RuntimeError("no DONE")

        try:
            wait_for("READY")
            original = [2] + [100 * (1 + i % 8) for i in range(5119)]
            for cut in (4096, 2048):
                edited = original.copy()
                edited[cut] = 900
                request(original, False)
                cached, warm = request(edited)
                _, cold = request(edited, False)
                expected = cut if extra and cut == 4096 else 0
                if cached != expected or warm != cold:
                    raise RuntimeError(f"extra={extra} edit={cut} reuse={cached} "
                                       f"expected={expected} same={warm == cold}")
                print(f"extra={extra} edit={cut} reused={cached} tokens equal", flush=True)
            retry = original.copy()
            retry[0] = 900
            request(retry, cancel=True)
            cached, warm = request(retry)
            if (extra and not 512 <= cached < len(retry)) or (not extra and cached):
                raise RuntimeError(f"unexpected reuse after STOP: {cached}")
            _, cold = request(retry, False)
            if warm != cold:
                raise RuntimeError("STOP retry differs from cold prefill")
            print(f"extra={extra} after STOP reused={cached} tokens equal", flush=True)
        finally:
            if proc.poll() is None:
                print("QUIT", file=proc.stdin, flush=True)
        if proc.wait():
            raise RuntimeError("engine failed")


if __name__ == "__main__":
    for history in (0, 2048):
        check(sys.argv[1], sys.argv[2:], history)
