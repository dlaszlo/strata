"""Step 11 fixture and scoring for nano-accept-{cpu,cuda,session}.

Use the terminal Python for T10 and a Python with numpy for T8 scoring.
Native drivers acquire both locks themselves. This program only reads the
model for T10 tokenization, under nano-model.lock. Outputs go in a run folder.
"""
import argparse
import fcntl
import json
import os
from pathlib import Path
import re
import sys

N, VOCAB = 128, 262144
PREFIX = 262016
FACTS = ((3072, "birch", "48217"), (131072, "cedar", "93504"), (258048, "maple", "71683"))


def write(path, data):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(data)
    tmp.replace(path)


def score(files, tokens, report):
    import numpy as np

    dtype = np.dtype([("id", "<i4"), ("pick", "<i4", (28, 10)), ("x", "<f4", (VOCAB,))])
    data = {}
    if len(tokens) != N:
        raise ValueError("T8 needs exactly 128 token IDs")
    for name, path in files.items():
        if path.stat().st_size != N * dtype.itemsize:
            raise ValueError(f"{name} short or overlong")
        a = np.memmap(path, dtype, "r")
        picks = np.sort(a["pick"], axis=-1)
        if (not np.array_equal(a["id"], tokens) or not np.isfinite(a["x"]).all()
                or picks.min() < 0 or picks.max() >= 512 or (np.diff(picks) == 0).any()):
            raise ValueError(f"{name} bad tokens, logits or routes")
        data[name] = a

    def logp(x):
        x = x.astype(np.float64) - float(x.max())
        return x - np.log(np.exp(x).sum())

    pairs = (("cpu", "cuda"), ("cpu", "strata"), ("cuda", "strata"))
    records = []
    for i, token in enumerate(tokens):
        lp = {k: logp(a[i]["x"]) for k, a in data.items()}
        tops = {k: int(x.argmax()) for k, x in lp.items()}
        rec = {"position": i, "id": token, "top": tops}
        for u, v in pairs:
            a, b = data[u][i]["pick"], data[v][i]["pick"]
            # Full-vocabulary D(u || v) in nats. Clamp only negative cancellation noise.
            kl = float((np.exp(lp[u]) * (lp[u] - lp[v])).sum())
            if not np.isfinite(kl) or kl < -1e-12:
                raise ValueError("invalid KL")
            rec[u + "_" + v] = {
                "kl": max(0., kl), "same_top": tops[u] == tops[v],
                "different_ranks": int((a != b).sum()),
                "changed_sets": int(np.any(np.sort(a) != np.sort(b), axis=1).sum()),
            }
        records.append(rec)
    stats = {}
    for u, v in pairs:
        k = u + "_" + v
        rows = [r[k] for r in records]
        x = [r["kl"] for r in rows]
        stats[k] = {"mean": float(np.mean(x)), "max": max(x),
                    **{f"p{q}": float(np.percentile(x, q)) for q in (50, 90, 95, 99, 99.9)},
                    **{key: sum(r[key] for r in rows) for key in ("same_top", "different_ranks", "changed_sets")}}
    failed = [key for key in ("mean", "p95", "p99", "p99.9", "max")
              if stats["cpu_strata"][key] > stats["cpu_cuda"][key]]
    write(report, json.dumps(dict(stats=stats, exceeded=failed, positions=records), indent=2, allow_nan=False) + "\n")
    print(json.dumps(stats))
    if failed:
        raise ValueError(f"T8 KL exceeded the CUDA reference at {failed}")
    print("T8 compared 128 positions")


def tokenizer(path):
    tree = Path(__file__).resolve().parents[3]
    sys.path[:0] = [str(tree / "terminal"), str(tree / "terminal/tools")]
    from gguf_reader import GGUFFile
    from strata_tokenizer import Tokenizer
    from serve.frontend import ChatTemplate
    rt = Path(os.environ.get("XDG_RUNTIME_DIR") or f"/run/user/{os.getuid()}")
    with (rt / "nano-model.lock").open("ab") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        meta = GGUFFile(Path(path)).metadata
        return Tokenizer.from_gguf_metadata(meta), ChatTemplate(source=meta["tokenizer.chat_template"])


def fixture(tok, template):
    marker = "DOCUMENT_HERE"
    message = ("Read this shipping archive. The three warehouse codes are authoritative.\n" + marker +
               "\nWhat are the warehouse codes for birch, cedar and maple, in that order? "
               "Reply with only the three five-digit codes separated by spaces.")
    text = template.render([dict(role="user", content=message)], tools=None, add_generation_prompt=True,
                           bos_token=tok.tokens[1], eos_token=tok.tokens[2])
    start, end = text.split(marker)
    ids = tok.encode(start, parse_special=True)
    suffix = tok.encode(end, parse_special=True)
    # Pad in token space to fix the exact positions even if BPE joins words across line breaks.
    line = tok.encode("\nInspection completed. The crates were labeled, packed and dispatched on schedule. ")
    for at, name, value in FACTS:
        ids += (line * ((at - len(ids)) // len(line) + 1))[:at - len(ids)]
        if len(ids) != at:
            raise ValueError("fact position overflow")
        ids += tok.encode(f"\nImportant: the {name} warehouse code is {value}.\n")
    n = PREFIX - len(ids) - len(suffix)
    ids += (line * (n // len(line) + 1))[:n] + suffix
    if len(ids) != PREFIX or ids[0] != 1 or ids.count(1) != 1:
        raise ValueError("wrong template, length or BOS")
    return ids


def codes(text):
    # The answer is the first non-reasoning line. Reject a list with extra guesses.
    answer = text.rsplit("[/THINK]", 1)[-1].strip()
    if not answer or "[THINK]" in answer:
        raise ValueError("no finished answer")
    line = answer.splitlines()[0].split("</s>", 1)[0].strip()
    if not re.fullmatch(r"[0-9]{5}(?: [0-9]{5}){2}", line):
        raise ValueError(f"wrong answer format: {line[:100]!r}")
    return line.split()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("ids8", "compare8", "ids10", "compare10"))
    parser.add_argument("folder", type=Path)
    parser.add_argument("source", help="T8 token file, T8 session arm, or T10 GGUF")
    parser.add_argument("--arm", default="fused")
    args = parser.parse_args()
    d = args.folder
    if args.action == "ids8":
        ids = list(map(int, Path(args.source).read_text().split()))[:N]
        if len(ids) != N or min(ids) < 0 or max(ids) >= VOCAB:
            raise ValueError("invalid fixed T8 IDs")
        write(d / "t8.ids", "".join(f"{i}\n" for i in ids))
        print("T8 IDs 128")
    elif args.action == "compare8":
        score({k: d / ("t8." + name) for k, name in (("cpu", "cpu"), ("cuda", "cuda"), ("strata", args.source))},
              list(map(int, (d / "t8.ids").read_text().split())), d / ("kl-" + args.source + ".json"))
    else:
        tok, template = tokenizer(args.source)
        ids = fixture(tok, template)
        if args.action == "ids10":
            write(d / "t10.ids", "".join(f"{i}\n" for i in ids))
            print("T10 IDs 262016")
            return
        if ids != list(map(int, (d / "t10.ids").read_text().split())):
            raise ValueError("T10 prompt changed")
        answers = {}
        for arm in ("cuda", args.arm):
            out = list(map(int, (d / ("t10." + arm)).read_text().split()))
            if len(out) != N or min(out) < 0 or max(out) >= VOCAB:
                raise ValueError("invalid T10 answer length or IDs")
            answers[arm] = codes(tok.decode(out[:out.index(2) if 2 in out else N]))
        if any(value != [f[2] for f in FACTS] for value in answers.values()):
            raise ValueError(f"T10 retrieval failed: {answers}")
        print("T10 three facts equal", answers)


if __name__ == "__main__":
    main()
