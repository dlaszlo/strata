"""Compare rows conditioned on the same tokens. This is a diagnostic only."""
import argparse
import array
import json
import math
import struct

VOCAB = 131072


def read_exact(file, n):
    chunk = file.read(n)
    if len(chunk) != n:
        raise ValueError(f"{file.name} truncated")
    return chunk


def inputs(file):
    n, m = struct.unpack("=ii", read_exact(file, 8))
    if n < 1 or m < 0 or n + m > 262144:
        raise ValueError(f"{file.name} invalid header")
    return n, m, read_exact(file, 4 * (n + m))


def logits(file):
    values = array.array("f", read_exact(file, VOCAB * 4))
    if not all(map(math.isfinite, values)):
        raise ValueError(f"{file.name} non-finite logits")
    return values


def compare(base, candidate):
    with open(base, "rb") as a, open(candidate, "rb") as b:
        n, m, tokens = inputs(a)
        if (n, m, tokens) != inputs(b):
            raise ValueError("different token histories")
        kl, changes, max_delta, different = [], [], 0., 0
        for row in range(m + 1):
            x, y = logits(a), logits(b)
            best_x, best_y = max(x), max(y)
            if x.index(best_x) != y.index(best_y):
                changes.append(row)
            different += int(x.tobytes() != y.tobytes())
            max_delta = max(max_delta, max(abs(i-j) for i, j in zip(x, y)))
            zx = math.fsum(math.exp(v-best_x) for v in x)
            zy = math.fsum(math.exp(v-best_y) for v in y)
            shift = best_y - best_x + math.log(zy/zx)
            kl.append(shift + math.fsum(math.exp(i-best_x)*(i-j) for i, j in zip(x, y))/zx)
        if a.read(1) or b.read(1):
            raise ValueError("unexpected extra rows")
    return dict(prompt=n, rows=len(kl), differing_rows=different, top1_changes=changes,
                kl_nats_mean=math.fsum(kl)/len(kl), kl_nats_max=max(kl), max_logit_delta=max_delta)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base")
    parser.add_argument("candidate")
    args = parser.parse_args()
    print(json.dumps(compare(args.base, args.candidate), allow_nan=False))
