"""Compare complete float rows emitted by the two Comet executables."""
import argparse
from pathlib import Path
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--rows", type=int, required=True)
    parser.add_argument("--blocks", type=int, default=88)
    parser.add_argument("--exact", action="store_true")
    args = parser.parse_args()
    if args.rows < 1 or not 1 <= args.blocks <= 88:
        parser.error("invalid row or block count")
    failed = False
    for i in range(args.rows):
        names = [f"nemotron_h_block_out-{j}" for j in range(args.blocks)]
        if args.blocks == 88:
            names += ["result_norm", "logits"]
        first = None
        worst = (0, "")
        for name in names:
            a, b = [np.fromfile(path / f"{i}.{name}", dtype="<f4")
                    for path in (args.reference, args.candidate)]
            if a.size != (131072 if name == "logits" else 4096) or a.shape != b.shape:
                raise ValueError(f"invalid shape in row {i} {name}")
            if not np.isfinite(a).all() or not np.isfinite(b).all():
                raise ValueError(f"nonfinite row {i} {name}")
            if a.tobytes() != b.tobytes():
                first = first or name
                failed |= args.exact
            rel = np.linalg.norm(a-b) / max(np.linalg.norm(a), 1e-30)
            worst = max(worst, (float(rel), name))
            if name == "logits":
                failed |= a.argmax() != b.argmax()
                print(f"{i} greedy {a.argmax()} vs {b.argmax()} max logit delta {abs(a-b).max():.7g}")
        print(f"{i} first difference {first}, worst relative L2 {worst[0]:.7g} at {worst[1]}")
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
