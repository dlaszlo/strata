"""Opt-in real model test. Run with the shared GPU lock held."""
import argparse
import subprocess


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("engine")
    parser.add_argument("model")
    parser.add_argument("--peer", action="store_true")
    args = parser.parse_args()
    prompt = "3149,12333,4790,4244,1850"
    continuation = [2460, 1364, 2460, 1010, 3312, 3848]
    commands = [
        f"GEN 6 {prompt}",
        f"GEN 6 {prompt}",
        f"GEN 1 {prompt},2460,1364,2460,1010,3312",
        f"GEN 1 {prompt},2460,1364,2460,1010,3312,3848",
        f"GEN 6 {prompt}",
        f"GEN 6 temperature=0.85 top_p=0.9 seed=42 {prompt}",
        f"GEN 6 temperature=0.85 top_p=0.9 seed=42 {prompt}",
    ]
    outputs = []
    for depth, reuse, tile in [(0, 0, 1), (3, 1, 4)]:
        cmd = [args.engine, "--serve", "--model", args.model, "--ctx", "128",
               "--mtp", str(depth), "--tile", str(tile), "--reuse", str(reuse)]
        if args.peer and depth:
            cmd += ["--cache-mib", "512", "--peer-mib", "512"]
        run = subprocess.run(cmd, text=True, capture_output=True, timeout=75,
                             input="\n".join(commands + ["QUIT", ""]))
        if run.returncode:
            raise RuntimeError(run.stderr)
        tokens, groups, hits = [], [], []
        for line in run.stdout.splitlines():
            if line.startswith("T "):
                tokens.append(int(line.split()[1]))
            if line.startswith("ERR"):
                raise RuntimeError(line)
            if line.startswith("DONE"):
                hits.append(int(line.split()[8]))
                groups.append(tokens)
                tokens = []
        assert len(groups) == len(commands)
        assert groups[0] == groups[1] == groups[4] == continuation
        assert groups[2] == continuation[-1:]
        assert groups[5] == groups[6]
        assert hits == ([0, 5, 5, 10, 0, 5, 5] if reuse else [0]*len(commands)), hits
        outputs.append(groups)
    assert outputs[0] == outputs[1], outputs
    print("Exact greedy and seeded replay across prompt edits, repeat and extension")


if __name__ == "__main__":
    main()
