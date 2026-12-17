"""Optional server prefill audit. Hold the GPU lock while running this script."""
import argparse
from pathlib import Path
import subprocess
import tempfile


def serve(engine, model, route_path, commands, batch, depth, retune):
    args = [engine, "--model", model, "--serve", "--ctx", "262144",
            "--tile", "8", "--prefill", str(batch), "--mtp", str(depth),
            "--cache-mib", "512", "--peer-mib", "512", "--kv-lend", "1",
            "--routes", str(route_path)]
    if batch and depth:
        args += ["--batch-verify", "1"]
    if batch and retune:
        args += ["--retune", "32"]
    proc = subprocess.run(args, text=True, capture_output=True, timeout=160,
                          input="\n".join(commands + ["QUIT", ""]))
    if proc.returncode:
        raise RuntimeError(proc.stderr)
    tokens, groups, hits = [], [], []
    for line in proc.stdout.splitlines():
        if line.startswith("T "):
            tokens.append(int(line.split()[1]))
        if line.startswith("ERR"):
            raise RuntimeError(line)
        if line.startswith("DONE"):
            hits.append(int(line.split()[8]))
            groups.append(tokens)
            tokens = []
    assert len(groups) == len(commands)
    expected = [0, 34, 34, 0, 0]
    if retune:
        expected += [0, 0, 0]
    assert hits == expected, hits
    assert groups[0] == groups[1]
    if batch:
        assert "prompt_slots=" in proc.stderr and "prompt_slots=0 " not in proc.stderr
        if retune:
            assert "replacements=" in proc.stderr and "replacements=0 " not in proc.stderr
    # Tile sizes affect block order. Each block still sees the same sequence
    # of selected expert IDs, including evaluated but rejected MTP proposals.
    by_block = {}
    for line in route_path.read_text().splitlines():
        block, *row = map(int, line.split())
        assert len(row) == len(set(row)) == 22
        by_block.setdefault(block, []).append(row)
    return groups, by_block


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("engine")
    parser.add_argument("model")
    parser.add_argument("--depth", type=int, default=3, choices=(0, 1, 2, 3))
    parser.add_argument("--retune", action="store_true")
    args = parser.parse_args()
    prompt = ("10,25708,1010,11,1010,10,3263,1010,18746,1925,17616,3110,2342,1046,"
              "13516,1261,2951,67309,1317,12333,3387,3199,3584,1307,41537,1046,11,"
              "1010,10,1503,19464,1010,12,13")
    commands = [
        f"GEN 24 {prompt}",
        f"GEN 24 {prompt}",
        f"GEN 5 temperature=0.85 top_p=0.9 seed=42 {prompt},{prompt}",
        f"GEN 5 3149,{prompt}",
        f"GEN 3 {prompt},1010,12,13",
    ]
    if args.retune:
        long_prompt = ",".join([prompt] * 8)
        # Two different cold starts retune the same fixed slots. The last
        # short request reuses those slots without any more replacements.
        commands += [f"GEN 5 3149,{long_prompt}", f"GEN 5 {long_prompt}", commands[0]]
    with tempfile.TemporaryDirectory() as tmp:
        def run(batch):
            path = Path(tmp) / f"routes-{batch}"
            return serve(args.engine, args.model, path, commands, batch, args.depth, args.retune)
        reference = run(0)
        # 34 = two wide tiles. 35 and 37 also exercise a scalar tail.
        assert run(512 if args.retune else 17) == reference
    print("Prompt selections and greedy/seeded outputs agree across tiles, reuse and edits")


if __name__ == "__main__":
    main()
