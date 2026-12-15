# Native Comet on Linux

This opt-in Strata engine runs the original Comet-60B-A12B Q4_K_M GGUF directly. It targets Linux x86-64 with AVX2, FMA, F16C and NVIDIA Ada. Build on the host that will run it. The standalone executable has no llama.cpp or ggml runtime dependency.

## Build and run

From the engine directory, set B to an empty build directory, MODEL to the absolute GGUF path, CUDA_HOME to the CUDA toolkit and LOCK to the shared GPU lock. Use Ninja on PATH and a CUDA-compatible host compiler. For CUDA 13 on the test workstation use the following commands.

```bash
nice -n 19 cmake -S . -B "$B" -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DSTRATA_ENABLE_CUDA=ON -DSTRATA_BUILD_COMET=ON -DSTRATA_BUILD_TESTS=ON \
  -DSTRATA_GEOMETRY=q4_lite -DCMAKE_CUDA_ARCHITECTURES=89 \
  -DCMAKE_CUDA_HOST_COMPILER=/usr/bin/g++-13 -DCMAKE_CUDA_COMPILER="$CUDA_HOME/bin/nvcc" \
  -DCUDAToolkit_ROOT="$CUDA_HOME"
nice -n 19 cmake --build "$B" -j2 --target strata-comet comet-inspect comet-cpu-test comet-pipe-test comet-cuda-test comet-rollback
export OMP_NUM_THREADS=4
"$B/src/comet/comet-inspect" "$MODEL"
ctest --test-dir "$B" -R '^comet-' --output-on-failure
flock "$LOCK" "$B/strata-comet" --model "$MODEL" --tokens 3149,12333,4790,4244,1850 --generate 6
```

The example is the prompt `def square(x): return`. Output columns are position, input ID, greedy successor and its logit. The last prompt row predicts the first generated ID. The expected six IDs on the reference workstation are 2460, 1364, 2460, 1010, 3312, 3848 [M].

## Server profile

Set `arch` to `comet` in the existing server configuration. Supply absolute file names, including the executable and the GGUF. For example, save this as a local JSON file after adjusting paths and budgets.

```json
{
  "arch": "comet",
  "backend": "cuda",
  "model_name": "comet-60b-a12b",
  "exe": "/absolute/build/strata-comet",
  "gpu": [0, 1],
  "args": ["--model", "/absolute/Comet-60B-A12B-Q4_K_M.gguf",
           "--ctx", "262144", "--tile", "8", "--mtp", "3",
           "--cache-mib", "6912", "--peer-mib", "6144"]
}
```

```bash
flock "$LOCK" python3 ../terminal/serve/server.py --engine strata --config "$CONFIG" \
  --host 127.0.0.1 --port 0 --offline --ready-file "$B/comet-ready.json"
```

The ready file gives the assigned port. The server reads the tokenizer and chat template from the GGUF. Use the existing chat completions API. Text requests run one at a time. Thinking can be disabled with `chat_template_kwargs.enable_thinking=false`. The engine supports temperature, top-k, top-p, min-p and seed. Cancellation drains the active request. Vision, log probabilities, penalties, parallel sequences and persistent disk sessions are outside this path.

### Controls [C]

* `--ctx` sets capacity from 1 through 262144. The default is 512.
* `--tile` groups 1 through 16 prompt positions to reuse expert rows. The default is 1. Dense projections keep single-token arithmetic.
* `--cache-mib` and `--peer-mib` budget packed expert weights on logical devices 0 and 1. Both default to zero, with all selected experts evaluated from the mapped file on CPU. Keep RAM available for the file cache. A cold or evicted mapping can be much slower. Dense weights, K/V history and recurrent state also occupy device 0.
* `--kv-lend 1` lets device 0 use empty target K/V tails for extra experts beyond the fixed budgets. This is off by default and requires at least 4 MiB primary cache. The engine reclaims space before writes, including speculative tiles. A shorter prefix keeps reclaimed slots on CPU until the next complete reset. The draft K/V is separate. Check `loan_bytes` and cumulative `loan_upload_bytes` on stderr. Reloading after long requests costs host reads and transfers.
* `--routes FILE` records a block number and 22 selected expert IDs per row. Use a fresh private file. `--profile FILE` prefers frequently selected experts from an earlier recording at startup. Without a profile the engine allocates cyclically across layers. The placement is static. Counters on stderr report resident bytes, selected bytes and distinct requested bytes per tile, summed over all tiles.
* `--mtp` enables 1 through 3 NextN proposals. The default is 0. Only target decisions are emitted. Rejected suffixes restore the corresponding scan and convolution state and hide uncommitted K/V rows.
* `--reuse 1` is the server default. It keeps the last prompt boundary and the committed continuation in memory. An earlier edit causes a full reset. Use `--reuse 0` for repeated cold-prompt measurements.
* `--trace DIR` writes raw F32 activations to an existing directory. Use it only with public test inputs. Speculative traces may include rejected positions.

## Validation

The GPU tests need the same shared lock as the engine. Run on a free machine and release the lock after each check. The replay compares greedy and seeded outputs across cold and warm starts. The rollback test deliberately rejects each proposal slot.

```bash
flock "$LOCK" "$B/src/comet/comet-cuda-test"
flock "$LOCK" "$B/src/comet/comet-rollback" --model "$MODEL" --mtp 3 --tokens 3149
flock "$LOCK" "$B/src/comet/comet-rollback" --model "$MODEL" --mtp 3 --tokens 3149 \
  --ctx 11451 --cache-mib 512 --kv-lend 1
flock "$LOCK" python3 tests/comet/replay.py "$B/strata-comet" "$MODEL" --peer
flock "$LOCK" env STRATA_TEST_COMET_EXE="$B/strata-comet" STRATA_TEST_COMET_GGUF="$MODEL" \
  python3 -m pytest -q ../terminal/serve/test_comet_live.py
```

The optional standalone oracle uses llama.cpp revision 39e074877 and its own shared libraries. Set L to that checkout. Use a fresh output directory per run. These commands exercise single-token arithmetic even for the prompt.

```bash
nice -n 19 g++ -O2 -std=c++17 tests/comet/oracle.cpp -I"$L/include" -I"$L/ggml/include" \
    -L"$L/build-cuda13/bin" -lllama -lggml -lggml-base -o "$B/comet-oracle"
mkdir -p "$B/reference" "$B/native"
flock "$LOCK" env LD_LIBRARY_PATH="$L/build-cuda13/bin:$CUDA_HOME/lib64" \
    "$B/comet-oracle" "$MODEL" "$B/reference" 'def square(x): return' 6 > "$B/tokens"
flock "$LOCK" "$B/strata-comet" --model "$MODEL" --tokens 3149,12333,4790,4244,1850 \
    --generate 6 --trace "$B/native"
python3 tests/comet/compare.py "$B/reference" "$B/native" --rows "$(wc -l < "$B/tokens")" --exact
```

A dash in place of the oracle trace directory disables callbacks to check the normal fused reference. See attention.cu for independent packed attention checks. Testing a cache reader at full capacity does not establish end-to-end accuracy or throughput for a full-length prompt.
