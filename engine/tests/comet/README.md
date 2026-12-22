# Native Comet on Linux

This opt-in Strata engine runs the original Comet-60B-A12B Q4_K_M GGUF directly. It targets Linux x86-64 with AVX2, FMA, F16C and NVIDIA Ada. Build on the host that will run it. The standalone executable has no llama.cpp or ggml runtime dependency.

## Build and run

From the engine directory, set B to an empty build directory, MODEL to the absolute GGUF path, CUDA_HOME to the CUDA toolkit and LOCK to the shared GPU lock. Use Ninja on PATH and a CUDA-compatible host compiler. For CUDA 13 on the test workstation use the following commands.

```bash
flock "$LOCK" nice -n 19 cmake -S . -B "$B" -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DSTRATA_ENABLE_CUDA=ON -DSTRATA_BUILD_COMET=ON -DSTRATA_BUILD_TESTS=ON \
  -DSTRATA_GEOMETRY=q4_lite -DCMAKE_CUDA_ARCHITECTURES=89 \
  -DCMAKE_CUDA_HOST_COMPILER=/usr/bin/g++-13 -DCMAKE_CUDA_COMPILER="$CUDA_HOME/bin/nvcc" \
  -DCUDAToolkit_ROOT="$CUDA_HOME"
flock "$LOCK" nice -n 19 cmake --build "$B" -j2 --target strata-comet comet-inspect comet-cpu-test comet-pipe-test comet-cuda-test comet-rollback comet-mamba-batch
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
* `--tile` groups 1 through 16 prompt positions on the original path and sets the diagnostic CLI trace width. The default is 1.
* `--prefill N` reserves a wider server tile on GPU 0. Choose 0 (default) or a value from `--tile` through 2048. At 2048 allow about 0.95 GiB extra device space [E], including both streaming buffers. Two additional pinned host buffers use about 124 MiB [C]. Server tiles with more than 16 rows group assignments by expert. With N at least 96, fewer than 96 remaining positions use compact expert batches up to 16 rows to avoid streaming most of the weights. The engine reads primary weights in place and streams each other selected expert once per layer per tile from the GGUF. It projects logits only for the final prompt position. Short tails retain the original placement. For a CLI trace, a nonzero value enables the same kernels at the smaller `--tile` width with all logits.
* `--batch-verify 1` batches the target checks of MTP proposals, by default keeping a recurrent snapshot at each possible rejection point. Requires `--mtp` and at least `--mtp` plus one prefill rows. Disabled by default. Verification still uses CPU and both configured GPU caches.
* `--warm-map 1` requests file-backed pages while loading the resident weights. The reader joins before readiness. It only starts if Linux reports enough available memory for the mapping and a 12 GiB reserve. This can move substantial latency into startup. Keep the default 0 when measuring without prefaulting.
* `--cache-mib` and `--peer-mib` budget packed expert weights on logical devices 0 and 1. Both default to zero, with all selected experts evaluated from the mapped file on CPU during decode. Keep RAM available for the file cache. A cold or evicted mapping can be much slower. Dense weights, K/V history and recurrent state also occupy device 0.
* `--kv-lend 1` lets device 0 use empty target K/V tails for extra experts beyond the fixed budgets. This is off by default and requires at least 4 MiB primary cache. The engine reclaims space before writes, including speculative tiles. A shorter prefix keeps reclaimed slots on CPU until the next complete reset. The draft K/V is separate. Check `loan_bytes` and cumulative `loan_upload_bytes` on stderr. Reloading after long requests costs host reads and transfers.
* `--routes FILE` records a block number and 22 selected expert IDs per row. Use a fresh private file. `--profile FILE` prefers frequently selected experts from an earlier recording at startup. Without a profile the engine allocates cyclically across layers. The placement is static unless retuning or lending is enabled. Counters on stderr report resident bytes, selected bytes and distinct requested bytes per tile, summed over all tiles. All three are logical GGUF sizes, also for experts served by the sparse host cache.
* `--retune N` permits up to N replacements per layer when the last prompt tile contains at least 256 positions. The default is 0 and the maximum is 128. It uses only selections in that tile. More frequently selected host experts can replace less frequent fixed residents in the same layer. Loans remain separate. The new placement persists across requests until process exit, including when a prefix is invalidated. This trades more transfers before the first token for potentially cheaper decode. Monitor `replacements` and `replacement_bytes` on stderr.
* `--mtp` enables 1 through 5 NextN proposals. The default is 0. Only target decisions are emitted. Rejected suffixes restore the corresponding scan and convolution state and hide uncommitted K/V rows.
* `--mtp-replay 1` requires `--batch-verify 1` and allows fixed depths 2 through 8. Store one recurrent state after the seed and the projected inputs needed for rollback. On rejection or a partial continuation, replay the accepted rows of each Mamba layer from that state. This saves snapshot memory and writes at the cost of extra work on partial acceptance. Disabled by default.
* `--mtp-auto 1` starts each request at the selected maximum of 2 through 5 proposals. Every 16 target evaluations it reduces depth by one below 70% accepted per computed proposal or increases it by one above 85%. At least one draft is requested when space permits. Log counters describe requested depths before context and length limits. Experimental, disabled by default.
* `--adapt N` permits up to N replacements per routed target layer on the primary every 32 decode windows (0 through 32, default 0). Requires server mode and a primary cache. Counts distinct experts in each target window, halves the scores after each update and skips gains of two or less. Stops replacing when the request allows fewer than 64 more tokens. Draft and loaned slots stay untouched. Counts restart on a new request. Completed replacements persist like prompt retuning. The native decode time includes these uploads. The `comet_adapt` log line reports their size and wall time.
* `--time-decode 1` logs per-request proposal and verification wall times to stderr in server mode. The proposal count includes rejected drafts. A cycle is one target evaluation, including its initial input and any speculative rows. `draft_host_bytes` and `verify_host_bytes` are logical: the full GGUF size of the distinct host experts per tile in each phase. The `comet_host_weights` line repeats them as `*_logical_bytes` and adds `*_touched_bytes`, the distinct weight bytes the host kernels load for those tiles. The two differ when the sparse cache serves an expert. Neither is memory traffic: repeated loads, CPU cache hits, prefetch and one-time packing are not included. Boundaries use the existing logits readbacks. Sampling, accepted-token bookkeeping and transport are outside these intervals. Asynchronous work may finish in a later interval. Disabled by default.
* `--reuse 1` is the server default. It keeps the last prompt boundary and the committed continuation in memory. An earlier edit causes a full reset. Use `--reuse 0` for repeated cold-prompt measurements.
* `--hold 1` enables negotiated `READY … stop hold` independently of layer reuse. The server can send `GEN … hold=N:ID …` to stop after N emitted tokens unless ID ended reasoning first. EOS and the completion limit still apply. The last emitted token becomes the first input of the continuation. A decode STOP preserves only committed history. An interrupted append can fall back to a matching prompt checkpoint. Off by default.
* The experimental server JSON setting `"comet_history": true` aligns the wrap-up with Comet's template and remembers noncanonical token splits for complete assistant segments. It requires an identical preceding token history, identical encoded text and the same closing marker. Entries are local to the service, bounded and cleared with prompt caches. This setting and `--hold` can change continuation logits. Run the completed-task comparison before enabling them in a shared profile.
* `--trace DIR` writes raw F32 activations to an existing directory. Use it only with public test inputs. Speculative traces may include rejected positions.

### Experimental prompt controls [C]

All switches below default to zero. The server requires at least 96 prefill rows. Use sm_80 or later for the Tensor Core paths. These change floating-point results, including the greedy answer in some cases. Keep an unmodified control and compare completed tasks before adopting a profile.

* `--tc-dense 1` uses Strata's INT8 prompt matrix product for Q4_K and Q6_K projections. Activations have FP32 scales. The build links a private copy of the native prompt library.
* `--tc-moe 1` groups up to sixteen routed assignments per expert job. Each job writes its results in original token and selection order.
* `--tc-attn 1` reads the existing Q8 K/V planes with causal 64-query tiles, FP16 matrix inputs and FP32 accumulation.
* `--ssd 1` uses cuBLAS and 128-row chunks for Mamba-2 at 256 or more positions. The recurrent state remains FP32. Short verification tiles use the original recurrence.
* `--time-prefill 1` reports primary-stream spans and worker counters on stderr. Packing, transfer and computation overlap. Use an uninstrumented run for latency and throughput.

With `--tc-moe 1`, `--layer-span N` groups whole prefill tiles into a section processed one layer at a time. N must be a multiple of the tile width, at least four tiles and at most 131072. The threshold is four tiles of **new** tokens after prefix reuse. Reserve at least 990 MiB plus 16 KiB per section row in the primary expert budget, allowing extra room for whole-slot rounding. The fixed primary arena temporarily holds one complete expert layer and the residuals. The K/V allocation and context limit do not change. Restoration uses current physical slots and runs before the usual final tile and retuning, including on interruption. The engine reports bytes and milliseconds on stderr. The measured first-token time includes this work. Layer reuse excludes route and activation traces.

For example, add the following arguments to a two-card server profile with the original GGUF, sufficient primary cache and `--ctx 262144`.

```text
--prefill 2048 --tc-dense 1 --tc-moe 1 --tc-attn 1 --ssd 1 --layer-span 131072
```

In this mode the server advertises `READY 262144 stop` at that capacity. Layer progress uses INFO because the engine can finish a layer before committing any new token. STOP unwinds the current request and sends ERR after restoration. A failed restore prevents further decoding with incomplete weights.

## Validation

The optional targets `comet-tensor-dense`, `comet-tensor-attention` and `comet-tensor-ssd` exercise projections with strides, partially filled attention tiles and recurrent continuation. The grouped expert comparison is in `comet-cuda-test`. With the layer profile and `--serve --mtp 3`, `comet-rollback` also tests restoration on a thrown exception. Run each under the shared lock. The test binary `comet-prompt-probe` reads one GEN line followed by whitespace-separated forced token IDs until EOF. Redirect stdout to a binary file. Use `python3 tests/comet/probe_compare.py base.bin candidate.bin` to compare logits on identical histories. A short logit comparison alone cannot establish task quality.

The GPU tests need the same shared lock as the engine. Run on a free machine and release the lock after each check. The replay compares greedy and seeded outputs across cold and warm starts. The rollback test deliberately rejects each proposal slot.

```bash
flock "$LOCK" "$B/src/comet/comet-cuda-test"
flock "$LOCK" "$B/src/comet/comet-rollback" --model "$MODEL" --mtp 3 --tokens 3149
flock "$LOCK" "$B/src/comet/comet-rollback" --model "$MODEL" --mtp 3 --tokens 3149 \
  --ctx 11451 --cache-mib 512 --kv-lend 1 --prefill 64 --batch-verify 1
flock "$LOCK" "$B/src/comet/comet-mamba-batch"
flock "$LOCK" "$B/src/comet/comet-rollback" --model "$MODEL" --mtp 8 --mtp-replay 1 --tokens 3149 \
  --ctx 11451 --cache-mib 512 --kv-lend 1 --prefill 64 --batch-verify 1
flock "$LOCK" python3 tests/comet/replay.py "$B/strata-comet" "$MODEL" --peer
flock "$LOCK" python3 tests/comet/prompt.py "$B/strata-comet" "$MODEL"
flock "$LOCK" python3 tests/comet/prompt.py "$B/strata-comet" "$MODEL" --retune
for kind in dense attention mamba; do
  flock "$LOCK" nice -n 19 "$CUDA_HOME/bin/nvcc" -ccbin g++-13 -arch=sm_89 -std=c++20 \
    -O3 --use_fast_math -Isrc/comet "tests/comet/${kind}_batch.cu" -o "$B/comet-$kind-batch"
  flock "$LOCK" "$B/comet-$kind-batch"
done
flock "$LOCK" env STRATA_TEST_COMET_EXE="$B/strata-comet" STRATA_TEST_COMET_GGUF="$MODEL" \
  python3 -m pytest -q ../terminal/serve/test_comet_live.py
```

The optional standalone oracle uses llama.cpp revision 39e074877 and its own shared libraries. Set L to that checkout. Use a fresh output directory per run. These commands exercise single-token arithmetic even for the prompt.

```bash
flock "$LOCK" nice -n 19 g++ -O2 -std=c++17 tests/comet/oracle.cpp -I"$L/include" -I"$L/ggml/include" \
    -L"$L/build-cuda13/bin" -lllama -lggml -lggml-base -o "$B/comet-oracle"
mkdir -p "$B/reference" "$B/native"
flock "$LOCK" env LD_LIBRARY_PATH="$L/build-cuda13/bin:$CUDA_HOME/lib64" \
    "$B/comet-oracle" "$MODEL" "$B/reference" 'def square(x): return' 6 > "$B/tokens"
flock "$LOCK" "$B/strata-comet" --model "$MODEL" --tokens 3149,12333,4790,4244,1850 \
    --generate 6 --trace "$B/native"
python3 tests/comet/compare.py "$B/reference" "$B/native" --rows "$(wc -l < "$B/tokens")" --exact
mkdir -p "$B/wide"
flock "$LOCK" "$B/strata-comet" --model "$MODEL" --tokens 3149,12333,4790,4244,1850 \
    --generate 6 --trace "$B/wide" --tile 4 --prefill 2048 --mtp 3 --batch-verify 1
python3 tests/comet/compare.py "$B/reference" "$B/wide" --rows "$(wc -l < "$B/tokens")" --exact
```

A dash in place of the oracle trace directory disables callbacks to check the normal fused reference. See attention.cu for independent packed attention checks. Testing a cache reader at full capacity does not establish end-to-end accuracy or throughput for a full-length prompt.
