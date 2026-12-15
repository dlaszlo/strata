# Comet numerical checks

Build the opt-in engine with STRATA_ENABLE_CUDA, STRATA_BUILD_COMET and STRATA_BUILD_TESTS enabled on Linux x86-64. Use sm_89 on the Ada workstation and compile for its host CPU. The standalone oracle below uses llama.cpp revision 39e074877 and its own shared libraries. Keep them out of the Strata build.

Run from the engine directory with absolute paths in L (reference checkout), B (Strata build), MODEL (original Q4_K_M file), LOCK (shared GPU lock). Use a new output directory per run. These commands exercise single-token arithmetic throughout, including prompt ingestion.

```bash
nice -n 19 g++ -O2 -std=c++17 tests/comet/oracle.cpp -I"$L/include" -I"$L/ggml/include" \
    -L"$L/build-cuda13/bin" -lllama -lggml -lggml-base -o "$B/comet-oracle"
mkdir -p "$B/reference" "$B/native"
flock "$LOCK" env LD_LIBRARY_PATH="$L/build-cuda13/bin:$CUDA_HOME/lib64" \
    "$B/comet-oracle" "$MODEL" "$B/reference" 'def square(x): return' 6 > "$B/tokens"
ids=$(cut -d' ' -f2 "$B/tokens" | paste -sd,)
flock "$LOCK" "$B/strata-comet" --model "$MODEL" --tokens "$ids" --trace "$B/native"
python3 tests/comet/compare.py "$B/reference" "$B/native" --rows "$(wc -l < "$B/tokens")" --blocks 1 --exact
```

Oracle columns are position, input ID, greedy successor and its logit. A dash in place of its trace directory disables callbacks to check the normal fused reference. Trace files contain raw local F32 activations. Never publish them or capture private prompts.
