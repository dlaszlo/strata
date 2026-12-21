# Install Mistral 5 Nano and Comet on Ubuntu 26.04 LTS with Strata

Build the CUDA engines in [dlaszlo/strata](https://github.com/dlaszlo/strata) and run a local
OpenAI-compatible chat API on one or two NVIDIA GPUs. This guide covers **Mistral 5 Nano
Preview (NemoChonk 95B-A7B)** and **Comet 60B-A12B**.

Use this fork's current `main` branch. For Nano, build the native
[`strata-nemochonk` engine](../engine/src/nemochonk/) and set `arch` to
`nemochonk`. Clients still send `mistral-5-nano` as the model ID.

| Model | Input | Build target | API model ID |
| --- | --- | --- | --- |
| [Nano](#nano) | Mistral SafeTensors → BF16/MXFP4 GGUF | `strata-nemochonk` | `mistral-5-nano` |
| [Comet](#comet) | Ready-to-use Q4_K_M GGUF | `strata-comet` | `comet-60b-a12b` |

**First run.** [Prepare Ubuntu](#prepare-ubuntu), [build your engine](#build-the-engines),
then follow **one** model section and [send a test request](#test-the-api).
[llama-swap](#optional-llama-swap) is useful once both servers work independently.

## Prepare Ubuntu

Use Bash on Ubuntu 26.04 LTS, x86-64. Build on the machine that will run inference.
Comet tunes CPU code for the build host. Nano requires AVX2, FMA and F16C.
Use NVIDIA GPUs with compute capability 8.0 or newer for these examples.

### System packages and driver

```bash
sudo apt update
sudo apt install ca-certificates curl git build-essential cmake ninja-build \
  binutils pkg-config gcc-13 g++-13 python3 python3-venv pipx ubuntu-drivers-common
```

If `nvidia-smi` already lists your GPUs and the driver supports your CUDA toolkit, keep it.
Otherwise install the [driver recommended by Ubuntu](https://documentation.ubuntu.com/release-notes/26.04/summary-for-lts-users/)
and reboot before continuing.

```bash
sudo ubuntu-drivers install --recommended
```

Check the GPU indices, free VRAM, available system RAM and free disk space.

```bash
nvidia-smi --query-gpu=index,name,memory.free,compute_cap --format=csv
free -h
df -h .
```

Use a fast local SSD if possible. Nano's original files and converted GGUF together
take about **121.4 GB**. Allow extra space for the toolchain, packages and temporary files.
Check the license on each model page before downloading.

### Clone the fork and prepare Python

Install [uv](https://docs.astral.sh/uv/getting-started/installation/) if `uv` and `uvx`
are missing. Run the remaining development commands as your regular user.

```bash
pipx install uv
export PATH="$(pipx environment --value PIPX_BIN_DIR):$PATH"
uv --version
uvx --version
```

Run the following in a writable directory on the drive you chose. If you already have
this fork, start from its root and reuse your working environment.

```bash
git clone --branch main https://github.com/dlaszlo/strata.git
cd strata
git rev-parse --short HEAD
uv venv --relocatable --seed --python 3.12 terminal/.venv
```

Keep the checkout root as your working directory for all commands, including those in
a second terminal.

**Upgrading an existing Nano setup.** You can reuse the BF16/MXFP4 GGUF made
with the converter below, its matching `tekken.json` and any extracted
`vision.safetensors`. Rebuild the native target and
[replace the Nano config](#choose-a-nano-configuration). Leave the old engine's
flags, expert profiles and checkpoint files out of the new configuration.

### CUDA Toolkit

The CUDA version in `nvidia-smi` describes driver support. Check `nvcc --version`
to see which compiler is installed. If you already have a compatible toolkit, skip the
package installation and select that toolkit.

For a new installation, these commands use the [NVIDIA repository for Ubuntu 26.04](https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2604/x86_64/)
and CUDA 13.3. See the [CUDA installation guide](https://docs.nvidia.com/cuda/cuda-installation-guide-linux/)
for driver and compiler compatibility.

```bash
mkdir -p build-cuda
curl -fL https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2604/x86_64/cuda-keyring_1.1-1_all.deb \
  -o build-cuda/cuda-keyring.deb
sudo dpkg -i build-cuda/cuda-keyring.deb
sudo apt update
sudo apt install cuda-toolkit-13-3
```

For the package above, find the toolkit through `dpkg-query`. Repeat this block in
a new shell when needed. For an existing installation, use its own `CUDA_HOME` and
put its `bin` directory first on `PATH`. Check that `nvcc` and `ptxas` come from the same
toolkit. Select a compatible host compiler before running CMake for the first time.

```bash
nvcc_file=$(dpkg-query -L cuda-nvcc-13-3 | grep '/bin/nvcc$' | head -n 1)
if test -x "$nvcc_file"; then
  export CUDA_HOME="$(dirname "$(dirname "$nvcc_file")")"
  export PATH="$CUDA_HOME/bin:$PATH"
  export LD_LIBRARY_PATH="$CUDA_HOME/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
fi
export CC="$(command -v gcc-13)" CXX="$(command -v g++-13)"
export CUDAHOSTCXX="$(command -v g++-13)"
command -v nvcc
command -v ptxas
nvcc --version
"$CUDAHOSTCXX" --version
```

## Build the engines

Check for CMake 3.24 or newer, Ninja, and the required CPU flags. Install the HTTP
server's dependencies in the local Python environment.

```bash
cmake --version
ninja --version
LC_ALL=C lscpu | grep '^Flags:'
uv pip install --python terminal/.venv/bin/python -r terminal/requirements.txt
```

Configure once for both engines. The default `native` setting targets the
GPUs visible during configuration.
For a build without visible GPUs, set `CUDAARCHS` first. For example, compute
capabilities 8.6 and 8.9 correspond to `export CUDAARCHS='86;89'`.

```bash
cuda_bin=$(dirname "$(readlink -f "$(command -v nvcc)")")
cmake -S engine -B build-cuda -G Ninja \
  -DCMAKE_CUDA_COMPILER="$(command -v nvcc)" \
  -DCUDAToolkit_ROOT="${CUDA_HOME:-$(dirname "$cuda_bin")}" \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES="${CUDAARCHS:-native}" \
  -DCMAKE_BUILD_WITH_INSTALL_RPATH=ON -DCMAKE_INSTALL_RPATH='$ORIGIN' \
  -DCMAKE_INSTALL_RPATH_USE_LINK_PATH=OFF \
  -DCMAKE_CXX_FLAGS="-ffile-prefix-map=$PWD/engine=engine" \
  -DCMAKE_CUDA_FLAGS="-Xcompiler=-ffile-prefix-map=$PWD/engine=engine" \
  -DSTRATA_ENABLE_CUDA=ON -DSTRATA_GEOMETRY=q4_lite \
  -DSTRATA_BUILD_NEMOCHONK=ON -DSTRATA_BUILD_NANO=OFF \
  -DSTRATA_BUILD_COMET=ON -DSTRATA_BUILD_INKLING=OFF \
  -DSTRATA_BUILD_INKLING2=OFF -DSTRATA_BUILD_TESTS=OFF
```

Run just the build command for your model, or both for llama-swap.

```bash
# Mistral 5 Nano
cmake --build build-cuda --target strata-nemochonk --parallel 2

# Comet
cmake --build build-cuda --target strata-comet --parallel 2
```

Check your executable. For Comet, set `exe=build-cuda/strata-comet` on the first line.

```bash
exe=build-cuda/nemochonk/strata-nemochonk
readelf -d "$exe" | grep -E 'NEEDED|RPATH|RUNPATH'
ldd "$exe"
```

The expected RUNPATH is `$ORIGIN`. Resolve any `not found` lines from `ldd` before
starting the server. If CUDA libraries are missing, check `CUDA_HOME` and
`LD_LIBRARY_PATH` in the shell that will run the server.

## Nano

### Download NemoChonk and convert to GGUF

Download [mistralai/NemoChonk-Nano-95B-A7B-Preview](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview)
at the revision below. If the repository requires access, accept the terms on the model
page and use `uvx --from huggingface-hub hf auth login` first. The [Hugging Face CLI](https://huggingface.co/docs/huggingface_hub/guides/cli)
downloads about 63.3 GB. Keep the four shards, index, `params.json` and `tekken.json` together.

```bash
mkdir -p models/nano
uvx --from huggingface-hub hf download mistralai/NemoChonk-Nano-95B-A7B-Preview \
  --revision 734979ee6f2e51b194a223139ce58b00f7a6dde2 \
  --local-dir models/nano/source
```

<details>
<summary>Verify the seven conversion inputs with SHA-256</summary>

```bash
(
  cd models/nano/source || exit 1
  sha256sum -c - <<'SUMS'
f7a6ffbcbe96242076b318ede8d13e9e38564722a32408d8518a8120ba25ba3e  consolidated-00001-of-00004.safetensors
6b7d762f3d42c0814af95b8072eeb80cf6fdf84bce5a11872cc76d8d7b5f156e  consolidated-00002-of-00004.safetensors
c223213ae9037270e62d21d140c9df7dea0811c7f7cd5586b2cb1eeb59e3e1c5  consolidated-00003-of-00004.safetensors
259048d286b6ba23b26c9664336be73976a7d9f296ac975420152c9a26b5bf54  consolidated-00004-of-00004.safetensors
9e0350894488e0523c593261ce9a952fb89ef2c8b086ad75cba7943c848bd36c  consolidated.safetensors.index.json
71eac6d54e6636845b090254b840e7950992e0be5ff4a0fe0ef5e8fa03b4a297  params.json
27aeaa4a09f008272de4fb4636d39e11822ac0fe6b6c7431344a191d8f1bb70c  tekken.json
SUMS
)
```

If a check fails, repair the download before converting.

</details>

Use the [NemoChonk converter in llama.cpp b13456](https://github.com/ggml-org/llama.cpp/blob/b13456/conversion/nemochonk.py)
in a separate Python environment. Conversion runs on the CPU. Only the Python converter
is needed, so you can skip compiling llama.cpp.

```bash
git clone --depth 1 --branch b13456 https://github.com/ggml-org/llama.cpp.git build-cuda/llama.cpp
git -C build-cuda/llama.cpp rev-parse HEAD
# Expected revision: 4474dd242ba8c8ff7fd4a0bcf3151d9defdfdda1
uv venv --relocatable --python 3.12 build-cuda/converter
py=build-cuda/converter/bin/python
uv pip install --python "$py" --index-url https://download.pytorch.org/whl/cpu 'torch==2.11.0'
uv pip install --python "$py" 'transformers==4.57.6' 'numpy==2.2.6' \
  'sentencepiece>=0.1.98,<0.3' 'protobuf>=4.21,<5' \
  'mistral-common[image]==1.13.1' pyyaml tqdm requests
```

Leave room for the output and temporary files. A practical allowance after downloading
the source weights is 73 GB of free disk and 22 GiB of available RAM. Use a new output
filename if you already have a GGUF you want to keep.

```bash
CUDA_VISIBLE_DEVICES="" HF_HUB_OFFLINE=1 \
  build-cuda/converter/bin/python build-cuda/llama.cpp/convert_hf_to_gguf.py \
  models/nano/source --mistral-format --outtype bf16 --no-mtp \
  --outfile models/nano/nano-bf16-mxfp4.gguf

stat -c '%s bytes' models/nano/nano-bf16-mxfp4.gguf
sha256sum models/nano/nano-bf16-mxfp4.gguf
```

The large shared matrices stay BF16 and the routed expert weights retain MXFP4.
Some small tensors use F32. `--no-mtp` omits the multi-token prediction head.
Expect a GGUF of about 58 GB.

### Choose a Nano configuration

**Prepare the tokenizer even if you already have the GGUF.** Put the matching
`tekken.json` beside the GGUF. Skip the copy if it is already there.

```bash
cp models/nano/source/tekken.json models/nano/tekken.json
```

On first start the [server](../terminal/serve/server.py) builds
`build-cuda/nano-tokenizer` from that file and the
[bundled NemoChonk template](../terminal/data/nemochonk-chat_template.jinja).
Use a fresh tokenizer directory if you change model revisions.

Start with the [single GPU config](#single-gpu). For a 16 GB + 8 GB pair,
also apply the [two GPU change](#two-gpus) before starting the server.
Both examples use a 32,768-token context. Plan for **64 GiB of system RAM**
and check available memory first. The native engine loads the experts that
do not fit in VRAM into system RAM. A single GPU leaves more work for the CPU.

### Single GPU

For one 16 GB card, set `gpu` to its index in a one-element list. Keep
`--gpu-ids` at `0` because the server exposes only that card. Back up
any local edits before replacing `build-cuda/nano.json`.

```bash
cat > build-cuda/nano.json <<'JSON'
{
  "arch": "nemochonk",
  "backend": "cuda",
  "model_name": "mistral-5-nano",
  "exe": "build-cuda/nemochonk/strata-nemochonk",
  "tokenizer": "build-cuda/nano-tokenizer",
  "log": "build-cuda/nano-engine.log",
  "gpu": [0],
  "gpu_order": "as_given",
  "parallel": 1,
  "fit_max_tokens": true,
  "args": [
    "--model", "models/nano/nano-bf16-mxfp4.gguf",
    "--gpu-ids", "0",
    "--peer-auto", "0",
    "--ctx", "32768",
    "--chunk", "256",
    "--kv", "bf16",
    "--elastic", "0",
    "--promote", "0",
    "--mtp", "0",
    "--lookup", "0",
    "--expert-profile", "off",
    "--reuse-load-buffers",
    "--deterministic"
  ]
}
JSON
```

This configuration needs no expert profile. It enables deterministic execution
so you can add [screenshots](#optional-cpu-screenshots) or
[prompt checkpoints](#optional-nano-checkpoints) later. For text only on one
card, you can now [start Nano](#start-nano).

### Two GPUs

Put the larger GPU first. The server exposes the two cards to the engine in
the order given by `gpu`. For example, if the 16 GB card has index 1 and the
8 GB card index 0, use `[1, 0]` below. The engine still sees the primary as
device 0 and the peer as device 1.

```bash
terminal/.venv/bin/python - <<'PY'
import json
from pathlib import Path
path = Path("build-cuda/nano.json")
cfg = json.loads(path.read_text())
assert "--peer-device" not in cfg["args"], "Peer already configured"
cfg["gpu"] = [0, 1]
cfg["args"].extend(["--peer-device", "1", "--peer-direct", "1"])
path.write_text(json.dumps(cfg, indent=2) + "\n")
PY
```

Keep `--gpu-ids` set to `0`. The primary holds the dense layers and attention
history. The peer holds additional experts. The first log line can say
`on 1 GPU(s)` because it counts the primary. After startup, check for both
`GPU 0` and `Peer GPU 1` and their respective `slots/MoE` counts.

```bash
grep 'slots/MoE' build-cuda/nano-engine.log | tail -n 2
```

### Optional native expert profile

The engine can use routing counts from a representative workload to put
frequently used experts on the GPUs. To collect a profile, start from either
text configuration above, before adding screenshots, fixed slots or checkpoints.

1. In `args`, replace the `off` value after `--expert-profile` with
   `build-cuda/nano.eprof`. Remove `"--deterministic"` and adjust the comma.
2. [Start Nano](#start-nano), send several typical requests and wait for the
   last reply. Stop the server with Ctrl+C and check that `build-cuda/nano.eprof`
   exists. The engine writes the counts on clean shutdown.
3. Add `"--deterministic"` back to `args`, keeping the profile path. On the next
   start, look for `eprof=1` in `build-cuda/nano-engine.log`. Deterministic mode
   reads the profile without updating it.

### Optional CPU screenshots

Use this step with any of the Nano configurations above. The GGUF holds the language
model. Extract the separate BF16 image encoder and adapter once from the same
original checkpoint. Allow another 3.34 GB on disk and several GiB of RAM while
processing a picture. The helper uses the conversion environment and runs on CPU.

```bash
py=build-cuda/converter/bin/python
uv pip install --python "$py" safetensors Pillow
"$py" -I -B terminal/tools/nano_vision.py extract \
  --source models/nano/source --output models/nano/vision.safetensors
"$py" -I -B terminal/tools/nano_vision.py check --weights models/nano/vision.safetensors
```

Run the following command to add `nano_vision` to the chosen configuration.
The server keeps the same tokenizer, chat template and reasoning defaults.

```bash
terminal/.venv/bin/python - <<'PY'
import json
from pathlib import Path
path = Path("build-cuda/nano.json")
cfg = json.loads(path.read_text())
cfg["nano_vision"] = {
    "weights": "models/nano/vision.safetensors",
    "python": "build-cuda/converter/bin/python",
    "threads": 4,
    "max_edge": 448
}
path.write_text(json.dumps(cfg, indent=2) + "\n")
PY
```

A larger `max_edge` can help with small text. The range is 28 to 1540 pixels.
Larger images take more CPU time and context space. The 8192 image vector limit
applies to the entire prompt, including earlier turns. Each 28 × 28 region of the
resized image uses one vector. Reduce `max_edge` or start a fresh conversation
if the prompt exceeds this limit. Remove `nano_vision` to serve text only.

The server reuses up to 16 encoded pictures (96 MiB in total) in memory.
Restarting the server clears this cache.

### Optional Nano checkpoints

For one conversation that switches models with [llama-swap](#optional-llama-swap),
Nano can save a matching part of the prompt at clean shutdown. This is off
by default. Use a private directory on a local Linux filesystem that supports
`O_TMPFILE`. Run this once per conversation, before starting the server.

```bash
terminal/.venv/bin/python - <<'PY'
import json, tempfile
from pathlib import Path
path = Path("build-cuda/nano.json")
cfg = json.loads(path.read_text())
assert "--park" not in cfg["args"], "A checkpoint path is already configured"
folder = tempfile.mkdtemp(prefix="nano-session-", dir=path.parent.resolve())
state = Path(folder).relative_to(Path.cwd())
cfg["args"].extend(["--park", str(state / "prompt.ncp")])
path.write_text(json.dumps(cfg, indent=2) + "\n")
print("Private session directory:", state)
PY
```

Keep the same config across switches and send the full conversation each time.
Nano still loads its weights. It checks the engine settings, expert placement,
prompt tokens and any image rows before restoring a checkpoint. It reads the
remaining prompt normally. An incompatible checkpoint causes a fresh prompt read.
To reuse CPU image projections too, set `"session_cache": true` inside
`nano_vision` while `--park` is enabled.

**The files contain sensitive, unencrypted data.** Allow about 10 KiB per
saved token plus fixed state and image data. After the conversation ends, stop
the servers, remove `--park` and its path from `args`, remove `session_cache`
if set, and delete the printed session directory. See
[native checkpoints](NEMOCHONK_NATIVE_STATE.md) for placement, recovery and
launcher-managed sessions.

### Start Nano

```bash
terminal/.venv/bin/python -B terminal/serve/server.py \
  --engine strata --config build-cuda/nano.json \
  --host 127.0.0.1 --port 8080 --offline --strict-model --no-api-key
```

Leave the server running and [test the API](#test-the-api) in another terminal.
The [server adapter](../terminal/serve/nemochonk_kind.py) prepares the arguments
for the [native engine](../engine/src/nemochonk/nc_main.cpp). The server adds
`--serve` automatically and enables `--image-rows` when `nano_vision` is set.

### Test a screenshot

With `nano_vision` configured, try this from the checkout root in a second terminal.
The test uses the same OpenAI-compatible endpoint as text chat. The expected code
in the bundled image is **4217**. To use your own screenshot, change the PNG path.

```bash
terminal/.venv/bin/python - <<'PY'
import base64, json, urllib.request
from pathlib import Path

png = Path("terminal/tools/qwen35/pictures/code4217.png").read_bytes()
url = "data:image/png;base64," + base64.b64encode(png).decode()
content = [
    {"type": "image_url", "image_url": {"url": url}},
    {"type": "text", "text": "Read the code in the picture. Reply with just the four digits."},
]
body = {"model": "mistral-5-nano", "temperature": 0, "max_tokens": 300,
        "reasoning_effort": "low", "messages": [{"role": "user", "content": content}]}
request = urllib.request.Request("http://127.0.0.1:8080/v1/chat/completions",
                                 data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
with urllib.request.urlopen(request, timeout=360) as response:
    print(json.load(response)["choices"][0]["message"]["content"])
PY
```

### Tune Nano memory use

- **Context.** `--ctx` covers input and output together. Increase it only after
  checking free VRAM on the primary. With BF16 KV, 262,144 positions use about
  2.5 GiB for attention history alone.
- **GPU memory.** Expert placement adapts to free VRAM at startup. Add
  `"--vram-reserve-gb", "1"` to `args` to leave about 1 GiB per GPU for
  other applications. More reserved VRAM means more experts in host RAM.
- **Stable placement.** For repeatable comparisons or frequent model switches,
  read the resident slot counts from a successful start. Add
  `"--fixed-expert-slots", "N"` for one GPU or `"--fixed-expert-slots", "N,P"`
  for two, replacing N and P with primary and peer counts that leave headroom.
  The engine refuses counts that no longer fit.
- **CPU.** The worker count is automatic. To limit it, append a pair such as
  `"--cpu-threads", "4"` to `args`.

## Comet

### Download the Q4_K_M GGUF

Build `strata-comet` as described in [Build the engines](#build-the-engines).
Download [Felladrin's Comet 60B-A12B Q4_K_M](https://huggingface.co/Felladrin/gguf-Q4_K_M-Comet-60B-A12B)
and verify its checksum. Use the GGUF directly, including its tokenizer and MTP tensors.
The [Comet engine](../engine/src/comet/engine.cuh) expects a specific layout, so another
file with the same quantization label can fail.

```bash
uvx --from huggingface-hub hf download Felladrin/gguf-Q4_K_M-Comet-60B-A12B \
  Comet-60B-A12B-Q4_K_M.gguf --local-dir models/comet
echo '94165975b1017ce0b0032d4c2be4f0ece94d429b53689e50c20cfeab27544081  models/comet/Comet-60B-A12B-Q4_K_M.gguf' | sha256sum -c -
```

### Configure Comet

After the checksum passes, create the single-GPU configuration. This reserves 4,096 MiB
for the GPU expert cache. Allow additional VRAM for other weights and working buffers.

```bash
cat > build-cuda/comet.json <<'JSON'
{
  "arch": "comet",
  "backend": "cuda",
  "model_name": "comet-60b-a12b",
  "exe": "build-cuda/strata-comet",
  "gpu": [0],
  "gpu_order": "as_given",
  "parallel": 1,
  "comet_history": true,
  "fit_max_tokens": true,
  "args": [
    "--model", "models/comet/Comet-60B-A12B-Q4_K_M.gguf",
    "--ctx", "32768",
    "--cache-mib", "4096",
    "--tile", "8",
    "--prefill", "512"
  ]
}
JSON
```

For two GPUs, set `"gpu": [0, 1]` and append `"--peer-mib", "2048"` to the `args` array.
The second GPU then has a 2,048 MiB expert cache budget. The following optional command
applies both edits to the single-GPU example.

```bash
terminal/.venv/bin/python - <<'PY'
import json
from pathlib import Path
path = Path("build-cuda/comet.json")
cfg = json.loads(path.read_text())
assert "--peer-mib" not in cfg["args"], "Peer cache already configured"
cfg["gpu"] = [0, 1]
cfg["args"].extend(["--peer-mib", "2048"])
path.write_text(json.dumps(cfg, indent=2) + "\n")
PY
```

### Start Comet

```bash
terminal/.venv/bin/python -B terminal/serve/server.py \
  --engine strata --config build-cuda/comet.json \
  --host 127.0.0.1 --port 8080 --offline --strict-model --no-api-key
```

Leave the terminal open. Stop this server with Ctrl+C before starting another server
on the same port.

## Test the API

Use a second terminal. The examples listen on loopback without an API key. Use these
settings only on a trusted local machine. A ready server returns HTTP 200 on `/health`.
Copy the exact `id` from `/v1/models`.

```bash
base=http://127.0.0.1:8080
curl -fsS "$base/health"
curl -fsS "$base/v1/models"
```

For Comet, change the first line to `model=comet-60b-a12b`.

```bash
model=mistral-5-nano
curl -fsS "$base/v1/chat/completions" \
  -H 'Content-Type: application/json' \
  -d "{\"model\":\"$model\",\"messages\":[{\"role\":\"user\",\"content\":\"What is 2 + 2?\"}],\"max_tokens\":1024}"
```

Look for `choices[0].message.content`. If `finish_reason` is `length` and the model
ran out of space before answering, raise `max_tokens` within the context limit.
Nano defaults to `high` reasoning effort. For a short test, add
`"reasoning_effort": "low"` to the request body. The
[NemoChonk server](../terminal/serve/nemochonk_kind.py) uses `temperature=1.0`,
`top_p=1.0` and `min_p=0.005` by default.

The first request can take time while weights load and the prompt is processed.
When comparing performance, measure time to first token separately from the rate
of subsequent tokens.

## Optional llama-swap

Use [llama-swap](https://github.com/mostlygeek/llama-swap) to give clients one API
address for both models. It reads the requested model ID, starts the matching server
and waits for its health check. With this configuration it stops the previous server
when you switch models, freeing its GPU memory.

### Build llama-swap

This example targets [v284](https://github.com/mostlygeek/llama-swap/releases/tag/v284).
If you installed the matching Linux amd64 executable on `PATH`, set `swap=llama-swap`
and skip the build.

The [native build](https://github.com/mostlygeek/llama-swap/blob/v284/Makefile)
includes the web UI. The [Go module](https://github.com/mostlygeek/llama-swap/blob/v284/go.mod)
requires Go 1.27.3. [Automatic toolchain selection](https://go.dev/doc/toolchain)
can download the requested compiler if Ubuntu ships an older version.

```bash
sudo apt install golang-go nodejs npm make
git clone --branch v284 --depth 1 https://github.com/mostlygeek/llama-swap.git build-cuda/llama-swap
GOTOOLCHAIN=auto make -C build-cuda/llama-swap native
swap="build-cuda/llama-swap/build/llama-swap-$(go env GOOS)-$(go env GOARCH)"
test -x "$swap"
```

### Configure the proxy

First test both servers directly, then stop them. With Nano checkpoints enabled,
let the response finish before switching models. The 120-second unload timeout
below allows time for the server's 60-second graceful engine shutdown.

This file uses the two JSON configs created above. Keep `${PORT}` literal so llama-swap
can allocate a separate backend port for each server.

```bash
cat > build-cuda/llama-swap.yaml <<'YAML'
healthCheckTimeout: 600
unloadTimeout: 120
models:
  mistral-5-nano:
    cmd: >-
      terminal/.venv/bin/python -B terminal/serve/server.py
      --engine strata --config build-cuda/nano.json
      --host 127.0.0.1 --port ${PORT} --offline --strict-model --no-api-key
    proxy: http://127.0.0.1:${PORT}
    checkEndpoint: /health
  comet-60b-a12b:
    cmd: >-
      terminal/.venv/bin/python -B terminal/serve/server.py
      --engine strata --config build-cuda/comet.json
      --host 127.0.0.1 --port ${PORT} --offline --strict-model --no-api-key
    proxy: http://127.0.0.1:${PORT}
    checkEndpoint: /health
YAML
```

From the checkout root, validate the configuration. If validation succeeds, start
the proxy in the same shell.

```bash
"$swap" -config build-cuda/llama-swap.yaml -validate
"$swap" -config build-cuda/llama-swap.yaml -listen 127.0.0.1:8080
```

Repeat the [chat request](#test-the-api) with `mistral-5-nano` and then
`comet-60b-a12b`. A model listing verifies the routes. A successful response from
each model verifies that both backends can start.

Send the full conversation history with each request. To check
[optional Nano checkpoints](#optional-nano-checkpoints), switch back to Nano
with the same conversation. Look for a `parked` line followed by a `restored`
line with the same token count.

```bash
grep -E 'parked|restored|skipping' build-cuda/nano-engine.log | tail -n 5
```

For other backends, see [Running Strata behind llama-swap](LLAMA_SWAP.md).

## Troubleshooting

| Symptom | What to check |
| --- | --- |
| Missing `strata-nemochonk` or `strata-comet` target | Confirm the fork and revision, then configure the `engine` directory with both build switches enabled. |
| Unsupported CUDA architecture | Check `nvcc`, `ptxas`, `CUDA_HOME` and `CUDAARCHS`. After correcting them, repeat the configure command with `cmake --fresh`. |
| Illegal instruction | Check AVX2, FMA and F16C on the inference CPU. |
| Missing Nano tokenizer | Check `models/nano/tekken.json`, the `tokenizer` output directory and its write permissions. |
| Rejected model | Verify the model revision, hashes, tensor format and conversion options. Keep the two models' files separate. |
| GPU out of memory | Reduce context or remove fixed expert counts. For Comet reduce `--cache-mib` or `--peer-mib`. |
| System RAM pressure | Close other applications. Check Nano's host memory use and whether both intended GPUs are active. |
| Unknown model or HTTP 404 | Compare `model` with `/v1/models` and the JSON `model_name`. Test each server directly before debugging the proxy. |

When reporting a problem, include the Git revision, toolchain versions, GPU models,
available memory, model revision, failing step and first error. Redact personal paths,
prompts, credentials and keys. Keep weights, profiles and conversation checkpoints local.
