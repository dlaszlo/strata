# Install Mistral 5 Nano and Comet on Ubuntu 26.04 LTS with Strata

Build the CUDA engines in [dlaszlo/strata](https://github.com/dlaszlo/strata) and run a local
OpenAI-compatible chat API on one or two NVIDIA GPUs. This guide covers **Mistral 5 Nano
Preview (NemoChonk 95B-A7B)** and **Comet 60B-A12B**.

This fork builds `strata-nano` and `strata-comet` as opt-in [CMake targets](../engine/CMakeLists.txt).
Use this fork's source checkout for the commands below. The upstream Strata 0.2.35
model picker also offers [NemoChonk](NEMOCHONK.md). That route uses its own engine,
configuration and image formats. Keep `arch` set to `nano` for the GGUF and
[optional CPU screenshot reader](#optional-cpu-screenshots) in this guide.

| Model | Input | Build target | API model ID |
| --- | --- | --- | --- |
| [Nano](#nano) | Mistral SafeTensors → BF16/MXFP4 GGUF | `strata-nano` | `mistral-5-nano` |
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
a second terminal. Use the current `main` branch for image support. The earlier
text-only revision `9e6deb1ec` lacks the image protocol.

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

Configure once for both engines. The command detects optional AVX-VNNI support.
The default `native` setting targets the GPUs visible during configuration.
For a build without visible GPUs, set `CUDAARCHS` first. For example, compute
capabilities 8.6 and 8.9 correspond to `export CUDAARCHS='86;89'`.

```bash
vnni=OFF
if LC_ALL=C lscpu | grep -qw avx_vnni; then
  vnni=ON
fi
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
  -DSTRATA_BUILD_NANO=ON -DSTRATA_NANO_VNNI="$vnni" \
  -DSTRATA_BUILD_COMET=ON -DSTRATA_BUILD_INKLING=OFF \
  -DSTRATA_BUILD_INKLING2=OFF -DSTRATA_BUILD_TESTS=OFF
```

Run just the build command for your model, or both for llama-swap.

```bash
# Mistral 5 Nano
cmake --build build-cuda --target strata-nano --parallel 2

# Comet
cmake --build build-cuda --target strata-comet --parallel 2
```

Check your executable. For Comet, set `exe=build-cuda/strata-comet` on the first line.

```bash
exe=build-cuda/src/nano/strata-nano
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
The text GGUF includes the tokenizer and chat template. Its expected size is about
58 GB. The [Nano model reader](../engine/src/nano/model.hpp) validates the tensor layout.

### Choose a Nano configuration

The examples below write the same file, `build-cuda/nano.json`. Pick **one** for your
first run. Save any local edits before replacing a configuration.

| Hardware | Start with | Context | Host expert cache limit |
| --- | --- | ---: | ---: |
| One 16 GB GPU | [Single GPU](#single-gpu) | 32,768 | 16 GiB |
| 16 GB + 8 GB | [Two GPUs](#two-gpus) | 32,768 | 32 GiB |
| 16 GB + 8 GB with a local profile | [Preloaded experts](#preloaded-experts) | 262,144 | 32 GiB |

These are starting points. Check **free** memory on each GPU. Put the larger GPU first
in `gpu`. If the larger card has index 1 and the smaller card index 0, use `[1, 0]`.
The engine sees the cards in that order, so `--device1` still takes `1`.

### Single GPU

```bash
cat > build-cuda/nano.json <<'JSON'
{
  "arch": "nano",
  "backend": "cuda",
  "model_name": "mistral-5-nano",
  "exe": "build-cuda/src/nano/strata-nano",
  "gpu": [0],
  "gpu_order": "as_given",
  "parallel": 1,
  "nano_history": true,
  "fit_max_tokens": true,
  "args": [
    "--model", "models/nano/nano-bf16-mxfp4.gguf",
    "--ctx", "32768",
    "--arith", "plain-card",
    "--schedule", "control",
    "--slots0", "64",
    "--promote0", "8",
    "--lend",
    "--cache-gib", "16",
    "--reuse-experts"
  ]
}
JSON
```

Continue to [Start Nano](#start-nano).

### Two GPUs

The second GPU handles part of the output projection. With no existing profile,
`--promote1 4` allows up to four expert uploads per generated token on that GPU.
This example also records a profile for the optional preloaded configuration.

```bash
cat > build-cuda/nano.json <<'JSON'
{
  "arch": "nano",
  "backend": "cuda",
  "model_name": "mistral-5-nano",
  "exe": "build-cuda/src/nano/strata-nano",
  "gpu": [0, 1],
  "gpu_order": "as_given",
  "parallel": 1,
  "nano_history": true,
  "fit_max_tokens": true,
  "args": [
    "--model", "models/nano/nano-bf16-mxfp4.gguf",
    "--ctx", "32768",
    "--arith", "plain-card",
    "--schedule", "fused",
    "--slots0", "64",
    "--promote0", "8",
    "--lend",
    "--device1", "1",
    "--out-rows1", "62976",
    "--slots1", "1024",
    "--promote1", "4",
    "--cache-gib", "32",
    "--expert-workers", "4",
    "--reuse-experts",
    "--prompt-device1",
    "--card-filter",
    "--save-profile", "build-cuda/workload.nprf"
  ]
}
JSON
```

[Start Nano](#start-nano) and [test the API](#test-the-api). To collect a useful profile,
send several requests typical of your workload through the same running server.
For a coding assistant, try a code review and a request for tests. Wait for the last
reply, then press Ctrl+C in the server terminal and wait for shutdown. The engine
writes the profile on a clean exit.

```bash
terminal/.venv/bin/python - <<'PY'
from pathlib import Path
import struct
raw = Path("build-cuda/workload.nprf").read_bytes()
assert len(raw) == 16 + 28 * 512 * 8, "Unexpected profile size"
counts = struct.unpack_from("<14336Q", raw, 16)
used = sum(n > 0 for n in counts)
print("Distinct layer/expert pairs:", used)
assert used > 0, "Empty profile"
PY
```

A profile records how often the engine selected each expert. Keep it private.
Subsequent runs with `--save-profile` can overwrite it. To keep using this starter
configuration without recording, remove the final option and its filename, along
with the preceding comma. Keep `--promote1` enabled.

### Preloaded experts

Use this optional two-GPU configuration **after** creating `build-cuda/workload.nprf`.
Nano preloads experts from the profile at startup. The second card keeps that placement
because `--promote1` defaults to zero. Without either a profile or promotions, the
second GPU's expert slots would stay empty.

At 2,100 slots, the second GPU needs about **6.54 GiB for expert weights alone**.
Leave room for the output projection, scratch space and CUDA. Try 1,024 slots and
a 32,768-token context first if memory is tight.

```bash
cat > build-cuda/nano.json <<'JSON'
{
  "arch": "nano",
  "backend": "cuda",
  "model_name": "mistral-5-nano",
  "exe": "build-cuda/src/nano/strata-nano",
  "gpu": [0, 1],
  "gpu_order": "as_given",
  "parallel": 1,
  "nano_history": true,
  "fit_max_tokens": true,
  "args": [
    "--model", "models/nano/nano-bf16-mxfp4.gguf",
    "--ctx", "262144",
    "--arith", "plain-card",
    "--schedule", "fused",
    "--slots0", "64",
    "--promote0", "8",
    "--lend",
    "--device1", "1",
    "--out-rows1", "62976",
    "--slots1", "2100",
    "--profile", "build-cuda/workload.nprf",
    "--cache-gib", "32",
    "--expert-workers", "4",
    "--reuse-experts",
    "--prompt-device1",
    "--card-filter"
  ]
}
JSON
```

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

Add the following top-level field to `build-cuda/nano.json` before starting the server.
Keep a comma between JSON fields. Paths are relative to the engine working directory,
the checkout root in these examples.

```json
"nano_vision": {
  "weights": "models/nano/vision.safetensors",
  "python": "build-cuda/converter/bin/python",
  "threads": 4,
  "max_edge": 448
}
```

A larger `max_edge` can help with small text. The range is 28 to 1540 pixels.
Larger images take more CPU time and context space. The 8192 image vector limit
applies to the entire prompt, including earlier turns. Each 28 × 28 region of the
resized image uses one vector. Reduce `max_edge` or start a fresh conversation
if the prompt exceeds this limit. Remove `nano_vision` to serve text only.

The server reuses up to 16 encoded pictures (96 MiB in total) in memory. Restarting
the server clears this cache. A launcher that creates a private, per-session
`nano_park_dir` can set `session_cache` to `true` inside `nano_vision` to reuse
the image vectors across backend switches. The directory must have an absolute
path at runtime and owner-only permissions. Treat its contents as sensitive and
remove it when the session ends. This option is off by default. The engine
never saves a prompt containing image rows as a text checkpoint.

### Start Nano

```bash
terminal/.venv/bin/python -B terminal/serve/server.py \
  --engine strata --config build-cuda/nano.json \
  --host 127.0.0.1 --port 8080 --offline --strict-model --no-api-key
```

Leave the server running and [test the API](#test-the-api) in another terminal.
The Python server starts the [Nano executable](../engine/src/nano/serve_main.cpp),
handles its input and output protocol, and supplies the conversation key and locks.
Leave `--serve`, `--conversation-key` and lock descriptors out of the JSON.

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

- **GPU 0.** `--ctx` includes both input and output tokens. Attention history uses
  10,240 bytes per position, or 2.5 GiB at the 262,144-token engine limit. `--lend`
  temporarily uses spare history space for experts and returns it as the context grows.
- **GPU 1.** `--out-rows1` moves output rows to the second GPU. `--slots1` controls its
  expert capacity. `--prompt-device1` lets prompt processing use experts resident there.
- **System RAM.** `--cache-gib` caps the host expert cache. The engine can admit a
  smaller cache when RAM is tight. `--reuse-experts` keeps weights read during prompt
  processing available for generation. Cache misses require reads from the GGUF.
- **CPU.** `--expert-workers` sets the number of background workers. The calling thread
  also does work. Try fewer workers when sharing the CPU with other applications.

The two-GPU examples use `--card-filter`, which cannot be combined with `--draft`.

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
For Nano, you can also add `"reasoning_effort": "low"` to the request body.
The [Nano server](../terminal/serve/nano_kind.py) defaults to `temperature=1.0`,
`top_p=1.0` and `min_p=0.005`.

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

First test both servers directly, then stop them. Make sure the Nano config no longer
contains `--save-profile` if you want to keep an existing profile. Unloading the model
triggers a clean shutdown.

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

These examples leave disk checkpoints off. Clients should send the conversation
history with each request. The Nano expert profile contains routing counts only.
For other backends, see [Running Strata behind llama-swap](LLAMA_SWAP.md).

## Troubleshooting

| Symptom | What to check |
| --- | --- |
| Missing `strata-nano` or `strata-comet` target | Confirm the fork and revision, then configure the `engine` directory with both build switches enabled. |
| Unsupported CUDA architecture | Check `nvcc`, `ptxas`, `CUDA_HOME` and `CUDAARCHS`. After correcting them, repeat the configure command with `cmake --fresh`. |
| Illegal instruction | Check AVX2, FMA and F16C on the inference CPU. Disable AVX-VNNI with `-DSTRATA_NANO_VNNI=OFF` and rebuild if needed. |
| Nano waits for a lock | Check for another running server. Shut down your previous instance cleanly. Nano handles its own lock pair. |
| Rejected model or tokenizer | Verify the model revision, hashes, tensor format and conversion options. Keep the two models' files separate. |
| GPU out of memory | Reduce context and the affected GPU's expert slots. For Comet reduce `--cache-mib` or `--peer-mib`. |
| System RAM pressure | Lower Nano's `--cache-gib` and leave room for the rest of the system. |
| Unknown model or HTTP 404 | Compare `model` with `/v1/models` and the JSON `model_name`. Test each server directly before debugging the proxy. |

When reporting a problem, include the Git revision, toolchain versions, GPU models,
available memory, model revision, failing step and first error. Redact personal paths,
prompts, credentials and keys. Keep weights, profiles and conversation checkpoints local.
