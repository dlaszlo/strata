# Repeatable native NemoChonk runs and prompt checkpoints

These opt-in switches target the native MXFP4 GGUF backend in
`strata-nemochonk`. They have been tested on Linux with CUDA. The separate
`strata-nano` engine uses a different checkpoint format.

## Repeat a run

Use the same executable, weights, driver, runtime, libraries, device order,
context, prompt token IDs, CPU settings, expert profile and sampling options
on each start. For a greedy comparison use `temperature=0` and a fixed seed.
Add the following to the native engine arguments.

```text
--deterministic --chunk 256 --kv bf16 --elastic 0 --promote 0 --mtp 0 --lookup 0 --peer-auto 0
```

This fixes the order of the expert sums and sparse attention selections.
It also fixes automatic chunk size at 256, disables profile updates and
defaults promotion to zero. Larger explicit chunks require more scratch
memory. Use `--expert-profile off` or the same read-only profile every time.

**Pin placement for comparisons across starts.** Free VRAM can change the
number of resident experts. Read the per-layer slot counts from a successful
load and choose values that fit with headroom. For a single GPU add
`--gpu-ids 0 --fixed-expert-slots N`. For one primary and one peer use
`--gpu-ids 0 --peer-device 1 --fixed-expert-slots N,P`. Replace N and P
with the primary and peer counts. Loading fails if they cannot fit.
Changing placement or chunk boundaries can change the arithmetic.

## Reuse a prompt after a model switch

Create an owner-only directory once per conversation on a local filesystem
with Linux `O_TMPFILE` support. Keep the same path for the lifetime of the
conversation. For example, from a private workspace outside source control,
run `state=$(mktemp -d .nc-session.XXXXXXXX)` and pass the following additional
arguments on each start from the same directory.

```sh
--serve --park "$state/text.ncp"
```

When a request finishes, wait for `DONE` before sending `QUIT`.
At clean shutdown the engine saves one prompt checkpoint, normally the
last chunk boundary strictly before the prompt ends. The model weights
still have to load on the next start. Send the full conversation again.
On an in-memory miss the engine tries the file once for each kind of
prompt (text or image) until a restore succeeds. A text-only title
request therefore leaves the image restore available. The engine
checks the runtime identity, placement,
prefix token IDs, payload checksum and file length. A successful restore
reports `RESUME` and a nonzero reused count in `DONE`. A missing, incompatible
or damaged checkpoint normally leads to a fresh read. GPU errors fail the
request. Check stderr for skipped saves and restores.

The engine reprocesses the remaining prompt, previous answer and new
messages. Cancelled or failed requests cannot publish a checkpoint.
An earlier file can remain on disk. Use a separate path per session
because a matching prefix may occur in multiple conversations.

A running engine has one live history. An unrelated request can displace
it and force another full prompt read. The last request before shutdown
determines which checkpoint can be written. Keep title generation and
other unrelated work on a separate route with its own process and
checkpoint file if preserving a long conversation matters.

## Pictures

Image checkpoints include the exact BF16 rows consumed by the model.
The engine compares their positions, row values and batch boundaries,
as well as token IDs. Changing a picture while keeping its dimensions
can therefore invalidate a saved prefix. A saved image prefix never
seeds a text-only request. The final text batch is always read again
to obtain logits. This also applies to the native `--mmproj` input.

The following alternative uses the terminal's external CPU projector.
In the local native GGUF server configuration, set `arch` to
`nemochonk`, include `--deterministic` and `--park` in the engine
arguments, and set this top-level option. Use paths relative to the
configured working directory and supply the matching vision weights
and a Python environment with the projection dependencies.

```json
{
  "nano_vision": {
    "python": "vision-env/bin/python",
    "weights": "models/vision.safetensors",
    "max_edge": 448,
    "threads": 4,
    "session_cache": true
  }
}
```

The server keeps NemoChonk's native chat template, reply parser,
JSON settings and reasoning level. The default is `high` unless the
configuration or the request specifies a level. Use the same tokenizer
directory as for text. Keep the model's original `tekken.json` beside
the GGUF if the tokenizer has yet to be prepared. This route requires
the pinned native NemoChonk template to preserve image ordering.

The server requires `image_rows=1` from the engine and adds
`--image-rows`. Use only one projector. User messages and tool results
can contain pictures. Their order follows the native template. The
language model embeds scanline breaks and processes a grid in batches.
The request limit is 8192 projected vectors across all pictures. Each
saved vector or scanline break costs another 6 KiB.

In-process reuse also works without `--park`. A stopped request can
leave a completed, validated prefix in memory but never writes it to
disk. For reuse across restarts set `--park` and optionally enable
`session_cache` to avoid re-encoding. The latter keeps projected rows
in a private `projections` subdirectory beside the checkpoint, with
limits of 16 entries and 96 MiB. The cache key includes the encoder
library versions reported at startup. Restart the server after changing
the encoder environment. Treat the projections as sensitive image data.

## Storage and shutdown

**The file contains private, unencrypted token IDs and model state.**
Budget roughly 10 KiB per saved token plus fixed state. Keep it out of
backups and shared storage. The checksum detects accidental damage.
Never import an untrusted file. The writer uses an empty companion
`.lock` file and publishes a synced snapshot by atomic rename. A hard
kill between linking and renaming can leave a complete `.tmp.*` file.
Remove the entire session directory when the conversation is finished
and all of its engines have exited.

The terminal server allows 60 seconds for graceful exit of the native
engine with parking enabled. The parent-loss watchdog allows 90 seconds
plus the configured request drain. Give the outer supervisor at least
this much time. A second stop signal can force an immediate exit.

## Regression check

From the repository root with the model available and enough free host
and device memory, run the following command using your actual paths.
The test obtains the shared GPU lock and starts four processes in sequence
for text or five for pictures.

```sh
python3 tools/nemochonk_park_check.py "$engine" "$gguf" --gpu-ids 0 --fixed-expert-slots "$slots"
```

For two GPUs, include `--peer-device 1` and pass both counts in
`slots`. It checks cold, extended, in-process, corrupt and changed-prefix
cases and removes its private test directory on exit.
Run the same check with `--image-rows` to test synthetic image rows,
including a same-size image replacement and a text-only follow-up.
