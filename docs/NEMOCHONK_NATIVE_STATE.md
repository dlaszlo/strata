# Repeatable native NemoChonk runs and text checkpoints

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

When a text request finishes, wait for `DONE` before sending `QUIT`.
At clean shutdown the engine saves one prompt checkpoint, normally the
last chunk boundary strictly before the prompt ends. The model weights
still have to load on the next start. Send the full conversation again.
On the first request the engine checks the runtime identity, placement,
prefix token IDs, payload checksum and file length. A successful restore
reports `RESUME` and a nonzero reused count in `DONE`. A missing, incompatible
or damaged checkpoint normally leads to a fresh read. GPU errors fail the
request. Check stderr for skipped saves and restores.

The engine reprocesses the remaining prompt, previous answer and new
messages. An image request disables restoration for that process. Images,
cancelled requests and errors cannot publish a checkpoint. A previous file
can remain on disk. A matching prefix alone can be reused across two
different conversations, so use a separate path per session.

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
plus the configured request drain. Give the outer supervisor (such as
llama-swap or a container runtime) at least this much time. A second stop
signal can still force an immediate exit.

## Regression check

From the repository root with the model available and enough free host
and device memory, run the following command using your actual paths.
The test obtains the shared GPU lock and starts four processes in sequence.

```sh
python3 tools/nemochonk_park_check.py "$engine" "$gguf" --gpu-ids 0 --fixed-expert-slots "$slots"
```

For two GPUs, include `--peer-device 1` and pass both counts in
`slots`. It checks cold, extended, in-process, corrupt and changed-prefix
cases and removes its private test directory on exit.
