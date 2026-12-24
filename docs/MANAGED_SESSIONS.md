# Conversation checkpoints across engine restarts

A Linux launcher can save prompt processing time when it unloads a model
and later returns to the same conversation. The caller still sends the
complete conversation, including pictures. A cold read is always possible.
The model router still decides which engine runs.

Consecutive requests without a lease can reuse a matching prefix while
the engine stays loaded. This includes a tool result appended to a chat.
Untagged requests share one in-memory candidate and never own a disk
checkpoint. Switching between untagged and leased requests clears the
live candidate before the engine selects the incoming conversation.
An expired lease cannot resume either candidate.

## Supported paths

Use one active engine per private run directory. The table describes
the single-request CUDA paths. Check the actual engine's startup response
before sending a session key.

| Engine | Family key | Checkpoint |
| --- | --- | --- |
| Native NemoChonk | `nano` | Deterministic prefill cut with exact projected image rows when present |
| Qwen4 main engine | `qwen4`, `qwen4one` | Text and image history, KV and turn checkpoint. Image keys cover the grid, position and projected rows. Single stage, optionally a peer with `--peer-prefill-rows 0` |
| Inkling 2 and Tess | `inkling`, `tess` | Prompt checkpoint and KV, including picture digests when supported. One slot, including CUDA layer splits. The elastic 1M tiers are excluded |
| Qwen 3.5 backend for Ornith | `ornith` | Prompt KV, recurrent and speculative state, projected image rows and positions |
| Hy4 Flash | `hy4` | Text and image checkpoint with sliding window and sparse attention state. Matches normalized pixels, dimensions and positions |
| Muse Glimmer | `muse` | Text and image checkpoint for single-slot CUDA GEN, including two GPUs and DFlash2. Matches image contents and surrounding tokens |
| Comet | `comet` | Text prompt checkpoint and final prompt logits with `--reuse 1` |

Different models keep separate records, even for the same conversation.
A match can cover less than the entire prompt. For example, Inkling
normally checkpoints one position before the end and skips prompts
shorter than its parking threshold. Comet and Ornith generally leave
eight tokens for the next turn to read again because rendering the
assistant opening can change the prompt suffix. Ornith keeps pictures
whole and reads the final token again even on a retry.
Some requests, including interrupted
turns, may leave no reusable checkpoint. A changed execution layout
can invalidate a previous file. A cache hit alone does not guarantee
bitwise reproducibility across batch shapes, numerical modes or hardware.

Hy4 encodes the pictures again before it checks the saved prompt. Muse
checks the image files in order and can skip the image encoder on a hit.
It retains a host copy of the circular caches at the cut (up to 512 MiB)
so generation cannot overwrite the saved window. Global KV is streamed
to disk on a switch or graceful exit. Managed Muse accepts single-slot
`GEN` without explicit `pos0`. Use the same execution settings on restart.

## Automatic slots for Pi

Automatic LRU checkpoint management is specific to this fork
(`dlaszlo/strata`). Upstream Strata 0.2.41 does not implement this header.

Pi 1.11.0 can use the four slots through Chat Completions without an
extension. Follow steps 1, 2 and 5 of the launcher contract below.
In the Strata provider in Pi's `models.json`, set `compat.promptCacheKeyMode`
to `"enabled"` and add `"X-Strata-Checkpoints": "lru"` to `headers`.
Pi sends its session ID in `prompt_cache_key`. The header opts in to
server-side allocation. It grants no access rights. Only enable this
on a trusted endpoint. Participating clients share one cache.

The server looks up the SHA-256 digest of the key under the directory
lock. Each `N.pi` contains 64 ASCII hex characters for that digest, the
32-character private lease and an eight-byte big-endian usage counter.
The engine receives the private lease. The counter preserves request order
across server restarts. Prompt and image validation still apply.

The server uses a free slot first. When full, it retires the least
recently used automatic slot with no requests in flight. A shared lock
on `N.lease` protects a request until its response ends. A missing or
mismatched mapping protects manual leases from eviction. If all slots
are protected, the request proceeds without a managed checkpoint.
Manual `nc-` keys keep the launcher protocol below.

Closing Pi leaves the automatic cache on disk. A resumed chat can reuse
its entry until eviction. Even `--no-session` requests can leave checkpoints.
Omit the header to opt out of new automatic reservations. To clear an
automatic slot, stop the router and engines first, verify the mapping
and call `retire` and `prune` under the directory lock as below.

## Launcher contract

1. Create a fresh private directory (mode 0700) for this run on local
   storage. Use a filesystem that supports anonymous temporary files
   and atomic publication. Keep the directory out of backups. Files
   contain unencrypted text tokens, model state and sometimes image data.
2. Start the server with `STRATA_SESSION_DIR` set to the absolute path
   computed by the launcher and `STRATA_SESSION_ENGINE` set to the family
   key above. For [native Nano](NEMOCHONK_NATIVE_STATE.md#multiple-conversations-within-one-launcher-run)
   the server translates these settings to `--park-dir`. Keep `--deterministic`
   in the GGUF profile and omit both `--park` and `--park-dir` when using the environment.
   The native engine checks the identity in its own `.ncp` files.
   The server computes `STRATA_SESSION_IDENTITY` for the other engines
   from the executable, model files, arguments and environment. Use
   dedicated application directories for pack arguments. Keep the model,
   runtime and libraries fixed for the duration of a run.
3. Give each independent conversation one of four private leases.
   Under an exclusive flock on the directory, retire any previous grant
   and its records with `serve.nc_sessions.retire`, then write a fresh
   random 32-character lowercase hex string into `N.lease` with mode 0600.
   The launcher owns the grants. Do not accept paths or grants supplied
   by untrusted clients. One agent can return while others remain parked.
   Additional agents without a grant can still send their full prompts.
4. Send `prompt_cache_key` equal to `nc-` followed by the grant on local
   Chat Completions requests. For the new backends the server forwards
   `session=` on the single-request protocol only after the engine reports
   `INFO managed_sessions=1`. No grant is required for ordinary requests.
5. On a model change send a graceful shutdown and wait for engine exit
   before starting its successor. The engine holds `engine.lock` and
   serializes filesystem transfers with the directory lock. Allow at
   least the server's 60-second graceful shutdown plus its escalation
   and request drain time in the outer supervisor.
6. Revoke each grant as soon as its conversation is discarded. At run
   end revoke all grants, stop the router and engines, then remove the
   dedicated directory. A launcher must also recover its own abandoned
   runs after a crash, verifying ownership and inactivity before removal.

The shared checkpoint budget is 7.5 GiB. The remaining 512 MiB of an
8 GiB allowance covers transient data, projections and metadata. A
writer also reserves disk space for other applications. A record that
does not fit is skipped. Restoring a record consumes it. A mismatch or
corrupt payload normally triggers fresh prefill. A device failure can
require restarting the engine. Conversation history must be kept
separately by the caller.

## Test a model across a server restart

From the checkout root, use the Python interpreter that runs the server and
a working single-request profile. For example, with the two-GPU Muse profile

```sh
terminal/.venv/bin/python terminal/tools/check_managed_restart.py muse models/muse-glimmer-1.5-30b/run-dual.json --long
```

Use the family key from the table. The test
starts two successive loopback servers with temporary leases. It checks
untagged follow-ups, transitions between leased and untagged requests,
revocation, file permissions, reuse after restart, rejection
of a changed picture both on disk and in memory, and cleanup. The `--long`
option extends the input beyond the Muse sliding window. Use `--text` to
test a changed text prefix instead. Comet always runs this way.

The four-token generation is a smoke test. The pass criteria concern reuse
and isolation. Output equality is reported separately.
