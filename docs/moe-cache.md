# MoE cache

When the experts of MoE layers stay in host memory (`-cmoe`, `-ncmoe`, `-ot`), the MoE cache keeps the most used ones in device memory for small batches (decode, speculative decoding). Large batches still upload the experts they use.

| Argument | |
|---|---|
| `--moe-cache-mib N` | cache size in MiB, split among the GPUs like the layers (default: 0, disabled) |
| `--moe-cache-cpu-share F` | share of the cache misses computed on the CPU from the host experts instead of uploaded, once the cache is full (default: 0) |

With the CUDA backend and host experts that are loaded into pinned memory (`-lm none`, `-lm mlock`, `-lm dio`), batches of up to 8 tokens look up the cache and copy the missing experts on the device, within the graph, without a round trip to the host per layer. This is used without a CPU share and not with mmap'd experts, also when they are pinned in place; `LLAMA_MOE_CACHE_IN_GRAPH=0` turns it off.

The cache hits run on the device. With `--moe-cache-cpu-share F` the CPU computes a share `F` of the misses while the device computes the hits and uploads the other misses into the cache. This is faster when the CPU reads the host experts faster than the device can upload them, for example with fast RAM, a PCIe 4 link or experts that are not in pinned memory. The host experts are pinned with `-lm none`, `-lm mlock` and `-lm dio`, unless `--no-host`. With the default `-lm auto` they are mmap'd, and with CUDA on Windows the cache pins the experts it caches in place, without a second copy, up to half of the RAM minus 4 GiB (divided among the GPUs in use). `-lm mmap`, `--no-host` or `GGML_CUDA_REGISTER_HOST=0` keeps them pageable. The device uploads pinned experts at the full speed of the link, so the CPU share often does not help then. Until the cache is full every miss is uploaded, so the cache fills as fast as without the CPU share. The best share depends on the machine, the model and the cache size.

## Models larger than the RAM

When the model does not fit in RAM, the experts that are not in the page cache are read from the disk when they are uploaded. Through mmap, these reads are page faults: the upload takes them one at a time, far below the speed of the disk, and faults from more threads wait on the page cache lock of the model file.

So when the unpinned mmap'd host experts are more than 1.2 times the available memory (the smaller of the available RAM and the cgroup limit), the MoE cache reads them with direct I/O instead:

| Platform | Direct I/O | Staging buffer |
|---|---|---|
| Linux | `O_DIRECT` | pinned, 64 MiB per GPU |
| Windows | unbuffered overlapped reads | pinned, 64 MiB per GPU |
| iOS | `F_NOCACHE` | CPU buffer (unified memory), 64 MiB per GPU |

8 threads read the experts into a ring of slots, and each slot is uploaded as soon as its read is done, so the reads overlap the uploads. This applies to the cache misses and to the experts uploaded for large batches (prompt processing), and only to unpinned experts that are mmap'd (experts pinned in place upload directly from RAM).

Closer to the limit, the page cache still holds most of the experts used in decode, so mmap stays faster there. To override the choice:

- `LLAMA_MOE_CACHE_DIRECT_IO=0` keeps the reads through mmap
- `LLAMA_MOE_CACHE_DIRECT_IO=1` uses direct I/O for the unpinned experts whatever the model size

## Picking the arguments

Put the script in front of your server command:

```bash
python3 scripts/moe-cache-tune.py -- build/bin/llama-server -m model.gguf -cmoe -t 8 -c 32768
```

It starts the server 6 times, at two cache sizes × shares 0, 0.5 and 0.95, and times the generation of a few thousand tokens. That takes a few minutes, mostly model loading.

From these runs it fits the upload and CPU speeds of the machine, then replays the routing of all the runs through a copy of the cache logic for other sizes and shares. It prints the measured speeds, the predicted t/s and the recommended arguments: the lowest share within 5% of the fastest.

- **Server command:** keep your own arguments (`-t`, `-c`, expert placement, load mode); the speeds and the free device memory depend on them.
- **`--max-mib N`:** tunes a smaller cache than what fits on the device. The runs in `--out` are reused while the command stays the same, so trying another value is instant.
- **`--markdown`:** prints Markdown tables to paste in a PR.

## Expert store backend support

The expert store (`LLAMA_EXPERT_STORE`) registers its host-RAM cache bank and lookup hooks with the GPU backend on **CUDA** and **HIP (ROCm)** devices that support coherent host-bank access (integrated GPUs such as GB10 and Ryzen AI Max / Strix Halo, or discrete GPUs with host-page-table coherence). On HIP, asynchronous GPU-side mailbox waits (`hipStreamWaitValue32`) are enabled automatically when the device reports stream wait-value support, otherwise the synchronous host-bank hook is used.

On any other backend (Vulkan, Metal, SYCL, CPU-only) or on a CUDA/HIP device without coherent host-bank support, the expert store logs one runtime warning naming the active backend and what is missing, disables the GPU-only host-bank options (`PREFILL_BANK`, `BYTE_STRIDE`, `SPLIT`, `DEVICE_BANK`), and falls back to the CPU expert bank. Set `LLAMA_EXPERT_STORE_STRICT_BACKEND=1` to turn that fallback into a hard error instead. Set `LLAMA_EXPERT_STORE_GPU=0` to request the CPU expert bank explicitly without a warning.

## Remote expert boxes

With the expert store and its split GEMV (`LLAMA_EXPERT_STORE`, `LLAMA_EXPERT_STORE_SPLIT=1`), other machines can compute the rows of experts they hold for single-token decode. The boxes are listed in one file, `LLAMA_EXPERT_STORE_REMOTE_CONFIG=<path>`, one line per box:

```
# fields every box starts from
defaults deadline_us=3000
box name=box-a addr=box-a.example:1234 set=/sets/box-a.set
box name=box-b addr=box-b.example:1234 set=/sets/box-b.set
box name=box-c addr=box-c.example:1234 set=/sets/box-c.set weight=3 rows=8
```

- `addr`: `host:port`, an IPv4 literal or a name resolved at every connect attempt. A name lookup is waited on for at most one second per attempt (it runs on a helper thread); a resolver that hangs delays that box's connect, not the decode or the server's exit, and the box's experts are read locally until it connects.
- `set`: the experts the box holds, `layer expert` per line. The box's memory budget is the size of its set; experts in more than one set are mirrored and shared out by load per `weight`.
- `deadline_us` (3000), `rows` (rows per layer the box takes at most; default no cap on the single-token tier, 4 on the batched tier; at most 32), `weight` (1), `cpu` (network thread), `stale_ms` (1000), `trip` (8), `trip_ms` (2000), `spin_us` (300). Up to 64 boxes; a bigger box is one more line with a bigger set.

The output never depends on the boxes: a box that is down at startup, dies, or misses its deadline has its experts read from the store and computed locally, which gives the same rows. The log names the box (`not reachable`, `connection lost ... reconnecting`, `deadline misses in a row, skipped`), the client reconnects with backoff, and the shutdown statistics count the rows read locally per box. A config that cannot be parsed turns the remote tier off with an error; a box whose set cannot be read is left out.

**Batched tier.** With `LLAMA_EXPERT_STORE_SPLIT_COLS=1`, `LLAMA_EXPERT_STORE_REMOTE_COLS=1` serves the decode passes
of 2..8 tokens (several streams generating at once) from the boxes too: one request per box per MoE layer carries
`(expert, column)` pairs and the tokens' inputs, and the rows come back into the column merges. It is bit-exact (the
request names the engine's row-order magic, and a box that does not know it is read locally). Its cost is the single
stream: with `REMOTE_COLS=1` the single-token passes stop using the boxes, and a 2-token pass is below
`LLAMA_EXPERT_STORE_SPLIT_COLS_MIN` (3 by default), so those stay local.

`LLAMA_EXPERT_STORE_REMOTE_MULTI=1` is the form that keeps both tiers (about a megabyte of extra host tensors:
the single-token tier's own input per remote layer, and the rows buffer and the 8-column input the batched tier
already sized under `REMOTE_COLS=1`): the single-token passes keep the single-token
tier exactly as without the variable, and the 2..8-token passes additionally use the batched tier. The tiers share
each layer's rows buffer, which then holds the larger of the batched tier's rows per box in all and the single-token
tier's cap (`LLAMA_EXPERT_STORE_REMOTE_ROWS`, 8). Pair it with
`LLAMA_EXPERT_STORE_SPLIT_COLS_MIN=2` to cover the 2-token passes. Set together with `LLAMA_EXPERT_STORE_SPLIT_COLS=1`
and the remote config; `REMOTE_COLS=1` and `REMOTE_MULTI=1` must not be set at the same time: a server with both
refuses to start.

The single-token tier serves more than decode steps: every prompt's forward call is followed by a one-token pass,
and that pass takes the single-token tier like a decode step does. In the tiers test, most of the one-token
lookups of a window are this tail rather than decode steps, and rows that are wrong in it change the prompt's
logits, not only the next sampled token; in the tiers test, most of a schedule run's one-token lookups are this
tail rather than decode steps.

A pass of several tokens with neither variable (`LLAMA_EXPERT_STORE_SPLIT_COLS=1`, at least
`LLAMA_EXPERT_STORE_SPLIT_COLS_MIN` tokens) takes the split with its misses read locally, whether boxes are configured
or not. The split columns need a model that selects 8 experts per token: on another model the columns' path is off,
with one warning in the log.

With boxes configured and the single-token tier on (`REMOTE_COLS=1` unset), the read-ahead (`LLAMA_EXPERT_STORE_PREFETCH`)
does not read a predicted miss that a connected box holds: a one-token step sends it to the box instead of computing
it from the bank, so reading it ahead would be a drive read for nothing. `LLAMA_EXPERT_STORE_PREFETCH_REMOTE=1` reads
them ahead anyway; it only acts together with `LLAMA_EXPERT_STORE_PREFETCH=1`, since the read-ahead is that switch's.

**Wire.** Both tiers speak the window-nd wire: a 68-int header whose magic names the engine's row order. Servers that know only the older 17-int header close the link on it, so every request fails over to local reads: exact, but the box does no work. The first time a box closes the link (end of stream or reset, not a stale timeout) on a request, before any reply, the log has one error, by the kind of request in flight: for a single-token request it names `LLAMA_EXPERT_STORE_REMOTE_WIRE=old` (with `REMOTE_MULTI=1` it says to unset that first: the batched tier has no old wire); for a batched request it names the two things the box may not know, the window-nd request and the engine's row-order magic. `LLAMA_EXPERT_STORE_REMOTE_WIRE=old` sends the 17-int header to every box; those servers answer in the four-warp row order, so it is refused with `GGML_CUDA_BATCH_INVARIANT=1` (one-warp MoE order) and with the batched tier (`REMOTE_COLS=1` or `REMOTE_MULTI=1`). Embedded `.k3lnk` worker endpoints (`LLAMA_EXPERT_STORE_K3LNK_WORKERS=1`) follow the same rule.

**Removed variables.** `LLAMA_EXPERT_STORE_REMOTE`, `_REMOTE_SET`, `_REMOTE_DEADLINE_US`, `_REMOTE_CPUS`, `_REMOTE_BOX_ROWS`, `_REMOTE_STALE_MS`, `_REMOTE_TRIP`, `_REMOTE_TRIP_MS` and `_REMOTE_SPIN_US` are no longer read; each one still set logs an error pointing here. Move them into the config file: one `box` line per former host with its `set`, and the per-box values as fields.
