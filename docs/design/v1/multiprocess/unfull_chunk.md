# Unfull Chunks

## Summary

LMCache stores KV cache in chunks of `C` tokens. Before this feature it threw
away the last, partial chunk of every prompt (the *unfull chunk*). A later
request with the same prefix then recomputed up to `C - 1` tokens.

That cost is small for attention-only models but large for hybrid models:

- The chunk must be a multiple of vLLM's block size, which is 400 to ~1152
  tokens for Qwen3.8, GLM-5.3 and DeepSeek-V4.1. So the thrown-away part is
  large.
- A Mamba/GDN layer can only resume where its state was saved. Without the
  state at the end of the cached part, the cached KV is not usable.

With this feature, LMCache also stores the unfull chunk at the end of a
prompt, and a lookup can hit part way into a chunk.

```text
prompt, P tokens   |  chunk 0  |  chunk 1  |  chunk 2  | tail |
                   0           C           2C          3C     B   P
before:            [------ stored, hit ---------------]  recomputed
after:             [------ stored, hit ----------------------]  recomputed
                                                         ^ unfull chunk [3C, B)
```

The feature is off by default. With it off, nothing changes.

## How to turn it on

| What | Where | Example |
|---|---|---|
| Turn the feature on | vLLM `kv_connector_extra_config` | `"lmcache.mp.save_unfull_chunk": true` |
| Give the server an L1 for tails (required; it adds to `--l1-size-gb`) | `lmcache server` flag | `--unfull-chunk-l1-size-gb 250` |
| Make vLLM's hit grid finer than the chunk (Mamba hybrids) | `vllm serve` flag | `--prefix-match-unit 32` |
| Make one request's unfull chunk read-once (optional) | the request's `kv_transfer_params` | `"lmcache.temporary_unfull_chunk": true` |

Why `--prefix-match-unit`: LMCache stores the tail at a point on vLLM's hit
grid `g` (see [Which tails are stored](#which-tails-are-stored)). For a Mamba
hybrid, vLLM sets `g` to its block size by default, and the chunk is a
multiple of that. With a one-block chunk (Qwen3.8-27B on vLLM 0.33: block 832,
chunk 832) every grid point is a chunk boundary, so no tail is ever stored.
With `--prefix-match-unit 32` on Qwen3.8-27B and a 4,903-token prompt, a
repeated prompt hits 4,896 tokens instead of 4,160.

Requirements, checked at startup:

- LMCache-driven transfer mode (the CUDA default).
- No `lmcache.mp.lazy_offload`.
- Speculative decoding (EAGLE / MTP) only for attention models and
  align-mode Mamba hybrids; see [Speculative decoding](#speculative-decoding).
- No compressed-attention model with a per-request ring (DeepSeek-V4.1,
  GLM-5.3, Qwen3.8-Flash-Next; see [Limits](#limits)).
- For Mamba hybrids, a vLLM whose `SchedulerOutput` has
  `kv_connector_block_state`.

## Parameters: what is sent and where it goes

```text
 user / deployment                       vLLM scheduler process              LMCache server
 -----------------                       ----------------------              --------------
 extra_config                            LMCacheMPConnector
   lmcache.mp.save_unfull_chunk ──────>    reads once at startup
 vllm serve --prefix-match-unit ──────>    grid g = vLLM hash_block_size
 request kv_transfer_params                tracker.request_configs
   lmcache.temporary_unfull_chunk ────>    (copied like any lmcache.* key)
 vLLM (Mamba only)                         │
   kv_connector_block_state ──────────>    picks tail boundaries + state blocks
                                           │
                                           ├─ LOOKUP key ──────────────────────> LookupModule
                                           │    end = lookup length L (unaligned)    probes tails, locks one
                                           │    request_configs:                     replies in tokens
                                           │      lmcache.hint.unfull_chunk_grid = g
                                           │
                                           └─ LoadStoreOp ─> vLLM worker process
                                                end = B (unaligned)   │
                                                                      ├─ STORE / RETRIEVE key ─> LMCacheDrivenTransfer
                                                                      │    end = B (unaligned)       copies the unfull object
                                                                      │    request_configs:          ─> StorageManager
                                                                      │      temporary flag              .reserve_write(is_temporary)
```

No new field travels on the wire. A tail is addressed by an `end` that is not
a multiple of `C`: the key's range is then `[start, kC)` in full chunks plus
the unfull chunk `[kC, end)`.

| Parameter | Set by | Sent as | Read by |
|---|---|---|---|
| `lmcache.mp.save_unfull_chunk` | deployment | vLLM `kv_connector_extra_config` | `LMCacheMPConnector` (scheduler and worker) at startup. Turns on everything below. |
| `--prefix-match-unit` | deployment | `vllm serve` flag | vLLM. It sets `hash_block_size`, which the connector uses as the grid `g`. |
| `lmcache.temporary_unfull_chunk` | client, per request | `kv_transfer_params` → `request_configs` on the STORE key | `LMCacheDrivenTransfer`, which passes `is_temporary=True` to `StorageManager.reserve_write`. |
| `lmcache.hint.unfull_chunk_grid` | connector | `request_configs` on every LOOKUP key | `LookupModule`, to know which tail lengths to probe. Without it the server probes only the lookup length. |
| unaligned `end` | connector (LOOKUP, FREE_LOOKUP_LOCKS), worker adapter (STORE, RETRIEVE) | the existing `IPCCacheServerKey.end` | `LookupModule` (probe and release the tail), `LMCacheDrivenTransfer` (copy the tail). |
| `kv_connector_block_state.boundary_state_offloads` | vLLM | `SchedulerOutput` | Connector, Mamba hybrids only: which boundaries have a saved state and in which block. |

A connector with the feature off sends an aligned LOOKUP `end` and no grid
hint, so the server never hands it a tail it cannot load. The other transfer
paths (engine-driven, qstore, server transfer) still floor an unaligned `end`.
A key carrying client-computed `chunk_hashes` instead of tokens has hashes for
complete chunks only, so it never addresses a tail on any path: its `end` is
floored and the lookup does not probe tail lengths for it.

## Interface changes

Wire / IPC:

| Interface | Change |
|---|---|
| `IPCCacheServerKey` | No new field. New method `has_unfull_chunk(chunk_size)`: `end % chunk_size != 0` for a key carrying tokens; always false for a key carrying `chunk_hashes`. |
| QUERY_PREFETCH_STATUS / WAIT_PREFETCH_STATUS reply | **Always a token count** now, for every lookup (was a chunk count). It is a multiple of `C` unless the hit ends with a tail. Every MP client is updated (vLLM `LookupState`, SGLang, TensorRT-LLM, ATOM, SDK, `lmcache bench server`); server and clients must be upgraded together. |
| STORE / RETRIEVE on the LMCache-driven path | An unaligned `end` now also stores or loads the tail `[kC, end)`; its block IDs follow the full chunks' in every group. vLLM, SGLang, TensorRT-LLM, the SDK and the bench send aligned ends unless they mean a tail; ATOM's ranges come from ATOM. |
| FREE_LOOKUP_LOCKS | An unaligned `end`, of the key or of an extra range, also frees the tail ending exactly there. |

Server:

| Interface | Change |
|---|---|
| `MPCacheServerContext` | `resolve_unfull_chunk_obj_keys(key, object_group_ids, token_hasher)` uses the registered hasher to resolve the tail's object key per group and tag it with the effective chunk size. Each key has `extra_attributes[UNFULL_CHUNK_ATTRIBUTE]` (`"_lmcache_internal.unfull_chunk"`) set to `True`: the write policy places it in the unfull-chunk L1, and the store controller never sends it to L2. The mark is not part of the key's identity. When the tail replaces one the request's own lookup locked, the keys also carry `REPLACES_UNFULL_CHUNK_ATTRIBUTE` (see [Replaced tails](#replaced-tails)). `resolve_obj_keys` floors `end` to a full chunk boundary. |
| `api` | New `UNFULL_CHUNK_ATTRIBUTE` and `is_unfull_chunk(key)`; it replaces `L1_ONLY_ATTRIBUTE`. `is_l1_only(key)` keeps its meaning (the object must never be stored to L2) and is true for unfull-chunk keys. New `REPLACES_UNFULL_CHUNK_ATTRIBUTE` (`"_lmcache_internal.replaces_unfull_chunk"`): on a new tail's key, the chunk hash of the tail it replaces (see [Replaced tails](#replaced-tails)). |
| `Session` | New `get_unfull_chunk_hash(boundary)`. No tail lookup state: the tail's L1 owners join the chunks' owners through the existing `record_prefetch_result`. |
| `LookupModule.query_prefetch_status` / `wait_prefetch_status` / `free_lookup_locks` | Token reply and tail release as above. |
| `LayoutDescRegistry.register` | New argument `group_unfull_chunk_layout_descs`. New `find_group_unfull_chunk_layout_descs()`, which falls back to the full-chunk layouts. |
| `StorageManager` | `reserve_write` gets `is_temporary: bool = False`. It creates the unfull-chunk L1 (see [Where tails live](#where-tails-live)) after the configured L1s, through the same path. |
| `DefaultWritePolicy` | Places unfull-chunk keys (`is_unfull_chunk`) in the L1 tagged `_unfull_chunks` and the rest in the first L1, as before. Without that L1 it logs a warning and places unfull-chunk keys in the first L1; callers store tails only when `stores_unfull_chunks` is `True`, so this does not happen in serving. |
| `StoreController` | Never queues a key for which `is_l1_only` is true, so no store policy sends a tail to L2. The `StorePolicy` interface is unchanged. |
| `config` | New `--unfull-chunk-l1-size-gb` (default `0`) and `StorageManagerConfig.unfull_chunk_l1_size_in_bytes`: above 0, initialization appends the unfull-chunk L1's configuration (reserved tag `_unfull_chunks`) to `l1_manager_configs`. |
| `eviction_policy` | New `FIFOEvictionPolicy`: LRU bookkeeping that ignores touches. Used by the unfull-chunk L1 only; not a `--eviction-policy` choice. A key carrying `REPLACES_UNFULL_CHUNK_ATTRIBUTE` moves the key it names to the eviction end once its write finishes (`on_keys_created`); its reservation (`on_keys_reserved`) only tracks it. |
| `MPCacheServerContext` | New `stores_unfull_chunks`: `True` when the storage manager config it was built from has an unfull-chunk L1. Without one `LMCacheDrivenTransfer` writes no tail (the STORE mask reports it unstored) and still writes the full chunks. |
| `group_view.slice_block_ids_per_group` | New keyword `include_unfull_chunk`: `end` may be unaligned, and the slice keeps the block holding the last token (ceil instead of floor). |
| `BaseCacheContext` (CPU, CUDA, NPU, MUSA) | New `get_temp_staging_buffer(num_bytes)`: the start of the transfer staging buffer as one flat region (GDS-registered where the buffer is), or `None` if the buffer is smaller. Tail objects with a lead block stage there. |
| `object_group_transfer` | New functions: `has_unfull_chunk_lead_block`, `get_unfull_chunk_layout_desc`, `trim_unfull_chunk_block_ids`, `DeferredBlockIds`, `get_unfull_chunk_staging_buffer`, `transfer_unfull_chunk`, `split_unfull_chunk_block_ids`; in `direct_copy`, `run_unfull_chunk_direct_transfer`, offered through `DMAContext.maybe_execute_unfull_chunk_transfer`. The CUDA copy kernel and the direct-copy executor are **unchanged**. |
| `MP_LOOKUP_PREFETCH_END` event | New fields `unfull_chunk_boundary`, `unfull_chunk_probes` (tail lengths checked). |

vLLM integration:

| Interface | Change |
|---|---|
| `LMCacheMPSchedulerAdapter.maybe_submit_lookup_request` | New argument `include_unfull_chunk`: send the unaligned lookup length instead of flooring it. The only adapter change. |
| `LMCacheMPRequestTracker` | New fields `unfull_chunk_boundaries` (tails already stored or hit) and `ends_at_prompt` (`max_tokens == 1`). |
| `LMCacheMPRequestMetadata` | New `GetUnfullChunkStoreMetadata(...)`: builds the tail store ops. |
| `kv_cache_groups` | New `is_per_request_state_spec`, `is_align_mode_mamba_spec`, `is_windowed_group` (a prefix-cacheable sliding-window, chunked-local or Mamba group; see [Full-prompt hit](#full-prompt-hit)). |

## How it works

Terms:

- `C`: LMCache chunk size. `P`: prompt length. `T`: tokens per block.
- **Boundary `B`**: a token count. "The tail at `B`" covers the first `B`
  tokens. vLLM uses the same word (`boundary_tokens`).
- **Unfull chunk**: tokens `[kC, B)` with `kC = floor(B / C) * C` and
  `0 < B - kC < C`.
- **Hit grid `g`**: the token counts where vLLM's prefix cache can resume.
  For Mamba hybrids it is vLLM's `hash_block_size`; otherwise the scheduler
  block. A tail exists only when `g < C`.

### Which tails are stored

| Tail | Boundary | Stored by | Used by |
|---|---|---|---|
| Grid | `B = floor((P - 1) / g) * g` | every request | a later request with the same prefix: the same prompt again, or the next round of a chat |
| Exact | `B = P` | requests that end at the prompt (`max_tokens == 1`, e.g. a disaggregated prefill) | the disaggregated decode, which continues exactly where the prefill stopped |

Why the grid tail stops below `P`:

- vLLM always recomputes the last prompt token to get its logits, so a later
  request resumes at `P - 1` at most.
- A Mamba state exists only where vLLM saved one, and vLLM saves states on the
  grid. It hands the saved block to the connector as a *boundary-state block*:
  a copy that later steps do not overwrite, so storing it while the request
  keeps decoding is safe.
- The lookup does not know where an earlier request's tail ended. Keeping all
  tails on the grid means it has at most `C / g` lengths to try.

For PD with windowed groups (`is_windowed_group`: sliding-window,
chunked-local, or Mamba), the decode reserves the last prompt token and looks
up `P - 1`, whereas the exact tail holds the state at `P`, so they do not match
yet. The decode hits the grid tail instead and recomputes `P - 1 - B < g` extra
tokens. They will match once the prefill stops at `P - 1`, like NIXL does (a
separate P/D change).

### Key

```text
unfull_hash = H(tokens[kC:B], prefix = chunk_hash[k-1])
```

The tail is hashed like the next full chunk, chained from the hash of the
chunks before it. All supported hash functions include the token count, so a
tail never has the same key as a full chunk. This matters: a temporary tail
with a full chunk's key would make `reserve_write` fail with
`KEY_NOT_WRITABLE`. A new hash function must keep this property.

### Store

```text
connector (scheduler)                 worker                     server
STORE [kC, B)                         blocks: ceil(B / T)        one object per object group,
  Mamba: boundary-state block           per group                temporary if requested
  as that group's last block
```

- **Mamba hybrids**: vLLM lists the boundary-state blocks it offers this step
  in `kv_connector_block_state`. Each offered boundary inside the prompt's last
  chunk (`kC < B <= P - 1`) that every Mamba group has is stored as a tail.
  The connector uses vLLM's choice and does not re-derive it.
- **Other models**: `B = floor((P - 1) / g) * g`, stored once the step that
  computes it is scheduled. Blocks come from the block table.
- **Requests that end at the prompt**: also store the exact tail `[kC, P)`
  once the prompt is computed, all blocks from the block table. Skipped when
  `P` is a multiple of `C`, and for align-mode Mamba hybrids under
  speculative decoding (below).
- A tail is a store of its own, with no full chunk in it. vLLM hands over the
  Mamba state one step after computing `B`, usually after the full chunks
  were stored. So one request can send two stores in one step. The worker
  keeps only the latest store future, which is safe because one worker's
  stores run in order on the server.
- **Pinning**: a boundary-state block is not in the request's block table and
  vLLM would free it once the request moves on. The connector pins it
  (`BlockPool.touch`) when it queues the store, through its own
  `StorePins` (in `lmcache_mp_metadata.py`, so the adapter stays free of
  vLLM types), and the store carries the pin's id (`LoadStoreOp.pin_id`). Each worker reports the id once its store ended,
  in the connector's worker metadata (`LMCacheMPWorkerMetadata.ended_pins`,
  summed over the workers by `aggregate()`), and the block is unpinned once
  every worker has reported it: one to a few steps after the store, not
  after the request's decode. Whatever a request still pins is unpinned when
  it shows up in `finished_sending`. The detached Mamba checkpoint a
  full-chunk store reads in place of its table slot is pinned and released
  the same way.
- Each tail is stored once (`tracker.unfull_chunk_boundaries`), and not at
  all if the request's own lookup already hit it.
- Blocks below `B` must not change after the store is sent. Attention rows
  below `B` are never rewritten, and the Mamba block is a copy, so this
  holds.

### Speculative decoding

With EAGLE / MTP, the model also runs on draft tokens placed after the prompt.
The question is whether that work can change what a tail reads. Example with
`C = 32`, `g = 16`, `P = 50` and two draft tokens per step:

```text
tokens   0               32       48  50
         |   full chunk   |  tail  |  ..|  new and draft tokens ->
                                   ^   ^
                        grid tail end  P

grid tail  [32, 48)   stored for every request
exact tail [32, 50)   stored only for a request that ends at its prompt
```

| Model | Grid tail | Exact tail |
|---|---|---|
| Attention | stored | stored |
| Align-mode Mamba hybrid | stored | not stored |
| Mamba hybrid in `mamba_cache_mode="all"` | rejected at startup | rejected at startup |

**Attention.** Attention keeps one KV row per token. Decode and draft tokens
write rows 50 and up; the tails read rows 32-47 and 32-49. They never
overlap, so both tails are stored.

**Align-mode Mamba.** Mamba keeps one running state that every token updates,
not one row per token.

- Grid tail: for the state at 48, vLLM makes a separate snapshot copy (the
  boundary-state block) and hands it to the connector. Drafts never touch the
  copy: vLLM offers only blocks it has hashed, and relocates only unhashed
  speculative blocks (`MambaManager._relocate_speculative_block` asserts
  this). The grid tail is stored.
- Exact tail: there is no snapshot at 50. LMCache would read the live state
  block, which the drafts may already have advanced past 50, and which
  vLLM may have moved to another block. It could save the wrong state under
  the key for 50, so the exact tail is skipped. A later decode hits the grid
  tail `[32, 48)` instead and recomputes tokens 48-49 (fewer than `g`).

**Mamba in `mamba_cache_mode="all"`.** vLLM makes no snapshot copies in this
mode, so both tails would read the live state block, which drafts can
advance. LMCache refuses to start with `save_unfull_chunk` and a draft model.
(`"none"` is rejected for every Mamba hybrid, with or without a draft.)

One side effect is shared with every full chunk: the draft model's KV at a
tail's last position was computed from the token after the tail. A later hit
can lower draft acceptance a little but never changes the output.

### Lookup

```text
LOOKUP [0, L), L unaligned, hint unfull_chunk_grid = g
  stage 1, full chunks (main lookup): one prefetch      -> k full chunks hit
  stage 2, tail (when stage 1 finishes), only inside chunk k:
       candidate lengths, longest first:
         L itself (if inside chunk k)
         floor(min(L, kC + C - 1) / g) * g, then - g, ... while > kC
       one L1-only prefetch per length; stop at the first one that locks
  reply in tokens: the tail length e, or k * C if no tail was locked
```

Example, `C = 128`, `g = 16`, `P = 337`: the prompt stores chunks `[0, 256)`
and the tail `[256, 336)`. The same prompt looks up `L = 336`, hits both
chunks, tries `336` first and hits. A next round with 900 tokens hits the same
two chunks (round 1 stored no chunk `[256, 384)`), tries `368, 352, 336` and
hits `336`.

- A prompt shorter than one chunk (`L < C`) has no full chunk: stage 1 is
  skipped (`k = 0`) and stage 2 searches chunk 0, so a repeat of the prompt
  hits its own tail. With the feature off its lookup end is 0 and nothing is
  probed (`early_exit_reason = "empty_chunk_hashes"`).
- Stage 2 searches only the chunk after the full-chunk hit. With 256 tokens
  of chunks and a 32-token tail stored, a 1000-token lookup tries tail lengths
  between 256 and the next chunk boundary, never near 1000.
- Each candidate is tried with its own prefetch that never goes to L2
  (`allowed_l2_memory_tags` is empty), so it finishes right away. It locks
  only when every object group and every KV rank hit, and takes
  `num_kv_readers` read locks per key, like a chunk; a partial hit releases
  what it locked. Shorter candidates are never tried once a longer one locks,
  so a read-once tail below the hit is not deleted by the lookup.
- FREE_LOOKUP_LOCKS frees the tail at every unaligned end it is sent, of
  its key or of an extra range, without consulting the session's lock
  record. Clients keep the rule that makes this safe: an unaligned end is a
  lookup's hit boundary. The vLLM connector floors the end it frees at
  vLLM's own hit (the retrieve releases that chunk), and sends unaligned
  extra ranges only for an abandoned lookup's range and for the hit beyond
  what a full-prompt hit reports; the SGLang and ATOM adapters, whose
  lookups never lock a tail, floor every end.
- The tail's L1 owners are recorded with the chunks' owners and route each
  released key to the L1 that holds it. A key the record does not name (an
  abandoned lookup's that the re-lookup did not lock again) is found by
  probing the L1s for its read-locked copy, with a warning: it is
  uncommon, and a client sending an `end` that is not a hit boundary
  shows up the same way.
- Stage 2 hashes each candidate from the lookup key's own tokens, chaining
  from its hit chunks, and FREE_LOOKUP_LOCKS hashes the tail from its own key
  the same way. Neither reads the request's session tokens: the session
  holds the tokens of whichever message of the request was handled last, and
  a store or retrieve of the request's earlier, shorter prompt can be handled
  between the lookup and its status query or free. Hashed from the session,
  the tail could end beyond the session's tokens (the status query raised at
  every poll and the request hung) or be hashed from tokens that are not the
  lookup's.
- **Several servers**: if they report different hits, the client keeps only
  the full chunks every server hit and frees each server's locks above that,
  its tail included.
- **Overlap with vLLM's prefix cache**: vLLM may already hold `n` tokens
  with `kC < n < B`. The lookup starts at `kC` (vLLM's hit floored to a
  chunk, #5383), so it still locks the tail, like any chunk that straddles
  vLLM's hit. The retrieve then skips `[kC, n)` (see Retrieve), and the hit
  stays `B`.

### Retrieve

A hit that ends mid-chunk is loaded as one RETRIEVE `[start, e)`, `e`
unaligned. The tail's block IDs follow the full chunks' in every
group. The server copies the full chunks as before, then the tail, in the same
transaction: same wait on the producer event, all-or-nothing commit, same
lock release.

- Sliding-window groups need the window that ends at `B`, which can start in
  chunk `k - 1`. The chunk retrieve already restores that earlier part; the
  tail restores the rest.
- Mamba groups need only the block with the state at `B`. On retrieve it is
  the last block of the tail range, where vLLM expects a resumed request's
  state.
- `skip_first_n_tokens` (vLLM's hit minus `start`) protects blocks vLLM
  already shares with other requests. It counts from `start`, so it reaches
  the tail only when the range has no full chunk (`start = kC`). The tail
  then does not write its blocks below `n`: they are added to the
  kernel's `skip_prefix_n_blocks`, and a lead block below `n` is not copied.
  `n` is aligned to every group's block, so the skip is whole blocks. The
  Mamba block (state at `B > n`) is always written.

### Full-prompt hit

A hit `e = P` covers the whole prompt. vLLM recomputes the last prompt token
to sample the next one, and what the connector reports decides which blocks
vLLM allocates:

| Case | Reported | Retrieve |
|---|---|---|
| Full attention only (default) | `P`, as vLLM's Offloading and Nixl connectors do. The load is async; vLLM allocates blocks for `P` tokens and rolls back to `P - 1` itself. | `[start, P)` |
| vLLM already holds `P - 1` tokens | `0` (load nothing, as before #6751) | none; FREE_LOOKUP_LOCKS with `end = P` frees every lock, the tail's included |
| A windowed group: sliding window, chunked local or Mamba (`is_windowed_group`) | Lookup reserves the last token (`end = P - 1`), so a full-prompt hit reaches at most the grid tail `floor((P - 1) / g) * g` (or `floor((P - 1) / C) * C` with `save_unfull_chunk` off). If a mocked/custom adapter still returns `P`, the connector defensively reports `P - 1`. | `[start, B)` (grid tail with `save_unfull_chunk` on; full chunks `[start, floor((P - 1) / C) * C)` with it off) |
| SWA bounded replay (DeepSeek-V4.1) | the last chunk boundary below `P` | `[start, kC)`, `[kC, P)` released |

Why windowed groups reserve the last token at lookup time: with `P` reported,
vLLM's `SlidingWindowManager` null-pads every block below token `P - W + 1`,
then recomputes token `P - 1`, whose window starts at `P - W`. When
`P = W - 1 (mod T)` that token's block is the null block (`T = 16`, `W = 64`:
`P = 207, 223, ...`). Even when reporting `P - 1` after a full-prompt lookup
of `P`, on a chunk-aligned prompt (`P % C == 0`) vLLM only allocates and caches
the trailing `W / T` SWA blocks up to block `P / T - 1`, leaving `W / T - 1`
blocks below `(P - 1) // T` so every identical repeat misses vLLM's GPU prefix
cache and reloads from LMCache. Reserving the last token before lookup aligns
the lookup end to `floor((P - 1) / g) * g` (hitting the grid tail in PD and on
repeats when `save_unfull_chunk` is on) and ensures `LookupModule` prefetches
and read-locks the exact trailing SWA window ending there. In default mode
(`save_unfull_chunk` off), the trade-off is that the first full hit of a prompt
recomputes up to `C - 1` extra tokens beyond the last token vLLM already
recomputes (up to `C` tokens total when `P % C == 0`), so vLLM caches the full
sliding-window tail and subsequent repeats hit GPU memory directly without
reloading from LMCache. Since the chunk size is a multiple of every group's
block, every case above retrieves only into blocks vLLM allocated.

### Object layout

A tail is one object per object group with the **same layout as a full
chunk**, so no new kernel is needed. It just has fewer real blocks.

The copy kernel expects exactly `keep` blocks per object (`keep` = all blocks
of a chunk for full attention, the window's blocks for sliding window, one
block for Mamba). The block list is cut to its last `min(n, keep)` blocks and
then padded at the front with placeholder IDs. The kernel's existing
`skip_prefix_n_blocks` argument skips the padding, so it is never read or
written:

```text
full attention, keep = 16, 3 real blocks:
  block ids : [b0 b0 b0 ... b0 | b0 b1 b2]     (13 placeholders + 3 real)
  skip      : 13
  object    : slots 0..12 untouched, slots 13..15 <- b0 b1 b2
```

Store and load pad the same way, so block `i` lands in the same slot both
times. An object group whose tail blocks are all null stores nothing.

`transfer_unfull_chunk` offers each object to the DMA context of the engine
the object selects, as the full-chunk dispatch offers a run
(`lmcache_driven_transfer_copy_paths.md`):

| Object | Path |
|---|---|
| Host memory, batch memcpy available, every kernel group of the object group on a layout the copy engine supports | `direct`: `GpuDmaContext` hands the fitted host block ids to `run_unfull_chunk_direct_transfer`, one `execute_direct_copy_transfer` call per object: one group entry per kernel group at its region's offset, the padding and engine-held blocks as `skip_prefix_n_blocks`. Only the real blocks cross; the padding slots and an unused lead region are neither read nor written. |
| Anything else (storage-backed object, ineligible layout, no batch memcpy) | staged: the whole object through the staging buffer, then the block kernels. |

Both paths put block `i` at the same bytes of the object, so a tail stored
by one is loaded by the other. On a direct store the bytes the copy skips
keep whatever L1 memory held; nothing reads them, since a load copies the
same blocks and a staged load's kernels skip them. `transfer_unfull_chunk`
returns the bytes that crossed between L1 and the GPU, which the handlers
report in the transfer's `total_bytes`: the copied blocks on the direct
path, the object's size on the staged path.

The handlers fit the tail's block ids on the host
(`trim_unfull_chunk_block_ids`) and hand them over as one `DeferredBlockIds`
per transfer. The direct path reads the host lists only. The ids are copied
to the GPU's block id buffer only when an object takes the staged path, once
for all the objects of the transfer, right before that object's kernels on
the same stream. A tail moved by the direct path alone stages no ids, so its
copy does not wait behind a host-to-GPU copy of the ids.

#### Window lead block

This case is only for sliding-window groups with window `W < C`.

Such a group keeps `keep = W / T` blocks per chunk. The next token after `B`
looks at tokens `[B - W + 1, B)`. A full chunk ends on a block edge, so that
range fits in `keep` blocks. A tail can end inside a block, and then the range
touches `keep + 1` blocks. Example with `T = 4`, `W = 8`, `keep = 2`, a tail
of `n` tokens:

```text
n = 9   window [2, 9)   blocks 0 1 2   -> keep + 1, lead block 0
n = 11  window [4, 11)  blocks 1 2     -> keep
n = 13  window [6, 13)  blocks 1 2 3   -> keep + 1, lead block 1
```

The extra first block is the *lead block*. Both sides work out whether it is
needed from `B mod C`, so no extra metadata is sent. (NIXL covers the same
overlap for P/D with `cdiv(W, T) + 1` window blocks. This assumes `W` is a
multiple of `T`.)

- Layout: the tail object uses `get_unfull_chunk_layout_desc`: the full-chunk
  layout, plus one single-block region per such group, **appended at the
  end**. All regular regions keep their offsets, and full-chunk objects are
  unchanged. The server registers these layouts next to the full-chunk ones
  for the lookup's L1 prefetch.
- Copy: the regular copy runs as before; the lead block is one more launch of
  the same kernel with one block (on the direct path, one more group entry of
  one block at the lead region's offset). The object is larger than one
  (batch, object-group) slot of the staging buffer, so it stages at the
  start of that buffer (`get_unfull_chunk_staging_buffer`, through
  `BaseCacheContext.get_temp_staging_buffer`), spanning the following slots.
  Transfers on the stream run in order, so nothing else uses those slots
  meanwhile. The buffer is registered for GDS, so a GDS-backed L1 can hold
  the object like any other. A tail that does not fit (`None`) is not stored,
  so a retrieve never meets one. With 4 batch slots this cannot happen: each
  lead region is one block, no larger than the regular region it follows.
- On the decode side the lead block is the first block vLLM keeps
  (`get_num_skipped_tokens = B - W + 1`), so it is allocated, not null.
- A sliding-window model's grid is its scheduler block, which is a whole
  number of window blocks, so its grid tails end on block edges and never
  need a lead block. The lead block matters for models whose grid is finer
  than their window blocks, and for exact tails.

### Where tails live

- Tails go to an L1 of their own, the *unfull-chunk L1*. When
  `--unfull-chunk-l1-size-gb` is above 0, `StorageManagerConfig`
  initialization appends its configuration (tag `_unfull_chunks`) to
  `l1_manager_configs`, and everything else follows the multi-L1 code path:
  the storage manager creates it with the other L1s, with an eviction
  controller and a store controller, the prefetch controller looks keys up
  in it, and owner-routed reads, deletes and status cover it. Its size is in
  addition to `--l1-size-gb`. Without it the server stores no tails.
- The write policy selects it by the key's unfull-chunk mark
  (`UNFULL_CHUNK_ATTRIBUTE`): `DefaultWritePolicy` places those keys there
  and every other key in the first L1. Tail keys have their own hashes, so a
  lookup finds a tail only there. `LMCacheDrivenTransfer` only marks keys and
  keeps no state.
- With it the server has two L1s, so the multi-L1 behaviour applies: reads
  are routed by the L1 owners the lookup recorded, `report_status` lists the
  L1s by tag, and the engine-driven SHM transfer pool is off, as for any
  multi-L1 configuration (tails need the `lmcache_driven` transfer mode,
  which does not use it). P2P is not supported with an unfull-chunk L1: it
  needs exactly one local DRAM L1 and refuses to start with two (see
  Limits).
- Tail keys are L1-only (`is_l1_only`), and its store controller never
  queues such a key, so tails never reach L2 under any store policy, and its own eviction frees them, so tails also
  work under `skip_l1` and `noop` eviction, neither of which would free a
  tail from the main L1.
- Eviction is fixed: FIFO, from 95% full, 5% of the pool at a time. A read
  does not refresh a tail: in a chat the request that reads a tail stores a
  newer one seconds later, so refreshing on read would keep exactly the
  tails nobody reads again. In a replay of an eight-hour Kimi K3.1 Pro agent
  trace (8 ranks, a 250 GiB pool) store order lost 360 next-round tail hits
  an hour (7.8%) where LRU lost 402, both at 95% / 5%. A tail store that
  finds the pool full is skipped (the STORE mask reports it unstored). The
  5% above the watermark is a thin margin (about 11 tails in that replay),
  so this relies on the eviction controller's 1 s check: no store failed at
  that period, but stores started to fail at 5 s.
- DRAM only, with the main L1's lock TTLs, alignment and lazy allocation
  setting (with its initial size);
  no shared memory, hugepages or Device-DAX.

### Replaced tails

A request reads the tail its lookup locked and then stores its own prompt,
which reaches further: a longer tail of the same chunk, or one in a later
chunk once the old tail's chunk is full. From then on no lookup of that
conversation asks for the old tail, yet in store order it would stay until
it is the oldest, and every such dead tail pushes out a tail that a next
round still waits for. So the new tail names the old one, and the
unfull-chunk L1's eviction policy evicts the old one first:

```
round 1 stores tail T1 (boundary 18,432)
round 2 lookup: 1 full chunk + T1 locked     session: hit chunks 1, owners {..., T1}
round 2 store:  new tail T2 (boundary 22,528, on the grid)
                T2.extra_attributes["_lmcache_internal.replaces_unfull_chunk"] = hash(T1)
finish_write(T2) -> FIFOEvictionPolicy.on_keys_created([T2]) -> T1 to the eviction end
next eviction pass: T1 goes first (unless a reader still holds it locked)
```

- `MPCacheServerContext.resolve_unfull_chunk_obj_keys` names the old tail
  when it resolves the new tail's keys, from the request's session as the
  lookup left it: the old tail
  lies in the chunk after the lookup's full-chunk hit, at the lookup's end
  or a point of its grid (`lmcache.hint.unfull_chunk_grid`) below the new
  tail; it is the candidate whose hash is among the keys the lookup locked.
  It names one only when the new tail ends on that grid, the lookup's (the
  connector sends the hint with lookups, not with stores): a longer prompt's
  lookup probes no other point, so a tail off the grid (an exact one)
  replaces nothing.
- The mark rides on the store's own keys to `finish_write`, so the old tail
  is demoted only once its successor is committed, per object group and per
  rank. A store that fails demotes nothing; a temporary tail is not tracked
  by the eviction policy and demotes nothing either.
- Nothing is deleted at once and nothing new is called: the old tail stays
  readable until the next eviction pass reaches it, and a tail another
  request holds locked (a branch reading the same prefix) is skipped like
  any locked key. A conversation that later branches from the old point (an
  edit or a regenerate of an earlier turn) may find no tail there and
  computes those tokens again, less than one chunk.
- A prompt whose last grid point is a chunk boundary stores no tail, so it
  names nothing, although the full chunk it stores covers the old tail: the
  old tail ages out in store order. In the replay below that is about 13% of
  the replaced tails.

In the replay above (store order, 95% / 5%, 250 GiB; eight recorded
hours), next rounds that lose their tail fell from 357 to 368 an hour (7.7
to 7.8%) to 103 to 104 (2.1 to 2.3%). A delete at the replacing store,
which also covers the full-chunk case above, loses 65 to 67 (1.3 to 1.5%);
naming that case too would bring the demotion level with it (67 to 68).
With the demotion the pool stays as full as without it: an eviction pass
about every 10 s (about 80 an hour with a delete), and no tail store failed
with the eviction loop at 1 or 2 s (1.5 to 9.4 an hour at 5 s). Demoting
every tail a lookup reads instead loses 588 (12.7%), more than doing
nothing: many follow-ups read a tail and grow by less than a grid step, so
the tail they read is still the live one. Measured on the same agent load
(Kimi K3.1 Pro, 8x B300) with an earlier form of the tail bound (the newest
160 tails per engine rank) and a delete, removing replaced tails raised total
throughput from 208,962 to 214,109 tokens a second (+2.5%).

### Temporary tails and locks

- `"lmcache.temporary_unfull_chunk": true` stores the request's tail as
  temporary. L1 deletes it when its last read lock is released. If nobody
  reads it, the unfull-chunk L1 evicts it in store order like any other tail.
- Tail read locks are released by:
  - each worker's retrieve, one lock per key;
  - FREE_LOOKUP_LOCKS whose `end` equals the tail length (no retrieve is
    needed because vLLM holds the whole hit, or the servers disagreed);
  - otherwise the read-lock TTL, like a chunk lock.

## Limits

- **Compressed-attention models are not supported** (QSA, DSA kpool, DSV4.1
  compressor) and are rejected at startup. Resuming mid-chunk needs the raw
  keys of the open compression group, which vLLM keeps in a per-request ring
  (`CircularBufferSpec`) that LMCache does not store (#5042). Storing the ring
  is a follow-up.
- Tails are served from the unfull-chunk L1 only (see
  [Where tails live](#where-tails-live)), so they are never offloaded to L2
  and are not shared over P2P L1. Tails an older version already copied to L2
  are not read by the tail lookup; only L2 eviction, where configured,
  removes them. Looking tails up in L2, and P2P lookup of tails for
  LMCache-native PD, are follow-ups.
- P2P does not start on a server with an unfull-chunk L1, so tails and P2P
  cannot be used together yet. Letting P2P use the first local DRAM L1 is a
  follow-up.
- A tail reserves the lead blocks of its narrow-window groups even when the
  engine already holds them and they are not written; not reserving them
  would let the same unfull-chunk L1 hold more tails. A follow-up.
- A lookup tries up to `C / g` tail lengths, one L1-only prefetch (and one
  hash) each. The count is in `MP_LOOKUP_PREFETCH_END` (`unfull_chunk_probes`).
- Requests with `max_tokens == 1` always store an exact tail. Without PD
  nobody reads it, so it only costs L1 space.
- Mamba backends that save the prompt-tail state inside a prefill chunk offer
  no boundary-state block for it, so only block-end boundaries are stored.
- Sliding-window blocks below the window can be freed while a tail store is in
  flight, the same risk as for full-chunk sliding-window stores.
- Only prompt tails are stored. A next round hits the previous round's prompt
  tail, not its generated tokens.
- vLLM must accept an external hit that is not block-aligned (current vLLM
  does). DSV4.1 with bounded-replay SWA still replays its window after a load,
  because LMCache reports only the prefix-cacheable groups as loaded.
