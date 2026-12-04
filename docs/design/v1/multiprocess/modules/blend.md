# Blend server (`lmcache/v1/multiprocess/modules/blend/`)

The blend module implements **non-prefix KV reuse** on the LMCache
multiprocess server.

## Package layout

```text
blend/
├── module.py            BlendModule: mixin composition, __init__ (all state),
│                        get_handlers, protocol handshake, liveness, close
├── lookup.py            LookupMixin — CB_UNIFIED_LOOKUP FSM: prefix leg,
│                        local fingerprint match, coordinator leg, sparse leg
├── registration.py      RegistrationMixin — CB_(UN)REGISTER_ROPE (rope
│                        state attach/detach)
├── store.py             StoreMixin — the STORE shadow: async fingerprint
│                        registration + drainers
├── retrieve.py          RetrieveMixin — CB_RETRIEVE_PRE_COMPUTED: planning
│                        section (invariant specs + flat int64 work tables)
│                        first, then the handler
├── fingerprint_eviction.py
│                        FingerprintEvictionMixin — storage key events from
│                        the event bus; pure: FingerprintEvictionTracker
│                        (which chunks lost a key for good)
├── matcher.py           pure: BlendTokenRangeMatcher (fingerprint index)
├── reorder.py           pure: PromptStore + plan() — the CB_REORDER_PLAN
│                        planner (opt-in)
├── rope.py              pure: _CBRopeState, rope geometry rules
└── read_set.py          pure: per-leg object-group read sets and key
                         expansion
```

The pure modules have no server context, streams, or event bus — they are
CPU-testable by import. All mutable state is created in
`BlendModule.__init__`; mixin methods share it on `self`.

## Wire contract

The existing ZMQ request IDs are frozen for compatibility; payload and response
types come from the typed `RequestClient` contract. An incompatible shape
change requires a **new operation name**, never a changed existing contract.

| RPC | Payload → Response | Semantics |
|---|---|---|
| `CB_REGISTER_ROPE` | `(instance_id, cos_sin_ipc[], head_size, is_neox, group_to_cache[], group_rot[][])` → `None` | idempotent; strips baked mscale; MLA must declare its rope window; zero caches = NoPE. A `group_rot` entry is `[]` (skip), `[offset, width]` on a float row, or `[offset, width, at_scalar]` to rotate a uint8 row through a float view (offset and width in view elements) |
| `CB_UNREGISTER_ROPE` | `(instance_id)` → `None` | KV cache stays registered |
| `CB_UNIFIED_LOOKUP` | `(key, tp_size)` → `CBUnifiedLookupResult \| None` | submit-once / poll-on-recall; `None` = defer, client re-issues |
| `CB_RETRIEVE_PRE_COMPUTED` | `(key, matches[], gpu_block_ids[][], instance_id, event_ipc)` → `(event_ipc, scatter_ran)` | event is server-recorded; may be called more than once per request |
| `CB_REORDER_PLAN` | `(key, keep_prefix, budget_ms)` → `list[int]` | opt-in (`--enable-blend-reorder`, no coordinator); best-effort: `[]` = keep the prompt (off, no gain, out of budget, any error); else `key.token_ids` reordered, first `keep_prefix` tokens in place; the server never changes a request |
| `CB_PROTOCOL_HANDSHAKE` | `(client_version)` → `(server_version, compatible)` | client-gated by `cb.handshake`, default off |

`STORE` is shadowed: the blend module registers last, so its `store` wraps
`LMCacheDrivenTransfer.store` with fingerprint registration.

## Public API: inputs and outputs

The three data-plane RPCs share one key type: `IPCCacheServerKey` carries
`model_name`, the full `token_ids`, the `[start, end)` token range the call
covers, `request_id` (session tracking), and `worker_id` (TP rank).

**`cb_unified_lookup(key, tp_size) → CBUnifiedLookupResult | None`**

- In: `key` (chunk hashes are computed server-side); `tp_size` — a chunk
  counts as found only when every rank × read-group key is resident.
- Out: `None` while either leg's KV is still loading (client re-polls);
  else `prefix_coverage_tokens` (contiguous prefix coverage in tokens, what
  the standard LOOKUP would report) and `non_prefix_segments` (fingerprint
  matches beyond the prefix, `cur_st` order, each
  `(old_st, old_ed, cur_st, cur_ed, hash)`) — already sparse-prefetched,
  so the retrieve set equals this set. A chunk repeated in the prompt yields
  one segment per non-overlapping occurrence, so segments may share a `hash`.
- Side effects: sparse read locks taken and stashed on the session for the
  retrieve.

**`cb_retrieve_pre_computed(key, matches, gpu_block_ids, instance_id,
event_ipc) → (event_ipc, scatter_ran)`**

- In: `matches` — the lookup's `non_prefix_segments`, any order;
  `gpu_block_ids` — one block table per engine group, indexed by
  `engine_group_id`, possibly partially allocated (vLLM calls once per
  block-alloc round); `event_ipc` — the forward's CUDA event handle.
- Out: a freshly server-recorded scatter-complete event handle plus
  `scatter_ran` per the reason table below — `True` means every matched row
  the client forwards this step is backed by scattered KV, `False` means
  the client degrades the request (TP-consensus).
- Side effects: applied ranges recorded per `(request, worker)`; consumed
  read locks released stream-ordered after the scatter.

**`store(key, instance_id, gpu_block_ids, event_ipc) → (event_ipc,
success)`**

- In/out: identical to `LMCacheDrivenTransfer.store`, which it wraps.
- Side effect (worker 0 only): the stored range's chunk hashes are enqueued
  for fingerprint registration through the device host-func dispatcher
  (`submit_callback_to_stream`, kind `"cb_fingerprints"`) — stream-ordered
  after the L1 commit, so a fingerprint becomes matchable only once its
  chunk is readable. Fingerprint failures are logged, never raised.
- Which chunks count as committed: those worker 0's store committed in
  every blend read group whose objects worker 0 writes alone
  (`_per_rank_read_groups`: one kv reader per object). An object shared by
  several TP ranks (MLA latents) is written by whichever of them reserves
  it first, so worker 0's result cannot vouch for it; the lookup still
  checks it is loaded. A chunk the store skipped (cached under another
  prefix, `--enable-dedup-content-kv`) never counts.
- Side effect (reorder enabled, worker 0, a store that committed KV): the
  request's prompt is recorded in the `PromptStore` (below).

## Unified lookup (submit-once, poll-on-recall)

The handler never holds a worker thread across L2→L1 loads: the first call
submits work and returns `None`; each later call polls, returning `None`
until every leg is resident.

```mermaid
stateDiagram-v2
  [*] --> PrefixPending: 1st call — submit prefix prefetch + local match / coordinator query
  PrefixPending --> PrefixPending: not resident → None
  PrefixPending --> Reconcile: prefix_chunks (+ retained set if SEGMENTED_PREFIX)
  Reconcile --> CoordPending: coordinator PENDING, before deadline → None
  CoordPending --> Reconcile: resolved or deadline
  Reconcile --> SparsePending: candidates cur_st ≥ prefix → submit_prefetch_task(SPARSE) once
  SparsePending --> SparsePending: not resident → None
  SparsePending --> Done: classify · strikes · overlap dedup · stash obj_keys
  Done --> [*]: CBUnifiedLookupResult
```

The two legs trim opposite ways:

| | Prefix leg (`PREFIX` / `SEGMENTED_PREFIX`) | Non-prefix leg (`SPARSE`) |
|---|---|---|
| Keys | contiguous chunk-hash chain from 0, over `prefix_gids` (attention + recurrent) | matched chunks anywhere, over blend `gids` (attention + aux) |
| Result | leading-ones count via the window-aware fold — truncate at the first gap; `SEGMENTED_PREFIX` additionally retains fully-loaded post-gap chunks (off when any prefix group is windowed: recurrent state or sliding-window attention) | keep every chunk whose **entire (read-group × rank) key set** loaded; no contiguity |
| Why | vLLM consumes the prefix as one `num_computed_tokens`; recurrent state needs unbroken history | chunks relocate independently; the forward recomputes the holes |

**Read sets by group kind** (`read_set.py`). Each object group of a
registration has a kind: `attention`, `recurrent`, or `aux`. The read sets are
derived from the kinds alone:

| Kind | Count allowed | Prefix leg | Non-prefix leg |
|---|---|---|---|
| `attention` | one or more | read | read |
| `recurrent` | any | read | never |
| `aux` | at most one | never | read |

A chunk missing **any** rank's or **any** read group's key is dropped whole
and takes a stale strike (evicted from the matcher at the strike threshold;
see [Fingerprint eviction](#fingerprint-eviction));
the rest of the request proceeds. The found set's object keys are stashed in
`Session.extras` for the retrieve; whatever no retrieve consumes is released
by the session-destroy listener.

## Fingerprint eviction

A fingerprint whose chunk can no longer be loaded whole only produces
misses, so it has to leave the matcher. Two paths remove it:

- **Stale strikes** (`_sparse_classify`), always on. A lookup that finds a
  matched chunk absent from storage strikes it; the second strike removes
  the fingerprint. It costs two wasted sparse prefetches per chunk.
- **Storage key events** (`fingerprint_eviction.py`), when the event bus is
  enabled. The module subscribes to `L1_WRITE_FINISHED`,
  `L1_WRITE_FINISHED_AND_READ_RESERVED`, `L1_KEYS_EVICTED`, `L2_KEYS_STORED`
  and `L2_KEYS_DELETED`, and removes a fingerprint as soon as one key of its
  chunk has no copy left, before any lookup misses on it.

Removing a fingerprint clears its table slot only when the slot still maps
to that chunk's hash. A slot holds one chunk, so when the same text is
stored behind several prefixes (or two chunks collide), evicting a copy that
does not hold the slot leaves the holder matchable. A shadowed chunk is not
restored when the slot holder is removed.

`FingerprintEvictionTracker` decides when a key has no copy left. It keeps
the L1 copies it was told about (key → L1 tags) and the keys L2 deleted
while L1 still held them:

| L2 adapters | `L1_KEYS_EVICTED` of a key's last L1 copy | `L2_KEYS_DELETED` |
|---|---|---|
| none | chunk is gone | — |
| one | gone only if L2 deleted the key earlier | gone if L1 does not hold the key; otherwise remembered until L1 evicts it |
| several | kept: no L2 delete is ever remembered | ignored: the event does not name the adapter, and another may still hold the key |

One key is enough: every key of a chunk carries the same `chunk_hash`, which
is the matcher's key, so the tracker needs no knowledge of ranks or object
groups. Example with one L2 adapter and a chunk of two keys `k0`, `k1`:

```text
L1_WRITE_FINISHED [k0, k1]   L1 copies: k0, k1
L2_KEYS_STORED    [k0, k1]
L1_KEYS_EVICTED   [k1]       L2 still serves k1        -> keep
L2_KEYS_DELETED   [k0]       L1 still holds k0         -> remember k0
L1_KEYS_EVICTED   [k0]       k0 has no copy left       -> remove fingerprint
```

The events are a best-effort signal, so every gap falls back to the stale
strikes:

- The handlers run on the bus's drain thread, after the storage operation.
  A lookup in between still matches the chunk and takes one ordinary miss.
- A fingerprint whose registration is still queued (`_pending_fp_hashes`) is
  spared, as in the strike path: its store has just written the chunk, and
  the event may describe the copy that store replaced.
- When the bus drops events the tracker is cleared. A key whose L1 commit
  was forgotten can then be reported gone while L1 still holds it; the
  chunk loses one reuse and its next store registers the fingerprint again.
- Loss the server never sees (backend expiry, another node deleting from a
  shared L2, adapters that publish no delete) produces no event.

## Retrieve (plan-then-execute, all-or-nothing)

`cb_retrieve_pre_computed` fills temp slots from L1 (H2D), K-only re-RoPEs
the shifted subset, and scatters **per token** into the paged KV — so
non-block-aligned matches and partial vLLM blocks shared with recomputed
tokens are written correctly. The whole request is one flat native plan
(invariant specs cached per GPU context, stamped with the request's slot
mappings; work encoded as numpy int64 tables) enqueued in a single
`cuda_ops` call. There is no fallback path: when the plan cannot be built
the retrieve fails cleanly and the client degrades that request to full
recompute.

**Rope windows.** Each engine group declares one re-RoPE window. A window
that does not fit a float row is a registration error and the plan is
declined. On a viewed uint8 row (the 3-element form), a kernel group in the
same engine group that is too narrow for the window is a side plane (the DSA
indexer K next to the packed main KV) and is copied without rotation.

**Compressed groups.** A kernel group may keep one slot per `ratio` tokens
(`ratio = tokens_per_block / slots_per_block`). The plan maps tokens to
slots per group (`s = token // ratio`, then
`slot = block_ids[s // slots_per_block] * slots_per_block + s % slots_per_block`),
counts and offsets its scatter rows in slots, and steps the fused rope
position by `ratio`. A shifted match must therefore land on the model's
**shift grid**, the largest `ratio` over its registered kernel groups: the
matcher and the coordinator leg drop matches whose shift
`cur_st - old_st` is not a multiple of it, and the planner declines a run
that is off the grid.

A chunk matched at several positions is staged from host once per step:
the planner groups its copies, and later copies in a step are
device-to-device staging rows (`host_offset = -1`) from the first copy's
slot, run before re-RoPE rewrites it.

The scatter is **all-or-nothing** — never partial. Zero-work returns are
reported with a fixed reason code on `CB_RETRIEVE_NOOP`:

| Reason | `scatter_ran` | When | Client effect |
|---|---|---|---|
| (success) | `True` | every matched range scattered | blend forward proceeds |
| `already_applied` | `True` | repeat call, same destination blocks | no-op by design |
| `matches_beyond_alloc` | `True` (no publish) | **all** matches beyond the allocated slots | defer to vLLM's full-alloc follow-up call; locks stay held |
| `matches_straddle_alloc` | `False` | **some** matches beyond the allocated slots while others are forwarded this step | client degrades the request to full recompute (TP-consensus, no raise) |
| `no_object_keys` | `True` | nothing to read | silent full recompute |
| read/scatter failure | `False` | prefetched objects unavailable, or an exception mid-scatter | client degrades the request |

Invariant: `scatter_ran=True` implies every matched row the client forwards
this step is backed by scattered KV. Every return path exports a **freshly
recorded server event** — echoing the caller's own IPC handle back makes the
worker re-import it (CUDA "invalid device context").

Repeat calls are keyed by the destination blocks each range writes into
(bounded LRU per `(request, worker)`): block-table growth keeps a range
applied, a reassigned destination re-scatters.

## Reorder planner (`CB_REORDER_PLAN`, opt-in)

With `--enable-blend-reorder` (ignored with a coordinator: a plan sees only
this server's prompts) the server answers `cb_reorder_plan(key, keep_prefix,
budget_ms)` with an order of the prompt `P = key.token_ids` that starts with
an exact copy of the beginning of one cached prompt, so more of `P` is an
exact-prefix hit. The client decides whether to serve it; `keep_prefix` is
the engine's own prefix-cache hit, which stays in place.

**`PromptStore`** (`reorder.py`) holds the token ids of stored prompts:

- Recorded by `store`: a request's first committed store records its token
  ids (the prompt); every store maps the chunk chain hashes it committed to
  the newest prompt that stored them (the owner map).
- Namespaced by `(model_name, world_size, cache_salt)`; `resolve` picks the
  caller's (the salt must be equal; an empty model name / zero world size
  matches any; zero or several matches → no plan).
- LRU-bounded by total tokens (`max_tokens`, 2^24); an evicted prompt leaves
  the owner map, and a namespace goes with its last prompt.
- `candidates` for `P`: the `top_k` (4) prompts owning the most of `P`'s
  fingerprint hits (`BlendTokenRangeMatcher.match_sub_sequence`), the prompt
  holding `P`'s own exact prefix, and the newest prompt; plus the length of
  `P`'s own exact prefix in chunks (the baseline).

**`plan`** (`reorder.py`), per candidate `H`, newest first:

1. Copy the beginning of `H` out of `P`'s own tokens: from each position of
   `H`, take the longest unused run of `P` (≥ `LMIN` = 16 tokens, found
   through a hash index of `P`'s 16-token windows) equal to `H` there; if
   there is none, up to `GLUE` = 3 tokens (a separator) followed by such a
   run. The first `keep_prefix` tokens are the first piece, in place; `P`'s
   last `LMIN` tokens are never moved, so the question stays last.
2. Keep the candidate whose copy covers the most whole chunks, then the most
   tokens, then the fewest pieces.
3. Serve the copy, then the rest of `P` in its original order.

The plan is returned only if it copies more whole chunks than the baseline;
the handler stops at `budget_ms` (a plan finished by then still counts) and
returns `[]` on any error. Token ids only: no document boundaries are needed.

## Locks

Sparse-prefetch read locks follow one rule: exactly one owner releases each
reservation. The retrieve releases applied ranges stream-ordered after the
scatter, releases lookup-stash orphans it will never read, and leaves
beyond-slot-bound ranges locked for the follow-up call; anything never
consumed by a retrieve is released on session destruction. Segments sharing
a `hash` share one lock per key, released once all of them are applied.

## Observability

Every `cb.*` span/event is published from the code path it measures:
`CB_REQUEST_*`, `CB_LOOKUP_*`, `CB_PREFIX_LOOKUP_*`,
`CB_FINGERPRINT_MATCH_*`, `CB_COORDINATOR_MATCH_*`, `CB_SPARSE_PREFETCH_*`,
`CB_RETRIEVE_*`, `CB_SCATTER_*`, `CB_RETRIEVE_NOOP`,
`CB_FINGERPRINTS_REGISTERED`, `CB_CHUNKS_EVICTED`. Retrieve/scatter events
stamp `worker_id` so the metrics subscriber can pair START/END per rank at
TP>1. `cb.request` is closed by whichever path finishes the request: the
lookup when there is nothing to retrieve, otherwise the last retrieve.
