# Cross-Layer KV Sharing in LMCache

## Summary

LMCache's existing KV optimization surfaces target **sequence-axis** eviction
(token dropping such as SnapKV / R-KV):

- the offline CPU [KV Cache SDK](../../../source/mp/sdk.rst) (`lmcache/sdk/`),
  which pulls KV and Q out of the server through `QRingBuffer`; and
- the in-process [GPU-native token dropping runtime](token-dropping-kv-compaction.md)
  (`lmcache/integration/vllm/experimental/token_drop*.py`), which compacts a
  single full-attention group in place after forward.

**Cross-Layer KV Sharing** optimizes KV memory along the orthogonal **layer
axis**: retaining full-attention KV caches only on a small set of *donor*
layers while collapsing *consumer* layers down to a bounded local sliding
window plus an optional O(1) pinned prefix attention sink (`sink_len`),
substantially reducing full-attention KV memory with 100% immutable Automatic
Prefix Caching (APC).

Unlike static pointer aliasing (CLA, YOCO, Gemma 3n / 4 — already handled in
vLLM via `kv_sharing_target_layer_name`, in SGLang via `save_kv_cache=False`
owner-layer routing, and in LMCache via `EXCLUDED_ENGINE_GROUP` in
[hybrid-kv-cache-groups.md](hybrid-kv-cache-groups.md)), windowed cross-layer
consumer layers own a distinct `SlidingWindowManager(sliding_window=W,
sink_len=S)` block-ID space and attend across **four zones** inside attention
without mutating any cached KV block:

```text
Token position:   [0, S)        [S, c*C - C)          [c*C - C, c*C)              [c*C, L)
                  ──────        ────────────          ──────────────              ────────
KV source:        Own KV        Mapped Donor KV       (1-a)*Own + a*MappedDonor   Own KV
                  (pinned sink) (hi, or hi + lo)      (on-the-fly in registers)   (current chunk)
Physical block:   Consumer SW   Donor Full-Attn       Consumer SW + Donor Full    Consumer SW
APC immutable?    Yes           Yes                   Yes                         Yes
```

### Relationship to Existing Cross-Layer KV Sharing (Static Aliasing vs. Hybrid Windowed)

| Paradigm | Examples | Consumer KV Ownership | Engine Support Today | LMCache Support |
| --- | --- | --- | --- | --- |
| **Static pointer aliasing** | CLA, YOCO, Gemma 3n / 4 | None (reads owner's blocks directly) | vLLM `kv_sharing_target_layer_name` (+ `--kv-sharing-fast-prefill`); SGLang `save_kv_cache=False` | Covered by `EXCLUDED_ENGINE_GROUP` (only owner layers store/retrieve) |
| **Hybrid windowed + pinned-sink sharing** | Windowed consumer + distant donor(s) + optional on-the-fly adapter/blend | Distinct `SlidingWindow(W) + Pinned Sink(S)` block-ID space | No native engine support yet for `sink_len` + dual-source attention | **Proposed here (PR #1–#3)** |

### Responsibility Boundary (Engine vs. LMCache)

- **Universal LMCache primitives (PR #1 & PR #3)**: Pinned prefix sinks on
  sliding-window groups (`sink_tokens` / `num_sink_chunks` in HMA, fold/unfold,
  and H2D/D2H transfers) and multi-group windowed passthrough in `lmcache/sdk/`
  are general KV-storage capabilities useful beyond cross-layer sharing (e.g.,
  StreamingLLM / attention-sink SWA models and SWA+Full hybrids such as Gemma
  3/4). They belong cleanly in LMCache core regardless of where the model's
  attention kernel lives.
- **Opt-in experimental vLLM bridge (PR #2)**: Forward-time cross-layer routing
  and `SlidingWindowManager` `sink_len` management ideally belong upstream in
  the serving engine (extending vLLM's `kv_sharing_target_layer_name` and
  `SlidingWindowManager.Params`). Keeping PR #2 under
  `lmcache/integration/vllm/experimental/` (mirroring `token_drop_adapter.py`)
  provides an opt-in bridge for stock vLLM today without blocking PR #1 or PR
  #3, and can be retired cleanly once vLLM adds native support.
- **Quantized KV scale invariant**: When donor KV blocks are stored in FP8 or
  other quantized formats, consumer layers reading donor blocks must apply the
  *donor* layer's dequantization scale rather than their own (preventing the
  cross-layer scale-mismatch class of bugs observed in static KV-sharing
  integrations).

This design adds first-class, algorithm-agnostic Cross-Layer KV Sharing support
across three incremental code PRs following this design doc (plus an optional
Phase-2 appendix for orthogonal stacking with GPU-native token dropping):

1. **PR #1 — P0 (HMA & MP Server)**: First-class `SlidingWindow + Pinned Sink`
   (`sink_tokens`) in `EngineGroupInfo`, `AttnWindowDesc`, `KVLayerGroupsManager`,
   `GroupedObjectKeys`, `fold_unfold_grouped`, `lookup`, H2D/D2H transfers,
   engine-neutral `lmcache/v1/common/cross_layer_kv.py`,
   `lmcache/integration/vllm/cross_layer_kv_config.py`, and
   `lmcache.tag.cross_layer_kv` cache-identity isolation.
2. **PR #2 — P1 (GPU-Native Cross-Layer KV SDK)**:
   `lmcache/integration/vllm/experimental/cross_layer_kv*.py` providing TP-aware
   `(M_k, M_v)` / RoPE-equivariant adapter loading, a `get_attention_context`-based
   `CrossLayerKVRouter`, a pluggable kernel registry (exact PyTorch reference +
   CUDA/Triton backend hooks), and an idempotent runtime `SlidingWindowManager`
   `sink_len` adapter (mirroring `token_drop_adapter.py`).
3. **PR #3 — Offline CPU SDK Multi-Group Support**: Relaxes `lmcache/sdk` to
   allow `1 full-attention donor group + N windowed/pinned-sink consumer groups
   (+ optional recurrent group)`, exposing only the donor group to `modify()`
   while passing windowed groups through opaquely.

---

## Public and Frozen Interface Changes (Section 4.7 Approval Scope)

Per `docs/coding_standards.md` Section 4.7 and
[FROZEN_INTERFACES.md](../../FROZEN_INTERFACES.md), every frozen or public
interface addition/extension introduced by PRs #1-#3 is enumerated below. All
modifications to existing symbols are **100% backwards-compatible** via
defaulted fields/parameters (zero behavior change when `sink_tokens == 0` and
cross-layer KV sharing is inactive).

### 1. Frozen Interface Changes (`tools/frozen_interfaces.lock`)

Requires CODEOWNER approval of this design doc and the `allow-interface-change`
label on **PR #1**:

| Module | Frozen Class | Change | Compatibility |
| --- | --- | --- | --- |
| `lmcache/v1/distributed/api.py` | `GroupedObjectKeys` | Add `sink_chunks: int = 0` (validated `>= 0` in `__post_init__`) | Backwards-compatible default `0` |

### 2. Modified Existing Public Interfaces

| PR | Module | Symbol | Change | Compatibility |
| --- | --- | --- | --- | --- |
| PR #1 | `lmcache/v1/common/group_view.py` | `EngineGroupInfo` | Add `sink_tokens: int = 0` | Wire-compatible msgpack default |
| PR #1 | `lmcache/v1/common/attn_window.py` | `AttnWindowDesc` | Add `num_sink_chunks: tuple[int, ...] = ()`, `sink_chunks()`, `retained_chunk_ranges()`, `retained_chunk_indices()` | Empty tuple default = all `0` |
| PR #1 | `lmcache/v1/common/kv_layer_groups.py` | `KernelGroupInfo`, `ObjectGroupInfo` | Add `sink_tokens: int = 0` and `sink_chunks: int = 0` | Default `0` |
| PR #1 | `lmcache/v1/distributed/api.py` | `ipc_key_to_grouped_object_keys` | Add `start_chunk: int = 0` | Default `0` |
| PR #1 | `lmcache/v1/distributed/bitmap_ops/fold.py` | `fold_grouped`, `unfold_grouped`, `fold_unfold_grouped` | Add optional `sinks: Sequence[int] \| None = None` | Default `None` (identical native path) |
| PR #1 | `lmcache/v1/distributed/bitmap_ops/__init__.py` | Module exports | Export `unfold_ranges` | Additive |
| PR #1 | `lmcache/v1/multiprocess/object_group_transfer/planning.py` | Module functions | Add `retained_chunk_ranges_for_desc`, `resolve_chunk_ranges`, `batched_iteration_over_ranges` | Additive (`resolve_chunk_range` retained) |
| PR #1 | `lmcache/v1/multiprocess/plugin_modules/qstore.py` | `/status` `object_layouts` entry | Add `"num_sink_chunks": int` field | Additive JSON field |
| PR #1 | `lmcache/integration/vllm/kv_cache_groups.py` | Module functions | Add `group_sink_tokens(group, spec) -> int` | Additive |
| PR #3 | `lmcache/sdk/wrapper/ring_transfer.py` | `RecurrentState`, `RingSDKTransferWrapper` | Widen `RecurrentState` to `tuple[torch.Tensor, ...] \| HybridPassthroughState`; add `windowed_passthrough: Sequence[SDKWindowedPassthroughLayout] = ()` to `__init__`; add `has_windowed_passthrough` and `windowed_passthrough_layouts` properties | Default `()` preserves existing tuple state for dense & Mamba-only models |

### 3. New Public Modules and Symbols

| PR | Module | Public Symbols |
| --- | --- | --- |
| PR #1 | `lmcache/v1/common/cross_layer_kv.py` | `CrossLayerAdapterKind`, `CrossLayerLayerRoute`, `CrossLayerKVSpec`, `parse_cross_layer_kv_spec_from_extra_config`, `cross_layer_kv_cache_tag`, `build_cross_layer_kv_plugin` |
| PR #1 | `lmcache/integration/vllm/cross_layer_kv_config.py` | `parse_cross_layer_kv_spec_from_hf_config` |
| PR #2 | `lmcache/integration/vllm/experimental/cross_layer_kv.py` | `AttentionContextGetter`, `load_consumer_adapter_weights`, `CrossLayerKVRouter` |
| PR #2 | `lmcache/integration/vllm/experimental/cross_layer_kv_kernel.py` | `CrossLayerAdapterWeights`, `CrossLayerKernelFn`, `split_paged_kv_cache`, `map_donor_kv`, `reference_cross_layer_paged_attention`, `register_cross_layer_kernel`, `get_cross_layer_kernel` |
| PR #2 | `lmcache/integration/vllm/experimental/cross_layer_kv_adapter.py` | `clamp_prefill_tokens_to_chunk_boundary`, `configure_consumer_kv_cache_config`, `apply_sliding_window_sink_adapter_to_classes`, `install_sliding_window_sink_adapter` |
| PR #3 | `lmcache/sdk/wrapper/ring_transfer.py` | `SDKWindowedPassthroughLayout`, `WindowedGroupSnapshot`, `HybridPassthroughState` |

### 4. Affected CODEOWNERS Paths

- `/docs/` (PR #0)
- `/lmcache/v1/distributed/` & `/tools/frozen_interfaces.lock` (PR #1)
- `/lmcache/v1/multiprocess/` (PR #1)
- `/lmcache/integration/vllm/` (PR #1, PR #2)
- `/tests/` (PR #1, PR #2, PR #3)

---

## P0: HMA Pinned-Sink Sliding Windows & Cache Identity (PR #1)

### Wire & Metadata Contract

- `EngineGroupInfo.sink_tokens: int = 0` (`lmcache/v1/common/group_view.py`):
  wire-compatible defaulted field carrying `SlidingWindowManager.Params.sink_len`
  resolved by `group_sink_tokens()` in `lmcache/integration/vllm/kv_cache_groups.py`.
- `KernelGroupInfo.sink_tokens` & `_ObjectBucket(..., sink_chunks)` &
  `ObjectGroupInfo.sink_chunks` (`lmcache/v1/common/kv_layer_groups.py`):
  bucketing by `sink_chunks` guarantees that pinned-sink consumer layers
  (e.g. `sw=3*C, sink=2048`) never merge into the same object group as native
  SWA layers (`sw=2048, sink=0`). When `sink_tokens > 0`,
  `get_subchunk_sw_size_tokens()` keeps full chunks so block downsampling never
  trims pinned head-sink blocks.
- `AttnWindowDesc.num_sink_chunks: tuple[int, ...] = ()`
  (`lmcache/v1/common/attn_window.py`): empty when unused (zero regression for
  existing tests/servers). Exposes `retained_chunk_ranges(object_group_id,
  num_chunks)`:
  - Full attention (`sw < 0`): `[(0, num_chunks)]`
  - Pure sliding window (`sink == 0`): `[(max(0, num_chunks - sw), num_chunks)]`
  - Window + pinned sink (`sink > 0`): `[(0, num_chunks)]` when
    `sink + sw >= num_chunks`, else `[(0, sink), (num_chunks - sw, num_chunks)]`.

### Prefix Fold / Unfold with Pinned Sink

For a windowed row with trailing window `w >= 1` and head sink `s > 0`, a prefix
of length `L` chunks is servable iff:

1. `[0, min(s, L))` are all present (head sink), **and**
2. `[max(0, L - w), L)` are all present (trailing window).

In `lmcache/v1/distributed/bitmap_ops/fold.py`:
- **Fold**: compute standard sliding-window `servable = _native_fold_grouped(rows, windows)`.
  For every row with `w >= 1, s > 0`, compute its leading-ones count `p` in
  `[0, min(s, num_chunks))`. If `p < min(s, num_chunks)`, mask `servable &=
  Bitmap(num_chunks, p)` so no prefix `L > p` is reported servable.
- **Unfold**: compute standard `retain_rows = _native_unfold_grouped(...)`, then
  OR `Bitmap(num_chunks, min(s, hit_length))` into each sink-bearing row.
- **Engine-APC sub-range offset**: when vLLM's local APC already covers
  `[0, start_chunk)` (`lookup.py`), `ipc_key_to_grouped_object_keys(...,
  start_chunk=start_chunk)` reduces the row's remaining sink requirement to
  `max(0, sink_chunks - start_chunk)`.

### Store & Retrieve Paths

- **D2H Store**: `all_null_chunk_masks()` in `lmcache_driven_transfer.py`
  already skips chunks whose engine block IDs are all `null_block_id` (`0`).
  Because `SlidingWindowManager` with `sink_len > 0` leaves null blocks only in
  the middle evicted gap `[sink_blocks, tail_start)`, store automatically
  persists both head sink chunks and trailing window chunks with `batch_size=1`.
- **H2D Retrieve**: `lmcache_driven_transfer.py`, `staged_copy.py`, and
  `direct_copy.py` iterate over `resolve_chunk_ranges(...,
  retained_chunk_ranges_for_desc(attn_desc, ...))` so head sink `[0, sink)` and
  trailing window `[num_chunks - sw, num_chunks)` copy cleanly without tripping
  `MemoryObj is None` checks on the middle gap.
- **L2 Staging Budget**: `_get_max_load_bytes()` in `prefetch_controller.py`
  accounts for `min(len(keys), sliding_window_size + sink_chunks)`.

### Cache Identity Isolation (`lmcache.tag.cross_layer_kv`)

`lmcache_mp_connector.py` derives `_cross_layer_kv_tag` via
`cross_layer_kv_cache_tag(spec)` from either `lmcache.cross_layer_kv` extra
config (`lmcache/v1/common/cross_layer_kv.py`) or HF config
(`lmcache/integration/vllm/cross_layer_kv_config.py`). Stock models produce `""`
(no tag added); cross-layer KV sharing deployments isolate KV keys from stock
weights and from mismatched policies, chunk sizes, sink lengths, or adapters.

---

## P1: GPU-Native Cross-Layer KV Sharing SDK (PR #2)

### Module Boundaries (`tools/module_deps.yaml` & Section 4.6)

- **Common (`lmcache/v1/common/cross_layer_kv.py`, PR #1)**: strictly engine-
  and model-agnostic `CrossLayerKVSpec`, `CrossLayerLayerRoute`,
  `parse_cross_layer_kv_spec_from_extra_config()`, `cross_layer_kv_cache_tag()`,
  and `entry_points(group="lmcache.cross_layer_kv_algorithms")`.
- **vLLM Config Adapter (`lmcache/integration/vllm/cross_layer_kv_config.py`, PR #1)**:
  HuggingFace `hf_text_config` parsing and model-family routing conventions
  (explicit `cross_layer_kv_consumer_to_donor` maps and looped-hybrid policy
  derivation) confined strictly inside `lmcache/integration/vllm/`.
- **vLLM Experimental Runtime (`lmcache/integration/vllm/experimental/`, PR #2)**:
  - `cross_layer_kv.py`: `load_consumer_adapter_weights()` (TP-aware slicing for
    `alpha_k/v`, per-head `(M_k, M_v)`, cross-head single/dual-donor `(M_k, M_v)`,
    and RoPE-equivariant `(mk_rope_a, mk_rope_b, mk_nope, mv)`), plus
    `CrossLayerKVRouter` resolving consumer & donor `(kv_cache, block_table)`
    via vLLM's `get_attention_context(layer_name)`.
  - `cross_layer_kv_kernel.py`: exact four-zone PyTorch reference kernel
    (`paged_gqa_reference`, supporting BF16/FP16/FP32, GQA, single/dual donor,
    all three adapter families, and arbitrary chunk sizes) plus
    `register_cross_layer_kernel()` for attaching specialized CUDA/Triton
    kernels (e.g., GQA RoPE cross-head dual-donor, looped-hybrid, or
    RoPE-equivariant complex-adapter backends).
  - `cross_layer_kv_adapter.py`: idempotent runtime vLLM adapters mirroring
    `token_drop_adapter.py`:
    - `install_sliding_window_sink_adapter()` (adds `sink_len` eviction,
      admission accounting, APC `find_longest_cache_hit`, `reachable_block_mask`,
      `add_local_computed_blocks`, and `sliding_window_reach == 0` unmasking
      without patching site-packages files on disk);
    - `clamp_prefill_tokens_to_chunk_boundary()` (optional for fixed-`C` models;
      disabled when `enforce_chunk_boundary_prefill=False` on chunk-agnostic
      models);
    - `configure_consumer_kv_cache_config()` helper for consumer layers.

---

## Offline CPU SDK (`lmcache/sdk/`) Multi-Group Windowed Passthrough (PR #3)

- `qstore._object_layouts()` (PR #1) exports `num_sink_chunks` alongside
  `num_chunks_in_sw`.
- `LMCacheSDKContext._connect_sdk()` partitions KV object groups into:
  1. exactly one full-attention **donor** group (exposed to `modify()`),
  2. at most one `recurrent` group (Mamba/GDN tail snapshot), and
  3. zero or more windowed attention groups (SWA and/or cross-layer consumer
     groups with optional `num_sink_chunks`).
- `RingSDKTransferWrapper` wraps auxiliary groups in `HybridPassthroughState`
  (`RecurrentState = tuple[torch.Tensor, ...] | HybridPassthroughState`),
  preserving existing plain-tuple behavior for Mamba-only models while
  opaquely round-tripping windowed groups' head-sink and trailing-window chunks
  across `retrieve() -> modify() -> store()`.
- **Query capture**: `QRingBuffer` (`qringbuffer.py`) already selects only
  groups with `sliding_window is None`, so query capture automatically captures
  only the full-attention donor layer(s) with zero extra memory or transport.

---

## PR Delivery Sequence

```text
dev ──┬──> PR #0: feat/cross-layer-kv-design-doc       (docs/design only; CODEOWNER API sign-off)
      └──> PR #1: feat/cross-layer-kv-p0-sink-window   (P0 HMA sink_tokens + frozen_interfaces.lock)
             ├──> PR #2: feat/cross-layer-kv-p1-gpu-sdk    (P1 GPU-native experimental runtime)
             └──> PR #3: feat/cross-layer-kv-item3-cpu-sdk (Offline CPU SDK multi-group passthrough)
```

PR #2 and PR #3 both depend only on PR #1 and have disjoint file footprints, so
they can be reviewed and merged in parallel once PR #1 lands.

---

## Optional Appendix (Deferred): Orthogonal Cross-Layer Sharing x GPU-Native Token Dropping

> Status: **Optional / Not required for P0+P1 deployment.** Documented here for
> future two-dimensional KV compression (layer-axis sharing x sequence-axis
> compaction).

If combining Cross-Layer KV Sharing with `lmcache/integration/vllm/experimental/token_drop*`
(e.g., running R-KV in-place compaction on the remaining donor layer(s)):

1. **Per-group resident frontier**: evolve `token_drop_scheduler.py` from
   `dict[request_id, int]` to `dict[tuple[request_id, kv_cache_group_id], int]`
   so compaction shrinks **only** the donor full-attention group while leaving
   consumer sliding-window (`sink + W`) and native SWA/GDN groups untouched.
2. **Donor-compacted distant attention**: inside the cross-layer attention
   kernel, distant donor reads `[sink, cur_chunk_start - C)` switch to the
   donor group's `donor_resident_seq_len` (using post-RoPE cached donor keys;
   models with relative position bias additionally carry a compact
   `kept_logical_positions` int32 vector for the donor group).
3. **APC trade-off**: in-place GPU token compaction requires private blocks
   (`install_token_drop_prefix_caching_publication_guard`), whereas standalone
   Cross-Layer KV Sharing (PR #1 + PR #2) preserves 100% APC and LMCache prefix
   reuse.

---

## Code Map

| PR | Area | File |
| --- | --- | --- |
| PR #0 | Design Doc & Section 4.7 API Spec | `docs/design/integration/vllm/cross-layer-kv-sharing.md` |
| PR #1 | P0 Wire & Window Contract | `lmcache/v1/common/{group_view,attn_window,kv_layer_groups,cross_layer_kv}.py` |
| PR #1 | P0 Fold / Prefetch / Lookup | `lmcache/v1/distributed/{api,bitmap_ops/fold,storage_controllers/prefetch_*}.py`, `tools/frozen_interfaces.lock`, `lmcache/v1/multiprocess/modules/lookup.py` |
| PR #1 | P0 Transfer & QStore | `lmcache/v1/multiprocess/{modules/lmcache_driven_transfer,plugin_modules/qstore,object_group_transfer/{planning,staged_copy,direct_copy}}.py` |
| PR #1 | P0 vLLM Groups, HF Config & Identity Tag | `lmcache/integration/vllm/{kv_cache_groups,cross_layer_kv_config,lmcache_mp_connector}.py` |
| PR #1 | P0 Unit Tests | `tests/v1/common/test_sink_sliding_window.py` |
| PR #2 | P1 GPU Router, Kernel & vLLM Adapter | `lmcache/integration/vllm/experimental/{__init__,cross_layer_kv,cross_layer_kv_kernel,cross_layer_kv_adapter}.py` |
| PR #2 | P1 Unit Tests | `tests/integration/vllm/experimental/test_cross_layer_kv.py` |
| PR #3 | Offline CPU SDK Multi-Group | `lmcache/sdk/{context,wrapper/ring_transfer}.py` |
| PR #3 | Offline CPU SDK Unit Tests | `tests/sdk/test_sdk_windowed_multigroup.py` |
