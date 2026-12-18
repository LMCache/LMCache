# Compute-Aware Leaf-First Eviction Policy (`ComputeAware`)

## Motivation

Standard recency and frequency eviction policies (`LRU`, `ARC`, `IsolatedLRU`) treat every KV cache chunk as having identical recomputation cost. For causal Transformer prefill, however, the attention cost of computing a chunk at 0-based chunk index `pos` grows linearly with prefix depth:

```text
cost(pos) = base_cost + depth_weight * pos
```

Under mixed workloads—such as long multi-turn sessions coexisting with bursty short one-hit prompts—recency-only policies allow cheap shallow one-hit chunks (`pos = 0`) to evict expensive deep prefix chains (`pos = 8..31`).

At the same time, naive cost-weighted sampling (such as `RandomCompute`, which samples arbitrary resident chunks and picks the minimum `cost / age`) breaks **contiguous prefix matching**: evicting a shallow chunk (`pos = 0`) punches a hole in the prefix and strands every deeper chunk in that chain until those stranded chunks are eventually evicted.

`ComputeAwareEvictionPolicy` (config name `"ComputeAware"`) solves both problems using **leaf-first compute-aware eviction**, inspired by *When Fancy Eviction Fails: Rethinking Cache Replacement For LLM Prefix Reuse* (arXiv:2609.28870, `PartialNodeRandomCompute`).

## Design Overview

### 1. Prefix-Tree Linkage via `ObjectKey.extra_attributes`

The `EvictionPolicy` interface and `ObjectKey` class are frozen interfaces. Rather than changing any frozen class surface, prefix metadata rides on two internal `ObjectKey.extra_attributes` keys defined in `lmcache/v1/distributed/api.py`:

- `CHUNK_POSITION_ATTRIBUTE = "_lmcache_internal.chunk_position"` (`int`): 0-based chunk index in the token sequence.
- `PARENT_CHUNK_HASH_ATTRIBUTE = "_lmcache_internal.parent_chunk_hash"` (`bytes`): `chunk_hash` of the preceding chunk (`pos - 1`) when `pos > 0`.

In the multiprocess server:

- `MPCacheServerContext.resolve_obj_keys` computes `base_pos = key.start // chunk_size`. When `base_pos > 0` and at least one full chunk is resolved, a single `session.get_hashes(key.start - chunk_size, full_chunk_end)` call retrieves `[prev_hash, *chunk_hashes]`. Each produced `ObjectKey` receives `CHUNK_POSITION_ATTRIBUTE = base_pos + idx` and (for `pos > 0`) `PARENT_CHUNK_HASH_ATTRIBUTE = prev_chunk_hash`.
- `LookupModule.lookup` applies the same attributes to `PrefetchTaskSpec.key_groups` so chunks admitted into L1 via L2 prefetch also carry accurate depth and parent linkage.
- `ObjectKey.__eq__` and `ObjectKey.__hash__` ignore `extra_attributes`, so cache identity and deduplication are unaffected.

When a caller does not supply `CHUNK_POSITION_ATTRIBUTE` (for example, direct unit tests or L2-only callers that pass a forward-ordered chunk list `[k0, k1, k2]`), `ComputeAwareEvictionPolicy` falls back to grouping keys in the batch by `(model_name, kv_rank, object_group_id, cache_salt, tags)` and assigning `pos = 0, 1, 2, ...` with each key linked to the preceding key in that group.

### 2. O(1) Resident Leaf Pool

Each resident `ObjectKey` tracks:

- `pos: int` — chunk depth (0-based).
- `last_access_clock: int` — logical request clock of its latest admission or touch.
- `parent_key: ObjectKey | None` — parent chunk key (same identity except `chunk_hash`), if known.
- `resident_children: set[ObjectKey]` — currently resident child keys pointing to this key.

A resident key is a **leaf** if and only if `len(resident_children) == 0`. Leaves are stored in an `O(1)` swap-remove pool (`_leaf_list: list[ObjectKey]` + `_leaf_index: dict[ObjectKey, int]`). If a child arrives before its parent is tracked—or if a parent is deleted while a child remains resident—the child keeps its `parent_key` and is indexed in `_waiting_children[parent_key]` so parent arrival or re-admission re-links both sides in `O(1)`. Every resident parent-child link enforces strict depth ordering (`parent.pos < child.pos`) and acyclicity so malformed or conflicting updates can never create unevictable cycles.

```text
prefix chain:  k0 (pos=0, children={k1}) -> k1 (pos=1, children={k2}) -> k2 (pos=2, children={}, LEAF)
                                                                          ^
                                                            only eligible eviction candidate
```

When `k2` is confirmed removed via `on_keys_removed`, `k2` is detached from `k1.resident_children`, making `k1` a leaf in `O(1)`.

### 3. Per-Request Logical Clock & Pending Admissions

A monotonic logical clock `_request_clock` advances **once per request batch**, not once per chunk (duplicate keys within a single batch are deduplicated in first-seen order):

- `on_keys_reserved(keys)`: if non-empty, increments `_request_clock` once, stamps all unique keys with that clock, inserts untracked keys, and marks them in `_pending_admissions` so abandoned write reservations remain evictable once unlocked.
- `on_keys_created(keys)`: unique keys already in `_pending_admissions` are removed from `_pending_admissions` **without** advancing `_request_clock` (avoiding double-counting reserve + finish_write as a second hit), while updating explicit `pos`/`parent` metadata if newly supplied. Keys not in `_pending_admissions` (direct creation without prior reserve, or re-store) advance `_request_clock` once for the batch.
- `on_keys_touched(keys)`: if at least one key in `keys` is tracked, increments `_request_clock` once and stamps every tracked key in `keys` with that same clock.
- `on_keys_removed(keys)`: deletes confirmed-removed keys, detaches them from parents (promoting newly childless parents to the leaf pool), parks any surviving resident children in `_waiting_children[removed_parent]` (so re-admitting the parent re-attaches them, and removing the child later cleans up the waiting set), and clears `_pending_admissions`.

Using one clock tick per request ensures every chunk belonging to the same request has the same `age = max(1, request_clock - last_access_clock)`, preventing intra-request index offsets from distorting depth weighting.

### 4. Iterative Leaf-Peeling Victim Selection (`get_eviction_actions`)

`get_eviction_actions(expected_ratio, key_eligible_filter, cache_salt)` does **not** mutate resident state before `on_keys_removed`. Instead, it simulates iterative leaf peeling:

1. Compute `target_count = int(len(entries) * clamp(expected_ratio, 0.0, 1.0))`, raising `0` to `1` when `expected_ratio > 0` (matching `LRUEvictionPolicy` and `ARCEvictionPolicy`).
2. Start with a working list of currently eligible leaves (passing `key_eligible_filter` when provided) and a lazy map `rem_children` of decremented child counts.
3. Repeat until `len(victims) == target_count` or no eligible leaves remain:
   - If `len(eligible_leaves) <= sample_size`, evaluate every eligible leaf; otherwise draw `sample_size` candidate leaf indices via `random.Random.randrange` on an instance-owned `random.Random(seed)` protected by `_lock`.
   - Score each sampled leaf with:
     ```text
     score = (base_cost + depth_weight * pos) / max(1, request_clock - last_access_clock)
     ```
   - Select the leaf minimizing `(score, last_access_clock, -pos)` (cheapest/oldest first, breaking ties toward deeper suffixes).
   - Swap-remove the selected leaf from `eligible_leaves` in `O(1)`, append it to `victims`, and decrement `rem_children[parent]`.
   - If `rem_children[parent]` reaches `0` and `parent` passes `key_eligible_filter`, append `parent` to `eligible_leaves`.

Because an ineligible (pinned/locked) leaf is excluded from `eligible_leaves`, its parent's `rem_children` is never decremented to `0`. Thus pinned/locked leaves automatically protect their entire ancestor prefix chain and no prefix holes are ever created. Multi-step peeling uses the call-time `key_eligible_filter` snapshot to satisfy `expected_ratio` per eviction cycle (matching `LRU` and `ARC`); if a child becomes locked concurrently before deletion executes and only its parent is deleted, `on_keys_removed` parks the surviving child in `_waiting_children` so tree liveness and future re-attachment are preserved.

### 5. Configuration & Durable Checkpoint

- Config literal: `"ComputeAware"` in `EvictionConfig.eviction_policy`, `--eviction-policy`, multi-L1 `--l1-manager` JSON validation, and per-adapter L2 `"eviction"` JSON validation.
- Factory: `CreateEvictionPolicy` instantiates `ComputeAwareEvictionPolicy()` when `eviction_policy == "ComputeAware"`.
- Durable checkpoint: overrides `name` (`"compute_aware_eviction_policy"`), `capture()`, and `restore()` using `ObjectKey.to_encoded_object_key()` / `EncodedObjectKey.to_object_key()` with pure JSON-compatible primitives. `capture()`/`restore()` persists the exact prefix-tree topology, depths, pending admissions, and logical clock (validating uniqueness, depth order, and acyclicity before mutating state); sampling RNG state is per-instance and is not persisted.

## Constructor Parameters

```python
ComputeAwareEvictionPolicy(
    default_destination: EvictionDestination = EvictionDestination.DISCARD,
    sample_size: int = 64,
    base_cost: float = 1.0,
    depth_weight: float = 1.0,
    seed: int | None = 0,
)
```

| Parameter | Constraint | Default | Purpose |
|---|---|---|---|
| `default_destination` | `EvictionDestination` | `DISCARD` | Destination used when no destination is registered. |
| `sample_size` | `int >= 1` | `64` | Maximum leaves sampled per victim selection step. |
| `base_cost` | finite `float > 0` | `1.0` | Constant per-chunk recomputation cost term. |
| `depth_weight` | finite `float >= 0` | `1.0` | Linear cost growth per chunk depth `pos`. |
| `seed` | `int | None` | `0` | Seed for the instance-owned `random.Random`. |

## Complexity

- `on_keys_reserved`, `on_keys_created`, `on_keys_touched`, `on_keys_removed`: `O(|batch|)` amortized.
- `get_eviction_actions`: `O(|leaves| + target_count * sample_size)` time (`O(sample_size)` when `target_count == 1` and no filter is supplied); `O(|leaves| + target_count)` temporary memory.
- Thread safety: all public methods acquire a single `threading.Lock`.

## Local CPU Evaluation Summary

Measured against `LRUEvictionPolicy` and `ARCEvictionPolicy` on incremental multi-turn deep sessions interleaved with bursty shallow one-hit prompts (using `CHUNK_POSITION_ATTRIBUTE` and `PARENT_CHUNK_HASH_ATTRIBUTE`):

| Workload | Policy | Contiguous Hit Rate | Compute Saving (`1 + pos`) | Compute Saving (`865 + 2*pos`) | Stranded Prefix Holes (Max / Total) |
|---|---|---:|---:|---:|---:|
| A: 16 deep sessions (16→30 chunks) + shallow bursts (cap=350) | `LRU` | 20.37% | 21.80% | 20.40% | 1 / 138 |
| A: 16 deep sessions (16→30 chunks) + shallow bursts (cap=350) | `ARC` | 38.59% | 39.43% | 38.61% | 5 / 720 |
| A: 16 deep sessions (16→30 chunks) + shallow bursts (cap=350) | `ComputeAware` | **40.18%** | **43.56%** | **40.25%** | **0 / 0** |
| B: 40 deep sessions (12→26 chunks) + heavy shallow bursts (cap=700) | `LRU` | 6.57% | 8.87% | 6.61% | 1 / 164 |
| B: 40 deep sessions (12→26 chunks) + heavy shallow bursts (cap=700) | `ARC` | 23.50% | 28.46% | 23.58% | 6 / 1988 |
| B: 40 deep sessions (12→26 chunks) + heavy shallow bursts (cap=700) | `ComputeAware` | 21.38% | 27.02% | 21.47% | **0 / 0** |

Callback latency at 10,000 resident chunks (500 chains × 20 chunks, macOS CPU):

| Policy | `on_keys_touched` (ns/key) | `get_eviction_actions` 1 key (ms) | `get_eviction_actions` 10% (ms) |
|---|---:|---:|---:|
| `LRU` | 112.3 | 0.0005 | 0.075 |
| `ARC` | 207.7 | 0.0012 | 0.290 |
| `ComputeAware` | **99.9** | 0.0187 | 9.283 |

