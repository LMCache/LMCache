# L2 Adapter Eviction Design

This document describes the eviction mechanism for L2 adapters: how eviction is
configured, how the eviction controller tracks key lifecycle events, and how
adapters participate in the eviction loop.

## Overview

L2 eviction is **per-adapter** and **opt-in**. Each L2 adapter instance can
independently declare an eviction policy via its JSON config. Adapters without
an `"eviction"` key in their config are excluded from the eviction loop.

A single `L2EvictionController` manages all adapters that have eviction enabled.
Its background thread loops over every adapter each cycle, checking usage and
triggering eviction independently per adapter.

## Architecture

```
StorageManager
  │
  └─ L2EvictionController  (single instance, single thread)
       │
       ├─ L2AdapterEvictionState[0]
       │     adapter ──► L2Adapter[0]   (eviction_config set)
       │     policy  ──► EvictionPolicy
       │     listener ─► L2EvictionPolicy (bridge)
       │
       ├─ (L2Adapter[1] has no eviction config → not tracked)
       │
       └─ L2AdapterEvictionState[1]
             adapter ──► L2Adapter[2]   (eviction_config set)
             policy  ──► EvictionPolicy
             listener ─► L2EvictionPolicy (bridge)
```

Each adapter with eviction enabled gets an `L2AdapterEvictionState` that bundles:

- An **`EvictionPolicy`** instance (e.g., LRU) that tracks key state.
- An **`L2EvictionPolicy`** listener bridge registered on the adapter. The
  bridge translates adapter events into policy `on_keys_*` calls via
  composition (no multi-inheritance).

The controller and each adapter communicate through two channels:

1. **Listener callbacks** — the `L2EvictionPolicy` bridge is registered as an
   `L2AdapterListener` on the adapter. The adapter fires events when keys are
   stored, accessed, or deleted, and the bridge forwards them to the eviction
   policy to keep its key tracking up-to-date.

2. **`delete(keys)`** — when the eviction policy decides to evict, the
   controller calls `adapter.delete(keys)` directly. The call submits the
   deletion and returns no result. Once keys are removed from storage, the
   adapter fires an `on_l2_keys_deleted` callback, which the bridge forwards to
   the policy so it removes them from its tracking state.

## Configuration

Eviction is configured as an optional `"eviction"` sub-object in each adapter's
JSON spec passed to `--l2-adapter`:

```json
{
  "type": "mock",
  "max_size_gb": 10,
  "mock_bandwidth_gb": 4,
  "eviction": {
    "eviction_policy": "LRU",
    "trigger_watermark": 0.8,
    "eviction_ratio": 0.2
  }
}
```

| Field               | Type    | Default | Description                                                     |
|---------------------|---------|---------|-----------------------------------------------------------------|
| `eviction_policy`   | string  | —       | Policy name: `"LRU"`, `"ARC"`, `"IsolatedLRU"`, or `"noop"`. Required. |
| `trigger_watermark` | float   | `0.8`   | Usage fraction [0, 1] above which eviction is triggered.        |
| `eviction_ratio`    | float   | `0.2`   | Fraction of **used** capacity to evict each cycle.              |

If the `"eviction"` key is absent, no `L2AdapterEvictionState` is created for
that adapter instance and it is excluded from the eviction loop.

The eviction config is parsed by `L2AdapterConfigBase._parse_eviction_config()`
and stored as `adapter_config.eviction_config: EvictionConfig | None`.

## Key Components

### `L2AdapterListener` (`internal_api.py`)

Abstract interface for receiving L2 adapter events:

```python
class L2AdapterListener:
    def on_l2_keys_stored(self, keys: list[ObjectKey]): ...
    def on_l2_keys_accessed(self, keys: list[ObjectKey]): ...
    def on_l2_keys_deleted(self, keys: list[ObjectKey]): ...
```

### Listener Infrastructure in `L2AdapterInterface` (`l2_adapters/base.py`)

The base class owns the listener list and provides:

- `register_listener(listener)` — adds a listener; called by
  `L2AdapterEvictionState.__init__`.
- `_notify_keys_stored(keys)` / `_notify_keys_accessed(keys)` /
  `_notify_keys_deleted(keys)` — protected helpers that fan out to all
  registered listeners. Adapter implementations call these after mutating
  their storage.

No per-adapter code is needed to support listeners — just call
`super().__init__()` and use the `_notify_*` helpers.

### `L2AdapterEvictionState` (`storage_controllers/eviction_controller.py`)

Bundles the per-adapter eviction state: the adapter reference, its
`EvictionConfig`, an `EvictionPolicy` instance, and an `L2EvictionPolicy`
listener bridge. On construction, it registers the bridge on the adapter:

```python
L2AdapterEvictionState(adapter, eviction_config)
  → creates EvictionPolicy from config
  → creates L2EvictionPolicy(policy)   # listener bridge
  → adapter.register_listener(bridge)  # subscribe to adapter events
```

### `L2EvictionPolicy` (`eviction.py`)

Listener bridge that inherits only `L2AdapterListener` and delegates events
to an `EvictionPolicy` via composition:

| Callback               | Delegates to              |
|------------------------|---------------------------|
| `on_l2_keys_stored`    | `policy.on_keys_created`  |
| `on_l2_keys_accessed`  | `policy.on_keys_touched`  |
| `on_l2_keys_deleted`   | `policy.on_keys_removed`  |

### `L2EvictionController` (`storage_controllers/eviction_controller.py`)

A single controller that manages all adapters with eviction enabled. It owns
one background thread and a list of `L2AdapterEvictionState` objects.

**Eviction loop:**

Every second, the thread iterates over all adapter states. For each adapter,
it calls `adapter.get_usage()` which returns
`(current_usage, usage_after_ongoing_eviction)`. If `current_usage` exceeds
that adapter's `trigger_watermark`, the policy's
`get_eviction_actions(eviction_ratio)` is called and the resulting keys are
passed to `adapter.delete()`.

### Eviction Policy (`eviction_policy/`)

The eviction policy is a pure data structure — it tracks keys and decides which
to evict. It has no knowledge of adapters or listeners:

```
EvictionPolicy (abstract)
  ├─ LRUEvictionPolicy   — evicts least-recently-used keys
  ├─ ARCEvictionPolicy   — balances recent and frequently accessed keys
  ├─ IsolatedLRUEvictionPolicy — maintains one LRU list per cache salt
  └─ NoOpEvictionPolicy  — never evicts
```

Policies are created by `CreateEvictionPolicy(eviction_config)` in
`eviction_policy/factory.py`.

`ARCEvictionPolicy` maintains four ordered key indexes. `T1` and `T2` contain
resident recent and frequent keys; `B1` and `B2` contain only the keys of
completed policy evictions. A key recreated from `B1` increases the target
size of `T1`, while a key recreated from `B2` decreases it. Explicit deletes
do not enter ghost history. Since the policy interface exposes ratios and
keys rather than byte sizes, ARC learns capacity from the largest observed
resident-key count; fixed-size chunks and fixed-slot adapters are the closest
fit.

The original ARC paper's `REPLACE(x)` operation can use the incoming key to
break a tie at the adaptive boundary. MP eviction runs later in an independent
pressure loop, so there is no corresponding `x`. The MP policy follows the
request-independent threshold used by vLLM's CPU-offload ARC variant: select
from `T1` when `len(T1) >= int(p)`, otherwise select from `T2`.

## Adapter Implementation Guide

To support eviction in a new adapter:

1. **Call `super().__init__()`** in the adapter's `__init__`. This initializes
   the listener list from the base class.

2. **Fire `_notify_keys_stored(keys, sizes)`** after keys are durably written to L2
   storage (e.g., after a store task completes).

3. **Fire `_notify_keys_deleted(keys, sizes)`** inside `delete()` after keys are
   removed. Fire for every key that is no longer in storage, including keys
   the backend reports as not found (another instance sharing the storage may
   have deleted them): the policy keeps selecting a key it still tracks. Skip
   keys skipped due to pinning and keys whose delete failed.

4. **Fire `_notify_keys_accessed(keys)`** when a lookup or load marks a key as
   recently used (optional — improves LRU accuracy).

5. **Implement `delete(keys)`** to submit the removal of keys from storage
   without waiting for the backend. Deletion is best-effort. Pinned keys (in use
   by an in-flight load) should be skipped; the eviction controller will retry
   them on the next cycle. Some existing adapters (for example FS and S3) still
   wait for the backend inside `delete()`; do not copy that.

6. **Implement `get_usage() -> (current, projected)`** to return the current
   storage utilization as a fraction in [0, 1]. `projected` may equal `current`
   if in-flight deletions are not tracked.

Adapters that do not support eviction (e.g., a remote adapter with unbounded
capacity) can omit steps 2–6 and rely on the base class no-op defaults.

## Adapter Support Matrix

| Adapter                    | `delete` | `get_usage` | Listener events     |
|----------------------------|----------|-------------|---------------------|
| `MockL2Adapter`            | ✓        | ✓           | stored, deleted     |
| `NixlStoreL2Adapter`       | ✓ (skips pinned) | ✓ (pool-based) | stored, deleted |
| `RawBlockL2Adapter`        | ✓ (skips locked) | ✓ | stored, accessed, deleted |
| `FSL2Adapter`              | ✓ (best-effort) | total only (no max cap) | stored, accessed, deleted |
| `NativeConnectorL2Adapter` | ✓ (via `submit_batch_delete`; skips keys a borrowed view holds) | ✓ (client-side, requires `max_capacity_gb`) | stored, deleted |
| `Hf3fsNativeL2Adapter`   | ✓ (via `do_single_delete_result()`) | ✓ (client-side; seeded from `base_paths` at startup) | stored, accessed, deleted |

**Note on `NativeConnectorL2Adapter`:** Eviction support requires two things:

1. The underlying C++ connector must implement `do_single_delete()` (built-in Redis
   and FS connectors do; third-party plugins may not — in which case `delete()` is a
   no-op). A connector that overrides `do_single_delete_result()` instead (built-in
   FS and HF3FS) also reports a key that is already absent as `NOT_FOUND`, and the
   adapter stops tracking it. Other connectors report such a key as not deleted,
   like a failed delete, so it stays tracked.
2. The adapter must be configured with `max_capacity_gb > 0` to enable client-side
   size tracking for `get_usage()`. Without it, `get_usage()` returns `(-1, -1)` and
   the eviction controller will not trigger.

**Note on `Hf3fsNativeL2Adapter`:** Usage is seeded from storage rather than
starting at zero, so a restart does not under-count a volume that already holds data:

1. **Usage source.** When `max_capacity_gb > 0`, the factory builds the client with
   `collect_file_sizes=True`. The connector startup scan (a single pass over
   `base_paths`, gated on `buffer_enabled_ || collect_file_sizes_`) then reports
   every `.data` file together with its on-disk size, deduplicated by wire key so a
   name reachable through overlapping `base_paths` is charged once, and the adapter
   charges those bytes at the end of `__init__`. With `max_capacity_gb == 0` no usage
   scan runs and behaviour is unchanged.
2. **Per-key sizes are seeded too.** The native delete completion reports only which
   keys were removed, and the base class debits `self._key_sizes.pop(key, 0)`. A
   pre-existing key must therefore be present in `_key_sizes` with its real size,
   otherwise every reclaim of it debits 0 bytes, usage never falls, and eviction
   cycles accomplish nothing.
3. **Re-store cannot double-count.** A key already in `_key_sizes` is charged 0 bytes
   by the base class first-store-wins rule in `NativeConnectorL2Adapter`, so writing
   a pre-existing key again does not inflate usage.
4. **One `base_paths` per instance.** With eviction enabled, several LMCache
   instances must not share the same `base_paths`: usage is counted from the shared
   directory while victims are chosen per instance, so each instance would try to
   reclaim the whole pool. The constraint is documented, not enforced at startup.
5. **Usage is a lower bound.** Two kinds of file cannot be attributed to a key and are
   left uncharged: a `base_paths` directory that cannot be opened, and a file whose
   name exceeded `NAME_MAX` and was replaced by the irreversible `l-<sha256>.data`
   digest (`encode_fs_filename`). Both are announced at startup — the scan logs the
   unopenable directory and a `skipped N undecodable name(s)` count, and the adapter
   warns with the number of files and bytes it could not decode. Under-counting
   under-evicts, which is the safe direction; over-counting would reclaim everything.

**Note on `FSL2Adapter`:** `delete()` and the listener events are implemented, so
the base class tracks `total_bytes_used` from the store / delete notifications.
Two caveats:

1. The adapter declares no max capacity, so `usage_fraction == -1.0` and the
   global (capacity-triggered) eviction controller skips it. `delete()` still runs
   when invoked directly (e.g. via the per-user quota path).
2. `delete()` is best-effort: the adapter tracks no per-key in-flight locks, so a
   delete is not skipped when it races an in-flight load or store. A racing load
   degrades to a miss (the load path treats the missing file as not-found); a
   racing store may re-create the key, which a later cycle re-picks.

Example configuration with eviction enabled:

```json
{
  "type": "resp",
  "host": "localhost",
  "port": 6379,
  "max_capacity_gb": 10,
  "eviction": {
    "eviction_policy": "LRU",
    "trigger_watermark": 0.8,
    "eviction_ratio": 0.2
  }
}
```

## Data Flow: Eviction Cycle

```
[Background thread — every 1s]
  │
  ▼
for each L2AdapterEvictionState:
  │
  ▼
  state.adapter.get_usage()
    → (current_usage, _)
    │
    ├─ current_usage < watermark → skip this adapter
    │
    └─ current_usage ≥ watermark
         │
         ▼
    state.policy.get_eviction_actions(eviction_ratio)
         → list[EvictionAction(keys, destination=DISCARD)]
         │
         ▼
    state.adapter.delete(eviction_action.keys)
         │
         ├─ submits removal of keys from storage
         └─ once removed: calls _notify_keys_deleted(deleted_keys)
              │
              ▼
         L2EvictionPolicy bridge → policy.on_keys_removed
              → updates internal tracking (e.g., LRU order)
```

## Relationship to L1 Eviction

L1 and L2 eviction share the same policy classes (`LRUEvictionPolicy`,
`ARCEvictionPolicy`, `IsolatedLRUEvictionPolicy`, `NoOpEvictionPolicy`) and the
same listener-bridge pattern (composition over multi-inheritance). They differ
in how they are wired:

| Aspect              | L1                                   | L2                                    |
|---------------------|--------------------------------------|---------------------------------------|
| Controller          | `L1EvictionController`               | `L2EvictionController`                |
| Listener bridge     | `L1EvictionPolicy`                   | `L2EvictionPolicy`                    |
| Listener interface  | `L1ManagerListener`                  | `L2AdapterListener`                   |
| Usage source        | `BaseL1Manager.get_memory_usage()`   | `L2AdapterInterface.get_usage()`      |
| Config location     | `StorageManagerConfig.eviction_config` | `L2AdapterConfigBase.eviction_config` |
| Cardinality         | One per `StorageManager`             | One controller for all adapters       |
| Created by          | `StorageManager.__init__`            | `StorageManager.__init__`             |
