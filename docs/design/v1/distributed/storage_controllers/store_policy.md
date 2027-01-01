# Store Policy

`lmcache/v1/distributed/storage_controllers/store_policy.py`,
`lmcache/v1/distributed/storage_controllers/deferred_store_policy.py`,
`lmcache/v1/distributed/storage_controllers/p2p_store_policy.py`,
`lmcache/v1/distributed/storage_controllers/second_hit_store_policy.py`

A store policy answers two questions for the `StoreController` after an
object has been written to L1:

1. `select_store_targets(keys, adapters)`: which L2 adapters get which keys.
2. `select_l1_deletions(keys, adapter)`: after `adapter` stored `keys`
   successfully, which of them leave L1.

A policy that defers initial L1 writes and re-evaluates L1-resident keys on
subsequent read-hit accesses subclasses `DeferredStorePolicy(StorePolicy)` and
implements a third method:

3. `select_access_targets(keys, adapters)`: which remaining unrouted L2
   adapters get L1-resident deferred keys that just received a real cache-hit
   access.

The store flow around these calls is described in
[`l2_adapters/overall.md`](../l2_adapters/overall.md#storecontroller).

## Interface

```python
class StorePolicy(ABC):
    def __init__(self, l1_managers: list[L1ManagerInterface]) -> None: ...
    def select_store_targets(self, keys, adapters) -> dict[int, list[ObjectKey]]: ...
    def select_l1_deletions(self, keys, adapter) -> list[ObjectKey]: ...
```

- **`l1_managers`** is every L1 manager of the storage manager, in
  write-placement order. A policy that needs L1 state (memory usage, memory
  tags, configuration) picks the manager it cares about from this list. The
  list is the same for every policy instance; a policy must not assume it only
  contains the L1 of the store controller that owns it.
- **`adapters`** in `select_store_targets` are the descriptors of the adapters
  attached to the calling store controller. An adapter is attached to the
  controller of the one L1 it has affinity with (`resolve_l1_affinity`), so a
  policy only ever sees adapters that can read that L1's objects.
- **`adapter`** in `select_l1_deletions` is the descriptor of the adapter
  whose store task succeeded. It lets a policy drop the L1 copy after a store
  into one kind of adapter and keep it after a store into another.

The storage manager creates one policy instance per store controller with
`create_store_policy(name, l1_managers)`. Both methods are called only from
that controller's loop thread, so a policy may keep plain (unlocked) state.

## Built-in policies

| Name | Class | Targets | L1 deletions |
|---|---|---|---|
| `default` | `DefaultStorePolicy` | every key to every adapter | none |
| `skip_l1` | `BufferOnlyStorePolicy` | every key to every adapter | every key, after any successful store |
| `p2p` | `P2PStorePolicy` | see below | keys stored into a peer |
| `second_hit` | `SecondHitStorePolicy` | keys on their second observation (in-L1 reuse or ghost-history hit) to every adapter | none |

Select one with `--l2-store-policy`. A new policy is a module in
`storage_controllers/` that calls `register_store_policy(name, cls)` at
import time; the package imports every module in the directory, so no
existing file changes.

## `P2PStorePolicy`

For a server whose P2P peers extend its DRAM (for example headless peers with
no inference engine). Objects stay in the local DRAM L1 while it has room;
once it is fuller than a threshold, a newly written object is stored into one
peer and its local copy is dropped.

At construction the policy keeps the L1 manager whose memory tags are
DRAM/LOCAL: the L1 registered with the transfer channel, and therefore the
only one whose objects a P2P adapter can send.

`select_store_targets(keys, adapters)`:

| Adapter | Gets the keys? |
|---|---|
| Not a P2P adapter | Always, as under `default` |
| P2P adapter with `write_enabled=False` | Never. (Under `default` it gets a task that the adapter completes as a 0-byte no-op.) |
| P2P adapters with `write_enabled=True` | Exactly **one** of them, and only when `used / total` of the local DRAM L1 is at or above that adapter's `write_l1_usage_threshold` |

The write-enabled peers take turns: a counter advances each time a task is
sent to a peer, so tasks spread evenly without the policy tracking peer
capacity. A task is not retried on another peer when the chosen one rejects
it; the objects then simply stay local.

`select_l1_deletions(keys, adapter)` returns every key when `adapter` is a
write-enabled P2P adapter and nothing otherwise. The store controller defers
the deletion of a key a reader still holds.

What this adds up to:

```
          local DRAM L1 usage
 0 ───────────────┬───────────────────┬──────────── 1
                  │ threshold (0.7)   │ eviction trigger (0.8)
   objects stay   │  new objects go   │  local eviction would
   local          │  to a peer and    │  discard objects
                  │  leave L1         │
```

- Local usage settles around the threshold: every object stored into a peer
  frees its local buffer, which brings usage back under the threshold.
- An object written below the threshold is never moved later. Only newly
  written objects are candidates.
- A store task that fails (peer full, peer unreachable, key already on the
  peer) keeps its objects local, where normal eviction applies.
- The threshold must be below the L1 eviction trigger watermark, otherwise
  eviction discards local objects before any are stored into a peer. The
  server warns at startup when it is not.

Interaction with the prefetch policy: the store policy only decides where a
newly written object goes. When an object is later read back from a peer, the
prefetch policy decides whether the main server keeps that copy. Under the
default prefetch policy it does, so read-backs accumulate in the local L1,
lift it over the eviction watermark, and evict objects that live nowhere
else. In a two-node run with a 4 GiB main L1 this cut the share of prompt
tokens served from cache from 95 % to 63–74 %. `--enable-p2p-write` therefore
also selects the `skip_l1` prefetch policy, which makes read-backs temporary,
when `--l2-prefetch-policy` is `default`.

Where the threshold comes from: it is a field of `P2PL2AdapterConfig`
(`write_l1_usage_threshold`), filled by the P2P controller from
`--p2p-write-l1-usage-threshold` for every adapter it creates. It lives on the
adapter config because that is the only per-adapter data a policy receives.

`--enable-p2p-write` selects this policy automatically when
`--l2-store-policy` is `default`. With another policy chosen explicitly, that
policy decides what goes to peers and the threshold does not apply. The two
selections are independent: each replaces only a policy left at `default`.

## `SecondHitStorePolicy`

Applies the S3-FIFO / 2Q flash-admission principle to LMCache's tiered storage
so one-hit long-document scans do not amplify writes or congest L2 write queues
(for example NVMe/SSD/disk backends):

```
L1 write (1st time) ──► select_store_targets records identity in ghost history,
                         returns {} (deferred in L1)
                         │
                         ├─► never accessed before L1 eviction ─► 0 L2 bytes written
                         │     │
                         │     └─► rewritten later while still in ghost history
                         │           ─► select_store_targets admits to L2 immediately
                         │
                         └─► real cache-hit access in L1 (PrefetchController L1 hit
                             or LookupModule GPU-covered prefix touch)
                               ─► StoreController calls select_access_targets
                                  with unrouted active adapters only
                               ─► admitted to L2 regardless of ghost window size;
                                  cleared from deferred set
```

Select it with `--l2-store-policy second_hit`.

### Deferred Access Re-evaluation via `DeferredStorePolicy`

Policies that opt into deferred L1 access re-evaluation subclass
`DeferredStorePolicy(StorePolicy)` (`deferred_store_policy.py`). This preserves
the frozen `StorePolicy` interface and keeps write-only policies (`default`,
`skip_l1`, `p2p`) completely unaffected:

- **Zero overhead for write-only policies:** When the policy does not implement
  `DeferredStorePolicy`, `StoreController` installs the plain `StoreListener`
  whose `on_l1_keys_accessed` is a no-op (no lock, no list copy, no eventfd
  wakeup) and never populates `_deferred_adapters`. `P2PStorePolicy`'s
  single-peer routing and below-threshold local retention are therefore 100%
  untouched.
- **Maintenance vs. cache-hit touches (`MAINTENANCE_TOUCH_ATTRIBUTE`):**
  `LookupModule.end_session()` touches every chunk of a finished request (even
  freshly written cold chunks) solely to preserve LRU prefix eviction order. It
  tags those keys with `MAINTENANCE_TOUCH_ATTRIBUTE = True` in
  `extra_attributes`. Eviction policies still refresh recency, while
  `StoreController`'s access-tracking listener ignores maintenance touches so
  single-request cold scans write 0 bytes to L2. Genuine cache-hit touches
  (`PrefetchController` L1 hits and `LookupModule.lookup` engine-covered prefix
  touches) do not set the flag and trigger deferred promotion.
- **Per-key causal order & lifecycle hygiene:**
  - The internal access-tracking listener stores accessed keys in an
    insertion-ordered deduplicated map, discards any earlier access of a key
    when a fresh `on_l1_keys_write_finished` arrives in the same poll round,
    prunes deleted keys from both pending writes and accesses, and guards
    notifier calls against post-`close()` callbacks.
  - On each deferred access, `StoreController` queues keys under the same
    in-flight budget discipline and calls
    `select_access_targets(group, remaining_descriptors)` with **only** the
    active adapters that have not yet received a store for those keys.
  - Dynamically attaching an adapter (`add_adapter`) adds the new adapter ID to
    existing resident deferred entries; removing an adapter, deleting a key
    from L1, rewriting a key, or stopping the controller clears stale entries
    so memory stays bounded by resident L1 keys.

### Policy State and Semantics

- **Ghost history:** `SecondHitStorePolicy` keeps an `OrderedDict` of
  `ObjectKeyIdentity` entries bounded to `max_history_entries` (default
  `262_144`). Because `StorePolicy` methods run exclusively on the owning
  `StoreController`'s loop thread, this structure needs no lock.
- **`select_store_targets(keys, adapters)` (initial L1 write):**
  - Returns `{}` immediately when `keys` or `adapters` is empty.
  - Deduplicates repeated identities within a single call so one batch counts
    as at most one observation per identity.
  - For each distinct `key.identity`:
    - If already in the ghost history (post-eviction re-write), refreshes its
      recency (`move_to_end`) and admits `key` to every adapter in `adapters`.
    - Otherwise inserts `key.identity` into the ghost history (evicting the
      oldest entry when full) and declines admission on this write.
- **`select_access_targets(keys, adapters)` (L1-resident cache-hit access):**
  - Returns `{}` when `keys` or `adapters` is empty.
  - Deduplicates repeated identities within the call, records/refreshes each
    identity in the ghost history, and admits every key to every adapter in
    `adapters` regardless of whether its ghost entry was evicted while resident
    in L1.
- **`select_l1_deletions(keys, adapter)`:** always returns `[]`, keeping hot
  reused objects in L1.

### Workload Evaluation

On a mixed 20% reused / 80% one-hit scan workload (200 chunks at 512 KiB each =
100 MiB total L1 writes: 10 multi-turn sessions of 4 chunks interleaved with 10
one-time long-document scans of 16 chunks, evaluated with `DramL1Manager`,
`StoreController`, and `MockL2Adapter`):

| L2 Capacity | Policy | L2 Bytes Written | Write Reduction | L2 Store Tasks | Hot L2 Hit Rate (post-L1 eviction) |
|---|---|---|---|---|---|
| 256 MiB (unconstrained) | `default` | 100.0 MiB (104,857,600 B) | — | 20 | 100.0% (40/40) |
| 256 MiB (unconstrained) | `second_hit` | 20.0 MiB (20,971,520 B) | **80.0%** | 10 | **100.0%** (40/40) |
| 32 MiB (capacity-bound) | `default` | 100.0 MiB (104,857,600 B) | — | 20 | 40.0% (16/40) |
| 32 MiB (capacity-bound) | `second_hit` | 20.0 MiB (20,971,520 B) | **80.0%** | 10 | **100.0%** (40/40) |
