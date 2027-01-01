# Frozen interface of `lmcache/v1/distributed/`

This page describes every frozen class of `lmcache/v1/distributed/`: what a
caller can call, what it observes, and the contracts that span several calls.
The rule for frozen interfaces, the decorators and the snapshot check are in
[`../../FROZEN_INTERFACES.md`](../../FROZEN_INTERFACES.md). The recorded
surface is `tools/frozen_interfaces.lock`, and every signature below matches it.

Signatures are written as Python stubs. A member marked
`@deprecated_interface` is frozen and no longer maintained: it stays exactly as
it is, and callers should move to its replacement
([Deprecated members](#deprecated-members)).

## Overview

```text
                         caller
                           |
                           v
 +-----------------------------------------------------------+
 | StorageManager                                            |
 |   write:    reserve_write -> finish_write | abort_write   |
 |   prefetch: submit_prefetch_task -> query_prefetch_status |
 |             | abandon_prefetch_task                       |
 |   read:     unsafe_read -> finish_read                    |
 |   delete:   delete_keys      L2: add/delete_l2_adapter    |
 |   L1:       describe_l1_memory                            |
 +-----------------------------------------------------------+
     |                 |                    |
     v                 v                    v
 WritePolicy    L1ManagerInterface    storage controllers
                (one per L1, each     StoreController    -> StorePolicy
                 with an              PrefetchController -> PrefetchPolicy
                 L1MemoryManager-     L1/L2EvictionController
                 Protocol allocator)                     -> EvictionPolicy
                                            |
                                            v
                                     L2AdapterInterface
                                     (one per L2 adapter)
```

- **`StorageManager`** is the single entry point. It owns one or more L1
  managers, the L2 adapters and the storage controllers. A caller writes,
  prefetches, reads and deletes objects through it, and reads the description
  of every L1 memory with `describe_l1_memory()`.
- **`L1ManagerInterface`** is the surface of one L1 memory, as the
  storage manager and the storage controllers call it. Its allocator satisfies
  **`L1MemoryManagerProtocol`**.
- **`L2AdapterInterface`** is the non-blocking surface of one L2 backend:
  store, lookup and lock, load, unlock, delete.
- **Storage controllers** (`StoreController`, `PrefetchController`,
  `L1EvictionController`, `L2EvictionController`) move objects between the
  tiers in the background. Each implements `StorageControllerInterface`.
- **Policy interfaces** decide placement and movement: `WritePolicy` (which L1
  a write goes to), `StorePolicy` (which L2 adapters store an L1 object),
  `PrefetchPolicy` (which tier serves each requested object), `EvictionPolicy`
  (which objects to evict). `QuotaManager` holds per-`cache_salt` byte limits.
- **Listeners** (`L1ManagerListener`, `L2AdapterListener`) receive the key
  notifications of an L1 manager or an L2 adapter.

### Frozen classes

| Module | Frozen classes |
|---|---|
| `api.py` | `ObjectKey`, `MemoryTags`, `GroupedObjectKeys`, `PrefetchTaskSpec`, `PrefetchHandle`, `PrefetchResult` |
| `error.py` | `L1Error`, `L1ReconfigureError` (deprecated) |
| `eviction.py` | `EvictionPolicy` |
| `internal_api.py` | `L1ManagerInterface`, `L1ManagerListener`, `L2AdapterListener`, `L1MemoryDesc`, `L1MemoryInfo` |
| `l2_adapters/base.py` | `L2AdapterInterface`, `AdapterUsage` |
| `l2_adapters/reconfiguration.py` | `L2ReconfigureError` (deprecated) |
| `memory_manager/l1_manager_protocol.py` | `L1MemoryManagerProtocol` |
| `quota_manager.py` | `QuotaManager` |
| `storage_controller.py` | `StorageControllerInterface` |
| `storage_controllers/eviction_controller.py` | `L1EvictionController`, `L2EvictionController` |
| `storage_controllers/prefetch_controller.py` | `PrefetchController` |
| `storage_controllers/prefetch_policy.py` | `PrefetchPolicy` |
| `storage_controllers/store_controller.py` | `StoreController` |
| `storage_controllers/store_policy.py` | `StorePolicy` |
| `storage_controllers/utils.py` | `L2AdapterDescriptor` |
| `storage_controllers/write_policy.py` | `WritePolicy` |
| `storage_manager.py` | `StorageManager` |

Other public names of these modules are listed in the lock file as
`non-frozen` and may change. Several of them appear in frozen signatures:

| Name | Defined in | Meaning |
|---|---|---|
| `L1ManagerId` | `lmcache/v1/common/memory_management.py` | `NewType` over `int`. The process-local id of one L1 manager. Callers only compare it, use it as a dict key and pass it back. |
| `L1OperationResult` | `internal_api.py` | `tuple[L1Error, MemoryObj \| None]`, one per key of an L1 call. |
| `L2TaskId` | `l2_adapters/base.py` | `int`, the id of one L2 adapter task. |
| `PrefetchRequestId` | `storage_controllers/prefetch_controller.py` | `int`, the id of one prefetch controller request. |
| `FetchingPolicy` | `api.py` | `Literal["prefix", "full", "whole_chunk"]` (see `PrefetchTaskSpec`). |
| `PrefetchLockMode` | `api.py` | `LOCK`: prefetched objects stay read-locked until the caller releases them. `NO_LOCK`: they stay resident and unlocked. |
| `PrefetchPriority` | `api.py` | `NORMAL`: waits in arrival order under the in-flight watermark. `HIGH`: no `NORMAL` request starts while a `HIGH` one waits. |
| `FULL_ATTENTION_WINDOW_CHUNKS` | `api.py` | `-1`, the `sliding_window_size` of a full-attention object group. |

## Data types

### `ObjectKey`

```python
@frozen_interface
@dataclass(frozen=True, init=False)
class ObjectKey:
    identity: ObjectKeyIdentity
    extra_attributes: dict[str, object] = field(default_factory=dict, compare=False, repr=False)

    def __init__(
        self,
        chunk_hash: bytes | None = None,
        model_name: str | None = None,
        kv_rank: int | None = None,
        object_group_id: int | None = None,
        cache_salt: str | None = None,
        *,
        identity: ObjectKeyIdentity | None = None,
        extra_attributes: dict[str, object] | None = None,
        tags: Mapping[str, str] | None = None,
    ) -> None: ...
    def __hash__(self) -> int: ...
    def __getstate__(self) -> dict[str, object]: ...
    @property
    def chunk_hash(self) -> bytes: ...
    @property
    def model_name(self) -> str: ...
    @property
    def cache_salt(self) -> str: ...
    @property
    def kv_rank(self) -> int: ...
    @property
    def object_group_id(self) -> int: ...
    def to_encoded_object_key(self) -> 'EncodedObjectKey': ...
    @staticmethod
    def IntHash2Bytes(chunk_hash: int) -> bytes: ...
    @staticmethod
    def Bytes2IntHash(chunk_hash: bytes) -> int: ...
    @staticmethod
    def ComputeKVRank(world_size: int, global_rank: int, local_world_size: int, local_rank: int) -> int: ...
    @staticmethod
    def WorldSizeFromKVRank(kv_rank: int) -> int: ...
```

The identifier of one stored object. Equality and hashing use `identity` only.
`extra_attributes` is request-scoped metadata that L2 adapters may read and
must not mutate.

- `__init__` builds a key from `identity`, or from the flat fields
  `chunk_hash`, `model_name` and `kv_rank` (required without `identity`).
  Explicit flat fields override the identity. `object_group_id` defaults to
  `0` and `cache_salt` to `""` without an identity. `extra_attributes` is
  shallow-copied. Raises `TypeError` when a required flat field is missing and
  `ValueError` when an identity field violates its invariant.
- `__hash__` hashes the identity once per object. `__getstate__` leaves that
  kept hash out of pickled and copied state, since string hashes differ between
  processes.
- The five properties read the identity's fields.
- `to_encoded_object_key()` returns the JSON-safe projection.
- `ComputeKVRank` packs a worker's position in a `world_size` setup into the
  `kv_rank` bitmap. `WorldSizeFromKVRank` recovers `world_size` from it.
  `IntHash2Bytes` and `Bytes2IntHash` convert a chunk hash between `int` and
  `bytes`.

### `MemoryTags`

```python
@frozen_interface
@dataclass(frozen=True)
class MemoryTags:
    ANY_ID: ClassVar[str] = "any"

    segment: MemorySegment
    residency: MemoryResidency
    id: str = ANY_ID

    def matches(self, other: "MemoryTags") -> bool: ...
```

The intrinsic memory properties of an L1 manager or an L2 adapter, and the
name of that one location. `MemorySegment` is one of `VRAM`, `DRAM`, `CXL`,
`GDS`, `STORAGE`, `ANY`. `MemoryResidency` is one of `LOCAL`, `REMOTE`,
`SHADOW`, `ANY`. Tags select prefetch sources, write and delete targets, and
the L1 an L2 adapter is bound to (its affinity L1), and a cache policy action
names a location by them. See [`memory_tags.md`](memory_tags.md).

- `id` says which location is meant. It defaults to `ANY_ID`; no L1 manager or
  L2 adapter reports another value yet.
- `==` and hashing are exact over `segment`, `residency` and `id`.
- `matches(other)` selects by part of the tags: a field matches when both sides
  are equal or either side is `ANY` (`ANY_ID` for `id`). It is symmetric.

### `GroupedObjectKeys`

```python
@frozen_interface
@dataclass(frozen=True)
class GroupedObjectKeys:
    keys: list[ObjectKey]
    object_group_id: int
    layout_desc: MemoryLayoutDesc
    sliding_window_size: int = FULL_ATTENTION_WINDOW_CHUNKS
    num_kv_readers: int = 1

    def __post_init__(self) -> None: ...
```

One row of a prefetch: the keys of one `(object group, kv rank)` pair, in chunk
order. `keys[i]` covers tokens `[i * chunk_size, (i + 1) * chunk_size)`, so a
key's index is its chunk index.

- `layout_desc` is the memory layout of the group's objects, used to stage L2
  loads in L1.
- `sliding_window_size` is the number of trailing prefix chunks the group
  needs to serve a prefix: `-1` for full attention, `w >= 1` for a window of
  `w` chunks (`1` for recurrent state).
- `num_kv_readers` is the number of read locks a prefetch takes per object of
  the row, one per reader that will read it. It is ignored under `NO_LOCK`.
- `__post_init__` raises `ValueError` for an invalid `sliding_window_size` or
  `num_kv_readers < 1`.

```text
              chunk 0   chunk 1   chunk 2
row 0  g0 r0  [ key ]   [ key ]   [ key ]   GroupedObjectKeys(object_group_id=0)
row 1  g0 r1  [ key ]   [ key ]   [ key ]
row 2  g1 r0  [ key ]   [ key ]   [ key ]   GroupedObjectKeys(object_group_id=1,
row 3  g1 r1  [ key ]   [ key ]   [ key ]                     sliding_window_size=w)
```

### `PrefetchTaskSpec`

```python
@frozen_interface
@dataclass(frozen=True)
class PrefetchTaskSpec:
    key_groups: list[GroupedObjectKeys]
    fetching_policy: FetchingPolicy = 'prefix'
    lock_mode: PrefetchLockMode = PrefetchLockMode.LOCK
    allowed_l1_memory_tags: frozenset[MemoryTags] | None = None
    allowed_l2_memory_tags: frozenset[MemoryTags] | None = None
    priority: PrefetchPriority = PrefetchPriority.NORMAL
    held_bytes: int = 0
    on_lookup_finished: Callable[[list['Bitmap']], None] | None = None
    on_prefetch_finished: Callable[[list['Bitmap'], dict[ObjectKey, L1ManagerId]], None] | None = None

    def __post_init__(self) -> None: ...
    @property
    def group_size(self) -> int: ...
    @property
    def group_layout_descs(self) -> dict[int, MemoryLayoutDesc]: ...
```

A prefetch request: which objects to make resident in L1, and how.

- `key_groups`: one row per `(object group, kv rank)`, in any order. Every row
  holds the same number of keys, `group_size`. Results are reported per row,
  in `key_groups` order.
- `fetching_policy`:
  - `"prefix"` serves only the longest prefix every row can serve under its
    window.
  - `"full"` serves every found cell. Rows are independent, so a chunk one row
    holds is served even when another row misses it.
  - `"whole_chunk"` is like `"full"`, but serves a chunk only when every row
    holds it.
- `lock_mode`: see `PrefetchLockMode` above.
- `allowed_l1_memory_tags`: the tags of the L1 managers whose resident objects
  count as hits. `allowed_l2_memory_tags`: the tags of the L2 adapters to look
  up and load from. For both, `None` allows every manager or adapter and an
  empty set allows none. An object loaded from an L2 adapter lands in that
  adapter's affinity L1 even when its tags are not allowed, and a key already
  resident there cannot be loaded again and is a miss.
- `priority`: see `PrefetchPriority` above.
- `held_bytes`: L1 bytes the caller already holds read-locked from an earlier
  request. They are not counted against this request's in-flight budget.
- `on_lookup_finished(found)`: called once when the lookup phase is finished,
  with one bitmap per row. A set bit means the key was found in an allowed L1
  manager or an allowed L2 adapter.
- `on_prefetch_finished(hits, l1_owners)`: called once when the result can be
  queried, with the result's `hit_cells` and `l1_owners`. `l1_owners` is empty
  under `NO_LOCK`.
- `__post_init__` raises `ValueError` for empty `key_groups`, rows of
  different sizes, or an unknown `fetching_policy`.
- `group_layout_descs` maps each object group id to its layout.

Callback guarantees:

- A callback must not block and must not call back into the storage manager in
  a way that waits on the prefetch controller (adding or removing an L2
  adapter, closing). Until a callback returns, the controller serves no other
  request, and `query_prefetch_status` and `abandon_prefetch_task` calls from
  other threads wait.
- A caller must not assume which thread runs a callback. A request served from
  L1 only runs its callbacks on the submitting thread, before
  `submit_prefetch_task` returns.
- No callback is called once `abandon_prefetch_task` has returned for the
  task, nor for a task still in progress when the storage manager closes.
- A request that fails inside the controller is reported as a miss: each
  callback not called yet is called with all-zero bitmaps and no owners.
- An exception a callback raises is logged and does not affect the request.
- Callbacks are not recorded in traces, so a replayed request has none.

### `PrefetchHandle`

```python
@frozen_interface
@dataclass(frozen=True)
class PrefetchHandle:
    prefetch_request_id: int
    external_request_id: str
    total_requested_keys: int
    submit_time: float
    sliding_windows: tuple[int, ...] = ()
```

Returned by `submit_prefetch_task` and passed back to `query_prefetch_status`
and `abandon_prefetch_task`. `prefetch_request_id` is `-1` for an
already-complete empty request. `external_request_id` is the caller's id for
log tracing. `total_requested_keys` counts the requested keys. `submit_time` is
a monotonic timestamp. `sliding_windows` holds each row's
`sliding_window_size`, in row order.

### `PrefetchResult`

```python
@frozen_interface
@dataclass(frozen=True)
class PrefetchResult:
    hit_cells: list['Bitmap']
    l1_hit_cells: list['Bitmap']
    l2_hit_cells: list['Bitmap']
    found_cells: 'list[Bitmap] | None' = None
    l1_owners: dict[ObjectKey, L1ManagerId] = field(default_factory=dict)

    def __post_init__(self) -> None: ...
    @property
    def l1_hit_count(self) -> int: ...
    @property
    def l2_hit_count(self) -> int: ...
```

The outcome of a prefetch, one bitmap per row, in `key_groups` order.

- Bit `i` of `hit_cells[k]` is set if and only if `key_groups[k].keys[i]` is
  resident in L1 when the task finished, and read-locked under `LOCK`.
- `l1_hit_cells` marks the hits L1 already held, `l2_hit_cells` the hits the
  task loaded from L2. They are disjoint and their union is `hit_cells`.
  `l1_hit_count` and `l2_hit_count` count their set bits.
- `found_cells`, a superset of `hit_cells`, marks what existed in L1 or was
  locked in L2 at planning time. A found cell that is not a hit was left out by
  the fetching policy or did not fit in L1. `None` when not reported.
- `l1_owners` maps each read-locked key to the L1 manager holding it. Pass it
  to `unsafe_read` and `finish_read`.

### `L1Error`

```python
@frozen_interface
class L1Error(enum.Enum):
    SUCCESS = enum.auto()
    KEY_NOT_EXIST = enum.auto()
    KEY_NOT_READABLE = enum.auto()
    KEY_NOT_WRITABLE = enum.auto()
    KEY_IN_WRONG_STATE = enum.auto()
    KEY_IS_LOCKED = enum.auto()
    OUT_OF_MEMORY = enum.auto()
```

The per-key result codes of `L1ManagerInterface` and
`L1MemoryManagerProtocol`. An L1 manager that cannot honor a call answers with
these codes instead of raising.

### `L1MemoryDesc`

```python
@frozen_interface
@dataclass(frozen=True)
class L1MemoryDesc:
    ptr: int
    size: int
    align_bytes: int
    stable_registration_size: int | None = None
    use_hugepages: bool = False
```

A contiguous L1 memory arena that can be registered with an external backend:
base address, final size in bytes, allocation alignment, and whether the
allocator uses hugepages. `stable_registration_size` is the size that can be
registered now. For an allocator that grows lazily it is the currently pinned
prefix, and `None` means no stable size is exposed.

### `L1MemoryInfo`

```python
@frozen_interface
@dataclass(frozen=True)
class L1MemoryInfo:
    memory_tags: MemoryTags
    memory_desc: L1MemoryDesc | None
    read_ttl_seconds: int
```

The read-only description of one L1 memory, as `describe_l1_memory()` returns
it: its memory tags, its registerable buffer (`None` when it has none), and how
long a read lock taken on it stays valid, in seconds.

### `AdapterUsage`

```python
@frozen_interface
@dataclass(frozen=True)
class AdapterUsage:
    total_bytes_used: int
    total_capacity_bytes: int
    bytes_by_cache_salt: Mapping[str, int] = field(default_factory=lambda: _EMPTY_BY_CACHE_SALT)

    @property
    def usage_fraction(self) -> float: ...
```

An immutable snapshot of one L2 adapter's usage, total and per
`ObjectKey.cache_salt`. `bytes_by_cache_salt` is read-only. `usage_fraction` is
`total_bytes_used / total_capacity_bytes` in `[0, 1]`, or `-1.0` when the
capacity is unknown (`total_capacity_bytes <= 0`).

### `L2AdapterDescriptor`

```python
@frozen_interface
@dataclass(frozen=True)
class L2AdapterDescriptor:
    index: int
    config: L2AdapterConfigBase

    @property
    def type_name(self) -> str: ...
```

Describes one L2 adapter to the controllers and policies without exposing the
adapter object. `index` is the adapter's stable id. `type_name` is the
registered adapter type name of `config`, such as `"fs"`.

## `StorageManager`

```python
@frozen_interface
class StorageManager:
    def __init__(self, config: StorageManagerConfig) -> None: ...
```

`__init__` creates the configured L1 managers, the L2 adapters and the storage
controllers. It raises `ValueError` when an L1 configuration is invalid or maps
a Device-DAX range another L1 owns, when no L1 has the memory tags an L2
adapter wants, or when a policy name is unknown.

### Write path

```python
    def reserve_write(
        self,
        keys: list[ObjectKey],
        layout_desc: MemoryLayoutDesc,
        is_temporary: bool = False,
        *,
        allowed_l1_memory_tags: frozenset[MemoryTags] | None = None,
        writer_tag: str = _DEFAULT_WRITER_TAG,
    ) -> tuple[dict[ObjectKey, MemoryObj], dict[ObjectKey, L1ManagerId]]: ...
    def finish_write(
        self,
        keys: list[ObjectKey],
        l1_owners: dict[ObjectKey, L1ManagerId],
        *,
        writer_tag: str = _DEFAULT_WRITER_TAG,
    ) -> None: ...
    def abort_write(
        self,
        keys: list[ObjectKey],
        l1_owners: dict[ObjectKey, L1ManagerId],
        *,
        writer_tag: str = _DEFAULT_WRITER_TAG,
    ) -> None: ...
```

**`reserve_write`** reserves one memory object per key in L1 for the caller to
fill. The configured `WritePolicy` chooses the L1 manager of each key.

- `layout_desc` is the memory layout of the objects.
- `is_temporary=True` stores the objects as temporary: L1 deletes each one
  when its last read lock is released and never offloads it to L2.
- `allowed_l1_memory_tags` restricts the reservation to the L1 managers whose
  memory tags are in the set. `None` allows every L1 manager. A key no allowed
  L1 manager can hold is not reserved.
- `writer_tag` identifies the writer. A key that a writer with the same tag is
  still writing is not reserved. Writers with different tags can reserve one
  key at the same time, each with its own memory object. Every caller that
  omits the argument shares one default tag.
- Returns two dicts with the same keys: each reserved key's memory object, and
  each reserved key's L1 manager (the `l1_owners` that `finish_write` and
  `abort_write` take). A key that could not be reserved, for example because
  L1 is out of memory or the key is being written, is in neither dict.
- Raises `ValueError` when the write policy names an L1 manager that is not
  registered or not allowed, or does not place every key exactly once.

A reserved object is staged: readers do not see it until its write is
finished.

**`finish_write`** admits the objects that `reserve_write` reserved. Each one
becomes visible to readers, unless its key is already resident, in which case
the reserved copy is dropped. `l1_owners` is the second dict `reserve_write`
returned, and `writer_tag` the tag the keys were reserved with. Reservations
made with another tag are left alone. Raises `ValueError` when `l1_owners`
omits a key or names an unregistered L1 manager.

**`abort_write`** discards reserved objects without admitting them, for a
store that failed. Call it only after every device write into the reserved
buffers has finished. Arguments and errors are those of `finish_write`.

### Prefetch

```python
    def submit_prefetch_task(self, spec: PrefetchTaskSpec, external_request_id: str = '') -> PrefetchHandle: ...
    def query_prefetch_status(self, handle: PrefetchHandle) -> PrefetchResult | None: ...
    def abandon_prefetch_task(self, handle: PrefetchHandle) -> None: ...
```

**`submit_prefetch_task`** starts making the objects of `spec` resident in L1:
keys already in an allowed L1 manager are read-locked (under `LOCK`), and the
rest is looked up and loaded from the allowed L2 adapters. It returns a handle
at once. `external_request_id` is carried in logs. A spec that allows no L2
adapter (`allowed_l2_memory_tags=frozenset()`), or a storage manager with no
L2 adapter, is served from L1 on the calling thread, and its result is
available when the call returns.

**`query_prefetch_status`** returns `None` while the task is in progress, then
its `PrefetchResult` once. Later calls for the same handle return `None`.

There is no blocking wait. A caller that must not poll sets the spec's
`on_prefetch_finished` callback (see `PrefetchTaskSpec`).

**`abandon_prefetch_task`** gives up a task whose result nobody will query.
Afterwards the caller owes nothing for it:

| Task state when abandoned | What happens |
|---|---|
| lookup or load in progress | every lock the task holds or still takes is released when it finishes, and no result is stored |
| finished, result not queried | each hit key gives back its row's `num_kv_readers` read locks, in the call |
| result already queried | nothing: the read locks belong to the caller, who releases them with `finish_read` |
| unknown handle, or abandoned before | nothing |

Read locks of a task older than its L1 manager's read-lock TTL are left alone:
they have expired or other readers extended them, and releasing them could take
a later reader's lock. No completion callback runs after the call returns, and
no read is reported for the task.

### Read path and read locks

```python
    def unsafe_read(self, keys: list[ObjectKey], l1_owners: dict[ObjectKey, L1ManagerId] | None = None) -> tuple[list[ObjectKey], list[MemoryObj]]: ...
    def finish_read(self, keys: list[ObjectKey], read_locks: int = 1, l1_owners: dict[ObjectKey, L1ManagerId] | None = None) -> None: ...
```

**`unsafe_read`** returns objects the caller already holds read locks on from
a prefetch. It takes no lock and releases none.

- `l1_owners` is the prefetch result's `l1_owners`. With `None`, the storage
  manager finds each key's L1 manager itself.
- Returns `(good_keys, good_objs)`: the readable subset of `keys` and their
  objects, both in the order of `keys`. A key missing from L1 or not
  read-locked is left out, never raised for, and the caller must not release
  it.
- Each key left out is reported as an `SM_READ_FAILED` event, with reason
  `not_found` (not in L1) or `write_locked` (in L1 but not read-locked).
- Raises `ValueError` when `l1_owners` is given and names no L1 manager of this
  storage manager for one of `keys`.

**`finish_read`** releases read locks. It is the single release call of the
read path: pass exactly the `good_keys` that `unsafe_read` returned.

- `read_locks` is the number of locks to release per key. A reader releases
  one. To release a prefetch's locks without reading, pass the row's
  `num_kv_readers`.
- `l1_owners` is the prefetch result's `l1_owners`. With `None`, a single L1
  manager releases every key. With several L1 managers and no owners, each key
  is released in the first L1 manager, in placement order, that holds it
  read-locked, and a warning is logged.
- Publishes `SM_READ_FINISHED` with the keys whose release succeeded and
  failed.

### Recency

```python
    def touch_cached_keys(self, keys: list[ObjectKey]) -> None: ...
```

Refreshes eviction recency of the keys in L1 and in L2 without moving bytes.

### Deletion

```python
    def delete_keys(
        self,
        keys: list[ObjectKey],
        *,
        l1_memory_tags: frozenset[MemoryTags] | None,
        l2_memory_tags: frozenset[MemoryTags] | None,
        force: bool = False,
    ) -> None: ...
```

Deletes keys from the L1 managers and L2 adapters selected by memory tags. Both
tiers must be stated on every call.

- `l1_memory_tags` selects every L1 manager whose `get_memory_tags()` is in the
  set. `l2_memory_tags` selects every L2 adapter likewise. `None` or an empty
  set selects nothing on that tier.
- `force=True` also deletes L1 keys that are read-locked or have a live write
  reservation. `force=False` keeps them. `force` does not apply to L2.
- Thread-safe, synchronous and idempotent. Missing keys are a no-op. The L1
  delete happens in the call. The L2 delete is only submitted to each selected
  adapter, and its completion is not tracked. An adapter whose delete raises is
  logged and skipped, and the other adapters still get the delete.
- Nothing is returned. Deletions are reported only through the notifications
  the L1 managers and L2 adapters publish (`L1_KEYS_EVICTED`,
  `L2_KEYS_DELETED`, and the registered listeners).

A reservation that was never filled is not deleted with `delete_keys` but
discarded with `abort_write`.

### L1 memory description

```python
    def describe_l1_memory(self) -> dict[L1ManagerId, L1MemoryInfo]: ...
    def get_l1_usage(self) -> tuple[int, int]: ...
```

**`describe_l1_memory`** returns a new dict with one `L1MemoryInfo` per L1, in
write-placement order, keyed by the id that `reserve_write`,
`PrefetchResult.l1_owners` and `MemoryObj.get_l1_manager()` report for objects
in that L1. The ids, memory tags and read TTLs are the same on every call for
the lifetime of the storage manager, so a caller may keep them. Each
`memory_desc` is read at call time: the `stable_registration_size` of an L1
that grows lazily can be larger on a later call.

```python
described = storage_manager.describe_l1_memory()
# {L1ManagerId(0): L1MemoryInfo(memory_tags=MemoryTags(DRAM, LOCAL),
#                               memory_desc=L1MemoryDesc(ptr=..., size=..., ...),
#                               read_ttl_seconds=300),
#  L1ManagerId(1): L1MemoryInfo(memory_tags=MemoryTags(GDS, LOCAL),
#                               memory_desc=None, read_ttl_seconds=300)}
dram_l1 = next(
    l1_id
    for l1_id, info in described.items()
    if info.memory_tags == MemoryTags(MemorySegment.DRAM, MemoryResidency.LOCAL)
)
```

**`get_l1_usage`** returns `(used_bytes, total_bytes)` of L1.

### L2 adapter management

```python
    def add_l2_adapter(self, config: L2AdapterConfigBase) -> int: ...
    def delete_l2_adapter(self, adapter_id: int, timeout: float = 30.0) -> None: ...
    def l2_adapters(self) -> list[tuple[L2AdapterDescriptor, L2AdapterInterface]]: ...
    def get_l2_usages_by_type(self) -> dict[str, list[AdapterUsage]]: ...
    def get_usage_bytes_by_cache_salt(self) -> dict[str, int]: ...
```

**`add_l2_adapter`** creates and attaches an L2 adapter at runtime and returns
its stable id. Blocking and thread-safe. Raises `ValueError` when no L1 has the
memory tags the adapter wants, when the adapter registers a single L1 memory
region while its L1 spans more than one Device-DAX arena, or when a DAX device
is already mapped by L1 or another L2 adapter.

**`delete_l2_adapter`** drains and removes an adapter at runtime. Blocking and
thread-safe. New stores and prefetches stop going to the adapter, its in-flight
work finishes, the controllers drop it, and it is closed.

- Raises `ValueError` when no adapter with `adapter_id` is active.
- Raises `TimeoutError` when draining does not finish within `timeout`
  seconds. The adapter stays active (draining) so the caller can retry.
- Raises whatever the adapter's `close` raises. The adapter is then no longer
  active, and a retry skips the drain and closes it again.

**`l2_adapters`** returns the active adapters with their descriptors, in
ascending id order (configuration order, then runtime additions). It is empty
when no L2 is configured. The set can change at runtime, so do not cache it.

**`get_l2_usages_by_type`** returns one `AdapterUsage` per active adapter,
grouped by adapter type name. Adapters whose `get_usage()` raises are skipped.

**`get_usage_bytes_by_cache_salt`** returns the bytes per `cache_salt`, summed
over every L2 adapter.

### Quotas and capacity

```python
    @property
    def quota_manager(self) -> QuotaManager: ...
    def publish_capacity(self) -> None: ...
```

**`quota_manager`** is the per-`cache_salt` quota registry the L2 eviction
controller enforces. It is never `None`.

**`publish_capacity`** publishes the whole current capacity topology as one
`SM_CAPACITY_CHANGED` event. Later capacity changes publish themselves.

### Lifecycle and status

```python
    def clear(self, force: bool = False) -> None: ...
    def close(self) -> None: ...
    def report_status(self) -> dict: ...
    def memcheck(self) -> bool: ...
```

- **`clear`** drops L1 objects. With `force=False` it keeps write-locked and
  read-locked objects. With `force=True` it drops every object, which can
  corrupt in-flight stores and prefetches.
- **`close`** closes every L2 adapter, even when another fails to close. If any
  adapter fails, the L1 managers are left open, since that adapter may still
  access L1 buffers.
- **`report_status`** returns per-L1 status and aggregate health.
- **`memcheck`** checks memory consistency in every L1 manager and returns
  `True` when it is consistent.

### Events published

| Event | Published by | Metadata |
|---|---|---|
| `SM_WRITE_RESERVED` | `reserve_write` | `succeeded_keys`, `failed_keys` |
| `L1_ALLOCATION_FAILED` | `reserve_write`, for keys L1 had no memory for | `during="l1_store"`, `keys` |
| `SM_WRITE_FINISHED` | `finish_write` | `succeeded_keys`, `failed_keys` |
| `SM_READ_FAILED` | `unsafe_read`, for keys left out | `reason` (`not_found` or `write_locked`), `keys` |
| `SM_READ_FINISHED` | `finish_read` | `succeeded_keys`, `failed_keys` |
| `SM_CAPACITY_CHANGED` | `publish_capacity` and capacity changes | `snapshot` |

### Contracts across calls

- **A reservation is completed with what made it.** `finish_write` or
  `abort_write` takes the keys, the `l1_owners` dict and the `writer_tag` of
  the `reserve_write` call that reserved them. The storage manager keeps no
  per-key write state, so a key whose owner is missing raises `ValueError`.
- **Read locks are released with their owners.** A `LOCK` prefetch leaves each
  hit key with its row's `num_kv_readers` read locks, in the L1 manager that
  `PrefetchResult.l1_owners` names. Each reader passes that map to
  `unsafe_read` and releases the keys `unsafe_read` returned with
  `finish_read`, with the same map. A key another L1 manager gains a copy of in
  the meantime is still released in the manager that holds the lock.
- **A prefetch handle is settled exactly once.** After a handle is submitted,
  the caller either queries its result (and then owns the read locks of the
  hit keys) or abandons it (and then owns nothing). Each result is returned
  once.
- **Owner ids are process-local.** An `L1ManagerId` is only meaningful to the
  storage manager that returned it. The ids never change during its lifetime.

## Examples

Write, then admit or abort:

```python
objs, owners = sm.reserve_write(keys, layout_desc)
written = list(objs)              # the keys that were reserved
try:
    for key in written:
        copy_into(objs[key], key)  # fill each reserved buffer
except Exception:
    # Once every write into the buffers has finished:
    sm.abort_write(written, owners)
    raise
sm.finish_write(written, owners)
```

Prefetch, then read and release:

```python
rows = [GroupedObjectKeys(keys=chunk_keys, object_group_id=0, layout_desc=layout_desc)]
handle = sm.submit_prefetch_task(PrefetchTaskSpec(key_groups=rows))

result = sm.query_prefetch_status(handle)   # None while in progress
...
hit_keys = [
    row.keys[i]
    for row, hits in zip(rows, result.hit_cells)
    for i in hits.get_indices_list()
]
good_keys, good_objs = sm.unsafe_read(hit_keys, l1_owners=result.l1_owners)
for obj in good_objs:
    copy_out(obj)
sm.finish_read(good_keys, l1_owners=result.l1_owners)
```

Wait for a prefetch with a timeout instead of polling:

```python
finished = threading.Event()
handle = sm.submit_prefetch_task(
    PrefetchTaskSpec(
        key_groups=rows,
        on_prefetch_finished=lambda hits, l1_owners: finished.set(),
    )
)
if finished.wait(timeout):
    result = sm.query_prefetch_status(handle)
else:
    sm.abandon_prefetch_task(handle)
```

Delete from every local DRAM L1 and from no L2 adapter:

```python
sm.delete_keys(
    keys,
    l1_memory_tags=frozenset({MemoryTags(MemorySegment.DRAM, MemoryResidency.LOCAL)}),
    l2_memory_tags=None,
)
```

## `L1ManagerInterface`

```python
@frozen_interface
@runtime_checkable
class L1ManagerInterface(Protocol):
    @property
    def l1_manager_id(self) -> L1ManagerId: ...
    @property
    def config(self) -> 'L1ManagerConfig': ...
    @property
    @deprecated_interface('get_memory_tags()')
    def backend_type(self) -> L1BackendType: ...
    def register_listener(self, listener: L1ManagerListener) -> None: ...
    def unregister_listener(self, listener: L1ManagerListener) -> None: ...
    def reserve_read(self, keys: list[ObjectKey], read_locks: int = 1) -> dict[ObjectKey, L1OperationResult]: ...
    def unsafe_read(self, keys: list[ObjectKey]) -> dict[ObjectKey, L1OperationResult]: ...
    def finish_read(self, keys: list[ObjectKey], read_locks: int = 1) -> dict[ObjectKey, L1Error]: ...
    def reserve_write(self, keys: list[ObjectKey], is_temporary: list[bool], layout_desc: MemoryLayoutDesc, tag: str = '', *, allow_resident: bool = False) -> dict[ObjectKey, L1OperationResult]: ...
    def finish_write(self, keys: list[ObjectKey], tag: str = '') -> dict[ObjectKey, L1Error]: ...
    def finish_write_and_reserve_read(self, keys: list[ObjectKey], read_locks: int = 1, tag: str = '') -> dict[ObjectKey, L1OperationResult]: ...
    def finish_write_and_delete(self, keys: list[ObjectKey], tag: str = '') -> dict[ObjectKey, L1Error]: ...
    def delete(self, keys: list[ObjectKey], force: bool = False) -> dict[ObjectKey, L1Error]: ...
    def touch_keys(self, keys: list[ObjectKey]) -> None: ...
    def clear(self, force: bool = False) -> None: ...
    def is_key_evictable(self, key: ObjectKey) -> bool: ...
    def get_memory_usage(self) -> tuple[int, int]: ...
    def get_staging_memory_usage(self) -> int: ...
    def track_prefetch_locked(self, keys: list[ObjectKey]) -> None: ...
    def get_prefetch_locked_bytes(self) -> int: ...
    def get_capacity_bytes(self) -> int: ...
    def get_l1_memory_desc(self) -> L1MemoryDesc | None: ...
    def get_memory_tags(self) -> MemoryTags: ...
    def report_status(self) -> dict: ...
    def memcheck(self) -> bool: ...
    def close(self) -> None: ...
```

The surface of one L1 memory, as the storage manager and the storage
controllers call it. Calls take a batch of keys and answer per key with an
`L1Error` or an `L1OperationResult`. An implementation that cannot honor a call
answers with those codes instead of raising.

| Purpose | Member | Contract |
|---|---|---|
| identity | `l1_manager_id` | process-local id, also the owner id stamped on the memory objects this L1 hands out |
| | `config` | the configuration this L1 was built from |
| | `get_memory_tags()` | the memory tags of this L1's primary pool |
| listeners | `register_listener`, `unregister_listener` | add or remove an `L1ManagerListener`. Unregister before the listener's resources are closed. |
| read | `reserve_read(keys, read_locks)` | take `read_locks` read locks on each resident key |
| | `unsafe_read(keys)` | return already read-locked objects without new locks: `(SUCCESS, obj)`, `(KEY_NOT_EXIST, None)` when the key has no resident object, `(KEY_NOT_READABLE, None)` when it is resident but not read-locked or no longer readable |
| | `finish_read(keys, read_locks)` | release `read_locks` read locks on each key |
| write | `reserve_write(keys, is_temporary, layout_desc, tag, allow_resident=...)` | reserve a write buffer per key for the writer `tag`. With `allow_resident=True`, also for keys that are already resident. A reserved object is staged: reads do not see it until its writer finishes. Different tags may reserve the same key at once. Raises `ValueError` when `keys` and `is_temporary` differ in length. |
| | `finish_write(keys, tag)` | commit `tag`'s written buffers so readers see them |
| | `finish_write_and_reserve_read(keys, read_locks, tag)` | commit `tag`'s buffers and read-lock the resident objects in one step |
| | `finish_write_and_delete(keys, tag)` | discard `tag`'s write reservations without committing them |
| delete and eviction | `delete(keys, force)` | delete resident objects. `force=True` also deletes read-locked keys and keys with a live write reservation. |
| | `touch_keys(keys)` | record an access for eviction, taking no lock |
| | `clear(force)` | drop every object this L1 may drop |
| | `is_key_evictable(key)` | whether eviction may delete the key now |
| memory | `get_memory_usage()` | `(used_bytes, total_bytes)` |
| | `get_staging_memory_usage()` | bytes held by uncommitted write reservations |
| | `track_prefetch_locked(keys)`, `get_prefetch_locked_bytes()` | track resident, read-locked objects a prefetch holds, and report the bytes of those still read-locked |
| | `get_capacity_bytes()` | the currently usable capacity in bytes |
| | `get_l1_memory_desc()` | the registerable buffer of this L1, or `None` |
| lifecycle | `report_status()`, `memcheck()`, `close()` | status dict, bookkeeping check, release every resource |

## `L1MemoryManagerProtocol`

```python
@frozen_interface
@runtime_checkable
class L1MemoryManagerProtocol(Protocol):
    def allocate(self, layout_desc: MemoryLayoutDesc, count: int) -> tuple[L1Error, list[MemoryObj]]: ...
    def free(self, mem_objs: list[MemoryObj]) -> L1Error: ...
    def get_memory_usage(self) -> tuple[int, int]: ...
    def get_l1_memory_desc(self) -> Optional[L1MemoryDesc]: ...
    def close(self) -> None: ...
    def memcheck(self) -> bool: ...
```

The allocator behind an L1 manager. `allocate` returns `count` memory objects
for a layout, `free` returns them, `get_memory_usage` reports
`(used_bytes, total_bytes)`, `get_l1_memory_desc` describes the registerable
buffer (`None` for a tier without one), `close` releases every resource and
`memcheck` verifies the allocator's bookkeeping.

## `L1ManagerListener`

```python
@frozen_interface
class L1ManagerListener(EventListener):
    @abstractmethod
    def on_l1_keys_reserved_read(self, keys: list[ObjectKey]): ...
    @abstractmethod
    def on_l1_keys_read_finished(self, keys: list[ObjectKey]): ...
    @abstractmethod
    def on_l1_keys_reserved_write(self, keys: list[ObjectKey]): ...
    @abstractmethod
    def on_l1_keys_write_finished(self, keys: list[ObjectKey]): ...
    @abstractmethod
    def on_l1_keys_finish_write_and_reserve_read(self, keys: list[ObjectKey]): ...
    @abstractmethod
    def on_l1_keys_deleted_by_manager(self, keys: list[ObjectKey]): ...
    @abstractmethod
    def on_l1_keys_accessed(self, keys: list[ObjectKey]): ...
```

Receives the keys of each successful L1 operation: read reserved, read
finished, write reserved, write finished, write finished and read reserved in
one step (a prefetch admitting loaded objects), deleted, and accessed.

## `L2AdapterInterface`

```python
@frozen_interface
class L2AdapterInterface(ABC):
    def __init__(self, max_capacity_bytes: int = 0) -> None: ...

    # event fds
    @abstractmethod
    def get_store_event_fd(self) -> int: ...
    @abstractmethod
    def get_lookup_and_lock_event_fd(self) -> int: ...
    @abstractmethod
    def get_load_event_fd(self) -> int: ...

    # store
    @abstractmethod
    def submit_store_task(self, keys: list[ObjectKey], objects: list[MemoryObj]) -> L2TaskId: ...
    @abstractmethod
    def pop_completed_store_tasks(self) -> dict[L2TaskId, L2StoreResult]: ...

    # lookup and lock
    def submit_lookup_and_lock_2d_task(self, key_groups: list[GroupedObjectKeys], skip: list[Bitmap] | None = None, *, allow_early_prefix_miss: bool = False) -> L2TaskId: ...
    def query_lookup_and_lock_2d_result(self, task_id: L2TaskId, key_groups: list[GroupedObjectKeys] | None = None) -> list[Bitmap] | None: ...
    @abstractmethod
    @deprecated_interface('submit_lookup_and_lock_2d_task')
    def submit_lookup_and_lock_task(self, keys: list[ObjectKey], group_layout_descs: dict[int, MemoryLayoutDesc]) -> L2TaskId: ...
    @abstractmethod
    @deprecated_interface('query_lookup_and_lock_2d_result')
    def query_lookup_and_lock_result(self, task_id: L2TaskId) -> Bitmap | None: ...
    @abstractmethod
    def submit_unlock(self, keys: list[ObjectKey]) -> None: ...

    # load
    @abstractmethod
    def submit_load_task(self, keys: list[ObjectKey], objects: list[MemoryObj]) -> L2TaskId: ...
    @abstractmethod
    def query_load_result(self, task_id: L2TaskId) -> Bitmap | None: ...

    # delete, touch, listing
    def delete(self, keys: list[ObjectKey]) -> None: ...
    def submit_touch(self, keys: list[ObjectKey]) -> None: ...
    def list_l2_keys(self, model_name: str | None = None, page_size: int = 500, cursor: str | None = None) -> KeyListPage: ...

    # identity, usage, listeners, lifecycle
    @abstractmethod
    def get_memory_tags(self) -> MemoryTags: ...
    def set_backend_identity(self, name: str, shared: bool = False) -> None: ...
    def get_usage(self) -> AdapterUsage: ...
    @property
    def supports_early_prefix_miss(self) -> bool: ...
    @property
    def supports_global_eviction(self) -> bool: ...
    def register_listener(self, listener: L2AdapterListener) -> None: ...
    def report_status(self) -> dict: ...
    @abstractmethod
    def close(self) -> None: ...
```

The non-blocking surface of one L2 backend. Every task follows the same
pattern: submit it and get an `L2TaskId`, wait for the task's event fd to be
signaled, then query or pop the result. The caller provides and owns the memory
objects of store and load tasks: the adapter reads from or writes into them
and does not manage their lifetime. An adapter is called from the store and
prefetch controller threads concurrently, so it must be thread-safe.

**Event fds.** `get_store_event_fd`, `get_lookup_and_lock_event_fd` and
`get_load_event_fd` return the fds signaled when tasks of that kind complete.
The three must be distinct, and distinct from every other adapter's. `close()`
closes them.

**Store.** `submit_store_task(keys, objects)` stores one object per key (the
lists have equal length). `pop_completed_store_tasks()` returns every completed
store task once, as task id to `L2StoreResult` (success flag and bytes
transferred). Store errors are reported per task, not per key.

**Lookup and lock.** `submit_lookup_and_lock_2d_task(key_groups, skip)` looks
up and locks the objects of a request, given as its rows. `skip`, one bitmap
per row, marks cells the caller does not need, as a hint.
When `supports_early_prefix_miss` is true, `allow_early_prefix_miss=True`
permits an all-zero bitmap on a first-key miss in a single prefix row. The
default is false, and adapters may ignore the hint.
`query_lookup_and_lock_2d_result(task_id, key_groups)` returns one bitmap per
submitted row once, then `None`. It returns `None` while the task is in
progress. A set bit means the adapter holds a lock on that cell, including a
skipped cell. The caller must release every set bit it does not load with
`submit_unlock`. `key_groups` must be the rows the task was submitted with, or
the call raises `ValueError`. The deprecated flat pair
`submit_lookup_and_lock_task` / `query_lookup_and_lock_result` does the same
on one flat key list. It stays abstract, and the default 2D pair is built on
it.

**Unlock.** `submit_unlock(keys)` releases the locks lookup took. It returns
no task id and the caller never retries, so the adapter must make it succeed
eventually.

**Load.** `submit_load_task(keys, objects)` loads each key into its caller
provided object, which must stay valid until the task completes.
`query_load_result(task_id)` returns, once, a bitmap with one bit per key (1
loaded, 0 failed), and `None` while the task is in progress. A load may fail
even for a locked key, so the caller checks the bitmap.

**Delete, touch, listing.** `delete(keys)` submits a best-effort delete and
returns at once. Completed deletions are reported through
`L2AdapterListener.on_l2_keys_deleted`. The default does nothing.
`submit_touch(keys)` marks keys accessed for eviction without moving bytes.
`list_l2_keys(model_name, page_size, cursor)` returns one page of resident
keys, optionally for one model. It raises `NotImplementedError` when the
adapter cannot list and `ValueError` for a non-positive `page_size` or a
malformed `cursor`.

**Identity and usage.** `get_memory_tags()` returns the tags of the medium the
adapter stores bytes in (`REMOTE` when the bytes live off this host or in a
domain shared with other hosts). `set_backend_identity(name, shared)` sets the
type name and shared flag that tag the adapter's cache events, and raises
`ValueError` for an empty `name`. `max_capacity_bytes` passed to `__init__`
caps aggregate usage: `0` means the adapter does not support aggregate
eviction, so `supports_global_eviction` is `False` and
`get_usage().usage_fraction` is `-1.0`. Per-`cache_salt` eviction works either
way. `get_usage()` returns a fresh `AdapterUsage` snapshot.

**Listeners and lifecycle.** `register_listener` adds an `L2AdapterListener`.
`report_status()` returns a dict that includes at least `is_healthy: bool`.
After `close()` the adapter must not be used.

## `L2AdapterListener`

```python
@frozen_interface
class L2AdapterListener(EventListener):
    @abstractmethod
    def on_l2_keys_stored(self, keys: list[ObjectKey], sizes: list[int]): ...
    @abstractmethod
    def on_l2_keys_accessed(self, keys: list[ObjectKey]): ...
    @abstractmethod
    def on_l2_keys_deleted(self, keys: list[ObjectKey]): ...
```

Receives the keys an L2 adapter stored (with the byte size of each), found on
lookup, and deleted.

## Storage controllers

### `StorageControllerInterface`

```python
@frozen_interface
class StorageControllerInterface(ABC):
    @abstractmethod
    def start(self) -> None: ...
    @abstractmethod
    def stop(self) -> None: ...
    @abstractmethod
    def report_status(self) -> dict: ...
```

`start` starts the controller's threads, `stop` stops them, and
`report_status` returns a dict that includes at least `is_healthy: bool`.

### `StoreController`

```python
@frozen_interface
class StoreController(StorageControllerInterface):
    def __init__(
        self,
        l1_manager: L1ManagerInterface,
        l2_adapters: list[L2AdapterInterface],
        adapter_descriptors: list[L2AdapterDescriptor],
        policy: StorePolicy,
        eviction_config: EvictionConfig | None = None,
    ) -> None: ...
    def start(self) -> None: ...
    def stop(self) -> None: ...
    def report_status(self) -> dict: ...
    def add_adapter(self, adapter_id: int, adapter: L2AdapterInterface, descriptor: L2AdapterDescriptor) -> None: ...
    def request_remove_adapter(self, adapter_id: int) -> threading.Event: ...
```

Stores the objects of one L1 manager to the L2 adapters after their write is
finished. For newly written keys it asks `policy.select_store_targets`,
read-locks the objects, and submits store tasks. When a task completes it
releases the read locks and deletes the keys `policy.select_l1_deletions`
returns. `adapter_descriptors` is parallel to `l2_adapters`. With an
`eviction_config` (other than the `noop` policy), in-flight stores may lock at
most `trigger_watermark * (1 - eviction_ratio)` of L1 before the next group
goes out. Groups go out whole, so the limit can be exceeded by one group. Other
keys wait unlocked.

- `stop` releases every in-flight read lock, so no L1 object stays locked.
- `add_adapter` attaches an adapter (blocking, `descriptor.index` equals
  `adapter_id`). Raises `RuntimeError` when the controller loop does not apply
  it in time.
- `request_remove_adapter` stops routing new stores to the adapter at once and
  returns an event that is set when its in-flight tasks have finished.

### `PrefetchController`

```python
@frozen_interface
class PrefetchController(StorageControllerInterface):
    def __init__(
        self,
        l1_managers: list[L1ManagerInterface],
        l1_manager_descriptors: list[L1ManagerDescriptor],
        l2_adapters: list[L2AdapterInterface],
        adapter_descriptors: list[L2AdapterDescriptor],
        policy: PrefetchPolicy,
        inflight_watermark: float = 0.5,
    ) -> None: ...
    def submit_prefetch_request(self, spec: PrefetchTaskSpec) -> PrefetchRequestId: ...
    def query_prefetch_result(self, request_id: PrefetchRequestId) -> PrefetchResult | None: ...
    def abandon_prefetch_request(self, request_id: PrefetchRequestId) -> dict[ObjectKey, L1ManagerId]: ...
    def start(self) -> None: ...
    def stop(self) -> None: ...
    def report_status(self) -> dict: ...
    def add_adapter(self, adapter_id: int, adapter: L2AdapterInterface, descriptor: L2AdapterDescriptor) -> None: ...
    def request_remove_adapter(self, adapter_id: int) -> threading.Event: ...
```

Serves prefetch requests across L1 and L2. For each request it read-locks the
keys resident in the allowed L1 managers, looks up and locks the rest in the
allowed L2 adapters, asks `policy.plan_load` which cells each tier serves,
releases every lock outside the plan, stages L1 buffers and loads from L2,
admits the loaded objects read-locked, and publishes one bitmap per row.
`inflight_watermark`, in `(0, 1]`, is the fraction of an L1 manager's capacity
prefetch may hold before new requests wait.

- `submit_prefetch_request` is thread-safe and returns a request id. When the
  spec allows no L2 adapter, or no adapter is attached, the request is served
  from L1 on the calling thread: its result is queryable and its callbacks have
  run when the call returns. Otherwise the callbacks run on the controller's
  thread.
- `query_prefetch_result` is thread-safe and returns the result once, then
  `None`. It returns `None` while the request is in progress.
- `abandon_prefetch_request` is thread-safe. A finished request loses its
  result, a request in progress releases every lock it holds when it finishes
  and publishes no result, and a request already retrieved is unchanged. It
  returns the read locks the caller now holds and must release, as key to L1
  manager id, and no callback of the request runs after it returns.
- `stop` releases the locks of every in-flight request before it returns.
- `add_adapter` attaches an adapter (blocking). Raises `ValueError` when no L1
  manager has the memory tags the adapter wants, and `RuntimeError` when the
  loop does not apply it in time.
- `request_remove_adapter` stops routing new lookups to the adapter at once and
  returns an event that is set when in-flight requests have finished with it.

### `L1EvictionController`

```python
@frozen_interface
class L1EvictionController(EvictionController):
    def __init__(self, l1_manager: L1ManagerInterface, eviction_config: EvictionConfig): ...
    def report_status(self) -> dict: ...
```

Evicts from one L1 manager. It keeps its eviction policy up to date from the L1
manager's notifications and periodically evicts when L1 usage crosses the
configured watermark. Its base class `EvictionController` is not frozen, so
only the two members above are.

### `L2EvictionController`

```python
@frozen_interface
class L2EvictionController(StorageControllerInterface):
    def __init__(self, l2_adapter_states: list[L2AdapterEvictionState], quota_manager: QuotaManager | None = None): ...
    def start(self) -> None: ...
    def stop(self) -> None: ...
    def add_adapter_state(self, state: L2AdapterEvictionState) -> None: ...
    def remove_adapter_state(self, adapter_id: int) -> None: ...
    def report_status(self) -> dict: ...
```

Evicts from every L2 adapter with one background thread, each adapter with its
own eviction policy. For a policy with `support_isolation`, it evicts each
`cache_salt` that is over the limit `quota_manager` gives it. Otherwise it
evicts when the adapter's `usage_fraction` crosses the configured watermark.
`add_adapter_state` registers an adapter at runtime. `remove_adapter_state`
drops one and blocks until any eviction pass in progress finishes, so the
adapter is idle when it returns. It does nothing for an adapter without
eviction state.

## Policy interfaces

### `WritePolicy`

```python
@frozen_interface
class WritePolicy(ABC):
    @abstractmethod
    def select_write_targets(self, keys: list[ObjectKey], l1_managers: list[L1ManagerInterface]) -> dict[L1ManagerId, list[ObjectKey]]: ...
```

Chooses the L1 manager each key of a `reserve_write` is reserved in.
`l1_managers` are the candidates, in placement order (only the allowed ones
when `reserve_write` restricts them). The policy may read their memory tags,
usage or configuration. It returns `l1_manager_id` to keys, with every key
exactly once. Any other answer makes `reserve_write` raise `ValueError`.

### `StorePolicy`

```python
@frozen_interface
class StorePolicy(ABC):
    def __init__(self, l1_managers: list[L1ManagerInterface]) -> None: ...
    @abstractmethod
    def select_store_targets(self, keys: list[ObjectKey], adapters: list[L2AdapterDescriptor]) -> dict[int, list[ObjectKey]]: ...
    @abstractmethod
    def select_l1_deletions(self, keys: list[ObjectKey], adapter: L2AdapterDescriptor) -> list[ObjectKey]: ...
```

Decides what the store controller writes to L2. `l1_managers` is every L1
manager of the storage manager, in placement order, and the policy may read
their tags, usage or configuration. `select_store_targets` maps adapter index
to the keys to store there, and a key in no list is not stored.
`select_l1_deletions` returns the keys to delete from L1 after `adapter`
stored them, and an empty list keeps them all.

### `PrefetchPolicy`

```python
@frozen_interface
class PrefetchPolicy(ABC):
    @abstractmethod
    def plan_load(
        self,
        key_groups: list[GroupedObjectKeys],
        l1_locked_keys: MapState,
        l2_locked_keys: MapState,
        l1_manager_descs: dict[int, L1ManagerDescriptor],
        l2_adapter_descs: dict[int, L2AdapterDescriptor],
        fetching_policy: FetchingPolicy,
    ) -> PrefetchPlan: ...
    def plan_l1_retention(self, keys: list[ObjectKey], l1_manager_desc: L1ManagerDescriptor, l2_adapter_desc: L2AdapterDescriptor) -> list[bool]: ...
```

Plans a prefetch with every tier's lookup result at once. Both methods are pure
and do not raise.

- `plan_load` receives the request's rows, the per-row bitmaps of keys
  read-locked in each L1 manager and locked in each L2 adapter, the
  descriptors of those managers and adapters, and the fetching policy. It
  returns which cells are served from which L1 manager and loaded from which L2
  adapter. No cell is planned from more than one tier, manager or adapter. On
  invalid input it returns an empty plan.
- `plan_l1_retention` returns one flag per key loaded from `l2_adapter_desc`
  into `l1_manager_desc`, in load order. `True` keeps the key resident in L1.
  `False` makes it temporary: it is deleted once its last read lock is
  released.

### `EvictionPolicy`

```python
@frozen_interface
class EvictionPolicy:
    @property
    def support_isolation(self) -> bool: ...
    @property
    def persistence_type(self) -> PersistenceType: ...
    @property
    def name(self) -> str: ...
    def capture(self) -> Mapping[str, object]: ...
    def restore(self, state: Mapping[str, object]) -> None: ...
    @abstractmethod
    def register_eviction_destination(self, destination: EvictionDestination): ...
    @abstractmethod
    def on_keys_created(self, keys: list[ObjectKey]): ...
    def on_keys_reserved(self, keys: list[ObjectKey]) -> None: ...
    @abstractmethod
    def on_keys_touched(self, keys: list[ObjectKey]): ...
    @abstractmethod
    def on_keys_removed(self, keys: list[ObjectKey]): ...
    @abstractmethod
    def get_eviction_actions(self, expected_ratio: float, key_eligible_filter: Callable[[ObjectKey], bool] | None = None, cache_salt: str | None = None) -> list[EvictionAction]: ...
```

Tracks keys and chooses which to evict, for one L1 manager or one L2 adapter.

- The `on_keys_*` methods report keys created, reserved for creation, accessed
  and removed. `on_keys_reserved` does nothing by default.
- `get_eviction_actions(expected_ratio, key_eligible_filter, cache_salt)`
  returns eviction actions, each with keys and one destination.
  `expected_ratio` in `[0.0, 1.0]` is a hint of the fraction of tracked keys to
  evict. Keys for which `key_eligible_filter` returns `False` are skipped. With
  `cache_salt`, only keys of that salt are considered, for a policy whose
  `support_isolation` is `True`. An action may run later or fail, so the
  policy learns of actual deletions only through `on_keys_removed`.
- `register_eviction_destination` adds a destination the policy may use.
- `support_isolation` (default `False`) says whether the policy evicts per
  `cache_salt`.
- `name`, `persistence_type`, `capture` and `restore` carry the policy's state
  in a durable checkpoint, under a section named after the policy. By default
  the captured state is empty and `restore` does nothing.

## `QuotaManager`

```python
@frozen_interface
class QuotaManager(DurableComponent):
    def __init__(self, section_name: str = 'quotas') -> None: ...
    def set_quota(self, cache_salt: str, limit_bytes: int) -> None: ...
    def delete_quota(self, cache_salt: str) -> bool: ...
    def get_limit_bytes(self, cache_salt: str) -> int: ...
    def set_default_limit_bytes(self, limit_bytes: int | None) -> None: ...
    def get_default_limit_bytes(self) -> int | None: ...
    def effective_limit_bytes(self, cache_salt: str) -> int | None: ...
    def has_quota(self, cache_salt: str) -> bool: ...
    def list_quotas(self) -> list[QuotaEntry]: ...
    @property
    def persistence_type(self) -> PersistenceType: ...
    @property
    def name(self) -> str: ...
    def capture(self) -> Mapping[str, object]: ...
    def restore(self, state: Mapping[str, object]) -> None: ...
```

A thread-safe registry of byte limits per `cache_salt`. A change takes effect
on the next eviction cycle.

- `set_quota` creates or updates a limit and raises `ValueError` for a
  negative one. A zero limit evicts like no entry, but stays listed.
- `delete_quota` returns whether an entry was removed.
- `get_limit_bytes` returns the registered limit, or `0` for an unregistered
  salt.
- `set_default_limit_bytes` sets the limit of unregistered salts: `None`
  exempts them from eviction (the initial state), `0` makes all their bytes
  evictable, a positive value gives each that budget. Raises `ValueError` for a
  negative value. `get_default_limit_bytes` returns it.
- `effective_limit_bytes` returns the registered limit, or the default for an
  unregistered salt (`None` while no default is set).
- `has_quota` tells an explicit registration from the default.
  `list_quotas` returns a detached snapshot.
- `capture` returns `{"limits": {cache_salt: limit_bytes},
  "default_limit_bytes": int | None}` under one lock, and `restore` replaces
  the limits with such a value under one lock. `section_name` names the
  registry's section in a durable document.

## Deprecated members

These members and classes are frozen as they are and no longer maintained.
Calling a deprecated function or method emits a `DeprecationWarning` once.

| Member | Replacement |
|---|---|
| `L1ManagerInterface.backend_type` | `L1ManagerInterface.get_memory_tags()` |
| `L2AdapterInterface.submit_lookup_and_lock_task` | `L2AdapterInterface.submit_lookup_and_lock_2d_task` |
| `L2AdapterInterface.query_lookup_and_lock_result` | `L2AdapterInterface.query_lookup_and_lock_2d_result` |
| `StorageManager.get_l1_devdax_arena_statuses` | none |
| `StorageManager.add_l1_devdax_device` | none |
| `StorageManager.remove_l1_devdax_device` | none |
| `StorageManager.get_l2_adapter_reconfigure_status` | none |
| `StorageManager.reconfigurable_l2_backends` | none |
| `StorageManager.reconfigure_l2_adapter` | none |
| `L1ReconfigureError` | none |
| `L2ReconfigureError` | none |

Their signatures:

### `StorageManager` (deprecated members)

```python
    def get_l1_devdax_arena_statuses(self) -> list[DevDaxArenaStatus]: ...
    def add_l1_devdax_device(self, device_path: str, size_in_bytes: int, offset_in_bytes: int = 0) -> DevDaxArenaStatus: ...
    def remove_l1_devdax_device(self, device_path: str, mode: DevDaxRemoveMode = DevDaxRemoveMode.DRAIN, offset_in_bytes: int = 0) -> DevDaxArenaStatus: ...
    def get_l2_adapter_reconfigure_status(self) -> dict: ...
    def reconfigurable_l2_backends(self) -> set[str]: ...
    def reconfigure_l2_adapter(self, adapter_index: int, operation: str, payload: dict[str, object]) -> dict: ...
```

The Device-DAX members act on the one Device-DAX L1 and raise
`L1ReconfigureError` when there is not exactly one. The L2 members list,
describe and reconfigure the L2 adapters that support runtime reconfiguration.

### `L1ReconfigureError`

```python
@deprecated_interface()
class L1ReconfigureError(RuntimeError):
    def __init__(self, status_code: int, message: str) -> None: ...
```

### `L2ReconfigureError`

```python
@deprecated_interface()
class L2ReconfigureError(RuntimeError):
    def __init__(self, status_code: int, message: str, *, payload: Optional[dict[str, object]] = None) -> None: ...
```

Both carry a status code and an error payload (`{"error": message}` unless
`payload` is given).
