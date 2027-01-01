# Memory Tags for L1 Managers and L2 Adapters

> **Scope — read before using these types.**
> `MemorySegment`, `MemoryResidency` and `MemoryTags` exist for exactly five
> purposes:
>
> 1. **L1-L2 affinity**: choosing the L1 manager whose buffers an L2 adapter
>    stores from and loads into.
> 2. **Prefetch target filtering**: restricting a prefetch to part of L1/L2
>    (e.g. P2P serving looks only at local DRAM L1 and local L2).
> 3. **Addressing an L1**: `StorageManager.describe_l1_memory()` reports the
>    tags, buffer and read TTL of every L1 by owner id, so a component that
>    needs a particular L1 (the P2P controller registering the local DRAM
>    buffer with the transfer channel) finds it by what it is, not by
>    position. The storage manager finds its Device-DAX L1 by tags too.
> 4. **Transfer engine selection**: the LMCache-driven transfer picks the
>    engine that moves an L1 object from the tags of the object's L1
>    (`ENGINE_BY_MEMORY_TAGS` in
>    `lmcache/v1/multiprocess/object_group_transfer/engines.py`), for example
>    `(GDS, LOCAL)` is NVMe DMA and `(CXL, SHADOW)` is GPU DMA.
> 5. **Delete targeting**: `StorageManager.delete_keys` deletes from the L1
>    managers and L2 adapters whose tags the caller names.
>
> Do **not** use them for anything else, such as store routing, eviction,
> quotas, metrics labels, capacity reporting, or feature gating, without first
> discussing it with the author (@ApostaC). Any new use must also be added to
> this section.

Source: `lmcache/v1/distributed/api.py` (types),
`lmcache/v1/distributed/storage_controllers/utils.py` (`resolve_l1_affinity`).

## Why

Before memory tags, each `--l2-adapter` JSON carried a hand-written
`affinity_tag` naming an L1, defaulting to `_default`. Users had to know which
L1s an adapter could work with (GDS was rejected by a special case), and a
prefetch could not be restricted to "local" tiers: P2P serving could only turn
L2 off entirely. Memory tags make those properties intrinsic to each L1 manager
and L2 adapter, so the runtime can decide.

## Types

```python
class MemorySegment(str, enum.Enum):
    VRAM = "vram"        # reserved for GDS/GDR L2 adapters; nothing reports it yet
    DRAM = "dram"
    CXL = "cxl"          # Device-DAX
    GDS = "gds"
    STORAGE = "storage"  # any other medium
    ANY = "any"          # every segment, in MemoryTags.matches

class MemoryResidency(str, enum.Enum):
    LOCAL = "local"      # bytes reside on this host
    REMOTE = "remote"    # bytes reside elsewhere, or in a domain shared with other hosts
    SHADOW = "shadow"    # bytes reside elsewhere (a remote host, a local file), leased by this host
    ANY = "any"          # every residency, in MemoryTags.matches

@dataclass(frozen=True)
class MemoryTags:
    ANY_ID: ClassVar[str] = "any"

    segment: MemorySegment
    residency: MemoryResidency
    id: str = ANY_ID     # names one location

    def matches(self, other: MemoryTags) -> bool: ...
```

`id` names the one location the tags belong to, so that a cache policy action
can say which L1 manager or L2 adapter it means (see
[cache_policy/interface.md](cache_policy/interface.md)).

There are two ways to compare tags:

- `==` and hashing are exact over `segment`, `residency` and `id`.
  `MemoryTags` is frozen, so it is hashable and can be put in sets.
- `a.matches(b)` is for selecting by part of the tags. A field matches when
  both sides hold the same value or either side holds `ANY`
  (`MemorySegment.ANY`, `MemoryResidency.ANY`, `MemoryTags.ANY_ID`). The
  wildcard is not inside `==` because `==` could then not be transitive, and
  set and dict lookups would miss or merge tags.

```python
default_l1 = MemoryTags(MemorySegment.DRAM, MemoryResidency.LOCAL, id="_default")
unfull_l1 = MemoryTags(MemorySegment.DRAM, MemoryResidency.LOCAL, id="_unfull_chunks")
local_dram = MemoryTags(MemorySegment.DRAM, MemoryResidency.LOCAL)      # id is ANY_ID
anything_local = MemoryTags(MemorySegment.ANY, MemoryResidency.LOCAL)

default_l1 == local_dram              # False
local_dram.matches(default_l1)        # True
local_dram.matches(unfull_l1)         # True
default_l1.matches(unfull_l1)         # False
anything_local.matches(default_l1)    # True
```

`ANY` is for the tags a caller selects with. The tags an L1 manager or an L2
adapter reports never hold `ANY` in `segment` or `residency`. None of them
reports an `id` yet, so their tags still equal the tags of their kind and the
uses below compare with `==` and set membership. A use that selects by kind
has to change to `matches` when ids are reported.

`LOCAL` and `REMOTE` objects carry an accessible tensor; a `(DRAM, SHADOW)`
object does not. Its bytes stay with the owner, and a reader reads them with
its `read_many` into a device region it registered, so code that handles L1
objects generically must not assume a tensor (`raw_tensor` is `None`). A
`(CXL, SHADOW)` object is a borrow from CXL memory this host maps too: a
`BorrowedMemoryObj` bound to a view of the owner's bytes, so it has a host
pointer.

There is deliberately no free-form `extra_attrs` field. Neither use case reads
one, string matching has no defined semantics (exact? subset?), and an open bag
of strings invites the misuse the scope rule forbids. If a use case needs more,
such as NUMA-aware affinity, add a typed field with a default (e.g.
`numa_node: int | None = None`); that is backward compatible.

## Who declares what

| Declaration | Where | Why there |
|---|---|---|
| L1 tags | `L1ManagerInterface.get_memory_tags()` | L1 managers are built first, so instances exist whenever tags are read. |
| L2 own tags | `L2AdapterInterface.get_memory_tags()` (abstract) | Read after adapters are built; every adapter must declare its locality. |
| L2 wanted L1 tags | `L2AdapterConfigBase.get_wanted_l1_memory_tags()` | Needed **before** the adapter exists (see below). |

`StorageManager` builds things in this order:

```
1. L1 managers                      -> L1 tags available
2. L2 adapters, one at a time:
     wanted tags (config) + L1 tags -> resolve_l1_affinity -> chosen L1
     create_l2_adapter(config, chosen_l1.get_l1_memory_desc())
     SerdeL2AdapterWrapper(..., l1_manager=chosen_l1)   # if serde is set
3. Store / prefetch controllers     -> route with the same resolution
```

The wanted tags cannot be an instance method. Step 2 passes the chosen L1's
memory descriptor to the adapter factory: NIXL, Mooncake over RDMA and
raw_block register that buffer in their constructors, and the serde wrapper
reserves temporary buffers in that L1.

### L1 tags

L1 managers that own payload are `LOCAL`. The segment names the primary pool:

| L1 | Tags |
|---|---|
| `DRAM` | `(DRAM, LOCAL)` |
| `DEVDAX` (pure Device-DAX) | `(CXL, LOCAL)` |
| `GDS` slab | `(GDS, LOCAL)` |
| `SHADOW` (for borrowing L2 adapters) | the borrowed segment, `SHADOW` |

The `p2p_gdr` adapter wants `((DRAM, SHADOW),)`. The `cxl_peer` adapter wants
`((CXL, SHADOW),)`.

### L2 own tags

`REMOTE` means the bytes are off this host or in a domain shared with other
hosts. Adapters on local media honor the generic `"shared": true` JSON key by
reporting `REMOTE`, because a shared filesystem is visible to every peer.

| Adapter | Tags |
|---|---|
| `fs`, `fs_native`, `raw_block` | `(STORAGE, LOCAL)`; `REMOTE` when shared |
| `dax` | `(CXL, LOCAL)`; `REMOTE` when shared |
| `nixl_store`, `nixl_store_dynamic`, `nixl_native` | `POSIX`, `GDS`, `GDS_MT` backends: `(STORAGE, LOCAL)`; `REMOTE` when shared; any other backend: `(STORAGE, REMOTE)`. GDS backends still load through host L1 buffers, so they are plain storage. |
| `mock` | `(STORAGE, LOCAL)` |
| `p2p` | `(DRAM, REMOTE)` |
| `s3`, `resp`, `valkey`, `mooncake_store`, `aerospike`, `bigtable`, `hfbucket`, `hf3fs`, `sagemaker-hyperpod`, `native_plugin` | `(STORAGE, REMOTE)` |
| `plugin` | declared by the user's adapter class |
| `fault_inject`, serde wrapper | forwarded from the inner adapter |

## L1-L2 affinity

`get_wanted_l1_memory_tags()` returns acceptable L1 tags, most preferred first.
The base default is:

```python
((DRAM, LOCAL), (CXL, LOCAL))
```

`resolve_l1_affinity(adapter_config, l1_managers)` takes the first wanted entry
that any L1 matches and returns the first matching L1 in write-placement
order. If nothing matches it raises `ValueError` naming the adapter type, the
wanted tags and the configured L1 tags, and startup or `add_l2_adapter` fails.
The function is pure and its inputs are fixed after startup, so
`StorageManager` and `PrefetchController` each call it and always agree.

| L1 managers (placement order) | Adapter binds to |
|---|---|
| `DRAM` | the DRAM L1 |
| `DRAM`, `DEVDAX`, `GDS` | the DRAM L1 |
| `DEVDAX`, `DRAM` | the DRAM L1 (DRAM is preferred over placement order) |
| `DRAM a`, `DRAM b` | `a` (first in placement order) |
| `DEVDAX` | the DEVDAX L1 (CXL fallback) |
| `GDS` | error: no L1 has the wanted tags |

Consequences:

- An L2 adapter sees completed stores only from its L1. In a DRAM + DEVDAX
  server, objects the write policy places in Device-DAX are not stored to L2.
- With several DRAM L1s, every adapter binds to the first one. Choosing among
  them (e.g. by NUMA node) would need the typed field described above.
- A borrowing adapter overrides `get_wanted_l1_memory_tags()` to its segment
  with `SHADOW` residency, for example `((DRAM, SHADOW),)`, and binds to the
  configured shadow L1 of that segment.
- An adapter that can both copy and borrow, such as `fs_native`, keeps its
  affinity for stores and also returns shadow tags from
  `get_borrowed_l1_memory_tags()`. If such a shadow is configured, `LOCK`
  prefetches load into it, and `NO_LOCK` ones, whose objects are for later, into
  the affinity L1. See `PrefetchController._get_load_l1`.

## Addressing an L1

`StorageManager.describe_l1_memory()` returns one `L1MemoryInfo`
(`memory_tags`, `memory_desc`, `read_ttl_seconds`) per L1, keyed by the owner id that
`reserve_write` and `PrefetchResult.l1_owners` report. Code outside
`lmcache/v1/distributed/` addresses an L1 through it:

- `p2p_controller.py` looks for the one entry tagged `MemoryTags(DRAM, LOCAL)`
  at start and registers its `memory_desc` with the transfer channel (zero
  or several such entries, or a `None` descriptor, fail startup). It checks
  the load timeout against that entry's `read_ttl_seconds` and passes the TTL
  to each peer adapter. Its lookups, unlocks and write commits pass that
  entry's id as the L1 owner of every key.

Inside the package, the storage manager holds the managers:

- The `/reconfigure/dax/l1/*` routes resolve `MemoryTags(CXL, LOCAL)`
  (`StorageManager._devdax_l1()`), narrow it to `DevDaxL1Manager`, and answer
  `409` when there is no Device-DAX L1 or more than one.

## Prefetch target filtering

`PrefetchTaskSpec` carries two filters, one per tier. They are separate because
an L1 and an L2 can share tags (a `dax` L2 and a CXL L1 are both
`(CXL, LOCAL)`).

```python
PrefetchTaskSpec(
    key_groups=...,
    allowed_l1_memory_tags=frozenset({MemoryTags(DRAM, LOCAL)}),  # hit sources
    allowed_l2_memory_tags=frozenset(),                           # no L2 at all
)
```

| Value | Meaning |
|---|---|
| `None` (default) | every L1 manager / L2 adapter is allowed |
| empty `frozenset()` | none is allowed |
| non-empty set | only managers / adapters whose tags are in the set |

- **L1 filter = hit sources only.** Only allowed L1 managers are read-locked,
  so only their resident objects count as L1 hits.
- **L2 filter = lookup and load sources.** Only allowed, non-draining adapters
  are looked up and planned.
- **Loads still land in the affinity L1.** An allowed L2 adapter loads into its
  affinity L1 even when that L1's tags are not allowed. A key already resident
  there cannot be reserved again, so it is reported as a miss.
- **Synchronous fast path.** A spec with an empty L2 filter, or a controller
  with no L2 adapter attached, is served from L1 on the calling thread. A
  non-empty filter that matches no adapter is served from L1 on the loop
  thread.

P2P serving passes `allowed_l1_memory_tags=frozenset({(DRAM, LOCAL)})` and
`allowed_l2_memory_tags=frozenset()`: a peer lookup only locks what this node
already holds in its DRAM L1, the L1 registered with the transfer channel, and
never recurses into this node's L2 adapters (including its own P2P adapters).
With `--p2p-serve-local-l2` it passes
`allowed_l2_memory_tags=frozenset({(STORAGE, LOCAL)})` instead: a key held only in local storage L2 is loaded into L1 and
locked, and the peer's `p2p_query_lookup_results` returns `None` (pending)
until the load finishes; the requester re-polls within its lookup timeout. The
P2P adapters are `(DRAM, REMOTE)`, so the lookup still never recurses. The flag
requires a single L1, because an L2 load lands in the adapter's affinity L1,
which with several L1s may not be the one the transfer channel exposes.

## Delete targeting

`StorageManager.delete_keys` takes one tag set per tier, for the same reason
the prefetch filters are separate:

```python
sm.delete_keys(
    keys,
    l1_memory_tags=frozenset({MemoryTags(DRAM, LOCAL)}),  # delete from DRAM L1s
    l2_memory_tags=None,                                  # leave L2 alone
)
```

| Value | Meaning |
|---|---|
| `None` or empty `frozenset()` | no L1 manager / L2 adapter is selected |
| non-empty set | every manager / adapter whose tags are in the set |

Unlike the prefetch filters, `None` selects nothing here: a delete must name
what it removes, and both arguments are required. Adapters with equal tags
cannot be told apart, so a delete reaches all of them: on a node with S3 and
Valkey, both `(STORAGE, REMOTE)`, a delete aimed at S3 also deletes from
Valkey. This is intended for now. The tag system is planned to grow, for
example with custom extra tags, so that a delete can select one adapter
exactly.
