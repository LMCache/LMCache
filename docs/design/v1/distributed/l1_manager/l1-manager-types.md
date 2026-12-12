# L1 manager types

`lmcache/v1/distributed/l1_manager/` holds one object-lifecycle state machine
(`BaseL1Manager`, package-private) and one subclass per memory medium. Every
subclass implements `L1ManagerInterface`
([../l1_manager_interface.md](../l1_manager_interface.md)); the write path
they share is in [staging-and-write-tags.md](staging-and-write-tags.md).

| File | Class | Medium | `backend_type` | Memory tags |
|---|---|---|---|---|
| `base.py` | `BaseL1Manager` | (abstract) | abstract | abstract |
| `dram.py` | `DramL1Manager` | pinned host DRAM (`L1MemoryManager`) | `DRAM` | `(DRAM, LOCAL)` |
| `devdax.py` | `DevDaxL1Manager` | Device-DAX arenas (`DevDaxL1MemoryManager`) | `DEVDAX` | `(CXL, LOCAL)`; `(CXL, REMOTE)` when `shared` |
| `gds.py` | `GdsL1Manager` | NVMe slab via GPUDirect Storage (`GDSL1MemoryManager`) | `GDS` | `(GDS, LOCAL)` |
| `shadow.py` | `ShadowL1Manager` | none: borrowed views of a peer's bytes (`ShadowL1MemoryManager`) | the borrowed segment's | the borrowed segment, `SHADOW` |
| `factory.py` | `create_l1_manager`, `create_l1_managers` | picks the subclass from `L1ManagerConfig` | | |

## One medium per manager

A manager has exactly one medium: `backend_type` (an `L1BackendType`:
`DRAM`, `DEVDAX` or `GDS`) names it, `get_capacity_bytes()` is one number,
and every object the manager reports in an `L1ObjectMeta` carries that
`backend_type`. The former hybrid DRAM + Device-DAX tier (a DRAM pool
spilling into a DAX arena inside one manager) is gone: configure a `DRAM` and
a `DEVDAX` manager and let the write policy place keys. A `dax` L2 adapter
on the Device-DAX L1's device range is a configuration error
(`validate_storage_manager_config`), not an overflow hint. `StorageManager`
sums a server's managers by medium in `/status` (`l1_capacity_bytes_by_backend`).
Its `SM_CAPACITY_CHANGED` declaration groups them by medium and the existing
`shared` flag so that private arenas and fleet-owned capacity stay distinct.

## Why a base class plus subclasses

Before this split one `L1Manager` chose its memory manager with an
`if gds / elif devdax / else` chain and then re-derived the medium in
`get_memory_tags`, a per-medium capacity dict, `owns_range`,
`memory_region_count`, the gauge label and a `_require_devdax_memory_manager`
guard, while `L1ManagerInterface` carried the Device-DAX hot-plug calls for
every medium. Each medium now says once what it is:

- `BaseL1Manager.__init__(config, memory_manager)` takes the allocator facade
  (`L1MemoryManagerProtocol`) from the subclass and owns keys, locks, staging,
  listeners, event-bus publishing, `report_status`, `memcheck` and the three
  OTel gauges. `get_capacity_bytes()` returns the boot-configured size
  (`get_configured_capacity_bytes(config)`); `get_l1_memory_desc()` delegates
  to the memory manager. The gauge class state is addressed as
  `BaseL1Manager.<attr>` so one registration per process observes every
  subclass instance.
- Subclasses implement the `backend_type` property and `get_memory_tags()`,
  build their memory manager, and add what only they can do:
  - `DevDaxL1Manager` owns the hot-plug surface (`add_devdax_device`,
    `remove_devdax_device`, `get_devdax_arena_statuses`,
    `get_devdax_arena_status`, `owns_range`, `memory_region_count`),
    overrides `get_capacity_bytes()` with the live sum of ACTIVE arenas and
    `get_l1_memory_desc()` with the primary-arena warning; see
    [../memory_manager/device-dax-l1.md](../memory_manager/device-dax-l1.md).
    With a `shared` object in its config it instead joins a region that a
    memory orchestrator owns and routes every lifecycle method to
    `OrchestratedObjectState`, outside `_lock`; see the Shared Mode section
    there.
  - `GdsL1Manager` initializes the process-wide GDS context for its slab in
    its constructor and closes it in `close()`; its `get_l1_memory_desc()` is
    `None` (slab offsets, no host buffer).

Per manager, `report_status()` reports `"backend"` (the `backend_type` wire
value: `dram`, `devdax`, `gds`) and `memory_configured_bytes`
(`get_capacity_bytes()`); there is no per-backend dict inside one manager.

## Factory

`create_l1_manager(config)` selects GDS when `config.gds_l1_config` is set,
Device-DAX when `memory_config.devdax_path` is set, otherwise DRAM, and
rejects a config that sets both. `create_l1_managers(configs)` builds the
list in placement order, refuses a Device-DAX config whose range an earlier
`DevDaxL1Manager.owns_range` already maps (checked against the live mapping
so device aliases resolve the way the allocator sees them), and closes the
already-created managers on any failure. `StorageManager.__init__` is the
only production caller; tests build single managers with
`create_l1_manager(config)`. A `ShadowL1ManagerConfig` selects a shadow L1
(see below).

## Write placement

```text
StorageManager.reserve_write(keys, layout)
    |
    | write_policy.select_write_targets(keys, [L1ManagerInterface...])
    v
{ l1_manager_id -> [keys] }        one target per key, no retry elsewhere
    |  validated first: ids registered, every key exactly once
    v
L1[id].reserve_write(keys, ...)    per id; OUT_OF_MEMORY stays the key's result
```

`WritePolicy` (`storage_controllers/write_policy.py`) has the same shape as
`StorePolicy`: an ABC plus a registry (`register_write_policy`,
`create_write_policy`), selected by `StorageManagerConfig.write_policy`
(default `"default"`; there is no CLI flag yet). `DefaultWritePolicy` sends
every key to the first L1 in placement order, and unfull-chunk keys
(`is_unfull_chunk`) to the L1 tagged `_unfull_chunks`. The policy sees the live L1
manager instances, so it can place by tags, usage or configuration; its
answer must place every key exactly once, which `reserve_write` checks before
touching any L1. Objects carry their owner id, so completion
(`finish_write(keys, l1_owners)`, owners from `l1_owners_of(objects)`)
never re-runs the policy; see [../storage_manager.md](../storage_manager.md).

## Shadow L1

A shadow L1 indexes bytes a peer owns. A borrowing peer adapter (the GPU-direct
one is #6411) keeps the peer's read lock as the *lease* of each borrowed
object; `ShadowL1Manager` implements the L1 primitives over placeholders, so
the prefetch controller runs its ordinary load pipeline and the ordinary read
path serves the views. It holds no bytes.

```text
reserve_write ──► placeholder ── borrower's load: bind(lease, bytes) ──►
finish_write_and_reserve_read ──► resident, read-locked ──► readers
  ▲ a key already resident adopts the fresh lease; the older one returns │
  └── release: last finish_read, sweep at the next reserve_write, or close ┘
```

- **Configured like any L1**: `--l1-manager '{"type":"SHADOW","tag":"shadow",
  "segment":"dram"}'`, after the L1s that own memory (the first L1 receives
  the engine's writes). No size, no eviction; idle, it costs nothing. A
  borrower wants `(segment, SHADOW)` first, so tag affinity binds it there.
- **`BorrowedMemoryObj`** (`lmcache/v1/memory_management.py`, with the other
  memory objects) is a placeholder until the borrower's load binds it to a
  lease and to the borrower's batch read (`read_many`), so every borrowing
  adapter shares it. The
  bytes are not addressable here (a peer's DRAM) and are read into a device
  region at retrieve time; the object has no tensor.
  `Lease` and `PendingRead`, defined beside it, are the borrower's contract
  types.
- **No capacity check** in `reserve_write`; every placeholder is temporary.
  The shadow calls no listener and publishes no L1 event, so its store and
  eviction controllers are inert, and prefetch admission skips an L1 without
  capacity.
- **Every lookup renews**: `reserve_read` misses, so each request borrows
  afresh; a resident view adopts a fresh lease of the same bytes at admission
  and the other reservation returns with the discarded placeholder.
- **A read must finish within the owner's TTL**: an ended lease makes the view
  `KEY_NOT_READABLE`. Only `LOCK` prefetches borrow. Views whose readers' TTL
  lapsed are swept at the next `reserve_write`.
- **Removal is the adapter's**: its `close` refuses while a lease is live, and
  `delete_l2_adapter` keeps a failed close for a retry as for any adapter. The
  storage manager knows no borrower; the prefetch controller excludes `SHADOW`
  affinity from `NO_LOCK`.
- **Borrowers**: the GPU-direct peer adapter (`p2p_gdr`,
  [../l2_adapters/gdr_peer_l2_adapter.md](../l2_adapters/gdr_peer_l2_adapter.md)).

## Addressing one L1

`StorageManager.get_l1_manager_by_tags(tags)` returns the one manager whose
`get_memory_tags()` equals `tags` (`ValueError` for zero or several). The P2P
controller resolves `(DRAM, LOCAL)` this way and registers that manager's
`get_l1_memory_desc()` with the transfer channel; the `/reconfigure/dax/l1/*`
routes resolve `(CXL, LOCAL)` and narrow it to `DevDaxL1Manager` (`409` when
there is no Device-DAX L1 or more than one; a shared region reports `REMOTE`,
so the routes never reach it). See
[../memory_tags.md](../memory_tags.md).

## Tests

`tests/v1/distributed/l1_manager/test_l1_manager_factory.py` (medium per config,
placement order, GDS + DAX rejected, overlapping DAX ranges rejected with the
earlier managers closed), `test_l1_interface.py` (contract against
`DramL1Manager`; the medium-specific names are absent from the interface),
`test_memory_tags.py` (tags per medium), `test_l1_l2_state_metrics.py`
(gauge labels), `test_multi_l1.py` and `test_write_policy.py` (placement,
registry), `test_devdax_l1_allocator.py` (primary-region warning, single-region
adapter checks, hot-plug through the `/reconfigure/dax/l1/*` routes),
`test_shadow_l1_manager.py` (the shadow L1 rules, with fake leases),
`test_prefetch_controller.py::TestBorrowing` (borrowing through the prefetch
controller with the `borrowing_mock` adapter), `test_runtime_adapters.py`
(borrowers added and removed under a configured shadow) and
`test_multi_l1_serving.py` (the `SHADOW` configuration).

## Orchestrator-owned Device-DAX regions

A Device-DAX manager configured with `shared` joins the orchestrator's region
and reports `(CXL, REMOTE)`. The orchestrator owns the extents and decides
which keys are readable. A manager maps them through `SharedDevDaxRegion`,
tracks write grants by key and writer tag, and holds a lease for each reader.
It publishes completed writes before committing them and acquires visibility
before returning a read view. An RPC outage makes new reads miss and writes
fail. An epoch mismatch disables the manager until restart.

A shared region exposes neither local eviction nor arena hot-plug. After
copies drain, closing the manager retires its client and releases the mapping.
Exported views must be released before the mapping can finish closing.
Prefetch passes each row's expected layout and reader count to `reserve_read`.
The shared L1 checks the peer views before its visibility fence. A mismatch
returns the row's new leases to the orchestrator. Prefetch releases the locks
it already recorded for earlier rows and managers. The MP server
requires LMCache-driven transfers. See the [shared L1 guide](../../../../source/mp/shared_l1.rst).
