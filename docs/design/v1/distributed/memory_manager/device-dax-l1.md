# Device-DAX L1 Memory Manager Design

This document describes the Device-DAX-backed L1 tier and its runtime
reconfiguration: adding and removing Device-DAX devices by path while the
process keeps running.

## Goals

- Back L1 with one or more Device-DAX devices. A DRAM pool is a separate
  `DramL1Manager`; the write policy decides which keys land where.
- Add and remove Device-DAX capacity at runtime by device path, without a
  restart.
- Keep the L1 allocate / free / usage / descriptor interface unchanged for
  callers (`BaseL1Manager`).
- Never move or invalidate a live allocation. L1 hands out raw device pointers
  that requests read and write directly, so an arena with live allocations must
  stay mapped.

## Components

`lmcache/v1/distributed/memory_manager/devdax_l1_memory_manager.py` defines
`DevDaxL1MemoryManager`, the L1 tier object. It is thin: it stores its config,
delegates `allocate` / `free` / `get_memory_usage` / `get_l1_memory_desc` to the
pooled allocator, and exposes the runtime-reconfigure surface
(`add_device`, `remove_device`, `get_arena_statuses`). It also owns the
reconfiguration error boundary, keeping HTTP concerns out of the allocator.

`lmcache/v1/distributed/error.py` defines `L1ReconfigureError`, shared by
the memory manager, `BaseL1Manager`, `StorageManager`, and HTTP handlers. Managers
raise it with a status code and message; HTTP handlers use its status code
and `{"error": message}` payload to build the response.

`lmcache/v1/server_common/memory/allocators/devdax_memory_allocator.py` defines
`DevDaxMemoryAllocator`, which owns the arena pool, the `host_mem_lock`, the
per-arena `TensorMemoryAllocator` instances, the mmap lifecycle, and
best-effort CUDA host-memory pinning. `_DevDaxArena` is the per-arena record.
`DevDaxArenaState`, `DevDaxRemoveMode`, and `DevDaxArenaStatus` are the public
reconfigure types.

`lmcache/v1/distributed/l1_manager/devdax.py` (`DevDaxL1Manager`, chosen by
`create_l1_manager` when `memory_config.devdax_path` is set) owns a
`DevDaxL1MemoryManager` and exposes Device-DAX status, add, and remove as
narrow delegation methods.
`lmcache/v1/distributed/storage_manager.py` provides the HTTP-facing delegates
and publishes capacity after add and drain transitions.

The runtime-reconfigure HTTP surface lives in
`lmcache/v1/multiprocess/http_apis/l1_reconfigure_api.py` as backend-first,
tier-scoped routes: `GET /reconfigure/dax/l1/status` and
`POST /reconfigure/dax/l1/{add,remove}`.
Handlers stay thin -- request-shape validation (422 schema / 400 size values)
happens at the HTTP layer, domain status-code decisions (404 lookup miss, 409
state conflict or non-Device-DAX L1) come from the manager via
`L1ReconfigureError`, the HTTP resolver answers 503 before engine or storage
manager initialization, and arena mechanics stay in the allocator. The HTTP
layer fixes `dax` as the backend and `l1` as the tier segment, keeping it
disjoint from the parametric L2 family
(`/reconfigure/{backend}/l2/*`).
Additional L1 backends require corresponding routing and delegation support.
The tier-scoped `/reconfigure/dax/l2/status` endpoint reports L2 status. See
[../l2_adapters/dax.md](../l2_adapters/dax.md) for the L2 counterpart.

## Arena Pool

The pool is an ordered list of Device-DAX arenas. Each arena owns its own file descriptor, `mmap` (`MAP_SHARED`), flat
`torch.uint8` view of the mapped bytes, and a `TensorMemoryAllocator` with an
arena-local address space, plus a best-effort CUDA host-memory pin and a
lifecycle state.

Each arena maps `[offset, offset + size)` of its device (`mmap(..., offset=)`),
with `offset` defaulting to 0. The offset exists so that several LMCache
servers can share one CXL device by mapping disjoint ranges, and so that one
pool can hold several ranges of the same device. The allocator validates that
the offset is a non-negative multiple of `mmap.ALLOCATIONGRANULARITY`, then
`lmcache.v1.distributed.utils.check_dax_range` checks `[offset, offset + size)` against the
device geometry: `st_size` for a regular file, or the sysfs `size` and `align`
attributes of the character device (looked up under `/sys/dev/char` by
`major:minor`). This check is mandatory: `fstat` reports size 0 for a
character device, and the kernel accepts an out-of-range Device-DAX `mmap`
and raises SIGBUS on first access. A node whose size sysfs cannot report is
rejected rather than mapped. Nothing coordinates offsets between servers: the
operator owns the partitioning, as with any shared device.

Allocation order: each `active` arena in pool order.

Single-object allocation pre-checks each arena's free capacity and skips arenas
without room instead of probing them with a failed allocation attempt; a failed
probe logs a warning inside the arena allocator, which would emit one line per
full arena on every allocation once earlier arenas fill up.

Batched allocation fills greedily across active arenas and is all-or-nothing: if
the arenas cannot collectively satisfy the request, the partial allocation is
rolled back and the call fails, matching the single-allocator contract.

Free routing: every Device-DAX allocation carries the `DevDaxMemoryAllocator` as
its parent. The owning arena is located by pointer range
(`base_ptr <= data_ptr < base_ptr + size`), because each arena has an
arena-local address space and a freed object must return to the exact address
manager it came from. Batched frees are grouped by owning arena. `base_ptr` is
captured when the arena is mapped, so routing stays correct even for an arena
whose deferred unmap has already dropped its buffer references. After freeing,
the pool re-attempts the reap of every `draining` arena, so an unmap deferred
by lingering views completes on a later free.

## Primary Arena

The primary arena backs `get_l1_memory_desc()` and the `buffer` property and can
never be removed. It is the initial (configured) arena; `is_primary` is true
only for it. Arenas added at runtime are removable.

## Runtime Reconfigure

The manager and allocator expose the same return values. The manager translates
request-validation and pre-transition state failures into
`L1ReconfigureError` from `lmcache.v1.distributed.error` for the HTTP layer:

- `add_device(device_path, size_in_bytes, offset_in_bytes=0) -> DevDaxArenaStatus`
- `remove_device(device_path, mode=DevDaxRemoveMode.DRAIN, offset_in_bytes=0)
  -> DevDaxArenaStatus`
- `arena_statuses()` on the allocator / `get_arena_statuses()` on the manager,
  returning `list[DevDaxArenaStatus]` in pool order.

Add:

1. Validate the non-empty path, positive size, page-aligned offset, open
   allocator, and that `[offset, offset + size)` does not overlap a range
   already mapped from the same physical device (compared by `st_rdev` /
   inode, so aliases count). Disjoint ranges of one device are allowed.
2. Open the device read-write, check the range against the device size and
   alignment (`check_dax_range`), and map it with `mmap(MAP_SHARED, RW)`.
   Build a `TensorMemoryAllocator` and best-effort pin it.
3. Append the arena as `active` and non-primary. It is immediately available
   to new allocations. Existing allocations are untouched.
4. The `StorageManager` entry point publishes the current whole capacity
   topology.

If any setup step fails (mapping, allocator construction, or pin registration),
the freshly opened fd and mmap are released before the error propagates.

Remove (drain):

1. Reject if no arena is mapped at the path, or the arena is primary.
2. Mark the arena `draining`; it is excluded from new allocations.
3. If it has no live allocations, unmap it immediately (`removed`). Otherwise it
   stays `draining`, and the `free` that releases its last allocation unmaps it
   automatically (auto-reap). If the unmap is blocked by lingering external
   views into the mapping (e.g. freed tensors awaiting garbage collection), the
   arena stays `draining` and later frees retry the reap.
4. After drain begins, the `StorageManager` entry point publishes the
   post-transition capacity topology even if synchronization or cleanup later
   fails; a later remove retries cleanup while the path remains mapped.

State machine: `active -> draining -> removed`. `removed` is a report-only
terminal value; a removed arena has already left the pool, so it is never
observed by an in-pool lookup.

Modes that relocate live objects (migrate, evict) are intentionally not
supported here; see Current Limits.

## How to Reconfigure at Runtime

Configure the initial Device-DAX device when the server starts, either with the
MP server CLI flag `--l1-devdax-path /dev/dax0.0` (the mapped size follows the
L1 size settings) or programmatically. The Device-DAX namespace must already
exist and expose the requested capacity; namespace provisioning remains the
operator's responsibility.

```python
from lmcache.v1.distributed.config import L1ManagerConfig, L1MemoryManagerConfig
from lmcache.v1.distributed.l1_manager import DevDaxL1Manager

l1 = DevDaxL1Manager(
    L1ManagerConfig(
        memory_config=L1MemoryManagerConfig(
            size_in_bytes=32 << 30,
            use_lazy=False,
            shm_name="",
            devdax_path="/dev/dax0.0",
            # Second server on the same device: map the next 32 GiB.
            devdax_offset_in_bytes=32 << 30,
        )
    )
)
```

Reconfiguration is available over HTTP (`/reconfigure/dax/l1/*`).
`StorageManager` is the system entry point that publishes capacity changes;
the `DevDaxL1Manager` methods below are lower-level delegation methods
(they are not part of `L1ManagerInterface`):

```python
# Grow: map an already-provisioned device and add it to the pool. It serves
# new allocations immediately.
status = l1.add_devdax_device("/dev/dax1.0", 32 << 30)

# Inspect per-device usage: used/free bytes, live allocations, state.
for arena in l1.get_devdax_arena_statuses():
    print(arena.device_path, arena.state, arena.used_bytes, arena.free_bytes)

# Shrink: remove a device (currently drain mode only). REMOVED means it was
# empty and is already unmapped; DRAINING means cached entries still live on it.
status = l1.remove_devdax_device("/dev/dax1.0")
```

A `DRAINING` device accepts no new allocations, keeps serving reads for the KV
entries already on it, and unmaps automatically once the last of them is freed
(deleted or evicted). Poll `get_devdax_arena_statuses()` until the path
disappears from the list; `active_allocations` on the draining entry shows how
many allocations still gate the unmap. Calling `remove_devdax_device` again
while the path is still draining is safe and returns the current status; once
the arena has been unmapped the path is no longer known and a repeat raises the
404-mapped lookup error.

`add_device` rejects a range that overlaps one already mapped from the same
physical device, including through aliases, and `remove_device` rejects the
primary arena (the initial device in pure Device-DAX mode). The storage manager
applies the same range test across tiers through `owns_range`, so L1 and DAX
L2 may map disjoint ranges of one device. An arena is
identified by the `(device_path, offset_in_bytes)` pair exactly as supplied when
it was added; status and removal take the same pair, with the offset defaulting
to 0, and a pair that matches nothing is a 404.

The manager translates request conflicts into `L1ReconfigureError` (409, or
404 for an unregistered path). Devices must already be provisioned with the
requested capacity and mapping alignment; L1 verifies both from sysfs before
mapping but does not provision namespaces. The separate L2 ownership check
still rejects adding a device already mapped by a DAX L2 adapter, including its
aliases.

## Thread Safety

`host_mem_lock` (non-reentrant) serializes every pool mutation and every
per-arena allocate, free, add, remove, and reap. Rollback of a failed
batched allocation and arena reaping both run while the lock is held; the
internal helpers assume the lock is held and never re-acquire it.

## mmap and CUDA Host Memory

Each arena maps its device with `mmap(MAP_SHARED, PROT_READ | PROT_WRITE)` and
exposes the bytes as a flat `torch.uint8` tensor via a ctypes array
(`from_buffer`). On unmap every reference into the mmap (the allocator buffer,
the arena buffer, and the ctypes array) is released before `mmap.close()`,
because CPython refuses to close a buffer that still has exported pointers.
`mmap` dups the underlying file descriptor, so unmap releases both the opened fd
and the mmap's dup.

CUDA host-memory registration (pinning) is per-arena and best-effort; a pin
failure is logged and the arena falls back to pageable host copies.

## Transfer-Channel Compatibility

P2P does not support Device-DAX L1 because
`l1_exposes_single_memory_region()` returns `False`. NIXL-based adapters and
Mooncake over RDMA require a single L1 memory region, so
`add_l1_devdax_device` is refused (409) while one is attached and
`add_l2_adapter` refuses such an adapter while the L1 spans more than one
arena. Other adapters allow arenas to be added and removed normally.

## Capacity

`get_memory_usage()` returns used and total bytes computed under
`host_mem_lock`. Used bytes sum the live allocations of every arena (active
and draining). Total bytes sum only the *active* arenas: a draining arena
accepts no new
allocations, so its free space is not usable headroom and its capacity is
excluded. A draining arena still holding live bytes therefore pushes used
above total (ratio > 1), which is intentional -- it keeps the eviction
watermark tracking real pressure on the active pool instead of being diluted
by capacity that is being removed.

`DevDaxL1Manager.get_capacity_bytes()` (the sum of active arena sizes) is
also used by `report_status()` and `StorageManager` capacity snapshots, where
it is declared under the `devdax` medium next to the DRAM and GDS managers'
boot-configured values. Capacity-changing calls through `StorageManager` publish
`SM_CAPACITY_CHANGED` with the whole topology. Delivery is asynchronous and
best-effort, so operation success confirms the local topology change rather
than coordinator receipt.

## Verification

`tests/v1/distributed/test_devdax_l1_allocator.py` unit-tests the pool:
add/remove lifecycle, drain gating, per-arena usage, deferred unmap while
external views are alive, mapping release on setup failure, and the
`StorageManager` reconfiguration delegates.
`tests/v1/distributed/test_memory_capacity.py` verifies capacity reporting and
whole-topology `SM_CAPACITY_CHANGED` publication after successful add/remove
and after a drain transition whose cleanup fails.
`tests/v1/distributed/test_devdax_l1_reconfigure_integration.py` (opt-in via
`RUN_DEVDAX_L1_INTEGRATION=1`) drives real mmap-backed devices end to end,
at the memory-manager level, through the `DevDaxL1Manager` KV-cache path, and through
the `/reconfigure/dax/l1/*` HTTP lifecycle. KV entries land on a runtime-added
device, stay readable while it drains, and the device is unmapped only after
the last cached entry is deleted. It accepts real `/dev/dax` devices via
`LMCACHE_TEST_DEVDAX_L1_PATHS`.

## Current Limits

- Only drain-based removal. Migrate and evict (relocating live objects to
  another arena or to DRAM) are deferred: L1 hands out raw device pointers that
  live requests read and write, so relocation requires hooking L1 eviction.
- The primary arena in pure Device-DAX mode cannot be removed at runtime.
- Existing arenas cannot be resized; the pool grows and shrinks by whole arenas
  (`add_device` / `remove_device`).
- Runtime reconfigure maps and unmaps already-provisioned Device-DAX devices;
  it does not perform kernel-level CXL/DAX namespace reconfiguration.

## Shared CXL Slab Identity

With `cxl_pool_id` set (`--cxl-pool-id`), the primary arena is a slab of a
pool that other hosts map too. Peers borrow its objects in place, so they need
to know whether the slab they mapped still belongs to the owner that
advertised it. The check reads the mapped bytes, so it needs no message and no
change to the transfer-channel address.

```text
devdax_offset                devdax_offset + align_bytes
|<------- header ----------->|<------------- payload: size bytes ----------->|
| sha256(descriptor) | unused| objects, addressed by payload-relative offset |
```

- `CxlArenaDescriptor(pool_id, offset, size, alignment, session_id)`, next to
  the allocator, names the
  slab. `session_id` is new on every open, so a restarted owner is a new slab.
- The owner writes the descriptor's fingerprint into the header when it maps
  the slab and zeroes it when it closes.
- `DevDaxL1Manager.get_cxl_offset(obj)` returns where an object starts in the
  payload; None for an object in a runtime-added arena, which peers cannot map.
  A peer gets the descriptor once, when it discovers the owner, and the offset
  with each lookup hit.
- `CxlPeerMapping(device_path, descriptor)` is the reader's side: it maps and
  GPU-registers a peer's slab, refuses a header that does not match, and
  `is_current()` re-checks the header so views stop being trusted when the
  owner restarts or closes.

```python
owner = DevDaxMemoryAllocator(size, "/dev/dax0.0", align_bytes=2 << 20,
                              pool_id="pool", offset=0)
peer = CxlPeerMapping("/dev/dax0.0", owner.cxl_arena)   # on another host
view = peer.view(offset, size)    # offset from get_cxl_offset; no copy
```

The header is one `align_bytes` long so the payload stays on the device
alignment: use `--l1-align-bytes 2097152` on a 2 MiB Device-DAX device, and
leave `size + align_bytes` between the offsets of two slabs. The option exists
only in the legacy `--l1-*` form.

## Shared Region Mapping

`SharedDevDaxRegion` (`memory_manager/shared_devdax_region.py`) is a standalone
mapping with `view`, `owns_range` and `close`. It maps the orchestrator's region
at the configured path/offset through `DevDaxMemoryAllocator.open_devdax_mapping`,
requires GPU registration and returns parentless views of granted extents.
Dropping a view frees nothing. The caller drains copies before closing the
mapping. Unregistration ends view creation and GPU use. If exported tensors
prevent unmapping, `close()` raises `BufferError` and keeps the mmap and file
descriptor for retry after those tensors are released. It has no allocation,
accounting or arena API; `DevDaxL1MemoryManager`
remains the private allocator. The `shared` configuration is still rejected by
`DevDaxL1Manager` until the coordination/serving follow-up.

A CXL [Shadow L1](../l1_manager/l1-manager-types.md#shadow-l1) uses the tensorless
`BorrowedMemoryObj` in `memory_management.py`: a borrowing adapter binds its
lease and its batch read (`read_many`), not a local tensor. A
Device-DAX adapter would need to acquire the orchestrator lease, apply the
region's acquire fence, and keep the mapping GPU-registered until reads finish.
Its release callback must follow the nonblocking `Lease` contract. The shadow
option alone supplies neither that adapter nor shared Device-DAX serving.
