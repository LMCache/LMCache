# NUMA-Sharded Pinned DRAM L1 Allocator

This document describes the opt-in NUMA-aware sharded L1 allocator (`--l1-numa-sharding` / `LMCACHE_L1_NUMA_SHARDING`) for standalone multiprocess (MP) LMCache servers on multi-NUMA hosts.

## Motivation

In MP mode, a standalone `lmcache server` stores KV blocks in a host-DRAM L1 pool and can keep those blocks resident across inference engine restarts. Co-located inference workers on the same host may independently allocate pinned host buffers for device transfers (such as dynamic parameter offloading or prefetching).

With sharding disabled (`--no-l1-numa-sharding`, the default), `L1MemoryManager` uses `LazyMemoryAllocator`, which reserves a single contiguous virtual address range and pins it incrementally. When a standalone cache server pins a multi-hundred-GiB L1 pool before inference workers allocate their pinned buffers—or retains that pool across later engine restarts—free memory can become unevenly distributed across a subset of NUMA nodes, causing remote NUMA allocations and DDR memory-controller contention.

Enabling `--l1-numa-sharding` spreads the pinned L1 pool across process-accessible NUMA nodes during server initialization while keeping cache server and inference worker lifecycles decoupled.

## Architecture & Components

```text
  lmcache server --l1-size-gb 480 --eviction-policy LRU --l1-numa-sharding
        │
        ▼
  validate_l1_numa_sharding_compatibility()   ──[P2P / single-region L2 / non-lmcache_driven / GDS]──▶ ValueError
        │
        ▼
  discover_process_numa_nodes()               (sysfs online ∩ sched_getaffinity ∩ Mems_allowed_list)
        │
        ▼
  plan_numa_shards()                          (aligned-block water-filling; even-split attempt if sum(MemFree) < size)
        │
        ▼
  NumaShardedPinnedAllocator(MemoryAllocatorInterface)   [eager full-pool pin; uses_native_pinned_dma=True]
    ├── Shard 0 (NUMA 0, affinity-steered device_ops.alloc_pinned_ptr) ─▶ TensorMemoryAllocator
    └── Shard k (NUMA k, affinity-steered device_ops.alloc_pinned_ptr) ─▶ TensorMemoryAllocator
```

- `lmcache/v1/server_common/memory/allocators/numa_shard_planner.py`:
  - `discover_process_numa_nodes()` intersects `/sys/devices/system/node/online`, `MemTotal > 0`, `os.sched_getaffinity(0)`, and `/proc/thread-self/status` `Mems_allowed_list:`. Operators restricting candidate nodes should use container `cpuset.cpus` / `cpuset.mems` or `numactl --cpunodebind`.
  - `plan_numa_shards()` plans quotas in `max(align_bytes, 65536)` byte blocks summing to `align_up(total_bytes, effective_align)`. When `sum(MemFree_i) >= total_bytes`, integer `divmod` water-filling equalizes planned post-allocation `MemFree` across accessible nodes (yielding an even split on balanced hosts and skipping tight nodes when spacious nodes suffice). On multi-node hosts where sysfs `MemFree` is readable and `sum(MemFree_i) < total_bytes`, it logs a `WARNING` and attempts an even split without invoking OS `drop_caches`.
- `lmcache/v1/server_common/memory/allocators/numa_sharded_pinned_allocator.py`:
  - `NumaShardedPinnedAllocator` subclasses `MemoryAllocatorInterface` directly with `uses_native_pinned_dma = True`, so `uses_native_pinned_dma(obj.parent())` dispatches through the native pointer-mode async DMA path in `gpu_ops.py`, `qstore.py`, and CacheBlend retrieve (where each chunk slice remains inside its owning pinned shard) without inheriting single-buffer state from `LazyMemoryAllocator`.
  - Synchronously pins the full `--l1-size-gb` pool across planned shards at startup (`--l1-init-size-gb` has no effect on this path). Before each `device_ops.alloc_pinned_ptr(plan.size_bytes, 0)` call, thread CPU affinity is temporarily set to the target node's permitted CPUs and restored in a `finally` block.
  - If a returned shard base address does not satisfy `ptr % align_bytes == 0`, or if allocation/wrapping fails midway, previously acquired shards are freed in reverse allocation order before re-raising.
  - Single-object `allocate()` round-robins across shards so every `MemoryObj` stays contiguous within one shard. `batched_allocate()` prefers a single shard with enough free capacity and falls back to cross-shard collection with atomic rollback on OOM, preserving global L1 eviction accounting in `L1EvictionController`.
  - `close()` synchronizes and selects the owning device via `torch_dev`, releases shards in reverse order under the allocator lock, blocks further allocations, and retains any shard whose `device_ops.free_pinned_ptr` raised so callers can retry `close()`.
- `lmcache/v1/distributed/memory_manager/l1_memory_manager.py`:
  - `create_memory_allocator()` constructs `NumaShardedPinnedAllocator` only when `config.use_lazy and config.use_numa_sharding`; `get_l1_memory_desc()` returns `None` for `NumaShardedPinnedAllocator`.
- `lmcache/v1/distributed/config.py`, `lmcache/v1/multiprocess/http_server.py`, and `lmcache/v1/multiprocess/server.py`:
  - `L1MemoryManagerConfig.use_numa_sharding` defaults to `False`; `LMCACHE_L1_NUMA_SHARDING` is read only during CLI parsing in `parse_args_to_config()` (where explicit `--l1-numa-sharding` / `--no-l1-numa-sharding` overrides the environment variable).

## Backend & Compatibility Boundaries

- **Zero default change**: With `--l1-numa-sharding` disabled (`False`), allocator selection, `L1MemoryDesc` registration, and background lazy pinning are untouched; `validate_l1_numa_sharding_compatibility()` exits immediately when no L1 enables `use_numa_sharding`.
- **Platform `device_ops` contract**: Allocation and deallocation call `device_ops.ensure_native()`, `device_ops.alloc_pinned_ptr`, `device_ops.pinned_registration_span`, and `device_ops.free_pinned_ptr`. On Ascend NPU, this uses the in-tree `lmcache.npu_ops` extension (built with `BUILD_WITH_ASCEND=1`); reliable `close()` retry semantics depend on the backend's `free_pinned_ptr` raising an exception if host unregister or free fails.
- **Mutually exclusive features**: Enabling `--l1-numa-sharding` raises `ValueError` at startup when combined with:
  1. `--l1-manager` tagged JSON configurations;
  2. MP P2P transfers (`--p2p-advertise-url`);
  3. L2 adapters targeting the sharded L1 that require a single contiguous L1 memory registration (`nixl_store`, `nixl_store_dynamic`, `mooncake_store` with `protocol="rdma"`);
  4. `supported_transfer_mode != "lmcache_driven"`;
  5. GDS L1 (`--gds-l1-path`), `--no-l1-use-lazy`, `--l1-use-hugepages`, `--l1-devdax-path`, or backends without memory-pinning support.
