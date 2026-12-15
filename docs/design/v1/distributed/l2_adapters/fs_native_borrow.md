# fs_native borrow mode

`load_mode: "borrow"` lets `fs_native` serve loads without an owned L1
buffer: a `(STORAGE, SHADOW)` L1 indexes the files and the retrieve reads
them straight into the server's pinned host staging (for hosts without GDS).

```text
prefetch: lookup (exists + L2 lock) -> shadow placeholder -> bind (lease = L2 lock)
retrieve: NVME_DMA: read_many (O_DIRECT) -> pinned host slots -> block kernel -> paged KV
release:  L1 frees the view -> lease ends -> L2 unlock
```

| Piece | Where |
|---|---|
| Borrow mode: bind, leases, `read_many` | `NativeConnectorL2Adapter(borrow_source=...)` |
| Host route: pinned slots, reads, kernels | `NvmeDmaContext`, `nvme_dma.register_host_staging` |
| Routing | `ENGINE_BY_MEMORY_TAGS[(STORAGE, SHADOW)] = NVME_DMA` |
| Shadow of segment `storage`, reported as DRAM | `l1_manager/shadow.py` |

- **Lease.** The lookup's L2 lock. The unlock that follows the load skips
  bound keys; the view's release drops the lock.
- **Read length.** Object size rounded up to the disk block under O_DIRECT;
  object groups start on 64 KiB, which holds the rounding.
- **Staging.** Server-owned: two sets of `max_batch_size` pinned host slots,
  allocated on the first borrowed step and used in turn, so a step's reads
  (blocking) overlap the last step's kernels; a set is reused once its
  kernels' completion event fires.
- **Stores.** An adapter has one L1 affinity, so a borrow adapter never
  stores. List a copy adapter on the same path after it; prefetch plans L2
  lowest index first, so loads take the borrower.

Unified memory only, for now: the kernels read host staging directly, so
registering a device whose `DeviceSpec.has_unified_memory` is False fails with
a `ValueError`. Use `load_mode: "copy"` or a GDS L1 there. A discrete GPU needs
a route that ends in GPU staging, neither of which exists yet: a GDS read of
the file, or a host-to-GPU staging copy.

Limits: reads block the retrieve thread; the key address map only grows.
