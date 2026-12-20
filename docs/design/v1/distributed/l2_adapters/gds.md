# GDS L2 Adapter

`lmcache/v1/distributed/l2_adapters/gds_l2_adapter.py` (L2 adapter type `gds`)

Status: **draft, pending CODEOWNER approval** (it adds an adapter type and
the interfaces listed under [Interfaces](#interfaces)).

## Why

A GDS L1 takes the engine's stores directly, so a store is a GPU-to-NVMe
write on the request path: a load right behind a 64-chunk store waited more
than 2 s. A DRAM L1 with a copying L2 (`fs_native`) has no such stall, but an
L2 hit is read into DRAM first, so it needs free DRAM and one more copy.

This adapter keeps the DRAM store path and removes the DRAM load path:

```text
store:    engine ──► DRAM L1 ──(store controller, worker threads)──► slab file
load, key in DRAM:      DRAM L1 ──► GPU                       (GPU DMA)
load, key only in slab: slab file ──► GPU staging ──► GPU     (NVMe DMA)
```

## Configuration

An L2 adapter is bound to one L1, for its stores and its loads
([memory_tags.md](../memory_tags.md)). A slab stores from a host memory L1
and loads into the GDS shadow L1, so it takes two entries, the store entry
first:

```bash
lmcache server \
  --l1-manager '{"type":"DRAM","tag":"dram","size_gb":32}' \
  --l1-manager '{"type":"SHADOW","tag":"gds-views","segment":"gds"}' \
  --l2-adapter '{"type":"gds","file_location":"/mnt/nvme/lmcache","size_gb":64,"io_concurrency":4}' \
  --l2-adapter '{"type":"gds","file_location":"/mnt/nvme/lmcache","load_mode":"borrow"}'
```

| Field | Default | Meaning |
|---|---|---|
| `file_location` | required | Directory of the slab file; it names the slab |
| `load_mode` | `none` | `none`: the store entry, which opens the slab. `borrow`: the entry that lends the slab's objects as views; it takes no other field |
| `size_gb` | required | Slab capacity (store entry) |
| `use_direct_io` | `true` | Open the slab with `O_DIRECT` (store entry) |
| `io_concurrency` | `0` | Aligned reads a cache context overlaps, 0 to 4 (store entry) |

| Entry | Its L1 | What it does |
|---|---|---|
| store | the first DRAM L1, else the first Device-DAX L1 | Takes that L1's stores. Hits no lookup, so nothing is copied back into its L1. `eviction` goes here |
| borrow | the GDS shadow L1, `(GDS, SHADOW)` | Hits lookups and binds views |

Whether a load comes from DRAM or from the slab is the store and prefetch
policies' choice, as for any L2. With the defaults an object stays in DRAM
after its store and is loaded from the slab once DRAM evicted it. With
`--l2-store-policy skip_l1 --l2-prefetch-policy skip_l1` DRAM is only a
write buffer and every load of a full chunk comes from the slab.

## How it works

The two entries are two `GdsL2Adapter` instances that share one slab state:
the slab (`GDSContext`, the class behind the GDS L1), an offset allocator
over it (`AddressManager`, 4 KiB pages) and an in-memory index
`key -> (offset, allocated, size, pins)`.

- **Store.** `submit_store_task` reserves slab space per key and hands each
  object to a worker thread, which copies it into a page-aligned buffer,
  zeroes the padding and writes it with `pwrite` on the adapter's own
  descriptor of the slab file. No GPU and no request handler is involved. A
  key that is stored already, or that finds no space, is skipped.
- **Lookup.** On the borrow entry an index hit adds a pin (a reservation)
  and answers at once.
- **Load.** `submit_load_task` binds the shadow L1's `BorrowedMemoryObj`
  placeholder to the object's slab offset and to a lease, which is the
  reservation. No bytes move. The store entry is told of the access, so its
  eviction policy sees it.
- **Unlock.** Returns the reservations no load bound. The unlock that
  follows a load returns nothing for a bound key, as in
  [the borrowing peer adapter](gdr_peer_l2_adapter.md).
- **Retrieve.** The view's L1 has tags `(GDS, SHADOW)`, which select NVMe
  DMA. The engine resolves the slab from the view's source and reads at the
  view's address: overlapped on the slot streams with `io_concurrency`, in
  order otherwise. See
  [multi_l1_transfer.md](../../multiprocess/multi_l1_transfer.md).
- **Lease.** It ends when the shadow L1 frees the view. There is no TTL: the
  bytes are local.
- **Delete.** The key leaves the index at once. Its slab space is freed at
  the last unpin, so a live view never reads reused space.
- **Close.** The borrow entry refuses while a view is live; the storage
  manager retries. The slab closes with its last entry.

## Interfaces

| Change | Why |
|---|---|
| `gds` adapter type: `GdsL2AdapterConfig`, `GdsL2Adapter` | The adapter |
| `gds_context`: `open_borrowed_gds_slab`, `close_borrowed_gds_slab`, `resolve_slab_object`, `GDSContext.slab_path` | A slab an L2 adapter owns. `resolve_slab_object` returns an object's slab and its slab space: a GDS L1 object as it is, a view as a `GDSMemoryObject` at the view's address |
| `BorrowedMemoryObj.bind(read_many=None)` | A local view has no borrower read; the engine reads at its address |
| `ENGINE_BY_MEMORY_TAGS[(GDS, SHADOW)] = NVME_DMA` | Engine selection |

No existing signature changes: `GDSContext` still takes `GDSMemoryObject`s,
and the storage manager and its controllers are untouched. A view reports no
padding, so its slab object's physical size is the view's size rounded up to
the slab's `align_bytes`, which is how the adapter allocates.

## Limits

- **Two entries.** A store entry alone never serves a hit, and a borrow
  entry without its store entry is refused at startup.
- **Not persistent.** The slab is cleared at startup, like the GDS L1's.
- **Static.** The slab must be open before the first KV cache registers:
  GPU staging is registered with the slab then.
- **One slab per process.** It cannot be combined with a GDS L1.
- **File slabs only.** Stores use `pwrite` on the slab file, so a raw-device
  backend (uGDS) is refused.
- **No serde.** A load binds only an object of the placeholder's size.
- **Burst.** A store that finds the DRAM L1 full is dropped before it
  reaches L2, as with any L2 adapter.

## Tests

`tests/v1/distributed/l2_adapters/gds/test_gds_l2_adapter.py` (the two
entries), `tests/v1/gpu_connector/test_gds_context.py` (resolution by
source), `tests/v1/multiprocess/test_nvme_dma_context.py` (views overlap on
the slot streams) and `tests/v1/distributed/test_multi_l1_serving.py` (a
storage manager with a DRAM L1, a GDS shadow L1 and both entries: store,
offload, load as views, read-back). All run on the CPU with a fake GDS
backend.
