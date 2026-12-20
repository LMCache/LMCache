# GDS L2 Adapter

`lmcache/v1/distributed/l2_adapters/gds_l2_adapter.py` (L2 adapter type `gds`)

Status: **draft, pending CODEOWNER approval** (it adds an adapter type and
the interfaces listed under [Interfaces](#interfaces)).

## Why

A GDS L1 takes the engine's stores directly, so a store is a GPU-to-NVMe
write on the request path: on a Llama-3.1-8B run the first load behind a
64-chunk store waited 2.1 to 2.2 s. A DRAM L1 with a copying L2 (`fs_native`)
has no such stall (71 ms), but an L2 hit is read into DRAM first, so it needs
free DRAM and one more copy.

This adapter keeps the DRAM store path and removes the DRAM load path:

```text
store:    engine ──► DRAM L1 ──(store controller, worker threads)──► slab file
load, key in DRAM:      DRAM L1 ──► GPU                       (GPU DMA)
load, key only in slab: slab file ──► GPU staging ──► GPU     (NVMe DMA)
```

## Configuration

```bash
lmcache server \
  --l1-manager '{"type":"DRAM","tag":"dram","size_gb":32}' \
  --l1-manager '{"type":"SHADOW","tag":"gds-views","segment":"gds"}' \
  --l2-adapter '{"type":"gds","file_location":"/mnt/nvme/lmcache","size_gb":64,"io_concurrency":4}'
```

| Field | Default | Meaning |
|---|---|---|
| `file_location` | required | Directory of the slab file |
| `size_gb` | required | Slab capacity |
| `backend` | `auto` | GDS backend, as for the GDS L1; it must keep its slab in a file |
| `use_direct_io` | `true` | Open the slab with `O_DIRECT` |
| `io_concurrency` | `0` | Aligned reads a cache context overlaps, 0 to 4 |
| `num_workers` | `4` | Threads that write stores |

The adapter uses two L1s, and startup fails without either:

| Direction | L1 | Declared by |
|---|---|---|
| Loads | the GDS shadow L1, `(GDS, SHADOW)` | `get_wanted_l1_memory_tags()` |
| Stores | the first DRAM L1, else the first Device-DAX L1 | `get_store_source_l1_memory_tags()` |

The `eviction` sub-object works as for any adapter with a capacity.

Whether a load comes from DRAM or from the slab is the store and prefetch
policies' choice, as for any L2. With the defaults an object stays in DRAM
after its store and is loaded from the slab once DRAM evicted it. With
`--l2-store-policy skip_l1 --l2-prefetch-policy skip_l1` DRAM is only a
write buffer and every load of a full chunk comes from the slab.

## How it works

The adapter owns a slab (`GDSContext`, the class behind the GDS L1), an
offset allocator over it (`AddressManager`, 4 KiB pages) and an in-memory
index `key -> (offset, allocated, size, pins)`.

- **Store.** `submit_store_task` reserves slab space per key and hands each
  object to a worker thread, which copies it into a page-aligned buffer,
  zeroes the padding and writes it with `pwrite` on its own descriptor of the
  slab file. No GPU and no request handler is involved. A key that is stored
  already, or that finds no space, is skipped.
- **Lookup.** An index hit adds a pin (a reservation) and answers at once.
- **Load.** `submit_load_task` binds the shadow L1's `BorrowedMemoryObj`
  placeholder to the object's slab offset and to a lease, which is the
  reservation. No bytes move.
- **Unlock.** Returns the reservations no load bound. The unlock that
  follows a load returns nothing for a bound key, as in
  [the borrowing peer adapter](gdr_peer_l2_adapter.md).
- **Retrieve.** The view's L1 has tags `(GDS, SHADOW)`, which select NVMe
  DMA. The engine resolves the slab from the view's source and reads at the
  view's address: overlapped on the slot streams with `io_concurrency`, in
  order otherwise. See
  [multi_l1_transfer.md](../../multiprocess/multi_l1_transfer.md).
- **Lease.** It ends when the shadow L1 frees the view (after the last
  reader, at the next `reserve_write` sweep, or at close). There is no TTL:
  the bytes are local.
- **Delete.** The key leaves the index at once. Its slab space is freed at
  the last unpin, so a live view never reads reused space.
- **Close.** Refused while a view is live; the storage manager retries.

## Interfaces

| Change | Why |
|---|---|
| `gds` adapter type: `GdsL2AdapterConfig`, `GdsL2Adapter` | The adapter |
| `gds_context`: `open_borrowed_gds_slab`, `close_borrowed_gds_slab`, `resolve_slab_object`, `GDSContext.slab_path` | A slab an L2 adapter owns. `resolve_slab_object` returns an object's slab and its slab space: a GDS L1 object as it is, a view as a `GDSMemoryObject` at the view's address |
| `BorrowedMemoryObj.bind(read_many=None)` | A local view has no borrower read; the engine reads at its address |
| `ENGINE_BY_MEMORY_TAGS[(GDS, SHADOW)] = NVME_DMA` | Engine selection |
| `L2AdapterConfigBase.get_store_source_l1_memory_tags()`, `resolve_store_l1_affinity` | An adapter had one L1 for both directions. This one loads into the shadow L1, which never holds an object to store, so it names the host memory L1 as its store source. The default is the wanted L1 tags, so every other adapter is attached as before |

No existing signature changes: `GDSContext` still takes `GDSMemoryObject`s.
A view reports no padding, so its slab object's physical size is the view's
size rounded up to the slab's `align_bytes`, which is how the adapter
allocates.

## Measured

Llama-3.1-8B on one B300, vLLM with the MP connector, 256-token chunks
(33 MiB each), prompts of 8, 32 and 64 full chunks, all configurations from
one commit in one exclusive GPU reservation. Read the rows against three
references: DRAM only is the upper bound, a GDS L1 is the existing way to
hold more than DRAM, and a request with no cache is the floor a load has to
beat. TTFT of a fully cached request, sequential, median of 24 requests (no
cache: median of 6):

| Configuration | 8 chunks | 32 chunks | 64 chunks |
|---|---|---|---|
| DRAM L1 only (upper bound) | 22 ms | 44 ms | 73 ms |
| DRAM + `gds`, object still in DRAM | 22 ms | 45 ms | 73 ms |
| DRAM + `gds`, object only in the slab (`skip_l1`) | 67 ms | 200 ms | 384 ms |
| GDS L1, same slab medium | 80 ms | 204 ms | 373 ms |
| No cache, the prompt is recomputed (floor) | 33 ms | 114 ms | 261 ms |

A cached 32-chunk load, alone and right after a 64-chunk prompt whose store
is in flight (three rounds):

| Configuration | Alone, median | First load after the store |
|---|---|---|
| DRAM L1 only | 43 ms | 66 / 67 / 66 ms |
| DRAM + `gds`, object still in DRAM | 44 ms | 67 / 67 / 67 ms |
| DRAM + `gds`, object only in the slab | 233 ms | 278 / 244 / 265 ms |
| GDS L1 | 229 ms | 2446 / 2452 / 2251 ms |

- Against the upper bound: a load from DRAM is as fast as without the
  adapter, also right after a store. The offload costs the request path
  nothing.
- Against a GDS L1: a load from the slab takes the same time, through the
  same NVMe DMA engine, without the GDS L1's wait behind a store (about
  260 ms against 2.4 s). Objects still in DRAM load at the upper bound, which
  a GDS L1 never does.
- Against the floor: on this medium a slab load is slower than recomputing
  the prompt (384 ms against 261 ms at 64 chunks), so here the slab adds
  capacity but no speed. The slab was on a network file system in cuFile
  compatibility mode, the only place cuFile registers a file on these
  servers, which reads about 2 GiB in 0.3 s; the model is small, so its
  prefill is cheap. Local NVMe with GPUDirect and a larger model both move
  this in the slab's favour, and neither is measured.

Not measured: a working set larger than DRAM, where DRAM only would miss.

For 18 prompts the generated text and every token log-probability were
identical between loads from DRAM and loads from the slab.

## Limits

- **Not persistent.** The slab is cleared at startup, like the GDS L1's.
- **Static.** The adapter must exist before the first KV cache registers:
  GPU staging is registered with the slab then. Adding it at runtime is not
  supported.
- **One slab per process.** It cannot be combined with a GDS L1.
- **File slabs only.** Stores use `pwrite` on the slab file, so a raw-device
  backend (uGDS) is refused.
- **No serde.** A load binds only an object of the placeholder's size.
- **Burst.** A store that finds the DRAM L1 full is dropped before it
  reaches L2, as with any L2 adapter.

## Tests

`tests/v1/distributed/l2_adapters/gds/test_gds_l2_adapter.py` (store, lookup,
view binding, read-back through `NvmeDmaEngine`, delete under a live view,
full slab, close, config), `tests/v1/gpu_connector/test_gds_context.py`
(resolution by source, one-slab limit),
`tests/v1/multiprocess/test_nvme_dma_context.py` (views overlap on the slot
streams), `test_transfer_engines.py` (engine selection),
`tests/v1/distributed/test_memory_tags.py` (store source L1) and
`tests/v1/distributed/test_multi_l1_serving.py` (a storage manager with a
DRAM L1, a GDS shadow L1 and the adapter: store, offload, load as views,
read-back). All run on the CPU with a fake GDS backend.
