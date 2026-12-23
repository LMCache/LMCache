# Read a peer's GDS L1 through GPU memory

Each server registers its local L1 medium in the coordinator's existing
`metadata.p2p_l1` field. A missing field means legacy DRAM. A changed
medium replaces the adapter even when the peer keeps its address.
Both `--p2p-load-mode l1` (default) and `gdr` borrow remote GDS objects.
For a DRAM peer, `l1` copies into local DRAM and `gdr` borrows. A GDS-only
server has no DRAM copy destination and borrows DRAM objects too.
A GDS owner requires NIXL, asynchronous gRPC, one visible GPU, a dedicated
slab directory, a finite positive load timeout and no P2P writes. Use the
same read TTL on all peers, more than one second above the load timeout.
A DRAM server that cannot borrow skips GDS peers. Copy mode allocates
optional NIC staging on first use.

```text
lookup      borrower ---- GDS lookup ----> owner locks local slab objects
            shadow.gds <--- size, identity ----- no storage I/O
retrieve    borrower ---- prepare(ticket, keys, sizes) ----> owner
            owner NVMe --> registered GPU slot --NIXL READ--> borrower GPU
            borrower ---- release(ticket) ----> owner reuses slot
            borrower GPU --scatter--> KV cache
finish      borrower ---- unlock(keys) ----> owner drops lookup locks
```

## Contracts

- The P2P client and controller add matching RPCs. `p2p_lookup_gds` has the
  lookup-and-lock signature and uses the existing result query. A dedicated
  method prevents a DRAM borrower interpreting a file offset as an RDMA address.
  Ordinary lookup cannot borrow GDS objects. A GDS lookup result's offset
  identifies the object's backing within the slab only. Object groups whose
  aligned size exceeds one export slot miss before any lookup locks are taken.
- `p2p_prepare_read(ticket: str, keys: list[ObjectKey], sizes: list[int])`
  returns the byte offset of a contiguous device slot, -1 on refusal, or -2
  when both slots are occupied.
  The owner calls `GdsL1Manager.pin_read(keys)` to pin each distinct resident
  slab allocation once under the L1 lock. A missing key pins nothing. This is
  independent of the lookup TTL. Eviction may remove a key, but its space
  remains allocated until the last I/O unpins the original object. A failed
  fence retains pins when completion is unknown. The owner verifies every length.
  It packs objects in order, rounding each to 4096 bytes. No caller supplies a
  file offset. Only completed, checked reads may be advertised.
  `p2p_release_read(ticket: str)` ends one export and is idempotent.
- The NIXL context accepts a device index for the initial export. The exported
  GPU pool is registered before the handshake. The slab stays local. The
  borrower uses the existing local-region registration and NIC DMA scatter.
- Adapter type `p2p_gds` binds to `(GDS, SHADOW)`. It shares the
  [GDR adapter's](gdr_peer_l2_adapter.md)
  lease checks and in-flight read count. `read_many` validates the whole
  wave for that peer and starts work before returning.
  Each watcher pass advances every peer. An unconfirmed transfer retires
  its staging half but other peers continue through release.
  Subsequent batches on one peer wait for the previous
  release. A timeout during preparation leaves a callback to return a late
  ticket. Invalid addresses or a missing local region fail before submission
  and return the unused export. After submission, only a terminal status
  or a confirmed cancel permits release. If a submit could have posted work
  but returned no task ID, further polls report the uncertainty. Both ends
  keep their slots until restart. Only a busy reply allows a prepare retry.
  A failed batch fails the retrieve without scattering partial data.
- The owner reserves two 256 MiB slots. Each object must fit a slot. The
  load deadline bounds retries when both slots are in use. A lost release
  or a dead borrower can strand a slot until restart. Reusing it on a
  timer could race an outstanding RDMA read.
  Stop borrowers before shutting down owners. The owner deregisters the
  storage buffer once, even when shutdown is retried.

## Verification

The CPU suite runs a real peer gRPC service, GDS context and simulated slab.
With NIXL installed, `test_nixl_read_reaches_scatter` also registers host
regions, reads through the NIC DMA engine, and verifies the bytes at scatter.
A short read must skip scatter and leave the next request usable.

```bash
python -m pytest -q -rs tests/v1/distributed/l2_adapters/gds_peer/ \
  tests/v1/multiprocess/modules/test_gds_peer_read.py
```

A hardware run additionally checks GPU buffer registration and storage
completion. A same-host run may use CUDA IPC. Check UCX transport selection
on separate hosts to establish network RDMA behavior.

Run the two-process test on a machine with two visible GPUs and a GDS
filesystem. It creates independent temporary directories under the specified
mount and writes two 8 MiB objects. It skips coordinator discovery and checks
the borrower's registered GPU region before scatter. Set
`LMCACHE_GDS_TEST_BACKEND=phx` to require Phoenix on both peers. The default
is the server's automatic backend selection.

```bash
LMCACHE_GDS_TEST_DIR=/mnt/nvme CUDA_VISIBLE_DEVICES=0,1 \
  python -m pytest -q -rs tests/v1/multiprocess/modules/test_gds_peer_read_gpu.py
```
