# Memory orchestrator as an L2 with NIC DMA loads (`orchestrator_gdr`)

Status: prototype.

## Problem

The [memory orchestrator](../../memory_orchestrator/memory_orchestrator.md)
coordinates one shared region: it maps keys to extents and grants write
reservations and read leases, but never touches bytes. Its intended clients
are L1 bindings in MP servers that map the region on their own host. A server
on another host, with only a network path to the region, cannot use it.

This design lets such a server use the region as an L2: it stores chunks into
the region over RDMA and loads hits from the region straight into GPU memory,
without the bytes passing through its own host memory.

## Components

| Component | Role |
|---|---|
| Orchestrator (existing) | Metadata only: keys, extents, write reservations, read leases |
| Memory node (new, `lmcache.v1.memory_orchestrator.memory_node`) | Maps the whole region and registers it with a transfer channel as one block at address 0, so an extent offset is a remote transfer address. Uses no GPU and takes no part in a transfer |
| `orchestrator_gdr` L2 adapter (new) | Runs in the MP server. Talks to the orchestrator for metadata and to the memory node for bytes |
| Shadow L1 and `NicDmaContext` (existing) | Hold placeholders for borrowed objects and read them into the GPU staging region |

```
 serving host                               memory host
 +---------------------------+             +---------------------+
 | engine <-> MP server      |   gRPC      | orchestrator        |
 |   DRAM L1 --- store role -+------------>| (key -> extent)     |
 |   shadow L1 - borrow role-+------------>|                     |
 |                           |   RDMA      | memory node         |
 |   GPU KV pages <----------+-------------| (region, NIC-reg.)  |
 +---------------------------+             +---------------------+
```

## Two roles

The storage manager ties each L2 adapter to one L1. The shadow L1 has no
buffer and its store controller is inert, so one adapter instance cannot both
store from a local buffer and fill the shadow L1. A server therefore
configures the adapter twice, with different `client_id` values:

| Role | Bound L1 | Serves |
|---|---|---|
| `store` | local DRAM L1, tags `(DRAM, LOCAL)` | stores; lookups always miss |
| `borrow` | shadow L1, tags `(DRAM, SHADOW)` | lookups and loads; stores succeed with zero bytes |

A server that only populates the region configures the `store` role alone.

## Store path

1. The store controller submits a chunk held in the local L1.
2. The adapter calls `ReserveWrite` for the key and its size.
3. It writes the chunk from the L1 buffer to the granted extent with one
   transfer-channel write to the memory node.
4. It calls `FinishWrite`, or `AbortWrite` when the write failed or timed out.

A key that already exists in the region is not written again.

## Load path

1. Lookup calls `ReserveRead`. A grant is a hit; the adapter keeps the lease
   as a reservation with the extent's offset and size.
2. Load binds the shadow L1 placeholder to the lease, the offset and the
   source `<memory_node_url>/<region_id>`. No bytes move.
3. On retrieve, `NicDmaContext` groups placeholders by source and calls the
   adapter's `read_many`, which issues one transfer-channel read from the
   memory node into the GPU staging region.
4. When the last reader releases the object, the adapter calls `FinishRead`.
   Unlocking a reservation that was never bound releases it the same way.

Orchestrator RPCs are synchronous gRPC, so lookups, lease releases and stores
run on the adapter's worker threads, not on the caller.

## Configuration

```
--l1-manager '{"type":"DRAM","tag":"dram","size_gb":16,"align_bytes":65536,
               "use_lazy":false,"eviction":{"eviction_policy":"LRU"}}'
--l1-manager '{"type":"SHADOW","tag":"shadow.dram","segment":"dram"}'
--l2-adapter '{"type":"orchestrator_gdr","role":"store",
               "orchestrator_url":"mem-host:7700","region_id":"pool-a",
               "memory_node_url":"mem-host:7800","client_id":"node-1-store",
               "transfer_listen_url":"0.0.0.0:7810",
               "transfer_advertise_url":"node-1:7810"}'
--l2-adapter '{"type":"orchestrator_gdr","role":"borrow", ...,
               "client_id":"node-1-borrow"}'
```

Constraints:

- The region's alignment must equal the alignment of the server's L1. The
  transfer channel indexes remote addresses with the local context's
  alignment; the adapter refuses to start on a mismatch.
- The adapter reuses the process's transfer channel when P2P created one.
  Otherwise the `store` role creates it from `transfer_listen_url`, so list
  the `store` adapter before the `borrow` adapter.

## Known gaps

- `RegisterClient` requires `mapped_bytes >= capacity`. The adapter maps
  nothing and reports the region's capacity to pass the check. The
  orchestrator needs a client kind that reaches the region remotely.
- The orchestrator does not reclaim space and read leases do not expire, so
  the region only fills, and a crashed borrower's leases stay until its
  client is closed or re-registered.
- The memory node is one process with no failover. It serves anonymous DRAM
  only, so the region's bytes die with it and the orchestrator must be reset.
- The adapter keeps a lease until its borrowed object is released; it sets no
  time limit of its own.
- The transfer channel keeps one descriptor per alignment unit, so the
  descriptor count grows with region size divided by alignment.
- The local L1 that buffers stores is still ordinary L1 memory of the server.
- The adapter imports two private read-handle classes from the GDR peer
  adapter; they should move to a shared module.

## Testing

Unit tests run the adapter against a real orchestrator process and a fake
byte-buffer transfer channel: store then borrow round trip, lease counts,
aborted writes, unlock of unbound reservations, close with live borrows, role
split, alignment mismatch, and memory-node registration.
