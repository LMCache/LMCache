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

To the server, the orchestrator and the process that serves the region's
bytes are one more P2P peer: the orchestrator answers what a peer MP server
answers (lookup and lock, unlock, reserve write, finish write) and the memory
node is the peer's transfer channel. So the existing peer adapters do the
work, and the only new client-side code is a peer RPC client that calls the
orchestrator.

## Components

| Component | Role |
|---|---|
| Orchestrator (existing) | Metadata only: keys, extents, write reservations, read leases |
| Memory node (new, `lmcache.v1.memory_orchestrator.memory_node`) | Maps the whole region and registers it with a transfer channel as one block at address 0, so an extent offset is a remote transfer address. Uses no GPU and takes no part in a transfer |
| `OrchestratorPeerClient` (new) | Has the peer RPC client's methods and answers them from the orchestrator |
| `p2p_gdr` and `p2p` L2 adapters (existing) | Run in the MP server unchanged, with the client above in place of the peer RPC client. L2 type `orchestrator_gdr` picks one by role |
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

| Role | Adapter | Bound L1 | Serves |
|---|---|---|---|
| `store` | `p2p`, writes enabled | local DRAM L1, tags `(DRAM, LOCAL)` | stores; lookups always miss |
| `borrow` | `p2p_gdr` | shadow L1, tags `(DRAM, SHADOW)` | lookups and loads; stores succeed with zero bytes |

A server that only populates the region configures the `store` role alone.

## Peer calls

| Peer call | Orchestrator call |
|---|---|
| lookup and lock | `ReserveRead`, one lease per hit; the hit's address is the extent's offset and the payload size |
| unlock | `FinishRead` of the key's oldest lease |
| reserve write | `ReserveWrite`; only a new grant gets an address |
| finish write | `FinishWrite` for the written keys, `AbortWrite` for the others |

The store and load paths are those of the peer adapters: a store is one
transfer-channel write from the local L1 to the granted extents; a load binds
the shadow L1 placeholder to the lease and offset, and `NicDmaContext` reads
it from the memory node into the GPU staging region at retrieve.

Two things differ from a peer MP server:

- A peer drops a read lock after its read TTL, and the borrowing adapter
  stops tracking a lease then. The orchestrator never drops a lease, so the
  client returns one that was not unlocked within the read TTL (300 s).
- As with a peer, a store fails when the peer reserves nothing for one of its
  keys. A key that is already in the region is such a key, so storing it
  again reports a failed store and writes nothing.

Orchestrator RPCs are synchronous gRPC; the client runs them on one worker
thread, in order, and answers through the futures the adapters expect.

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
- The transfer channel keeps one descriptor per alignment unit, so the
  descriptor count grows with region size divided by alignment.
- The local L1 that buffers stores is still ordinary L1 memory of the server.
- `OrchestratorPeerClient` subclasses `P2PClient` without opening its gRPC
  channel, and the peer adapter base gained a `_create_peer_client` hook for
  it. A shared peer-client interface would be cleaner.
- The static `p2p`/`p2p_gdr` path has no peer health check: an unreachable
  orchestrator makes each lookup a miss.

## Testing

Unit tests run the peer adapters against a real orchestrator process and a
fake byte-buffer transfer channel: store then borrow round trip, lease counts,
aborted writes, unlock of unbound reservations, return of a lease past the
read TTL, close with live borrows, role split, alignment mismatch, and
memory-node registration.
