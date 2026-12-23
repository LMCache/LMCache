# P2P with several L1s per server

Status: implemented, pending approval from a CODEOWNER of
`lmcache/v1/distributed/transfer_channel/` for the
[interface change](#interface-change).

A server with an unfull-chunk L1 (`--unfull-chunk-l1-size-gb`) has two local
DRAM L1s: the **main L1** (full chunks) and the **unfull-chunk L1** (tails, see
[`unfull_chunk.md`](../unfull_chunk.md)). Peers read both, in both load modes,
so a disaggregated decode instance does not recompute the prefill's tail.
Peers write only the main L1.

```text
borrower (decode)                                owner (prefill)
lookup: full chunks ──── P2P lookup ───────────> main L1
        tail, local L1 miss
        └─ peer tail stage ── P2P lookup ──────> unfull-chunk L1
retrieve: read each object by its peer address
          (l1 mode: into the main L1; gdr: into GPU staging)
```

## Decisions

| Question | Decision | Why |
|---|---|---|
| How a peer addresses the second L1 | One advertised page list, main L1 first | Main-L1 offsets, handshake messages and RPCs stay unchanged |
| Read-once tails | Served like any tail; a peer's read consumes one | Read-once is opt-in, and a prefill instance does not reuse its tail |
| Waiting for a peer tail | Bounded by `--p2p-lookup-timeout`, then a miss | No new option |
| Mixed versions | Not supported | P2P already requires matching RPC shapes |
| Transfer engines | NIXL; a Mooncake owner serves the main L1 only | Mooncake addresses a peer by one base pointer |

## Owner

At startup, before any peer can connect, the P2P controller registers the
main L1 (the first local DRAM L1) and then every other local DRAM L1 with
`peer_readable=True`:

```text
advertised pages:  [ main L1: pages 0 .. n1-1 ][ region r: pages n1 .. ]
peer address of offset o in region r:  n1 * align + o
```

A lookup builds each address from the key's owner in
`PrefetchResult.l1_owners`. A key in an L1 peers cannot read gets an invalid
address and its lock is released. The controller remembers which L1 lent each
key until that lock's TTL, so an unlock releases it there.

## Borrower

The local tail probe runs first and is unchanged. On a miss, one prefetch
asks the peer adapters (DRAM/REMOTE) for every candidate tail, and the lookup
stays pending until it finishes. It keeps the longest tail every object group
hit and releases the others. The tail counts as an L2 hit.

The full chunks stay locked meanwhile, so the prefetch passes them as
`held_bytes`; otherwise they could fill the watermark that admits it.

In l1 mode the tail lands in the main L1, the registered one, under its
eviction policy.

## Interface change

`TransferChannelContext.register_memory_region` takes a keyword-only
`peer_readable: bool = False`. With `True`, peers that connect afterwards can
read the host region, and `get_transfer_channel_address(..., region=id)`
returns the addresses they read it at. L1 is already registered through this
method, so readability is a property of a registration, not a new method.
