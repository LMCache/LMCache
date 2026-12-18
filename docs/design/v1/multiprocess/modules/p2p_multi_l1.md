# P2P with several L1s per server

Status: implemented, pending approval from a CODEOWNER of
`lmcache/v1/distributed/transfer_channel/` and `lmcache/v1/multiprocess/`,
because it adds a keyword argument to the public
`TransferChannelContext.register_memory_region` (see
[Interface changes](#interface-changes)).

## Summary

A cache server with an unfull-chunk L1 (`--unfull-chunk-l1-size-gb`) has two
local DRAM L1s:

- the **main L1**, which holds full chunks;
- the **unfull-chunk L1**, which holds tails (see [`unfull_chunk.md`](../unfull_chunk.md)).

Today P2P exposes only the main L1 to peers, so a borrower recomputes every
tail it does not hold itself. In LMCache-native PD that is the decode
instance recomputing up to `C - 1` tokens. That is most costly on hybrid
(Mamba/GDN) models, where the tail also carries the recurrent state.

This design lets a server serve objects from every L1 that has a host buffer,
and lets a borrower fetch a tail from a peer. It covers both load modes
(`--p2p-load-mode l1` and `gdr`). Peer writes still go only to the main L1.

```text
borrower (decode)                                owner (prefill)
-----------------                                ---------------
lookup: full chunks ──── P2P lookup ───────────> main L1        (served today)
        tail, local L1 miss
        └─ peer tail stage ── P2P lookup ──────> unfull-chunk L1 (new)
retrieve: read each object by its peer address
          (L1 mode: into own main L1; gdr: into GPU staging)
```

## Decisions

| Question | Decision | Why |
|---|---|---|
| How a peer addresses the second L1 | Advertise every L1's pages in one list, main L1 first. `TransferChannelAddress` keeps `(offset, size)`. | Main-L1 offsets stay unchanged, so peer writes, full-chunk reads and the RPC shapes do not change. No new field on the address. |
| Read-once tails (`lmcache.temporary_unfull_chunk`) | Served like any tail. A peer's read consumes the tail. | Read-once is opt-in per request. In PD the prefill instance does not reuse its own tail. Skipping them would need a new interface to read an object's private read-once flag. |
| Mixed LMCache versions | All P2P peers run the same version. | P2P already requires matching RPC shapes. The change is backward compatible for full chunks anyway (see [Compatibility](#compatibility)). |
| How long a borrower waits for a peer tail | Bounded by the peer adapter's existing lookup timeout (`lookup_timeout_s`, from `--p2p-lookup-timeout`), after which a late result counts as a miss. When the peer stage misses or times out, the full-chunk hit is returned and the tail is recomputed. | No new option. |
| Transfer engines | NIXL. A Mooncake owner keeps serving the main L1 only. | Mooncake addresses peers by one remote base pointer, so a second region needs a protocol change of its own. |

## Owner side

### Advertised space

The NIXL context already registers local regions by id: L1 is region 0, and
NIC DMA adds GPU staging regions. Only L1 is advertised to peers. In the
`MemRegReq` / `MemRegResp` handshake each side sends the serialized
descriptor list of its L1 pages (`nixl_impl.py`, `register_memory_region`
and `_handle_msg`), and a peer address is a page index into that list.

The change lets a context advertise more regions. The handshake then sends
the pages of every advertised region laid end to end, L1 first:

```text
advertised pages:  [ L1: pages 0 .. n1-1 ][ region r: pages n1 .. n1+n2-1 ]
peer address of an object at offset o in region r:
    offset = n1 * align + o
```

- The message types (`MemRegReq`, `MemRegResp`) are unchanged; only the
  descriptor list is longer.
- A client still prepares one remote descriptor-list handle per peer.
- `addresses_to_indices` still works on the borrower: `offset // align` is
  the page index in the advertised list.

### P2P controller

At startup, after the transfer channel is initialized:

1. Register the main L1 as today (the first local DRAM L1 in placement order).
2. For each other L1 whose `get_l1_memory_desc()` is not None, call
   `register_memory_region(..., peer_readable=True)`. Record
   `l1_manager_id -> region`.
3. If the context raises `NotImplementedError` (Mooncake), log once and keep
   serving the main L1 only.

All of this happens before the poll thread registers this instance with the
coordinator, so no peer can connect before every region is advertised.

On a peer lookup:

- `_build_addresses` takes each key's owner from `PrefetchResult.l1_owners`
  and its region from the startup map. It builds the address with
  `get_transfer_channel_address(..., region=region)`, instead of assuming the
  main L1.
- A key whose owner L1 was not advertised gets an invalid address, and its
  read lock is released.
- `unsafe_read` and `finish_read` receive the real owners, not the main L1's
  id for every key.

The lookup's L1 filter stays DRAM/LOCAL. It already matches both L1s, and the
owners now make the addresses right.

## Borrower side

### Lookup: a peer tail stage

Today `_lock_unfull_chunk` (`lookup.py`) runs after the full-chunk prefetch
completes. It probes candidate tail end points longest first, L1 only, and
assumes each probe completes on submit. The change:

1. Run the local L1 probe first, unchanged. A local hit returns as today with
   no extra latency.
2. On a local miss, submit one prefetch for all candidate tail keys:
   - `allowed_l2_memory_tags={DRAM/REMOTE}`: the tags both peer adapters
     report, so slow L2 backends are never asked;
   - `fetching_policy="full"`: keep every tail found, gaps allowed.

   Without a peer adapter it asks no adapter and completes as a miss: at
   once when no L2 adapter is attached, otherwise on the prefetch
   controller's next cycle.
3. The prefetch job keeps this second handle, and `query_prefetch_status`
   reports pending until it finishes. Pending is already part of that
   contract for L2 prefetches.
4. When it finishes, keep the longest tail that hit and release the others'
   locks with `finish_read` and their owners. A peer usually holds one
   candidate: the tail at its own prompt's end. So one round trip normally
   loads one object.
5. Its owners join the session's owner map, as local tail owners do today,
   so the retrieve and `free_lookup_locks` release it on the right L1.
6. `abandon_prefetch_task` on the job also abandons the tail stage.
7. A tail loaded from a peer counts as an L2 hit in
   `MP_LOOKUP_PREFETCH_END`, not an L1 hit.

### Where a peer tail lands

- **L1 mode:** prefetch reserves the destination in the peer adapter's
  affinity L1, the main L1, which is registered with the transfer channel.
  The retrieve reads it by owner as usual. The tail follows the main L1's
  eviction policy instead of the unfull-chunk L1's FIFO. That is the same
  placement as on a server without an unfull-chunk L1.
- **GDR mode:** prefetch reserves a placeholder in the shadow L1. At retrieve,
  `NicDmaContext` reads the object into GPU staging sized from the unfull
  layout (`get_unfull_chunk_staging_buffer`), then scatters it. The
  `transfer_unfull_chunk` docstring still says peer-owned objects raise
  `NotImplementedError`, but no code does; it is fixed with a GPU test.

`is_l1_only` keeps its meaning: never stored to L2. Peers may still read
these objects from the owner's L1.

## Compatibility

- Main-L1 offsets, the handshake message types and the P2P RPC shapes do not
  change. An old borrower talking to a new owner still reads full chunks
  correctly, and never asks for tails.
- A new borrower talking to an old owner asks for tails and gets invalid
  addresses for them: a miss, so the tail is recomputed.
- The required configuration is still the same LMCache version on all peers.

## Interface changes

1. A keyword-only argument on `TransferChannelContext.register_memory_region`
   (`lmcache/v1/distributed/transfer_channel/abstract.py`):

   ```python
   def register_memory_region(
       self,
       ptr: int,
       size: int,
       device_id: int | None = None,
       *,
       peer_readable: bool = False,
   ) -> int:
   ```

   - `peer_readable=True` lets peers that connect afterwards read the host
     region; its pages follow L1's and earlier peer-readable regions' in the
     handshake's descriptor list.
   - `get_transfer_channel_address(..., region=id)` then returns the
     addresses a peer reads it at, so it is not a `local_region` read target.
     Borrowers read into their main L1 or GPU staging.
   - A peer-readable region must be host memory (`ValueError` otherwise), and
     `deregister_memory_region` refuses it, as it refuses L1.
   - Why an argument and not a new method: L1 is already registered through
     this method and is the first peer-readable region, so readability is a
     property of a registration. Mooncake keeps raising `NotImplementedError`
     for any extra region.

2. No other public change:
   - no `StorageManager` method (owners come from `PrefetchResult.l1_owners`);
   - no new `TransferChannelAddress` field;
   - no new RPC.

## PR plan

1. **Transfer channel:** `register_memory_region(..., peer_readable=True)`
   and the advertised-space handshake for NIXL. CPU tests use a NIXL fake: the descriptor list order,
   offsets for the second region, main-L1 offsets unchanged.
2. **Owner:** the P2P controller advertises extra L1s and builds addresses by
   owner. An end-to-end CPU test uses a real `StorageManager` with an
   unfull-chunk L1: a tail is locked and gets an address in the second
   region; full chunks are unchanged.
3. **Borrower:** the peer tail stage in `LookupModule`, with the abandon and
   free paths and hit counters. CPU tests use a fake peer adapter: local hit,
   peer hit, peer miss, abandon while pending.
4. **GDR:** validate the tail retrieve on a GPU server in both load modes,
   and fix the stale `transfer_unfull_chunk` docstring.
