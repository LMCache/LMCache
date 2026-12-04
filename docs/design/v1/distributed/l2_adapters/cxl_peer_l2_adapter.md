# CXL Borrowing Peer Adapter (experimental)

`lmcache/v1/distributed/l2_adapters/cxl_peer_l2_adapter.py`

When two hosts map the same CXL pool, a peer's KV is already addressable
here. The adapter (L2 adapter type `cxl_peer`) borrows it in place: the owner
keeps its read lock, and this host reads the bytes through its own mapping of
the owner's slab. Nothing is copied between hosts and no local L1 capacity is
used.

```text
          shared CXL pool (one Device-DAX device, mapped by both hosts)
 ┌──────────── owner's slab ────────────┐ ┌──────── borrower's slab ────────┐
 │ chunk A │ chunk B │ ...              │ │ its own chunks                  │
 └────────────▲─────────────────────────┘ └─────────────────────────────────┘
              │ view (no copy)
 borrower: CXL shadow L1 ── BorrowedMemoryObj (view) ──► GPU DMA ──► GPU
 owner:    read lock held until the borrower's last reader finished
```

**Status: nothing in the server creates this adapter yet.** The option that
turns it on, peer discovery and the shadow L1 the server adds for it follow.

## How a chunk is borrowed

| Step | Who | What happens |
|---|---|---|
| lookup | owner | read-locks the chunk, answers its offset in the slab's payload (an ordinary `TransferChannelAddress`) |
| lookup result | adapter | keeps a reservation per hit |
| load | adapter | binds the shadow L1's placeholder to a view of the mapped slab and to the reservation, now its lease; an offset that is no extent of the slab is a miss |
| retrieve | GPU DMA | copies from the view like any host-memory object (direct copy or native plan) |
| last reader done | shadow L1 | frees the view, which ends the lease and sends the owner's unlock |

The lease bookkeeping, the unlock batching and the close rules are
`BorrowingPeerL2AdapterBase`'s, shared with the GDR adapter
([`gdr_peer_l2_adapter.md`](gdr_peer_l2_adapter.md)). This class adds two
things:

```python
def _register_peer_region(self):          # map and GPU-register the peer's slab
    slab = config.peer_slab
    self._region = SharedDevDaxRegion(config.local_device_path,
                                      slab.offset, slab.size, slab.alignment)

def _bind_borrowed_object(self, obj, address, lease):
    view = self._region.view(address.offset, address.size, layout_of(obj))
    obj.bind_view(lease, view=view.raw_tensor, ...)
```

The mapping is the existing `SharedDevDaxRegion`
(`memory_manager/shared_devdax_region.py`), which also maps a memory
orchestrator's region; nothing in the owner's Device-DAX L1 changes. A slab
is a plain record, `DevDaxSlab(pool_id, offset, size, alignment, session_id)`.

## Why GPU DMA

The engine of an object comes from the memory tags of the L1 that holds it
([`../../multiprocess/multi_l1_transfer.md`](../../multiprocess/multi_l1_transfer.md)).
The adapter wants `((CXL, SHADOW),)`, so its objects land in the CXL shadow
L1, and `(CXL, SHADOW)` selects GPU DMA: the bytes have a host pointer. The
adapter binds each `BorrowedMemoryObj` placeholder with `bind_view`, so its
tensor accessors return the view; the GDR adapter binds the same class with
`bind`, and its objects have no local bytes.

## When a view stops being valid

| Event | Effect |
|---|---|
| less than `read_window_s` (default 5 s) left before the owner's read TTL | `is_valid()` turns False, so no new copy starts; a copy already queued has that long to run |
| owner restarts | it registers a new `session_id`; the P2P controller replaces this adapter at its next poll. Until then views bound before the restart stay valid, so a retrieve in that window can copy bytes the new owner already overwrote |
| view released after the owner's TTL | no unlock is sent: the TTL covered it, and a late unlock could release a newer borrow |
| adapter closed under a live lease | refused with `RuntimeError`; a tensor a reader still holds refuses with `BufferError`. Both are retried |
| storage manager closes | shadow L1s close first, which ends every lease, then the adapters |

The slab reaches the borrower once, with the adapter's config; lookups carry
plain offsets. One adapter maps one peer slab, so an offset needs no slab
name. Nothing is written into the pool: an owner restart is seen through its
registration, not through the mapped bytes.

## Configuration

```python
CxlPeerL2AdapterConfig(
    peer_mq_server_url="grpc://peer:5555",   # lookup and unlock endpoint
    local_device_path="/dev/dax0.0",         # this host's path to the pool
    local_slab=DevDaxSlab("pool0", 0, 64 << 30, 2 << 20, "<session>"),
    peer_slab=...,                           # the peer's, from its registration
    read_ttl_s=300, read_window_s=5,
)
```

The peer must be another slab of the same pool: a different `pool_id` or
overlapping ranges are rejected.

## Tests

`tests/v1/distributed/l2_adapters/cxl_peer/` runs an owner and a borrower on
two slabs of one file-backed pool. Not covered there: GPU registration of the
peer mapping and the copy into GPU memory, which need a real Device-DAX
device and a GPU.
