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
 │ header │ chunk A │ chunk B │ ...     │ │ header │ its own chunks         │
 └────────────▲─────────────────────────┘ └─────────────────────────────────┘
              │ view (no copy)
 borrower: CXL shadow L1 ── MappedBorrowedMemoryObj ──► GPU DMA ──► GPU
 owner:    read lock held until the borrower's last reader finished
```

`--p2p-load-mode cxl` turns it on: the server adds a CXL shadow L1, registers
its slab's descriptor with the coordinator, and the P2P controller adds one
adapter per server of the same pool ([`CxlPoolPeering`](#discovery)).

## How a chunk is borrowed

| Step | Who | What happens |
|---|---|---|
| lookup | owner | read-locks the chunk, answers its offset in the slab's payload (an ordinary `TransferChannelAddress`) |
| lookup result | adapter | keeps a reservation per hit while the slab header is still the advertised one; otherwise refuses every hit and unlocks it at once |
| load | adapter | binds the shadow L1's placeholder to a view of the mapped slab and to the reservation, now its lease |
| retrieve | GPU DMA | copies from the view like any host-memory object (direct copy or native plan) |
| last reader done | shadow L1 | frees the view, which ends the lease and sends the owner's unlock |

The lease bookkeeping, the unlock batching and the close rules are
`BorrowingPeerL2AdapterBase`'s, shared with the GDR adapter
([`gdr_peer_l2_adapter.md`](gdr_peer_l2_adapter.md)). This class adds two
things:

```python
def _register_peer_region(self):          # map and GPU-register the peer's slab
    self._mapping = CxlPeerMapping(config.local_device_path, config.peer_arena)

def _bind_borrowed_object(self, obj, address, lease):
    is_valid, on_release = lease
    obj.bind_view(
        (lambda: is_valid() and self._mapping.is_current(), on_release),
        view=self._mapping.view(address.offset, address.size), ...)
```

## Why GPU DMA

The engine of an object comes from the memory tags of the L1 that holds it
([`../../multiprocess/multi_l1_transfer.md`](../../multiprocess/multi_l1_transfer.md)).
The adapter wants `((CXL, SHADOW),)`, so its objects land in the CXL shadow
L1, and `(CXL, SHADOW)` selects GPU DMA: the bytes have a host pointer. The
CXL shadow stages `MappedBorrowedMemoryObj` placeholders, whose tensor
accessors return the bound view; a DRAM shadow's `BorrowedMemoryObj` has no
local bytes and is read over the transport.

## When a view stops being valid

| Event | Effect |
|---|---|
| less than `read_window_s` (default 5 s) left before the owner's read TTL | `is_valid()` turns False, so no new copy starts; a copy already queued has that long to run |
| owner closes or restarts | it clears or replaces the slab header, `is_current()` turns False, every view is invalid at once |
| view released after the owner's TTL | no unlock is sent: the TTL covered it, and a late unlock could release a newer borrow |
| adapter closed under a live lease | refused with `RuntimeError`; a tensor a reader still holds refuses with `BufferError`. Both are retried |
| storage manager closes | shadow L1s close first, which ends every lease, then the adapters |

The descriptor reaches the borrower once, with the adapter's config; lookups
carry plain offsets. One adapter maps one peer slab, so an offset needs no
slab name, and a restart is caught by the header check, not by the address.

## Configuration

```python
CxlPeerL2AdapterConfig(
    peer_mq_server_url="grpc://peer:5555",   # lookup and unlock endpoint
    local_device_path="/dev/dax0.0",         # this host's path to the pool
    local_arena=...,                         # this host's slab descriptor
    peer_arena=...,                          # the peer's, from its registration
    read_ttl_s=300, read_window_s=5,
)
```

The peer must be another slab of the same pool: a different `pool_id` or
overlapping ranges are rejected. The slab identity is described in
[`../memory_manager/device-dax-l1.md`](../memory_manager/device-dax-l1.md).

## Discovery

The P2P controller is the same for every load mode; what differs is the
mode's `P2PPeering` (`lmcache/v1/multiprocess/modules/p2p_peering.py`). For
`cxl` it is `CxlPoolPeering` (`modules/cxl_peering.py`):

| Peering step | cxl |
|---|---|
| served L1 | `(CXL, LOCAL)`: the slab |
| registration metadata | `lmcache.cxl.arena`: the slab's descriptor as JSON |
| which peers | a registered descriptor of the same `pool_id` |
| adapter | `CxlPeerL2AdapterConfig` with the local and the peer's descriptor |
| lookup hit | `TransferChannelAddress(offset in the payload, size)` |
| transfer channel | none; `--p2p-advertise-url` is not needed |

```text
owner:    register {lmcache.cxl.arena: <descriptor>} ──► coordinator
borrower: GET /instances ──► same pool? ──► add cxl_peer adapter (maps the slab)
```

## Tests

`tests/v1/distributed/l2_adapters/cxl_peer/` runs an owner and a borrower on
two slabs of one file-backed pool; `tests/v1/multiprocess/test_cxl_p2p.py`
does the same with two real P2P controllers, from discovery to a borrowed
read. Not covered there: GPU registration of the
peer mapping and the copy into GPU memory, which need a real Device-DAX
device and a GPU.
