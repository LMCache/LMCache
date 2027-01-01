# CXL Borrowing Peer Adapter (experimental)

`lmcache/v1/distributed/l2_adapters/cxl_peer_l2_adapter.py`

When two hosts map the same CXL pool, a peer's KV is already addressable
here. The adapter (`cxl_peer`) borrows it in place: the owner keeps its read
lock, and this host copies from its own mapping of the owner's slab into GPU
memory. Nothing is copied between hosts and no local L1 capacity is used.

```text
        shared CXL pool (one Device-DAX device, mapped by both hosts)
 ┌─────────── owner's slab ───────────┐ ┌──────── borrower's slab ────────┐
 └────────────▲───────────────────────┘ └─────────────────────────────────┘
              │ view (no copy)
 borrower: CXL shadow L1 ── BorrowedMemoryObj(view) ──► GPU DMA ──► GPU
 owner:    read lock held until the borrower's last reader finished
```

| Step | What happens |
|---|---|
| lookup | the owner read-locks the chunk and answers its offset in the slab |
| load | the shadow L1's placeholder is bound to a view of the mapped slab, with the lock as its lease |
| retrieve | `(CXL, SHADOW)` selects GPU DMA, which copies from the view |
| last reader done | the shadow L1 frees the view, which unlocks the owner's chunk |

Leases and unlock batching are `BorrowingPeerL2AdapterBase`'s, shared with
the [GDR adapter](gdr_peer_l2_adapter.md). This class maps the slab, with the
existing `SharedDevDaxRegion`, binds the views, and decides when the slab can
be unpinned.

## Interface changes

Both PRs (#7158 adds the adapter, #7181 turns it on) change these public
interfaces. They need a CODEOWNER's approval of the paths named
(`docs/coding_standards.md` Section 4.7). Nothing else public changes: the
`StorageManager`, L1 manager and L2 adapter interfaces stay as they are, and
the transfer engines pick GPU DMA from the existing memory tags.

New public classes, in `l2_adapters/cxl_peer_l2_adapter.py`:

| Class | Contract |
|---|---|
| `DevDaxSlab` | Frozen dataclass: what a server lends (`pool_id`, `offset`, `size`, `alignment`, `read_ttl_s`, `session_id`). `lent_by(config, pool_id)` builds it from the startup config of the lender's Device-DAX L1 (`MPCacheServerContext.devdax_l1_config`); `to_metadata()` and `from_metadata()` turn it into, and back from, coordinator registration metadata. |
| `CxlPeerL2AdapterConfig` | `PeerL2AdapterConfigBase` subclass registered as `cxl_peer`: the peer's RPC URL, this host's path of the pool device, the peer's `DevDaxSlab`, and the lookup timeout. |
| `CxlPeerL2Adapter` | `BorrowingPeerL2AdapterBase` subclass. It adds no public method. |

New public class in `multiprocess/plugin_modules/shared_devdax_controller.py`:
`SharedDevDaxController`, a `P2PController` subclass that adds no public
method. `PeerInstance` in `modules/p2p_controller.py` becomes public for it.

Changed public interfaces:

| Path | Change | Why |
|---|---|---|
| `memory_management.py` | `BorrowedMemoryObj.bind(lease, *, read_many=None, view=None, address, source)`: `read_many` becomes optional; `view` is the alternative. | A CXL borrow is bytes this host maps, not a read over a transport. |
| `memory_management.py` | `BorrowedMemoryObj.tensor`, `raw_tensor`, `get_tensor`, `byte_array`, `data_ptr` return the view's bytes when bound to one; unchanged otherwise. | GPU DMA copies a view like any host memory. |
| `l1_manager/shadow.py` | `ShadowL1Manager.finish_write_and_reserve_read`, same signature: a fresh view replaces a resident one that can no longer be read and takes over its read locks; the dead view is freed with the fresh one. | Otherwise one old reader of a dead view makes every new request for the key fail. |
| `mp_coordinator/registrar.py` | `register` and `keep_registered` take `metadata: dict[str, str] \| None = None`. | The coordinator already stores and lists instance metadata; a server publishes its slab there. |
| `multiprocess/engine_context.py` | `MPCacheServerContext.devdax_l1_config -> L1ManagerConfig \| None`: the startup config of the one Device-DAX L1. | `StorageManager.describe_l1_memory` does not name the device range a slab is. |
| `multiprocess/config.py` | `P2PConfig.load_mode` gains `cxl`, new field `cxl_pool_id`, and `enabled` is true in load mode cxl. CLI: `--p2p-load-mode cxl`, `--p2p-cxl-pool-id`. | Turns the mode on, with no `--p2p-advertise-url`. |
| `multiprocess/config.py` | `P2PConfig.shadow_l1_segment -> MemorySegment \| None`: the segment of the shadow L1 a load mode needs. In load mode cxl `MPServerConfig` adds the controller's module to `server_modules`. | The server starts both borrowing modes without naming either. |
| `multiprocess/engine_module.py`, `multiprocess/server.py` | New protocol `DiscoveryMetadataSource` (`discovery_metadata() -> dict[str, str]`); `MPCacheServer.discovery_metadata` merges it over the modules, and the HTTP server registers the result. | A module publishes to its peers without the HTTP server knowing what. |

Approval: pending.

## When a view stops being valid

- **Near the owner's read TTL**: `is_valid()` turns False 5 s
  (`READ_WINDOW_S`) before the lock may lapse, so a copy already queued has
  that long to finish.
- **Close**: the first attempt ends every lease for new reads. It is refused
  while objects are still borrowed, until `READ_WINDOW_S` later, so a copy
  already queued finishes before the slab is unpinned. A retry after that
  drops the views still left; only a reader that holds a tensor can refuse
  it. A storage manager that shuts down while a view is still held cannot
  close the adapter and leaves L1 open, as for any borrowing adapter; the
  owner's read TTL reclaims the lock.
- **Owner restart**: the owner registers a new `session_id` and its peers
  close the adapter, which ends the old leases. If it comes back under another
  instance id, the latest registration of a slab holds it: the old id's
  adapter closes at the same poll, although the coordinator still lists it.
  Until then a retrieve can copy
  bytes the new owner already overwrote; nothing in the pool itself marks the
  restart. Peer RPCs do not carry the session either. If the owner comes back
  on the same port, which needs a pinned `--p2p-rpc-port`, an unlock for an
  old borrow can release another reader's lock there, and a slab that moved
  is read at the wrong offset.

An older reader may still hold a view that can no longer be read. A new
request for the key then puts its fresh view in the shadow L1 instead, with
the older reader's lock. The old view is released with the fresh one, since a
copy from it may still be queued.

## Discovery

`--p2p-load-mode cxl` turns it on. The server adds a CXL shadow L1 and
registers its `DevDaxSlab` (pool, range, read TTL, a session id per process)
as coordinator metadata. `SharedDevDaxController`
(`multiprocess/plugin_modules/shared_devdax_controller.py`) replaces the P2P
controller, which it subclasses: it serves `(CXL, LOCAL)` instead of the DRAM
L1, starts no transfer channel, and connects each server of the same pool.

- **Disjoint slabs**: each server writes only its own slab and reads its
  peers'. Nothing here checks that the slabs are disjoint; the deployment
  hands out the ranges, as for any shared device.
- **Runtime growth**: only the primary arena is registered. A lookup hit in an
  arena added at runtime is a miss for the peer and is unlocked at once.
- **Refused removal**: the adapter no longer serves lookups, so the peer is
  not reported as connected. Every poll retries the removal, and a peer that
  is listed reconnects once it succeeds.
