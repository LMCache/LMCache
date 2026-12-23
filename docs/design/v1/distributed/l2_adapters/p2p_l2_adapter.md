# P2P L2 Adapter

`lmcache/v1/distributed/l2_adapters/p2p_l2_adapter.py`

An L2 adapter that treats a **single peer cache server** as an L2 tier.
Instead of a storage backend, it looks up objects that are resident in the
peer's L1 and reads them from there. It is read-only by default; with
`write_enabled` it also stores objects into the peer's L1 (see *Store*). How
the bytes are read depends on the peer's L1:

- **DRAM L1:** `P2PL2Adapter` pulls them over the transfer channel (RDMA).
- **Device-DAX L1 on a CXL pool that both hosts map:** the bytes are already
  addressable from this host, so a `PeerL2AdapterBase` subclass can read them
  in place without a network copy.

One adapter instance is created per connected peer; the peer discovery
and the dynamic add/remove that wire these into the storage manager are owned
by separate PRs (the P2P controller and the runtime `add_l2_adapter`
interface).

See the Confluence design *LMCache MP P2P design → P2P L2 adapter design* for
the full system context.

## What it talks to

| Dependency | Used for |
|---|---|
| `P2PClient` → peer's P2P controller | lookup-and-lock, query, unlock, reserve-write and finish-write RPCs over gRPC |
| `TransferChannelContext` / `TransferChannelClient` | translating local L1 addresses + reading and writing the peer's L1 |
| `PeriodicEventNotifier` | pulsing the lookup / load event fds, and the store fd when writes are enabled (see below) |

## Class layout

```
PeerL2AdapterBase             lookup/unlock RPCs, event fds, no-op stores, close
├── P2PL2Adapter              import the peer region; RDMA load and, when enabled,
│                             RDMA store over the transfer channel
└── BorrowingPeerL2AdapterBase  keep the owner's lock as a lease; no copy
    └── GdrPeerL2Adapter      see [gdr_peer_l2_adapter.md](gdr_peer_l2_adapter.md)
```

The base holds the RPC control plane so another way of reading a peer can
reuse it. Subclasses implement three protected hooks and may override a
fourth:

| Hook | When | On failure |
|---|---|---|
| `_register_peer_region()` | once, inside the base constructor | everything acquired before it is released |
| `_unregister_peer_region()` | first step of `close()` | adapter stays open, `close()` can be retried |
| `_process_lookup_result(keys, addresses)` | per completed lookup; returns the hit bitmap | |
| `_stores_need_polling()` (optional, default `False`) | once, inside the base constructor; `True` adds the store fd to the pulsed fds | |

Because the region hook runs inside the base constructor, a subclass sets the
state its hook needs before `super().__init__()` and acquires nothing after it.

`_process_lookup_result` is a hook rather than inline code in
`query_lookup_and_lock_result` because the read strategy decides what a hit
means, while the polling, timeout and failure handling around it stay shared:

| Strategy | What `_process_lookup_result` does with a hit |
|---|---|
| Copy (`P2PL2Adapter`) | records the address; a later load copies the bytes into local L1 |
| Borrow (`BorrowingPeerL2AdapterBase`) | keeps the reservation; the load binds it into the shadow L1's placeholder; no copy, no local capacity |

`BorrowingPeerL2AdapterBase` wants a `SHADOW` L1. Its `submit_load_task`
binds each placeholder to the key's reservation through the
`_bind_borrowed_object` hook, and `close` refuses while a lease is live. See
[gdr_peer_l2_adapter.md](gdr_peer_l2_adapter.md).

## Lifecycle

```
lookup-and-lock  → query (addresses)  → load (RDMA read)  → unlock
```

1. **lookup-and-lock** — send `P2P_LOOKUP_AND_LOCK([keys, group_layout_descs])` to the
   peer; it read-locks every L1-resident key (sparse; gaps allowed) and
   returns a task id.
2. **query** — `P2P_QUERY_LOOKUP_RESULTS(task_id)`, sent as soon as the
   lookup is acknowledged; once ready the peer returns one
   `TransferChannelAddress` per key (invalid offset for keys it did not
   lock). The adapter stashes the valid addresses keyed by `ObjectKey` and
   reports a found/not-found `Bitmap` to the prefetch controller.
3. **load** — for the found keys, translate the local destination objects'
   `(shm_offset, shm_byte_length)` into transfer-channel addresses, pair them
   with the stashed remote addresses, and issue `submit_read`. `query_load_result`
   maps the read's `succeeded_mask` to a `Bitmap`, and adds the successful
   objects and their payload size (`shm_byte_length`) to the adapter's
   `loaded_objects` and `loaded_bytes` in `report_status`. Only results it
   reports as successful count: a load that times out, fails, or is never
   polled adds nothing. The counters live as long as the adapter.
4. **unlock** — `P2P_UNLOCK_OBJECTS([keys])` releases the peer's read locks and
   drops the stashed addresses. Fire-and-forget: the result future is not awaited.
   An address stays until every lookup that hit its key has been unlocked.

`group_layout_descs` (one `MemoryLayoutDesc` per object group) is the advisory
hint added to the L2 lookup interface; the P2P adapter forwards the real
descriptors verbatim so the peer can size objects.

## Completion signaling

The lookup is driven by RPC completions, not by polling. The lookup and query
RPC futures run a done-callback on the gRPC channel's thread (or on the
sending thread when the call is already done):

```
submit_lookup_and_lock_task ──► P2P_LOOKUP_AND_LOCK ──ack──► P2P_QUERY_LOOKUP_RESULTS
  (returns at once)                                              │ addresses
                                                                 ▼
                                     store addresses, signal the lookup event fd
```

`submit_lookup_and_lock_task` returns immediately, so the prefetch loop never
blocks on a peer, and a completed lookup is picked up on the next prefetch-loop
wakeup instead of the next periodic pulse (one pulse is up to
`--periodic-notifier-interval-ms`, 5 ms by default). The lookup task state is
shared with those callbacks and guarded by a lock. Failures stay bounded:

- an ack that does not arrive within ~3 s, or a failed ack, is a miss;
- an unanswered result query is not sent again: a gRPC call fails once the
  connection is seen to drop, and a copy of one stuck behind an unready
  channel or a silent peer would wait the same way;
- a failed query is retried once, and a second failure is a miss;
- the lookup deadline (`lookup_timeout_s`) still bounds the whole lookup;
- a lookup acknowledgement that fails because the peer is down
  (`UNAVAILABLE` or `CANCELLED`) or past the ~3 s lookup RPC deadline (a
  frozen peer) marks the peer unhealthy (`_PeerHealth`); other ack errors
  are only a miss. While marked, lookups to the peer are a miss at once,
  without an RPC, and the first of them sends a probe that no request waits
  on: a lookup of no keys. It locks nothing, so it waits for a connection
  with the ~3 s deadline, and a peer that is down is probed at most once per
  deadline. An acknowledged probe clears the mark. Trade-off: a peer that acks lookups but
  never answers their queries is not marked, and each lookup to it waits
  `lookup_timeout_s`.

The lookup RPC fails fast instead of waiting for a connection and has the
~3 s deadline, so lookups no longer pile up behind a peer that is down:
waiting for a connection, they were all sent, and read-locked their keys
until the peer's read TTL, when the peer came back. The query still waits
for a connection and has no deadline: it is only sent after the peer acked,
so a short connection drop delays it instead of losing the result, and the
peer hands a result out once, so a reply after a deadline would be lost
with its read locks.
The deadline does not stop a peer from running a lookup that it received in
time but handled after the deadline (for example while its handler threads
were busy): the requester has dropped it by then, so its read locks last
until the TTL.

The transfer-channel read exposes no completion fd: the RDMA read completes
inside the transfer engine. So the adapter also registers its lookup and load
event fds with the `PeriodicEventNotifier` singleton, which pulses them every
few milliseconds. Each pulse drives the prefetch controller to re-poll
`query_load_result` (and a lookup whose result was not ready yet). With writes
disabled the store fd is not pulsed; the no-op store signals it directly on
submit. With writes enabled the store fd is pulsed too, so the store controller
keeps calling `pop_completed_store_tasks` to notice finished transfers and
expired stores (see *Store* below).

## Timeouts

P2P is error-prone, so both queries are bounded by a per-task deadline
(`lookup_timeout_s` / `load_timeout_s`). A lookup past its deadline returns an
all-zero `Bitmap` (treated as a miss) unless its result already arrived, in
which case the result is used so the peer's read locks are released normally
(a reply arriving after the expiring poll is dropped, and those locks expire
with the peer's lock TTL). The same holds whenever the peer may have locked
keys the requester never learns: an ack that lands after its deadline, or a
lookup whose result query failed twice. The requester cannot unlock keys it
does not know were locked, so those locks also expire by TTL. A load past its deadline returns an all-zero
`Bitmap` (treated as a failure). The prefetch controller then trims
those keys as if the peer never had them.

A load or store past its deadline is reported as failed only once the transfer
channel says its transfer ended. Until then the transfer can still write its
destination, which the prefetch controller (load) or the peer (store) reuses
once told of the failure. Cancelling does not help: nixl 1.5.2
confirmed a cancel at once, over both RDMA and TCP, while most of the data
still landed afterwards. The price is a later report when the peer is stuck.
In a test that killed the peer process in mid-read, the transfer ended with an
error after 16 s over RDMA and at once over TCP; a peer that is frozen but
keeps its TCP connection open holds the load until it resumes or the
connection breaks. An adapter with such a transfer does not drain, so removing
that peer waits as well. The wait is not protected without limit: the buffers
can still be reclaimed once their L1 lock TTLs lapse.

On the owner, `P2P_LOOKUP_AND_LOCK` drops finished lookups older than
`--p2p-lookup-timeout` that the requester never queried, scanning at most once
per timeout. Their read locks are
left to expire by TTL; a late query gets `None` and counts as a miss.

## Store

### Writes disabled (default)

The store controller tracks every task it submits — and the L1 read locks it
reserved for that task — until the result is popped. So rather than drop
store tasks, `submit_store_task` records a 0-byte success and signals the
store fd immediately, and `pop_completed_store_tasks` returns it; the
controller then finalizes its bookkeeping and releases the read locks instead
of leaking them. No data is moved and no bytes are accounted.

### Writes enabled (`write_enabled`)

A store pushes the objects into the peer's L1, which makes the peer an
extension of this server's DRAM (for example a headless peer with no
inference engine). It takes two RPCs around one RDMA write:

```
requester (P2PL2Adapter)                      peer (P2PController + StorageManager)
  submit_store_task
    P2P_RESERVE_WRITE(keys, layout)  ───────►  reserve one buffer per key
                                     ◄───────  one address per key
  transfer-channel submit_write      ═══════►  bytes land in the buffers
    P2P_FINISH_WRITE(keys, written)  ───────►  commit written, drop the rest
                                     ◄───────  one committed flag per key
  pop_completed_store_tasks → result
```

The peer's controller goes through its `StorageManager` like any other
writer: `reserve_write(keys, layout, allowed_l1_memory_tags={local DRAM})` reserves in
the local DRAM L1, the one registered with the transfer channel, and
`finish_write` / `abort_write` commit or discard. All three calls pass the
writer tag `"p2p"`, which keeps peer writes apart from the peer's own engine
stores. A peer write and a local store of the same key each get a buffer, the
first commit admits the key and the later one drops its copy. A commit that
arrives after its reservation expired finds nothing under `"p2p"`, so it never
admits or frees the buffer of a local store that reserved the key since.

- `P2P_RESERVE_WRITE` returns exactly one address per key, in request order.
  A valid address is a buffer of the layout's size, invisible to readers
  until committed. An invalid address means nothing was reserved for that
  key: the peer's L1 is out of memory, the key is already resident there, or
  another peer write of the key is in progress.
- `P2P_FINISH_WRITE` takes the keys that got a valid address with one
  `succeeded` flag each. `True` commits the buffer, `False` discards it. It
  returns one `committed` flag per key, in request order, equal to the
  `succeeded` flag: the storage manager's `finish_write` reports no per-key
  result, so a key whose reservation was already gone (expired with the
  peer's L1 write TTL, or force-deleted) is not detected and is still
  reported `True`. While the requester's `store_timeout_s` stays below the
  peer's L1 write TTL (server defaults: `--p2p-store-timeout` 30 s,
  `--l1-write-ttl-seconds` 600 s), a reservation does not expire before its
  store commits: a store past its deadline is discarded, not committed.

**Nothing waits.** The store controller's loop is one thread shared by every
L2 adapter, so a slow or dead peer must not stall stores to other tiers.
`submit_store_task` only sends the reserve request and
`pop_completed_store_tasks` only queries state. What moves a store from one
step to the next:

```
RESERVING ──► WRITING ──► COMMITTING ──► success
    │            │             │
    └────────────┴─────────────┴──────► failure
```

| Step done | Noticed by | What happens |
|---|---|---|
| Reservation answered | the request's done-callback (`MessagingFuture.add_done_callback`), on the request client's receive thread | the transfer is submitted right there |
| Transfer finished | `pop_completed_store_tasks` on a store-fd pulse (`query_status`; the transfer channel has no completion callback) | the commit request is sent |
| Commit answered | the request's done-callback | it signals the store fd, so the store loop pops the result at once |
| Deadline passed | `pop_completed_store_tasks` on a pulse | the store fails; a transfer still running is waited for first |

Because the reservation's callback runs on the receive thread while the store
loop polls, the store bookkeeping is guarded by one lock. A callback for a
store that already failed does not start a transfer. If it is the reservation
answer that arrives after the store's deadline, the adapter immediately asks
the peer to discard the buffers it reserved, so they do not stay reserved
until the peer's write TTL.

Why callbacks and not polling or waiting: the original store-path implementation
was measured across two nodes with about 1 GB per task (median per-task
latency):

| Object size × count | Poll every step on the 5 ms pulse | Wait for the reservation in `submit_store_task` | Callbacks |
|---|---|---|---|
| 64 MiB × 16 | 20.1 ms | 15.1 ms | 10.0 ms |
| 10 MiB × 100 | 19.7 ms | 14.6 ms | 14.5 ms |
| 1 MiB × 1000 | 59.3 ms | 65.5 ms | 55.0 ms |

Waiting in `submit_store_task` blocks the store loop for the RPC round trip,
which grows with the task (about 0.6 ms for 16 keys, 2.2 ms for 100, 18 ms
for 1000) and lasts the full wait timeout when the peer is down. With
callbacks `submit_store_task` returns in under 0.1 ms in every case; the
receive thread is busy for 0.25 ms (16 keys) to 2.4 ms (1000 keys) while it
submits the transfer.

These figures motivate the callback design; they predate the independent P2P
gRPC control service and are not current gRPC performance evidence.

**Success means every key of the task was written and committed on the
peer.** A store policy may delete the local copies after a successful store,
so a task where the peer reserved, received or committed only some keys is a
failure (`L2StoreResult(False, 0)`), and the local copies stay. The peer still
keeps the keys that were written and committed. The one gap is a reservation
lost before the commit (last row below): the task succeeds although the key
is not resident on the peer.

| Failure | Requester | Peer |
|---|---|---|
| Peer L1 full | invalid addresses, task fails | nothing reserved; counted in `l1.allocation.failed` with `during="l1_store"`, like any store into its L1 |
| Key already resident or being written on the peer | invalid address, task fails | untouched |
| Reserve request lost, rejected, or peer too old to know it | task fails on the request failure or at the deadline; buffers from an answer that arrives later are handed back at once | buffers it reserved without the requester ever hearing of it (for example a request delivered after the requester dropped the peer) expire by the L1 write TTL |
| RDMA write fails for some keys | sends the mask, task fails | commits the written keys, frees the rest |
| Transfer not finished at the deadline | waits for it to end, then tells the peer to discard, task fails | frees the buffers |
| Requester dies mid-store | — | reservation expires by the L1 write TTL; eviction or the next writer of the key takes the buffer |
| Reservation gone before the commit (write TTL shorter than the store, or a forced delete) | `committed=True`, task succeeds; a store policy may then drop the local copy, so the object is on neither node | nothing admitted |

One deadline, `store_timeout_s`, covers the whole task from submit. It must
stay below the peer's L1 write TTL (`--l1-write-ttl-seconds`, default 600 s),
or the peer may hand a buffer to another writer while this one still writes.
The `"p2p"` tag does not cover two requesters writing the same key: they share
it, so a late commit of the first can admit the buffer the second still writes.

The peer keeps no state for a write: reserve, commit and discard are single
`StorageManager` calls under the writer tag `"p2p"`, and an unfinished reservation is
reclaimed by the L1 write TTL like any other abandoned write. A committed
object is an ordinary L1 object on the peer, so the peer's own store
controller offers it to the peer's L2 adapters.

Enable writes on only one side of a pair. With both sides writing, an object
one side stored and then dropped locally can be stored back by the other.

A transfer still running at the deadline is waited for before the peer is told
to discard; see *Timeouts*.

### No eviction

The adapter is constructed with `max_capacity_bytes=0`, so
`supports_global_eviction` is `False`, `delete` is the inherited no-op, and
`get_usage` reports the (empty) base counters. Stores are not accounted
either: the adapter never learns when the peer evicts an object.

## Configuration

The adapter is built through the standard factory (`create_l2_adapter`), so the
storage manager owns its lifecycle. The config carries the peer's two URLs:

```json
{
  "type": "p2p",
  "peer_mq_server_url": "grpc://peer-host:9555",
  "peer_transfer_channel_server_url": "peer-host:7600",
  "lookup_timeout_s": 10.0,
  "load_timeout_s": 10.0,
  "write_enabled": false,
  "store_timeout_s": 10.0,
  "write_l1_usage_threshold": 0.7
}
```

`peer_mq_server_url` points to the peer's independent gRPC control service;
its port must match the peer's `--p2p-rpc-port` (9555 in this example).

`write_enabled`, `store_timeout_s` and `write_l1_usage_threshold` are optional
and default to the values shown. The adapter itself does not read
`write_l1_usage_threshold`; it is the local DRAM L1 usage from which the `p2p`
store policy sends objects to this adapter (see
[`storage_controllers/store_policy.md`](../storage_controllers/store_policy.md)).

The adapters the P2P controller creates for discovered peers take the three
values from the server's P2P flags: `--enable-p2p-write`,
`--p2p-store-timeout` and `--p2p-write-l1-usage-threshold`. Without
`--enable-p2p-write` they do not write.

## close()

`close()` calls `_unregister_peer_region()` first; for `P2PL2Adapter` that
removes the transfer-channel client. If it succeeds, `close()` marks the
adapter closed, unregisters the pulsed fds from the periodic notifier, and
closes the request client and the three event fds. Later calls are no-ops.
Stores still in flight are dropped; their reservations on the peer expire by
its L1 write TTL.

If `_unregister_peer_region()` raises, the adapter stays open with its
request client and fds, and `close()` can be called again.
`StorageManager.delete_l2_adapter` propagates the error and keeps the adapter
registered but inactive: it is excluded from `l2_adapters()`, status,
touches and the capacity topology, but still counts as the owner of any
device range it maps. Calling `delete_l2_adapter` again skips the drain and
retries the close.

The P2P controller logs a failed removal and does not retry;
`StorageManager.close()` closes every registered adapter again at shutdown;
if any of them fails, it leaves the L1 managers open, because that adapter
may still access L1 buffers.
Region access shared per peer, such as a transfer-channel client keyed by the
peer's URL, must not be re-acquired for that peer while a close-failed
adapter still holds it.
