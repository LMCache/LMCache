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
   maps the read's `succeeded_mask` to a `Bitmap`.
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

On the owner, `P2P_LOOKUP_AND_LOCK` drops finished lookups older than
`--p2p-lookup-timeout` that the requester never queried, scanning at most once
per timeout. Their read locks are
left to expire by TTL; a late query gets `None` and counts as a miss.

## Lookup skipping (`--p2p-lookup-skip`)

Experimental. Without it, a server learns whether a peer holds a key only
by asking: every L1 miss sends a lookup to every peer on the request's
critical path, and most of those lookups miss. With `--p2p-lookup-skip`,
each server lists the chunk hashes its peer-served L1 holds and polls every
peer's list in the background, so a request asks only the peers that may
hold a missing key. Lookups to peers that cannot hold a missing key leave
the request path; what remains on it is the hint check and the lookups to
peers that may hold one. The added background cost does not grow with the
request rate: (N - 1) polls per server per poll cycle.

```
server B: L1 manager --listener--> L1KeyLog (per-hash counts + change log)
                                       |  P2PReadL1Keys(epoch=E, since=S)
server A: p2p-l1-keys thread (1 s) <---+  snapshot, or adds/removes since S
          one poll per peer, in parallel; PeerL1Keys.view = (sorted uint64, polled_at)
          prefetch controller: L1 miss -> adapter.may_hold(missing keys)?
                                          no -> skip peer, yes -> lookup RPC
```

**Serving (`l1_key_log.py`).** The P2P controller registers an `L1KeyLog` as
a listener of the local DRAM L1, the one peer lookups read. Listeners run
synchronously inside the L1 manager's critical section and are never
dropped, unlike the observability event bus, so the log loses no change it is told of: a key
becomes listed when `finish_write` or `finish_write_and_reserve_read` makes
it resident and leaves when L1 deletes it. A delete of a key that was never
resident (a discarded reservation, a temporary from `finish_write`) is
ignored. Objects of several TP ranks or object groups share a chunk hash, so
the log counts resident objects per 64-bit hash (BLAKE2b of the chunk hash,
`peer_l1_keys.l1_key_hash`) and logs only a hash's first arrival and last
departure. The change log keeps the last 65,536 changes (about a minute at
1,000 per second). The `P2PReadL1Keys` RPC, on the P2P RPC port that peers
already reach for lookups, returns what changed since the poller's `seq`, each hash once with its latest state, or a snapshot when
the epoch differs (the server restarted), the poller is outside the log, or
the changes would outnumber the hashes held. The answer carries the
server's instance id. Under the log's lock the read only copies (a dict's
keys or a deque tail, in C), so a poll holds up an L1 write for at most that
copy. The log only sees changes after it attaches; if L1 already holds
objects then, the server serves no log (`served` is false) rather than hide
them.

**Polling (`p2p_controller.py`, `peer_l1_keys.py`).** A thread polls every
peer every `--p2p-lookup-skip-interval` seconds (default 1) at the
peer's P2P RPC port, over a client channel of its own (on the peer, polls
and lookups share the P2P server's handler threads). It sends every poll before awaiting any answer and waits at
most half the interval in all; the next cycle starts an interval after this
one ends, so a slow peer delays every peer's next poll by up to the half
interval it is waited for, plus the time the cycle spends sending polls and
applying answers. A peer has at most one poll in flight: while one is unanswered the
peer is not polled again, and an answer arriving after the cycle stopped
waiting is applied by the next cycle with the cursor and send time of its
poll, so a slow first snapshot is used once it arrives instead of being
asked for again. A poll that fails (the peer is unreachable, the RPC
deadline of 3 s passes, or the answer does not fit the cursor) drops the
peer's set at once. An answer applies only if the poller's copy is still at the cursor
the poll was sent from. Each answer builds a new sorted `uint64` array (`np.delete` /
`np.insert` at `searchsorted` positions, O(K) memmove) and replaces
`PeerL1Keys.view` whole, so the prefetch thread reads a complete set and
the time the confirming poll was sent, without a lock. Before submitting
lookups, the prefetch controller calls `may_hold(keys)` on every eligible
adapter whose `has_lookup_hint()` is true, with the keys local L1 does not
hold (an adapter without a hint costs one `has_lookup_hint()` call); `PeerL2AdapterBase` answers
`False` only when the set holds none of them. The key list is hashed once
for all peers; each peer then costs one `searchsorted`. The prefetch
controller's status reports `lookups_checked_by_hint` and
`lookups_skipped_by_hint`, and the P2P controller's status reports
`p2p_l1_key_polls` (answers applied), `p2p_l1_key_snapshots` (of them,
full snapshots) and `p2p_l1_key_poll_misses`, so an operator sees whether
skipping works and what it costs. A miss is counted per peer and cycle in
which the peer's set was not refreshed: a poll that failed, or one still
unanswered at the cycle's deadline. One poll that stays unanswered for
three cycles is three misses, and if it is answered later it is also one
applied answer, so misses count stale cycles, not RPCs.

Why skipping rather than a cheaper miss lookup: a faster lookup (a shorter
`--periodic-notifier-interval-ms`, one RPC instead of two) lowers the price
of each miss but still sends one per peer per L1 miss and waits for the
slowest peer. The two compose: peers the hint cannot rule out are still
asked, and a cheaper lookup speeds those up.

Why peers serve their own lists rather than the coordinator: the
coordinator would hold every server's hashes and fold changes for every
poller, so its memory and lock time grow with the deployment, and a
coordinator restart sends every server a snapshot at once. Served by each
server, the cost stays with the data: a server lists only its own L1 and
answers one small poll per peer per interval.

Why the P2P RPC port rather than the HTTP frontend: peers already reach each
other there, with the same API key, while the HTTP frontend binds 127.0.0.1
by default and also carries administrative endpoints.

Why exact lists rather than a Bloom filter per peer: at about 1,000 changes
per second against 10^5 chunks, a delta is about 1 % of a snapshot, and an
evicted key leaves the poller's set at the next poll. A filter must be
resent whole to drop evictions, and its false positives compound over the
up to 512 keys of a long prompt.

Cost per server at 32 servers with 10^5 chunks each (microbenchmark, one
core): the sets of 31 peers take 31 x 10^5 x 8 B = 25 MB, and `may_hold`
over all 31 takes about 0.1 ms for 64 missing keys and 0.6 ms for 512,
hashing included. The log takes 42 B per resident object plus 88 B per
distinct chunk hash, plus at most a few MB of change log, and adds about
1 us per stored key to the L1 critical section. A poll after 1,000 changes
takes about 0.1 ms to read and 0.2 ms to apply, and moves 8 bytes per
changed hash; a snapshot of 10^5 hashes takes about 2 ms each side, of
which about 0.6 ms copies the hash table under the log's lock, where L1
callbacks wait. Snapshots go out only on a poller's first poll, after a
restart, or after a poller missed more changes than the log keeps (65,536)
or than a snapshot would carry.

Under load, with L1 storing and evicting 16 keys every millisecond and 31
peer threads reading the log in the same process: the L1 callback stays at
p99 about 45 us with 10^5 chunks, whether the peers read deltas every second
or all take a snapshot at the same moment every second. Snapshots of 10^6
chunks taken by 31 peers at once hold the GIL long enough to delay L1 writes
by up to about 0.5 s; that needs a server holding 10^6 chunks while every
peer asks it for a snapshot together (all peers restarting, or all missing
more than 65,536 changes). A server that restarts starts with an empty L1,
so its own snapshots are small. The server does not rate-limit polls; the
poller sends at most one per peer per interval.

The set is a hint and fails open:

- A peer with no usable set gets every lookup: before the first poll,
  after a poll fails with an RPC error or passes its 3 s deadline, an unserved answer (the peer runs
  without the flag), an answer that does not apply (the next poll asks for
  a snapshot) or an answer from another instance (a reused address), and
  when no poll has succeeded for 2 x `--p2p-lookup-skip-interval`, which
  covers a peer that stops answering. The controller logs once per failing
  peer.
- A false positive (two chunk hashes sharing a 64-bit hash, or keys that
  differ only in model, rank or object group) costs the lookup that would
  have been sent anyway.
- A false negative costs a hit: a key stored on a peer after the last poll
  was sent is missing from the set for up to 2 x the interval (2 s by
  default), so a request in that window recomputes it. Objects L1 stores as
  temporary through `finish_write` (unfull chunks with
  `lmcache.temporary_unfull_chunk`) are never listed: L1 deletes one after
  its first read, so a peer reading it would take it from the request it
  was staged for.

The server refuses `--p2p-lookup-skip` without P2P, and with
`--enable-p2p-write`: a writer stores a key into a peer instead of keeping
it, and multi-turn reuse often comes within seconds, inside the window
above, so the writer would skip the peer that holds exactly the keys it
moved.

The design targets deployments of up to a few tens of servers per
coordinator: every server holds every peer's set and polls every peer.
Larger deployments would ask an index for a key's holders instead of
replicating sets.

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
requester (P2PL2Adapter)                      peer (P2PController + L1)
  submit_store_task
    P2P_RESERVE_WRITE(keys, layout)  ───────►  reserve one buffer per key
                                     ◄───────  one address per key
  transfer-channel submit_write      ═══════►  bytes land in the buffers
    P2P_FINISH_WRITE(keys, written)  ───────►  commit written, drop the rest
                                     ◄───────  one committed flag per key
  pop_completed_store_tasks → result
```

- `P2P_RESERVE_WRITE` returns exactly one address per key, in request order.
  A valid address is a buffer of the layout's size, invisible to readers
  until committed. An invalid address means nothing was reserved for that
  key: the peer's L1 is out of memory, the key is already resident there, or
  another peer write of the key is in progress.
- `P2P_FINISH_WRITE` takes the keys that got a valid address with one
  `succeeded` flag each. `True` commits the buffer, `False` discards it. It
  returns one `committed` flag per key, in request order: `True` only when the
  key was committed and is therefore resident on the peer, so always `False`
  for a key passed with `False`, and `False` for a key whose reservation was
  gone.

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
| Deadline passed | `pop_completed_store_tasks` on a pulse | the store fails |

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

**Success means every key of the task is resident on the peer.** A store
policy may delete the local copies after a successful store, so a task where
the peer reserved, received or committed only some keys is a failure
(`L2StoreResult(False, 0)`), and the local copies stay. The peer still keeps
the keys that were written and committed.

| Failure | Requester | Peer |
|---|---|---|
| Peer L1 full | invalid addresses, task fails | nothing reserved; counted in `l1.allocation.failed` with `during="p2p_store"` |
| Key already resident or being written on the peer | invalid address, task fails | untouched |
| Reserve request lost, rejected, or peer too old to know it | task fails on the request failure or at the deadline; buffers from an answer that arrives later are handed back at once | buffers it reserved without the requester ever hearing of it (for example a request delivered after the requester dropped the peer) expire by the L1 write TTL |
| RDMA write fails for some keys | sends the mask, task fails | commits the written keys, frees the rest |
| Transfer not finished at the deadline | tells the peer to discard, task fails | frees the buffers |
| Requester dies mid-store | — | reservation expires by the L1 write TTL; eviction or the next writer of the key takes the buffer |
| Reservation gone before the commit | `committed=False`, task fails | nothing admitted |

One deadline, `store_timeout_s`, covers the whole task from submit. It must
stay below the peer's L1 write TTL (`--l1-write-ttl-seconds`, default 600 s),
or the peer may hand a buffer to another writer while this one still writes.

The peer keeps no state for a write: reserve, commit and discard are single
L1 calls under the writer tag `"p2p"`, and an unfinished reservation is
reclaimed by the L1 write TTL like any other abandoned write. A committed
object is an ordinary L1 object on the peer, so the peer's own store
controller offers it to the peer's L2 adapters.

Enable writes on only one side of a pair. With both sides writing, an object
one side stored and then dropped locally can be stored back by the other.

Known limitation: the transfer channel has no cancel, so a write still in
flight at the deadline can land after the peer freed the buffer. The load
path has the same exposure for the local buffer.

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
