# MP-mode lookup state

`LMCacheMPSchedulerAdapter` turns each vLLM request's lookup into one
`LookupState` (`lmcache/integration/vllm/mp_lookup_state.py`). The object owns
the whole exchange with every LMCache server: LOOKUP, QUERY_PREFETCH_STATUS
until the prefetch finishes, aggregation of the per-server hits, and release of
tail locks the request will never retrieve. RPC completions drive it through
future done-callbacks, so a QUERY_PREFETCH_STATUS goes out the moment its
server acks, not one scheduler step later.

## Adapter surface

| Adapter call | `LookupState` call |
|---|---|
| `maybe_submit_lookup_request` | create, `submit()` (sends LOOKUP to every server) |
| `check_lookup_result` | `on_scheduler_check()`, then `get_result()` |
| `cleanup_lookup_result` | `close()` and forget the object |
| `end_session` | `drain()` before END_SESSION |

`on_scheduler_check()` returns the servers whose RPC passed its deadline; the
adapter marks them unhealthy. Health events and the per-request dict are
touched only on the scheduler thread.

## Per-server state machine

Each server runs its own chain; no server waits for another's ack.

```
 submit()                  ack (own server)                                    reply int
 ───────► LOOKUP_IN_FLIGHT ─────────────────► QUERY_PREFETCH_STATUS_IN_FLIGHT ─────────► RESOLVED
               │                                │                  │        ▲
               │ deadline passed                │ deadline passed  │        │ re-sent by the callback if a check
               ▼                                │     reply None / │        │ ran since the query was sent,
           TIMED_OUT ◄──────────────────────────┘        exception ▼        │ otherwise by the next check
       (lookup result = 0, final)                            NEEDS_REQUERY ─┘
```

When every server is RESOLVED the result is `min(hits) * tokens_per_chunk`.
Each server that reported more than the minimum gets a `free_lookup_locks` for
`[min, hits)`, because those chunks are locked but will never be retrieved.

The result is **final** once set, whether by resolution, a timeout or
`close()`. A final state sends nothing more, and late replies are ignored.

## Why the rules are what they are

**QUERY_PREFETCH_STATUS only after the server's own ack.** LOOKUP and
QUERY_PREFETCH_STATUS share the server's request pool and can be reordered. A
QUERY_PREFETCH_STATUS handled before its LOOKUP finds no job and answers 0, a
spurious miss whose prefetch locks are never released (#4935). The race is
between two RPCs to the same server, so each server's ack is enough; there is
no cross-server barrier.

**At most one QUERY_PREFETCH_STATUS per server per scheduler check.** While a
prefetch runs the server answers `None` immediately, so re-sending on every
`None` would spin an RPC loop on the shared client receive thread and the
server pool.
The reply callback re-sends only if a check has run since that query was sent;
otherwise the next check sends it. Example timeline for one server:

```
check k      ─ marks q1 "checked"
q1 → None    ─ callback: q1 was checked → send q2 now
q2 → None    ─ callback: q2 not checked → NEEDS_REQUERY
check k+1    ─ sends q3
```

**At most one QUERY_PREFETCH_STATUS in flight per server.** Two concurrent
queries for one request race on the server's job: one gets the hit count, the
other `None`, and every later query gets 0.

**Deadlines count only time an RPC is in flight.** Each LOOKUP and
QUERY_PREFETCH_STATUS gets its deadline when it is sent, and a server in
NEEDS_REQUERY has nothing in flight, so it cannot expire. vLLM does not check
waiting requests while the running batch or the token budget is full, so a
deferred re-query can wait a long time; counting that wait would mark a server
unhealthy although it answered every query at once.

**Failures.** A failed LOOKUP is logged and still followed by a
QUERY_PREFETCH_STATUS; a server that never got the LOOKUP answers 0. A failed
QUERY_PREFETCH_STATUS is treated like `None` and never raised into the
scheduler. A query that fails on every attempt is re-sent once per check
without a limit; a server that is down stops being queried once the heartbeat
marks it unhealthy.

**Blocking mode.** With `lmcache.mp.nonblocking_lookup_status=false`,
`on_scheduler_check()` also waits, up to each RPC's deadline, for the
QUERY_PREFETCH_STATUS replies in flight. It never waits on a query that a
reply handled during that wait re-sent. LOOKUP acks are never waited for.

## Concurrent restores of the same prefix

With `lmcache.mp.shared_prefix_wait_ms` set to a positive integer and eager
prefetch disabled, the first waiting request for a prefix starts its ordinary
LOOKUP. The scheduler records the last complete LMCache chunk before the final
prompt token. Requests can share the wait only when that boundary, vLLM's
chained block hash, cache salt and LMCache matching tags agree. Streaming
inputs, preempted requests and unrepresentable boundaries use ordinary lookups.

Requests look up their own prefixes while the earlier LOOKUP is pending, or
while vLLM has yet to allocate GPU blocks for a full hit. The first request
allocated a restore covering the boundary can then be reused by later arrivals.
Several early arrivals may therefore issue independent restores.

A follower waits **before** submitting its own LOOKUP, so it holds no server
read locks during the wait. It continues as soon as its vLLM prefix-cache hit
covers the boundary. Only vLLM can publish readable GPU blocks. If the owner
finishes or fails, the follower proceeds with ordinary lookup. The deadline
starts at the owner's original lookup, including time spent awaiting allocation.
Each follower stays associated with that one attempt and cannot join a later
wait for the same prefix.

## Threading

Replies are handled on whichever thread completes the future: the shared ZMQ
client loop, a gRPC callback thread, or inline when the future is already done.
The scheduler thread calls everything else.

- One `threading.Lock` guards the state. Every send happens under it, and
  sends only enqueue, so `close()` cannot miss an RPC that is in flight.
- The lock is never held while registering a done-callback or waiting on a
  future. `add_done_callback` runs the callback inline on a completed future,
  and that callback takes the same lock.
- A handler acts only on its server's current future (`future is
  server.future`), so a reply is handled once whether its callback runs or
  `on_scheduler_check()` picks it up first. Callbacks only reduce latency;
  `on_scheduler_check()` handles any completed reply whose callback has not
  run, so it is never mistaken for a timeout.
- `drain()` waits on the raw futures. A completed future means the server has
  handled that RPC, which is the ordering END_SESSION needs.

## Known gaps

- `request_finished` calls `cleanup_lookup_result` before `end_session`, and
  cleanup forgets the state, so `end_session` has nothing to drain for an
  aborted mid-lookup request.
  The server settles that lookup when the session is destroyed (END_SESSION
  or session TTL): a lookup whose result was never queried is abandoned
  (`StorageManager.abandon_prefetch_task`) and its read locks are released,
  unless they are older than the read-lock TTL. A lookup whose result was
  queried is not covered: if the request is aborted before its retrieve or
  FREE_LOOKUP_LOCKS, its locks still expire with the TTL.
- A request id reused while the old state still has a QUERY_PREFETCH_STATUS
  in flight can let that query consume the new lookup's job. Connector paths
  reuse an id only after the old lookup resolved, so this does not occur
  today.
