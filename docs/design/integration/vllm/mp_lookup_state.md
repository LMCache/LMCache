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
| `check_lookup_result` | `on_scheduler_check()`, then `get_result()`; an unresolved empty-range lookup answers 0 |
| `cleanup_lookup_result` | `close()` and forget the object; an empty-range lookup is retired instead |
| `end_session` | `drain()` before END_SESSION; for a retired lookup, END_SESSION is deferred until its sent RPCs complete |

`on_scheduler_check()` returns the servers whose RPC passed its deadline; the
adapter marks them unhealthy. The scheduler thread updates the
per-request lookup and end-session state.

## Empty-range lookups

A lookup whose `[start, end)` holds no chunk has nothing to load. vLLM's
prefix cache covers every whole chunk (`c0 == end`) or the prompt is shorter
than one chunk. With `lmcache.mp.save_unfull_chunk`, the lookup also covers
the prompt's tail if it could be loaded.

The scheduler adapter returns 0 for an empty-range lookup whose server reply
is still pending, admitting the request without counting unconfirmed LMCache
tokens. A completed lookup returns its actual server result. A serving server
reports `start`, while a server that declines the lookup reports 0. This
distinction also controls later stores. If the status was pending when the
request was admitted, the connector considers the APC-covered prefix for
store, so it may submit more KV than when a confirmed hit has already arrived.
An empty-range lookup never waits for status, even with blocking status
enabled for non-empty lookups.

The LOOKUP still runs to touch cache entries, emit lookup events, and record
the session's lookup key. The status query consumes the server prefetch job.
The connector sends no FREE for the empty range because it acquired no locks.

`cleanup_lookup_result` retires empty-range lookups. Later scheduler calls
advance them until they resolve or exhaust the retirement budget. At expiry
the adapter closes the lookup before polling it again, stopping retries and
reply callbacks from sending more RPCs. It still tracks already-sent RPCs,
including those that have passed their own deadline. It marks an overdue
server unhealthy and observes transport completion without blocking.

While a retired RPC is pending, the adapter defers END_SESSION and rejects
another LOOKUP with the same request ID. The server's status query identifies
its prefetch job by that ID, so reuse before completion could consume a new
job. When the adapter sends the deferred END_SESSION, it holds the ID until
that RPC completes too. For a preempted request whose ID is still held, the
scheduler reads a miss and recomputes the needed tokens.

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

## Threading

Replies are handled on whichever thread completes the future: a gRPC callback
thread, or inline when the future is already done.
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
- Retired lookups advance when the scheduler calls
  `maybe_submit_lookup_request` or `end_session`. On an idle engine a
  deferred END_SESSION waits for the next such call. An outstanding transport
  future can keep its request ID reserved beyond the retirement budget.
