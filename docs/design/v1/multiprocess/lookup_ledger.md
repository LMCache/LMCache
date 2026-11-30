# Request state ownership

LM-981 separates token accumulation from lookup and feature bookkeeping.
`Session` retains packed tokens, rolling chunk hashes and client-computed hash
coverage. `SessionManager` owns the creation timestamp alongside each session;
TTL remains measured from creation, not refreshed by reads or writes.

| State | Owner | Cleanup |
| --- | --- | --- |
| Tokens, full/unfull rolling hashes, client-hash coverage | `Session` | Manager removal or TTL |
| Creation time | `SessionManager._SessionEntry` | Same removal |
| Lookup key, consumed hit chunks, locked group IDs, retained L1 owners | Context's `LookupLockLedger` | Session-destroy callback |
| Sparse reservation, retained sparse owners, content-dedup chunk indices | Blend module's `BlendRequestState` | Session-destroy callback |
| Engine-driven transfer start times | Existing `_pending_transfers` | Commit, reaping, observation timeout or module close |

## Lookup and release

```mermaid
sequenceDiagram
    participant Client
    participant Lookup as LookupModule
    participant Tokens as Session
    participant Ledger as LookupLockLedger
    participant Storage
    Client->>Lookup: LOOKUP(key)
    Lookup->>Tokens: update_from_key(key)
    Lookup->>Ledger: begin_lookup(key)
    Lookup->>Storage: submit_prefetch_task
    Client->>Lookup: QUERY / WAIT / FREE_LOOKUP_LOCKS
    Lookup->>Storage: consume prefetch result
    Lookup->>Ledger: record_prefetch_result(hit, groups, owners)
    Lookup->>Ledger: lock_state(request_id)
    Lookup->>Storage: finish_lookup_read(exact key range, retained owners)
```

`ensure(key)` remembers the worker-less key of a store-only request so its
stored chunks are still touched at END_SESSION. It never resets a lookup.
`lock_state` copies the owners mapping under the ledger lock. Multi-L1 reads
use one snapshot for both existence and owners, avoiding a check/read race.
A result arriving after its record was dropped cannot recreate that record.
Repeated lookup submission remains serialized by the existing lookup handlers;
the ledger does not introduce a new concurrent request-generation protocol.

FREE_LOOKUP_LOCKS resolves the same sliding-window/shard counts as before.
Unfull-chunk hashes still come from the token session, and their owners come
from the lookup snapshot. Client hash payloads and model-specific chunk sizes
continue through the existing registry and `Session.update_from_key` paths.

END_SESSION first takes the ledger record, then removes the session. Removal
invokes listeners, including ledger cleanup and Blend cleanup. Taking the
record first lets the final touch use it even though listeners have run.
Direct removal and TTL expiry discard the record through the same callback.
Dropping a ledger entry **does not release storage read locks**: abandoned
standard-prefetch locks retain the existing controller/read-lock TTL behavior.
Releasing those locks on cancellation is outside this ownership refactor.

## Blend and engine-driven state

A sparse lookup installs `SparseReadLocks(key, per_hash, owners)` in the Blend
module. Replacing it returns the previous reservation for release using its
recorded key and owners. A retrieve takes the reservation once; retained
owners remain available for other TP ranks and later retrieve calls. Session
removal releases any unconsumed reservation and drops both owners and
content-dedup coverage. Dictionary access is protected by one feature lock;
storage release happens after the lock is released.

Engine-driven timing uses the existing module-owned pending-transfer record,
keyed by event type, instance ID, request ID and cache key. A commit consumes
that record and uses its monotonic duration for logging. This avoids one
request-level timer being overwritten by a different TP worker or token range.
An observation already expired by the existing timeout has no duration to log;
storage finalization still proceeds normally.

## Verification boundaries

Ledger tests cover snapshots, result reset, store-only touch, late results,
explicit removal and TTL callbacks. Blend state tests cover concurrent take,
retained TP owners, reservation replacement and coverage cleanup. Existing
lookup/free-lock, client-hash, unfull-chunk, Blend store/retrieve and CPU
engine-driven tests exercise callers. This refactor does not claim GPU E2E or
performance validation and adds no wire fields, configuration or storage policy.
