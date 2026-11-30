# Request state ownership

`Session` retains token/hash state, including client-computed hash coverage.
`SessionManager` owns creation time; TTL remains measured from creation.

| State | Owner | Cleanup |
| --- | --- | --- |
| Lookup key, hit chunks, locked groups, L1 owners | Context's `LookupLockLedger` | Session removal or TTL callback |
| Sparse reservations, retained TP owners, content-dedup coverage | Blend module's `BlendRequestState` | Session-destroy callback |
| Transfer start time | Existing engine-driven `_pending_transfers` | Commit, reaping, timeout or close |

`ensure(key)` remembers a store-only request's worker-less key without resetting
lookup results. `lock_state` returns a snapshot. END_SESSION takes the record
before removing the session, so callbacks cannot erase the key needed for touch.
Dropping a record does not release storage locks: standard abandoned-prefetch
locks retain the existing controller/read-lock TTL behavior.

Blend retrieve takes each sparse reservation once but retains owners for later
TP workers. Session destruction releases unconsumed reservations and removes
owners and dedup coverage. Feature locks guard state, not storage calls.
