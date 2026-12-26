# Committed CPU residency

`KVEventModule` publishes a chunk only after every required `(kv_rank,
object_group_id)` has a committed readable L1 copy. `CommittedKVResidency`
tracks L1 owners per `ObjectKey`. The registration's object groups and shard
replication describe the required set: one object per distinct DCP shard in
each TP-replicated group, or one per rank for an unreplicated group. Residency
and lookup share `get_kv_worker_ids` to enumerate those keyed workers within
the key's encoded world size. Neither subscriber count nor the number of ranks
observed so far proves completeness.

All projection and announcement changes run under the module's event lock.
`L1_WRITE_FINISHED` and `L1_WRITE_FINISHED_AND_READ_RESERVED` add committed
owners. `L1_KEYS_EVICTED` removes only the named L1 owner. Reservations, token
bindings, and GPU STORE submission do not establish residency. Missing or empty
registered geometry cannot establish readiness. The registry returns the group IDs and their shard
replication under one lock. Each chunk is evaluated with one registration
even if a worker is reaped or registers a new layout during an eviction batch.

For each `(model_name, world_size, cache_salt, identity_tags, chunk_hash)`:

| Change | Published event |
| --- | --- |
| All required objects become readable and tokens are known | Stored |
| Duplicate write or another readable copy, with Stored still retained | None |
| One L1 copy disappears while another holds the same object | None |
| The final copy of any required object disappears | Removed, once |
| The missing object is committed again | Stored |

Different L1 managers may supply different required objects. Distinct models,
world sizes, salts, identity tags, and object groups cannot satisfy each other's
requirements. Completeness probes preserve the incoming key's identity, so a
pinned revision or other `lmcache.tag.*` value does not hide a committed chunk.
Owner entries disappear when their last copy is evicted. Announcement state
disappears when a chunk loses readiness. The existing token cache and event log
remain bounded by their existing limits.

A new commit refreshes a complete chunk whose Stored record aged out of the
bounded replay log. This preserves re-announcement for a lagging subscriber;
duplicate commits within the retained history remain suppressed. A truncated
log still reports loss, and no full resident-state snapshot is provided.

EventBus loss invalidates ownership and announcement state and appends a loss
marker. Recovery reads the drop count before checking whether the queue is
empty. If a producer refilled the queue during loss notification, the module
discards queued events through an observed empty boundary, including the final
event that establishes that boundary. Only the types this channel subscribes to
count towards that boundary: an event it never receives cannot establish one,
so counting it would hold recovery open for good. Any overflow after that
observation has a newer count and triggers another reset. Only an advanced
count enters recovery: the bus dispatches its queue before notifying, so
recovery can end inside that drain, and a repeat notification for the same
overflow would otherwise discard events published after the reset. A surviving
queued completion cannot reconstruct readiness across a dropped eviction. Every
required object must subsequently report a committed copy before another Stored
is emitted.

## Token bindings

A Stored record carries the chunk's tokens and parent hash, so a complete chunk
is announced only if `MP_TOKENS` has bound its hash. Two operations publish
that binding, each before its writes can finish:

| Operation | Chunks it binds | Condition |
| --- | --- | --- |
| LMCache-driven STORE | the complete chunks it is about to write | always |
| LOOKUP | the range it submits to prefetch | the load policy accepted the request and the server has an L2 adapter |

LOOKUP binds because its prefetch can commit chunks that this server's engine
never stored: objects loaded from a shared L2, or from a P2P peer attached as
an L2 adapter. Such a copy is readable in the local L1 and is announced like a
stored one. A binding is not residency: a lookup that misses, or a load that
completes only some of a chunk's required objects, publishes no record.

A temporary prefetch copy (`skip_l1`, which `--enable-p2p-write` selects) is
announced when admitted and removed when its reader releases it.

A chunk that commits without a binding is counted in `unbound_stores` and is
not announced. This still applies to an engine-driven STORE, a qstore plugin
store, a P2P peer write on the receiving server, a warm prefetch
(`POST /cache/prefetches`) and a load submitted by the CacheBlend lookup.

This implements the residency step of [issue #5932](https://github.com/LMCache/LMCache/issues/5932).
The wire format, chunk hashes, token bindings, subscriptions, and engine
publication hooks remain the existing contract. Native block identities and
idle engine publication are separate work.
The legacy wire does not distinguish salts, identity tags, or parallel setups
for a shared model; separate ownership scopes prevent mixed-shard completeness
but do not solve
router identity collisions. The supported routing profile uses one unsalted,
uniformly tagged parallel setup per model. Its object groups are full-attention
groups, or a hybrid model's groups with recurrent groups excluded from residency
and the over-credit trade-off described below.

## Recurrent-state groups

Object groups that the registration labels `recurrent` (Mamba / GDN state) are
not required. In vLLM's `mamba_cache_mode="align"`, a recurrent object exists
only at checkpoint chunks: vLLM snapshots the state at the end of a scheduler
step. If recurrent groups are required, only checkpoint chunks are announced.
Their parents are never announced, and a router that walks `(parent, block)`
edges from the root credits nothing.

With the rule, every chunk whose attention, sliding-window, and aux groups are
committed is announced, so a hybrid prefix forms one chain from the root. This
matches vLLM's own `OffloadingConnector`: attention groups carry the payload,
and recurrent groups emit only placeholders (no tokens, `block_size=0`) that
routers do not index. A registration with no non-recurrent group announces
nothing.

Trade-off: a router can credit attention chunks after the last recurrent
checkpoint. The servable hit ends at the last checkpoint at or before the
credited prefix, and lookup stays exact. The difference costs recompute on the
chosen engine, not correctness. It is at most the chunks after the last
checkpoint, which is usually one scheduler step. An evicted checkpoint whose
attention chunks stay resident emits no Removed, so the credit can exceed the
hit until those chunks are evicted too.

```
chunk:        c0      c1      c2      c3
attention:    yes     yes     yes     yes
recurrent:    -       -       yes     -
announced:    c0 <-   c1 <-   c2 <-   c3     (parent chain from the root)
servable hit: 3 chunks (last checkpoint c2); a router may credit 4
```

Sliding-window groups stay required. The store skips all-null sliding-window
chunks, for example out-of-window positions that vLLM serves with null blocks.
Such a chunk is never announced, so the chain from the root stops there.
