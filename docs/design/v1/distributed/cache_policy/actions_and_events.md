# Cache Policy Actions and Events

`lmcache/v1/distributed/cache_policy/actions.py`,
`lmcache/v1/distributed/cache_policy/events.py`

The shared vocabulary of cache policies: what a policy returns (actions) and
what it receives (events). This module only defines the types. No controller
uses them yet; the store, eviction, load and write policies move to them one
interface at a time (see
[#6958](https://github.com/LMCache/LMCache/issues/6958)).

## Why

Today each policy interface returns its own type: a write policy returns
`{l1_id: keys}`, a store policy `{adapter: keys}` and later a list of keys to
drop, a prefetch policy two bitmap maps, an eviction policy
`EvictionAction`s. They all answer the same question, "what happens to these
keys", so a decision that spans two of them (evict to L2, drop from L1
without storing) cannot be expressed. One set of actions removes the gap, and
one event type gives every policy the same input.

## Locations

```python
Location(tier, index=0, instance=None)
```

| Field | Meaning |
|---|---|
| `tier` | `Tier.L0` (the engine's own memory), `Tier.L1` (host memory behind an L1 manager), `Tier.L2` (an L2 adapter: disk, remote store, peer) |
| `index` | L1 manager id or L2 adapter index; unused for `L0` |
| `instance` | the server that owns the location; `None` is the server running the policy |

`Tier` is the existing enum in `distributed/api.py`, extended with `L0`. A
location names exactly one tier, so `Location(Tier.ALL)` raises `ValueError`.
Storage and coordinator endpoints that take a tier keep their own checks:
`l0` now parses there and is refused or matches nothing, since no object is
stored in `L0`.

## Actions

Three types cover every decision.

```python
Move(keys, src, dst, keep_src)
Delete(keys, location)
Pin(keys, location, pinned=True, ttl_s=None)
```

`Move` carries keys from `src` to `dst`. `keep_src=True` leaves the source
copy in place; `keep_src=False` drops it once `dst` holds the keys, and only
for the keys that arrived. `Delete` removes keys from a location;
`Move(keys, src, None, keep_src=False)` means the same, for a policy that
computes the destination and may find none. `Pin` keeps
keys resident, or releases them with `pinned=False`.

Every action has an `id`, assigned on construction, that its `ActionResult`
refers to. Pass `id=` to rebuild a recorded action with its original id.

Two shorthand functions cover the common cases:

| Shorthand | Builds |
|---|---|
| `Copy(keys, src, dst)` | `Move(keys, src, dst, keep_src=True)` |
| `Unpin(keys, location)` | `Pin(keys, location, pinned=False)` |

How today's operations read:

```python
L0, L1, L2 = Location(Tier.L0), Location(Tier.L1), Location(Tier.L2)

Copy(keys, L0, L1)                    # engine write
Copy(keys, L1, L2)                    # offload, L1 keeps the keys
Move(keys, L1, L2, keep_src=False)    # offload, L1 drops the keys (skip_l1)
Copy(keys, L2, L1)                    # load
Copy(keys, L1, L0)                    # serve
Delete(keys, L1)                      # evict
```

Design choices:

- **A move is one action, not a copy plus a delete.** The executor drops the
  source only for keys that reached the destination, so a failed or partial
  move loses nothing and a policy cannot order the two halves wrongly.
- **`keep_src` has no default.** Most operations are copies; a default of
  `False` would delete a source whenever the flag is forgotten.
- **`Delete` is its own type, and a `Move` may also have no destination.**
  Controllers, logs and results can name a delete directly, while a policy
  that picks a destination per key ("demote, or drop when nothing has room")
  returns `Move` either way. An executor treats the two the same.
- **Invalid actions cannot be built.** `Move` raises `ValueError` for
  `dst=None` with `keep_src=True` (it would do nothing) and for a source in
  `L0` with `keep_src=False`; `Delete` raises for a location in `L0`. The
  engine owns its KV cache.

`KeySet` is `list[ObjectKey]` or `list[GroupedObjectKeys]`. The grouped form
is the shape lookups already use: one row per object group, one column per
chunk.

`ActionResult(id, status, reason="")` reports the outcome of one action.
`status` is one of `ACCEPTED`, `REJECTED`, `SUCCEEDED`, `FAILED`, `CANCELLED`.

## Events

```python
CacheEvent(kind, keys=None, location=None, attrs={})
```

Every event has the same shape: something happened to, or is asked for, some
keys at some location. It mirrors `Move`: an action says where keys should
go, an event says where they are or what is wanted. One event type keeps a
single schema and one row format for recording and replay.

| `kind` | `keys` | `location` |
|---|---|---|
| `WRITE_STARTED` | keys the engine is about to write | `L0` |
| `KEYS_STORED` | keys now held | where |
| `READ_RESERVED` | keys a lookup found and read-locked | where |
| `LOOKUP_COMPLETED` | the requested keys | none |
| `WATERMARK_EXCEEDED` | none | the location over its watermark |
| `KEYS_ACCESSED` | keys that were read | where |
| `KEYS_EVICTED` | keys removed by an eviction | where |
| `KEYS_DELETED` | keys removed by a delete request or a move | where |
| `CONFIG_CHANGED` | none | the location that was added, changed or is going away |

`attrs` (name → `int`, `float` or `str`) hold the settings of `location` and
are used only by `CONFIG_CHANGED`: configuration is the one thing a policy
must know that is not about keys. The store controller sends one per L2
adapter with `state` (`attached`, `draining`, `removed`), `type` and the
settings the adapter exposes to policies; see
[`store_policy.md`](../storage_controllers/store_policy.md#how-a-policy-learns-its-adapters).

Names follow the vocabulary of `L1ManagerListener` and the observability
`EventType` (`read.reserved`, `keys.stored`, `keys.evicted`, `keys.deleted`),
so a kind maps to the existing callback or event that will deliver it.

These are the kinds the write, store, load and eviction decisions need. More
kinds (lookup requests, locks, pins, action results)
and the fields they need, such as the engine request behind an event, are
added together with the code that delivers them.

`CacheEvent` is separate from the observability `Event`
(`lmcache/v1/mp_observability/event.py`), which is delivered asynchronously
and may be dropped under load. A policy needs its triggering event in the
thread that asks for the decision.
