# Cache Policy Interface

`lmcache/v1/distributed/cache_policy/`: `actions.py`, `view.py`, `policy.py`.
`CacheEvent` and `MemoryTags` are in `lmcache/v1/distributed/api.py`.

The types of the unified cache policy: the view a policy reads, the actions it
returns and the events it receives. This module only defines them. No
controller asks a `CachePolicy` yet; the lookup, write, store, load and
eviction stages move to it one at a time (see
[#6958](https://github.com/LMCache/LMCache/issues/6958)).

## Why

Today the server decides through five policy interfaces (`WritePolicy`,
`StorePolicy`, `PrefetchPolicy`, `EvictionPolicy`, `KVLoadPolicy`). Each
returns its own type and gets its own description of the same L1 managers and
L2 adapters, so a decision that spans two of them (evict to L2, drop from L1
without storing, refuse a write) cannot be expressed, and a policy that spans
stages is split across classes that share nothing.

In a server, one policy reads one view and answers every stage with the same
four actions:

```
 L1 managers ─┐
 L2 adapters ─┴─► CacheView (one, read-only, live)
                     ▲
                     │ reads
 controllers ──ask──► CachePolicy (one) ──actions──► controllers
```

## Locations

A policy names a location by its `MemoryTags`. Segment and residency say what
kind of place it is; `id` says which one.

```python
l1 = MemoryTags(MemorySegment.DRAM, MemoryResidency.LOCAL, id="_default")
L0 = MemoryTags(MemorySegment.VRAM, MemoryResidency.LOCAL, id="L0")
```

- `L0` is the serving engine's own KV cache; the id `"L0"` is reserved.
- `==` is exact over `segment`, `residency` and `id`, so two locations of the
  same kind have different tags. To select by part of the tags, set the other
  fields to `ANY` and use `tags.matches(...)`; see
  [memory_tags.md](../memory_tags.md).
- The tags in an event and in a `LocationInfo` name one location and hold no
  `ANY`.

## Actions

```python
Move(keys, src, dst, keep_src)                     # keep_src=True is a copy
Delete(keys, location)
Pin(keys, location, pinned=True, ttl_s=math.inf)   # pinned=False unpins
Lookup(keys, location)                             # probe these keys there
```

| Operation | Action |
|---|---|
| look up | `Lookup(keys, x)` for each location `x` to probe |
| engine write | `Move(keys, L0, l1, keep_src=True)` |
| offload, L1 keeps the keys | `Move(keys, l1, l2, keep_src=True)` |
| offload, L1 drops the keys; evict to L2 | `Move(keys, l1, l2, keep_src=False)` |
| load, then serve | `Move(keys, l2, l1, keep_src=True)`, `Move(keys, l1, L0, keep_src=True)` |
| evict | `Delete(keys, l1)` |
| refuse (do not look up, write or store) | no action for the key |

- `keys` is `list[ObjectKey]`; `src`, `dst` and `location` are `MemoryTags`.
  No field is optional.
- A move drops its source only for the keys that reached the destination. One
  action instead of a copy and a delete, so a partly failed copy never leaves
  a delete guessing.
- The engine owns its KV cache: `Delete(keys, L0)` and
  `Move(keys, L0, x, keep_src=False)` raise `ValueError`.

## The view

```python
class CacheView(ABC):
    def locations(self, tier: Tier = Tier.ALL) -> list[LocationInfo]: ...
    def info(self, location: MemoryTags) -> LocationInfo: ...
    def status(self, location: MemoryTags) -> LocationStatus: ...

LocationInfo(lmcache_server_id, tags, config)
LocationStatus(used_bytes, capacity_bytes, draining)
```

- **Always current.** A policy reads the view in each decision and keeps only
  location ids, so it never waits for an event to learn that an adapter was
  added, drained or resized.
- `capacity_bytes` is `0` when the capacity is unknown or unlimited.
- The view knows nothing about single keys: not where a key is, not whether it
  is locked.
- **Server only.** The coordinator has no `CacheView`. What its policy reads
  (for example its key directory) is built from the events servers send, and
  is the coordinator's to define.

## The policy

```python
class CachePolicy:      # a decision raises NotImplementedError unless overridden
    def get_lookup_actions(self, key_groups, request) -> list[PolicyAction]: ...
    def get_write_actions(self, keys) -> list[PolicyAction]: ...
    def get_store_actions(self, keys, l1) -> list[PolicyAction]: ...
    def get_load_actions(self, key_groups, hits, fetching_policy) -> list[PolicyAction]: ...
    def get_eviction_actions(self) -> list[PolicyAction]: ...

    def get_actions(self) -> list[PolicyAction]: ...     # coordinator only

    def on_event(self, event: CacheEvent) -> None: ...
```

| Method | Asked when | Arguments |
|---|---|---|
| `get_lookup_actions` | a request arrives, before the cache is probed | `key_groups`: the chunks the request covers. `request`: the `KVLoadContext` of today (request id, model, the request's `lmcache.*` settings) |
| `get_write_actions` | the engine offers chunks to save | `keys`: the chunks offered |
| `get_store_actions` | chunks became readable in an L1 | `keys`: those chunks. `l1`: the tags of the L1 holding them |
| `get_load_actions` | the lookup has probed its locations | `key_groups`: the requested grid. `hits`: per location id, one bitmap per row of the chunks found there. `fetching_policy`: `prefix`, `full` or `whole_chunk` |
| `get_eviction_actions` | on a server's timer | none: the policy reads each location's status from the view |
| `get_actions` | on the coordinator's timer | none |

- A decision takes as arguments only what belongs to that one call, because
  one policy object serves many requests at once.
- **One interface, two classes.** A server and the coordinator each have a
  policy class of their own. In `CachePolicy` every decision raises
  `NotImplementedError` and `on_event` does nothing, so a class overrides only
  the methods its side calls: a server's policy the five stages, the
  coordinator's `get_actions`. This is how the repository treats an operation
  that not every implementation has, such as `L2AdapterInterface.list_l2_keys`.
- **A missing decision is an error, not "no action".** A server policy that
  leaves a stage out raises on the first call of that stage. To decide nothing
  at a stage, return an empty list; to keep the default behaviour of a stage,
  subclass the default policy.
- **No constructor in the base class.** What a policy is built from belongs to
  its class: a server's policy takes a `CacheView` and its `params`; the
  coordinator's takes whatever state the coordinator keeps.
- A key that no returned action names is left alone.

## Events

```python
CacheEvent(type, location, keys, sizes)
```

| `type` | Meaning |
|---|---|
| `RESERVE` | keys got a write reservation |
| `STORE` | keys became readable |
| `ACCESS` | keys were used |
| `DELETE` | keys left the location |
| `CONFIG` | the location was attached, started draining, was removed, or its capacity or a setting changed |

- Events feed `on_event`, where a policy keeps its history of keys (recency
  order, counts). They are not the input of a decision.
- `sizes[i]` is the size in bytes of `keys[i]`, `0` where it is not reported.
- `CONFIG` carries no keys and does not say what changed: a server's policy
  reads the current values from the view, so there is one copy of the
  configuration.
- `CacheEvent` and `CacheEventType` live in `lmcache/v1/distributed/api.py`,
  not in this package, because the coordinator uses them too: its
  `CacheEventBatch` has the same `CacheEventType`. `RESERVE` stays inside the
  server, so a batch of that type is rejected.

## Not in this module yet

- The server's policy class, built by `StorageManager` from a `CacheView`
  and its `params`.
- The helpers that turn actions into each controller's plan.
- Selecting a policy (`--cache-policy`, `--cache-policy-params`).
