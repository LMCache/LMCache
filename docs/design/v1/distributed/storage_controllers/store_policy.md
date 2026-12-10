# Store Policy

`lmcache/v1/distributed/storage_controllers/store_policy.py`,
`lmcache/v1/distributed/storage_controllers/p2p_store_policy.py`

A store policy answers one question for the `StoreController` after objects
have been written to L1: what happens to them next. It answers with
[actions](../cache_policy/actions_and_events.md): copy the keys to an L2
adapter, move them there, delete them from L1, or nothing.

The store flow around this call is described in
[`l2_adapters/overall.md`](../l2_adapters/overall.md#storecontroller).

## Interface

```python
class StorePolicy(ABC):
    def __init__(self, l1_managers: list[L1ManagerInterface]) -> None: ...
    def on_event(self, event: CacheEvent) -> None: ...
    def get_store_actions(self, event: CacheEvent) -> list[PolicyAction]: ...
```

- **`on_event`** updates the policy's state and returns nothing. The store
  controller sends it every event before asking for a decision.
- **`get_store_actions`** receives a `KEYS_STORED` event: `event.keys` are the
  newly written keys of one shape group, `event.location` is the L1 that
  holds them. It returns the actions the controller runs.
- **`l1_managers`** is every L1 manager of the storage manager, in
  write-placement order. A policy that needs L1 state (memory usage, memory
  tags, configuration) picks the manager it cares about from this list. The
  list is the same for every policy instance; a policy must not assume it only
  contains the L1 of the store controller that owns it.

The event is the only argument: what a policy needs to know beyond it, it
keeps as state. That keeps the signature the same when a policy later decides
for more than one controller, and lets recorded events replay a policy.

The storage manager creates one policy instance per store controller with
`create_store_policy(name, l1_managers)`. After construction both methods are
called only from that controller's loop thread, so a policy may keep plain
(unlocked) state.

### What the actions mean

`l1` is `event.location`; `l2(i)` is `Location(Tier.L2, i)`, the L2 adapter
with index `i`.

| Action | Effect |
|---|---|
| `Copy(keys, l1, l2(i))` | store the keys into adapter `i`; the L1 copy stays |
| `Move(keys, l1, l2(i), keep_src=False)` | store the keys into adapter `i`; each key leaves L1 once the adapter holds it |
| `Delete(keys, l1)` or `Move(keys, l1, None, keep_src=False)` | delete the keys from L1 without storing them |
| no action for a key | the key stays in L1 only |

- Several actions for one adapter become one store task, each key once. A
  policy that drops only some keys returns a `Move` for those and a `Copy`
  for the rest.
- A dropped L1 copy is deleted only after its store succeeded. A key a reader
  still holds is deleted when the reader is done.
- The controller logs and skips an action it cannot run: a `Pin`, an action
  on another location than `l1`, a `Move` to anything but one of its own
  adapters that takes new stores, and an action whose keys are not object
  keys. The other actions of the same decision still run.
  `plan_store_actions` (`store_plan.py`) holds these rules.

### How a policy learns its adapters

The controller describes each L2 adapter with a `CONFIG_CHANGED` event at
`Location(Tier.L2, index)`:

| `attrs` key | Value |
|---|---|
| `state` | `"attached"` (takes new stores), `"draining"` (takes no new ones), `"removed"` |
| `type` | the registered adapter type name, e.g. `"fs"`, `"p2p"` |
| others | the adapter config's `policy_attrs()` |

It sends `attached` for every adapter at construction and for one added at
runtime, `draining` when removal is requested and `removed` when the adapter
is detached. An adapter is attached to the controller of the one L1 it has
affinity with (`resolve_l1_affinity`), so a policy only ever learns adapters
that can read that L1's objects.

`StorePolicy.on_event` keeps the adapters that take new stores in
`self._l2_adapters` (index → `attrs`, in attach order). A subclass that
keeps more state overrides `on_event` and calls `super().on_event(event)`.

`L2AdapterConfigBase.policy_attrs()` returns the settings of an adapter a
policy decides on; the base returns none. It is an explicit list rather than
every config field because events are published and recorded, and configs
hold endpoints and credentials.

### Policies written against the earlier interface

Before actions, a policy answered two calls: `select_store_targets(keys,
adapters)` (which adapters get which keys) and `select_l1_deletions(keys,
adapter)` (which keys leave L1 after `adapter` stored them). Both are
deprecated and still work. The controller asks a policy through them when
the most derived class that defines any of the three decision methods
defines one of these two (`uses_store_actions`). So an existing subclass of
`StorePolicy`, and one that subclasses a built-in policy and overrides only
`select_l1_deletions`, behave as before. The built-in policies keep both
forms for that reason.

## Built-in policies

| Name | Class | Actions |
|---|---|---|
| `default` | `DefaultStorePolicy` | `Copy` to every adapter |
| `skip_l1` | `BufferOnlyStorePolicy` | `Move` to every adapter: a key leaves L1 after any successful store |
| `p2p` | `P2PStorePolicy` | `Copy` to every non-P2P adapter, `Move` to one peer (see below) |

Select one with `--l2-store-policy`. A new policy is a module in
`storage_controllers/` that calls `register_store_policy(name, cls)` at
import time; the package imports every module in the directory, so no
existing file changes.

## `P2PStorePolicy`

For a server whose P2P peers extend its DRAM (for example headless peers with
no inference engine). Objects stay in the local DRAM L1 while it has room;
once it is fuller than a threshold, a newly written object is stored into one
peer and its local copy is dropped.

At construction the policy keeps the L1 manager whose memory tags are
DRAM/LOCAL: the L1 registered with the transfer channel, and therefore the
only one whose objects a P2P adapter can send.

`get_store_actions(event)`:

| Adapter | Action |
|---|---|
| Not a P2P adapter | `Copy`, always, as under `default` |
| P2P adapter with `write_enabled=False` | None. (Under `default` it gets a task that the adapter completes as a 0-byte no-op.) |
| P2P adapters with `write_enabled=True` | `Move` to exactly **one** of them, and only when `used / total` of the local DRAM L1 is at or above that adapter's `write_l1_usage_threshold` |

A P2P adapter is recognised by the two settings its config exposes through
`policy_attrs()`: `write_enabled` and `write_l1_usage_threshold`.

The write-enabled peers take turns: a counter advances each time a task is
sent to a peer, so tasks spread evenly without the policy tracking peer
capacity. A task is not retried on another peer when the chosen one rejects
it; the objects then simply stay local.

The `Move` makes the peer take the keys over: the local copy is dropped once
the peer holds it. The store controller defers the deletion of a key a
reader still holds.

What this adds up to:

```
          local DRAM L1 usage
 0 ───────────────┬───────────────────┬──────────── 1
                  │ threshold (0.7)   │ eviction trigger (0.8)
   objects stay   │  new objects go   │  local eviction would
   local          │  to a peer and    │  discard objects
                  │  leave L1         │
```

- Local usage settles around the threshold: every object stored into a peer
  frees its local buffer, which brings usage back under the threshold.
- An object written below the threshold is never moved later. Only newly
  written objects are candidates.
- A store task that fails (peer full, peer unreachable, key already on the
  peer) keeps its objects local, where normal eviction applies.
- The threshold must be below the L1 eviction trigger watermark, otherwise
  eviction discards local objects before any are stored into a peer. The
  server warns at startup when it is not.

Interaction with the prefetch policy: the store policy only decides where a
newly written object goes. When an object is later read back from a peer, the
prefetch policy decides whether the main server keeps that copy. Under the
default prefetch policy it does, so read-backs accumulate in the local L1,
lift it over the eviction watermark, and evict objects that live nowhere
else. In a two-node run with a 4 GiB main L1 this cut the share of prompt
tokens served from cache from 95 % to 63–74 %. `--enable-p2p-write` therefore
also selects the `skip_l1` prefetch policy, which makes read-backs temporary,
when `--l2-prefetch-policy` is `default`.

Where the threshold comes from: it is a field of `P2PL2AdapterConfig`
(`write_l1_usage_threshold`), filled by the P2P controller from
`--p2p-write-l1-usage-threshold` for every adapter it creates. It lives on the
adapter config because adapter settings are the only per-adapter data a
policy receives.

`--enable-p2p-write` selects this policy automatically when
`--l2-store-policy` is `default`. With another policy chosen explicitly, that
policy decides what goes to peers and the threshold does not apply. The two
selections are independent: each replaces only a policy left at `default`.
