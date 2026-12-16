# MP mode: broadcast of a retrieve over the tensor-parallel group

For an MLA model every TP rank holds the same KV. `EngineGroupInfo.tp_replicas`
tells the worker adapter so, and a store sends the KV of such a group once per
TP group. A retrieve does not follow suit by default: every rank sends its own
RETRIEVE, and the LMCache server reads the same objects and copies them into
every rank.

With `lmcache.mp.tp_broadcast_retrieve` enabled, one rank retrieves for the
whole TP group. TP rank 0, the *root*, sends the RETRIEVE that copies the KV
into its blocks. Every other rank, a *peer*, sends a request that only returns
the read locks of its lookup and takes the KV from the root over a
communication group dedicated to the broadcast
(`lmcache/integration/vllm/tp_retrieve_broadcast.py`). The server then
reads the objects and copies them from the host once per TP group. The peers
receive the KV over the links between the devices.

## What each rank sends

- The root sends the RETRIEVE of the `lmcache_driven` transfer mode, as every
  rank does without the broadcast. Its future is kept in `retrieve_futures`
  and is also given to the broadcast.
- A peer sends `LMCacheDrivenTransferContext.submit_lock_only_retrieve()`, a
  RETRIEVE with `RetrieveMode.LOCK_ONLY` that carries no block IDs and no
  event. The server skips the host read and the host-to-device copy for it.
  The future of this request is given to the broadcast only.
- `get_finished` and `get_finished_with_lazy_offload` drain the broadcast
  first, then skip the requests that it still holds. The retrieves that the
  drain resolved are reported in that call, on every rank alike.

## Why the peers still send a request

The scheduler of every TP rank looks up the request's prefix, and a lookup
reserves read locks for its rank: `ShardReplicationDesc.num_kv_readers` locks
per object. A RETRIEVE returns those locks to the server. A peer that sent no
request would keep its locks, so it sends a lock-only RETRIEVE. The server
returns the locks of the lookup the same way the copying RETRIEVE does, one
per retained object, so no lock is returned twice. The objects stay pinned by
the locks of the root until the copy of the root completes.

A peer whose worker is unhealthy sends no request. Its locks expire with the
read-lock TTL or are returned when the session ends. The
`free_lookup_locks()` call of the scheduler adapter is the existing way to
return the locks of a lookup whose retrieve does not follow.

## The communication group

The broadcast does not run on vLLM's tensor-parallel group. It runs on a group
of its own with the same ranks: `create_broadcast_group()` in
`lmcache/integration/vllm/tp_retrieve_broadcast.py` makes it with
`GroupCoordinator.make_sibling_device_group()`, so it has a communicator of
its own.

vLLM issues the collectives of the model on the communicator of the
tensor-parallel group, inside CUDA graphs as well. A communicator requires
every rank to issue the same collectives in the same order. A broadcast issued
between two steps on that communicator could therefore meet a collective that
another rank replays from a graph, and the two ranks would wait for each
other. The dedicated group shares no collective with the model.

- The worker adapter creates the group in `register_kv_caches()`, where every
  rank of the engine runs the same code at the same point of its start-up.
  Creating it is a collective call over the whole engine. The group is created
  whenever the flag and the parallel configuration allow the broadcast, even if
  the KV cache groups rule the broadcast out later; such a group is never used.
- A later registration, such as the one heartbeat recovery or
  `restore_kv_caches()` does, runs at a time each rank picks for itself. It only
  reuses the group and never creates one.
- The source of a broadcast is named by its global rank, as `torch.distributed`
  does, whatever group the broadcast runs on.
- The backend initializes the communicator of the dedicated group at the first
  broadcast, so the first drain that holds a retrieve pays for that.
- Unregistering the KV caches keeps the group. The next registration reuses it.

## The drain

`LMCacheMPWorkerAdapter.get_finished()` and `get_finished_with_lazy_offload()`
drain the broadcast before they poll their futures. vLLM calls them once per
engine step on every TP rank, including the steps that run no forward pass.
Those steps never call `wait_for_save()`, and while the only request of the
engine waits for its KV every step is such a step. The connector opts a
worker that may broadcast out of vLLM's between-step polling, so no other
call reports retrieves.

The drain is synchronous, and it does nothing while the TP group holds no
retrieve. Otherwise every rank takes part in the same broadcasts:

| Broadcast | Content |
| --- | --- |
| Prelude | Three integers: the number of retrieves, whether the root has resolved all of its retrieves, and the number of KV units that follow. |
| Header | For every retrieve its status (pending, ready or failed), the CRC32 of its request ID and its number of units. Then, for every unit, its size in bytes. |
| KV unit | Block rows of one layer as bytes. A unit belongs to one layer and holds at most 64 MiB. |

The root copies each unit out of its KV cache with `index_select()`. A peer
receives a unit into a temporary buffer and writes it with `index_copy_()`
into the same block IDs of the same layer. A peer pairs a header entry with
its own retrieve by the CRC32 of the request ID.

A retrieve that is no longer pending leaves the root. On a peer it becomes an
outcome: it is ready when every unit arrived with the sizes the root sent,
and failed otherwise. When the root reports that it resolved all of its
retrieves, a retrieve that a peer still holds has failed on that peer.

## Every rank reports a retrieve in the same step

Each TP rank runs its own scheduler, and the schedulers take the same steps.
A retrieve that one rank reports and another rank does not leaves the
schedulers waiting for each other, so the broadcast reports a retrieve on
every rank in the same step.

- The drain runs at the start of every `get_finished()` call, once per step
  on every rank.
- The root does not wait for a peer. A retrieve whose future has not completed
  on the root stays pending, and a peer keeps the retrieves that the root did
  not mention for a later drain.
- The root copies its KV only after the completion event of the server fired.
  `query()` of the retrieve's device future turns true at that point.
- A peer reports a retrieve after the drain wrote the KV of the root into its
  blocks. The write follows the broadcast on the stream of the peer, which is
  the stream that runs the next forward pass of the request.

vLLM also asks a worker for finished transfers between two steps, at a time
that each rank picks for itself (`supports_transfer_polling`). The drain
issues broadcasts on the dedicated group, and every rank has to issue the same
broadcasts in the same order. So `LMCacheMPConnector.supports_transfer_polling`
is `False` for a worker that may broadcast, and such a worker reports its
finished transfers only when vLLM asks for the results of a step.

vLLM reads `supports_transfer_polling` once, right after `register_kv_caches()`.
On a vLLM that defers the registration to `on_kv_cache_ready()`, the worker
has no KV caches at that point, so the broadcast cannot exist yet. The answer
therefore comes from `LMCacheMPWorkerAdapter.broadcasts_retrieves`, which
looks at the configuration alone.

## When a retrieve fails

- The worker of the root is unhealthy when the request is submitted, or the
  RETRIEVE of the root fails or times out: the retrieve fails on every rank in
  the same drain. Each rank reports the blocks it has to invalidate, and vLLM
  computes them again.
- A peer receives units whose sizes differ from the ones the root sent: the
  retrieve fails on that peer only.
- A lock-only RETRIEVE of a peer is known to have kept its locks: the peer
  logs a warning. Its KV still arrives from the root.
- A broadcast raises: the exception propagates like the exception of any other
  failed collective of the dedicated group.

## When the worker does not broadcast

`lmcache.mp.tp_broadcast_retrieve` is off by default. When it is on and the
worker cannot broadcast, the worker logs one warning with the reason and every
rank retrieves as before. The worker adapter enables the broadcast only when
the KV groups are all full-attention KV that every TP rank replicates, and:

- one LMCache server serves the worker, and there is no pipeline stage;
- the KV cache is not sharded over the TP group, and DP attention is off;
- the TP group has more than one rank;
- the engine reported KV cache groups, and every group has `tp_replicas` equal
  to the TP size, one DCP shard, no sliding window, no auxiliary object group
  and no recurrent state;
- the transfer mode is `lmcache_driven`, so the server copies the KV;
- every layer of every group is registered as a KV cache with block rows of
  the same layout;
- vLLM provides a tensor-parallel group whose size is the TP size, and the
  dedicated communication group could be created from it.

A model such as DeepSeek-V3 mixes dense attention layers with MLA layers, so
its MLA group is replicated by a part of the TP group only. Such a group does
not meet the `tp_replicas` condition and is not broadcast.

The first three conditions and the flag are known before the KV caches are
registered. When one of them fails, the worker never builds the broadcast and
keeps vLLM's between-step polling. When they all hold, the worker creates the
dedicated communication group as it registers the KV caches and opts out of
the polling, even if its KV cache groups or its transfer mode rule the
broadcast out later. Such a group is never used.

## Costs

- A step in which the TP group holds a retrieve adds two short broadcasts and
  one broadcast per KV unit. That includes the steps that run no forward pass
  while a request waits for its KV.
- The dedicated group takes one more communicator per TP group. Creating the
  group is a collective call at start-up, and the backend initializes its
  communicator at the first broadcast.
- The root allocates the contiguous copy of each unit. A peer allocates the
  temporary buffer of each unit.
- The prelude and the header are device tensors. A peer reads them on the
  host, which synchronizes the host thread of the peer with the device twice
  per drain.
- A peer receives every block that the retrieve fills. That includes the block
  that holds the first retrieved token, whose earlier tokens the peer already
  computed. Every rank holds the same KV, so overwriting them is safe.
- A worker that may broadcast reports finished transfers only once per engine
  step. It does not take part in the polling that vLLM runs between steps.

## What it does not change

- Stores. The worker adapter already stores a replicated group once per TP
  group.
- Lookups. Every rank still looks up its own prefix and reserves its own read
  locks.
- The copy of the server. The server copies the KV into the blocks of the root
  as it does for any retrieve.

## Tests

The tests run on CPU tensors with a fake communication group. Neither the
creation of the dedicated group's communicator nor the broadcast has run on a
device yet.

- `tests/v1/multiprocess/test_retrieve_lock_only.py` (11 tests): a lock-only
  retrieve returns the read locks of the lookup, skips auxiliary object
  groups, and leaves the copying mode unchanged. The RPC carries the mode on
  every transport.
- `tests/integration/vllm/test_tp_retrieve_broadcast.py` (40 tests): the drain
  with a fake group. The KV reaches every peer, blocks that the engine
  already holds stay untouched, a pending retrieve resolves in a later drain,
  and a failure or an unhealthy root fails the retrieve on every rank. A peer
  whose blocks differ from the ones of the root, or that holds a retrieve the
  root never resolves, fails that retrieve. The layout checks have one test
  per reason. `create_broadcast_group()` has its own tests: it makes the group
  as a sibling of the tensor-parallel group, and a broadcast names its source
  by its global rank.
- `tests/integration/vllm/test_vllm_mp_adapter_tp_broadcast.py` (40 tests):
  the worker adapter with a stubbed client, transfer context and communication
  group. The root copies and a peer only returns its locks. The group is
  created once, when the KV caches are registered, and only when the worker
  may broadcast; a worker without a group does not broadcast. An unhealthy
  worker leaves its retrieve to the TP group. A retrieve is reported once, in
  the same step on every rank, by `get_finished()` alone: between the submit
  and the report the tests call no other connector method, as in a step
  without a forward pass. Unregistering the KV caches drops the broadcast and
  keeps the group, and registering them again keeps both. Every reason for not
  broadcasting has a test. The connector opts a worker that may broadcast out
  of the polling of vLLM and keeps polling the other workers.
