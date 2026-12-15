# Transfer Channel Design

This document describes the **transfer channel** abstraction
(`lmcache/v1/distributed/transfer_channel/`): its public API, how a read and a
write flow end to end, the nixl-backed implementation, and how to add a new
implementation.

It is intended for developers using the transfer channel to move L1 memory
objects between peers, or implementing a new transport backend.

## Purpose

The transfer channel provides **peer-to-peer reads and writes** of registered
L1 memory. A peer registers its L1 buffer once, exchanges metadata with another
peer during a handshake, and can then read arbitrary `(offset, size)` regions
out of the remote peer's L1 buffer into its own, or write regions of its own
buffer into the remote peer's. Both directions are one-sided RDMA: the remote
peer is not involved in completing a transfer. Who may write where is decided
above this layer (a P2P store first obtains a write reservation for the remote
region from the peer's cache server).

The abstraction is transport-agnostic; the only implementation today is
[`nixl`](#nixl-implementation) (RDMA/UCX via the NIXL bindings).

## Architecture Overview

```
            ┌──────────────────────────────────────────────┐
            │            TransferChannelContext              │
            │  (one per peer; owns the transport + L1 reg.)  │
            │                                                │
            │  get_transfer_channel_server()  ── singleton ──┼──► TransferChannelServer
            │  get_transfer_channel_client(peer_url) ────────┼──► TransferChannelClient (per peer)
            │  remove_transfer_channel_client(peer_url)      │
            │  get_transfer_channel_address([(off,size)…])   │
            │  get_num_connected_clients()                   │
            │  close()                                       │
            └───────────────┬──────────────┬─────────────────┘
                            │              │
              one per ctx   │              │  one per remote peer
                            ▼              ▼
                ┌────────────────┐   ┌────────────────────────┐
                │ ...Server      │   │ ...Client              │
                │ handshake REP  │   │ submit_read(local,     │
                │ (metadata only)│   │             remote)    │
                │                │   │ submit_write(local,    │
                │                │   │              remote)   │
                │                │   │ query_status(id)       │
                │                │   │ close()                │
                └────────────────┘   └────────────────────────┘
```

Each peer constructs **one** `TransferChannelContext`. The context eagerly owns
exactly one `TransferChannelServer` (bound at construction) and a set of
`TransferChannelClient`s keyed by peer url, created lazily on first use.

The context is also available as a **process-global singleton** through the
package-level lifecycle functions (see [Global lifecycle](#global-lifecycle)),
which is the normal entry point for application code.

## Public API

All names below are exported from
`lmcache.v1.distributed.transfer_channel` (`__init__.py`).

### Data types (`api.py`)

| Type | Fields | Notes |
|---|---|---|
| `TransferChannelAddress` | `offset: int`, `size: int` | A transfer-channel address (frozen). `offset` is relative to the L1 base. Wrapped in a class for future extensibility. |
| `TransferChannelTransferResult` | `finished: bool`, `succeeded_mask: list[bool]` | Result of `query_status` for a read or a write. `is_finished()` accessor. `succeeded_mask` holds a per-object success flag aligned with the submitted addresses; empty while in flight. |

### Abstract interfaces (`abstract.py`)

- **`TransferChannelContext`** — owns the server and clients; translates L1
  `(offset, size)` objects into transfer-channel addresses.
  - `get_transfer_channel_server() -> TransferChannelServer`
  - `get_transfer_channel_client(peer_advertise_url: str) -> TransferChannelClient`
    — get or create a client to the peer. Note: for bidirectional transports
    (like NIXL) the client may instead be created *passively* when the peer
    dials this context's server; this is transparent to the caller.
  - `remove_transfer_channel_client(peer_advertise_url: str) -> None`
    — discard the peer's client when reads from it are no longer needed (e.g.
    its owning L2 adapter is being removed) and free its resources. Outstanding
    task ids for that client become invalid; a later
    `get_transfer_channel_client` returns a fresh one. A no-op for an unknown
    peer.
  - `get_transfer_channel_address(lmcache_addresses: list[tuple[int, int]]) -> list[TransferChannelAddress]`
    — validate `(offset, size)` pairs against the registered region and convert.
  - `get_num_connected_clients() -> int`
  - `close() -> None`
- **`TransferChannelServer`** — listens for peer connections and exchanges
  transfer metadata during the handshake. `close()` frees its resources.
- **`TransferChannelClient`** — reads from and writes to one remote peer's
  memory.
  - `submit_read(local_addresses, remote_addresses) -> int` — returns a task id.
    The two address lists must have equal length; element *i* of `remote` is read
    into element *i* of `local`.
  - `submit_write(local_addresses, remote_addresses) -> int` — returns a task
    id. Element *i* of `local` is written into element *i* of `remote`; the two
    must have the same size.
  - `query_status(task_id: int) -> TransferChannelTransferResult` — one query
    for both directions; a task id says nothing about its direction.
  - `close() -> None`

  Read and write task ids share one id space per client, and a finished task
  is forgotten after the query that reported it.

### Global lifecycle (`__init__.py`)

The normal way application code obtains a context:

| Function | Purpose |
|---|---|
| `initialize_transfer_channel_context(transfer_channel_type, l1_memory_desc, listen_url, advertise_url, **kwargs)` | Create the process-global context via the registered factory. Raises if one already exists, or if the type is unknown. `**kwargs` are forwarded to the factory (e.g. `backends=["UCX"]` for nixl). |
| `get_transfer_channel_context()` | Return the global context (raises if not initialized). |
| `delete_transfer_channel_context()` | Close and clear the global context. |

`listen_url` is the `host:port` this peer's singleton server binds to;
`advertise_url` is the `host:port` this peer announces as its identity (the key
peers store its reverse client under). `l1_memory_desc` is an
`L1MemoryDesc(ptr, size, align_bytes)` (`distributed/internal_api.py`),
typically obtained from `L1MemoryManager.get_l1_memory_desc()`.

### Extra memory regions

L1 is registered once and is the only memory peers see. To read into other
local memory (e.g. GPU memory), register it on the same context:

```python
region = ctx.register_memory_region(ptr, size, device_id)  # GPU index; None = host
local = ctx.get_transfer_channel_address(addrs, region=region)
client.submit_read(local, remote, local_region=region)
ctx.deregister_memory_region(region)
```

Without `region`, calls use L1. One read targets one region, and a
region's size must be a multiple of the L1 alignment. Only `nixl` supports
extra regions, and only for reads: `submit_write` always sends from L1.

## How a read flows

1. **Register.** Each peer builds a context, which registers its whole L1 buffer
   with the transport and binds its handshake server.
2. **Connect / handshake.** The reader calls
   `get_transfer_channel_client(peer_url)`. If no client exists, the context
   dials the peer's server and exchanges transport metadata (agent identity and
   the serialized transfer-descriptor list covering the whole buffer).
3. **Translate addresses.** Both sides express objects as `(offset, size)` pairs
   relative to their own L1 base. The reader converts its **local**
   (destination) addresses via `get_transfer_channel_address(...)`. **Remote**
   (source) addresses are constructed directly as `TransferChannelAddress`
   instances (they refer to the peer's region, so they are not validated against
   the local region).
4. **Submit + poll.** `submit_read(local, remote)` returns a task id; the caller
   polls `query_status(task_id)` until `is_finished()`. The result's
   `succeeded_mask` holds a per-object success flag aligned with the submitted
   addresses (all `True` on success, all `False` on error).

> **Alignment contract.** Object offsets must be aligned to the registered
> `align_bytes`, and the reader and the peer must use the **same** `align_bytes`,
> because the page-index math used to address the remote buffer is computed
> against the reader's alignment but indexes the peer's page-granular descriptor
> list.

## How a write flows

A write is the read flow with the data direction reversed; steps 1-3 are the
same (register, connect, translate the **local** source addresses, build the
**remote** destination addresses directly).

4. **Submit + poll.** `submit_write(local, remote)` returns a task id; the
   caller polls `query_status(task_id)` until `is_finished()`. The result
   has the same shape as a read result.

The channel does not know whether the remote region is free. A caller that
pushes objects into a peer's L1 (the P2P store path) must first have the peer
reserve those objects, so the addresses it writes to are staging buffers that
nothing else reads, and must tell the peer afterwards whether to commit or
discard them. The channel only moves the bytes.

## nixl implementation

`impl/nixl_impl.py` implements the abstraction over the NIXL bindings (UCX by
default). It self-registers under the type name `"nixl"` at import time. Notable
points:

- **One agent per context.** The context creates a single `nixl_agent`, registers
  the whole L1 buffer once, and builds a page-granular transfer-descriptor list
  over `[base, base+size)` using `align_bytes` as the page size.
- **Handshake over ZMQ.** Metadata is exchanged over a ZMQ `REP`/`REQ` socket
  (not the LMCache request transport, which would be overkill and would leak
  transfer-channel functions into it). The messages are a small `msgspec` tagged union
  (`InitReq`/`InitResp`, `MemRegReq`/`MemRegResp`).
- **Passive client creation.** When a peer dials this context's server and sends
  its descriptor list, the server registers a reverse `NixlTransferChannelClient`
  for that peer, so transfers can flow in either direction after a single
  handshake.
- **One transfer path.** Reads and writes share the submit and poll code; the
  only difference is the `"READ"` / `"WRITE"` operation handed to
  `make_prepped_xfer`. The Mooncake implementation does the same with
  `batch_transfer_async_read` / `batch_transfer_async_write`.
- **Address → page indices.** `addresses_to_indices` turns `(offset, size)` into
  the list of page indices `[offset/align, …]`, expanding multi-page objects.
- **Handshake timeout.** The dialing side sets a `RCVTIMEO` of
  `_HANDSHAKE_TIMEOUT_MS` (60 s) on the handshake socket. A wrong/unreachable
  url or a blocked port therefore raises a clear `TimeoutError` instead of
  hanging forever. The server's `_serve_loop` polls with a 1 s timeout so it can
  observe shutdown.
- **Abandoned transfers.** A caller that gives up on a transfer (the P2P
  adapter does so when a load or store times out) calls `abandon(task_id)`
  instead of dropping the task id, which would keep the NIXL handle until the
  client closes. The client keeps the handle and, before its next transfer
  is posted, releases the abandoned ones that have ended, logging any error
  instead of failing that transfer; `close` releases the rest before the
  remote handle. `abandon` does not stop the transfer or change who owns
  its buffers: the P2P adapter still quarantines a timed-out load's
  destination and reports a timed-out store to the peer as failed.
- **Transfer lanes (opt-in).** By default all transfers to a peer go through
  one UCX worker and its endpoint to that peer. Work posted on one endpoint
  is largely served in order, so a short read posted after a long one waits
  for it. With `transfer_lanes = N > 1` (`--p2p-transfer-lanes`):
  - *Threads and workers.* The context creates the UCX backend with
    `num_workers=N` and posts every transfer from one of N lane threads
    (`TransferLanes`). The UCX backend binds each posting thread to a worker
    in round-robin order, and only lane threads post, so lane `i` keeps
    worker `i` and its QPs. This binding is UCX backend behaviour, not a
    NIXL API contract; if it changed, lanes would share workers and lose the
    latency gain, but data would still move correctly. A lane thread polls
    for the next post for 1 ms before it sleeps, because waking a sleeping
    thread costs up to about a millisecond on hosts with deep CPU idle
    states.
  - *Lane choice.* A transfer goes to the lane with the fewest bytes in
    flight, so no size threshold is needed. The bytes count from the post
    until a query reports the task finished (or raises its error), it is
    cancelled, its client closes, or, for an abandoned transfer, a submit
    releases it after it ends. Lanes are shared by all peers, so any
    client's submit reaps every client's ended abandoned transfers; a peer
    that gets no more traffic does not keep stale bytes on a lane.
  - *Thread safety and shutdown.* The agent uses `NIXL_THREAD_SYNC_RW`,
    because completions are polled from the caller's thread while the lanes
    post. The lane threads start last in the context constructor, so a
    failed constructor leaves none running. `close` first runs the posts
    already queued and stops all lane threads, then closes the clients.
  - The NIXL Python API cannot choose a worker per transfer (the UCX plugin
    reads `worker_id` only from the C++ `customParam`); once it can, the
    caller can post directly and the lane threads can go
    (ai-dynamo/nixl#2926).

  ```text
  caller ── submit_read(512 MB) ─▶ lane 0 (512 MB in flight) ─▶ UCX worker 0 ─▶ QP 0
         ├─ submit_read(256 MB) ─▶ lane 1 (256 MB in flight) ─▶ UCX worker 1 ─▶ QP 1
         └─ submit_read(16 MB)  ─▶ lane 2 (idle → 16 MB)     ─▶ UCX worker 2 ─▶ QP 2
  ```

## Extending: add a new transfer channel implementation

Implementations live under `impl/` and **self-register a factory** with the
registry in `factory.py`. There is no central switch statement to edit.

1. **Implement the three interfaces** from `abstract.py`
   (`TransferChannelContext`, `TransferChannelServer`, `TransferChannelClient`)
   and use the `api.py` data types. Put the module under `impl/`. If it wraps a
   third-party library, name the module after the *implementation*, not the
   library it wraps (e.g. `nixl_impl.py`, not `nixl.py`, to avoid colliding with
   the third-party `nixl` package).

2. **Provide a factory and register it** at module import time:

   ```python
   from lmcache.v1.distributed.transfer_channel.factory import (
       register_transfer_channel_factory,
   )

   def create_my_transfer_channel_context(
       l1_memory_desc, listen_url, advertise_url, **kwargs
   ):
       return MyTransferChannelContext(...)

   register_transfer_channel_factory("mytype", create_my_transfer_channel_context)
   ```

   The factory is always called with the keyword arguments `l1_memory_desc`,
   `listen_url`, `advertise_url`, plus any implementation-specific keyword
   arguments forwarded by the caller. Registering a duplicate type raises
   `ValueError`.

3. **Make the module import-loaded** so the registration runs. Add it to
   `impl/__init__.py` (which the package `__init__.py` imports eagerly). Keep the
   heavy/optional third-party import lazy (inside the context constructor), so
   importing the module to register the factory does not require the dependency
   to be installed.

   Mooncake follows this rule: factory discovery registers `mooncake_te`
   without importing its optional SDK. Selecting `mooncake_te` imports the
   SDK when the context is created; missing SDK dependencies are reported then.

4. **Use it** via `initialize_transfer_channel_context("mytype", …)`. The
   `transfer_channel_type` is a plain string identifier (not a module path); it
   is resolved through the registry, and unknown types raise a `ValueError`
   listing the registered types.

`register_transfer_channel_factory` and the internal
`create_transfer_channel_context` live in `factory.py` and are deliberately
**not** part of the package's public `__all__` — implementations import the
register function directly from `factory`, and `initialize_transfer_channel_context`
is the public creation entry point.

## Testing

- Unit tests for the data types, factory registry, and global lifecycle:
  `tests/v1/distributed/transfer_channel/test_api.py`,
  `test_factory.py`, `test_context_lifecycle.py`.
- Integration tests for the nixl implementation (guarded by
  `pytest.importorskip("nixl")`, public interface only):
  `tests/v1/distributed/transfer_channel/test_nixl_impl.py`.

## Related

- Throughput benchmark tool: `lmcache/tools/transfer_channel_benchmark/`
  (design/usage symlinked at `docs/design/tools/transfer_channel_benchmark/`).
  Its `--op write` mode exercises `submit_write` across hosts and verifies the
  bytes on the receiving side.
