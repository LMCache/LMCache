# NIC DMA write

NIC DMA could only read: a peer's objects into GPU staging, then a scatter. This
adds the other direction. `NicDmaContext` gathers KV from the paged cache into its
GPU staging and writes the staging to host memory registered with the transfer
channel, with one RDMA WRITE through the NIC.

Two users sit on it:

| User | State | Target of the write |
|---|---|---|
| Offload to the server's own DRAM L1 | In this change, opt-in per L1: `"transfer_engine": "nic_dma"` in its `--l1-manager` entry | The local L1, through the channel's local client |
| GDR write to a peer | Not implemented, see [GDR write](#gdr-write-to-a-peer) | A peer's L1 |

Why the local L1: a NIC registration of host memory costs no GPU memory, while
pinning the L1 for CUDA costs about 2 MiB of GPU memory per pinned GiB on every
GPU. NIC DMA is the transfer path that works without the pinning. The L1 is
still pinned today; see [Not done](#not-done). It is also the user that lets the
write be tested on a real NIC with one server.

```mermaid
flowchart LR
  kv["Paged KV cache"] -- "gather kernels" --> staging["GPU staging<br/>(registered with the NIC)"]
  staging -- "RDMA WRITE" --> l1["DRAM L1<br/>(registered with the NIC)"]
  l1 -- "RDMA READ" --> staging
  staging -- "scatter kernels" --> kv
```

## The write

`NicDmaContext._store` runs one store step. It blocks, so `finish_write` and
`abort_write` stay stream callbacks queued after the transfer returned:

1. Take a free staging half.
2. Queue the step's gather kernels into the half and wait for the stream.
3. Start one write for the step's chunks, each from its staging offset, and
   poll the transfer until it stopped.

Each step is written on its own. The context does not know what kind of object
it moves: it calls `write_many` on a store's objects and `read_many` on a
retrieve's, grouped by `source`. A store step whose objects report
`can_write_many` False raises `NotImplementedError` before anything is gathered.

| What fails | Result |
|---|---|
| A gather kernel launch, or the stream wait | The store raises; nothing is written. The half is reused once the stream passed the queued kernels. |
| The write | `RuntimeError`; the handler queues `abort_write`. |
| The write does not stop within 35 s (it cancels itself earlier) | `UnconfirmedDMAError`; the reservations are kept and the half is reused only once the write stopped. |
| The transport cannot report the write's state | The write is cancelled; if the transport does not confirm the cancel, as above: `UnconfirmedDMAError`. |
| No half frees up in 35 s, or both halves are held by stores that failed | `RuntimeError`, in the second case at once. A retrieve is then reported failed and its blocks are recomputed. |

`close` waits for a store's gather and write before it releases the staging. A
read or write of the server's own L1 has no lease that ends the wait, so `close`
waits at most 35 s for one the transport never reports stopped, and then leaves
the staging registered. A status query that raises, including on a closed
client, does not count as stopped.

## Local DRAM L1

There is no separate engine or context for it: the transfer is the same whether
the registered DRAM is a peer's or the server's own. `MemoryObj` carries the
entry for both:

| Member of `MemoryObj` | Default | `BorrowedMemoryObj` (a peer's object) |
|---|---|---|
| `source` | `""`, this server | The peer it was bound to |
| `read_many(region_id, targets)` | The read registered for the object's L1, else `NotImplementedError` | The adapter's read, under the lease |
| `write_many(region_id, targets)` | The write registered for the object's L1, else `NotImplementedError` | Not registered: a peer's objects cannot be written yet |
| `can_write_many` | Whether the object's L1 has a write registered | False |

`register_local_l1` registers both transfers for the DRAM L1 with
`set_l1_region_transfers`: one `submit_read` or `submit_write` on the channel's
local client between the region and the objects' L1 offsets, with no lease. Such
a transfer is cancelled after 30 s.

### Transfer channel

The server talks to itself through its transfer channel:

- `TransferChannelContext.get_local_transfer_channel_client()` returns a client
  whose remote side is the context's own L1. With `nixl` the agent names itself
  as the remote agent: no second agent, no handshake, no server.
- `submit_write` takes `local_region`, like `submit_read`, so the source can be
  the GPU staging.
- A channel without a local client (`mooncake`) is refused at server startup.
- A context created with an empty `listen_url` starts no server. Without P2P the
  server creates such a context for the L1 at startup. With P2P its
  context, which registered the same L1, is used.

On one host UCX still picks the NIC: measured on a B300 with a ConnectX-8, with
the default `UCX_TLS`, both directions run as zero-copy `rc_mlx5` RMA between
GPU memory and host memory at about 55 GiB/s per GPU. Set `UCX_NET_DEVICES` to
the NIC next to the GPU.

### Engine choice

`ENGINE_BY_MEMORY_TAGS` still maps `(DRAM, LOCAL)` to `GPU_DMA`. An engine always
serves one L1, so the choice is a key of that L1's entry:
`--l1-manager '{"type":"DRAM","tag":"_default","size_gb":256,"transfer_engine":"nic_dma"}'`
(`L1ManagerConfig.transfer_engine`; there is no server-wide flag, and the
legacy `--l1-size-gb` flags cannot name an engine). Only a DRAM entry accepts
the key, and only the first L1 may name an engine.

The server and the config do not know the engines. Each engine an L1 can name
has an `L1Registration` in `engines.py`:

| Engine | `registers_with_device` | `register(l1 id, l1 description)` |
|---|---|---|
| `GPU_DMA` | True: the pinned allocation is the GPU's registration | Nothing more to do |
| `NIC_DMA` | False | `register_local_l1`: registers the L1 with the transfer channel and gives its objects `read_many` and `write_many` |

At startup the server asks `l1_registration(name).registers_with_device` before the L1
is allocated, and after P2P has created its transfer channel calls
`choose_l1_engine(name, id, description)`, which runs the engine's `register`
and records the engine for that L1's id. A name without a registration is
refused. Another engine joins by adding its registration; the server does not
change.
`build_dma_contexts` and `select_engine` look an
L1's id up there before its memory tags, so the transfer modules are unchanged.
The server forgets the choice at close. The
unfull-chunk L1 has the same tags but is not registered with the channel, so it
keeps `GPU_DMA`, as does an object no L1 owns.

### Retrieve

The waves, the two staging halves, failures and `close` are those of
`NicDmaContext`. As for a peer's objects, a retrieve step must run inside
`retrieve_dma_contexts`.

## GDR write to a peer

`NicDmaContext.run_step` still raises `NotImplementedError` for a store of a
peer's objects. The write mechanics above are not what is missing; the protocol
around them is:

1. A store target on the peer. Today a store reserves in a local L1 only; the
   shadow L1 has no writable placeholder.
2. Reserve before the write: `p2p_reserve_write` on the peer returns the L1
   addresses, as the DRAM P2P store in `p2p_l2_adapter.py` already does.
3. `write_many` for a peer's object, bound by the adapter like its `read_many`:
   `submit_write` on that peer's client with `local_region` set to the staging.
4. Commit after the write: `p2p_finish_write` with the write's result, and the
   same call to drop the reservation when the store fails or is unconfirmed.

## L1 not registered with the device

Why the local L1 uses this path at all. The L1's host pages are pinned either
way; what differs is who holds their page table:

| | Registered with | Page table lives in |
|---|---|---|
| `gpu_dma` | The GPU (CUDA pinned memory) | GPU memory, in proportion to the L1 size |
| `nic_dma` | The NIC (memory registration) | The host and the NIC |

With `gpu_dma` that GPU memory comes out of what the engine can give its running
KV cache. With `nic_dma` it does not: the registration counts only against the
host's locked-memory limit and the NIC's translation entries.

So a `nic_dma` L1 is not registered with the GPU; there is no separate flag.
Because its registration says `registers_with_device = False`, the server sets
`L1MemoryManagerConfig.register_with_device = False` and turns lazy allocation off:
the arena is plain anonymous memory, allocated at once. SHM and hugepages are
rejected for it.

Measured on one B300, L1 allocated in full, server alone:

| L1 | Engine | GPU memory used | Start-up |
|---|---|---|---|
| 256 GiB, registered with the GPU | `gpu_dma` | 1,140 MiB | 93 s |
| 32 GiB, registered with the GPU | `gpu_dma` | 690 MiB | 17 s |
| 256 GiB, registered with the NIC only | `nic_dma` | 4 MiB | 120 s |

So pinning costs about 2 MiB of GPU memory per GiB of L1. Against that, each
cache context of `nic_dma` holds 512 MiB of GPU staging. With one engine the two
cancel at about 256 GiB: a full run had the same total GPU memory either way.
The saving only shows above that size, which has not been measured.

Start-up is not faster yet: registering with the NIC faults in and pins every
4 KiB page. Hugepages would cut that, but a hugepage L1 cannot skip the
device registration yet.

## Not done

- No measurement with an L1 larger than 256 GiB, where the L1 without GPU registration should
  free GPU memory, and none of the engine running with a larger KV cache.

- The unfull-chunk L1 is not registered, stays registered with the GPU and uses host/GPU copies.
- A store writes one step at a time and waits for each write; it neither batches
  steps into one write nor overlaps the next gather.
  Each chunk costs a stream wait, a write and a blocking poll on the instance's
  worker. Store throughput has not been compared with `GPU_DMA`; the 55 GiB/s
  above is the raw transfer, measured outside the server.
- Each cache context allocates and registers its own 512 MiB of GPU staging
  (`NIC_STAGING_BYTES`), in addition to the `GPU_DMA` staging.
- An L1 that grows lazily is registered whole, as P2P does.
