# LOCAL_NIC_DMA

`LOCAL_NIC_DMA` moves KV between GPU memory and the server's own DRAM L1 through
the RDMA NIC instead of host/GPU copies. It is off by default;
`--dram-l1-transfer-engine nic_dma` turns it on. It needs `nixl` and a NIC that
can register GPU memory.

Why: a NIC registration of host memory costs no GPU memory, while pinning the L1
for CUDA costs about 2 MiB of GPU memory per pinned GiB on every GPU. This engine
is the transfer path that works without the pinning. The L1 is still pinned
today; see [Not done](#not-done).

```mermaid
flowchart LR
  kv["Paged KV cache"] -- "gather kernels" --> staging["GPU staging<br/>(registered with the NIC)"]
  staging -- "RDMA WRITE" --> l1["DRAM L1<br/>(registered with the NIC)"]
  l1 -- "RDMA READ" --> staging
  staging -- "scatter kernels" --> kv
```

## Transfer channel

The server talks to itself through its transfer channel:

- `TransferChannelContext.get_local_transfer_channel_client()` returns a client
  whose remote side is the context's own L1. With `nixl` the agent names itself
  as the remote agent: no second agent, no handshake, no server.
- `submit_write` takes `local_region`, like `submit_read`, so the source can be
  the GPU staging.
- A context created with an empty `listen_url` starts no server. Without P2P the
  server creates such a context for the L1 at startup. With P2P its
  context, which registered the same L1, is used.

On one host UCX still picks the NIC: measured on a B300 with a ConnectX-8, with
the default `UCX_TLS`, both directions run as zero-copy `rc_mlx5` RMA between
GPU memory and host memory at about 55 GiB/s per GPU. Set `UCX_NET_DEVICES` to
the NIC next to the GPU.

## Engine choice

`ENGINE_BY_MEMORY_TAGS` still maps `(DRAM, LOCAL)` to `GPU_DMA`. With the flag, the
server calls `use_nic_dma_for_dram_l1` once at startup, after P2P has created its
transfer channel. It records `LOCAL_NIC_DMA` for one L1 id: the first local DRAM
L1 with a registerable buffer. `build_dma_contexts` and `select_engine` look an
L1's id up there before its memory tags, so the transfer modules are unchanged.
The server forgets the choice at close. The
unfull-chunk L1 has the same tags but is not registered with the channel, so it
keeps `GPU_DMA`, as does an object no L1 owns.

## Retrieve

`LocalNicDmaContext` extends `NicDmaContext`: the waves, the two staging halves,
failures and `close` are the same as for a peer's objects. Only the read differs:
one `submit_read` per wave from the objects' L1 offsets, with no lease.
A read is cancelled after 30 s.

A retrieve step outside `retrieve_dma_contexts` is read before the call returns.

## Store

A store blocks, so `finish_write` and `abort_write` stay stream callbacks queued
after the transfer returned:

1. Take a free staging half.
2. Queue each step's gather kernels into the next free slots of the half.
3. When the half is full, or the run or step ends: wait for the stream, submit
   one `submit_write` for the half, and poll it until it stopped.

A run of full chunks (`maybe_execute_bulky_transfer`) fills the half before each
write. A single step (an unfull chunk) is written by the flush that follows it.

| What fails | Result |
|---|---|
| A gather kernel launch, or the stream wait | The store raises; nothing gathered is written. The half is reused once the stream passed the queued kernels. |
| The write | `RuntimeError`; the handler queues `abort_write`. |
| The write does not stop 5 s after its cancel | `UnconfirmedDMAError`; the reservations are kept and the half is reused only once the write stopped. |
| No half frees up in 30 s | `RuntimeError`. |

## Not done

- The L1 is still pinned for CUDA, so no GPU memory is saved yet.
- The unfull-chunk L1 is not registered and uses host/GPU copies.
- A store waits for each write; it does not overlap the next gather.
- An L1 that grows lazily is registered whole, as P2P does.
