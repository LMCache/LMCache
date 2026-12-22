# FILE_DMA

`FILE_DMA` reads files into the KV cache at retrieve. It serves
`(STORAGE, SHADOW)` L1 views, which `fs_native` binds in
[borrow mode](../../distributed/l2_adapters/fs_native_borrow.md). It only reads.

```mermaid
flowchart TD
  prefetch["Prefetch: bind a view<br/>file path + lease, no I/O"]
  retrieve["Retrieve"]
  device{"Unified memory?"}
  prefetch --> retrieve --> device

  subgraph host["FileDmaContext"]
    hread["View reads itself<br/>native connector"] --> hstage["Pinned host slots"]
  end
  subgraph gpu["FileGpuDmaContext"]
    gread["cuFileRead<br/>on I/O threads"] --> gstage["Half of the GPU staging"]
  end
  device -- "yes" --> hread
  device -- "no" --> gread

  ok{"Every read succeeded?"}
  hstage --> ok
  gstage --> ok
  ok -- "yes" --> kernels["Queue kernels: staging to KV cache"]
  ok -- "no" --> failed["No kernels; the retrieve fails"]
```

The engine knows no file system. An adapter can use it by binding views whose
`source` is `file://<path>` and whose `read_many` takes a host address.

## The two contexts

| | `FileDmaContext` | `FileGpuDmaContext` |
|---|---|---|
| Device | Unified memory, e.g. DGX Spark | Other GPUs; tested on NVIDIA only |
| Staging | Two sets of `max_batch_size` host slots | Two halves of at least 256 MiB, or `max_batch_size` slots each |
| Retrieve thread | Blocks for the reads | Returns; a watcher thread sees the reads finish |
| Overlap | A step's reads with the last step's kernels | A wave's reads with the last wave's kernels |

`FileGpuDmaContext` extends `NicDmaContext`: waves, lease checks, failures and
`close` are the same, and only what reads into the staging differs.

## cuFile reads

- The file system client moves the bytes: straight to the GPU if it supports
  GPUDirect Storage, else through host memory. cuFile falls back silently unless
  `allow_compat_mode` is false in the file `CUFILE_ENV_PATH_JSON` names.
- Offsets and lengths are multiples of 4 KiB. A length is rounded up, so a read
  succeeds if it returned at least the payload.
- One registration covers 16 MiB; a file that crosses one is read in pieces.
- Each read opens and registers its file. There is no handle cache.
- Reads block an I/O thread instead of being queued on the CUDA stream with
  `cuFileReadAsync`. A failed read is then known before its kernels are queued, and
  a stalled one holds one staging half, not the stream.

## Failures

| Event | Result |
|---|---|
| cuFile refuses the staging buffer | Registering the engine's KV cache fails |
| Missing, short or unreadable file | The wave queues no kernels and the retrieve fails |
| Lease ends during a read | Same; the staging half is reused only once the read stops |
| A read never returns | Its staging is never reused or freed |

Waves queued earlier may already have written their KV blocks.
