# FILE_DMA: file reads straight into GPU memory

Status: implemented, tested only in cuFile's compatibility mode. It adds public
classes, so it needs approval from a CODEOWNER of the paths below.

On unified-memory hosts `FILE_DMA` reads a borrowed file into pinned host memory
that the kernels read directly
([fs_native_borrow.md](../../distributed/l2_adapters/fs_native_borrow.md)).
Elsewhere it reads into registered GPU staging through cuFile, which this
document describes.

```text
remote storage --RDMA--> local NIC --PCIe P2P--> GPU staging --kernels--> paged KV
                 file system client + cuFile         LMCache
```

LMCache calls `cuFileRead(file, GPU address)`. The file system client moves the
bytes. LMCache holds no network code, and nothing in it names a file system.

## Goals

- One engine for every file system cuFile supports: NFS over RDMA, WekaFS,
  Lustre, BeeGFS, Storage Scale, and local NVMe.
- Discrete GPUs, without host staging in LMCache.
- A failed or short read never reaches the KV cache.
- No owned L1 space for a load: views stay in the `(STORAGE, SHADOW)` L1.

## Not in this change

- **Reads straight into the engine's KV blocks.** The MP server only has them
  through CUDA IPC, and that memory could not be registered with the NIC. Staging
  plus a scatter stays.
- **Reads at lookup or prefetch.** The engine may retrieve much later, and the
  bytes would hold scarce GPU staging until then.
- **GPU-direct stores.** Stores keep the copy adapter: DRAM L1, then POSIX writes.
- **AMD and Intel GPUs.** The seam below allows them; only CUDA is planned.

## Retrieve

```text
lookup    fs_native: key exists -> lock
prefetch  bind a (STORAGE, SHADOW) view: lease, path, size. No I/O.
retrieve  1. group steps into waves; a wave fills one half of the GPU staging
          2. read_many(region_id, targets): cuFileRead on I/O threads
          3. the watcher thread sees every read of the wave succeed
          4. queue the wave's kernels on the cache context's stream
          5. record an event; the half is reusable once it completes
release   free the view -> lease ends -> key can be evicted
```

Waves, halves, lease checks, failure handling and `close` are what
`NicDmaContext` does today. Both engines read bound objects into registered GPU
staging with `BorrowedMemoryObj.read_many`; only registration differs. So
`FileGpuDmaContext` extends `NicDmaContext` and overrides its three staging
hooks: alignment, register and deregister.

### Why the reads are not queued on the CUDA stream

`cuFileReadAsync` can queue a read on a stream. This design uses blocking
`cuFileRead` on I/O threads, and queues only the kernels:

| | Blocking read, then kernels | `cuFileReadAsync` on the stream |
|---|---|---|
| Failed read | Known before the kernels are queued | Known after they are queued, unless the stream is drained first |
| Stalled read | Holds one staging half | Blocks everything behind it on that stream |
| Parallel reads | One per I/O thread | One per stream, so several streams are needed |
| GPU-direct support | The base cuFile call | Must be confirmed per file system (open question 1) |

The cost is one host round trip per wave between the last read and its kernels.
`ctypes` releases the GIL during the call, so reads do not stall the server.

## Interfaces

```python
# lmcache/v1/gpu_connector/file_reader.py
class FileTarget(NamedTuple):
    path: str
    size: int            # payload bytes
    offset: int          # in the region; a multiple of ALIGN_BYTES

class CuFileReader:
    """Reads files on its own threads into regions of GPU memory."""

    align_bytes = 4096
    def has_region(self, region_id: int) -> bool: ...
    def register_region(self, buffer: torch.Tensor) -> int: ...
    def deregister_region(self, region_id: int) -> None: ...
    def read_many(self, region_id: int, targets: Sequence[FileTarget]) -> PendingRead: ...

def get_gpu_file_reader() -> CuFileReader: ...
```

- It uses the cuFile backend of the GDS slab.
- There is one reader per process. The adapter's `read_many` maps views to paths
  and calls it; `FileGpuDmaContext` registers its staging with it. Neither knows
  the other.
- `BorrowedMemoryObj.read_many(region_id, targets)` keeps its signature. On this
  path `region_id` is a reader region id, not a host address; the adapter asks
  the reader whether it knows the id.

### Alignment

- Every read has a 4 KiB aligned file offset, length and staging offset. BeeGFS
  rejects unaligned GPU-direct requests.
- The length is the payload rounded up to 4 KiB, and staging regions leave room
  for it. A file may end before that, so a read succeeds if it returned at least
  the payload size.
- One registration covers at most 16 MiB, so a larger object is split at
  registration boundaries, as `GDSContext` does.
- Borrow mode still refuses a file system whose `statvfs().f_bsize` is over
  64 KiB. This path does not need that limit: `f_bsize` is a preferred I/O size,
  not a DMA alignment, and VAST over NFS reports 1 MiB. Lifting it is follow-up
  work.

### File handles

An object is one file, so each read needs an open and a `cuFileHandleRegister`.
The reader opens, registers, reads and closes per object. A handle cache would
need a size limit and invalidation on delete, so it is added only if the cost
matters on a remote mount.

## Configuration

No new option. The existing pair of adapters stays:

```bash
lmcache server \
  --l1-manager '{"type":"DRAM","tag":"dram","size_gb":32}' \
  --l1-manager '{"type":"SHADOW","tag":"files","segment":"storage"}' \
  --l2-adapter '{"type":"fs_native","base_path":"/mnt/beegfs/kv","load_mode":"borrow"}' \
  --l2-adapter '{"type":"fs_native","base_path":"/mnt/beegfs/kv"}'
```

`build_dma_contexts` asks whether the device has unified memory: with it,
`FILE_DMA` uses host staging, and without it GPU staging.

### GPU-direct or compatibility mode

cuFile can fall back to a copy through host memory without an error. That is
useful in production and misleading in a benchmark. The fallback is controlled by
`allow_compat_mode` in the file `CUFILE_ENV_PATH_JSON` names, and LMCache does not
override it. With it off, a GPU buffer or mount that cuFile refuses fails instead
of falling back.

## Failures

| Event | Result |
|---|---|
| cuFile missing, or the staging cannot be registered | Registering the engine's KV cache fails |
| Mount refused by cuFile | Same as an open failure, at the first retrieve |
| Open fails, read error, or short read | Wave fails; no kernels for it; the request reports `FAILED` and the engine applies its load-failure policy |
| Another server deleted the file | Same as an open failure |
| Lease ends during a read | Wave fails; its staging half is not reused until the read stops |
| A read never returns | Its staging half is abandoned and stays registered, as in `NicDmaContext` |

Waves queued before the failure may already have written their KV blocks, as with
`NIC_DMA` today.

## Relation to other engines

| Engine | Source | Lands in |
|---|---|---|
| `NVME_DMA` | One preallocated slab file | GPU staging |
| `NIC_DMA` | A peer server's DRAM | GPU staging |
| `FILE_DMA` | One file per object, any cuFile file system | GPU staging |
| `FILE_DMA` on unified memory | One file per object | Host staging |

A slab has one owner and is cleared at startup. Files survive a restart and
can be shared by several servers, which is why remote storage uses files.

## Testing

- **No GPU:** which context each kind of device gets; that a cuFile error or a
  short read is a failure.
- **Reader, on a GPU:** payload sizes on and off a 4 KiB boundary and above
  16 MiB; missing and truncated files.
- **End to end, compatibility mode:** 12 of 12 prompts give the text, logprobs and
  cached token count of a DRAM L1.
- **Not tested:** GPU-direct (`allow_compat_mode: false` and a rise in the
  `nvidia-fs` counters), a remote file system, and a stalled read.

### Results

One H200, one local NVMe drive, compatibility mode, Llama-3.1-8B. Median of three
runs; under load each request reuses an 8k-token prompt.

| | No cache | `FILE_DMA`, GPU staging |
|---|---|---|
| TTFT, 2k tokens | 50 ms | 67 ms |
| TTFT, 8k tokens | 223 ms | 198 ms |
| TTFT, 16k tokens | 496 ms | 373 ms |
| TTFT, 32k tokens | 1222 ms | 722 ms |
| p99 TTFT, 5 requests/s | 2956 ms | 999 ms |

Loads ran at about 6.5 GB/s, the limit of the one drive. A gain from GPU-direct has
to come from storage faster than that.

## Open questions

1. Does `cuFileReadAsync` run GPU-direct on the file systems we care about, or only
   in compatibility mode? If it does, is it faster than blocking reads?
2. Is opening and registering one file per object cheap enough on a remote mount?
3. Should unified-memory hosts move to this path too, so that one path remains?
4. `fs_native` stores use `O_DIRECT` only if the length is a multiple of `f_bsize`.
   Should stores also use 4 KiB, so that writes bypass the page cache on VAST?
