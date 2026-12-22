# FILE_DMA: file reads straight into GPU memory

Status: **proposal**, not implemented. It changes shared interfaces, so it needs
approval from a CODEOWNER of the paths below before any code.

Today `FILE_DMA` reads a borrowed file into pinned host memory that the kernels
read directly, so it only runs on unified-memory hosts
([fs_native_borrow.md](../../distributed/l2_adapters/fs_native_borrow.md)).
This proposal makes it read into registered GPU staging through cuFile, for
discrete GPUs and remote file systems.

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
staging with `BorrowedMemoryObj.read_many`; only registration differs. The shared
part moves into a base class, and `NicDmaContext` keeps its behavior.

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

Names are open to review.

```python
# lmcache/v1/gpu_connector/file_reader.py
class FileTarget(NamedTuple):
    path: str
    size: int            # payload bytes
    offset: int          # in the region; a multiple of ALIGN_BYTES

class GpuFileReader(ABC):
    """Reads whole files into registered GPU memory."""

    ALIGN_BYTES = 4096
    def register_region(self, buffer: torch.Tensor) -> int: ...
    def deregister_region(self, region_id: int) -> None: ...
    def read_many(self, region_id: int, targets: Sequence[FileTarget]) -> PendingRead: ...
    def close(self) -> None: ...
```

- `CuFileReader` implements it. It shares the process-wide cuFile driver session
  with the GDS slab through the existing `SharedDriver`.
- There is one reader per process, reached the way the transfer channel context
  is. The adapter's `read_many` maps views to paths and calls it; `FileDmaContext`
  registers its staging with it. Neither knows the other.
- `BorrowedMemoryObj.read_many(region_id, targets)` keeps its signature. For
  `FILE_DMA`, `region_id` changes from a host address to a reader region id.

### Alignment

- Every read has a 4 KiB aligned file offset, length and staging offset. BeeGFS
  rejects unaligned GPU-direct requests.
- The length is the payload rounded up to 4 KiB, and staging regions leave room
  for it. A file may end before that, so a read succeeds if it returned at least
  the payload size.
- One registration covers at most 16 MiB, so a larger object is split at
  registration boundaries, as `GDSContext` does.
- The current 64 KiB limit on `statvfs().f_bsize` goes away for this path.
  `f_bsize` is a preferred I/O size, not a DMA alignment: VAST over NFS reports
  1 MiB, and borrow mode refuses it today.

### File handles

An object is one file, so each read needs an open and a `cuFileHandleRegister`.
The first version opens, registers, reads and closes per object. A handle cache is
added only if phase 1 shows the cost matters; it would need a size limit and
invalidation on delete.

## Configuration

No new option. The existing pair of adapters stays:

```bash
lmcache server \
  --l1-manager '{"type":"DRAM","tag":"dram","size_gb":32}' \
  --l1-manager '{"type":"SHADOW","tag":"files","segment":"storage"}' \
  --l2-adapter '{"type":"fs_native","base_path":"/mnt/beegfs/kv","load_mode":"borrow"}' \
  --l2-adapter '{"type":"fs_native","base_path":"/mnt/beegfs/kv"}'
```

`build_dma_contexts` already asks whether the device has unified memory, and
refuses `FILE_DMA` if not. It would instead choose GPU staging there. Hosts with
unified memory keep the host staging path unchanged.

### GPU-direct or compatibility mode

cuFile can fall back to a copy through host memory without an error. That is
useful in production and misleading in a benchmark. The fallback is controlled by
`allow_compat_mode` in the file `CUFILE_ENV_PATH_JSON` names, and LMCache does not
override it. At startup the reader registers a probe file in `base_path`, so a
mount that cuFile refuses fails there and not at the first retrieve.

## Failures

| Event | Result |
|---|---|
| cuFile missing, or the mount refused | Startup fails and names the path |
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
| `FILE_DMA`, proposed | One file per object, any cuFile file system | GPU staging |
| `FILE_DMA`, today | One file per object | Host staging, unified memory only |

A slab has one owner and is cleared at startup. Files survive a restart and
can be shared by several servers, which is why remote storage uses files.

## Test plan

Written before the implementation (`docs/coding_standards.md` Section 5.2).

- **Unit, no GPU:** a fake `GpuFileReader` drives the context. Kernels run only
  after every read of their wave succeeded; short read, error and ended lease each
  report `FAILED` and queue nothing for that wave; staging is not reused while a
  read runs; `close` waits.
- **Reader, on a GPU:** payload sizes on and off a 4 KiB boundary and above
  16 MiB; missing and truncated files.
- **End to end:** same text, logprobs and cached token count as a DRAM L1, with the
  view as the only copy.
- **GPU-direct proof:** `allow_compat_mode: false`, plus a rise in the
  `nvidia-fs` counters for the run.
- **Regression:** the unified-memory path on a DGX Spark, and the `NIC_DMA` tests
  after the shared part moves.

## Phases

1. `CuFileReader` alone. Measure open and register cost, thread count, and
   `cuFileRead` against `cuFileReadAsync`.
2. Move the shared wave code out of `NicDmaContext`, with no behavior change.
3. `FileDmaContext` on GPU staging. Correctness in compatibility mode on local
   NVMe, which uses the same cuFile calls.
4. GPU-direct on a remote file system, compatibility mode off.

### Baseline to beat

One H200, one local NVMe drive, Llama-3.1-8B, median time to first token.
`FILE_DMA` ran in a test copy with its unified-memory check bypassed.

| Path | 8 chunks | 32 chunks | 64 chunks |
|---|---|---|---|
| DRAM L1 | 26-27 ms | 47-48 ms | 75-77 ms |
| GDS slab, compatibility mode | 64-67 ms | 193-196 ms | 366-368 ms |
| `FILE_DMA` today | 69-70 ms | 205-208 ms | 386-389 ms |
| No cache | 57-59 ms | 231-235 ms | 512-520 ms |

The drive was the limit (about 2 GiB at 6 GiB/s for 64 chunks), so GPU-direct on
one drive would change little. The gain has to come from storage faster than that.

## Open questions

1. Does `cuFileReadAsync` run GPU-direct on the file systems we care about, or only
   in compatibility mode? If it does, is it faster than blocking reads?
2. Is opening and registering one file per object cheap enough on a remote mount?
3. Should unified-memory hosts move to this path too, so that one path remains?
4. `fs_native` stores use `O_DIRECT` only if the length is a multiple of `f_bsize`.
   Should stores also use 4 KiB, so that writes bypass the page cache on VAST?
