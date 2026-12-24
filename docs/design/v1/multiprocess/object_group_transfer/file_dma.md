# FILE_DMA

`FILE_DMA` reads files into GPU staging at retrieve, and kernels copy them into the
KV cache, so an L2 hit needs no owned L1 buffer. It serves `(STORAGE, SHADOW)` L1
views and only reads. Any L2 adapter can bind such views, by giving each the
`source` `file://<path>`; `fs_native` does.

```mermaid
flowchart TD
  prefetch["Prefetch (LOCK): bind a view<br/>file path + lease, no I/O"]
  prefetch --> retrieve["Retrieve"] -- "cuFile read" --> gpu["GPU staging"]
  gpu --> ok{"Every read succeeded?"}
  ok -- "yes" --> kernels["Queue kernels: staging to KV cache"]
  ok -- "no" --> failed["No kernels; the retrieve fails"]
```

`FileDmaContext` extends `NicDmaContext`: the waves, the two staging halves (at least
256 MiB or `max_batch_size` slots each), failures and `close` are the same. Only
what fills the staging differs.

## Reads

- Files are always opened with `O_DIRECT`, whatever the adapter's `use_odirect`.
- cuFile moves bytes straight to the GPU if the file system supports GPUDirect
  Storage, else through host memory. It falls back silently unless
  `allow_compat_mode` is false in the file `CUFILE_ENV_PATH_JSON` names.
- A length is rounded up to 4 KiB, so a read succeeds if it returned at least the
  payload. One cuFile registration, and so one read, covers at most 16 MiB.
- Reads block an I/O thread instead of being queued on the CUDA stream with
  `cuFileReadAsync`. A failed read is then known before its kernels are queued, and
  a stalled one holds one staging half, not the stream.

## Borrowing from fs_native

One adapter uses both L1s; configuring a storage shadow L1 is what turns
borrowing on.

| Request | L1 | Why |
|---|---|---|
| Store | DRAM | It holds the bytes until they are written |
| Prefetch with `LOCK` (a lookup) | Shadow | The caller will retrieve them |
| Prefetch with `NO_LOCK` (a warm-up) | DRAM | A view cannot outlive the request's locks |

- Both L1s take the same calls. A copy unlocks its file once loaded; a view keeps
  it locked, so `delete` skips it, until its last reader calls `finish_read`. If
  a reader dies, the next prefetch into the shadow after the read TTL unlocks it;
  on an idle server the file stays locked.
- A file deleted between lookup and bind is a miss. If something else deletes a
  locked file, such as another server or adapter, the retrieve fails.
- An adapter with a serde always copies: its files are not the raw KV bytes.
- Only retrieves that go through the transfer engines can read a view. An
  engine-driven worker or the qstore plugin finds no bytes in it, so each hit
  fails and is recomputed; do not configure the shadow for them.
- `validate_l1_borrowing` opens a file with `O_DIRECT` before the adapter is
  created, so an unsuitable directory is a startup error. If cuFile is missing,
  the engine cannot register.
- Binding stats each file on the prefetch controller's thread. A hung remote file
  system would stall every prefetch; remote file systems are untested.
