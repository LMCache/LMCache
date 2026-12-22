# FILE_DMA

`FILE_DMA` reads files into the KV cache at retrieve, so an L2 hit needs no owned
L1 buffer. It serves `(STORAGE, SHADOW)` L1 views and only reads. `fs_native` with
`load_mode: "borrow"` binds such views; any adapter can, by giving a view the
`source` `file://<path>`.

```mermaid
flowchart TD
  prefetch["Prefetch: bind a view<br/>file path + lease, no I/O"]
  prefetch --> retrieve["Retrieve"] --> device{"Unified memory?"}
  device -- "yes: O_DIRECT read" --> host["Pinned host staging"]
  device -- "no: cuFile read" --> gpu["GPU staging"]
  host --> ok{"Every read succeeded?"}
  gpu --> ok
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

- An adapter has one L1 affinity, so stores need a copy adapter on the same path,
  listed after the borrower: prefetch takes the lowest index first.
- The adapters of one directory share their `BorrowedKeys`. `delete` skips a held
  key, which eviction retries later, and a borrow counts as a use in the copy
  adapter's policy. A key deleted between lookup and bind is a miss.
- Another server sharing the directory is not covered: if it deletes a held file,
  the retrieve fails.
