# fs_native borrow mode

`load_mode: "borrow"` serves loads without an owned L1 buffer, for
unified-memory hosts without GDS.

```text
prefetch: lookup (L2 lock) -> bind a (STORAGE, SHADOW) L1 view, which holds the key
retrieve: FILE_DMA: read_many (O_DIRECT) -> pinned host slots -> kernels -> paged KV
release:  L1 frees the view -> lease ends -> hold released
```

- **Staging** is server-owned: two sets of `max_batch_size` slots, used in
  turn so a step's reads overlap the last step's kernels.
- **Other file systems:** `FILE_DMA` knows no file system. Another adapter,
  e.g. for a remote one, reuses it by binding `(STORAGE, SHADOW)` views whose
  `read_many(region_id, targets)` takes a host address as `region_id`. Regions
  start on 64 KiB and may be read past their end up to the next 64 KiB.
- **Stores** need a copy adapter on the same path, listed after the borrower:
  an adapter has one L1 affinity, and prefetch takes the lowest index first.
- **Discrete GPUs** are refused at registration: `FILE_DMA`'s kernels read
  host staging directly, so it needs `DeviceSpec.has_unified_memory`. A
  discrete GPU needs an engine that ends in GPU staging, which does not exist
  yet.
- **Eviction:** the adapters of one directory share their `BorrowedKeys`.
  `delete` skips a held key, which eviction retries later, and a borrow counts
  as a use in the copy adapter's policy. A key deleted between lookup and bind
  is a miss. Another server sharing the directory is not covered: if it deletes
  a held file, the retrieve fails.
- **Limits:** reads block the retrieve thread; the key address map only grows.
