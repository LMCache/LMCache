# fs_native borrow mode

`load_mode: "borrow"` serves loads without an owned L1 buffer, for
unified-memory hosts without GDS.

```text
prefetch: lookup (L2 lock) -> bind a (STORAGE, SHADOW) L1 view, which takes its own L2 lock
retrieve: NvmeDmaContext: read_many (O_DIRECT) -> pinned host slots -> kernels -> paged KV
release:  L1 frees the view -> lease ends -> L2 unlock
```

- **Staging** is server-owned: two sets of `max_batch_size` slots, used in
  turn so a step's reads overlap the last step's kernels.
- **Stores** need a copy adapter on the same path, listed after the borrower:
  an adapter has one L1 affinity, and prefetch takes the lowest index first.
- **Discrete GPUs** are refused at registration
  (`DeviceSpec.has_unified_memory`): borrowed files have no route into GPU
  staging yet, neither a GDS read nor a host-to-GPU copy.
- **No eviction:** the view's lock is the borrower's own. The copy adapter
  sees neither it nor the borrowed reads, so its eviction could delete a file
  before its retrieve, which then fails, and would drop hot keys first.
- **Limits:** reads block the retrieve thread; the key address map only grows.
