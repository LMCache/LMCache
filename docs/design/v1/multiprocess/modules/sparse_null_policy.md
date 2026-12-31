# Sparse null block policy

## Summary

The MP server has one global block ID that means "no data is present here":

```bash
lmcache server --null-block-id 0
```

The default is `0`, which preserves the existing vLLM behavior. Connectors
whose block zero is real data can select another sentinel. ATOM native-state
transfer uses:

```bash
lmcache server --null-block-id -1
```

The setting is server-wide rather than part of `EngineGroupInfo`, so it does
not change engine registration or gRPC protocol metadata.

## Motivation

A recurrent-state group only materializes data at a checkpoint boundary. Its
earlier chunks contain an absent marker. ATOM uses `-1` for those missing STATE
chunks, while PAGE block `0` is ordinary data:

```text
chunk:      0   1   2   3
PAGE ids:   0   1   2   3     all PAGE chunks are present
STATE ids: -1  -1  -1   7     only chunk 3 has a checkpoint
```

With `--null-block-id -1`, LMCache keeps PAGE block `0`, skips the first three
STATE objects, and stores the STATE object at chunk 3. Python `None` is not a
sentinel value here; the configuration is always an integer.

PAGE and STATE must be separate object groups. Object presence is the lookup
signal, so putting dense PAGE data and sparse STATE data in one object would
make a PAGE hit incorrectly imply that STATE is present too. ATOM therefore
relies on object-group separation, which is enabled by default.

## Store and retrieve behavior

`all_null_chunk_masks` compares every block ID against the configured global
sentinel. A chunk is skipped for an object group only when all block IDs that
the copy paths would move -- in all of that object's kernel groups -- equal the
sentinel. Skipped objects are neither reserved nor committed.

Only the trailing `kept_blocks_per_chunk` blocks of a chunk are copied (the
whole chunk for full-attention groups), so those are the blocks the check
examines. An align-mode Mamba layer whose state is written only at checkpoint
columns leaves the block at a chunk boundary null while the block before it is
real; when the checkpoint interval is smaller than the chunk, the chunk's
copied window is that single boundary block and the chunk is skipped:

```text
chunk (12 state blocks of 640 tokens, the last one is copied):
ids:        0 0 0 0 0 0 0 0 0 0 1 0     copied block is null -> skipped
ids:        0 0 0 0 0 0 0 0 0 0 0 7     copied block is real -> stored
```

Before this rule the whole chunk had to be null, so the first row was stored
although only its null last block would be copied, and a later prefix hit
restored an empty recurrent state. The engine-driven worker applies the same
rule with its registered `blocks_per_window`.

LMCache already skips these copies in the transfer layer. On store, skipped
objects become `None` entries and the D2H loop does not launch a kernel for
them. On retrieve, the existing sliding-window/object-prefix logic starts from
the first object that is actually present, and `skip_first_n_tokens` is applied
by the transfer helper. Block IDs are therefore staged with the existing
slice-only behavior; a null ID may be present in the staged tensor, but it is
outside every launched kernel's block-ID range and is never dereferenced.

The kept-window rule is applied by the lmcache-driven full-chunk store
(`store_with_chunk_mask`) and by the engine-driven worker. It leaves three
places unchanged:

- The unfull-chunk store (`_store_unfull_chunk_objects`) still skips an object
  group only when every block ID of the unfull chunk is the sentinel.
- The SGLang connector's admission check (`_store_group_blocks_are_valid`)
  returns `True` for every `recurrent_state` group without inspecting the null
  sentinel. The connector submits such a store, and only the rule above skips
  the chunk.
- The `qstore` plugin module stages the downsampled block IDs without a
  null-block check.

Connectors that use an unallocated sentinel such as `-1` must put only kernel
groups with a shared presence domain in the same object group. ATOM satisfies
this contract because its native STATE image is indivisible: every STATE
ordinal is absent in the same prefix chunks and present at the same checkpoint
endpoint. Independently sparse kernel groups require a separate object-group
contract or per-kernel transfer masks and are outside this integration.

## Testing

- `tests/v1/multiprocess/test_config.py` covers the default and CLI override.
- `tests/v1/multiprocess/test_lmcache_driven_transfer_skip.py` covers global
  null masks, the kept-window rule, and reuse of the existing sparse-copy skip
  path.
- `tests/v1/multiprocess/test_engine_driven_multigroup.py` covers the worker's
  kept-window rule on the engine-driven path.
- `tests/v1/multiprocess/modules/test_native_state_lookup.py` covers sparse
  PAGE/STATE lookup with explicit object-group separation.
- `tests/v1/multiprocess/test_native_state_alias_gpu.py` covers a real
  two-process device transfer and is skipped when no GPU is available.
