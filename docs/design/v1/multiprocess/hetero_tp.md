# Heterogeneous KV view and TP reshard (MP mode)

A lookup can hit a key whose object is not stored in the asking engine's
form, by reading byte spans of other objects (for TP reshard: other TP
ranks' heads). The lookup then hands the retrieve a read plan, and the
retrieve and every lock release follow it without knowing why it exists.

## Read plan

What the lookup hands the retrieve for chunks it did not hit in the asking
form, one entry per destination key:

```python
ReadPlan = dict[ObjectKey, tuple[RowSegment, ...]]  # destination key -> sources
RowSegment(src_key, spans)              # spans: one RowSpan per kernel group
RowSpan(src_offset, dst_offset, width)  # bytes, in every token row of the group
```

A span copies `width` bytes from `src_offset` of every source row to
`dst_offset` of every destination row; each kernel group has its own row
width, hence one span per group. A key without an entry is read as itself.
For H=8, A=1, B=2, bf16, head size 128, rank 1's key of chunk c gets

```
B(c, rank 1) -> (RowSegment(A(c, rank 0), (RowSpan(1024, 0, 1024),)),)
```

The lookup's `PrefetchResult` carries the plan; `LookupModule` records it in
the session with the hit length and L1 owners, and the next lookup clears
it. About 1,000 entries for 124k tokens at `chunk_size=256` and TP2.

Two consumers of the lookup's locks expand its keys through the plan, so
a source key read by several keys is released once per read:

- **Retrieve** replaces each key that has an entry with the entry's source
  keys, reads them, and releases one lock per key it read.
- **`free_lookup_locks`** expands the keys of its range the same way. An
  extra range may belong to an earlier lookup of the request that a
  re-lookup replaced (vLLM's prefix cache shrank), so the session keeps the
  lock set (start, hit, locked groups, L1 owners, read plan) of the last
  four replaced lookups that hit. A range is released with the lookup that
  started and ended there (the current one, else the newest replaced one,
  once); a tail of the current hit with the current lookup. A range of no
  kept lookup is left to the read-lock TTL: guessing its locks could strip
  another reader's. A free with extra ranges forgets the kept lock sets: it
  names every range they left. A free without them (a multi-server tail
  free) keeps them.

The other consumers (the engine-driven transfer, server modules such as
qstore) read and release the keys as stored, so a plan is made only where
they cannot run: whatever makes plans must refuse those configurations.

## Retrieve

The retrieve wraps a planned key's source objects and spans in an
`AssembledChunk`, which the `ASSEMBLED_DMA` engine stages with one H2D copy
per (source, kernel group); the slot then holds an ordinary B chunk
and the block kernel is unchanged. See "Assembled DMA" in
`lmcache_driven_transfer_copy_paths.md` for the copy, its rates and why it
never takes the direct path.

