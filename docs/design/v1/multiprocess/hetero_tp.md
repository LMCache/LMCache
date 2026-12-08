# Heterogeneous KV view and TP reshard (MP mode)

Engines that share KV through LMCache need not store it the same way. The
first case: a decode engine at TP=B serves KV that a prefill engine stored
at TP=A. The TP plan (`multiprocess/tp_reshard.py`) is the only code that
knows heads and TP sizes: it turns chunks stored at A into source keys and
a read plan, which the retrieve and every lock release follow.

## Part 2: The TP plan

### Problem

1. **Keys do not match.** `ObjectKey.kv_rank` packs `world_size`, so a
   lookup at TP=B never finds objects P wrote at TP=A.
2. **Shapes do not match.** Each rank stores only its shard: per kernel
   group, a dense `[kv_size, L, T, local_heads * head_elems]`, and the copy
   paths use one shape for both sides.

Pure MLA has only the key problem (its latent is stored once per TP group,
keyed by the group's first rank); it needs a rekey, not a reshard, and phase
1 does neither.

### Decision: reshard in the retrieve copy

The store path is unchanged. The lookup pulls the A objects unchanged into
D's L1, and each rank's retrieve copies the head spans it owns straight into
its staging slot. No B object is ever built.

- **No extra pass over the bytes.** The first version resharded on D's CPU
  into new B objects; that copy was about half the cross-TP TTFT (0.8 s of
  1.7 s at 124k tokens, Llama-3.1-8B over RDMA) and queued under
  concurrency. The retrieve already moves every byte once from L1 to the
  GPU; slicing heads there costs no extra pass, memory or CPU bandwidth.
- **It composes with direct GPU retrieval.** A plan entry names a key and a
  byte range of its rows, not a host address, so sources in GPU memory
  (GDR) become device-to-device copies.
- **TP stays in the planner.** The retrieve sees byte spans, so other
  shardings reuse it.

The copy is a strided slice, not a transpose: with heads innermost in a
row, a rank's heads are one contiguous run of each token row.

```
A=1 -> B=2: dst_b[kv, l, t, :] = src[kv, l, t, b*n*e : (b+1)*n*e]   (slice)
A=2 -> B=1: dst[kv, l, t, :]   = concat_a src_a[kv, l, t, :]         (concat)
```

Each run is small (Qwen3-0.6B: 1 KiB per token and layer at TP2), so P2P
pulls whole objects and each rank's retrieve reads its slice.

### Head mapping

An object does not record which KV heads it holds. With H the model's KV
head count, both TP sizes must divide H, and rank `r` holds heads
`[r * H/tp, (r + 1) * H/tp)`. `plan_head_reshard` walks a destination
rank's heads and takes each from the source rank that holds it; each
(destination rank, source rank) pair is one plan entry and one lock.

```
H=8, A=2, B=4: b=3 <- a=1 heads 2..3                  a=1 is read by b=2, b=3: 2 locks
H=8, A=4, B=2: b=1 <- a=2 heads 0..1, a=3 heads 0..1  each a is read by one b: 1 lock
```

`head_row_spans` turns a pair into byte spans per kernel group, and
`reshard_layout_desc` derives the source object layout from the reader's.

A TP size above H is not supported, by choice: ranks then replicate heads by
the engine's own rule, and adding that rule would tie the store format to
one engine.

vLLM sends H as the `total_num_kv_heads` layout hint, only when the reshard
is valid: not MLA, hybrid or attention-free (`vllm_layout_hints`), and
server world size equal to TP with DCP=1 (`register_kv_caches`). Without
the hint the cross-TP stage is off. The shape alone cannot tell a rank
holding one of H = tp heads from one holding a replicated head.

These checks cover registrations on this server. A source TP size reachable
only through L2 or P2P has no registration here, and an object key names
only its world size and rank: a TP=1/PP=2 source writes keys and sizes
identical to a TP=2 source's. Reading such objects is an operator contract,
not a check: the source engines are plain TP with the reader's model, dtype,
head size and KV format (see the server flag's constraints).

The spans assume an object row is the rank's heads one after another, each
of the same width. The store kernel gives such rows for every per-layer
attention format (split, fused-packed or single K/V, NHD or HND,
blocks-first or not, cross-layer), which a GPU test checks format by
format. Registration drops the head count (so the planner neither reads nor
serves that KV) for kernel groups that may not (`rows_split_by_head`): an
MLA format, per-block scales, a folded block axis, compressed tokens,
recurrent state, a connector-private extra group, or a head count other
than the rank's.
The registry keeps a pair's head count only while every registration of
it reports the same one: an engine-driven or qstore registration of the
same model and world size, which reports none, clears it until the pair is
dropped.

### Read plan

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

### Retrieve

The retrieve wraps a planned key's source objects and spans in an
`AssembledChunk`, which the `ASSEMBLED_DMA` engine stages with one H2D copy
per (source, kernel group); the slot then holds an ordinary B chunk
and the block kernel is unchanged. See "Assembled DMA" in
`lmcache_driven_transfer_copy_paths.md` for the copy, its rates and why it
never takes the direct path.

