# Device codecs for LMCache MP serde

Design for [RFC #6669](https://github.com/LMCache/LMCache/issues/6669). The existing serde transforms an L1 object into a temporary buffer for an L2 adapter. To save resident CPU memory, LMCache must also be able to reserve an encoded L1 object and run a codec during GPU offload and restore. A lossless storage codec and a position-dependent GPU codec should be able to share size, identity and completion rules.

## Scope

| Stage | Boundary | Behavior |
|---|---|---|
| This PR | Host L1 ↔ buffered filesystem L2 | Existing serdes use exact-size reads. A serde that validates a complete frame can opt into a destination sized to an upper bound and receive the actual byte length. |
| Proposed P0 | GPU ↔ compressed host L1 | Admit codecs whose exact encoded size is known from the registered layout. At registration, compare each logical KV rank’s layout for the same object group. Share the entry only if it describes compatible layouts and exact sizes for every required rank. Reject mismatches before lookup or prefetch. |
| Follow-up | Unequal rank layouts and variable-size L1 | Add per-rank entries in `LayoutDescRegistry` and carry the corresponding layout in each prefetch row. Registered test adapters exercised variable-size codecs such as nvCOMP at L2. Resident L1 support needs an allocator that can reuse the space a shorter record releases. |

A factory opts in with `AsyncSerdeProcessor(serializer, deserializer, framed_variable_length=True)`. At setup the wrapper requires an L2 adapter that supports bounded reads. When a buffered read fills its destination, the adapter checks EOF on the same open file. A trailing byte makes the object a miss in either mode. A short file misses in exact-size mode. In bounded mode the adapter sets the temporary object’s used length to the number of bytes read, and the decoder validates that frame. A decoder error fails the deserialize task. The opt-in currently requires buffered filesystem I/O. The EOF probe applies only when buffered I/O is configured. Enabling direct I/O selects a separate load path, including its fallback.

## Proposed interface

Keep the existing serde registry, serializer and deserializer entry points. Add an optional codec factory with a construction context and native batch methods. A generic MP server module uses it at the GPU transfer boundary. An adapter can also expose the codec as an existing storage serde when its execution capabilities fit.

```python
# Proposed signatures. Names are open for discussion.
build_codec(config, group_layout, device, kv_rank, local_shard) -> Codec
codec.capabilities -> Capabilities
codec.profile -> DecoderProfile
codec.max_encoded_bytes(layout) -> int
codec.workspace_bytes(layout, batch_size, direction) -> int
codec.encode_batch(sources, destinations, context) -> EncodedLengths
codec.decode_batch(sources, valid_lengths, destinations, context) -> None
```

| Responsibility | Contract |
|---|---|
| Registration | The codec declares supported layouts, execution devices per direction, fixed or variable size, position requirements, thread safety and batch limit. Validate per group at registration. A group explicitly configured as raw follows its ordinary transfer path. |
| Input | Each view describes shape, dtype, strides and group membership. The context supplies the device stream and absolute positions when requested. Skips, splits and reordered batches preserve the correspondence of positions to objects. Validate dependencies against the stored object's layer/head boundaries. |
| Allocation | The runner supplies bounded destinations. The codec returns one valid encoded length per object, which can stay on device until the next consumer needs it. Limit staging and scratch in bytes. For P0 compressed L1, reserve the exact layout-derived size. |
| Completion | The runner orders inputs after the producer, calls the codec and records completion on the supplied stream. A codec using auxiliary streams joins them before returning. Source, output and scratch stay live through completion. After failure, discard unpublished objects. Teardown drains in-flight work before releasing the context. |
| Batching | One codec call may process multiple objects. Each stored object must still restore independently under its declared profile. Byte determinism and invariance to batch grouping are separate capabilities. A legacy serde may use the existing single-object loop. |

## Two consumers

| Consumer | Store | Restore |
|---|---|---|
| Storage serde | Raw L1 → encode into temporary buffer → store valid bytes in L2 | Bounded L2 read → validate received length and descriptor → decode into L1 |
| GPU transfer module | Gather paged KV → encode on device → copy into compressed L1 → publish after completion | Validate L1 object → copy to device → decode → scatter into paged KV → signal readiness to inference |

For a hybrid model the proposed transfer module can compress an attention group while preserving raw indexer bytes and separate state snapshots. Compare rank registrations before publishing a shared layout. Matching widths alone do not establish decoder compatibility; lookup must also select the registered profile for every required shard.

## Memory placement on discrete GPUs and UMA

GPU KV and L1 name logical roles. On DGX Spark the engine's paged KV, LMCache's host arena and GPU scratch compete for the same physical DRAM. A retained prefix must survive engine-page recycling and worker restart. Keep its encoded representation in storage owned by LMCache and hold the worker's page lease until the last read completes. On restore, wait for the new worker's safe-write event and signal readiness after decode and final placement. [UMA accounting RFC #6206](https://github.com/LMCache/LMCache/issues/6206)

| Design choice | Initial implementation | Optional optimization |
|---|---|---|
| Buffer access | The runner uses allocator and platform information to select legal source and destination views for the executing device and process. Unknown access capabilities select the staged path. | If the codec supports the layout and the backend verifies mapped access, encode directly into an independently owned L1 slot or read from it on decode. Decide the two directions independently. |
| Admission | Bound the batch in bytes before submitting work. Include runner staging, codec workspace, persistent calibration and maximum in-flight work. On UMA charge distinct backing allocations to one shared budget and reserve space for the engine and OS. Reduce the batch or decline registration if even one object cannot fit. | Expose a platform capability in core only if existing allocator/transfer hooks cannot describe the accessible view or its lifetime. |
| Identity and accounting | Derive the decoder profile from the encoding. A choice between staged and mapped access can reuse the same key when both produce compatible records. Report occupied L1 bytes separately from committed arena backing. An imported engine mapping refers to the worker's allocation and adds a charge only for any additional backing. | Retain the faster legal path per platform after measuring store and restore separately. |

Shared DRAM alone establishes neither GPU access to a given CPU pointer nor safe reuse across processes. Direct access requires a valid mapping, addressability, layout, alignment, bounds and synchronization for the lifetime of the operation. An in-place overwrite of live engine KV would violate the ownership contract. Lossy KVTC restores normal engine KV before inference consumes it.

Capacity topology and addressability are independent inputs. For example, GB200 can expose coherent access across Grace memory and GPU HBM while each pool retains its own capacity limit. At first the operator supplies the runner's workspace allowance after reserving headroom for other owners. Cluster-wide allocation policy belongs with the engine and platform work in #6206.

## Proposed integration points

| Component | Proposed GPU↔L1 change | Acceptance check |
|---|---|---|
| MP server plugin | An opt-in server module constructs a codec and owns the transfer loop, batching, staging and readiness event. The L2 consumer continues to use the registered serde processor. | A device identity codec round-trips a whole chunk and a legacy FP8 serde loads using its existing config. |
| Transfer hook | Expose an optional position-aware hook carrying the aligned absolute chunk offsets and the registering worker's shard identity. The default implementation delegates to the existing `BaseCacheContext.transfer_object_group` signature. | An old override still works. A recording codec sees the original offsets after a split store and partial retrieve. |
| Object identity | At registration derive a reserved codec-profile tag for each encoded group. Make it available at key construction for both lookup and store. An explicitly raw group keeps its untagged key. Profile selection must precede lookup, including when the scheduler and worker run in different processes. | Raw, profile A and equal-width profile B each miss on first lookup, then coexist and restore after restart. |

The identity change can be reviewed and tested on CPU independently. For TP, publish the complete registration to the lookup path only when the required rank/group profiles and layouts are known. Advertise a reusable prefix only across the ranks and groups required to resume it. A profile change on one rank must yield a safe aggregate miss for incompatible data, permit writing the replacement, and allow reuse after a second restart. An ordered digest of the participating rank/group profiles is one candidate. Per-rank keys with an explicit all-required-shards check are another. The per-I/O length belongs with the read result and the record. A length change must preserve the key when decoder compatibility is unchanged.

## Cache compatibility and storage I/O

Derive a reserved matching tag from the codec, format, decoder-relevant configuration and layout at registration. Propagate it consistently through lookup, store and prefetch using [object identity tags](https://github.com/LMCache/LMCache/pull/5843). Preserve tenant isolation. An entirely raw group can keep its legacy identity. For the initial implementation, choose raw or coded groups before lookup. Deferred compression and per-object fallback are follow-ups. A resident object keeps its logical key during a representation change. Publish the new bytes, representation and valid length atomically, so readers can still find the chunk throughout the swap.

The stored descriptor identifies the actual encoding, profile and logical length. Forward existing encoded objects across tiers as opaque bytes. Refuse incompatible secondary transforms and re-offload paths that would silently re-encode lossy data. On load, a codec-aware L2 adapter must report the actual bytes received or discover the record length before allocation. Validate framing against that length, with separate accounting for physical padding. Preserve exact-length checks for callers expecting fixed raw objects.

## Decisions for review

The buffered adapter returns the actual length through the caller’s temporary object. Do direct or remote backends also need an explicit length result or size discovery before allocation? Should lookup use one matching tag derived from the ordered rank profiles, or check hits for each required shard? Should the device codec factory extend serde registration or sit behind a server module? Related proposals cover [GPU decompression](https://github.com/LMCache/LMCache/issues/4498) and [hardware compression](https://github.com/LMCache/LMCache/issues/4149).

## Verification

### Buffered filesystem L2 — completed

The tests below used the [filesystem implementation at `5180a5ba`](https://github.com/LMCache/LMCache/pull/6740/commits/5180a5ba393dd855bb40ec777cf4447adca1147d).

| Check | Observed result |
|---|---|
| Record boundaries | In a two-file batch, the oversized record missed and its exact-fit sibling hit in both read modes, with and without read-ahead. The framed-serde tests also cover valid short files and decoder rejection of truncated frames. [Repository regression tests](../../../../../tests/v1/distributed/l2_adapters/test_serde_wrapper.py) |
| Lossless codec compatibility | Registered test adapters for nvCOMP 6.0 (LZ4, ANS and Zstd) on a GB200 each restored a captured BF16 KV page byte-for-byte after the writer exited and a fresh process reopened L2. CPU Zstandard restored the same page after recreating the storage manager in one process. |
| Negative controls | Exact-size mode missed all three records for each codec because every file was shorter than its reserved capacity. All 21 malformed-record cases missed. For the 15 nvCOMP cases, the filesystem rejected over-capacity files and the test adapter validated the remaining records against its authenticated frame before GPU decode. |

These results cover the buffered storage path using registered test adapters. Serving latency, GPU↔L1 transfer and mapped UMA restore have separate acceptance checks.

### Compressed L1 and device codecs — planned

| Stage | Acceptance check |
|---|---|
| P0 registration and identity | Register compatible fixed-size layouts for two ranks in either order. A mismatch must fail before prefetch. After a same-width profile change on one rank, incompatible records must miss. Store and restore replacements after restart, and verify that all required shards match before advertising a hit. |
| P0 transfer and lifecycle | Exercise legacy FP8/AES-GCM, an identity codec and calibrated GPU compression. Verify positions through split stores and partial retrieves, concurrent contexts, buffer lifetime on teardown and an injected failure. Compare lossless output byte-for-byte and lossy reconstruction with the direct implementation. |
| Unequal-rank follow-up | With per-rank registry entries and per-rank prefetch destinations in place, restart with two different encoded widths in both registration orders. Verify L2 hit counters, exact source lengths and restored KV for **each** shard. A completed inference request can also result from recomputation. |
| Deferred compression and layer readiness | A raw-to-encoded swap preserves lookup and emits no chunk removal while the chunk remains servable. Whole-object readiness is sufficient for P0. A later progressive decoder must signal each layer only when its restored data is safe for inference. |
| Serving and UMA | Compare direct and shared-interface paths at matched retrieved-token counts, then compare capacity under equal CPU-cache and GPU-KV budgets. Record hit rate, TTFT, throughput, L1 bytes, valid payload and peak workspace on dense TP1, hybrid TP4 and single-device UMA workloads. For physical-capacity claims on UMA, compare under the same measured total-node allowance with an explicit OS reserve. Include staged raw and native prefix-caching controls. Record node headroom and swap/OOM activity. Exercise eviction and worker restart. Qualify mapped access separately with the same correctness, completion and teardown checks and require both a measured reduction in copies or workspace and acceptable serving cost. |
