# 3FS: files or native KVCache tables

## Experimental vnext native plugin

The vnext KVCache SDK accesses storage chunks directly. Use the existing
`native_plugin` contract so deployments with only the C++17 FUSE SDK do not
need its C++20 dependency. No automatic migration, fallback, or shared index:
configure one launcher and a dedicated table. The SDK starts process-wide IB
and monitoring services without reference counting. Reject overlapping plugin
instances before calling the SDK, including during startup and teardown.
Release the reservation on construction failure or after shutdown, not when
Python eventually collects the closed adapter. This is not a FUSE BlobDir,
which uses a special control file and different object identifiers.

```
NativeConnectorL2Adapter -> ConnectorBase worker -> KvCacheLibTable
  store -> stage payloads -> write             -> one batch completion
  lookup -> check (no payload or local index)  -> per-key hits
  load -> read -> copy exact-length hits only  -> per-key successes
  delete -> remove                             -> deleted / absent / failed
```

Use the complete LMCache wire key as both key and root at depth zero. An L2
batch is not a prefix tree: a later lookup can start anywhere, use a different
order, or contain unrelated requests. Never derive routing from batch position.
Table placement, overwrite policy and GC belong to 3FS. A hit can disappear
before a load; the SDK must remain authoritative. A failed store does not imply
rollback of successful siblings.

Each worker lazily registers one slab of `batch_size * slot_bytes` bytes.
Bound data tiles by the slot count. One synchronous SDK operation owns each
slice until it returns. Separate scratch space costs a copy but lets EC use
padding and parity without modifying L1. Size each slot for the largest encoded
object, including aligned fragments. An oversized store fails; an oversized
load or length mismatch must never copy a prefix into L1. Join all workers and
release registrations before shutting down the process-wide SDK resources.

The plugin registers unpinned NUMA affinity (`-1`), so it needs the SDK's
non-NUMA executor mode. Allocator selection belongs to the process launcher,
not the plugin. In the x86-64 Clang 18 build of vnext `1ef19c8`, a multi-key
transaction hit a misaligned AVX store in the SDK coroutine. Preloading the
SDK's packaged jemalloc before Python startup avoided the fault in the lab.

Validate via the plugin registry using the SDK's in-memory table in a separate
test build. This exercises the adapter, not placement, network, EC or GC.
For a real table, also write from one process, exit, then open from another
and verify reordered reads, mixed misses, destination lengths and deletes.
Use fresh keys for write benchmarks: the vnext default rejects attempts to
overwrite a committed value less than 30 seconds old.
