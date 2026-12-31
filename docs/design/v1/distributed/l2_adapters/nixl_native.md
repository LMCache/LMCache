# Native NIXL L2 Adapter Design

## Purpose

`nixl_native` is a built-in C++ implementation of the MP
`L2AdapterInterface`. It is parallel to `fs_native`: both use
`NativeConnectorL2Adapter` for task IDs, event notification, locking, byte
accounting, and completion demultiplexing. The difference is the data path:
`fs_native` performs system calls directly, while `nixl_native` expresses each
tile as a NIXL descriptor-list transfer.

The native connector is separate from the Python `nixl_store` adapters so it
can register the exact L1 arena once, avoid Python work in the transfer path,
and share one connector runtime across FILE and OBJECT storage semantics. It
does not change the existing adapters or their persistent formats.

## Component boundary

```text
L2AdapterInterface
  -> NativeConnectorL2Adapter
       -> LMCacheNixlClient (pybind)
            -> NixlConnector / ConnectorBase worker pool
                 -> NixlStorageStrategy
                      -> NixlFileStorage   (FILE_SEG)
                      -> NixlObjectStorage (OBJ_SEG)
```

`NixlConnector` owns request validation, workers, NIXL agents, L1
registrations, transfers, and LMCache completions. A strategy owns persistent
identity mapping, storage descriptor construction, query semantics,
publication/rollback, and deletion capability. Connector code never opens a
file or interprets an object key.

Plugin discovery is the sole strategy selector. Each worker requires
`DRAM_SEG` and exactly one of `FILE_SEG` or `OBJ_SEG`; the advertised storage
segment creates `NixlFileStorage` or `NixlObjectStorage`, respectively. A
backend advertising neither or both is rejected, so configuration cannot
contradict the backend's actual capabilities.

## Worker and registration lifetime

The initial design uses one `nixlAgent`, backend handle, and complete L1
registration per worker. NIXL 1.3 does not document a general contract for
driving one agent concurrently from unrelated application threads, so worker
ownership provides a simple synchronization boundary.

Construction prepares every worker context before starting `ConnectorBase`
threads. If agent creation, plugin discovery, backend creation, or L1
registration fails, ordinary C++ ownership unwinds all earlier contexts and no
worker exists. Each worker then takes one prepared context. Shutdown is
idempotent: `ConnectorBase` stops and joins workers before their contexts,
registrations, agents, and backend handles are destroyed.

The registered descriptor is exactly
`[l1_base, l1_base + l1_size)`. Before a request reaches NIXL, the connector
checks, without overflowing, that every nonempty buffer lies inside that range.
Arena containment is the connector's only buffer validation. The filesystem direct-I/O alignment is evaluated per buffer by
the FILE strategy (see "Direct-I/O eligibility and buffered fallback" below).
Arbitrary process memory is never registered on demand.

When direct I/O is in effect (FILE storage with `use_direct_io: "true"`, as
reported by the connector's `supports_direct_io` capability), the Python
adapter automatically submits each object's full physical L1 slot — logical
bytes plus the allocator's alignment padding up to `--l1-align-bytes` —
instead of just the logical bytes. This padding is an adapter-level
optimization, not a connector validation requirement: a padded slot keeps both
its address and its length as alignment multiples, so it stays eligible for
direct I/O. The padding is part of the object's own allocation, so the range
still lies inside the registered arena; the connector needs no change because
it transfers exactly the pointer/length pair it is given. Buffered transfers
(direct I/O off) and OBJECT storage are never padded.

## Batch transfer lifecycle

One `ConnectorBase` tile becomes one local descriptor list, one storage
descriptor list, and one NIXL transfer request. A normal tile is not reduced to
one request per key.

```text
validate buffers
  -> create/register storage descriptors
  -> prepare local and storage descriptor lists
  -> create and post one transfer request
  -> progress to a terminal status
  -> release request and prepared-list handles
  -> deregister per-operation storage
  -> publish or report per-key load results
```

RAII objects retain storage registrations, prepared-list handles, transfer
handles, and unpublished temporary paths through completion. NIXL owns any
file descriptors opened by a path-mode registration and closes them when the
registration is deregistered. An exception unwinds these resources in reverse
order. FILE loads do not preflight individual paths: the caller queries first,
supplies the correct destination lengths, and the complete tile succeeds or
fails as one batch.

### Serial and pending worker paths

One centralized construction-time rule (`nixl_reactor_eligible`) selects the
worker loop: the cross-call reactor runs only when the public `enable_reactor`
config field is true and the strategy reports `pending_transfers`; everything
else stays on the untouched serial `ConnectorBase` loop. The capability means
the strategy implements the pending-operation interface; it does not establish
the selected NIXL plugin's request-lifetime behavior. Reactor enablement stays
explicit until that behavior is validated for the installed plugin. Field
default and configuration semantics live in the `nixl_native` configuration
reference (`docs/source/mp/l2_storage`).

The OBJECT strategy supports the split path by splitting its transfer into
prepare/post/poll/finish (`NixlPendingOperation`), so one agent can hold
several posted tiles; the connector's internal scheduler admits queued
GET/SET tiles as they arrive, prepares each operation before posting it,
polls every live tile each round-robin turn, and halts admission on stop.
Shutdown and escaping exceptions drain every posted operation to terminal
before propagating, and an operation is released before its tile leaves the
active set. A tile completes exactly once; completions are suppressed once
shutdown has begun.

Pending OBJECT loads post all keys without a prior query (fast path). A
terminal transfer failure fully releases the failed operation before one
query-confirmed retry of the present subset; all-present is a logged
all-false result, none-present completes all-false through an empty retry, a
fallback query error fails the tile, and store failures never retry.
Shutdown halts admission, drains posted tiles to terminal before NIXL
resources are destroyed, and drops completions. The devIds of posted OBJECT
descriptors come from a per-context allocator so concurrently live
registrations never share one.

`LMCACHE_NIXL_REACTOR_WINDOW_MIB` (read once at connector construction) sets
one connector-wide static in-flight byte window shared by all reactor
workers. Unset or `0` is unrestricted and preserves the admission behavior
above. A positive value gates queue-front admission of posted GET/SET tiles
by their logical bytes (the sum of the tile buffer lengths): a front tile
that cannot reserve credits stays queued while polling, yields, synchronous
execution, and stop handling continue unchanged, so admission never blocks a
reactor and never reorders or scans the queue. A reactor with an empty
active set and a gated queue front waits on the request condition variable;
each running reactor registers its queue with the window and deregisters on
run exit, so every credit release — including pre-activation failures,
fallback exits, drains, and stop discards — wakes the waiters of every
concurrently running worker, never a stale queue, without a new request or
busy polling. A posted tile reserves exactly once before becoming active and
releases exactly once when it finally leaves the active set, so a failed-load
retry carries its original charge through re-splice; synchronous tiles are
never charged and errors before activation return the reservation. A tile
larger than the window is admitted alone only when nothing is currently
reserved — the only permitted overshoot, logged once per connector to stderr.
Tile-byte sums, reservations, and releases throw on arithmetic
overflow or credit underflow, preserving exact-once accounting. There is no
adaptive control: the window is a static configured bound, enforced per queue
front across all workers.

## FILE strategy

`NixlFileStorage` is the reference `FILE_SEG` strategy, verified with the NIXL
POSIX plugin.

FILE transfers use NIXL path-mode registration. Every registration descriptor
has address zero, the buffer length, and a process-wide, thread-safe synthetic
`devId` that is unique for its registration lifetime. The matching transfer
descriptor has the same fields. Distinct IDs are required because a NIXL file
backend rejects simultaneously registered paths that reuse one `devId`.

Store deliberately performs no existence query. For each key it chooses an
unused temporary path in the final directory and registers this metadata:

```text
rw,create,sync:/data/lmcache/l2/model@0x00000000@0@00000001.data.tmp.42
rw,create,sync,direct:/data/lmcache/l2/model@0x00000000@0@00000002.data.tmp.43
```

NIXL opens each path during `registerMem`, owns the descriptor for the batched
WRITE, and closes it during `deregisterMem`. The `sync` flag keeps the durable
store-completion boundary inside NIXL ownership; LMCache neither reopens the
file nor calls `fsync` on a NIXL-owned descriptor. Transfer requests and
prepared descriptor lists are released first, then the storage registration is
deregistered, and only then does LMCache publish the completed temporary
paths. Publication uses a same-filesystem hard-link operation, which atomically
fails if the final name already exists; the temporary link is then removed.
This implements no-replace publication without exposing partial bytes.

The connector does not scan a batch for duplicate serialized keys. Such input
violates the upstream submission contract and must not be generated by callers.

If a racing writer already published the expected length, store accepts the
existing file. A different length is a collision error. If later publication
in the same batch fails, finals published by this batch are removed and RAII
removes all remaining temporary files. This policy assumes the L2 query path
was used before store, while still protecting against races between query and
publication. Temporary-name allocation and this race policy support concurrent
worker threads within one LMCache process. A `file_path` namespace must not be
written by multiple LMCache processes.

Lookup uses NIXL `queryMem` with full deterministic paths, without a path-mode
prefix. Load trusts that lookup has established existence and that the caller
provided the correct buffer length. It registers every final path as
`ro:<absolute-path>` in one batched READ; registration or transfer failure
fails the complete load batch. LMCache performs no `open`, existence check,
`fstat`, or size filtering before registration. Delete remains a filesystem
removal and is reported as supported.

### Direct-I/O eligibility and buffered fallback

Direct I/O is a strategy capability: `supports_direct_io` continues to mean
that aligned FILE transfers can use direct I/O. `use_direct_io: "true"`
requests direct I/O for eligible FILE buffers; it neither guarantees nor
requires it for every buffer.

Eligibility is decided per buffer before registration. The strategy reads the
target filesystem's direct-I/O alignment from `statvfs(file_path).f_bsize`,
and a buffer is eligible only when both its address and its byte length are
exact multiples of that alignment. Eligible buffers are registered with NIXL's
path-mode `direct` flag; an address- or length-misaligned buffer automatically
falls back to buffered I/O for that descriptor instead of raising an alignment
error. One batched request may therefore mix `direct` and buffered FILE
descriptors:

```text
rw,create,sync,direct:<tmp>    (eligible store buffer)
rw,create,sync:<tmp>           (misaligned store buffer, buffered fallback)
ro,direct:<path>               (eligible load buffer)
ro:<path>                      (misaligned load buffer, buffered fallback)
```

The fallback exists because unaligned buffers previously failed the operation;
selecting the I/O mode per descriptor preserves the direct-I/O benefit for
every eligible buffer instead of rejecting the whole batch. The alignment
checked here is a property of the target filesystem and is enforced by the
FILE strategy; it is distinct from the L1 allocator alignment
(`--l1-align-bytes`), which the allocator and adapter own and which the
connector never validates.

Fallback covers this deterministic preflight alignment decision only. NIXL
registration, `open()`, and transfer failures still fail the operation exactly
as before — there is no retry or fallback for them. The separate FS connector
(`csrc/storage_backends/fs/`) keeps its own behavior; no parity is claimed.

## OBJECT strategy

`NixlObjectStorage` is the reference `OBJ_SEG` strategy, verified at build time
with the NIXL 1.3 OBJ API and through a live S3-compatible round trip. It
registers one object descriptor per key and sends the entire selected tile in
one request.

Store is an unconditional whole-object operation. It does not query first and
does not attempt a conditional create because the NIXL 1.3 OBJ API exposes
neither condition. Lookup uses `queryMem`. The worker load path posts all keys
without a prior query and falls back exactly once as described in "Serial and
pending worker paths"; a failed load reports false per-key bits without
corrupting unrelated buffers.

NIXL 1.3 OBJ query returns existence but no content length. Exact remote length
therefore cannot be validated before its ranged GET. The adapter always uses
offset zero and the complete LMCache destination size, so it cannot request a
partial write.

NIXL 1.3 exposes no object-deletion operation. The strategy reports deletion
as unsupported, its delete entry point returns a clear error, status contains
`supports_delete: false`, and Python configuration rejects OBJECT eviction.

## Persistent identity

The native wire key is:

```text
model@kv-rank-8hex@object-group-hex@chunk-hash-hex[@cache-salt]
```

Persistent names use the shared native key serializer: replace model `/` with
`-SEP-`, separate every identity field with `@`, render the rank as
`0x` plus eight hex digits, append a nonempty salt as another field, then
append `.data`. Optional sharding prefixes the first four chunk-hash hex
digits as two directories.

```text
org/model@0000002a@7@00112233@tenant
  -> org-SEP-model@0x0000002a@7@00112233@tenant.data
  -> 00/11/org-SEP-model@0x0000002a@7@00112233@tenant.data  (sharded)
```

The mapping retains model, rank, object group, hash, and salt. It cannot escape
the configured namespace because model separators are removed and `ObjectKey`
rejects separators in salt. Names longer than the filesystem component limit
are rejected. Compatibility with `fs_native` is intentionally not provided;
that connector retains its established `.data` identity.

## Optional dependency boundary

The connector is built in one of two ways, and neither makes the `lmcache`
wheel depend on NIXL:

- Source builds: `setup_extensions/storage_backend_profiles/nixl.py` discovers
  headers and `libnixl` only for the isolated `lmcache.lmcache_nixl` C++20
  extension, linked with a RUNPATH to that SDK. Ordinary builds do not import
  NIXL or acquire a linker dependency.
- Releases: the same sources (`csrc/storage_backends/nixl/`) are published as
  the separate `lmcache-nixl` wheel, top-level module `lmcache_nixl`, at
  lmcache's version, compiled against NIXL 1.3.1 (`NIXL_BUILD_VERSION` in
  `.github/workflows/build_nixl_artifacts.yml`, which tests it with that NIXL
  and the newest release below 2). It depends on `nixl>=1.3.0,<2`: NIXL may
  break its ABI at a major version, so the cap moves only after a new major
  is built and tested. It links `libnixl` by SONAME
  and bundles nothing: `nixl` already ships `libnixl` and its plugins for each
  CUDA line (`nixl-cu12`, `nixl-cu13`), and bundling a second copy would load
  two NIXL runtimes in a process that also uses vLLM's NIXL connector. The C++
  API is the same in both CUDA lines, so one wheel serves both. Users get it
  through the `lmcache[nixl]` extra: an extra cannot change what is compiled
  into the `lmcache` wheel, only add packages, so the connector has to be its
  own package. `setup.py` adds `lmcache-nixl==<version>` to the extra when it
  builds a release version, so the lmcache publish job waits for
  lmcache-nixl's; dev builds have no matching package and keep the extra to
  `nixl`. The nightly
  image builds this wheel from the checkout (`docker/build_nixl_wheel.sh`)
  instead of the in-tree extension, so it loads the connector the same way
  the release images do. It installs the newest `nixl` below 2, as the
  release images resolve `lmcache[nixl]`, so a new NIXL release is exercised
  in the nightly before it reaches a release image. The wheel compiles
  against the headers of that installed version, the only nixl in the image,
  which must also meet the minimum NIXL version that the bundled vLLM's
  `NixlConnector` requires.

The Python factory imports the connector only after `nixl_native` is selected:
`lmcache.lmcache_nixl` first, then `import nixl` followed by `lmcache_nixl`.
Importing `nixl` loads the `libnixl` matching torch's CUDA, and the dynamic
loader resolves the wheel's SONAME dependency to that loaded copy. When both
fail, the error names `pip install "lmcache[nixl]==<lmcache version>"` (for
releases, the only versions published) and the source build settings, and
includes both import errors. A connector loaded from the `lmcache-nixl`
wheel must export the `API_VERSION` the adapter expects
(`NIXL_CONNECTOR_API_VERSION`). Its pybind
API (constructor arguments, the `drain_completions` tuple) has to match the
adapter, and the extra's pin applies only when `[nixl]` is requested, so
`pip install -U lmcache` can leave an older connector behind. Comparing an API
number rather than package versions also covers development builds and allows
any two versions with the same API. The cost is a rule: bump `API_VERSION` in
`csrc/storage_backends/nixl/pybind.cpp` and `NIXL_CONNECTOR_API_VERSION`
together whenever the constructor or `LMCACHE_BIND_CONNECTOR_METHODS`
(`connector_pybind_utils.h`) changes.

Runtime status exposes only the backend name, inferred storage type, workers,
reactor opt-in switch, FILE path, direct-I/O choice, and inferred strategy
capabilities. The opaque backend parameter map is never reported because it
can contain credentials.

## Deferred changes

Sharing agents, registering out-of-arena buffers, registration caches, and
native object deletion require separate correctness tests and benchmark
evidence. They are not part of the initial lifetime model. Asynchronous
progress is provided by the cross-call reactor's worker-thread poll/finish
loop; no dedicated NIXL progress engine is in use or planned here.
