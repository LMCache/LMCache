# `fs_multi` — a multi-disk filesystem L2 adapter

Design for a new L2 adapter type that aggregates several independently mounted
disks into one logical adapter. Keys are spread across the disks with a
configurable placement algorithm; **capacity and eviction are enforced per
disk**. The adapter presents a plain `L2AdapterInterface`, so the storage
manager, controllers, serde wrapper and fsck need no changes.

Status: implemented. `lmcache/v1/distributed/l2_adapters/fs_multi_l2_adapter.py`
implements it; the 24 tests of the test plan (29 pytest items with
parametrization) pass, and the CI's non-Rust lint set and the zero-warning
Sphinx build are clean.

Revision 3 (review feedback): `supports_global_eviction` is overridden to
read `false` (the capacity number stays real for `get_usage`);
`persist_enabled: false` deletes only the files this process wrote, never
files adopted by the startup scan — tracked by `(size, owned)` LRU values.

Revision 2 changes vs the first draft:

1. per-disk capacity limit + per-disk LRU eviction, instead of aggregate
   capacity + the global `L2EvictionController`;
2. the `eviction` and `shared` config keys are rejected at parse time, with
   the reasons in `help()`;
3. restart recovery scans all disks once at startup and rebuilds the
   key -> disk index (plus per-disk usage and LRU seed), instead of probing
   all disks on every lookup miss.

## Motivation

A single `fs` or `fs_native` adapter writes every object under one
`base_path`. A host with several data disks today has to pick one of them (or
resort to a filesystem-level RAID/LVM that the operator must manage outside
LMCache). A multi-disk adapter spreads objects across the mounts directly:

- aggregate throughput of several devices without an external volume manager,
- capacity is bounded **on each disk**, where it actually binds,
- one `--l2-adapter` entry, no per-disk adapter instances to wire up.

The layout on every disk stays byte-for-byte the `fs` layout, so existing
tools keep working per disk (`lmcache tool fsck`, plain `ls`).

## Scope

- v1 builds on the pure-Python `fs` adapter (aiofiles). The parameter set has
  no native-connector knobs; a C++ `fs_native_multi` would be a separate
  proposal.
- v1 supports one placement algorithm, `uniform_random`, but the selection
  seam is a named dispatch table so more algorithms can be added without
  touching the I/O paths.
- v1 implements per-disk LRU eviction inside the adapter.

## Configuration

```json
{
    "type": "fs_multi",
    "paths": ["/mnt/nvme0/lmc", "/mnt/nvme1/lmc", "/mnt/nvme2/lmc"],
    "per_disk_capacity_gb": 100,
    "selection_algo": "uniform_random"
}
```

| field | type | required | default | validation |
|---|---|---|---|---|
| `type` | str | yes | — | fixed `"fs_multi"` (registry name) |
| `paths` | `list[str]` or comma-separated `str` | yes | — | at least 1; each entry a non-empty string (a `str` value is split on `,` and trimmed); duplicates rejected |
| `per_disk_capacity_gb` | float | no | `0.0` | `>= 0`; bool and non-numeric rejected. GiB (1024^3). **Per-disk limit**, not aggregate |
| `selection_algo` | str | no | `"uniform_random"` | must name a registered algorithm; unknown values list the known ones in the error |
| `random_seed` | int | no | `None` | seeds the placement rng for reproducible key -> disk assignment (deterministic tests, reproducible deployments); `None` uses OS entropy |

Common keys handled by `L2AdapterConfigBase`:

- `serde` — accepted. `SerdeL2AdapterWrapper` is transparent to the disk
  fan-out; wrapping works unchanged.
- `persist_enabled` — accepted. `true` (the default) keeps files at
  `close()`, the `fs` adapter's de facto behavior (it ignores the flag and
  never deletes). `false` best-effort unlinks only the object files
  **written by this process**: entries adopted by the startup scan are left
  alone, so a `close()` never removes files another instance or a previous
  persistent run owns. The reference for honoring the flag is
  `nixl_store_dynamic_l2_adapter`; `fs_multi` narrows its deletion scope
  accordingly.

Rejected keys — `from_dict` raises `ValueError`, and `help()` states the
reason:

- `eviction` — each disk already runs its own LRU inside this adapter.
  Attaching the global `L2EvictionController` on top would delete the same
  keys twice and fight the per-disk policy.
- `shared` — with several instances mounting the same disks, each
  instance's per-disk usage and LRU see only its own writes, so the numbers
  the capacity model relies on would be wrong. One owner per disk set is the
  supported deployment.

A comma-separated `paths` is accepted as a convenience for short specs:

```json
{"type": "fs_multi", "paths": "/mnt/nvme0/lmc,/mnt/nvme1/lmc"}
```

Not supported in v1 (outside the agreed parameter surface):
`relative_tmp_dir` (staging uses the `.tmp` sibling suffix, the `fs` default),
`use_odirect`, `read_ahead_size`.

## Architecture

One adapter instance, one asyncio event-loop thread, N base directories —
the same shape as `FSL2Adapter` with the single `base_path` generalized to a
list and every path resolution routed through a placement step.

```
StoreController / PrefetchController
        |   standard L2AdapterInterface contract
        |   (3 event fds, submit -> poll -> one-shot query)
        v
+----------------------------------------------------+
|  FSMultiL2Adapter (one adapter instance)             |
|   __init__: scan all disks -> rebuild the index       |
|   _key_disk:  key -> disk index                      |
|   _disk_lru[i]: OrderedDict key -> (size, owned)     |
|   _disk_usage[i]: bytes stored on disk i             |
|   selector: "uniform_random"                        |
|   one asyncio loop thread + executor                |
+--------+-----------+-----------+---------------------+
         v           v           v
     /mnt/d0      /mnt/d1     /mnt/d2   ...
     <encoded-key>.data per object, flat layout,
     identical to the fs adapter on every disk
```

The LRU value is a `(size, owned)` pair: `owned` marks entries this process
wrote, as opposed to entries adopted by the startup scan. The flag lives in
the LRU rather than in a separate `_owned` set because its lifecycle is the
entry's lifecycle — scan adoption, write success, eviction and explicit
delete all touch one structure, so it cannot drift out of sync — and it is
exactly what `close(persist_enabled: false)` filters on.

Why a single adapter instead of wrapping N `FSL2Adapter` instances:

- the contract requires one adapter to expose 3 event fds; a composite would
  need a demux thread over N x 3 inner fds and task-id translation,
- each inner adapter sees only its own disk, so cross-disk deduplication
  (one live copy per key) could not be expressed,
- I/O inside the single loop is already offloaded (aiofiles threads /
  executor jobs), so per-disk parallelism does not suffer.

## Startup index (restart recovery)

At construction, one `os.scandir` pass per disk rebuilds the in-memory
state:

- a regular file whose name is **canonical** (`try_decode_fs_filename`
  succeeds and `encode_fs_filename(key) == name`) is adopted:
  `_key_disk[key] = i`, `_disk_lru[i][key] = (size, owned=False)`,
  `_disk_usage[i] += size`. Each disk's LRU is seeded in mtime ascending
  order, so the oldest files are the first eviction candidates.
- `.tmp` staging leftovers, digest names (`l-<sha256>.data`), foreign or
  non-canonical names are skipped and counted in one summary warning;
  `fs_multi` never deletes what it did not index (`lmcache tool fsck` owns
  reporting on them).

`scandir` supplies size and mtime without an extra `stat` per file, so the
scan is one pass; it runs synchronously in the constructor (like `fs`'s
`mkdir`), and a scan error (permissions) propagates — the directory is ours
to manage.

Steady state after startup:

- a **store** adds the index entry and the LRU entry when the write succeeds
  (a re-store moves the key to the recency front),
- a **load** moves the key to the recency front,
- a **lookup** consults the index first: one `stat` on the indexed disk for
  every key this process stored or adopted at startup. An index miss (or a
  file that vanished from the indexed disk) falls back to probing all disks —
  this is what still finds files written by another process after our scan;
  with `shared` rejected it is a rare fallback, not the common path.
- The v1 invariant is unchanged: **the probe is the truth, the index is a
  cache.** Losing the index costs `stat` calls, never correctness. The index
  is written by the executor job on dedup hit and on successful write — a
  failed store leaves no stale entry.

## Key placement

`uniform_random` picks a disk for each *new* key at store time
(`rng.randrange(N)`, one `random.Random` instance per adapter, seeded from
`random_seed` when it is set). The exact draw primitive is an
implementation detail — `randrange`, `randint` or `choice` are all uniform —
so tests assert statistical balance rather than a pinned sequence. The
pick happens on the StoreController thread (the only store submitter), so
the rng has no races; the index/LRU structures are only mutated on the loop
thread, and `_key_disk` is read cross-thread as an advisory cache (CPython
dict ops are atomic; a racing overwrite only substitutes an equally valid
value).

The `selection_algo` seam is a private module-level dispatch table,
`name -> picker factory`, not a public registry. A new algorithm (e.g. `hash`
for deterministic placement, `least_used` — place each new key on the
disk with the most free space — for heterogeneous disks) is one pure
function plus one table entry; the I/O paths do not change.

## I/O paths

The coroutine structure is the `fs` adapter's (bounded store batches of
32 keys / 8 MiB, tmp file + `os.replace` atomic rename, coarse-grained store
errors, per-key bitmaps, one-shot queries). Only path resolution and
bookkeeping differ:

| operation | behavior |
|---|---|
| **store** | target disk = index entry, or `selector.pick(key)` for a new key (computed at submit; the index is not written until the write succeeds). Executor job: **cross-disk dedup** — `exists` on the target disk, else probe the remaining disks; found anywhere -> skip the write and adopt the found file (index + LRU entry `(size, owned=False)`; only post-startup foreign files reach this branch, scan-adopted keys are already indexed). Otherwise write tmp -> `os.replace`. On success: charge `_disk_lru[i][key] = (size, owned=True)` / `_disk_usage[i]`, `_notify_keys_stored` with the bytes actually written, add the index entry. After the batch, run per-disk eviction (below) for every touched disk. The exists check runs before `obj.byte_array` is touched, as in `fs`. |
| **lookup** | `exists` on the indexed disk; on a miss, probe all disks; a hit back-fills the index. One `Bitmap` bit per key. |
| **load** | read from the indexed disk; on `FileNotFoundError`, probe the remaining disks and read from the first hit; still missing -> bit 0. A successful load moves the key to its disk's recency front. |
| **delete** | for every disk, "unlink if exists" — reclaims all copies, including duplicates created by concurrent stores from multiple processes. Updates the per-disk LRU/usage, drops the index entry, and charges `_notify_keys_deleted` with `stat` sizes. |
| **submit_touch** | overridden: in addition to the base-class listener notify, moves the key to the recency front of its disk's LRU (no-op for unknown keys). The storage manager calls this from `touch_cached_keys` when a lookup is served from cache without a load — without the override those hot keys would age out and be evicted. |

`submit_unlock` is a no-op, as in `fs`: no L2-side locks, and a delete racing
a load degrades that load to a miss (documented in the `fs` adapter already).

## Capacity and eviction semantics (per disk)

- `per_disk_capacity_gb` is a **per-disk** byte limit. After a store batch,
  for every touched disk `i`: `while _disk_usage[i] > cap and _disk_lru[i]`:
  pop the oldest key (`popitem(last=False)`), unlink its file, subtract its
  size, drop its index entry, `_notify_keys_deleted`. Eviction stops once
  usage is back at or under the cap or the disk's LRU is empty.
- **Why per disk and not aggregate:** random placement balances disks only
  statistically. Two disks capped at 100 GB each can sit at 199 GB and 1 GB
  while a 200 GB aggregate is satisfied — and the full disk keeps receiving
  new writes, because placement does not read free space. The bound has to
  be enforced where it binds: on each disk.
- `total_capacity_bytes = N x per_disk_capacity_gb` is still declared to the
  base class so `get_usage()` reports it (`usage_fraction`, monitoring).
  `supports_global_eviction` is **overridden to return `False`**: the
  adapter does not support aggregate usage-driven eviction (its eviction is
  internal and per disk), and the property's letter would otherwise read
  `True` from the positive `max_capacity_bytes`. Subclass property overrides
  are the established pattern (`serde_wrapper`, `fault_inject` override it
  to forward to their inner adapter), so the two signals are decoupled: the
  capacity number stays real for monitoring while the eviction capability
  reads honestly. The only consumer,
  `StorageManager._should_enable_l2_eviction`, already returns early when
  `eviction_config` is `None` — which `fs_multi` guarantees by rejecting the
  `eviction` key — so no global controller is created either way.
- **Restart:** usage and LRU order are rebuilt by the startup scan; recency
  across a restart is approximated by mtime (oldest first). Known limitation:
  a file written long ago but re-read recently before a restart loses that
  recency. Live traffic re-establishes true order after one load.
- **Edge case:** an object larger than the per-disk limit is stored and then
  becomes an eviction candidate; once it is the only entry left and usage
  still exceeds the limit it is evicted too — the store reported success but
  the data is gone (the next lookup misses). Operators should size
  `per_disk_capacity_gb` above the largest object.
- Aggregate and per-`cache_salt` totals are maintained by the base class as
  usual through `_notify_keys_stored` / `_notify_keys_deleted` (`get_usage`).
- With the default `0.0`, no limit is enforced and nothing is evicted
  (`fs` behavior); `usage_fraction` is `-1.0`.

## Compatibility

- **Event fd contract:** one adapter, three notifiers from
  `create_event_notifier()`, globally unique as required.
- **fsck:** every disk is the standard flat layout with canonical names, so
  `lmcache tool fsck <path>` works per disk with no changes. v1 has no
  `relative_tmp_dir`, so the `.tmp`-suffix staging leftover detection applies
  as is.
- **Serde / fault-inject wrappers:** they wrap `L2AdapterInterface` and are
  blind to the disk fan-out.
- `persist_enabled: true` (default) keeps files at `close()` — the FS
  default; `false` best-effort unlinks only this process's own writes (see
  Configuration).
- `shared` is rejected: one owning instance per disk set.
- A single-entry `paths` degenerates to a single-disk `fs` that additionally
  runs the per-disk LRU.

## File plan

| file | content |
|---|---|
| `lmcache/v1/distributed/l2_adapters/fs_multi_l2_adapter.py` | `FSMultiL2AdapterConfig` + `FSMultiL2Adapter`; module bottom self-registers `register_l2_adapter_type("fs_multi", ...)` and `register_l2_adapter_factory("fs_multi", ...)` |
| `docs/source/mp/l2_storage/fs_multi.rst` | user doc; `index.rst` gains one toctree entry |
| `tests/v1/distributed/l2_adapters/fs_multi/` | tests below |

Reuse: `encode_fs_filename` / `try_decode_fs_filename` from `key_codec.py`
(public API) directly; the module-level helpers of `fs_l2_adapter.py`
(`_write_full`, `_readinto_full`, `_async_readinto_full`) are imported within
the package — if review objects to referencing private names, the fallback
is to make them public (small change) or copy ~30 lines.

No existing source file changes apart from the docs toctree entry.

## Test plan (test-first, all CPU-only, no native extension needed)

The suite avoids pinning implementation details: placement is observed
through the files on disk, usage through `get_usage()`, and the internal
`_key_disk` / `_disk_lru` structures are touched only where the behavior is
not otherwise observable (marked white-box in the test files).

Config parsing:

1. list form and comma-separated form produce identical configs (with
   whitespace trimmed);
2. missing `paths`, empty list, empty element, non-string element ->
   `ValueError`;
3. duplicate paths -> `ValueError`;
4. `per_disk_capacity_gb` negative / bool / string -> `ValueError`;
   default `0.0`;
5. unknown `selection_algo` -> `ValueError` listing the known algorithms;
   default `"uniform_random"`;
6. an `eviction` block -> `ValueError`, message mentions the per-disk LRU;
7. `"shared": true` -> `ValueError`, message mentions per-instance
   accounting;
8. `help()` covers every field and both rejected keys with their reasons;
9. `serde`, `persist_enabled` and `random_seed` keys accepted; `random_seed`
   defaults to `None`.

Placement and consistency:

10. with `random_seed` set, store enough keys to 4 disks: every disk
    non-empty and roughly balanced (e.g. each disk >= 5% of the files) — a
    statistical assertion; the exact pick sequence is deliberately not
    pinned;
11. storing the same key twice leaves exactly one file across all disks
    (cross-disk dedup); a dedup hit that did not go through a lookup
    still back-fills the key -> disk index;
12. the on-disk file name equals `encode_fs_filename(key)`.

Round trip:

13. store -> lookup -> load returns the original bytes end to end (including
    the 2D lookup pair);
14. restart: pre-create files with canonical names and controlled mtimes,
    construct a new adapter over the same `paths` — lookups hit, loads return
    the right bytes, `_disk_usage` matches the file sizes, and eviction
    order follows mtime (oldest first);
15. a file created on a disk after startup (simulating another writer) is
    still found by lookup (probe fallback);
16. with the index cleared, a load still succeeds (probe fallback).

Per-disk capacity and eviction:

17. store past the per-disk limit: the oldest files on that disk are removed,
    `_disk_usage <= cap` afterwards, listeners saw `on_l2_keys_deleted`
    with the right sizes, `get_usage()` decreased accordingly;
18. eviction is per disk: with seeded placement driving one disk over the
    limit while another stays under, only the over-limit disk's oldest files
    are evicted;
19. a re-stored (recently touched) key is evicted after untouched older
    keys on the same disk;
20. explicit `delete` removes the file, updates the per-disk structures,
    and drops accounting;
21. edge case (optional): a single object larger than the limit is evicted
    once it is the disk's only entry; the next lookup misses.

fsck and persist:

22. after stores and evictions, `scan_fs_directory` on each disk reports
    clean;
23. `close()` with `persist_enabled: false` unlinks only this process's
    writes: files adopted by the startup scan survive; with `true` (the
    default) everything remains.

## Alternatives considered

- **Aggregate capacity + global `L2EvictionController`:** rejected — the
  global quota cannot stop one disk filling (199 GB + 1 GB satisfies a
  200 GB aggregate while the full disk keeps receiving writes).
- **Probing all disks on every lookup miss:** rejected — a cold key would
  cost N stats every time. The startup scan makes the index the common
  path; the probe stays only as the fallback for files that appear after
  the scan.
- **Composite of N `FSL2Adapter`s:** rejected — N x 3 event fds, a demux
  thread, task-id translation, and no way to dedup a key across inner
  adapters.
- **Deterministic `hash(key) % N` placement:** stateless, but not what the
  requirement asks for (`uniform_random`); kept as a future
  `selection_algo` entry where it slots in without touching I/O paths.
- **Encoding the disk index in the file name:** rejected — breaks canonical
  names, decode, and fsck compatibility, and prevents cross-adapter file
  sharing.
- **Building on `fs_native`:** deferred — the C++ `FSConnector` has no
  multi-path support and the agreed parameter set has no native knobs.

## Open decisions for review

1. Eviction granularity: evict-oldest-until-at-or-under-cap after each store
   batch (chosen) vs. a fixed batch or ratio per round — confirm the
   evict-until-under-cap rule.
2. mtime as the restart LRU seed (chosen) vs. unseeded FIFO — confirm mtime.
3. `persist_enabled: false` semantics: best-effort unlink of only this
   process's own writes at `close()`; files adopted by the startup scan
   survive — confirm.
4. The probe fallback stays for files written after startup by other
   processes (rare after `shared` is rejected) — confirm it is kept.
