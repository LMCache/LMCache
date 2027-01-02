# Hierarchical path layout for long-name FS objects

Status: **Python FS adapter + native fs_native/HF3FS path codec and scan aligned.**
Startup registration wiring remains a follow-up. Tracking issue: #7047.

## Context

FS L2 filenames encode the full `ObjectKey` in the filename:

```
<model>@<rank>@<group>@<hash>[@<salt>][@<tags>].data
```

`/` in the model name is replaced with `-SEP-`. `lmcache.v1.distributed.key_codec`
produces these names for the Python FS adapter, and `csrc/storage_backends/keys.h`
produces the matching names for `fs_native` and HF3FS.

A long model path, salt or tag set can push the encoded name past `NAME_MAX`
(255 bytes). For that case the codec hashes the whole name and stores the object
as `l-<sha256>.data`. That keeps the key -> path mapping deterministic for store,
load and delete, but the name carries no key: a directory scan cannot recover the
`ObjectKey`, so restart registration, capacity accounting and eviction skip these
objects (#5372).

The sidecar proposal (#7367) was closed. For each long-name object it added a
second inode plus orphan/GC handling. Storing the key as an xattr avoids the
extra inode, but still adds an operation and is not supported by every mounted
filesystem.

## Proposal

Keep the legacy flat layout for names that already fit. For a name that would
exceed `NAME_MAX`, split the reversible legacy filename into path components
instead of hashing it, so the key stays recoverable from the path.

```
<base>/<model>@<rank>@<group>@<hash>[@<salt>][@<tags>].data   # fits, unchanged
<base>/_long/<last chunk>/.../<chunk 1>/<chunk 0>.data         # overlong name
```

- The path components are the legacy filename's chunks in reverse order: the
  first original chunk (carrying the object-specific model/rank/hash prefix)
  is the final `<...>.data` filename, and the trailing chunks become
  directories. Reversing the components and putting `.data` back on the head
  reconstructs the legacy filename, which `decode_fs_filename` (or the native
  `filename_to_key`) already parses.
- Each component is at most `NAME_MAX` bytes. Splitting and joining must be
  UTF-8-boundary aware; a depth limit / fallback is needed for names that are
  still too long.
- One object still has exactly one data file. Store creates the parent
  directories; delete unlinks the data file. Empty directories can be cleaned
  best effort by fsck or left in place. Since chunks are reversed, keys that
  share their trailing fields (salt and tags) share directories. With the
  representative key shape in the tests, 200 objects with different chunk
  hashes share one directory under `_long/`, rather than creating 200
  per-object directories.
- Scan walks the reserved directory recursively, reconstructs the filename from
  the relative path, and passes it to the existing decoder. Existing
  `l-<sha256>.data` digest names still decode to nothing and stay skipped.
- Load and delete compute the same path from the key, so the hot path stays
  deterministic and needs no extra metadata read.

## Compatibility

A long key stored before this change is at `l-<sha256>.data`. Load, exists and
delete try the new hierarchical path first and fall back to the legacy digest
path when it is absent; otherwise old long-name objects become unreachable by
key. Store skips the key when either path exists, and delete removes both so a
stale digest cannot resurface. The Python FS adapter, native FSConnector and
HF3FS connector implement this fallback; digest files remain skipped by scans.

Short-name paths do not change.

## Trade-offs

- No sidecar, xattr, per-object directory, per-key lock or orphan-object GC.
  A key whose long trailing fields are unique still needs directory components
  that differ from other keys; only keys sharing those fields share the
  directory path.
- Store gains directory creation for new path prefixes; scan becomes recursive.
- The layout is a codec change shared by the Python adapter and native
  `fs_native`/HF3FS code, so both sides need matching encoders, decoders and
  tests before either path layout is relied on.
- HF3FS already supports nested `shard_dirs` and a recursive scan, so nested
  paths have precedent; other mounted filesystems still need checking.

## Open questions

1. **Mounted filesystem support.** Which filesystems are in scope for nested
   directories and recursion? If directory creation is unsupported, or a path
   is too deep, should we fall back to the current digest + skip behavior
   instead of failing stores?
2. **Encoding.** Raw UTF-8 chunks in reverse order already share directories
   when keys share their tail (for example the same long model and salt).
   Splitting field-aware could share directories for keys whose long fields
   differ, but needs an escaping/field-boundary format beyond the legacy
   filename. Should that be considered if mounted-FS testing shows the shared
   tail split is insufficient?
3. **Reserved marker.** Pick a directory name that cannot collide with existing
   filenames (for example `_long/`) and define how scan distinguishes valid
   encoded paths from unrelated files.
4. **Scope.** Should the Python FS adapter land first behind the shared codec,
   or should the Python/native path codecs and scanners move together?
5. **Value.** If mounted-FS constraints make the path layout too large, keep
   the current digest + skip limitation and document it instead.

## Implementation notes

- `key_codec.encode_fs_path()` and `try_decode_fs_path()` implement the
  `_long/<tail>/.../<head>.data` layout. The legacy filename is split on UTF-8
  boundaries into at most `FS_LONG_PATH_MAX_CHUNKS` (8) components, each bounded
  so the head component plus `.data` fits `NAME_MAX`; the components are then
  reversed in the path. Empty, `.` or `..` components, and names requiring more
  than 8 components, fall back to the legacy `l-<sha256>.data` digest. Python
  and `keys.h` apply the same checks.
- The Python FS adapter uses the hierarchical path for lookup/load/store/delete.
  It tries the hierarchical path first and falls back to the legacy digest path
  for lookup/load/delete; store skips the key if either path exists.
- Store creates parent directories for the final path and for the staging path
  when `relative_tmp_dir` is configured.
- `fs_integrity.scan_fs_directory()` scans the `_long/` tree recursively,
  validates the reconstructed key and its canonical path, and still treats
  root-level digest names as healthy legacy objects.
- `keys.h` now has the matching `hierarchical_long_names` option on
  `key_to_filename()` and `path_to_key()`. `FSConnector` (native `fs_native`)
  and HF3FS use it for reads/writes and also probe the legacy digest path for
  reads, exists and deletes; a store skips when either path already exists.
  FSConnector creates the nested parent directories, HF3FS reuses
  `ensure_parent_dir_()`, and the HF3FS startup scan walks `_long/` recursively
  and strips the two shard directories when `shard_dirs` is enabled. The Python
  `fs_native` file-path callback uses `encode_fs_path()` and falls back to the
  legacy digest path for shadow-L1 file binds.
- Startup registration into capacity accounting / eviction is still not wired:
  `fs_integrity.scan_fs_directory()` is consumed by the `lmcache tool fsck`
  report only. This PR provides the recoverable path + decoder that a
  registration consumer can use.

Remaining questions: mounted-FS validation (including what to do if directory
creation is unavailable), HF3FS cluster validation, whether to keep the
8-component fallback cap, and wiring scan results into startup registration.
