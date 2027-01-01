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
<base>/_long/<chunk 0>/<chunk 1>/.../<last chunk>.data         # overlong name
```

- Concatenating the path components under `_long/` (with the final `.data`
  suffix) reconstructs the legacy filename, which `decode_fs_filename` (or the
  native `filename_to_key`) already parses.
- Each component is at most `NAME_MAX` bytes. Splitting and joining must be
  UTF-8-boundary aware; a depth limit / fallback is needed for names that are
  still too long.
- One object still has exactly one data file. Store creates the parent
  directories; delete unlinks the data file. Empty directories can be cleaned
  best effort by fsck or left in place.
- Scan walks the reserved directory recursively, reconstructs the filename from
  the relative path, and passes it to the existing decoder. Existing
  `l-<sha256>.data` digest names still decode to nothing and stay skipped.
- Load and delete compute the same path from the key, so the hot path stays
  deterministic and needs no extra metadata read.

## Compatibility

A long key stored before this change is at `l-<sha256>.data`. After the path
layout change, load and delete should try the new hierarchical path first and
fall back to the legacy digest path when it is absent; otherwise old long-name
objects become unreachable by key. Store needs a policy to avoid leaving a
duplicate legacy file when a digest object already exists.

Short-name paths do not change. Existing digest files remain skipped by scans.

## Trade-offs

- No sidecar, xattr, new inode per object, per-key lock or orphan-object GC.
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
2. **Encoding.** Splitting the legacy filename on UTF-8 boundaries under a
   reserved directory is simple and exact. Mapping `model_name` path components
   to real directories would share directories per model, but needs escaping
   for `..`, absolute paths and a single segment over 255 bytes. Start with raw
   byte chunking and compare directory depth/shareability?
3. **Reserved marker.** Pick a directory name that cannot collide with existing
   filenames (for example `_long/`) and define how scan distinguishes valid
   encoded paths from unrelated files.
4. **Scope.** Should the Python FS adapter land first behind the shared codec,
   or should the Python/native path codecs and scanners move together?
5. **Value.** If mounted-FS constraints make the path layout too large, keep
   the current digest + skip limitation and document it instead.

## Implementation notes

- `key_codec.encode_fs_path()` and `try_decode_fs_path()` implement the
  `_long/<chunk>/.../<last>.data` layout. The legacy filename is split on UTF-8
  boundaries into at most `FS_LONG_PATH_MAX_CHUNKS` (8) components, each bounded
  so the last component plus `.data` fits `NAME_MAX`. If more components would
  be needed, the path falls back to the legacy `l-<sha256>.data` digest.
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
  and HF3FS use it for reads/writes; FSConnector creates the nested parent
  directories, HF3FS reuses `ensure_parent_dir_()`, and the HF3FS startup scan
  walks `_long/` recursively and strips the two shard directories when
  `shard_dirs` is enabled. The Python `fs_native` file-path callback uses
  `encode_fs_path()` so it matches the C++ connector.
- Startup registration into capacity accounting / eviction is still not wired:
  `fs_integrity.scan_fs_directory()` is consumed by the `lmcache tool fsck`
  report only. This PR provides the recoverable path + decoder that a
  registration consumer can use.

Remaining questions: mounted-FS validation (including what to do if directory
creation is unavailable), HF3FS cluster validation, whether to keep the
8-component fallback cap, and wiring scan results into startup registration.
