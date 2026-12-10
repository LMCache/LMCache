# Shared L2 key codec

`lmcache.v1.distributed.key_codec` centralizes storage formatting, filesystem
filenames, hash sharding and recovery. Adapters retain their existing public
interfaces and delegate naming to the shared functions.

The generic storage name is `model@rank@group@hash[@salt]`. Rank is eight
hexadecimal digits. Python/native FS use a `0x` rank prefix, replace model
slashes with `-SEP-` and append `.data`. Raw-block uses URL-escaped model names.
Bigtable retains its configured template and layer suffix. Dynamic NIXL retains
its underscore-separated `.bin` name and two-level hash shard.

Centralization preserves each backend's existing untagged bytes, with and
without salt; no persistent-data migration is needed. Encoding ignores mutable
operational metadata. The identity model itself has no backend formatting
methods.


## Long names and the key sidecar

A name over `NAME_MAX` (255 bytes) becomes `l-<sha256>.data`, where the digest
is `sha256(<sidecar payload> + ".data")`. The payload is the pre-digest storage
name (`model@rank@group@hash[...]`, without the `.data` suffix); the adapter
keeps it next to the object as `l-<sha256>.key` so a directory scan can recover
the key.

Store writes both temporary files first, then renames the data file and the
sidecar. A crash between the two renames leaves a data-only object, which
readers treat as a pre-sidecar object: a scan cannot address it, while a load
still finds it from the key. The load path derives the path from the key and
never reads the sidecar; the read side belongs to the fsck tool. The sidecar is
written and deleted with the data and is never renamed before it.
