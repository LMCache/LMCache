# LMCache Rust core

The extension `lmcache.v1.distributed._rust_core` exports `ObjectKeyIdentity` and
`ObjectKeyBatch`. The existing Python dataclass and server keep their current
implementation.

To migrate trusted native identity pickles with `@` in `model_name`, load them
in an environment with the extension version that wrote them. Export the six
constructor fields as plain Python data in this order: `chunk_hash`, `kv_rank`,
`model_name`, `object_group_id`, `cache_salt`, and `dict(tags)`. Pickle those
field tuples to transfer them to the new environment, where they can be loaded
without importing the old identity class. Choose a distinct valid replacement
for each legacy model name and use the same mapping wherever those keys are
produced or looked up. Pass the migrated fields to `ObjectKeyIdentity` in the
new environment and pickle the resulting identities.

`ObjectKeyBatch(chunk_hashes, kv_ranks, model_name, object_group_id=0,
cache_salt=None, tags=None)` holds the identities for one object group. It
orders keys first by the supplied chunk hashes, then by the supplied KV ranks.
The batch owns packed hash bytes, ranks, and the group's shared identity
fields. Indexing and iteration create identities on demand. Slices share the
Rust storage and keep it alive independently of the original batch. Native
consumers can borrow a key for the batch's lifetime without copying its hash
or rank. Only consumers that retain a key need to convert it to an owned key.

For a contiguous `bytes` payload, use
`ObjectKeyBatch.from_packed(hashes, width, start, end, kv_ranks, model_name, object_group_id, cache_salt, tags)`.
The half-open range `[start, end)` counts chunks before expanding ranks.
Each chunk occupies `width` bytes, so a fixed-width batch needs no offset
table. The width must be positive and divide the payload length exactly.
Use the original constructor for variable-length hashes.

```python
from lmcache.v1.distributed._rust_core import ObjectKeyBatch

batch = ObjectKeyBatch.from_packed(b"aabbcc", 2, 1, 3, [0, 1], "model", 0, "", {})
view = batch.select([3, 0, 3])
assert [(key.chunk_hash, key.kv_rank) for key in view] == [
    (b"cc", 1), (b"bb", 0), (b"cc", 1)
]
```

A nonempty full-range batch retains the original built-in `bytes`. A
subrange copies only its own bytes. A `bytes` subclass is copied so its
attributes cannot form a cycle with the batch. Slices and `select(positions)`
share the resulting storage. Positions are nonnegative indices into the
current view after rank expansion. Order and duplicates are preserved.
A small view can therefore keep the source batch's entire buffer alive.

The Rust batch represents identity fields. Callers still own request metadata
such as `ObjectKey.extra_attributes`. Equality and hashing apply within
each identity type. An L1 implementation must convert incoming keys to one
representation before indexing. Native DRAM L1 memory handles must retain
buffers through async use and prevent reuse until those accesses finish.
The L1 implementation will test this boundary alongside its locks and allocator.

The main Linux CUDA and Apple Silicon CPU release wheels bundle the prebuilt
extension. A regular source install uses Python and needs no Rust toolchain.
The source distribution includes the Rust sources and lockfile. To build the
extension from source as part of an LMCache install, set
`LMCACHE_BUILD_RUST_CORE=1` on the regular build command with Rust 1.83 or newer
installed. This works with `NO_GPU_EXT=1` for CPU builds. `NO_NATIVE_EXT=1`
omits the extension.

Build and test the extension from the repository root on Linux or macOS with
the LMCache Python test dependencies installed:

```sh
(
    set -e
    cargo build --locked --manifest-path rust/core/Cargo.toml --target-dir rust/core/target
    case "$(uname -s)" in
        Darwin) library=liblmcache_rust_core.dylib ;;
        Linux) library=liblmcache_rust_core.so ;;
    esac
    suffix=$(python -c 'import sysconfig; print(sysconfig.get_config_var("EXT_SUFFIX"))')
    extension="lmcache/v1/distributed/_rust_core$suffix"
    if [ -e "$extension" ] || [ -L "$extension" ]; then
        echo "A Rust extension already exists at $extension. Move it aside before running these tests." >&2
        exit 1
    fi
    ln -s "$PWD/rust/core/target/debug/$library" "$extension"
    trap 'rm -f "$extension"' EXIT
    trap 'exit 129' HUP
    trap 'exit 130' INT
    trap 'exit 143' TERM
    python -m pytest tests/v1/distributed/rust_core_contract
)
```
