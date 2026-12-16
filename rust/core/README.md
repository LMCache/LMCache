# LMCache Rust core

The extension `lmcache.v1.distributed._rust_core` exports `ObjectKeyIdentity`,
`ObjectKeyBatch`, and `MemoryHandle`. The Python dataclass and the server
keep their current implementation.

Trusted native identity pickles need migration if `model_name` contains `@`,
`object_group_id` is negative, or `cache_salt` contains `@`, `/`, `\` or NUL
or exceeds 128 Python characters. The new constructor rejects these values
when reconstructing an identity.

Load affected pickles with the extension version that wrote them. Export the
six constructor fields as plain Python data in this order: `chunk_hash`,
`kv_rank`, `model_name`, `object_group_id`, `cache_salt`, and `dict(tags)`.
Pickle those field tuples to transfer them to the new environment, where they
can be loaded without importing the old identity class.

For each affected field, map each distinct invalid value to a distinct valid
replacement that does not collide with any existing valid value in that field.
Keep valid values unchanged and use the same mappings wherever keys are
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

Use `ObjectKeyIdentity.for_chunks(chunks, model_name, object_group_id=0,
cache_salt="", tags=None)` for an iterable of (hash, rank) pairs when a
Python list of identities is required. It validates shared fields once, on
the first item. Use `ObjectKeyBatch.from_identities(identities)` to snapshot
Python or native identities with different groups, models, salts or tags.
It preserves input order and leaves `ObjectKey.extra_attributes` with the caller.
`matches(other)` compares the ordered identities of two views.
`has_duplicates()` checks the full identity within the current view.
Both operate on borrowed Rust keys. Python and native identities compare
within their own types. Normalize keys at the boundary before indexing.

`MemoryHandle` is a read-only lease issued by Rust. Its `offset` locates
the block, `extent` includes padding and `used_size` counts payload bytes.
`read()` returns a bytes snapshot of the payload. The last handle keeps the
allocation alive even after its original owner releases it. Python cannot
construct grants. Step 3 will provide the L1 index, allocation, write
permissions and lock state. There is no change to the running server.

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
