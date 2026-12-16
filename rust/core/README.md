# LMCache Rust core

The extension `lmcache.v1.distributed._rust_core` exports `ObjectKeyIdentity`,
`ObjectKeyBatch`, and `MemoryHandle`. The Python dataclass and the server
keep their current implementation.

For one object group, `ObjectKeyBatch(chunk_hashes, kv_ranks, model_name,
object_group_id=0, cache_salt=None, tags=None)` shares the common fields
and expands ranks within each chunk. Rust can borrow a key for a lookup.
Python indexing and iteration create individual identities on demand.

Use `from_packed()` for fixed-width hashes. The width must be positive
and divide the buffer length. The range counts chunks before rank expansion.
`select()` takes nonnegative positions in the current view, including repeats.

```python
from lmcache.v1.distributed._rust_core import ObjectKeyBatch

batch = ObjectKeyBatch.from_packed(b"aabbcc", 2, 1, 3, [0, 1], "model", 0, "", {})
view = batch.select([3, 0, 3])
assert [(key.chunk_hash, key.kv_rank) for key in view] == [
    (b"cc", 1), (b"bb", 0), (b"cc", 1)
]
```

A nonempty full range shares built-in `bytes`. Subranges copy just the selected
bytes. Subclasses are copied to avoid reference cycles. Slices and selections
retain the entire batch. `matches()` compares identities in order and
`has_duplicates()` checks for repeated identities in the current view.

`ObjectKeyBatch.from_identities()` snapshots mixed Python and native identities
in order. Request metadata stays with the caller. Python and native identities
compare within their own types. `ObjectKeyIdentity.for_chunks()` builds a list
from (hash, rank) pairs and validates shared fields on the first pair.

**Trusted native pickles.** Older versions accepted `@` in model names, negative
group IDs and salts containing `@`, `/`, `\`, NUL or over 128 characters.
Before upgrading, use the original extension to export affected keys as plain
`(chunk_hash, kv_rank, model_name, object_group_id, cache_salt, dict(tags))`
tuples. Map each invalid value to a distinct unused valid value in its field,
consistently across writers and readers. Leave valid values unchanged.
Reconstruct with `ObjectKeyIdentity(*fields)` and pickle the migrated keys.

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
