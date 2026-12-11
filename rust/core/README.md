# LMCache Rust core

The extension exports `lmcache.v1.common._rust_core.ObjectKeyIdentity` with the
six identity fields used by LMCache. The existing Python dataclass and server
keep their current implementation.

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
    cp -f "rust/core/target/debug/$library" "lmcache/v1/common/_rust_core$suffix"
    python -m pytest tests/v1/common/test_rust_object_key_identity.py
)
```
