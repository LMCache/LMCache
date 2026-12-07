#!/bin/sh
# SPDX-License-Identifier: Apache-2.0
# Source this from the repository root before building LMCache.
if [ ! -f rust/core/Cargo.toml ]; then
    return 0
fi

lmcache_rust_minimum=$(sed -n 's/^[[:blank:]]*rust-version[[:blank:]]*=[[:blank:]]*"\([0-9.]*\)".*/\1/p' rust/core/Cargo.toml)
if [ -z "$lmcache_rust_minimum" ]; then
    echo "Cannot determine the minimum Rust version from rust/core/Cargo.toml" >&2
    return 1
fi

lmcache_rust_supported() {
    lmcache_cargo=$(command -v "${1:-${CARGO:-cargo}}") || return 1
    lmcache_rustc=$(command -v "${2:-${RUSTC:-${CARGO_BUILD_RUSTC:-rustc}}}") || return 1
    case "$lmcache_cargo" in
        /*) ;;
        *) lmcache_cargo="$PWD/$lmcache_cargo" ;;
    esac
    case "$lmcache_rustc" in
        /*) ;;
        *) lmcache_rustc="$PWD/$lmcache_rustc" ;;
    esac
    lmcache_cargo_version=$("$lmcache_cargo" --version 2>/dev/null) || return 1
    lmcache_rustc_version=$("$lmcache_rustc" --version 2>/dev/null) || return 1

    # Match the release series and check the minimum, allowing patch updates.
    printf '%s\n' "$lmcache_cargo_version" "$lmcache_rustc_version" |
        awk -v minimum="$lmcache_rust_minimum" '
            function supported(actual, required, i) {
                for (i = 1; i <= 3; i++) {
                    if (actual[i]+0 != required[i]+0)
                        return actual[i]+0 > required[i]+0
                }
                return 1
            }
            NR == 1 && $1 == "cargo" && $2 ~ /^[0-9]+\.[0-9]+\.[0-9]+/ {
                split($2, cargo, /[.-]/)
            }
            NR == 2 && $1 == "rustc" && $2 ~ /^[0-9]+\.[0-9]+\.[0-9]+/ {
                split($2, rustc, /[.-]/)
            }
            END {
                split(minimum, required, ".")
                exit !((1 in cargo) && (1 in rustc) &&
                    cargo[1] == rustc[1] && cargo[2] == rustc[2] &&
                    supported(cargo, required) && supported(rustc, required))
            }
        '
}

if [ -x "${CARGO_HOME:-$HOME/.cargo}/bin/cargo" ] && ! lmcache_rust_supported; then
    export PATH="${CARGO_HOME:-$HOME/.cargo}/bin:$PATH"
fi
if ! lmcache_rust_supported; then
    if ! command -v rustup >/dev/null 2>&1 &&
        [ ! -x "${CARGO_HOME:-$HOME/.cargo}/bin/rustup" ]; then
        if ! command -v curl >/dev/null 2>&1; then
            echo "Install curl or provide a supported Rust toolchain to build LMCache" >&2
            return 1
        fi
        (
            installer=$(curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs) &&
                printf '%s\n' "$installer" | sh -s -- -y --quiet --profile minimal --no-modify-path --default-toolchain none
        ) || return 1
    fi
    export PATH="${CARGO_HOME:-$HOME/.cargo}/bin:$PATH"
    export RUSTUP_TOOLCHAIN=stable
    if ! lmcache_stable_rustc=$(rustup which --toolchain stable rustc 2>/dev/null) ||
        ! lmcache_stable_cargo=$(rustup which --toolchain stable cargo 2>/dev/null) || \
        ! lmcache_rust_supported "$lmcache_stable_cargo" "$lmcache_stable_rustc"; then
        rustup toolchain install stable --profile minimal || return 1
        lmcache_stable_rustc=$(rustup which --toolchain stable rustc) || return 1
        lmcache_stable_cargo=$(rustup which --toolchain stable cargo) || return 1
    fi
    if ! lmcache_rust_supported "$lmcache_stable_cargo" "$lmcache_stable_rustc"; then
        printf 'Cargo and rustc must share a release series and both meet the Rust minimum (%s)\n' \
            "$lmcache_rust_minimum" >&2
        return 1
    fi
fi
lmcache_rust_path=$PATH
if [ "${lmcache_cargo%/*}" != "${lmcache_rustc%/*}" ]; then
    lmcache_rust_path="${lmcache_cargo%/*}/:$lmcache_rust_path"
fi
lmcache_rust_path="${lmcache_rustc%/*}/:$lmcache_rust_path"
lmcache_rust_probe=$lmcache_rustc
lmcache_rust_shim_dir=
if [ "${lmcache_rustc##*/}" != rustc ]; then
    # Invoke the custom compiler by its original path so wrappers can use $0.
    lmcache_rustc_quoted=$(printf '%s\n' "$lmcache_rustc" | sed "s/'/'\\\\''/g") || return 1
    lmcache_rust_shim_dir=$(mktemp -d "${TMPDIR:-/tmp}/lmcache-rustc.XXXXXX") || return 1
    case "$lmcache_rust_shim_dir" in
        /*) ;;
        *) lmcache_rust_shim_dir="$PWD/$lmcache_rust_shim_dir" ;;
    esac
    lmcache_rust_probe="$lmcache_rust_shim_dir/rustc"
    if ! printf '#!/bin/sh\nexec \047%s\047 "$@"\n' "$lmcache_rustc_quoted" > "$lmcache_rust_probe" ||
        ! chmod u+x "$lmcache_rust_probe"; then
        rm -f "$lmcache_rust_probe"
        rmdir "$lmcache_rust_shim_dir"
        return 1
    fi
    lmcache_rust_path="$lmcache_rust_shim_dir:$lmcache_rust_path"
fi

# Verify the bare command that setuptools-rust will run before exporting PATH.
if ! PATH="$lmcache_rust_path" sh -c '
    resolved=$(command -v rustc) &&
        [ "$resolved" -ef "$1" ] &&
        version=$(rustc --version) &&
        [ "$version" = "$2" ]
' sh "$lmcache_rust_probe" "$lmcache_rustc_version"; then
    if [ -n "$lmcache_rust_shim_dir" ]; then
        rm -f "$lmcache_rust_probe"
        rmdir "$lmcache_rust_shim_dir"
    fi
    echo "Could not run the checked Rust compiler as rustc on PATH" >&2
    return 1
fi
export PATH="$lmcache_rust_path"
# Use the checked pair for the build, including when Cargo config sets build.rustc.
export CARGO="$lmcache_cargo" RUSTC="$lmcache_rustc"
unset lmcache_rust_minimum lmcache_cargo lmcache_rustc \
    lmcache_cargo_version lmcache_rustc_version lmcache_stable_rustc lmcache_stable_cargo \
    lmcache_rust_path lmcache_rust_probe lmcache_rust_shim_dir lmcache_rustc_quoted
unset -f lmcache_rust_supported
