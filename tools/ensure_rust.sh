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
    for lmcache_rust_tool in "${CARGO:-cargo}" "${RUSTC-${CARGO_BUILD_RUSTC-rustc}}"; do
        lmcache_rust_version=$("$lmcache_rust_tool" --version 2>/dev/null) || return 1
        printf '%s\n' "$lmcache_rust_version" | awk -v minimum="$lmcache_rust_minimum" '
            NR == 1 {
                if ($2 !~ /^[0-9]+\.[0-9]+\.[0-9]+/) exit 1
                split($2, actual, ".")
                split(minimum, required, ".")
                for (i = 1; i <= 3; i++) {
                    if (actual[i]+0 > required[i]+0) exit 0
                    if (actual[i]+0 < required[i]+0) exit 1
                }
            }
            END { if (NR == 0) exit 1 }
        ' || return 1
    done
}

if [ -x "${CARGO_HOME:-$HOME/.cargo}/bin/cargo" ] && ! lmcache_rust_supported; then
    export PATH="${CARGO_HOME:-$HOME/.cargo}/bin:$PATH"
fi
if ! lmcache_rust_supported; then
    if ! command -v rustup >/dev/null 2>&1 &&
        [ ! -x "${CARGO_HOME:-$HOME/.cargo}/bin/rustup" ]; then
        (
            installer=$(curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs) &&
                printf '%s\n' "$installer" | sh -s -- -y --quiet --profile minimal --no-modify-path --default-toolchain none
        ) || return 1
    fi
    export PATH="${CARGO_HOME:-$HOME/.cargo}/bin:$PATH"
    export RUSTUP_TOOLCHAIN=stable
    if ! lmcache_stable_rustc=$(rustup which --toolchain stable rustc 2>/dev/null) ||
        ! lmcache_stable_cargo=$(rustup which --toolchain stable cargo 2>/dev/null) || ! (
        PATH="${lmcache_stable_cargo%/*}:$PATH"
        CARGO="$lmcache_stable_cargo"
        RUSTC="$lmcache_stable_rustc"
        lmcache_rust_supported
    ); then
        rustup toolchain install stable --profile minimal || return 1
        lmcache_stable_rustc=$(rustup which --toolchain stable rustc) || return 1
        lmcache_stable_cargo=$(rustup which --toolchain stable cargo) || return 1
    fi
    export PATH="${lmcache_stable_cargo%/*}:$PATH"
    export CARGO="$lmcache_stable_cargo"
    export RUSTC="$lmcache_stable_rustc"
    if ! lmcache_rust_supported; then
        printf 'Cargo and the selected Rust compiler (%s) must both report version %s or newer\n' \
            "$RUSTC" "$lmcache_rust_minimum" >&2
        return 1
    fi
elif [ -z "${RUSTC+x}${CARGO_BUILD_RUSTC+x}" ]; then
    # Use the validated PATH compiler even if Cargo config sets build.rustc.
    RUSTC=$(command -v rustc) || return 1
    case "$RUSTC" in
        /*) ;;
        *) RUSTC="$PWD/$RUSTC" ;;
    esac
    export RUSTC
fi
unset lmcache_rust_minimum lmcache_rust_tool lmcache_rust_version \
    lmcache_stable_rustc lmcache_stable_cargo
unset -f lmcache_rust_supported
