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

lmcache_rust_resolve_proxy() {
    # Rustup installs its proxies as links to the rustup executable.
    for lmcache_proxy_manager in "${1%/*}/rustup" \
        "${CARGO_HOME:-${HOME:+$HOME/.cargo}}/bin/rustup" \
        "$(command -v rustup 2>/dev/null || true)"; do
        if [ -n "$lmcache_proxy_manager" ] && [ "$1" -ef "$lmcache_proxy_manager" ]; then
            "$lmcache_proxy_manager" which "$2"
            return $?
        fi
    done
    printf '%s\n' "$1"
}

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
    lmcache_cargo=$(lmcache_rust_resolve_proxy "$lmcache_cargo" cargo 2>/dev/null) || return 1
    lmcache_rustc=$(lmcache_rust_resolve_proxy "$lmcache_rustc" rustc 2>/dev/null) || return 1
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
                # The patch field retains the suffix. A prerelease sorts below the same stable version.
                return actual[3] !~ /^[0-9]+-/
            }
            NR == 1 && $1 == "cargo" && $2 ~ /^[0-9]+\.[0-9]+\.[0-9]+/ {
                split($2, cargo, ".")
            }
            NR == 2 && $1 == "rustc" && $2 ~ /^[0-9]+\.[0-9]+\.[0-9]+/ {
                split($2, rustc, ".")
            }
            END {
                split(minimum, required, ".")
                exit !((1 in cargo) && (1 in rustc) &&
                    cargo[1] == rustc[1] && cargo[2] == rustc[2] &&
                    supported(cargo, required) && supported(rustc, required))
            }
        '
}

if ! lmcache_rust_supported; then
    if [ -n "${CARGO_HOME:-}" ]; then
        lmcache_rust_cargo_home=$CARGO_HOME
    elif [ -n "${HOME:-}" ]; then
        lmcache_rust_cargo_home=$HOME/.cargo
    else
        echo "Set CARGO_HOME or HOME, or provide a supported Rust toolchain to build LMCache" >&2
        return 1
    fi

    if [ ! -x "$lmcache_rust_cargo_home/bin/cargo" ] ||
        ! PATH="$lmcache_rust_cargo_home/bin:$PATH" lmcache_rust_supported; then
        if [ -x "$lmcache_rust_cargo_home/bin/rustup" ]; then
            lmcache_rustup="$lmcache_rust_cargo_home/bin/rustup"
        elif ! lmcache_rustup=$(command -v rustup); then
            if ! command -v curl >/dev/null 2>&1; then
                echo "Install curl or provide a supported Rust toolchain to build LMCache" >&2
                return 1
            fi
            (
                installer=$(curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs) &&
                    printf '%s\n' "$installer" | sh -s -- -y --quiet --profile minimal --no-modify-path --default-toolchain none
            ) || return 1
            lmcache_rustup="$lmcache_rust_cargo_home/bin/rustup"
        fi
        export RUSTUP_TOOLCHAIN=stable
        if ! lmcache_stable_rustc=$("$lmcache_rustup" which --toolchain stable rustc 2>/dev/null) ||
            ! lmcache_stable_cargo=$("$lmcache_rustup" which --toolchain stable cargo 2>/dev/null) || \
            ! lmcache_rust_supported "$lmcache_stable_cargo" "$lmcache_stable_rustc"; then
            "$lmcache_rustup" toolchain install stable --profile minimal || return 1
            lmcache_stable_rustc=$("$lmcache_rustup" which --toolchain stable rustc) || return 1
            lmcache_stable_cargo=$("$lmcache_rustup" which --toolchain stable cargo) || return 1
        fi
        if ! lmcache_rust_supported "$lmcache_stable_cargo" "$lmcache_stable_rustc"; then
            printf 'Cargo and rustc must share a release series and both meet the Rust minimum (%s)\n' \
                "$lmcache_rust_minimum" >&2
            return 1
        fi
    fi
    unset lmcache_rust_cargo_home lmcache_rustup
fi
lmcache_rust_path=$PATH
# Check bare rustc and the selected Cargo under the same candidate PATH.
lmcache_rust_probe_matches() {
    PATH="$lmcache_rust_path" sh -c '
        resolved=$(command -v rustc) &&
            [ "$resolved" -ef "$1" ] &&
            cargo_version=$("$3" --version 2>/dev/null) &&
            [ "$cargo_version" = "$4" ] &&
            version=$(rustc --version) &&
            [ "$version" = "$2" ]
    ' sh "$1" "$lmcache_rustc_version" "$lmcache_cargo" "$lmcache_cargo_version"
}

if ! lmcache_rust_probe_matches "$lmcache_rustc"; then
    # Invoke the checked compiler by its original path so wrappers can use $0.
    lmcache_rustc_quoted=$(printf '%s\n' "$lmcache_rustc" | sed "s/'/'\\\\''/g") || return 1
    mkdir -p "$PWD/build" || return 1
    lmcache_rust_shim_dir=$(mktemp -d "$PWD/build/lmcache-rustc.XXXXXX") || return 1
    lmcache_rust_probe="$lmcache_rust_shim_dir/rustc"
    if ! {
        cat <<'SH' &&
#!/bin/sh
# A compiler wrapper may look up rustc on PATH. Remove this shim first.
shim_dir=${0%/*}
path=:$PATH:
while :; do
    case "$path" in
        *":$shim_dir:"*) path=${path%%":$shim_dir:"*}:${path#*":$shim_dir:"} ;;
        *) break ;;
    esac
done
path=${path#:}
export PATH="${path%:}"
SH
        printf 'exec \047%s\047 "$@"\n' "$lmcache_rustc_quoted"
    } > "$lmcache_rust_probe" || ! chmod u+x "$lmcache_rust_probe"; then
        rm -f "$lmcache_rust_probe"
        rmdir "$lmcache_rust_shim_dir"
        return 1
    fi
    lmcache_rust_path="$lmcache_rust_shim_dir:$lmcache_rust_path"
    if ! lmcache_rust_probe_matches "$lmcache_rust_probe"; then
        rm -f "$lmcache_rust_probe"
        rmdir "$lmcache_rust_shim_dir"
        echo "Could not verify the checked Cargo and rustc with a shim in $PWD/build" >&2
        return 1
    fi
    lmcache_rustc="$lmcache_rust_probe"
fi
export PATH="$lmcache_rust_path"
# Use the checked pair for the build, including when Cargo config sets build.rustc.
export CARGO="$lmcache_cargo" RUSTC="$lmcache_rustc"
unset lmcache_rust_minimum lmcache_cargo lmcache_rustc \
    lmcache_cargo_version lmcache_rustc_version lmcache_stable_rustc lmcache_stable_cargo \
    lmcache_rust_path lmcache_rust_probe lmcache_rust_shim_dir lmcache_rustc_quoted
unset -f lmcache_rust_resolve_proxy lmcache_rust_supported lmcache_rust_probe_matches
