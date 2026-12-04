#!/bin/sh
# SPDX-License-Identifier: Apache-2.0
# Source this before building LMCache from source in CI or a container.
if [ -x "${CARGO_HOME:-$HOME/.cargo}/bin/cargo" ]; then
    export PATH="${CARGO_HOME:-$HOME/.cargo}/bin:$PATH"
fi
if ! command -v cargo >/dev/null || ! command -v rustc >/dev/null; then
    (
        installer=$(curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs) &&
            printf '%s\n' "$installer" | sh -s -- -y --quiet --profile minimal --no-modify-path
    ) || return 1
    export PATH="${CARGO_HOME:-$HOME/.cargo}/bin:$PATH"
fi
