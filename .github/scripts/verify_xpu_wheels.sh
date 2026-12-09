#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Check repaired LMCache XPU wheels; exit non-zero naming each wheel that fails.
#
# - xpu_ops carries its SYCL device image. The image is JIT-compiled SPIR-V,
#   so without it the extension still loads and fails at the first kernel.
# - The SYCL build profile compiles and links every extension with
#   -no-intel-lib, so none may depend on (or vendor) the Intel compiler runtime
#   (libsvml/libimf/libirng/libintlc, ~37 MB). The runtime image ships them via
#   intel-cmplr-lib-rt should anything else need them.
#
# Usage: verify_xpu_wheels.sh <wheel>...
set -euo pipefail

if (( $# == 0 )); then
    echo "usage: verify_xpu_wheels.sh <wheel>..." >&2
    exit 2
fi

workdir=$(mktemp -d)
trap 'rm -rf "$workdir"' EXIT
status=0
for wheel in "$@"; do
    name=$(basename "$wheel")
    echo "=== ${name} ==="
    contents="$workdir/$name"
    python3 -m zipfile -e "$wheel" "$contents"

    mapfile -t ops < <(find "$contents" -name 'xpu_ops*.so')
    if (( ${#ops[@]} != 1 )); then
        echo "::error::${name}: expected one xpu_ops extension, found ${#ops[@]}" >&2
        status=1
        continue
    fi
    offload=$(readelf -S -W "${ops[0]}" | grep -E '(__CLANG_OFFLOAD_BUNDLE__sycl-|\.llvm\.offloading)' || true)
    if [[ -n "$offload" ]]; then
        echo "$offload"
    else
        echo "::error::${name}: ${ops[0]##*/} has no SYCL device image" >&2
        status=1
    fi
    readelf -d "${ops[0]}" | grep NEEDED || true

    if vendored=$(find "$contents" -path '*lmcache.libs*' -name 'lib*.so*' | grep -E 'lib(svml|imf|irng|intlc)'); then
        echo "::error::${name} vendors the Intel compiler runtime: ${vendored}" >&2
        status=1
    fi
    dynamic=$(find "$contents" -name '*.so*' -type f -exec readelf -d {} +)
    if linked=$(grep NEEDED <<<"$dynamic" | grep -E 'lib(svml|imf|irng|intlc)'); then
        echo "::error::${name} links the Intel compiler runtime: ${linked}" >&2
        status=1
    fi
done
exit "$status"
