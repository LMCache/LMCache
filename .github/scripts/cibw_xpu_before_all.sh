#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# cibuildwheel before-all step of the XPU wheel build (.github/cibuildwheel/xpu.toml).
#
# Runs once in the PyTorch XPU builder container, on cibuildwheel's copy of the
# checkout (the host checkout is untouched):
# 1. Refuse a DPC++ compiler (icpx) from another major.minor release than, or
#    newer than, the SYCL runtime that the runtime torch pins (intel-sycl-rt).
#    Code from a newer compiler can need libsycl symbols that runtime lacks.
# 2. Point the one "torch==..." pin in pyproject.toml's [build-system] table at
#    the runtime torch; torch== strings in other tables are left alone. That pin
#    follows the CUDA release torch, and a constraint cannot widen it.
# 3. Write that pin as the pip constraint for every isolated build and test
#    environment; the wheel's own torch dependency is unpinned.
#
# Usage: TORCH_XPU_VERSION=2.15.0+xpu XPU_SYCL_RUNTIME_VERSION=2026.1.2 \
#        cibw_xpu_before_all.sh <project_dir>
set -euo pipefail

project=${1:?usage: cibw_xpu_before_all.sh <project_dir>}
torch_version=${TORCH_XPU_VERSION:?TORCH_XPU_VERSION is required, e.g. 2.15.0+xpu}
runtime=${XPU_SYCL_RUNTIME_VERSION:?XPU_SYCL_RUNTIME_VERSION is required, e.g. 2026.1.2}

# Also keeps the value safe for the awk replacement below: no \, & or quote.
if [[ ! "$torch_version" =~ ^[0-9][0-9A-Za-z.]*\+xpu$ ]]; then
    echo "TORCH_XPU_VERSION must be an XPU torch version such as 2.15.0+xpu, got: $torch_version" >&2
    exit 1
fi

release='([0-9]+)\.([0-9]+)\.([0-9]+)'
if [[ ! "$runtime" =~ ^$release ]]; then
    echo "XPU_SYCL_RUNTIME_VERSION must start with a X.Y.Z release, got: $runtime" >&2
    exit 1
fi
runtime_series="${BASH_REMATCH[1]}.${BASH_REMATCH[2]}"
runtime_patch=${BASH_REMATCH[3]}

if ! command -v icpx >/dev/null; then
    echo "icpx is not on PATH; build in the PyTorch XPU builder image" >&2
    exit 1
fi
banner=$(icpx --version)
if [[ ! "$banner" =~ Compiler\ $release ]]; then
    echo "Cannot read the DPC++ release from icpx --version: ${banner%%$'\n'*}" >&2
    exit 1
fi
compiler="${BASH_REMATCH[1]}.${BASH_REMATCH[2]}.${BASH_REMATCH[3]}"
if [[ "${BASH_REMATCH[1]}.${BASH_REMATCH[2]}" != "$runtime_series" ]] ||
    (( BASH_REMATCH[3] > runtime_patch )); then
    echo "DPC++ ${compiler} does not match SYCL runtime ${runtime}: need ${runtime_series}.x, not newer than the runtime" >&2
    exit 1
fi

pyproject="$project/pyproject.toml"
retargeted="${pyproject}.xpu"
# Count and rewrite pins only inside the [build-system] table: a torch== string
# in any other table is not the build pin. A line starting with "[" opens a
# table, [[array-of-tables]] included.
pins=$(awk -v pin="\"torch==${torch_version}\"" -v out="$retargeted" '
    /^[[:space:]]*\[/ { in_build_system = ($0 ~ /^[[:space:]]*\[build-system\][[:space:]]*(#.*)?$/) }
    in_build_system { pins += gsub(/"torch==[^"]*"/, pin) }
    { print > out }
    END { print pins + 0 }
' "$pyproject")
if (( pins != 1 )); then
    rm -f "$retargeted"
    echo "Expected one quoted \"torch==...\" pin in the [build-system] table of ${pyproject}, found ${pins}" >&2
    exit 1
fi
mv "$retargeted" "$pyproject"
printf 'torch==%s\n' "$torch_version" > "$project/cibw-xpu-constraints.txt"
echo "Building against torch==${torch_version} with DPC++ ${compiler} (SYCL runtime ${runtime})"
