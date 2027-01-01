#!/usr/bin/env bash
set -euo pipefail

unset PINNED_VLLM_VERSION PINNED_VLLM_FULL_SHA PINNED_VLLM_ARCHIVE_INDEX_URL
if [[ "$1" == resolve ]]; then
    export USE_PINNED_VLLM=false
    source .buildkite/k3_harness/resolve-pinned-vllm.sh
    spec="$(echo 'vllm>=0.0.0.dev0' | uv pip compile - --no-deps --no-header \
        --no-annotate --refresh-package vllm \
        --index-url "https://wheels.vllm.ai/nightly/${VLLM_CUDA_VARIANT}")"
    [[ "$spec" =~ ^vllm==[^[:space:]]+$ ]] || exit 1
    buildkite-agent meta-data set vllm-candidate "${spec#vllm==} $VLLM_CUDA_VARIANT"
    exit 0
fi

candidate="$(buildkite-agent meta-data get vllm-candidate)"
read -r PINNED_VLLM_VERSION VLLM_CUDA_VARIANT <<< "$candidate"
: "${PINNED_VLLM_VERSION:?}" "${VLLM_CUDA_VARIANT:?}"
export PINNED_VLLM_VERSION VLLM_CUDA_VARIANT
echo "vLLM canary: $candidate"

case "$1" in
    grpc) .buildkite/k3_tests/multiprocess/run.sh vllm_bench ;;
    unit) .buildkite/k3_tests/unit/run.sh ;;
    pin)
        buildkite-agent artifact download "verified_vllm_*.txt" .
        for result in verified_vllm_grpc.txt verified_vllm_unit.txt; do
            diff -u <(echo "$candidate") "$result"
        done
        VLLM_VERSION="$PINNED_VLLM_VERSION" exec bash .github/scripts/pin-tested-vllm.sh
        ;;
    *) exit 1 ;;
esac

actual="$(python3 -c 'from importlib.metadata import version; print(version("vllm"))')"
echo "$actual $VLLM_CUDA_VARIANT" > "verified_vllm_$1.txt"
