#!/usr/bin/env bash
# Per-job environment setup for SGLang tests in the multiprocess suite.
# CI callers may override SGLANG_INSTALL_SPEC with a branch, wheel, or
# commit-pinned git URL. Otherwise the latest Buildkite-verified nightly is
# installed as a wheel when available.
set -euo pipefail
trap 'echo "ERROR: setup-sglang-env.sh failed at line $LINENO (exit code $?)" >&2' ERR

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
source "${REPO_ROOT}/.buildkite/k3_tests/common_scripts/helpers.sh"
check_gpu_health 80
export_runtime_cuda_arch_list
merge_pr_base_branch

source "${REPO_ROOT}/.buildkite/k3_harness/resolve-pinned-sglang.sh"
. tools/ensure_rust.sh

echo "--- :package: SGLang + LMCache install"
wheel_args=()
if [[ -z "${SGLANG_INSTALL_SPEC:-}" && -n "${PINNED_SGLANG_VERSION}" ]]; then
    # Match the client-wheel job's CUDA indexes and dependency resolution.
    wheel_args=(
        "sglang==${PINNED_SGLANG_VERSION}"
        --only-binary sglang
        --extra-index-url "${PINNED_SGLANG_INDEX_URL:-${SGLANG_NIGHTLY_INDEX_URL}}"
        --extra-index-url https://download.pytorch.org/whl/cu130
        --index-strategy unsafe-best-match
    )
    # Only a missing wheel permits a source build. Dependency errors must surface.
    uv pip install --dry-run --no-deps "${wheel_args[@]}" || {
        probe_status=$?
        if [[ "$probe_status" != 1 || -z "${PINNED_SGLANG_SHA}" ]]; then
            exit "$probe_status"
        fi
        echo "No compatible wheel for ${PINNED_SGLANG_VERSION}, building ${PINNED_SGLANG_SHA}"
        wheel_args=()
    }
fi

if (( ${#wheel_args[@]} )); then
    echo "Installing SGLang ${PINNED_SGLANG_VERSION} from the nightly wheel"
    uv pip install "${wheel_args[@]}"
else
    # Source builds need protoc for sglang-grpc and cmake for native dependencies.
    if ! command -v protoc >/dev/null || ! command -v cmake >/dev/null; then
        apt-get update
        apt-get install -y --no-install-recommends protobuf-compiler cmake
    fi
    if [[ -z "${SGLANG_INSTALL_SPEC:-}" ]]; then
        SGLANG_INSTALL_SPEC="git+https://github.com/sgl-project/sglang.git@${PINNED_SGLANG_SHA:-main}#subdirectory=python"
    fi
    export PATH="$(dirname "$CARGO"):$PATH"
    echo "Installing SGLang from ${SGLANG_INSTALL_SPEC}"
    uv pip install "${SGLANG_INSTALL_SPEC}"
fi
export SETUPTOOLS_SCM_PRETEND_VERSION_FOR_LMCACHE="${SETUPTOOLS_SCM_PRETEND_VERSION_FOR_LMCACHE:-0.0.0+ci}"

uv pip uninstall cupy-cuda12x 2>/dev/null || true
uv pip install -c requirements/build.txt setuptools-rust
uv pip install -e . --no-build-isolation

uv pip install -r requirements/proto.txt
echo "--- :gear: Generating LMCache gRPC bindings"
python "${REPO_ROOT}/lmcache/v1/transport/grpc/_proto_gen/_generate.py"

python -c "import lmcache, sglang; print(f'sglang={sglang.__version__}; lmcache OK')"
python -c "import cupy; print(f'cupy={cupy.__version__}')"
