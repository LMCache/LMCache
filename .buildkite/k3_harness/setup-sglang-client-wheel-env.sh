#!/usr/bin/env bash
# Per-job environment setup for the SGLang client-wheel smoke job.
#
# SGLang comes from the CPython 3.12 nightly wheel pinned in
# latest_tested_sglang.txt (the CI image is Python 3.12 / glibc 2.39 / CUDA 13,
# which the cp312 manylinux_2_39 cu130 wheel matches). No rustup/protoc/cmake
# toolchain and no git source build. LMCache is not installed here: the
# workload builds and installs the lmcache-client and lmcache wheels itself.
set -euo pipefail
trap 'echo "ERROR: setup-sglang-client-wheel-env.sh failed at line $LINENO (exit code $?)" >&2' ERR

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
source "${REPO_ROOT}/.buildkite/k3_tests/common_scripts/helpers.sh"
check_gpu_health 80
export_runtime_cuda_arch_list
merge_pr_base_branch
source "${REPO_ROOT}/.buildkite/k3_harness/resolve-pinned-sglang.sh"

if [[ -z "${PINNED_SGLANG_VERSION:-}" ]]; then
    echo "No pinned SGLang nightly version resolved; see resolve-pinned-sglang.sh" >&2
    exit 1
fi
index_args=(
    --only-binary sglang
    --extra-index-url "${PINNED_SGLANG_INDEX_URL:-${SGLANG_NIGHTLY_INDEX_URL}}"
    # torch's CUDA dependencies live on the PyTorch index, as in setup-env.sh.
    --extra-index-url https://download.pytorch.org/whl/cu130
)
echo "--- :package: SGLang ${PINNED_SGLANG_VERSION} from the nightly wheel"
uv pip install "sglang==${PINNED_SGLANG_VERSION}" "${index_args[@]}" \
    --index-strategy unsafe-best-match
python -c "import sglang; print(f'sglang={sglang.__version__} from the nightly wheel')"
