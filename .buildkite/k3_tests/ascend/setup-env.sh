#!/usr/bin/env bash
# Shared Ascend CI setup. Source from run-unit-tests.sh or run-e2e.sh.
# Installs the pull request checkout and LMCache-Ascend into a
# --system-site-packages venv on top of the agent container's torch/torch_npu/vLLM.
set -euo pipefail
set +x

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="${BUILDKITE_BUILD_CHECKOUT_PATH:-$(cd "${SCRIPT_DIR}/../../.." && pwd)}"
if [[ -n "${BUILDKITE_BUILD_CHECKOUT_PATH:-}" ]]; then
    _script_real="$(readlink -f "${SCRIPT_DIR}")"
    _checkout_real="$(readlink -f "${BUILDKITE_BUILD_CHECKOUT_PATH}")"
    case "${_script_real}" in
        "${_checkout_real}"|"${_checkout_real}"/*)
            echo "[ascend-ci] ERROR: refusing to run Ascend CI scripts from the job checkout" >&2
            exit 1
            ;;
    esac
fi

export ASCEND_HOME_PATH="${ASCEND_HOME_PATH:-/usr/local/Ascend/ascend-toolkit/latest}"
export ASCEND_RT_VISIBLE_DEVICES="${ASCEND_RT_VISIBLE_DEVICES:-0}"
ASCEND_PLUGIN_REF="${LMCACHE_ASCEND_REF:-main}"
ASCEND_PLUGIN_REPO="${LMCACHE_ASCEND_REPO:-https://github.com/LMCache/LMCache-Ascend.git}"
ARTIFACT_DIR="${REPO_ROOT}/ascend-ci-artifacts"
export ASCEND_CI_JUNIT_DIR="${ARTIFACT_DIR}/junit"
mkdir -p "${ASCEND_CI_JUNIT_DIR}"

redact_addresses() {
    sed -E \
        -e 's/\b([0-9]{1,3}\.){3}[0-9]{1,3}\b/[redacted-ip]/g' \
        -e 's/\b([0-9A-Fa-f]{2}:){5}[0-9A-Fa-f]{2}\b/[redacted-mac]/g' \
        -e 's/\b([0-9A-Fa-f]{0,4}:){3,7}[0-9A-Fa-f]{0,4}\b/[redacted-ip]/g' \
        -e 's/(^|[^0-9A-Fa-f:])::[0-9A-Fa-f:.]*/\1[redacted-ip]/g'
}

fail() {
    printf '[ascend-ci] ERROR: %s\n' "$*" | redact_addresses \
        | tee -a "${ARTIFACT_DIR}/failure.log" >&2
    exit 1
}

if command -v npu-smi >/dev/null 2>&1; then
    npu-smi info 2>&1 | redact_addresses | tee "${ARTIFACT_DIR}/host-npu-smi.txt" || true
fi

shopt -s nullglob
_davinci_nodes=(/dev/davinci[0-9]*)
shopt -u nullglob
IFS=',' read -ra _devs <<< "${ASCEND_RT_VISIBLE_DEVICES}"
[[ ${#_devs[@]} -gt 0 ]] || fail "ASCEND_RT_VISIBLE_DEVICES is empty"
for _d in "${_devs[@]}"; do
    [[ "${_d}" =~ ^[0-9]+$ && "${_d}" -lt "${#_davinci_nodes[@]}" ]] \
        || fail "ASCEND_RT_VISIBLE_DEVICES=${_d} out of range (${#_davinci_nodes[@]} davinci devices visible)"
done
for _node in /dev/davinci_manager /dev/devmm_svm /dev/hisi_hdc; do
    [[ -e "${_node}" ]] || fail "missing ${_node}"
done

WORK_DIR="$(mktemp -d /tmp/lmcache-ascend-ci.XXXXXX)"
cleanup_inner() { rm -rf "${WORK_DIR}" 2>/dev/null || true; }
trap cleanup_inner EXIT

PLUGIN_ROOT="${LMCACHE_ASCEND_CHECKOUT_PATH:-${XDG_CACHE_HOME:-${HOME}/.cache}/lmcache-ascend-ci}"
if [[ -n "${LMCACHE_ASCEND_CHECKOUT_PATH:-}" ]]; then
    [[ -d "${PLUGIN_ROOT}" ]] || fail "pre-provisioned LMCache-Ascend checkout is missing"
else
    if [[ ! -d "${PLUGIN_ROOT}/.git" ]]; then
        mkdir -p "$(dirname "${PLUGIN_ROOT}")"
        git -c core.hooksPath=/dev/null init -q "${PLUGIN_ROOT}"
        git -c core.hooksPath=/dev/null -C "${PLUGIN_ROOT}" remote add origin "${ASCEND_PLUGIN_REPO}"
    else
        git -c core.hooksPath=/dev/null -C "${PLUGIN_ROOT}" remote set-url origin "${ASCEND_PLUGIN_REPO}"
    fi
    git -c core.hooksPath=/dev/null -C "${PLUGIN_ROOT}" fetch -q --depth 1 origin "${ASCEND_PLUGIN_REF}" \
        || fail "git fetch LMCache-Ascend failed"
    git -c core.hooksPath=/dev/null -C "${PLUGIN_ROOT}" checkout -q -f --detach FETCH_HEAD \
        || fail "git checkout LMCache-Ascend failed"
    git -c core.hooksPath=/dev/null -C "${PLUGIN_ROOT}" clean -ffd -q || true
    git -c core.hooksPath=/dev/null -C "${PLUGIN_ROOT}" submodule update --init --force --recursive --depth 1 \
        || git -c core.hooksPath=/dev/null -C "${PLUGIN_ROOT}" submodule update --init --force --recursive \
        || fail "LMCache-Ascend submodule init failed"
    git -c core.hooksPath=/dev/null -C "${PLUGIN_ROOT}" submodule foreach --recursive 'git clean -ffd -q' >/dev/null 2>&1 || true
fi
cp -a "${PLUGIN_ROOT}" "${WORK_DIR}/LMCache-Ascend"
PLUGIN_DIR="${WORK_DIR}/LMCache-Ascend"

git -C "${REPO_ROOT}" rev-parse --is-inside-work-tree >/dev/null 2>&1 \
    || fail "LMCache checkout is not a git work tree"
git -C "${REPO_ROOT}" config --local core.hooksPath /dev/null || true
cd "${REPO_ROOT}"
# shellcheck source=../common_scripts/helpers.sh
source "${SCRIPT_DIR}/../common_scripts/helpers.sh"
merge_pr_base_branch

export no_proxy="127.0.0.1,localhost,${no_proxy:-}"
export NO_PROXY="127.0.0.1,localhost,${NO_PROXY:-}"
export LMCACHE_TRACK_USAGE=false
export PYTHONHASHSEED=0
unset NO_NATIVE_EXT NO_CUDA_EXT
# Test steps do not invoke buildkite-agent; scrub agent tokens before running PR code.
unset BUILDKITE_AGENT_ACCESS_TOKEN BUILDKITE_AGENT_ENDPOINT \
    BUILDKITE_COMMAND_EVAL BUILDKITE_PLUGINS_ENABLED BUILDKITE_SCRIPT_PATH

export LD_LIBRARY_PATH="${LD_LIBRARY_PATH:-}:${ASCEND_HOME_PATH}/$(uname -i)-linux/devlib"
for _inc in "${ASCEND_HOME_PATH}"/*/pkg_inc /usr/local/Ascend/cann-*/aarch64-linux/pkg_inc; do
    if [[ -d "${_inc}" ]]; then
        export CPLUS_INCLUDE_PATH="${_inc}:${CPLUS_INCLUDE_PATH:-}"
        export C_INCLUDE_PATH="${_inc}:${C_INCLUDE_PATH:-}"
        break
    fi
done

echo "--- :ascend: Installing LMCache and LMCache-Ascend in venv"
python3 -m venv --system-site-packages "${WORK_DIR}/.venv"
# shellcheck disable=SC1091
source "${WORK_DIR}/.venv/bin/activate"
python -m pip install -q --upgrade pip
python -m pip install -q -r requirements/common.txt -r requirements/test.txt
# Keep torch_npu out of the pip build process: setup.py runs grpc_tools.protoc
# in-process after importing torch, and CANN + in-process libprotoc segfaults (exit 139).
# NO_GPU_EXT is left unset: it makes resolve_profile() return before BUILD_WITH_ASCEND
# is read, so lmcache.npu_ops would not be built. BUILD_WITH_ASCEND selects Ascend only.
TORCH_DEVICE_BACKEND_AUTOLOAD=0 BUILD_WITH_ASCEND=1 \
    SETUPTOOLS_SCM_PRETEND_VERSION_FOR_LMCACHE=0.0.0+ci \
    python -m pip install -q --no-build-isolation -e "${REPO_ROOT}"
TORCH_DEVICE_BACKEND_AUTOLOAD=0 SETUPTOOLS_SCM_PRETEND_VERSION_FOR_LMCACHE_ASCEND=0.0.0+ci \
    python -m pip install -q --no-build-isolation -e "${PLUGIN_DIR}"
python "${REPO_ROOT}/lmcache/v1/transport/grpc/_proto_gen/_generate.py"
python -c "import lmcache, lmcache_ascend; print('lmcache:', lmcache.__version__, 'lmcache_ascend:', lmcache_ascend.__version__)"
