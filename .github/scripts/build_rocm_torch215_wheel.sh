#!/bin/bash
# Build the LMCache ROCm/HIP wheel against AMD's ROCm 10.2 / torch 2.15 build.
#
# Runs inside ubuntu:24.04. The toolchain is AMD's pip ROCm SDK: rocm[devel]
# adds hipcc, the LLVM tools and the headers to the runtime that torch already
# depends on. No GPU is required to compile.
#
# Env, besides what setup_rocm_torch_env.sh reads:
#   ROCM_SDK_DEVEL_SPEC  exact rocm[devel] requirement  (e.g. rocm[devel]==10.2.0)
#   PYTORCH_ROCM_ARCH    gfx target list
#   MANYLINUX_PLATFORM   output wheel policy
#   EXPECTED_*           ABI tuple checked by validate_rocm_torch_wheel.py
#   SETUPTOOLS_SCM_PRETEND_VERSION  wheel version
set -euxo pipefail

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
# shellcheck source=.github/scripts/rocm_wheel_common.sh
source "${SCRIPT_DIR}/rocm_wheel_common.sh"

: "${ROCM_SDK_DEVEL_SPEC:?}" "${PYTORCH_ROCM_ARCH:?}" "${MANYLINUX_PLATFORM:?}"
: "${SETUPTOOLS_SCM_PRETEND_VERSION:?}"
export PYTORCH_ROCM_ARCH SETUPTOOLS_SCM_PRETEND_VERSION
export MAX_JOBS="${MAX_JOBS:-$(nproc)}"

REPO_ROOT=$(cd -- "${SCRIPT_DIR}/../.." && pwd)

VENV=/opt/venv
"${SCRIPT_DIR}/setup_rocm_torch_env.sh" "${VENV}"
PY="${VENV}/bin/python"
# rocm-sdk, and the patchelf that auditwheel runs, are installed here.
export PATH="${VENV}/bin:${PATH}"

apt-get install -y -q --no-install-recommends build-essential curl git
"${PY}" -m pip install --no-cache-dir \
    --index-url "${ROCM_WHEEL_INDEX}" "${ROCM_SDK_DEVEL_SPEC}"
# The devel package ships as an archive; this unpacks it next to the runtime.
rocm-sdk init

sdk_devel=$(rocm-sdk path --root)
sdk_core="$(dirname -- "${sdk_devel}")/_rocm_sdk_core"
test -x "${sdk_devel}/bin/hipcc"
test -d "${sdk_core}/lib"

# The pip SDK is not under /opt/rocm, so hipcc is told where clang, the device
# libraries and the HIP headers are. Same layout the vLLM ROCm image exports.
export ROCM_PATH="${sdk_devel}"
export HIP_PATH="${sdk_devel}"
export HIP_CLANG_PATH="${sdk_devel}/lib/llvm/bin"
export HIP_DEVICE_LIB_PATH="${sdk_core}/lib/llvm/amdgcn/bitcode"
export PATH="${sdk_devel}/bin:${HIP_CLANG_PATH}:${PATH}"
export LD_LIBRARY_PATH="${sdk_devel}/lib:${sdk_devel}/lib/rocm_sysdeps/lib:${sdk_core}/lib:${sdk_core}/lib/rocm_sysdeps/lib"
export ROCM_LLVM_OBJDUMP="${HIP_CLANG_PATH}/llvm-objdump"

git config --global --add safe.directory "${REPO_ROOT}"

"${PY}" "${SCRIPT_DIR}/validate_rocm_torch_wheel.py" --runtime-only

"${PY}" -m pip install --no-cache-dir \
    -r "${REPO_ROOT}/requirements/build.txt" \
    pybind11
install_rocm_repair_tools "${PY}"
preflight_rocm_repair_tools "${PY}"

cd "${REPO_ROOT}"
rm -rf build dist_rocm_torch215 dist_rocm_torch215_raw csrc_hip
find csrc -name '*_hip.*' -delete 2>/dev/null || true
find csrc -name '*.hip' -delete 2>/dev/null || true

export BUILD_WITH_HIP=1
export CXX=hipcc
# By default hipcc also compiles .cpp files for the GPU targets. They hold no
# device code, and that pass rejects x86-only flags such as -fcf-protection,
# which the distribution's Python can add. The .hip kernel sources are still
# compiled for the GPU.
export HIP_COMPILE_CXX_AS_HIP=0
. tools/ensure_rust.sh
"${PY}" setup.py bdist_wheel --dist-dir=dist_rocm_torch215_raw

raw_wheels=(dist_rocm_torch215_raw/*.whl)
test "${#raw_wheels[@]}" -eq 1
repair_rocm_wheel \
    "${PY}" "${MANYLINUX_PLATFORM}" "${raw_wheels[0]}" dist_rocm_torch215

repaired_wheels=(dist_rocm_torch215/*.whl)
test "${#repaired_wheels[@]}" -eq 1
assert_rocm_offload_arches \
    "${PY}" "${repaired_wheels[0]}" "${PYTORCH_ROCM_ARCH}"

ls -la dist_rocm_torch215/
