#!/bin/bash
# Create a virtual environment holding AMD's ROCm torch, in ubuntu:24.04.
#
# AMD publishes torch for ROCm 10.x on its own wheel index, next to ROCm itself
# as pip packages. torch depends on rocm[libraries], so installing it brings the
# HIP runtime with it: the environment holds what a user gets from
# `pip install torch --index-url <AMD index>`. The upstream vLLM ROCm image is
# built from the same packages.
#
# Usage: setup_rocm_torch_env.sh VENV_DIR
#
# Env:
#   PYTHON_VERSION    CPython minor to install   (e.g. 3.12)
#   ROCM_WHEEL_INDEX  AMD wheel index
#   TORCH_ROCM_SPEC   exact torch requirement    (e.g. torch==2.15.0+rocm10.2.0)
set -euxo pipefail

venv_dir="${1:?usage: setup_rocm_torch_env.sh VENV_DIR}"
: "${PYTHON_VERSION:?}" "${ROCM_WHEEL_INDEX:?}" "${TORCH_ROCM_SPEC:?}"

export DEBIAN_FRONTEND=noninteractive
apt-get update -q
apt-get install -y -q --no-install-recommends \
    software-properties-common ca-certificates
# Ubuntu 24.04 ships CPython 3.12 itself; deadsnakes provides the other minors.
add-apt-repository -y ppa:deadsnakes/ppa
apt-get update -q
apt-get install -y -q --no-install-recommends \
    "python${PYTHON_VERSION}" "python${PYTHON_VERSION}-dev" \
    "python${PYTHON_VERSION}-venv"
# The system libraries AMD's ROCm wheels load: the runtime half of TheRock's
# dockerfiles/install_rocm_deps.sh. libgomp1 comes with build-essential there,
# and torch cannot be imported without it.
apt-get install -y -q --no-install-recommends \
    libgomp1 libelf1t64 libnuma1 libunwind8 libncurses6 libdw1t64 libssl3t64 kmod

# The distribution marks its interpreters as externally managed, so pip refuses
# to install into them.
"python${PYTHON_VERSION}" -m venv "${venv_dir}"
"${venv_dir}/bin/python" -m pip install --no-cache-dir \
    --index-url "${ROCM_WHEEL_INDEX}" "${TORCH_ROCM_SPEC}"
