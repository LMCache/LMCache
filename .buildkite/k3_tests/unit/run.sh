#!/usr/bin/env bash
# Unit test entrypoint for K8s pods.
# Installs pinned vLLM nightly + LMCache + test deps, then runs pytest with coverage.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../../.." && pwd)"

cd "${REPO_ROOT}"

# ── Environment setup ────────────────────────────────────────
source .buildkite/k3_harness/setup-env.sh
# setup-env.sh already installed proto.txt and generated gRPC bindings; exclude
# proto.txt's grpcio==1.78.0 pin when resolving runtime + test deps together.
uv pip install -r requirements/common.txt \
    -r <(grep -v '^-r proto\.txt' requirements/test.txt) \
    --upgrade-package grpcio
probe_vllm_cli
uv pip check

# ── Run unit tests with coverage ─────────────────────────────
# PR builds stop at the first failure for fast feedback. The weekly full build
# runs every test so one regression cannot hide the others, and keeps a JUnit
# report of each failure and skip.
pytest_mode_args=(--maxfail=1)
if [[ "${CI_WEEKLY_FULL:-0}" == "1" ]]; then
    pytest_mode_args=(-rfEs --junitxml=junit-unit.xml)
fi
RUN_DEVDAX_L1_INTEGRATION=1 RUN_DAX_L2_INTEGRATION=1 \
LMCACHE_TEST_DEVDAX_L1_PATHS="" LMCACHE_TRACK_USAGE="false" \
pytest "${pytest_mode_args[@]}" --cov=lmcache \
    --cov-report term --cov-report=html:coverage-test \
    --cov-report=xml:coverage-test.xml --html=durations/test.html \
    --ignore=tests/skipped

cat << EOF | buildkite-agent annotate --style "info"
  Read the <a href="artifact://coverage-test/index.html">uploaded coverage report</a>
EOF
