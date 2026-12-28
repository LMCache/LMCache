#!/usr/bin/env bash
# Ascend NPU unit tests (multiprocess and NPU platform).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=./setup-env.sh
source "${SCRIPT_DIR}/setup-env.sh"

echo "--- :ascend: Running Ascend NPU unit tests"
python -u -m pytest -q \
    tests/v1/multiprocess \
    tests/v1/platform/devices/npu \
    -m "not cuda" \
    -o log_cli=false \
    --junit-xml="${ASCEND_CI_JUNIT_DIR}/ascend-junit.xml" \
    --tb=short || fail "Ascend NPU unit tests failed"
