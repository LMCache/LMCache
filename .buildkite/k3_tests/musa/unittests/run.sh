#!/usr/bin/env bash
# MUSA unit-test entrypoint.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
# shellcheck disable=SC1091
source "${SCRIPT_DIR}/../common.sh"

bootstrap_musa_ci

selection=$("${PYTHON_BIN}" "${SCRIPT_DIR}/select-tests.py")
mapfile -t TEST_SELECTION <<< "$selection"
PYTEST_ARGS=(-q --maxfail=1 -rs)
if [[ -n "${TEST_SELECTOR:-}" ]]; then
    PYTEST_ARGS+=(-k "${TEST_SELECTOR}")
fi

log "Running MUSA unit tests"
UNIT_REPORT_ARGS=(
    --cov=lmcache
    --cov-report=term
    "--cov-report=xml:${ARTIFACT_DIR}/coverage.xml"
    "--cov-report=html:${ARTIFACT_DIR}/coverage-html"
    "--junitxml=${ARTIFACT_DIR}/junit.xml"
    "--html=${ARTIFACT_DIR}/pytest.html"
    --self-contained-html
)
# Keep known MUSA image failures scoped to individual cases until verified.
"${PYTHON_BIN}" "${SCRIPT_DIR}/pytest_runner.py" "${PYTEST_ARGS[@]}" \
    "${UNIT_REPORT_ARGS[@]}" \
    --deselect=tests/v1/distributed/serde/test_turboquant.py::test_turboquant_direct_roundtrip_cuda \
    --deselect=tests/v1/platform/devices/musa/test_musa_ipc_wrapper_integration.py::test_musa_ipc_wrapper_two_process_round_trip \
    --deselect=tests/v1/gpu_connector/test_blocks_first_cs_kv_format.py::test_mp_gather_scatter_roundtrip \
    --deselect=tests/v1/mp_coordinator/test_key_directory.py::test_token_ids_outside_uint32_leave_the_binding_unfilled \
    "--deselect=tests/v1/multiprocess/test_engine_driven_transfer.py::test_compute_kv_layout_and_gather_scatter_roundtrip[fused_hnd]" \
    "--deselect=tests/v1/multiprocess/test_engine_driven_transfer.py::test_compute_kv_layout_and_gather_scatter_roundtrip[fused_nhd]" \
    --deselect=tests/v1/multiprocess/test_engine_driven_transfer.py::test_gather_scatter_roundtrip_hnd_layout \
    "--deselect=tests/v1/multiprocess/test_engine_driven_transfer.py::test_scatter_rounds_down_partial_block_skip_first_n_tokens[hnd]" \
    "${TEST_SELECTION[@]}" \
    2>&1 | tee "${ARTIFACT_DIR}/pytest.log"
log "MUSA unit tests finished successfully"
