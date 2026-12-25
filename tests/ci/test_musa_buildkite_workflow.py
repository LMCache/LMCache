# SPDX-License-Identifier: Apache-2.0
"""Contract tests for the MUSA multiprocess Buildkite workflow."""

# Standard
from pathlib import Path

# Third Party
import yaml

_ROOT = Path(__file__).resolve().parents[2]
_PIPELINE = _ROOT / ".buildkite/k3_tests/musa/multiprocess/pipeline.yml"
_RUNNER = _ROOT / ".buildkite/k3_tests/musa/multiprocess/run.sh"
_WRAPPER = _ROOT / ".buildkite/k3_tests/musa/run-in-container.sh"
_VLLM_IMAGE = (
    "registry.mthreads.com/mcctest/"
    "vllm-openai:v0.32.0-amd64-ph1-musa5.2.0-daily-20261219"
)


def test_musa_pipeline_has_one_engine_matrix_step() -> None:
    pipeline = yaml.safe_load(_PIPELINE.read_text())
    steps = pipeline["steps"]
    assert len(steps) == 1
    step = steps[0]
    assert step["label"] == "MUSA {{matrix.inference_engine}} E2E"
    assert step["matrix"]["setup"]["inference_engine"] == ["vllm", "sglang"]
    assert "bash .buildkite/k3_tests/musa/run-in-container.sh" in step["command"]
    assert '"{{matrix.inference_engine}}-e2e"' in step["command"]


def test_musa_pipeline_preserves_shared_lm_eval_contract() -> None:
    pipeline_text = _PIPELINE.read_text()
    assert "multiprocess" in pipeline_text
    assert "INFERENCE_ENGINE" in pipeline_text
    assert "VERIFY_LMCACHE_RETRIEVAL" in pipeline_text
    assert "MUSA_CI_ARTIFACT_DIR" in pipeline_text


def test_musa_runner_delegates_to_shared_multiprocess_workload() -> None:
    runner = _RUNNER.read_text()
    assert "bootstrap_musa_ci" in runner
    assert "'musa-aiter==0.5.0'" in runner
    assert "multiprocess/scripts/run-single-test.sh" in runner
    assert runner.index("'musa-aiter==0.5.0'") < runner.index(
        "multiprocess/scripts/run-single-test.sh"
    )


def test_musa_wrapper_uses_requested_vllm_image() -> None:
    wrapper = _WRAPPER.read_text()
    assert _VLLM_IMAGE in wrapper


def test_musa_wrapper_mounts_host_models() -> None:
    wrapper = _WRAPPER.read_text()
    assert 'MUSA_CI_MODEL_DIR="${MUSA_CI_MODEL_DIR:-/data/models}"' in wrapper
    assert '-v "${MUSA_CI_MODEL_DIR}:/models:ro"' in wrapper


def test_musa_wrapper_contains_no_merge_markers() -> None:
    wrapper = _WRAPPER.read_text()
    assert "<<<<<<<" not in wrapper
    assert "=======" not in wrapper
    assert ">>>>>>>" not in wrapper
