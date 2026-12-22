# SPDX-License-Identifier: Apache-2.0
"""Exercise the operator command without importing the serving stack."""

# Standard
from pathlib import Path
import hashlib
import json
import subprocess
import sys

# Third Party
import pytest

# First Party
from tests.import_utils import lmcache_path
from tests.integration.vllm.experimental.pia_fixture import pia_example

_READER = lmcache_path("integration", "vllm", "experimental", "prefix_integrity.py")


def _run(report: Path, *options: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-I", "-S", str(_READER), str(report), *options],
        capture_output=True,
        text=True,
        timeout=10,
    )


@pytest.mark.parametrize("pinned", [False, True])
def test_pia_preflight_no_site_packages(tmp_path: Path, pinned: bool) -> None:
    path = tmp_path / "report"
    path.write_text(json.dumps(pia_example()))
    pin = hashlib.sha256(path.read_bytes()).hexdigest()
    flags = ["--restore-sha256", pin] if pinned else []
    run = _run(path, "--model", "test-model", "--cpu", "--port", "5556", *flags)
    assert run.returncode == 0
    config = json.loads(run.stdout)
    assert config["kv_connector"] == "LMCacheMPConnector"
    assert config["kv_role"] == "kv_both"
    extra = config["kv_connector_extra_config"]
    assert extra["lmcache.mp.pia_manifest"] == str(path)
    assert extra["lmcache.mp.port"] == 5556
    assert extra["lmcache.mp.use_vmm_api"] is False
    assert extra["lmcache.mp.lazy_offload"] is False
    if pinned:
        assert extra["lmcache.mp.pia_restore_sha256"] == pin
    else:
        assert "lmcache.mp.pia_restore_sha256" not in extra
    assert pin in run.stderr
    assert f"read_only={int(pinned)}" in run.stderr


def test_pia_preflight_refuses_bad_launch(tmp_path: Path) -> None:
    path = tmp_path / "report"
    path.write_text(json.dumps(pia_example()))
    for options in (
        ["--model", "other"],
        ["--model", "test-model", "--restore-sha256", "0" * 64],
        ["--model", "test-model", "--port", "65536"],
    ):
        run = _run(path, *options)
        assert run.returncode == 2
        assert not run.stdout
    path.unlink()
    run = _run(path, "--model", "test-model")
    assert run.returncode == 2
    assert not run.stdout


def test_hybrid_preflight(tmp_path: Path) -> None:
    """A dense read pin cannot authorize incomplete hybrid reuse."""
    path = tmp_path / "report"
    report = pia_example()
    report.update(
        schema="lmcache.pia.v2",
        continuation={
            "action": "recompute",
            "components": ["global_kv", "local_kv", "positions"],
            "observations": [
                {
                    "sha256": "1" * 64,
                    "replay": "drift",
                    "checkpoint": "mismatch",
                    "serving": "untested",
                }
            ],
        },
    )
    path.write_text(json.dumps(report))
    pin = hashlib.sha256(path.read_bytes()).hexdigest()
    run = _run(path, "--model", "test-model", "--restore-sha256", pin)
    assert run.returncode == 0, run.stderr
    assert "read_only=0" in run.stderr and "continuation=recompute" in run.stderr
    assert "replay_drift=1/1" in run.stderr and "checkpoint_mismatch=1/1" in run.stderr
    assert json.loads(run.stdout)["kv_load_failure_policy"] == "recompute"
