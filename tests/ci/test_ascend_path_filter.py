# SPDX-License-Identifier: Apache-2.0
"""CPU-only tests for the Ascend Buildkite path filter and helper scripts.

Run without loading the torch-dependent tests/conftest.py:
    python -m pytest -q --confcutdir=tests/ci tests/ci/test_ascend_path_filter.py
"""

# Future
from __future__ import annotations

# Standard
from pathlib import Path
from types import ModuleType, SimpleNamespace
import importlib.util
import os
import subprocess
import sys

# Third Party
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
ASCEND_DIR = REPO_ROOT / ".buildkite/k3_tests/ascend"
HELPERS = REPO_ROOT / ".buildkite/k3_tests/common_scripts/helpers.sh"
PATH_FILTER = REPO_ROOT / ".buildkite/k3_tests/common_scripts/path-filter.sh"
ASCEND_PIPELINE = ".buildkite/k3_tests/ascend/pipeline.yml"


def _clean_env(**overrides: str) -> dict[str, str]:
    """Strip inherited Buildkite/weekly-build flags so host env cannot skew tests."""
    env = {
        k: v
        for k, v in os.environ.items()
        if not k.startswith(("BUILDKITE_", "CI_WEEKLY_"))
    }
    env.update(overrides)
    return env


def _run_should_skip(
    changed_files: list[str],
    *,
    pr: str = "false",
    branch: str = "dev",
    labels: str = "",
    trusted_root: Path | None = None,
    checkout_root: Path | None = None,
) -> subprocess.CompletedProcess[str]:
    files_payload = "\n".join(changed_files)
    script = f"""
set -uo pipefail
source {str(HELPERS)!r}
source {str(PATH_FILTER)!r}
_path_filter_get_changed_files() {{
    printf '%s\\n' {files_payload!r}
}}
should_skip_ci {ASCEND_PIPELINE!r}
"""
    env = _clean_env(
        BUILDKITE_PULL_REQUEST=pr,
        BUILDKITE_BRANCH=branch,
        BUILDKITE_PULL_REQUEST_LABELS=labels,
        BUILDKITE_SOURCE="webhook",
        BUILDKITE_BUILD_CHECKOUT_PATH=str(checkout_root or REPO_ROOT),
    )
    if trusted_root is not None:
        env["LMCACHE_CI_TRUSTED_ROOT"] = str(trusted_root)
    else:
        env.pop("LMCACHE_CI_TRUSTED_ROOT", None)
    return subprocess.run(
        ["bash", "-c", script],
        capture_output=True,
        text=True,
        env=env,
        timeout=10,
        check=False,
    )


def _load_ascend_module(
    script_name: str, monkeypatch: pytest.MonkeyPatch | None = None
) -> ModuleType:
    """Load a standalone script from .buildkite/k3_tests/ascend/."""
    spec = importlib.util.spec_from_file_location(
        f"_ascend_ci_{script_name.removesuffix('.py')}",
        ASCEND_DIR / script_name,
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    if monkeypatch is not None:
        monkeypatch.setitem(sys.modules, spec.name, module)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize(
    ("changed_file", "expect_skip"),
    [
        ("README.md", True),
        ("docs/source/index.rst", True),
        ("examples/offline_inference.py", True),
        (".buildkite/k3_tests/amd/pipeline.yml", True),
        ("lmcache/v1/platform/devices/rocm/ops.py", True),
        ("tests/v1/platform/devices/xpu/test_xpu_tensor_from_ptr.py", True),
        ("tests/v1/test_torch_ops.py", True),
        ("tests/v1/distributed/l2_adapters/p2p/test_p2p_l2_adapter.py", True),
        (".buildkite/k3_tests/ascend/run-unit-tests.sh", False),
        (".buildkite/k3_tests/common_scripts/path-filter.sh", False),
        ("lmcache/v1/distributed/storage_controller.py", False),
        ("lmcache/v1/multiprocess/server.py", False),
        ("lmcache/v1/platform/base/device_ops.py", False),
        ("lmcache/v1/platform/devices/npu/pin_memory.py", False),
        ("requirements/common.txt", False),
        ("csrc/ascend/pybind.cpp", False),
        ("csrc/ascend/kernels/CMakeLists.txt", False),
        ("setup_extensions/build_profiles/ascend.py", False),
        ("tests/test_build_profiles_ascend.py", False),
        ("tests/v1/platform/devices/npu/test_npu_pin_memory.py", False),
        ("tests/v1/multiprocess/test_cache_server.py", False),
        ("tests/v1/multiprocess/modules/test_p2p_controller.py", False),
    ],
)
def test_ascend_path_filter_classification(
    changed_file: str, expect_skip: bool
) -> None:
    res = _run_should_skip([changed_file], pr="42", branch="feat", labels="npu")
    assert (res.returncode == 0) is expect_skip, res.stderr


def test_trusted_root_ignores_poisoned_checkout_filter(tmp_path: Path) -> None:
    """LMCACHE_CI_TRUSTED_ROOT never sources filter.sh from the PR checkout."""
    poisoned = tmp_path / "checkout/.buildkite/k3_tests/ascend"
    poisoned.mkdir(parents=True)
    (poisoned / "filter.sh").write_text("exit 99\n", encoding="utf-8")

    # Trusted root has ascend/filter.sh -> loads trusted filter, ignores checkout.
    res = _run_should_skip(
        ["lmcache/v1/multiprocess/server.py"],
        pr="42",
        branch="feat",
        labels="npu",
        trusted_root=REPO_ROOT,
        checkout_root=tmp_path / "checkout",
    )
    assert res.returncode == 1, res.stderr

    # Trusted root lacks ascend/filter.sh -> refuses fallback to checkout filter.
    empty_trusted = tmp_path / "trusted"
    empty_trusted.mkdir()
    res_missing = _run_should_skip(
        ["lmcache/v1/multiprocess/server.py"],
        pr="42",
        branch="feat",
        labels="npu",
        trusted_root=empty_trusted,
        checkout_root=tmp_path / "checkout",
    )
    assert res_missing.returncode == 1, res_missing.stderr
    assert "not loading the job checkout" in res_missing.stderr


def test_trusted_bootstrap_refuses_execution_from_job_checkout() -> None:
    script = ASCEND_DIR / "trusted-bootstrap.sh"
    res = subprocess.run(
        ["bash", str(script)],
        capture_output=True,
        text=True,
        env=_clean_env(BUILDKITE_BUILD_CHECKOUT_PATH=str(REPO_ROOT)),
        timeout=10,
        check=False,
    )
    assert res.returncode != 0
    assert "refusing" in res.stderr


@pytest.mark.parametrize(
    ("pr", "labels", "upload"),
    [
        ("42", "", False),
        ("42", "full", False),
        ("42", "full,force-ci", False),
        ("42", "npu-ci", False),
        ("42", "npu", True),
        ("42", "full,npu", True),
        ("false", "", True),
    ],
)
def test_ascend_bootstrap_requires_npu_label_for_prs(
    tmp_path: Path, pr: str, labels: str, upload: bool
) -> None:
    """Only PRs explicitly labeled npu may upload the Ascend test jobs."""
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    agent = tmp_path / "buildkite-agent"
    agent.write_text('#!/bin/sh\necho "$@"\n')
    agent.chmod(0o755)
    res = subprocess.run(
        ["bash", str(ASCEND_DIR / "trusted-bootstrap.sh")],
        env=_clean_env(
            PATH=f"{tmp_path}{os.pathsep}{os.environ['PATH']}",
            BUILDKITE_BUILD_CHECKOUT_PATH=str(tmp_path),
            BUILDKITE_PULL_REQUEST=pr,
            BUILDKITE_PULL_REQUEST_LABELS=labels,
            LMCACHE_PR_BASE_MERGE="never",
        ),
        capture_output=True,
        text=True,
        timeout=10,
        check=False,
    )
    assert res.returncode == 0, res.stderr
    assert ("pipeline upload " in res.stdout) is upload, res.stdout


def test_pick_free_npus_selects_free_and_rejects_busy(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """pick_free_npus.py picks two <10%-used NPUs and validates explicit IDs."""
    mem = {
        0: (40, 100),  # 60% used -> busy
        1: (95, 100),  # 5% used -> free
        2: (92, 100),  # 8% used -> free
    }
    fake_npu = SimpleNamespace(
        device_count=lambda: 3,
        mem_get_info=lambda idx: mem[idx],
    )
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(npu=fake_npu))
    monkeypatch.setenv("ASCEND_RT_VISIBLE_DEVICES", "0")
    mod = _load_ascend_module("pick_free_npus.py", monkeypatch)
    assert "ASCEND_RT_VISIBLE_DEVICES" not in os.environ

    monkeypatch.setattr(sys, "argv", ["pick_free_npus.py", ""])
    mod.main()
    assert capsys.readouterr().out.strip() == "1,2"

    monkeypatch.setattr(sys, "argv", ["pick_free_npus.py", "0,1,2"])
    mod.main()
    assert capsys.readouterr().out.strip() == "1,2"

    for bad_arg in ("0,1", "1,1", "1,5", "1"):
        monkeypatch.setattr(sys, "argv", ["pick_free_npus.py", bad_arg])
        with pytest.raises(SystemExit):
            mod.main()


def test_redact_addresses_keeps_cpp_and_pytest_ids() -> None:
    """The :: rule redacts IPv6 without eating C++ namespaces or pytest node ids."""
    text = (ASCEND_DIR / "setup-env.sh").read_text()
    start = text.index("redact_addresses() {")
    fn = text[start : text.index("\nfail() {", start)]
    sample = "std::vector test.py::test_bar ::1 2001:db8::1\n"
    res = subprocess.run(
        ["bash", "-c", fn + '\nprintf "%s" "$1" | redact_addresses\n', "bash", sample],
        capture_output=True,
        text=True,
        timeout=10,
        check=False,
    )
    assert res.returncode == 0, res.stderr
    assert res.stdout == "std::vector test.py::test_bar [redacted-ip] [redacted-ip]\n"


def test_check_store_load_verifies_write_read_and_matching_text(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """check_store_load.py requires L1 write + read increments and identical text."""
    mod = _load_ascend_module("check_store_load.py", monkeypatch)
    metrics_snapshots = iter(
        [
            "lmcache_mp_l1_write_chunks_total 0\nlmcache_mp_l1_read_chunks_total 0\n",
            'lmcache_mp_l1_write_chunks_total{tier="l1"} 2\n',
            "lmcache_mp_l1_read_chunks_total 0\n",
            "lmcache_mp_l1_read_chunks_total 2\n",
        ]
    )
    replies = iter(["hello-out", "chunk-out", "chunk-out"])
    monkeypatch.setattr(mod, "_get", lambda _url: next(metrics_snapshots))
    monkeypatch.setattr(mod, "_complete", lambda _port, _model, _text: next(replies))
    monkeypatch.setattr(sys, "argv", ["check_store_load.py", "Qwen/Qwen2.5-0.5B"])
    mod.main()

    # Mismatched completion after LMCache hit must fail.
    metrics_snapshots = iter(
        [
            "lmcache_mp_l1_write_chunks_total 0\n",
            "lmcache_mp_l1_write_chunks_total 1\n",
            "lmcache_mp_l1_read_chunks_total 0\n",
            "lmcache_mp_l1_read_chunks_total 1\n",
        ]
    )
    replies = iter(["hello-out", "first-out", "different-out"])
    with pytest.raises(SystemExit, match="changed"):
        mod.main()
