# SPDX-License-Identifier: Apache-2.0
"""Check HIXL dependency loading through the public factory in fresh processes."""

# Standard
from pathlib import Path
import os
import subprocess
import sys
import textwrap

# Third Party
import pytest

# First Party
from tests.import_utils import lmcache_subprocess_env


def _run_probe(tmp_path: Path, script: str, hixl_source: str, acl_source: str) -> None:
    (tmp_path / "hixl.py").write_text(hixl_source, encoding="utf-8")
    (tmp_path / "acl.py").write_text(acl_source, encoding="utf-8")
    (tmp_path / "lmcache_ascend.py").write_text(
        'raise AssertionError("HIXL must not require LMCache-Ascend")', encoding="utf-8"
    )
    env = lmcache_subprocess_env()
    env["PYTHONPATH"] = os.pathsep.join((str(tmp_path), env["PYTHONPATH"]))
    env["LMCACHE_TRACK_USAGE"] = "false"
    env["LMCACHE_HIXL_ENGINE_ID"] = "127.0.0.1:19100"
    for suffix in ("DEVICE_ID", "CONNECT_TIMEOUT_MS", "COMM_LISTEN_PORT"):
        env.pop("LMCACHE_HIXL_" + suffix, None)
    result = subprocess.run(
        [sys.executable, "-c", textwrap.dedent(script)],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_discovery_does_not_load_hixl_or_acl(tmp_path: Path) -> None:
    _run_probe(
        tmp_path,
        """
        import sys
        from lmcache.v1.distributed.transfer_channel import (
            initialize_transfer_channel_context,
        )
        assert callable(initialize_transfer_channel_context)
        assert "lmcache_ascend" not in sys.modules
        assert "hixl" not in sys.modules
        assert "acl" not in sys.modules
        from lmcache.v1.platform.devices.npu import acl_runtime
        assert callable(acl_runtime.prepare_acl_context)
        assert "lmcache_ascend" not in sys.modules
        assert "hixl" not in sys.modules
        assert "acl" not in sys.modules
        """,
        'raise AssertionError("Unselected HIXL dependency was imported")',
        'raise AssertionError("Unselected ACL dependency was imported")',
    )


@pytest.mark.parametrize("error_type", ["ModuleNotFoundError", "OSError"])
@pytest.mark.parametrize("dependency", ["hixl", "acl"])
def test_selected_hixl_reports_dependency_failure(
    tmp_path: Path,
    error_type: str,
    dependency: str,
) -> None:
    hixl_source = textwrap.dedent("""
        MEM_HOST = 1
        SUCCESS = 0
        NOT_CONNECTED = 103902
        OPTION_LOCAL_COMM_RES = "LocalCommRes"
        OPTION_BUFFER_POOL = "BufferPool"
        OPTION_AUTO_CONNECT = "AutoConnect"
        OPTION_GLOBAL_RESOURCE_CONFIG = "GlobalResourceConfig"
        class Hixl: pass
        class MemDesc: pass
    """)
    error_source = f'raise {error_type}("{dependency} dependency unavailable")'
    _run_probe(
        tmp_path,
        f"""
        from lmcache.v1.distributed.internal_api import L1MemoryDesc
        from lmcache.v1.distributed.transfer_channel import (
            get_transfer_channel_context,
            initialize_transfer_channel_context,
        )
        try:
            initialize_transfer_channel_context(
                "hixl", L1MemoryDesc(ptr=4096, size=4096, align_bytes=256),
                "127.0.0.1:19000", "127.0.0.1:19000",
            )
        except RuntimeError as error:
            assert "{dependency}" in str(error).lower()
            assert isinstance(error.__cause__, {error_type})
        else:
            raise AssertionError("Selected HIXL did not report dependency failure")
        try:
            get_transfer_channel_context()
        except RuntimeError:
            pass
        else:
            raise AssertionError("Failed setup left a global Context")
        """,
        error_source if dependency == "hixl" else hixl_source,
        error_source,
    )
