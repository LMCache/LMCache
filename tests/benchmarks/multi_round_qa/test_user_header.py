# SPDX-License-Identifier: Apache-2.0
"""Check the opt-in user ID header at the benchmark's request boundary."""

# Standard
from types import SimpleNamespace
from unittest.mock import Mock
import runpy
import sys

# Third Party
import pytest

# First Party
from benchmarks.multi_round_qa import utils
from tests.import_utils import repo_path


@pytest.mark.parametrize("enabled", [False, True])
def test_user_header(enabled: bool, monkeypatch: pytest.MonkeyPatch) -> None:
    """Only opted-in sessions send their user ID to the server."""
    script = repo_path("benchmarks", "multi_round_qa", "multi-round-qa.py")
    with monkeypatch.context() as imports:
        # The standalone script imports its sibling utils.py by name.
        imports.setitem(sys.modules, "utils", utils)
        # Only the summary annotations need pandas when loading the script.
        imports.setitem(sys.modules, "pandas", SimpleNamespace(DataFrame=object))
        bench = runpy.run_path(str(script))
    config = bench["UserConfig"](
        user_id=41,
        system_prompt_len=8,
        user_info_len=8,
        answer_len=1,
        gap_between_requests=4.0,
        num_rounds=2,
        enable_user_id=enabled,
    )
    executor = Mock()
    bench["UserSession"](config).step(1.0, executor)
    headers = executor.launch_request.call_args.kwargs.get("extra_headers") or {}
    if enabled:
        assert headers["x-user-id"] == "41"
    else:
        assert "x-user-id" not in headers
