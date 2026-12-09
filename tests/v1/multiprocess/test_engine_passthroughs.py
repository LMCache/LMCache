# SPDX-License-Identifier: Apache-2.0
"""Regression: HTTP-layer passthroughs dropped by the engine refactor."""

# Standard
from datetime import datetime, timedelta
from unittest.mock import MagicMock, call, mock_open

# Third Party
import pytest

# First Party
from lmcache.v1.multiprocess.modules.lmcache_driven_transfer import (
    ContextEntry,
    LMCacheDrivenTransferModule,
)
from lmcache.v1.multiprocess.modules.management import ManagementModule
from lmcache.v1.multiprocess.server import MPCacheServer


def test_report_status_samples_node_memory_on_each_request(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    server = MPCacheServer(MagicMock(), modules=[])
    for available_kib in (3, 0):
        reader = mock_open(
            read_data=f"Cached: 999 kB\nMemAvailable: {available_kib} kB\n"
        )
        monkeypatch.setattr("builtins.open", reader)
        sample = server.report_status()["daemon_mem_available"]
        reader.assert_called_once_with("/proc/meminfo", encoding="ascii")
        assert sample["bytes"] == available_kib * 1024
        assert sample["source"] == "/proc/meminfo MemAvailable"
        assert datetime.fromisoformat(sample["sampled_at"]).utcoffset() == timedelta(0)


@pytest.mark.parametrize(
    "contents", [None, "Cached: 10 kB", "MemAvailable: oops kB", "MemAvailable: 3 MB"]
)
def test_report_status_omits_unavailable_node_memory(
    monkeypatch: pytest.MonkeyPatch, contents: str | None
) -> None:
    reader = mock_open(read_data=contents or "")
    if contents is None:
        reader.side_effect = FileNotFoundError
    monkeypatch.setattr("builtins.open", reader)
    server = MPCacheServer(MagicMock(), modules=[])
    assert "daemon_mem_available" not in server.report_status()


def test_storage_manager_returns_context_storage_manager() -> None:
    sm = MagicMock(name="storage_manager")
    ctx = MagicMock()
    ctx.storage_manager = sm

    engine = MPCacheServer(ctx, modules=[])
    assert engine.storage_manager is sm


def test_cache_contexts_unwraps_entries_from_gpu_transfer_module() -> None:
    gpu0, gpu1 = MagicMock(name="gpu_ctx_0"), MagicMock(name="gpu_ctx_1")
    gpu_transfer = MagicMock(spec=LMCacheDrivenTransferModule)
    gpu_transfer.context_entries_snapshot.return_value = {
        0: ContextEntry(
            cache_context=gpu0, model_name="m", world_size=1, chunk_size=256
        ),
        7: ContextEntry(
            cache_context=gpu1, model_name="m", world_size=1, chunk_size=256
        ),
    }

    engine = MPCacheServer(MagicMock(), modules=[MagicMock(), gpu_transfer])
    # Values must be unwrapped GPUCacheContexts.
    assert engine.cache_contexts == {0: gpu0, 7: gpu1}


def test_cache_contexts_returns_none_in_engine_driven_mode() -> None:
    engine = MPCacheServer(MagicMock(), modules=[MagicMock()])
    assert engine.cache_contexts is None


def test_clear_delegates_to_management_module() -> None:
    mgmt = MagicMock(spec=ManagementModule)
    engine = MPCacheServer(MagicMock(), modules=[MagicMock(), mgmt])
    engine.clear()
    mgmt.clear.assert_called_once_with(force=False)


def test_force_clear_delegates_to_management_module() -> None:
    mgmt = MagicMock(spec=ManagementModule)
    engine = MPCacheServer(MagicMock(), modules=[MagicMock(), mgmt])
    engine.clear(force=True)
    mgmt.clear.assert_called_once_with(force=True)


def test_clear_raises_without_management_module() -> None:
    engine = MPCacheServer(MagicMock(), modules=[])
    with pytest.raises(RuntimeError, match="no ManagementModule"):
        engine.clear()


def test_close_reverses_module_order_before_releasing_context() -> None:
    calls = MagicMock()
    dependency, dependent, context = MagicMock(), MagicMock(), MagicMock()
    calls.attach_mock(dependency.close, "dependency")
    calls.attach_mock(dependent.close, "dependent")
    calls.attach_mock(context.close, "context")

    MPCacheServer(context, [dependency, dependent]).close()

    assert calls.mock_calls == [call.dependent(), call.dependency(), call.context()]
