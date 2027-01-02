# SPDX-License-Identifier: Apache-2.0
"""Regression: HTTP-layer passthroughs dropped by the engine refactor."""

# Standard
from unittest.mock import MagicMock, call

# Third Party
import pytest

# First Party
from lmcache.v1.common.token_hasher import TokenHasher
from lmcache.v1.multiprocess import server
from lmcache.v1.multiprocess.modules.lmcache_driven_transfer import (
    ContextEntry,
    LMCacheDrivenTransferModule,
)
from lmcache.v1.multiprocess.modules.management import ManagementModule
from lmcache.v1.multiprocess.server import MPCacheServer


def test_storage_manager_returns_context_storage_manager() -> None:
    sm = MagicMock(name="storage_manager")
    ctx = MagicMock()
    ctx.storage_manager = sm

    engine = MPCacheServer(ctx, modules=[])
    assert engine.storage_manager is sm


def test_cache_contexts_unwraps_entries_from_gpu_transfer_module() -> None:
    gpu0, gpu1 = MagicMock(name="gpu_ctx_0"), MagicMock(name="gpu_ctx_1")
    gpu_transfer = MagicMock(spec=LMCacheDrivenTransferModule)
    token_hasher = TokenHasher(256)
    gpu_transfer.context_entries_snapshot.return_value = {
        0: ContextEntry(
            cache_context=gpu0, model_name="m", world_size=1, token_hasher=token_hasher
        ),
        7: ContextEntry(
            cache_context=gpu1, model_name="m", world_size=1, token_hasher=token_hasher
        ),
    }

    engine = MPCacheServer(MagicMock(), modules=[MagicMock(), gpu_transfer])
    # Values must be unwrapped GPUCacheContexts.
    assert engine.cache_contexts == {0: gpu0, 7: gpu1}


def test_discovery_metadata_merges_what_the_modules_publish() -> None:
    """Modules without discovery metadata contribute nothing."""

    class Publisher:
        def discovery_metadata(self) -> dict[str, str]:
            return {"slab": "{}"}

    modules = [MagicMock(spec=[]), Publisher()]
    engine = MPCacheServer(MagicMock(), modules=modules)  # type: ignore[arg-type]
    assert engine.discovery_metadata == {"slab": "{}"}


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


def test_close_reverses_module_order_then_releases_context_then_channel(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The transfer channel is deleted last: cache contexts and peer adapters
    hold registrations on it until the modules and the context closed."""
    calls = MagicMock()
    dependency, dependent, context = MagicMock(), MagicMock(), MagicMock()
    calls.attach_mock(dependency.close, "dependency")
    calls.attach_mock(dependent.close, "dependent")
    calls.attach_mock(context.close, "context")
    monkeypatch.setattr(server, "delete_transfer_channel_context", calls.channel)

    MPCacheServer(context, [dependency, dependent]).close()

    assert calls.mock_calls == [
        call.dependent(),
        call.dependency(),
        call.context(),
        call.channel(),
    ]
