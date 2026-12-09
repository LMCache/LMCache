# SPDX-License-Identifier: Apache-2.0
"""MUSA engine-driven data contexts keep the shared transfer path device-agnostic."""

# Standard
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any
from unittest.mock import MagicMock

# Third Party
import pytest
import torch

# First Party
from lmcache.v1.transport.grpc._proto_gen.cache_server.client import (
    engine_driven_service_pb2 as engine_driven_pb,
)
from tests.v1.multiprocess.test_engine_driven_transfer import (
    _default_key,
    _make_hnd_kv_caches,
    _make_kv_caches,
)
import lmcache.lmcache_native as lmcache_native


@pytest.mark.musa
def test_musa_data_context_keeps_layout_validation_device_agnostic(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """MUSA MP data path must not put device layout gates in transfer context."""
    # First Party
    from lmcache.v1.client import worker_transfer
    from lmcache.v1.client.worker_transfer import EngineDrivenTransferContext

    def _fake_compute_kv_layout(
        *_args: Any, **_kwargs: Any
    ) -> tuple[int, int, int, str, Any, int]:
        return (
            4,
            2,
            16,
            "float32",
            lmcache_native.EngineKVFormat.NL_X_TWO_NB_NH_BS_HS,
            2,
        )

    monkeypatch.setattr(worker_transfer, "compute_kv_layout", _fake_compute_kv_layout)
    monkeypatch.setattr(
        worker_transfer,
        "create_engine_driven_context",
        lambda *_args, **_kwargs: MagicMock(),
    )
    future = MagicMock()
    future.result.return_value = (
        engine_driven_pb.RegisterKvCacheEngineDrivenContextResponse()
    )
    req_client = MagicMock()
    req_client.register_kv_cache_engine_driven_context.return_value = future
    ctx = EngineDrivenTransferContext(1, req_client)

    ctx.register(
        kv_caches=_make_hnd_kv_caches(),
        model_name="m",
        world_size=1,
        blocks_in_chunk=2,
        mq_timeout=1.0,
    )


@pytest.mark.musa
def test_musa_data_context_store_uses_device_agnostic_gather(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Stage3 store keeps MUSA native details behind block-transfer entry."""
    # First Party
    from lmcache.v1.client import worker_transfer
    from lmcache.v1.client.worker_transfer import EngineDrivenTransferContext

    class _FakeEngineDrivenContext:
        def prepare_store(self, *_args: Any, **_kwargs: Any) -> None:
            return None

        def commit_store(self, *_args: Any, **_kwargs: Any) -> bool:
            return True

        @contextmanager
        def transfer_guard(self) -> Iterator[None]:
            yield

        def close(self) -> None:
            return None

    captured_kwargs: dict[str, Any] = {}
    future = MagicMock()
    future.result.return_value = (
        engine_driven_pb.RegisterKvCacheEngineDrivenContextResponse()
    )
    monkeypatch.setattr(
        worker_transfer,
        "compute_kv_layout",
        lambda *_args, **_kwargs: (
            4,
            2,
            16,
            "float32",
            lmcache_native.EngineKVFormat.NL_X_TWO_NB_BS_NH_HS,
            2,
        ),
    )
    monkeypatch.setattr(
        worker_transfer,
        "create_engine_driven_context",
        lambda *_args, **_kwargs: _FakeEngineDrivenContext(),
    )

    def _fake_gather(*_args: Any, **kwargs: Any) -> list[torch.Tensor]:
        captured_kwargs.update(kwargs)
        return [torch.zeros(2, 2, 8, 16)]

    monkeypatch.setattr(worker_transfer, "gather_paged_kv_to_cpu", _fake_gather)
    req_client = MagicMock()
    req_client.register_kv_cache_engine_driven_context.return_value = future
    ctx = EngineDrivenTransferContext(1, req_client)
    ctx.register(
        kv_caches=_make_kv_caches(),
        model_name="m",
        world_size=1,
        blocks_in_chunk=2,
        mq_timeout=1.0,
    )

    result = ctx.submit_store(
        "req",
        _default_key(),
        _make_kv_caches(),
        [[0, 1]],
        MagicMock(),
        2,
    ).result()

    assert result is True
    assert "prefer_musa_native" not in captured_kwargs


@pytest.mark.musa
def test_musa_data_context_retrieve_uses_device_agnostic_scatter(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Stage3 retrieve keeps MUSA native details behind block-transfer entry."""
    # First Party
    from lmcache.v1.client import worker_transfer
    from lmcache.v1.client.worker_transfer import EngineDrivenTransferContext

    class _FakeEngineDrivenContext:
        def prepare_retrieve(
            self, _key: Any, _instance_id: int, expected_count: int
        ) -> list[torch.Tensor]:
            captured_kwargs["expected_count"] = expected_count
            return [torch.zeros(2, 2, 8, 16)]

        def commit_retrieve(self, *_args: Any, **_kwargs: Any) -> bool:
            return True

        @contextmanager
        def transfer_guard(self) -> Iterator[None]:
            yield

        def close(self) -> None:
            return None

    captured_kwargs: dict[str, Any] = {}
    future = MagicMock()
    future.result.return_value = (
        engine_driven_pb.RegisterKvCacheEngineDrivenContextResponse()
    )
    monkeypatch.setattr(
        worker_transfer,
        "compute_kv_layout",
        lambda *_args, **_kwargs: (
            4,
            2,
            16,
            "float32",
            lmcache_native.EngineKVFormat.NL_X_TWO_NB_BS_NH_HS,
            2,
        ),
    )
    monkeypatch.setattr(
        worker_transfer,
        "create_engine_driven_context",
        lambda *_args, **_kwargs: _FakeEngineDrivenContext(),
    )

    def _fake_scatter(*_args: Any, **kwargs: Any) -> None:
        captured_kwargs.update(kwargs)

    monkeypatch.setattr(worker_transfer, "scatter_cpu_to_paged_kv", _fake_scatter)
    req_client = MagicMock()
    req_client.register_kv_cache_engine_driven_context.return_value = future
    ctx = EngineDrivenTransferContext(1, req_client)
    ctx.register(
        kv_caches=_make_kv_caches(),
        model_name="m",
        world_size=1,
        blocks_in_chunk=2,
        mq_timeout=1.0,
    )

    result = ctx.submit_retrieve(
        "req",
        _default_key(),
        _make_kv_caches(),
        [[0, 1]],
        MagicMock(),
        2,
    ).result()

    assert result is True
    assert "prefer_musa_native" not in captured_kwargs
    assert captured_kwargs["expected_count"] == 1
