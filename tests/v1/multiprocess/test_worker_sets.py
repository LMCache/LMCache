# SPDX-License-Identifier: Apache-2.0
"""Worker-set discovery and targeted cleanup over the public gRPC API."""

# Standard
from collections.abc import Iterator
from typing import Literal
from unittest.mock import MagicMock

# Third Party
import pytest
import torch
import zmq

# First Party
from lmcache.v1.client.transport.factory import RequestClientFactory
from lmcache.v1.client.worker_transfer import EngineDrivenTransferContext
from lmcache.v1.common.custom_types import (
    EngineType,
    RegisterEngineDrivenContextPayload,
)
from lmcache.v1.multiprocess.config import MPServerConfig
from lmcache.v1.multiprocess.modules import lmcache_driven_transfer as gpu_mod
from lmcache.v1.multiprocess.modules.engine_driven_transfer import (
    EngineDrivenTransferModule,
)
from lmcache.v1.multiprocess.modules.lmcache_driven_transfer import (
    LMCacheDrivenTransferModule,
)
from lmcache.v1.multiprocess.modules.management import ManagementModule
from lmcache.v1.multiprocess.transport.grpc_impl.server_base import (
    GrpcMultiprocessServerBase,
)
from lmcache.v1.multiprocess.transport.server_factory import create_request_server


def payload(
    instance_id: int, worker_set_id: str | None
) -> RegisterEngineDrivenContextPayload:
    """Build a small engine-driven worker registration without GPU allocations."""
    return RegisterEngineDrivenContextPayload(
        instance_id=instance_id,
        model_name="model",
        world_size=2,
        block_size=4,
        num_layers=1,
        hidden_dim_size=8,
        dtype_str="float32",
        use_mla=False,
        chunk_size=4,
        num_physical_slots=4,
        worker_set_id=worker_set_id,
    )


@pytest.fixture
def modules() -> Iterator[tuple[EngineDrivenTransferModule, ManagementModule]]:
    """Create real registration and management modules with stubbed storage."""
    ctx = MagicMock(
        default_chunk_size=4,
        null_block_id=0,
        shm_pool_info={"shm_name": "", "pool_size": 0},
    )
    transfer = EngineDrivenTransferModule(ctx)
    management = ManagementModule(
        ctx,
        registration_targets={
            "register_kv_cache_engine_driven_context": transfer,
        },
    )
    try:
        yield transfer, management
    finally:
        management.close()
        transfer.close()


@pytest.mark.parametrize("mode", ["sync", "aio"])
def test_tp2_set_cleanup_over_grpc(
    modules: tuple[EngineDrivenTransferModule, ManagementModule],
    mode: Literal["sync", "aio"],
) -> None:
    """Discover a TP=2 set, remove both workers and preserve other registrations."""
    transfer, management = modules
    server = create_request_server(
        [transfer, management],
        MPServerConfig(
            host="127.0.0.1",
            port=0,
            grpc_server_mode=mode,
        ),
    )
    assert isinstance(server, GrpcMultiprocessServerBase)
    server.start()
    client = RequestClientFactory.create(
        f"grpc://127.0.0.1:{server.bound_port}",
        context=zmq.Context.instance(),
    )
    try:
        for iid, sid in ((101, "p1"), (102, "p1"), (201, "p2"), (301, None)):
            client.register_kv_cache_engine_driven_context(payload(iid, sid)).result(5)
        assert client.list_worker_sets().result(5) == ["p1", "p2"]
        client.unregister_kv_cache_engine_driven_context(worker_set_id="p1").result(5)
        assert client.list_worker_sets().result(5) == ["p2"]
        assert transfer.tracked_instance_count() == 2
        assert not transfer.touch_instance(101)
        assert not transfer.touch_instance(102)
        assert transfer.touch_instance(201)
        assert transfer.touch_instance(301)
        client.unregister_kv_cache_engine_driven_context(worker_set_id="p1").result(5)
        client.unregister_kv_cache_engine_driven_context(201).result(5)
        assert client.list_worker_sets().result(5) == []
    finally:
        client.close()
        server.close()


@pytest.mark.parametrize(
    "instance_id,worker_set_id", [(None, None), (None, ""), (101, "p1")]
)
def test_unregister_requires_exactly_one_target(
    modules: tuple[EngineDrivenTransferModule, ManagementModule],
    instance_id: int | None,
    worker_set_id: str | None,
) -> None:
    """An invalid target cannot remove an existing registration."""
    transfer, _ = modules
    transfer.register_kv_cache_engine_driven_context(payload(101, "p1"))
    with pytest.raises(ValueError):
        transfer.unregister_kv_cache(
            instance_id=instance_id, worker_set_id=worker_set_id
        )
    assert transfer.tracked_instance_count() == 1


def test_registration_set_cannot_change_and_reap_removes_discovery(
    modules: tuple[EngineDrivenTransferModule, ManagementModule],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A retry cannot change ownership, and the registry drives discovery."""
    transfer, management = modules
    transfer.register_kv_cache_engine_driven_context(payload(101, "p1"))
    with pytest.raises(ValueError, match="worker_set_id"):
        transfer.register_kv_cache_engine_driven_context(payload(101, "p2"))
    assert management.list_worker_sets() == ["p1"]
    monkeypatch.setattr(
        "lmcache.v1.multiprocess.modules.engine_driven_transfer.time.monotonic",
        lambda: float("inf"),
    )
    assert transfer.reap_stale_instances(30, 30) == [101]
    assert management.list_worker_sets() == []


def test_worker_env_is_preserved_on_reregistration(
    modules: tuple[EngineDrivenTransferModule, ManagementModule],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Real worker registration sends the configured identity again after cleanup."""
    transfer, management = modules
    server = create_request_server(
        [transfer, management],
        MPServerConfig(
            host="127.0.0.1",
            port=0,
            grpc_server_mode="sync",
        ),
    )
    assert isinstance(server, GrpcMultiprocessServerBase)
    server.start()
    client = RequestClientFactory.create(
        f"grpc://127.0.0.1:{server.bound_port}",
        context=zmq.Context.instance(),
    )
    monkeypatch.setenv("LMCACHE_WORKER_SET_ID", "p1")
    worker = EngineDrivenTransferContext(101, client)
    monkeypatch.setenv("LMCACHE_WORKER_SET_ID", "other")
    caches = {"layer": torch.zeros(2, 4, 4, 2, 8)}
    try:
        for _ in range(2):
            worker.register(caches, "model", 2, 1, 5, layout_hints={"kv_layout": "NHD"})
            assert client.list_worker_sets().result(5) == ["p1"]
            client.unregister_kv_cache_engine_driven_context(worker_set_id="p1").result(
                5
            )
            assert client.list_worker_sets().result(5) == []
    finally:
        worker.close()
        client.close()
        server.close()


def test_lmcache_driven_set_cleanup_and_conflicting_retry(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """GPU-path cleanup closes both TP contexts and preserves another set."""
    monkeypatch.setattr(gpu_mod, "DeviceHostFuncDispatcher", MagicMock())
    monkeypatch.setattr(gpu_mod, "get_event_ipc_backend", MagicMock())
    monkeypatch.setattr(gpu_mod, "get_layout_desc", MagicMock())
    monkeypatch.setattr(gpu_mod, "get_unfull_chunk_layout_desc", MagicMock())
    contexts = [
        MagicMock(num_layers=1, **{"kv_layer_groups_manager.num_object_groups": 1})
        for _ in range(3)
    ]
    monkeypatch.setattr(
        gpu_mod, "create_cache_context", MagicMock(side_effect=contexts)
    )
    empty_cache = MagicMock()
    monkeypatch.setattr(gpu_mod.torch_dev, "empty_cache", empty_cache)
    transfer = LMCacheDrivenTransferModule(MagicMock(default_chunk_size=4))
    try:
        for iid, sid in ((101, "p1"), (102, "p1"), (201, "p2")):
            transfer.register_kv_cache(
                iid, [], "model", 2, EngineType.VLLM, {}, [], None, worker_set_id=sid
            )
        with pytest.raises(ValueError, match="worker_set_id"):
            transfer.register_kv_cache(
                101, [], "model", 2, EngineType.VLLM, {}, [], None, worker_set_id="p2"
            )
        assert transfer.list_worker_sets() == ["p1", "p2"]
        transfer.unregister_kv_cache(worker_set_id="p1")
        assert transfer.list_worker_sets() == ["p2"]
        contexts[0].close.assert_called_once()
        contexts[1].close.assert_called_once()
        contexts[2].close.assert_not_called()
        empty_cache.assert_called_once()
        transfer.unregister_kv_cache(worker_set_id="p1")
        assert transfer.tracked_instance_count() == 1
    finally:
        transfer.close()
