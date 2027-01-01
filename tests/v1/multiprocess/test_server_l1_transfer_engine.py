# SPDX-License-Identifier: Apache-2.0
"""Server start-up with a first L1 that names its transfer_engine."""

# Third Party
import pytest

# First Party
from lmcache import torch_dev, torch_device_type
from lmcache.v1.distributed.config import (
    EvictionConfig,
    L1ManagerConfig,
    L1MemoryManagerConfig,
    StorageManagerConfig,
)
from lmcache.v1.distributed.transfer_channel import get_transfer_channel_context
from lmcache.v1.mp_observability.config import DEFAULT_OBSERVABILITY_CONFIG
from lmcache.v1.multiprocess.config import MPServerConfig
from lmcache.v1.multiprocess.server import run_cache_server


def _storage_config(
    transfer_engine: str, shm_name: str | None = None
) -> StorageManagerConfig:
    memory = L1MemoryManagerConfig(size_in_bytes=1 << 30, use_lazy=shm_name is None)
    if shm_name is not None:
        memory.shm_name = shm_name
    return StorageManagerConfig(
        l1_manager_config=L1ManagerConfig(
            memory_config=memory,
            transfer_engine=transfer_engine,
        ),
        eviction_config=EvictionConfig(eviction_policy="LRU"),
    )


@pytest.mark.parametrize(
    "engine_type, transfer_engine",
    [("default", "no_such_engine"), ("default", "nvme_dma"), ("blend", "nic_dma")],
)
def test_the_server_refuses_what_the_first_l1s_engine_cannot_serve(
    engine_type: str, transfer_engine: str
) -> None:
    """An engine an L1 cannot choose, and the blend engine on an L1 that is
    not registered with the device, are refused before anything starts."""
    with pytest.raises(ValueError, match=transfer_engine):
        run_cache_server(
            MPServerConfig(port=5613, engine_type=engine_type),
            _storage_config(transfer_engine),
            DEFAULT_OBSERVABILITY_CONFIG,
            return_engine=True,
            start_prometheus_http_server=False,
        )


@pytest.mark.parametrize("where", ["l1_entry", "server_flag"])
def test_the_server_refuses_a_named_shm_segment_for_a_nic_dma_l1(where: str) -> None:
    """Only the default segment name is dropped; a given one is refused."""
    name = "lmcache_test_segment"
    with pytest.raises(ValueError, match="transfer_engine"):
        run_cache_server(
            MPServerConfig(
                port=5613, shm_name=name if where == "server_flag" else None
            ),
            _storage_config("nic_dma", name if where == "l1_entry" else None),
            DEFAULT_OBSERVABILITY_CONFIG,
            return_engine=True,
            start_prometheus_http_server=False,
        )


@pytest.mark.cuda
def test_a_nic_dma_first_l1_is_allocated_plain_and_registered_with_a_channel() -> None:
    """The server turns device registration and lazy allocation off for the
    L1, gives it a transfer channel with a local client, and deletes the
    channel at close."""
    pytest.importorskip("nixl")
    if not (torch_dev.is_available() and torch_device_type == "cuda"):
        pytest.skip("requires available CUDA runtime")
    config = _storage_config("nic_dma")
    started = run_cache_server(
        MPServerConfig(port=5613),
        config,
        DEFAULT_OBSERVABILITY_CONFIG,
        return_engine=True,
        start_prometheus_http_server=False,
    )
    assert started is not None
    server, engine = started
    try:
        memory_config = config.l1_manager_config.memory_config
        assert not memory_config.register_with_device and not memory_config.use_lazy
        assert get_transfer_channel_context().get_local_transfer_channel_client()
    finally:
        server.close()
        engine.close()
    with pytest.raises(RuntimeError):
        get_transfer_channel_context()
