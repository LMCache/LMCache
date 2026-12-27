# SPDX-License-Identifier: Apache-2.0
"""MP server ownership of the shared L1 pool and its device registration."""

# Standard
from typing import Literal
from unittest.mock import Mock
from uuid import uuid4
import ctypes

# Third Party
import pytest

# First Party
from lmcache import torch_dev
from lmcache.v1.distributed.config import (
    EvictionConfig,
    L1ManagerConfig,
    L1MemoryManagerConfig,
    StorageManagerConfig,
)
from lmcache.v1.distributed.memory_manager import L1MemoryManager
from lmcache.v1.mp_observability.config import ObservabilityConfig
from lmcache.v1.multiprocess import server
from lmcache.v1.multiprocess.config import MPServerConfig
from lmcache.v1.platform import current_device_spec, resolve_device_ops
from lmcache.v1.platform.base.device_ops import DeviceOps
from lmcache.v1.platform.posix_shm import shm_open_pool_as_mmap
import lmcache.v1.memory_management as memory_management


@pytest.fixture
def device_calls(monkeypatch: pytest.MonkeyPatch) -> tuple[Mock, Mock, Mock, Mock]:
    """Observe device operations while retaining real L1 startup and teardown."""
    # Exercise the portable allocator even when native device ops are installed.
    monkeypatch.setattr(memory_management, "device_ops", DeviceOps())
    pin, unpin = Mock(return_value=True), Mock(return_value=True)
    monkeypatch.setattr(current_device_spec, "pin_memory", pin)
    monkeypatch.setattr(current_device_spec, "unpin_memory", unpin)
    init, sync = Mock(), Mock()
    monkeypatch.setattr(torch_dev, "is_available", lambda: True)
    monkeypatch.setattr(torch_dev, "init", init, raising=False)
    monkeypatch.setattr(torch_dev, "synchronize", sync)

    # Keep server startup and the real L1, without listeners or global metrics.
    monkeypatch.setattr(server, "init_observability", Mock())
    monkeypatch.setattr(server, "discover_modules", list)
    monkeypatch.setattr(server, "create_request_server", Mock())

    return pin, unpin, init, sync


@pytest.mark.parametrize("mode", ["engine_driven", "auto", "lmcache_driven"])
def test_shm_l1_device_registration(
    mode: Literal["engine_driven", "auto", "lmcache_driven"],
    device_calls: tuple[Mock, Mock, Mock, Mock],
) -> None:
    """Only servers that can issue device copies should register their SHM."""
    pin, unpin, init, sync = device_calls
    size = 4096
    name = uuid4().hex[:10]
    memory = L1MemoryManagerConfig(size, use_lazy=False, shm_name=name)
    result = server.run_cache_server(
        MPServerConfig(supported_transfer_mode=mode, shm_name=name),
        StorageManagerConfig(L1ManagerConfig(memory), EvictionConfig("LRU")),
        ObservabilityConfig(enabled=False),
        return_engine=True,
    )
    assert result is not None
    listener, engine = result
    pool = f"lmcache_l1_pool_{name}"
    try:
        assert engine.context.shm_pool_info == {"shm_name": pool, "pool_size": size}
        (info,) = engine.storage_manager.describe_l1_memory().values()
        desc = info.memory_desc
        assert desc is not None
        with shm_open_pool_as_mmap(pool, size) as worker:
            worker[0] = 42
            assert ctypes.c_ubyte.from_address(desc.ptr).value == 42
    finally:
        listener.close()
        engine.close()

    with pytest.raises(FileNotFoundError):
        shm_open_pool_as_mmap(pool, size)
    if mode == "engine_driven":
        pin.assert_not_called()
        unpin.assert_not_called()
        init.assert_not_called()
        sync.assert_not_called()
    else:
        pin.assert_called_once_with(desc.ptr, size)
        unpin.assert_called_once_with(desc.ptr)
        init.assert_called_once()
        sync.assert_called()


def test_shm_failed_start_releases_pool_and_resets_pinning(
    monkeypatch: pytest.MonkeyPatch, device_calls: tuple[Mock, Mock, Mock, Mock]
) -> None:
    """A failed host mapping must leave the name and default pin policy usable."""
    pin, unpin, _, _ = device_calls
    name = uuid4().hex[:10]
    memory = L1MemoryManagerConfig(4096, use_lazy=False, shm_name=name)
    with monkeypatch.context() as patch:
        patch.setattr(
            resolve_device_ops("cpu"),
            "tensor_from_ptr",
            Mock(side_effect=RuntimeError("failed to create tensor view")),
        )
        with pytest.raises(RuntimeError, match="failed to create tensor view"):
            server.run_cache_server(
                MPServerConfig(supported_transfer_mode="engine_driven", shm_name=name),
                StorageManagerConfig(L1ManagerConfig(memory), EvictionConfig("LRU")),
                ObservabilityConfig(enabled=False),
                return_engine=True,
            )
    with pytest.raises(FileNotFoundError):
        shm_open_pool_as_mmap(f"lmcache_l1_pool_{name}", memory.size_in_bytes)
    pin.assert_not_called()

    # Reuse the very same config independently of the failed MP server.
    manager = L1MemoryManager(memory)
    try:
        ptr = manager.get_l1_memory_desc().ptr
        pin.assert_called_once_with(ptr, memory.size_in_bytes)
    finally:
        manager.close()
    unpin.assert_called_once_with(ptr)
