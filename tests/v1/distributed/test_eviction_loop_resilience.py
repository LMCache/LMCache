# SPDX-License-Identifier: Apache-2.0
"""Regression tests for exception isolation in L1/L2 eviction loops."""

# Standard
from unittest.mock import MagicMock
import threading
import time

# First Party
from lmcache.v1.distributed.api import ObjectKey
from lmcache.v1.distributed.config import EvictionConfig
from lmcache.v1.distributed.l2_adapters.base import AdapterUsage
from lmcache.v1.distributed.storage_controllers.eviction_controller import (
    L1EvictionController,
    L2AdapterEvictionState,
    L2EvictionController,
)


def _key(chunk_id: int) -> ObjectKey:
    return ObjectKey(
        chunk_hash=ObjectKey.IntHash2Bytes(chunk_id),
        model_name="test_model",
        kv_rank=0,
    )


def _wait_until(predicate, timeout: float = 4.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.05)
    return False


def test_l2_eviction_loop_isolates_failing_adapter() -> None:
    """One adapter raising must not stop eviction for other adapters or kill loop."""
    healthy_evicted = threading.Event()
    evicted_keys: list[ObjectKey] = []

    failing_adapter = MagicMock()
    failing_adapter.get_usage.side_effect = RuntimeError("transient backend failure")

    healthy_adapter = MagicMock()
    healthy_adapter.get_usage.return_value = AdapterUsage(
        total_bytes_used=950,
        total_capacity_bytes=1000,
    )

    def _delete(keys: list[ObjectKey]) -> None:
        evicted_keys.extend(keys)
        healthy_evicted.set()

    healthy_adapter.delete.side_effect = _delete

    cfg = EvictionConfig(
        eviction_policy="LRU",
        trigger_watermark=0.8,
        eviction_ratio=0.5,
    )
    failing_state = L2AdapterEvictionState(
        adapter_id=0,
        adapter=failing_adapter,
        eviction_config=cfg,
    )
    healthy_state = L2AdapterEvictionState(
        adapter_id=1,
        adapter=healthy_adapter,
        eviction_config=cfg,
    )
    target_key = _key(1)
    healthy_state.eviction_policy.on_keys_created([target_key])

    controller = L2EvictionController([failing_state, healthy_state])
    controller.start()
    try:
        assert _wait_until(healthy_evicted.is_set), (
            "Healthy adapter was never evicted after sibling adapter raised"
        )
        assert evicted_keys == [target_key]
        assert controller._thread.is_alive() is True
        # Once the failing adapter recovers, report_status() stays healthy.
        failing_adapter.get_usage.side_effect = None
        failing_adapter.get_usage.return_value = AdapterUsage(
            total_bytes_used=0,
            total_capacity_bytes=1000,
        )
        status = controller.report_status()
        assert status["is_healthy"] is True
        assert status["thread_alive"] is True
    finally:
        controller.stop()


def test_l2_eviction_loop_recovers_after_transient_error() -> None:
    """An adapter that fails once should still be evicted on a subsequent cycle."""
    calls = 0
    recovered = threading.Event()

    adapter = MagicMock()

    def _usage() -> AdapterUsage:
        nonlocal calls
        calls += 1
        if calls == 1:
            raise OSError("temporary I/O error")
        return AdapterUsage(total_bytes_used=950, total_capacity_bytes=1000)

    adapter.get_usage.side_effect = _usage
    adapter.delete.side_effect = lambda keys: recovered.set()

    cfg = EvictionConfig(
        eviction_policy="LRU",
        trigger_watermark=0.8,
        eviction_ratio=0.5,
    )
    state = L2AdapterEvictionState(
        adapter_id=0,
        adapter=adapter,
        eviction_config=cfg,
    )
    state.eviction_policy.on_keys_created([_key(2)])

    controller = L2EvictionController([state])
    controller.start()
    try:
        assert _wait_until(recovered.is_set), (
            "L2 eviction thread did not recover after transient error"
        )
        assert controller.report_status()["is_healthy"] is True
    finally:
        controller.stop()


def test_l1_eviction_loop_survives_transient_error() -> None:
    """A transient exception in one L1 eviction cycle must not kill the thread."""
    calls = 0
    recovered = threading.Event()

    l1_manager = MagicMock()

    def _mem_usage() -> tuple[int, int]:
        nonlocal calls
        calls += 1
        if calls == 1:
            raise RuntimeError("transient L1 error")
        recovered.set()
        return (100, 1000)

    l1_manager.get_memory_usage.side_effect = _mem_usage
    cfg = EvictionConfig(
        eviction_policy="LRU",
        trigger_watermark=0.8,
        eviction_ratio=0.5,
        extra_logging_enabled=False,
    )
    controller = L1EvictionController(l1_manager=l1_manager, eviction_config=cfg)
    controller.start()
    try:
        assert _wait_until(recovered.is_set), (
            "L1 eviction thread died after a single transient error"
        )
        status = controller.report_status()
        assert status["is_healthy"] is True
        assert status["thread_alive"] is True
    finally:
        controller.stop()
