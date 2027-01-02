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
        # Once the failing adapter recovers, report_status() reports healthy.
        failing_adapter.get_usage.side_effect = None
        failing_adapter.get_usage.return_value = AdapterUsage(
            total_bytes_used=0,
            total_capacity_bytes=1000,
        )
        assert _wait_until(
            lambda: controller.report_status()["is_healthy"] is True,
            timeout=4.0,
        )
        status = controller.report_status()
        assert status["thread_alive"] is True
        assert status["is_healthy"] is True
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


def test_l1_eviction_loop_reports_unhealthy_on_repeated_failures_and_recovers() -> None:
    """Repeated L1 failures mark is_healthy False until a cycle succeeds."""
    fail_event = threading.Event()
    fail_event.set()
    first_failed = threading.Event()
    allow_second = threading.Event()
    failed_after_recovery = threading.Event()
    recovering = threading.Event()
    lock = threading.Lock()
    calls = 0
    l1_manager = MagicMock()

    def _mem_usage() -> tuple[int, int]:
        nonlocal calls
        with lock:
            calls += 1
            call_num = calls
        # Gate right before cycle 2 so the single-failure assertion cannot race.
        if call_num == 2:
            allow_second.wait(timeout=5.0)
        if fail_event.is_set():
            if call_num == 1:
                first_failed.set()
            if recovering.is_set():
                failed_after_recovery.set()
            raise RuntimeError("persistent L1 error")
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
        # Single failure stays healthy (transient tolerance).
        assert first_failed.wait(timeout=4.0)
        status_transient = controller.report_status()
        assert status_transient["thread_alive"] is True
        assert status_transient["is_healthy"] is True

        # Release subsequent failures until the threshold marks unhealthy.
        allow_second.set()
        assert _wait_until(
            lambda: controller.report_status()["is_healthy"] is False,
            timeout=6.0,
        )
        status_unhealthy = controller.report_status()
        assert status_unhealthy["thread_alive"] is True
        assert status_unhealthy["is_healthy"] is False

        # Recovery via a below-watermark cycle resets the counter to healthy.
        fail_event.clear()
        assert _wait_until(
            lambda: controller.report_status()["is_healthy"] is True,
            timeout=4.0,
        )
        status_recovered = controller.report_status()
        assert status_recovered["thread_alive"] is True
        assert status_recovered["is_healthy"] is True

        # stop() must exit promptly even while failures are happening.
        recovering.set()
        fail_event.set()
        assert failed_after_recovery.wait(timeout=4.0)
        stop_started = time.monotonic()
        controller.stop()
        assert time.monotonic() - stop_started < 0.5
    finally:
        allow_second.set()
        controller.stop()


def test_l1_eviction_loop_intermittent_failures_stay_healthy() -> None:
    """Below-watermark cycles reset consecutive failures below the threshold."""
    gate_after_two = threading.Event()
    gate_after_four = threading.Event()
    reached_two = threading.Event()
    reached_four = threading.Event()
    saw_final_ok = threading.Event()
    lock = threading.Lock()
    calls = 0
    l1_manager = MagicMock()

    # Cycles: fail, fail, ok (reset), fail, fail, ok (reset).
    def _mem_usage() -> tuple[int, int]:
        nonlocal calls
        with lock:
            calls += 1
            call_num = calls
        if call_num == 3:
            reached_two.set()
            gate_after_two.wait(timeout=5.0)
            return (100, 1000)
        if call_num == 6:
            reached_four.set()
            gate_after_four.wait(timeout=5.0)
            saw_final_ok.set()
            return (100, 1000)
        if call_num in (1, 2, 4, 5):
            raise RuntimeError("intermittent L1 error")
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
        assert reached_two.wait(timeout=6.0)
        assert controller.report_status()["is_healthy"] is True
        gate_after_two.set()

        assert reached_four.wait(timeout=6.0)
        assert controller.report_status()["is_healthy"] is True
        gate_after_four.set()

        assert saw_final_ok.wait(timeout=4.0)
        assert controller.report_status()["is_healthy"] is True
        assert controller.report_status()["thread_alive"] is True
    finally:
        gate_after_two.set()
        gate_after_four.set()
        controller.stop()


def test_l2_eviction_loop_reports_unhealthy_on_repeated_failures_and_recovers() -> None:
    """Repeated L2 adapter eviction failures mark is_healthy False and recover."""
    fail_event = threading.Event()
    fail_event.set()
    healthy_evicted = threading.Event()
    healthy_evicted_after_unhealthy = threading.Event()
    lock = threading.Lock()
    healthy_calls = 0

    failing_adapter = MagicMock()
    failing_adapter.get_usage.return_value = AdapterUsage(
        total_bytes_used=950,
        total_capacity_bytes=1000,
    )

    def _failing_delete(keys: list[ObjectKey]) -> None:
        if fail_event.is_set():
            raise OSError("persistent L2 delete failure")

    failing_adapter.delete.side_effect = _failing_delete

    healthy_adapter = MagicMock()
    healthy_adapter.get_usage.return_value = AdapterUsage(
        total_bytes_used=950,
        total_capacity_bytes=1000,
    )

    def _healthy_delete(keys: list[ObjectKey]) -> None:
        nonlocal healthy_calls
        with lock:
            healthy_calls += 1
        healthy_evicted.set()
        if healthy_state_unhealthy.is_set():
            healthy_evicted_after_unhealthy.set()

    healthy_state_unhealthy = threading.Event()
    healthy_adapter.delete.side_effect = _healthy_delete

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
    failing_state.eviction_policy.on_keys_created([_key(10)])
    healthy_state.eviction_policy.on_keys_created([_key(11)])

    controller = L2EvictionController([failing_state, healthy_state])
    controller.start()
    try:
        assert healthy_evicted.wait(timeout=4.0), (
            "Healthy sibling adapter did not evict during persistent L2 failure"
        )
        assert _wait_until(
            lambda: controller.report_status()["is_healthy"] is False,
            timeout=6.0,
        )
        healthy_state_unhealthy.set()
        # Re-seed a key so the healthy sibling evicts again while unhealthy.
        healthy_state.eviction_policy.on_keys_created([_key(12)])
        assert healthy_evicted_after_unhealthy.wait(timeout=4.0)
        status_unhealthy = controller.report_status()
        assert status_unhealthy["thread_alive"] is True
        assert status_unhealthy["is_healthy"] is False

        fail_event.clear()
        assert _wait_until(
            lambda: controller.report_status()["is_healthy"] is True,
            timeout=4.0,
        )
        status_recovered = controller.report_status()
        assert status_recovered["thread_alive"] is True
        assert status_recovered["is_healthy"] is True
    finally:
        controller.stop()
