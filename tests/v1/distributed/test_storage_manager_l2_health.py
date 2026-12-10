# SPDX-License-Identifier: Apache-2.0
"""StorageManager wiring of the L2 health monitor.

An adapter type whose probe results the test scripts is registered, so the
manager can be built from a normal config. What is checked is what operators
see: ``report_status`` and the adapters' probe traffic, across startup,
runtime add/delete and ``close``.
"""

# Standard
from collections.abc import Iterator
import contextlib
import threading
import time

# Third Party
import pytest
import torch

# First Party
from lmcache.v1.distributed.api import (
    GroupedObjectKeys,
    MemoryLayoutDesc,
    ObjectKey,
    PrefetchTaskSpec,
)
from lmcache.v1.distributed.config import (
    EvictionConfig,
    L1ManagerConfig,
    L1MemoryManagerConfig,
    L2HealthConfig,
    StorageManagerConfig,
)
from lmcache.v1.distributed.l2_adapters.config import (
    L2AdapterConfigBase,
    L2AdaptersConfig,
    register_l2_adapter_type,
)
from lmcache.v1.distributed.l2_adapters.factory import register_l2_adapter_factory
from lmcache.v1.distributed.l2_adapters.health import HealthProbe, ProbeStatus
from lmcache.v1.distributed.l2_adapters.mock_l2_adapter import (
    MockL2Adapter,
    MockL2AdapterConfig,
)
from lmcache.v1.distributed.storage_manager import StorageManager, l1_owners_of

_TYPE = "scripted_probe_mock"


class _ScriptedProbeConfig(MockL2AdapterConfig):
    """Config of the scripted adapter type."""

    @classmethod
    def from_dict(cls, d: dict) -> "_ScriptedProbeConfig":
        return cls(max_size_gb=0.01, mock_bandwidth_gb=10.0)


class _ScriptedAdapter(MockL2Adapter):
    """A mock adapter that supports probing and reconnect.

    ``backend_up`` and ``connection_broken`` are the script. Probes wait while
    ``probe_gate`` is clear and reconnects take ``reconnect_s`` seconds, which
    lets a test hold the monitor inside the adapter. Any probe or reconnect
    still running when ``close`` is called, or started after it, is counted
    in ``calls_overlapping_close``. ``threads_alive`` stands for the adapter's
    own ``is_healthy``, which says nothing about its backend.
    """

    def __init__(self, config: MockL2AdapterConfig) -> None:
        super().__init__(config)
        self.backend_up = True
        self.connection_broken = False
        self.probe_calls = 0
        self.reconnect_calls = 0
        self.reconnect_s = 0.0
        self.threads_alive = True
        self.probe_gate = threading.Event()
        self.probe_gate.set()
        self.closed = False
        self.calls_overlapping_close = 0
        self._calls_inside = 0
        self._calls_lock = threading.Lock()

    @property
    def supports_health_probe(self) -> bool:
        return True

    def report_status(self) -> dict:
        return {**super().report_status(), "is_healthy": self.threads_alive}

    def probe_health(self, timeout_s: float) -> HealthProbe:
        with self._inside():
            self.probe_calls += 1
            self.probe_gate.wait()
            if not self.backend_up:
                return HealthProbe(ProbeStatus.UNREACHABLE, "scripted outage")
            if self.connection_broken:
                return HealthProbe(ProbeStatus.RECONNECT_NEEDED, "scripted break")
            return HealthProbe(ProbeStatus.OK)

    @property
    def supports_reconnect(self) -> bool:
        return True

    def reconnect(self, timeout_s: float) -> None:
        with self._inside():
            self.reconnect_calls += 1
            time.sleep(self.reconnect_s)
            self.connection_broken = False

    def close(self) -> None:
        with self._calls_lock:
            self.closed = True
            self.calls_overlapping_close += self._calls_inside
        super().close()

    @contextlib.contextmanager
    def _inside(self) -> Iterator[None]:
        with self._calls_lock:
            if self.closed:
                self.calls_overlapping_close += 1
            self._calls_inside += 1
        try:
            yield
        finally:
            with self._calls_lock:
                self._calls_inside -= 1


# Every adapter built by the factory, in creation order.
_created: list[_ScriptedAdapter] = []


def _build(config: L2AdapterConfigBase, l1_memory_desc=None) -> _ScriptedAdapter:
    assert isinstance(config, MockL2AdapterConfig)
    adapter = _ScriptedAdapter(config)
    _created.append(adapter)
    return adapter


register_l2_adapter_type(_TYPE, _ScriptedProbeConfig)
register_l2_adapter_factory(_TYPE, _build)


def _manager_config(num_adapters: int, **health) -> StorageManagerConfig:
    l1 = L1ManagerConfig(
        memory_config=L1MemoryManagerConfig(
            size_in_bytes=128 * 1024 * 1024,
            use_lazy=False,
            init_size_in_bytes=64 * 1024 * 1024,
            align_bytes=0x1000,
        ),
        write_ttl_seconds=600,
        read_ttl_seconds=300,
    )
    return StorageManagerConfig(
        l1_manager_config=l1,
        eviction_config=EvictionConfig(eviction_policy="LRU"),
        l2_adapter_config=L2AdaptersConfig(
            [_ScriptedProbeConfig(0.01, 10.0) for _ in range(num_adapters)]
        ),
        l2_health_config=L2HealthConfig(
            check_interval_s=0.05,
            probe_timeout_s=0.5,
            failure_threshold=2,
            **health,
        ),
    )


def _wait_until(predicate, timeout_s: float = 5.0) -> None:
    deadline = time.monotonic() + timeout_s
    while not predicate():
        assert time.monotonic() < deadline, "condition not reached in time"
        time.sleep(0.02)


def _adapter_status(manager: StorageManager, index: int = 0) -> dict:
    return manager.report_status()["l2_adapters"][index]


@pytest.fixture
def manager():
    _created.clear()
    created = StorageManager(_manager_config(1))
    yield created
    created.close()


def test_status_shows_when_a_backend_goes_down_and_comes_back(manager):
    assert _adapter_status(manager)["is_healthy"]
    assert _adapter_status(manager)["state"] == "healthy"

    _created[0].backend_up = False
    _wait_until(lambda: not _adapter_status(manager)["is_healthy"])

    status = _adapter_status(manager)
    assert status["state"] == "unavailable"
    assert status["reason"] == "scripted outage"
    # The adapter's own threads are fine: only its backend is down.
    assert _created[0].threads_alive

    _created[0].backend_up = True
    _wait_until(lambda: _adapter_status(manager)["is_healthy"])
    assert _adapter_status(manager)["state"] == "healthy"


def test_a_reported_data_plane_failure_lasts_until_the_adapter_reports_it_healthy(
    manager,
):
    adapter = _created[0]
    _wait_until(lambda: adapter.probe_calls >= 1)
    # Hold the monitor so the order of what follows is fixed.
    adapter.probe_gate.clear()

    # Probes keep passing: only the data path is broken.
    adapter.report_data_plane(False, "transfer failed")
    adapter.report_data_plane(False, "transfer failed")

    status = _adapter_status(manager)
    assert not status["is_healthy"]
    assert status["state"] == "unavailable"
    assert status["data_plane_ok"] is False
    assert "transfer failed" in status["reason"]
    assert status["dropped_failure_reports"] == 1

    # Probes pass again, and the scripted adapter's reconnect does not report
    # the data plane healthy, so it stays out however many rounds go by.
    adapter.probe_gate.set()
    calls = adapter.probe_calls
    _wait_until(lambda: adapter.probe_calls >= calls + 2)
    assert not _adapter_status(manager)["is_healthy"]

    adapter.report_data_plane(True)
    _wait_until(lambda: _adapter_status(manager)["is_healthy"])
    assert _adapter_status(manager)["data_plane_ok"] is True


class TestAdapterStatusCarriesBackendHealth:
    """The health monitor's view of an adapter's backend is part of that
    adapter's status, and ``is_healthy`` says both its threads and its backend
    are fine."""

    def test_the_monitors_details_are_added_to_the_adapters_own_status(self, manager):
        adapter = _created[0]
        _wait_until(lambda: adapter.probe_calls >= 1)

        status = _adapter_status(manager)

        # What the adapter reports itself is kept ...
        assert status["type"] == "MockL2Adapter"
        assert "stored_object_count" in status
        # ... and what the monitor knows about its backend is added.
        for field in (
            "state",
            "reason",
            "consecutive_failures",
            "seconds_since_last_ok",
            "data_plane_ok",
            "dropped_failure_reports",
        ):
            assert field in status
        # Nothing is reported on the side any more.
        assert "l2_health" not in manager.report_status()
        assert "l2_degraded" not in manager.report_status()

    @pytest.mark.parametrize(
        "threads_alive, backend_up, expected",
        [
            (True, True, True),
            (False, True, False),
            (True, False, False),
            (False, False, False),
        ],
        ids=["both-fine", "threads-dead", "backend-down", "both-bad"],
    )
    def test_is_healthy_needs_both_the_threads_and_the_backend(
        self, manager, threads_alive, backend_up, expected
    ):
        adapter = _created[0]
        adapter.threads_alive = threads_alive
        adapter.backend_up = backend_up
        want = "healthy" if backend_up else "unavailable"
        _wait_until(lambda: _adapter_status(manager)["state"] == want)

        assert _adapter_status(manager)["is_healthy"] is expected

    def test_an_adapter_that_is_reconnecting_is_not_healthy(self, manager):
        adapter = _created[0]
        adapter.reconnect_s = 1.0
        adapter.connection_broken = True

        _wait_until(lambda: _adapter_status(manager)["state"] == "recovering")

        assert not _adapter_status(manager)["is_healthy"]
        _wait_until(lambda: _adapter_status(manager)["is_healthy"])

    def test_the_monitors_view_is_matched_to_adapters_by_id(self, manager):
        # Once adapter 0 is gone, adapter 1 is the first one in the status.
        adapter_id = manager.add_l2_adapter(_ScriptedProbeConfig(0.01, 10.0))
        manager.delete_l2_adapter(0)
        added = _created[-1]
        added.backend_up = False

        _wait_until(lambda: not _adapter_status(manager)["is_healthy"])

        assert adapter_id == 1
        assert len(manager.report_status()["l2_adapters"]) == 1
        assert _adapter_status(manager)["state"] == "unavailable"

    def test_the_services_health_follows_a_backend_that_is_down(self, manager):
        assert manager.report_status()["is_healthy"]

        _created[0].backend_up = False
        _wait_until(lambda: not manager.report_status()["is_healthy"])

        _created[0].backend_up = True
        _wait_until(lambda: manager.report_status()["is_healthy"])

    def test_an_adapter_that_cannot_probe_keeps_its_own_status(self):
        _created.clear()
        config = _manager_config(0)
        config.l2_adapter_config = L2AdaptersConfig(
            [MockL2AdapterConfig(max_size_gb=0.01, mock_bandwidth_gb=10.0)]
        )
        manager = StorageManager(config)
        try:
            time.sleep(0.3)
            status = _adapter_status(manager)

            assert status["is_healthy"] is True
            assert "state" not in status
            assert "dropped_failure_reports" not in status
        finally:
            manager.close()

    def test_nothing_is_added_while_the_monitor_is_disabled(self):
        _created.clear()
        config = _manager_config(1)
        config.l2_health_config = L2HealthConfig(check_interval_s=0)
        manager = StorageManager(config)
        try:
            # It supports probing, but nothing probes it.
            _created[0].backend_up = False
            time.sleep(0.3)
            status = _adapter_status(manager)

            assert status["is_healthy"] is True
            assert "state" not in status
            assert _created[0].probe_calls == 0
        finally:
            manager.close()


def test_an_adapter_added_at_runtime_is_monitored_until_it_is_deleted(manager):
    adapter_id = manager.add_l2_adapter(_ScriptedProbeConfig(0.01, 10.0))
    added = _created[-1]
    added.backend_up = False
    _wait_until(lambda: not _adapter_status(manager, 1)["is_healthy"])
    assert _adapter_status(manager, 0)["is_healthy"]

    manager.delete_l2_adapter(adapter_id)

    assert len(manager.report_status()["l2_adapters"]) == 1
    assert manager.report_status()["is_healthy"]
    calls_after_delete = added.probe_calls
    time.sleep(0.3)
    assert added.probe_calls == calls_after_delete


def test_close_stops_the_probing():
    _created.clear()
    manager = StorageManager(_manager_config(1))
    _wait_until(lambda: _created[0].probe_calls >= 2)

    manager.close()

    calls_at_close = _created[0].probe_calls
    time.sleep(0.3)
    assert _created[0].probe_calls == calls_at_close


class TestShutdownWaitsForTheMonitor:
    """No probe or reconnect is inside an adapter when StorageManager closes
    it, as long as the adapter keeps to its budgets."""

    @staticmethod
    def _manager(**health) -> StorageManager:
        _created.clear()
        config = _manager_config(1)
        config.l2_health_config = L2HealthConfig(
            check_interval_s=0.05, failure_threshold=1, **health
        )
        return StorageManager(config)

    def test_close_waits_for_a_probe_within_its_budget(self):
        # The probe started last round and is still inside its budget plus
        # grace (2 s) when close() begins.
        manager = self._manager(probe_timeout_s=1.0)
        adapter = _created[0]
        _wait_until(lambda: adapter.probe_calls >= 1)
        adapter.probe_gate.clear()
        _wait_until(lambda: adapter.probe_calls >= 2)
        threading.Timer(1.8, adapter.probe_gate.set).start()

        manager.close()

        assert adapter.calls_overlapping_close == 0

    def test_close_does_not_wait_for_ever_on_a_probe_that_overruns(self):
        manager = self._manager(probe_timeout_s=0.5)
        adapter = _created[0]
        _wait_until(lambda: adapter.probe_calls >= 1)
        adapter.probe_gate.clear()
        adapter.connection_broken = True
        _wait_until(lambda: adapter.probe_calls >= 2)

        started = time.monotonic()
        manager.close()
        elapsed = time.monotonic() - started
        # The probe is still inside the closed adapter and now returns
        # RECONNECT_NEEDED: nothing may act on it.
        adapter.probe_gate.set()
        time.sleep(0.3)

        # Budget + grace for the probe, then the loop thread's bound.
        assert elapsed < 4.0
        assert adapter.reconnect_calls == 0

    def test_close_waits_for_a_reconnect_within_its_budget(self):
        # Longer than the old fixed 5 s wait for reconnect threads.
        manager = self._manager(probe_timeout_s=0.5, reconnect_timeout_s=8.0)
        adapter = _created[0]
        adapter.reconnect_s = 6.0
        adapter.connection_broken = True
        _wait_until(lambda: adapter.reconnect_calls == 1)

        manager.close()

        assert adapter.calls_overlapping_close == 0

    def test_delete_waits_for_a_slow_reconnect(self, manager):
        adapter_id = manager.add_l2_adapter(_ScriptedProbeConfig(0.01, 10.0))
        added = _created[-1]
        added.reconnect_s = 1.0
        added.connection_broken = True
        _wait_until(lambda: added.reconnect_calls == 1)

        manager.delete_l2_adapter(adapter_id)

        assert added.calls_overlapping_close == 0

    def test_no_reconnect_starts_once_close_has_begun(self):
        # The probe that asks for a reconnect is still running when close()
        # begins and returns while close() waits for it.
        manager = self._manager(probe_timeout_s=2.0)
        adapter = _created[0]
        _wait_until(lambda: adapter.probe_calls >= 1)
        adapter.probe_gate.clear()
        adapter.connection_broken = True
        _wait_until(lambda: adapter.probe_calls >= 2)
        threading.Timer(0.5, adapter.probe_gate.set).start()

        manager.close()
        time.sleep(0.3)

        assert adapter.reconnect_calls == 0
        assert adapter.calls_overlapping_close == 0


def _key(chunk_id: int) -> ObjectKey:
    return ObjectKey(
        chunk_hash=ObjectKey.IntHash2Bytes(chunk_id),
        model_name="test_model",
        kv_rank=0,
    )


_LAYOUT = MemoryLayoutDesc(shapes=[torch.Size([16, 2, 64])], dtypes=[torch.bfloat16])


def _write(manager: StorageManager, keys: list[ObjectKey]) -> None:
    reserved = manager.reserve_write(keys, _LAYOUT)
    assert len(reserved) == len(keys)
    manager.finish_write(list(reserved), l1_owners_of(reserved))


def _l2_hits(manager: StorageManager, keys: list[ObjectKey]) -> int:
    spec = PrefetchTaskSpec(
        key_groups=[
            GroupedObjectKeys(keys=keys, object_group_id=0, layout_desc=_LAYOUT)
        ]
    )
    handle = manager.submit_prefetch_task(spec)
    result = None

    def done() -> bool:
        nonlocal result
        result = manager.query_prefetch_status(handle)
        return result is not None

    _wait_until(done)
    assert result is not None
    return result.l2_hit_count


class TestRoutingFollowsTheMonitor:
    """The controllers are wired to the monitor: while it reports an adapter
    unavailable, StorageManager stores nothing new to it and prefetches load
    nothing from it."""

    def test_an_unavailable_adapter_gets_no_stores_and_serves_no_hits(self, manager):
        adapter = _created[0]
        held = [_key(i) for i in range(2)]
        _write(manager, held)
        _wait_until(lambda: all(adapter.debug_has_key(k) for k in held))
        manager.clear(force=True)
        assert _l2_hits(manager, held) == 2

        adapter.backend_up = False
        _wait_until(lambda: not _adapter_status(manager)["is_healthy"])
        manager.clear(force=True)

        new = [_key(100 + i) for i in range(2)]
        _write(manager, new)
        time.sleep(0.5)
        assert not any(adapter.debug_has_key(k) for k in new)
        assert _l2_hits(manager, held) == 0

        adapter.backend_up = True
        _wait_until(lambda: _adapter_status(manager)["is_healthy"])
        manager.clear(force=True)
        assert _l2_hits(manager, held) == 2
