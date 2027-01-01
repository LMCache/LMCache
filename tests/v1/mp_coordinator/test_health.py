# SPDX-License-Identifier: Apache-2.0
"""Tests for the health-check eviction logic and what a reaped
instance takes down with it."""

# Standard
from types import SimpleNamespace
import threading
import time

# Third Party
from fastapi.testclient import TestClient
import pytest

# First Party
from lmcache.v1.mp_coordinator.app import create_app
from lmcache.v1.mp_coordinator.config import MPCoordinatorConfig
from lmcache.v1.mp_coordinator.views.key_directory import KeyDirectory


def _register(client: TestClient, instance_id: str = "node-a") -> None:
    client.post(
        "/instances",
        json={"instance_id": instance_id, "ip": "127.0.0.1", "http_port": 8080},
    )


def _instance_ids(client: TestClient) -> set[str]:
    return {i["instance_id"] for i in client.get("/instances").json()["instances"]}


def test_health_loop_reaps_only_instances_whose_heartbeat_lapsed():
    config = MPCoordinatorConfig(
        health_check_interval=0.05,
        instance_timeout=0.3,
        eviction_check_interval=0.0,
    )
    with TestClient(create_app(config)) as client:
        _register(client, "fresh")
        _register(client, "old")

        deadline = time.monotonic() + 10.0
        while time.monotonic() < deadline and "old" in _instance_ids(client):
            client.put("/instances/fresh/heartbeat")
            time.sleep(0.05)

        assert _instance_ids(client) == {"fresh"}


def test_health_loop_keeps_instances_that_heartbeat(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A heartbeat preserves a live instance while the same sweep reaps an idle one."""
    now = 100.0
    clock = SimpleNamespace(time=time.time, monotonic=lambda: now)
    monkeypatch.setattr("lmcache.v1.mp_coordinator.http_apis.instances_api.time", clock)
    monkeypatch.setattr("lmcache.v1.mp_coordinator.views.instance_registry.time", clock)
    config = MPCoordinatorConfig(
        health_check_interval=0.05,
        instance_timeout=0.3,
        eviction_check_interval=0.0,
    )
    with TestClient(create_app(config)) as client:
        _register(client, "a")
        _register(client, "idle")
        now += 0.2
        assert client.put("/instances/a/heartbeat").status_code == 200
        now += 0.2

        deadline = time.monotonic() + 10.0
        while time.monotonic() < deadline and "idle" in _instance_ids(client):
            time.sleep(0.05)

        assert _instance_ids(client) == {"a"}


def _store_batch(instance_id: str, seq: int, tier: str, backend: str, h: str) -> dict:
    return {
        "instance_id": instance_id,
        "incarnation": 1,
        "seq": seq,
        "event_type": "store",
        "tier": tier,
        "backend": backend,
        "entries": [
            {
                "key": {
                    "chunk_hash_hex": h,
                    "model_name": "m",
                    "kv_rank": 0,
                    "cache_salt": "user-a",
                },
                "size_bytes": 1000,
            }
        ],
    }


def _total_gb(client: TestClient, tier: str) -> float:
    return client.get("/quota", params={"tier": tier}).json()["total_gb"]


def test_reaped_instance_loses_its_l1_usage_but_not_its_l2():
    """The health loop hands each reaped instance to the ingest gate, so
    every consumer fences it: its L1 was that process's memory, while its
    L2 sits on storage the fleet shares."""
    config = MPCoordinatorConfig(
        health_check_interval=0.05,
        instance_timeout=0.1,
        eviction_check_interval=0.0,
    )
    with TestClient(create_app(config)) as client:
        _register(client, "node-a")
        client.post(
            "/events",
            json={
                "batches": [
                    _store_batch("node-a", 1, "l1", "dram", "aa"),
                    _store_batch("node-a", 2, "l2", "fs", "bb"),
                ]
            },
        )
        assert _total_gb(client, "l1") > 0.0

        deadline = time.monotonic() + 10.0
        while time.monotonic() < deadline and _total_gb(client, "l1") > 0.0:
            time.sleep(0.05)

        assert _total_gb(client, "l1") == 0.0
        assert not client.get("/instances").json()["instances"]
        # L2 bytes outlive the reporter and leave only via DELETE events.
        assert _total_gb(client, "l2") > 0.0


def test_reaped_instance_drops_its_capacity_declaration():
    """A heartbeat timeout forgets the instance's capacity declaration, as
    ``DELETE /instances`` does, so a crashed server leaves the fleet
    memory view."""
    config = MPCoordinatorConfig(
        health_check_interval=0.05,
        instance_timeout=0.5,
        eviction_check_interval=0.0,
    )
    with TestClient(create_app(config)) as client:
        client.post(
            "/instances",
            json={"instance_id": "node-a", "ip": "127.0.0.1", "http_port": 8080},
        )
        client.post(
            "/events",
            json={
                "batches": [
                    {
                        "instance_id": "node-a",
                        "incarnation": 1,
                        "seq": 1,
                        "event_type": "config",
                        "tier": "l1",
                        "backend": "dram",
                        "entries": [],
                        "capacity_bytes": 1 << 30,
                        "capacity_revision": 1,
                    }
                ]
            },
        )
        assert client.get("/instances/node-a/usage").json()["declared_capacity"]

        deadline = time.monotonic() + 10.0
        while (
            time.monotonic() < deadline and client.get("/instances").json()["instances"]
        ):
            time.sleep(0.05)

        assert not client.get("/instances").json()["instances"]
        assert client.get("/instances/node-a/usage").status_code == 404


def test_late_l1_events_after_deregistration_are_dropped():
    config = MPCoordinatorConfig(health_check_interval=0.0, eviction_check_interval=0.0)
    with TestClient(create_app(config)) as client:
        _register(client)
        client.post(
            "/events", json={"batches": [_store_batch("node-a", 1, "l1", "dram", "aa")]}
        )
        client.delete("/instances/node-a")

        late = _store_batch("node-a", 2, "l1", "dram", "bb")
        assert client.post("/events", json={"batches": [late]}).json()["stale"] == 1
        assert _total_gb(client, "l1") == 0.0

        _register(client)
        again = _store_batch("node-a", 3, "l1", "dram", "cc")
        assert client.post("/events", json={"batches": [again]}).json()["applied"] == 1


def test_restored_instance_that_never_returns_loses_its_l1(tmp_path):
    config = MPCoordinatorConfig(
        checkpoint_path=str(tmp_path / "checkpoint"),
        checkpoint_interval=0.0,
        health_check_interval=0.05,
        instance_timeout=0.5,
        eviction_check_interval=0.0,
    )
    with TestClient(create_app(config)) as client:
        _register(client)
        client.post(
            "/events",
            json={
                "batches": [
                    _store_batch("node-a", 1, "l1", "dram", "aa"),
                    _store_batch("node-a", 2, "l2", "fs", "bb"),
                ]
            },
        )

    with TestClient(create_app(config)) as client:
        assert _total_gb(client, "l1") > 0.0
        deadline = time.monotonic() + 10.0
        while time.monotonic() < deadline and _total_gb(client, "l1") > 0.0:
            time.sleep(0.05)

        assert _total_gb(client, "l1") == 0.0
        assert _total_gb(client, "l2") > 0.0


def test_restored_instance_that_re_registers_keeps_its_l1(tmp_path):
    config = MPCoordinatorConfig(
        checkpoint_path=str(tmp_path / "checkpoint"),
        checkpoint_interval=0.0,
        health_check_interval=0.05,
        instance_timeout=1.0,
        eviction_check_interval=0.0,
    )
    with TestClient(create_app(config)) as client:
        _register(client)
        client.post(
            "/events", json={"batches": [_store_batch("node-a", 1, "l1", "dram", "aa")]}
        )

    with TestClient(create_app(config)) as client:
        _register(client)
        time.sleep(0.6)
        client.put("/instances/node-a/heartbeat")
        time.sleep(0.7)

        assert _total_gb(client, "l1") > 0.0


# -- The event loop during a fence ---------------------------------------------
#
# A fence of a large instance lasts seconds. These tests make it last until
# they end it, and ask for ``/healthz`` meanwhile: the coordinator must
# answer, or it sees the other instances as dead and Kubernetes restarts it.


class _FenceInProgress:
    """Makes the key directory's fence last until the test ends it."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.started = threading.Event()
        self._end = threading.Event()
        self._ended = threading.Event()
        self._ended_by_the_test = False
        fence_instance = KeyDirectory.fence_instance

        def slow_fence(directory: KeyDirectory, instance_id: str) -> None:
            self.started.set()
            # Not forever: a coordinator that fences on its event loop
            # answers nothing until this returns.
            if not self._ended.is_set():
                self._ended_by_the_test = self._end.wait(timeout=3)
                self._ended.set()
            fence_instance(directory, instance_id)

        monkeypatch.setattr(KeyDirectory, "fence_instance", slow_fence)

    def end(self) -> bool:
        """End the fence; return whether it lasted until now."""
        self._end.set()
        assert self._ended.wait(timeout=10)
        return self._ended_by_the_test


def test_the_coordinator_answers_while_the_health_loop_fences_an_instance(
    monkeypatch: pytest.MonkeyPatch,
):
    fence = _FenceInProgress(monkeypatch)
    config = MPCoordinatorConfig(
        health_check_interval=0.05,
        instance_timeout=0.1,
        eviction_check_interval=0.0,
    )
    with TestClient(create_app(config)) as client:
        _register(client, "node-a")
        client.post(
            "/events", json={"batches": [_store_batch("node-a", 1, "l1", "dram", "aa")]}
        )
        assert fence.started.wait(timeout=10), "the health loop fenced node-a"

        assert client.get("/healthz").status_code == 200
        _register(client, "node-b")
        assert client.put("/instances/node-b/heartbeat").status_code == 200

        assert fence.end(), "the coordinator answered during the fence"
        deadline = time.monotonic() + 10.0
        while time.monotonic() < deadline and _total_gb(client, "l1") > 0.0:
            time.sleep(0.05)
        assert _total_gb(client, "l1") == 0.0


def test_the_coordinator_answers_while_a_deregistration_fences_an_instance(
    monkeypatch: pytest.MonkeyPatch,
):
    fence = _FenceInProgress(monkeypatch)
    config = MPCoordinatorConfig(health_check_interval=0.0, eviction_check_interval=0.0)
    with TestClient(create_app(config)) as client:
        _register(client, "node-a")
        client.post(
            "/events", json={"batches": [_store_batch("node-a", 1, "l1", "dram", "aa")]}
        )
        responses: list[int] = []
        deregistering = threading.Thread(
            target=lambda: responses.append(
                client.delete("/instances/node-a").status_code
            ),
            daemon=True,
        )
        deregistering.start()
        assert fence.started.wait(timeout=10)

        assert client.get("/healthz").status_code == 200
        assert responses == [], "the deregistration answers after the fence"
        assert fence.end(), "the coordinator answered during the fence"
        deregistering.join(timeout=10)

        assert responses == [204]
        assert _total_gb(client, "l1") == 0.0


def test_an_instance_that_registers_during_its_fence_is_taken_back(
    monkeypatch: pytest.MonkeyPatch,
):
    """A slow instance is dropped, and registers again before the fence of
    its old state has ended. The registration answers after the fence, and
    the L1 batches the instance then sends are applied."""
    fence = _FenceInProgress(monkeypatch)
    config = MPCoordinatorConfig(health_check_interval=0.0, eviction_check_interval=0.0)
    with TestClient(create_app(config)) as client:
        _register(client, "node-a")
        client.post(
            "/events", json={"batches": [_store_batch("node-a", 1, "l1", "dram", "aa")]}
        )
        deregistering = threading.Thread(
            target=lambda: client.delete("/instances/node-a"), daemon=True
        )
        deregistering.start()
        assert fence.started.wait(timeout=10)
        registering = threading.Thread(
            target=lambda: _register(client, "node-a"), daemon=True
        )
        registering.start()
        registering.join(timeout=0.2)
        assert registering.is_alive(), "registered before the fence ended"

        fence.end()
        deregistering.join(timeout=10)
        registering.join(timeout=10)

        assert _instance_ids(client) == {"node-a"}
        assert _total_gb(client, "l1") == 0.0
        applied = client.post(
            "/events", json={"batches": [_store_batch("node-a", 2, "l1", "dram", "bb")]}
        ).json()
        assert applied["applied"] == 1
        assert _total_gb(client, "l1") > 0.0
