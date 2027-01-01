# SPDX-License-Identifier: Apache-2.0
"""Tests for the health-check eviction logic and what a reaped
instance takes down with it."""

# Standard
from types import SimpleNamespace
import time

# Third Party
from fastapi.testclient import TestClient
import pytest

# First Party
from lmcache.v1.mp_coordinator.app import create_app
from lmcache.v1.mp_coordinator.config import MPCoordinatorConfig


def _register(
    client: TestClient,
    instance_id: str = "node-a",
    incarnation: int | None = None,
) -> None:
    payload: dict[str, object] = {
        "instance_id": instance_id,
        "ip": "127.0.0.1",
        "http_port": 8080,
    }
    if incarnation is not None:
        payload["incarnation"] = incarnation
    client.post("/instances", json=payload)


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


def _store_batch(
    instance_id: str,
    seq: int,
    tier: str,
    backend: str,
    h: str,
    incarnation: int = 1,
) -> dict:
    return {
        "instance_id": instance_id,
        "incarnation": incarnation,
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


def test_replacement_reregistration_rejects_late_l1_events_from_departed_process():
    """Re-registering a replacement process with a higher incarnation keeps the
    departed process's late L1 events fenced out of the directory."""
    config = MPCoordinatorConfig(health_check_interval=0.0, eviction_check_interval=0.0)
    with TestClient(create_app(config)) as client:
        _register(client, incarnation=100)
        first = _store_batch("node-a", 1, "l1", "dram", "aa", incarnation=100)
        assert client.post("/events", json={"batches": [first]}).json()["applied"] == 1
        client.delete("/instances/node-a")

        # Replacement starts and registers before the departed process's late
        # batch arrives.
        _register(client, incarnation=200)
        late = _store_batch("node-a", 2, "l1", "dram", "bb", incarnation=100)
        assert client.post("/events", json={"batches": [late]}).json()["stale"] == 1
        assert _total_gb(client, "l1") == 0.0

        fresh = _store_batch("node-a", 1, "l1", "dram", "cc", incarnation=200)
        assert client.post("/events", json={"batches": [fresh]}).json()["applied"] == 1
        assert _total_gb(client, "l1") > 0.0


def test_same_incarnation_reregistration_resumes_l1_events():
    """A live process reconnecting with its same incarnation after a departure
    fence resumes emitting L1 events and restores its capacity declaration."""
    config = MPCoordinatorConfig(health_check_interval=0.0, eviction_check_interval=0.0)
    with TestClient(create_app(config)) as client:
        _register(client, incarnation=100)
        first = _store_batch("node-a", 1, "l1", "dram", "aa", incarnation=100)
        config_v1 = {
            "instance_id": "node-a",
            "incarnation": 100,
            "seq": 2,
            "event_type": "config",
            "tier": "l1",
            "backend": "dram",
            "entries": [],
            "capacity_bytes": 1 << 30,
            "capacity_revision": 1,
        }
        assert (
            client.post("/events", json={"batches": [first, config_v1]}).json()[
                "applied"
            ]
            == 2
        )
        assert client.get("/instances/node-a/usage").json()["declared_capacity"]
        client.delete("/instances/node-a")
        assert client.get("/instances/node-a/usage").status_code == 404

        late = _store_batch("node-a", 3, "l1", "dram", "bb", incarnation=100)
        assert client.post("/events", json={"batches": [late]}).json()["stale"] == 1

        _register(client, incarnation=100)
        resumed = _store_batch("node-a", 4, "l1", "dram", "cc", incarnation=100)
        config_v2 = {
            "instance_id": "node-a",
            "incarnation": 100,
            "seq": 5,
            "event_type": "config",
            "tier": "l1",
            "backend": "dram",
            "entries": [],
            "capacity_bytes": 1 << 30,
            "capacity_revision": 2,
        }
        assert (
            client.post("/events", json={"batches": [resumed, config_v2]}).json()[
                "applied"
            ]
            == 2
        )
        assert _total_gb(client, "l1") > 0.0
        usage = client.get("/instances/node-a/usage")
        assert usage.status_code == 200
        assert usage.json()["declared_capacity"]


def test_stale_reregistration_rejected_without_overwriting_membership():
    """A delayed POST /instances from a departed incarnation returns 409 and
    leaves the newer process's endpoint intact in InstanceRegistry."""
    config = MPCoordinatorConfig(health_check_interval=0.0, eviction_check_interval=0.0)
    with TestClient(create_app(config)) as client:
        r1 = client.post(
            "/instances",
            json={
                "instance_id": "node-a",
                "ip": "10.0.0.1",
                "http_port": 8001,
                "mq_port": 9001,
                "incarnation": 100,
            },
        )
        assert r1.status_code == 200
        client.delete("/instances/node-a")

        r2 = client.post(
            "/instances",
            json={
                "instance_id": "node-a",
                "ip": "10.0.0.2",
                "http_port": 8002,
                "mq_port": 9002,
                "incarnation": 200,
            },
        )
        assert r2.status_code == 200

        # Delayed registration from the departed process must not overwrite P2.
        stale = client.post(
            "/instances",
            json={
                "instance_id": "node-a",
                "ip": "10.0.0.1",
                "http_port": 8001,
                "mq_port": 9001,
                "incarnation": 100,
            },
        )
        assert stale.status_code == 409

        instances = client.get("/instances").json()["instances"]
        assert len(instances) == 1
        assert instances[0]["ip"] == "10.0.0.2"
        assert instances[0]["http_port"] == 8002
        assert instances[0]["mq_port"] == 9002


def test_stale_deregistration_does_not_remove_or_fence_replacement():
    """A delayed shutdown DELETE carrying the old incarnation leaves the
    replacement's membership intact and lets its first L1 batches through."""
    config = MPCoordinatorConfig(health_check_interval=0.0, eviction_check_interval=0.0)
    with TestClient(create_app(config)) as client:
        _register(client, incarnation=100)
        first = _store_batch("node-a", 1, "l1", "dram", "aa", incarnation=100)
        assert client.post("/events", json={"batches": [first]}).json()["applied"] == 1

        # Replacement registers before P1's shutdown DELETE arrives.
        r2 = client.post(
            "/instances",
            json={
                "instance_id": "node-a",
                "ip": "10.0.0.2",
                "http_port": 8002,
                "incarnation": 200,
            },
        )
        assert r2.status_code == 200

        # Delayed P1 shutdown DELETE carries incarnation=100.
        stale_del = client.delete("/instances/node-a", params={"incarnation": 100})
        assert stale_del.status_code == 204

        instances = client.get("/instances").json()["instances"]
        assert len(instances) == 1
        assert instances[0]["ip"] == "10.0.0.2"

        # Replacement's first L1 batch is still admitted.
        fresh = _store_batch("node-a", 1, "l1", "dram", "cc", incarnation=200)
        assert client.post("/events", json={"batches": [fresh]}).json()["applied"] == 1
        assert _total_gb(client, "l1") > 0.0


def test_restored_fence_only_replacement_that_never_returns_loses_l1(tmp_path):
    """A replacement registered before checkpointing (with no cursor yet) is
    still tracked for startup cleanup so any L1 batch admitted during the
    grace period is fenced when it never re-registers."""
    config = MPCoordinatorConfig(
        checkpoint_path=str(tmp_path / "checkpoint"),
        checkpoint_interval=0.0,
        health_check_interval=0.05,
        instance_timeout=0.3,
        eviction_check_interval=0.0,
    )
    with TestClient(create_app(config)) as client:
        _register(client, incarnation=100)
        first = _store_batch("node-a", 1, "l1", "dram", "aa", incarnation=100)
        assert client.post("/events", json={"batches": [first]}).json()["applied"] == 1
        client.delete("/instances/node-a", params={"incarnation": 100})
        _register(client, incarnation=200)

    # Restart before incarnation 200 emitted any batch; simulate a queued L1
    # batch arriving during the grace period while neither process returns.
    with TestClient(create_app(config)) as client:
        late_old = _store_batch("node-a", 2, "l1", "dram", "bb", incarnation=100)
        assert client.post("/events", json={"batches": [late_old]}).json()["stale"] == 1

        queued_new = _store_batch("node-a", 1, "l1", "dram", "cc", incarnation=200)
        assert (
            client.post("/events", json={"batches": [queued_new]}).json()["applied"]
            == 1
        )
        assert _total_gb(client, "l1") > 0.0

        deadline = time.monotonic() + 10.0
        while time.monotonic() < deadline and _total_gb(client, "l1") > 0.0:
            time.sleep(0.05)

        assert _total_gb(client, "l1") == 0.0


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
