# SPDX-License-Identifier: Apache-2.0
"""Tests for departures run off the event loop: the loop stays free while
an instance is fenced, and a registration still follows the departure it
came after."""

# Standard
import asyncio
import threading

# Third Party
import pytest

# First Party
from lmcache.v1.distributed.api import ObjectKey, Tier
from lmcache.v1.mp_coordinator.api import (
    CacheEventBatch,
    CacheEventEntry,
    CacheEventType,
)
from lmcache.v1.mp_coordinator.ingest.event_broadcaster import CacheEventBroadcaster
from lmcache.v1.mp_coordinator.ingest.event_gate import EventGate, IngestResult
from lmcache.v1.mp_coordinator.instance_departures import InstanceDepartures
from lmcache.v1.mp_coordinator.persistence.quiesce import QuiesceLock
from lmcache.v1.mp_coordinator.views.server_config import ServerConfigRegistry


class _SlowFenceConsumer:
    """Consumer whose fence lasts until the test ends it."""

    def __init__(self) -> None:
        self.fence_started = threading.Event()
        self.end_fence = threading.Event()
        self.fenced: list[str] = []
        self.fences_running = 0
        self.most_fences_at_once = 0

    def consume(self, batch: CacheEventBatch) -> None:
        pass

    def fence_instance(self, instance_id: str) -> None:
        self.fences_running += 1
        self.most_fences_at_once = max(self.most_fences_at_once, self.fences_running)
        self.fence_started.set()
        assert self.end_fence.wait(timeout=10), "the test never ended the fence"
        self.fences_running -= 1
        self.fenced.append(instance_id)


class _Coordinator:
    """A gate with one slow consumer, and the departures that use it."""

    def __init__(self) -> None:
        self.consumer = _SlowFenceConsumer()
        self.quiesce = QuiesceLock()
        broadcaster = CacheEventBroadcaster()
        broadcaster.register_consumer(self.consumer)
        self.gate = EventGate(broadcaster, self.quiesce)
        self.server_configs = ServerConfigRegistry()
        self.departures = InstanceDepartures(self.gate, self.server_configs)

    async def fence_has_started(self) -> None:
        """Wait, without holding the event loop, for a fence to start."""
        assert await asyncio.to_thread(self.consumer.fence_started.wait, 5)


def _batch(instance_id: str = "node-a", seq: int = 1) -> CacheEventBatch:
    key = ObjectKey(chunk_hash=b"\x01" * 4, model_name="m", kv_rank=0)
    return CacheEventBatch(
        instance_id=instance_id,
        incarnation=5,
        seq=seq,
        event_type=CacheEventType.STORE,
        tier=Tier.L1,
        backend="dram",
        entries=[CacheEventEntry(key=key.to_encoded_object_key(), size_bytes=1024)],
    )


async def _the_event_loop_runs() -> None:
    """Return only if the event loop takes other work: a blocked loop
    would not get here before the timeout."""
    await asyncio.wait_for(asyncio.sleep(0), timeout=5)


@pytest.mark.asyncio
async def test_a_drop_fences_the_instance_and_forgets_its_declaration():
    coordinator = _Coordinator()
    coordinator.consumer.end_fence.set()
    coordinator.gate.ingest(_batch(seq=1))
    coordinator.server_configs.consume(
        CacheEventBatch(
            instance_id="node-a",
            incarnation=5,
            seq=2,
            event_type=CacheEventType.CONFIG,
            tier=Tier.L1,
            backend="dram",
            entries=[],
            capacity_bytes=1 << 30,
        )
    )
    assert coordinator.server_configs.get("node-a")

    await coordinator.departures.drop("node-a")

    assert coordinator.consumer.fenced == ["node-a"]
    assert coordinator.gate.stats().streams == {}
    assert coordinator.server_configs.get("node-a") == ()


@pytest.mark.asyncio
async def test_the_event_loop_runs_during_a_fence():
    coordinator = _Coordinator()
    coordinator.gate.ingest(_batch())

    dropping = asyncio.create_task(coordinator.departures.drop("node-a"))
    await coordinator.fence_has_started()
    await _the_event_loop_runs()
    assert not dropping.done()
    assert coordinator.consumer.fenced == []

    coordinator.consumer.end_fence.set()
    await asyncio.wait_for(dropping, timeout=5)
    assert coordinator.consumer.fenced == ["node-a"]


@pytest.mark.asyncio
async def test_the_event_loop_runs_while_a_drop_waits_for_a_checkpoint():
    """A checkpoint holds the quiesce for as long as it copies; a drop
    that arrives then waits for it on the worker thread."""
    coordinator = _Coordinator()
    coordinator.consumer.end_fence.set()
    coordinator.gate.ingest(_batch())

    with coordinator.quiesce.quiesced():
        dropping = asyncio.create_task(coordinator.departures.drop("node-a"))
        for _ in range(100):
            await _the_event_loop_runs()
        assert not dropping.done()
        assert coordinator.consumer.fenced == []

    await asyncio.wait_for(dropping, timeout=5)
    assert coordinator.consumer.fenced == ["node-a"]


@pytest.mark.asyncio
async def test_a_registration_waits_for_the_departure_it_came_after():
    """The health loop drops a slow instance, and the instance registers
    again while it is fenced. The registration is applied after the drop:
    applied before it, the drop would leave the instance's L1 batches
    refused as stale for good."""
    coordinator = _Coordinator()
    coordinator.gate.ingest(_batch(seq=1))
    dropping = asyncio.create_task(coordinator.departures.drop("node-a"))
    await coordinator.fence_has_started()

    async def register() -> None:
        await coordinator.departures.wait_until_departed("node-a")
        coordinator.gate.readmit_instance("node-a")

    registering = asyncio.create_task(register())
    for _ in range(100):
        await _the_event_loop_runs()
    assert not registering.done()

    coordinator.consumer.end_fence.set()
    await asyncio.wait_for(asyncio.gather(dropping, registering), timeout=5)
    assert coordinator.gate.ingest(_batch(seq=2)) == IngestResult.ADMITTED


@pytest.mark.asyncio
async def test_a_registration_waits_for_a_drop_asked_for_behind_another():
    """One health pass drops node-a and node-b. node-b registers again
    while node-a is fenced: its registration must wait for its own drop,
    or that drop would fence the instance that just came back."""
    coordinator = _Coordinator()
    coordinator.gate.ingest(_batch("node-a"))
    coordinator.gate.ingest(_batch("node-b"))
    drops = [coordinator.departures.start_drop(i) for i in ("node-a", "node-b")]
    await coordinator.fence_has_started()

    registration = asyncio.create_task(
        coordinator.departures.wait_until_departed("node-b")
    )
    await _the_event_loop_runs()
    assert not registration.done()

    coordinator.consumer.end_fence.set()
    await asyncio.wait_for(registration, timeout=5)
    await asyncio.gather(*drops)
    assert coordinator.consumer.fenced == ["node-a", "node-b"]
    coordinator.gate.readmit_instance("node-b")
    assert coordinator.gate.ingest(_batch("node-b", seq=2)) == IngestResult.ADMITTED


@pytest.mark.asyncio
async def test_a_registration_of_another_instance_does_not_wait():
    coordinator = _Coordinator()
    coordinator.gate.ingest(_batch(seq=1))
    dropping = asyncio.create_task(coordinator.departures.drop("node-a"))
    await coordinator.fence_has_started()

    await asyncio.wait_for(
        coordinator.departures.wait_until_departed("node-b"), timeout=5
    )

    coordinator.consumer.end_fence.set()
    await asyncio.wait_for(dropping, timeout=5)


@pytest.mark.asyncio
async def test_drops_run_one_at_a_time_in_the_order_asked():
    coordinator = _Coordinator()
    drops = [
        asyncio.create_task(coordinator.departures.drop(instance_id))
        for instance_id in ("node-a", "node-b", "node-a")
    ]
    await coordinator.fence_has_started()
    for _ in range(100):
        await _the_event_loop_runs()

    coordinator.consumer.end_fence.set()
    await asyncio.wait_for(asyncio.gather(*drops), timeout=5)

    assert coordinator.consumer.fenced == ["node-a", "node-b", "node-a"]
    assert coordinator.consumer.most_fences_at_once == 1


@pytest.mark.asyncio
async def test_a_drop_goes_on_when_its_caller_is_cancelled():
    """Shutdown cancels the health loop; a fence it started still ends,
    and the shutdown can wait for it before the last checkpoint."""
    coordinator = _Coordinator()
    coordinator.gate.ingest(_batch())
    dropping = asyncio.create_task(coordinator.departures.drop("node-a"))
    await coordinator.fence_has_started()

    dropping.cancel()
    with pytest.raises(asyncio.CancelledError):
        await dropping
    idle = asyncio.create_task(coordinator.departures.wait_until_idle())
    for _ in range(100):
        await _the_event_loop_runs()
    assert not idle.done()

    coordinator.consumer.end_fence.set()
    await asyncio.wait_for(idle, timeout=5)
    assert coordinator.consumer.fenced == ["node-a"]
    assert coordinator.gate.stats().streams == {}


@pytest.mark.asyncio
async def test_wait_until_idle_returns_at_once_with_no_drop():
    await asyncio.wait_for(_Coordinator().departures.wait_until_idle(), timeout=5)
