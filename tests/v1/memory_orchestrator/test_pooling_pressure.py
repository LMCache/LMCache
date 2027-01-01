# SPDX-License-Identifier: Apache-2.0
"""Online pressure-driven pooling through ASGI routes and file-backed DAX.

Run with RUN_DEVDAX_L1_INTEGRATION=1. The workers use real file mappings
and in-process HTTP routes with a test provider.
"""

# Standard
from collections.abc import Iterator
from concurrent.futures import Future
from contextlib import ExitStack, closing, contextmanager
from pathlib import Path
from time import monotonic
from types import SimpleNamespace
from unittest.mock import Mock
import os
import threading

# Third Party
from fastapi import FastAPI
from fastapi.testclient import TestClient
import httpx
import pytest
import torch

# First Party
from lmcache.v1.distributed.api import MemoryLayoutDesc, Tier
from lmcache.v1.distributed.config import (
    EvictionConfig,
    L1ManagerConfig,
    L1MemoryManagerConfig,
    StorageManagerConfig,
)
from lmcache.v1.distributed.error import L1Error
from lmcache.v1.distributed.storage_manager import StorageManager
from lmcache.v1.memory_orchestrator.pooling import (
    MemoryAllocation,
    MemoryPoolController,
    MemoryPoolProvider,
    ShrinkResult,
)
from lmcache.v1.multiprocess.http_apis.l1_reconfigure_api import router
from lmcache.v1.multiprocess.http_reconfigure import ReconfigureInstanceMiddleware
from tests.v1.distributed.l2_adapters.dax.test_dax_l2_adapter import create_object_key
from tests.v1.distributed.utils import (
    delete_l1_keys,
    l1_managers_of,
    record_l1_managers,
)

pytestmark = pytest.mark.skipif(
    os.environ.get("RUN_DEVDAX_L1_INTEGRATION") != "1",
    reason="set RUN_DEVDAX_L1_INTEGRATION=1",
)
SLOT_BYTES = 4096


@pytest.fixture(autouse=True)
def _record_l1_managers(monkeypatch: pytest.MonkeyPatch) -> None:
    record_l1_managers(monkeypatch)


def _manager(primary: Path) -> StorageManager:
    """Give one worker a private two-slot DAX arena."""
    primary.write_bytes(bytes(2 * SLOT_BYTES))
    return StorageManager(
        StorageManagerConfig(
            l1_manager_config=L1ManagerConfig(
                memory_config=L1MemoryManagerConfig(
                    size_in_bytes=2 * SLOT_BYTES,
                    devdax_path=str(primary),
                    use_lazy=False,
                    shm_name="",
                    align_bytes=SLOT_BYTES,
                )
            ),
            eviction_config=EvictionConfig(eviction_policy="noop"),
        )
    )


@contextmanager
def _client(manager: StorageManager) -> Iterator[httpx.Client]:
    """Expose this worker's hotplug routes with their own instance fence."""
    app = FastAPI()
    app.include_router(router)
    app.add_middleware(ReconfigureInstanceMiddleware)
    app.state.engine = SimpleNamespace(storage_manager=manager)

    # TestClient can use httpx2. Preserve the real route response but let
    # httpx raise the HTTPStatusError the controller handles after a drain.
    def dispatch(request: httpx.Request) -> httpx.Response:
        reply = client.request(
            request.method,
            request.url.path,
            headers=dict(request.headers),
            content=request.content,
        )
        return httpx.Response(
            reply.status_code, headers=dict(reply.headers), content=reply.content
        )

    with (
        TestClient(app) as client,
        httpx.Client(
            base_url="http://worker", transport=httpx.MockTransport(dispatch)
        ) as worker,
    ):
        yield worker


def test_online_capacity_tracks_workload_pressure(tmp_path: Path) -> None:
    """Measured saturation grows capacity; retiring the burst shrinks it online."""
    pooled = tmp_path / "pooled"
    pooled.write_bytes(bytes(4 * SLOT_BYTES))
    manager = _manager(tmp_path / "primary")
    allocation = MemoryAllocation("burst-lease", str(pooled), 0, 4 * SLOT_BYTES)
    pool = Mock(spec=MemoryPoolProvider)
    pool.acquire.return_value = allocation

    def release(allocation_id: str) -> None:
        assert allocation_id == allocation.allocation_id
        assert str(pooled) not in Path("/proc/self/maps").read_text()
        pooled.unlink()

    pool.release.side_effect = release
    stop, sampled_peak = threading.Event(), threading.Event()
    lock = threading.Lock()
    traffic = {"failures": 0, "reads": 0}
    result: Future[None] = Future()

    def workload() -> None:
        """Fill six slots, retire burst keys after observation, and keep reading."""
        layout = MemoryLayoutDesc(
            shapes=[torch.Size([SLOT_BYTES])], dtypes=[torch.uint8]
        )
        keys = [create_object_key(i, model_name="pool-pressure") for i in range(6)]
        (l1,) = l1_managers_of(manager)
        resident, retired = 0, False
        try:
            while not stop.is_set():
                if not retired and resident < len(keys):
                    key = keys[resident]
                    objects, owners = manager.reserve_write([key], layout)
                    if key in objects:
                        tensor = objects[key].raw_tensor
                        assert tensor is not None
                        tensor.fill_(resident + 17)
                        manager.finish_write([key], owners)
                        del tensor, objects
                        resident += 1
                    else:
                        with lock:
                            traffic["failures"] += 1
                for index in range(resident):
                    key = keys[index]
                    error, obj = l1.reserve_read([key])[key]
                    assert error is L1Error.SUCCESS and obj is not None
                    try:
                        assert obj.raw_tensor is not None
                        assert torch.all(obj.raw_tensor == index + 17)
                    finally:
                        l1.finish_read([key])
                    del obj
                if resident:
                    with lock:
                        traffic["reads"] += 1
                # The handshake keeps the pressure peak observable on slow CI.
                if resident == len(keys) and sampled_peak.is_set():
                    assert delete_l1_keys(manager, keys[2:]) == (4, 0)
                    resident, retired = 2, True
                stop.wait(0.005)
        except BaseException as error:
            result.set_exception(error)
        else:
            result.set_result(None)

    worker = threading.Thread(target=workload, daemon=True)
    try:
        with _client(manager) as client:
            controller = MemoryPoolController(pool, client, "pressure-worker", Tier.L1)
            worker.start()
            low_samples = 0
            grow_reads = shrink_reads = None
            capacities: list[int] = []
            deadline = monotonic() + 15
            try:
                while monotonic() < deadline:
                    if result.done():
                        result.result()
                        pytest.fail("workload stopped before the pressure policy")
                    response = client.get("/reconfigure/dax/l1/status")
                    response.raise_for_status()
                    arenas = response.json()["arenas"]
                    used = sum(arena["used_bytes"] for arena in arenas)
                    capacity = sum(arena["size_in_bytes"] for arena in arenas)
                    if not capacities or capacities[-1] != capacity:
                        capacities.append(capacity)
                    with lock:
                        failures, reads = traffic["failures"], traffic["reads"]
                    if used == 6 * SLOT_BYTES:
                        sampled_peak.set()
                    if grow_reads is None and used == capacity and failures:
                        assert reads > 0
                        grow_reads = reads
                        controller.grow("burst", 4 * SLOT_BYTES)
                    elif grow_reads is not None and shrink_reads is None:
                        low_samples = low_samples + 1 if used <= 2 * SLOT_BYTES else 0
                        if sampled_peak.is_set() and low_samples >= 3:
                            assert reads > grow_reads
                            assert controller.shrink("burst") is ShrinkResult.RELEASED
                            shrink_reads = reads
                    elif shrink_reads is not None and reads >= shrink_reads + 10:
                        break
                    stop.wait(0.01)
                else:
                    pytest.fail(
                        "online pressure policy did not grow and shrink in time"
                    )
                assert capacities == [2 * SLOT_BYTES, 6 * SLOT_BYTES, 2 * SLOT_BYTES]
                pool.acquire.assert_called_once()
                pool.release.assert_called_once_with(allocation.allocation_id)
            finally:
                stop.set()
                worker.join(timeout=5)
                assert not worker.is_alive()
                result.result()
    finally:
        # A stuck workload may own backend locks; retain its fixture until exit.
        if not worker.is_alive():
            manager.close()


@pytest.mark.parametrize("lost_reply", [False, True])
def test_exclusive_l1_handoff(tmp_path: Path, lost_reply: bool) -> None:
    """Hand off an arena A -> B -> A, or retain its lease on a lost reply."""
    pooled = tmp_path / "pooled"
    size = 2 * SLOT_BYTES
    pooled.write_bytes(bytes(size))
    lease: MemoryAllocation | None = None

    def acquire(consumer_id: str, request_id: str, size_bytes: int) -> MemoryAllocation:
        nonlocal lease
        assert size_bytes == size
        if lease is not None:
            raise BlockingIOError("range still leased")
        lease = MemoryAllocation(f"{consumer_id}/{request_id}", str(pooled), 0, size)
        return lease

    def release(allocation_id: str) -> None:
        nonlocal lease
        assert lease is not None and lease.allocation_id == allocation_id
        assert str(pooled) not in Path("/proc/self/maps").read_text()
        lease = None

    def lose_confirmation(response: httpx.Response) -> None:
        assert response.status_code == 404
        raise httpx.ReadTimeout("lost remove confirmation")

    pool = Mock(spec=MemoryPoolProvider, acquire=acquire, release=release)
    layout = MemoryLayoutDesc([torch.Size([SLOT_BYTES])], [torch.uint8])
    primary = [create_object_key(i) for i in range(2)]
    burst, extra = create_object_key(2), create_object_key(3)
    with ExitStack() as stack:
        workers: list[tuple[StorageManager, httpx.Client, MemoryPoolController]] = []
        for name in ("a", "b"):
            manager = stack.enter_context(closing(_manager(tmp_path / name)))
            client = stack.enter_context(_client(manager))
            controller = MemoryPoolController(pool, client, name, Tier.L1)
            workers.append((manager, client, controller))
            objects, owners = manager.reserve_write(primary, layout)
            assert len(objects) == 2
            manager.finish_write(primary, owners)

        grants: set[str] = set()
        for turn in range(3):
            (manager, client, controller), (peer, _, waiting) = workers
            (l1,) = l1_managers_of(manager)
            assert manager.reserve_write([burst], layout) == ({}, {})
            grant = controller.grow(str(turn), size)
            assert grant.allocation_id not in grants
            grants.add(grant.allocation_id)
            assert manager.get_l1_usage() == (size, 2 * size)
            assert l1.reserve_read([burst])[burst][0] == L1Error.KEY_NOT_EXIST

            # The last reader retires this temporary key. Leave one spare slot
            # so allocation failure during drain cannot be explained by fullness.
            objects, owners = manager.reserve_write([burst], layout, is_temporary=True)
            tensor = objects[burst].raw_tensor
            assert tensor is not None
            tensor.fill_(turn + 1)
            manager.finish_write([burst], owners)
            del tensor, objects
            error, obj = l1.reserve_read([burst])[burst]
            assert error == L1Error.SUCCESS and obj is not None
            try:
                assert peer.reserve_write([burst], layout) == ({}, {})
                assert controller.shrink(str(turn)) is ShrinkResult.DRAINING
                assert manager.get_l1_usage() == (size + SLOT_BYTES, size)
                assert manager.reserve_write([extra], layout) == ({}, {})
                with pytest.raises(BlockingIOError, match="still leased"):
                    waiting.grow(str(turn + 1), size)
                assert str(pooled) in Path("/proc/self/maps").read_text()
                assert obj.raw_tensor is not None
                assert torch.all(obj.raw_tensor == turn + 1)
            finally:
                l1.finish_read([burst])
            del obj
            # The worker reaps the empty arena. The provider still needs the
            # controller's confirmation before another worker may map it.
            assert str(pooled) not in Path("/proc/self/maps").read_text()
            assert lease == grant
            if lost_reply:
                client.event_hooks["response"].append(lose_confirmation)
                with pytest.raises(httpx.ReadTimeout):
                    controller.shrink(str(turn))
                with pytest.raises(RuntimeError, match="uncertain"):
                    controller.shrink(str(turn))
                with pytest.raises(BlockingIOError, match="still leased"):
                    waiting.grow(str(turn + 1), size)
                return
            assert controller.shrink(str(turn)) is ShrinkResult.RELEASED
            assert lease is None
            workers.reverse()
