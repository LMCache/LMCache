# SPDX-License-Identifier: Apache-2.0
"""--p2p-load-mode cxl: servers that map one CXL pool borrow each other's KV.

Two storage managers own disjoint slabs of one file-backed pool, each with a
real P2P controller. The coordinator listing and the peer RPC client are
in-process stand-ins; everything between them is the production path.
"""

# Standard
from collections.abc import Callable, Iterator
from concurrent.futures import Future
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import MagicMock
import argparse
import json
import mmap
import time

# Third Party
import pytest
import torch

# First Party
from lmcache.v1.distributed.api import (
    GroupedObjectKeys,
    MemoryLayoutDesc,
    MemoryResidency,
    MemorySegment,
    MemoryTags,
    ObjectKey,
    PrefetchTaskSpec,
)
from lmcache.v1.distributed.config import (
    EvictionConfig,
    L1ManagerConfig,
    L1MemoryManagerConfig,
    StorageManagerConfig,
    with_shadow_l1,
)
from lmcache.v1.distributed.l1_manager import DevDaxL1Manager
from lmcache.v1.distributed.l2_adapters import p2p_l2_adapter as p2p_mod
from lmcache.v1.distributed.storage_manager import StorageManager, l1_owners_of
from lmcache.v1.multiprocess.config import (
    CoordinatorConfig,
    P2PConfig,
    add_p2p_args,
    parse_args_to_p2p_config,
)
from lmcache.v1.multiprocess.engine_context import MPCacheServerContext
from lmcache.v1.multiprocess.modules import p2p_controller
from lmcache.v1.multiprocess.modules.p2p_controller import (
    P2PController,
    check_p2p_storage_config,
    p2p_registration_metadata,
)

pytestmark = pytest.mark.no_shared_allocator
PAGE = mmap.ALLOCATIONGRANULARITY
LAYOUT = MemoryLayoutDesc(shapes=[torch.Size([PAGE])], dtypes=[torch.uint8])
KEY = ObjectKey(chunk_hash=b"shared-chunk", model_name="cxl", kv_rank=0)
CXL_LOCAL = MemoryTags(MemorySegment.CXL, MemoryResidency.LOCAL)
CXL_SHADOW = MemoryTags(MemorySegment.CXL, MemoryResidency.SHADOW)


def _wait(check: Callable[[], bool]) -> None:
    deadline = time.monotonic() + 10
    while not check():
        if time.monotonic() >= deadline:
            pytest.fail("CXL operation did not complete")
        time.sleep(0.01)


def _storage_config(
    path: str, offset: int, pool_id: str = "pool"
) -> StorageManagerConfig:
    """One Device-DAX L1 owning the 4-page slab at offset of the pool."""
    return StorageManagerConfig(
        l1_manager_config=L1ManagerConfig(
            memory_config=L1MemoryManagerConfig(
                size_in_bytes=PAGE * 4,
                use_lazy=False,
                align_bytes=PAGE,
                shm_name="",
                devdax_path=path,
                cxl_pool_id=pool_id,
                devdax_offset_in_bytes=offset,
            ),
        ),
        eviction_config=EvictionConfig(eviction_policy="noop"),
    )


def _done(value: object) -> Future[object]:
    future: Future[object] = Future()
    future.set_result(value)
    return future


class _Coordinator:
    """The coordinator's instance listing, served to every controller."""

    def __init__(self) -> None:
        self.instances: list[dict[str, Any]] = []

    def register(
        self, instance_id: str, mq_port: int, metadata: dict[str, str]
    ) -> None:
        self.instances.append(
            {
                "instance_id": instance_id,
                "ip": "10.0.0.1",
                "p2p_advertised_url": "",
                "mq_port": mq_port,
                "metadata": metadata,
            }
        )

    def get(self, url: str) -> SimpleNamespace:
        return SimpleNamespace(
            raise_for_status=lambda: None,
            json=lambda: {"instances": self.instances},
        )

    def close(self) -> None:
        pass


class _PeerRpc:
    """A borrower's RPC client, answered in process by the peer's controller."""

    def __init__(self, controller: P2PController) -> None:
        self._controller = controller

    def p2p_lookup_and_lock(
        self, keys: list[ObjectKey], layouts: dict[int, MemoryLayoutDesc]
    ) -> Future[object]:
        return _done(self._controller.p2p_lookup_and_lock(keys, layouts))

    def p2p_query_lookup_results(self, task_id: int) -> Future[object]:
        return _done(self._controller.p2p_query_lookup_results(task_id))

    def p2p_unlock_objects(self, keys: list[ObjectKey]) -> Future[object]:
        return _done(self._controller.p2p_unlock_objects(keys))

    def probe(self) -> Future[object]:
        return _done(None)

    def close(self) -> None:
        pass


class _Cluster(SimpleNamespace):
    owner: StorageManager
    borrower: StorageManager
    controllers: dict[str, P2PController]
    polls: list[Callable[[], object]]

    def discover(self) -> None:
        """Run one discovery cycle on every controller."""
        for poll in self.polls:
            poll()

    def owner_holds_lock(self) -> bool:
        owner_l1 = self.owner.get_l1_manager_by_tags(CXL_LOCAL)
        return not cast(DevDaxL1Manager, owner_l1).is_key_evictable(KEY)


@pytest.fixture
def cluster(tmp_path: Any, monkeypatch: pytest.MonkeyPatch) -> Iterator[_Cluster]:
    """An owner and a borrower in one pool, plus a registered server of
    another pool that nobody may borrow from."""
    path = str(tmp_path / "pool.bin")
    with open(path, "wb") as stream:
        stream.truncate(PAGE * 16)
    p2p_config = P2PConfig(load_mode="cxl")
    coordinator = _Coordinator()
    polls: list[Callable[[], object]] = []
    controllers: dict[str, P2PController] = {}
    monkeypatch.setattr(
        p2p_controller,
        "create_periodic_thread",
        lambda **kwargs: polls.append(kwargs["execute_fn"]) or MagicMock(),
    )
    monkeypatch.setattr(p2p_controller.httpx, "Client", lambda **_: coordinator)
    monkeypatch.setattr(
        p2p_mod,
        "P2PClient",
        lambda url, **_: _PeerRpc(controllers[url.rsplit(":", 1)[1]]),
    )
    managers: dict[str, StorageManager] = {}
    for name, offset, port in (("owner", PAGE * 8, "5001"), ("borrower", 0, "5002")):
        config = _storage_config(path, offset)
        check_p2p_storage_config(p2p_config, config)
        segment = p2p_config.shadow_segment
        assert segment is not None
        manager = StorageManager(with_shadow_l1(config, segment))
        managers[name] = manager
        coordinator.register(
            name, int(port), p2p_registration_metadata(p2p_config, manager)
        )
        controllers[port] = P2PController(
            cast(MPCacheServerContext, SimpleNamespace(storage_manager=manager)),
            p2p_config,
            CoordinatorConfig(url="http://coordinator"),
            instance_id=name,
        )
    stranger = json.loads(next(iter(coordinator.instances[0]["metadata"].values())))
    stranger["pool_id"] = "another-pool"
    coordinator.register("stranger", 5003, {"lmcache.cxl.arena": json.dumps(stranger)})
    try:
        yield _Cluster(
            owner=managers["owner"],
            borrower=managers["borrower"],
            controllers=controllers,
            polls=polls,
        )
    finally:
        for controller in controllers.values():
            controller.close()
        for manager in managers.values():
            manager.close()


def test_cxl_mode_needs_no_transfer_endpoint_and_borrows_into_a_cxl_shadow() -> None:
    """--p2p-load-mode cxl turns P2P on without --p2p-advertise-url, indexes
    borrowed objects in a CXL shadow L1 and never stores into a peer."""
    parser = argparse.ArgumentParser()
    add_p2p_args(parser)
    config = parse_args_to_p2p_config(parser.parse_args(["--p2p-load-mode", "cxl"]))
    assert config.enabled and config.borrows
    assert config.shadow_segment is MemorySegment.CXL
    assert P2PConfig(load_mode="gdr").shadow_segment is MemorySegment.DRAM
    assert P2PConfig().shadow_segment is None
    with pytest.raises(ValueError, match="excludes --enable-p2p-write"):
        P2PConfig(load_mode="cxl", enable_write=True)


def test_cxl_mode_needs_one_l1_that_is_a_shared_slab(tmp_path: Any) -> None:
    """The cxl mode lends from a Device-DAX slab with a pool id; the copying
    modes keep refusing a Device-DAX L1."""
    path = str(tmp_path / "pool.bin")
    with open(path, "wb") as stream:
        stream.truncate(PAGE * 8)
    slab = _storage_config(path, 0)
    plain = _storage_config(path, 0, pool_id="")
    cxl, copying = P2PConfig(load_mode="cxl"), P2PConfig(advertise_url="me:1")
    check_p2p_storage_config(cxl, slab)
    with pytest.raises(ValueError, match="--cxl-pool-id"):
        check_p2p_storage_config(cxl, plain)
    with pytest.raises(ValueError, match="single L1 memory region"):
        check_p2p_storage_config(copying, slab)


def test_a_cxl_server_registers_its_slab(cluster: _Cluster) -> None:
    """The registration metadata names the slab the server owns; a copying
    server registers none."""
    owner_l1 = cast(DevDaxL1Manager, cluster.owner.get_l1_manager_by_tags(CXL_LOCAL))
    metadata = p2p_registration_metadata(P2PConfig(load_mode="cxl"), cluster.owner)
    (value,) = metadata.values()
    assert owner_l1.cxl_arena is not None
    assert json.loads(value) == json.loads(owner_l1.cxl_arena.to_json())
    assert (
        p2p_registration_metadata(P2PConfig(advertise_url="me:1"), cluster.owner) == {}
    )


def test_servers_of_one_pool_borrow_each_others_kv(cluster: _Cluster) -> None:
    """After discovery the borrower reads the owner's chunk through its own
    mapping of the pool, without local capacity, and the owner's read lock is
    held until the borrower's last reader finished."""
    owner, borrower = cluster.owner, cluster.borrower
    reserved = owner.reserve_write([KEY], LAYOUT)
    obj = reserved[KEY]
    assert obj is not None and obj.raw_tensor is not None
    obj.raw_tensor.fill_(37)
    owner.finish_write([KEY], l1_owners_of(reserved))
    del obj

    cluster.discover()
    statuses = {
        name: controller.report_status()
        for name, controller in zip(
            ("owner", "borrower"), cluster.controllers.values(), strict=True
        )
    }
    assert statuses["borrower"]["p2p_peers"] == ["owner"]
    assert statuses["owner"]["p2p_peers"] == ["borrower"]

    used_before = borrower.get_l1_usage()
    handle = borrower.submit_prefetch_task(
        PrefetchTaskSpec(
            key_groups=[
                GroupedObjectKeys(keys=[KEY], object_group_id=0, layout_desc=LAYOUT)
            ],
        )
    )
    assert borrower.wait_prefetch_status(handle, timeout=10)
    result = borrower.query_prefetch_status(handle)
    assert result is not None and result.hit_cells[0].test(0)
    assert borrower.get_l1_usage() == used_before
    with borrower.read_prefetched_results([KEY], result.l1_owners) as objects:
        assert objects is not None
        view = objects[0]
        assert borrower.get_l1_memory_tags(cast(int, view.get_l1_manager())) == (
            CXL_SHADOW
        )
        assert view.tensor is not None and torch.all(view.tensor == 37)
        del view, objects
    assert cluster.owner_holds_lock()
    borrower.finish_read_prefetched([KEY], l1_owners=result.l1_owners)
    _wait(lambda: not cluster.owner_holds_lock())
