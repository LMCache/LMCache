# SPDX-License-Identifier: Apache-2.0
"""--p2p-load-mode cxl: servers that map one CXL pool borrow each other's KV.

Two storage managers own disjoint slabs of one file-backed pool, each with a
real P2P controller. The coordinator listing and the peer RPC client are
in-process stand-ins; everything between them is the production path.
"""

# Standard
from collections.abc import Callable, Iterator
from concurrent.futures import Future
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import MagicMock
import argparse
import mmap
import time

# Third Party
import pytest
import torch

# First Party
from lmcache.v1.common.memory_management import L1ManagerId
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
from lmcache.v1.distributed.l1_manager import devdax as devdax_mod
from lmcache.v1.distributed.l2_adapters import cxl_peer_l2_adapter as cxl_mod
from lmcache.v1.distributed.l2_adapters import p2p_l2_adapter as p2p_mod
from lmcache.v1.distributed.l2_adapters.cxl_peer_l2_adapter import DevDaxSlab
from lmcache.v1.distributed.storage_manager import StorageManager
from lmcache.v1.multiprocess.config import (
    CoordinatorConfig,
    P2PConfig,
    add_p2p_args,
    parse_args_to_p2p_config,
)
from lmcache.v1.multiprocess.engine_context import MPCacheServerContext
from lmcache.v1.multiprocess.modules import p2p_controller
from lmcache.v1.multiprocess.modules.p2p_controller import P2PController
from lmcache.v1.multiprocess.plugin_modules.shared_devdax_controller import (
    SharedDevDaxController,
)
from lmcache.v1.platform import current_device_spec
from tests.v1.distributed.utils import (
    l1_managers_of,
    record_l1_managers,
    wait_for_prefetch_result,
)

pytestmark = pytest.mark.no_shared_allocator
PAGE = mmap.ALLOCATIONGRANULARITY
LAYOUT = MemoryLayoutDesc(shapes=[torch.Size([PAGE])], dtypes=[torch.uint8])
KEY = ObjectKey(chunk_hash=b"shared-chunk", model_name="cxl", kv_rank=0)
CXL_LOCAL = MemoryTags(MemorySegment.CXL, MemoryResidency.LOCAL)
CXL_SHADOW = MemoryTags(MemorySegment.CXL, MemoryResidency.SHADOW)


def _storage_config(path: str | None, offset: int) -> StorageManagerConfig:
    """One L1 of 4 pages: the Device-DAX slab at offset of the pool, or DRAM
    without a path."""
    return StorageManagerConfig(
        l1_manager_config=L1ManagerConfig(
            memory_config=L1MemoryManagerConfig(
                size_in_bytes=PAGE * 4,
                use_lazy=False,
                align_bytes=PAGE,
                shm_name="",
                devdax_path=path,
                devdax_offset_in_bytes=offset,
            ),
        ),
        eviction_config=EvictionConfig(eviction_policy="noop"),
    )


def _done(value: object) -> Future[object]:
    future: Future[object] = Future()
    future.set_result(value)
    return future


def _peer_rpc(controller: P2PController) -> SimpleNamespace:
    """A borrower's RPC client, answered in process by the peer's controller."""
    return SimpleNamespace(
        p2p_lookup_and_lock=lambda *a: _done(controller.p2p_lookup_and_lock(*a)),
        p2p_query_lookup_results=lambda task_id: _done(
            controller.p2p_query_lookup_results(task_id)
        ),
        p2p_unlock_objects=lambda keys: _done(controller.p2p_unlock_objects(keys)),
        probe=lambda: _done(None),
        close=lambda: None,
    )


class _Cluster(SimpleNamespace):
    owner: StorageManager
    borrower: StorageManager
    controllers: dict[str, P2PController]
    instances: list[dict[str, Any]]
    discover: Callable[[], None]

    def store(self, value: int) -> None:
        """Put a page of value under KEY in the owner's slab."""
        reserved, l1_owners = self.owner.reserve_write([KEY], LAYOUT)
        obj = reserved[KEY]
        assert obj.raw_tensor is not None
        obj.raw_tensor.fill_(value)
        self.owner.finish_write([KEY], l1_owners)

    def borrow(self) -> dict[ObjectKey, L1ManagerId]:
        """Prefetch KEY at the borrower, which must hit; its L1 owners."""
        row = GroupedObjectKeys(keys=[KEY], object_group_id=0, layout_desc=LAYOUT)
        handle = self.borrower.submit_prefetch_task(PrefetchTaskSpec(key_groups=[row]))
        result = wait_for_prefetch_result(self.borrower, handle)
        assert result is not None and result.hit_cells[0].test(0)
        return result.l1_owners


@pytest.fixture
def cluster(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[_Cluster]:
    """An owner and a borrower in one pool, plus a registered server of
    another pool, which nobody may borrow from."""
    path = tmp_path / "pool.bin"
    path.write_bytes(bytes(PAGE * 16))
    # No GPU here: the peer mapping's registration always succeeds.
    monkeypatch.setattr(current_device_spec, "pin_memory", lambda *args: True)
    monkeypatch.setattr(current_device_spec, "unpin_memory", lambda *args: True)
    record_l1_managers(monkeypatch)
    p2p_config = P2PConfig(load_mode="cxl", cxl_pool_id="pool")
    instances: list[dict[str, Any]] = []
    http_client = MagicMock()
    http_client.get.return_value.json.return_value = {"instances": instances}
    polls: list[Callable[[], object]] = []
    controllers: dict[str, P2PController] = {}
    managers: dict[str, StorageManager] = {}

    def register(name: str, slab: DevDaxSlab) -> None:
        # The port number is the position in the listing, plus one.
        instances.append(
            {
                "instance_id": name,
                "ip": "10.0.0.1",
                "mq_port": len(instances) + 1,
                "metadata": slab.to_metadata(),
            }
        )

    def capture_poll(**kwargs: Any) -> MagicMock:
        """Keep each controller's discovery cycle for the test to run."""
        polls.append(kwargs["execute_fn"])
        return MagicMock()

    def connect(url: str, **_: Any) -> SimpleNamespace:
        name = instances[int(url.rsplit(":", 1)[1]) - 1]["instance_id"]
        # Connecting to a server nobody may borrow from succeeds too, so only
        # discovery keeps it out.
        return _peer_rpc(controllers.get(name, controllers["owner"]))

    monkeypatch.setattr(p2p_controller, "create_periodic_thread", capture_poll)
    monkeypatch.setattr(p2p_controller.httpx, "Client", lambda **_: http_client)
    monkeypatch.setattr(p2p_mod, "P2PClient", connect)
    for name, offset in (("owner", PAGE * 8), ("borrower", 0)):
        config = _storage_config(str(path), offset)
        manager = StorageManager(with_shadow_l1(config, MemorySegment.CXL))
        managers[name] = manager
        lender = SharedDevDaxController(
            cast(
                MPCacheServerContext,
                SimpleNamespace(
                    storage_manager=manager, devdax_l1_config=config.l1_manager_config
                ),
            ),
            p2p_config,
            CoordinatorConfig(url="http://coordinator"),
            instance_id=name,
        )
        controllers[name] = lender
        # The server registers what its controller publishes.
        slab = DevDaxSlab.lent_by(config.l1_manager_config, "pool")
        assert lender.discovery_metadata() == slab.to_metadata()
        register(name, slab)
    register("stranger", replace(slab, pool_id="another-pool", offset=PAGE * 12))
    try:
        yield _Cluster(
            **managers,
            controllers=controllers,
            instances=instances,
            discover=lambda: [poll() for poll in polls],
        )
    finally:
        for controller in controllers.values():
            controller.close()
        for manager in managers.values():
            manager.close()


def test_cxl_mode_needs_a_pool_but_no_transfer_endpoint() -> None:
    """--p2p-load-mode cxl turns P2P on without --p2p-advertise-url, and never
    stores into a peer."""
    parser = argparse.ArgumentParser()
    add_p2p_args(parser)
    config = parse_args_to_p2p_config(
        parser.parse_args(["--p2p-load-mode", "cxl", "--p2p-cxl-pool-id", "pool0"])
    )
    assert config.enabled and config.cxl_pool_id == "pool0"
    for unsupported in ({"enable_write": True}, {"advertise_url": "host:1"}):
        with pytest.raises(ValueError, match="excludes"):
            P2PConfig(load_mode="cxl", cxl_pool_id="pool0", **unsupported)
    with pytest.raises(ValueError, match="--p2p-cxl-pool-id"):
        P2PConfig(load_mode="cxl")
    with pytest.raises(ValueError, match="--p2p-cxl-pool-id"):
        P2PConfig(cxl_pool_id="pool0")
    with pytest.raises(ValueError, match="load mode"):
        P2PConfig(load_mode="CXL", cxl_pool_id="pool0")  # type: ignore[arg-type]


def test_cxl_mode_refuses_an_l1_peers_cannot_borrow_from(tmp_path: Path) -> None:
    """Peers can only map a Device-DAX L1, and need a read TTL longer than
    the window a copy gets."""
    (path := tmp_path / "pool.bin").write_bytes(bytes(PAGE * 4))
    config = _storage_config(str(path), 0)
    assert config.l1_manager_config is not None
    config.l1_manager_config.read_ttl_seconds = 5
    p2p_config = P2PConfig(load_mode="cxl", cxl_pool_id="pool")
    for storage_config, needs in (
        (config, "read TTL above"),
        (_storage_config(None, 0), "Device-DAX L1"),
    ):
        manager = StorageManager(storage_config)
        try:
            with pytest.raises(ValueError, match=needs):
                SharedDevDaxController(
                    cast(
                        MPCacheServerContext,
                        SimpleNamespace(
                            storage_manager=manager,
                            devdax_l1_config=storage_config.l1_manager_config,
                        ),
                    ),
                    p2p_config,
                    CoordinatorConfig(url="http://coordinator"),
                    instance_id="server",
                )
        finally:
            manager.close()


def test_context_exposes_the_devdax_l1_config(tmp_path: Path) -> None:
    """The slab comes from the one Device-DAX L1's startup config; the shadow
    L1 next to it does not count, and a DRAM server has none."""
    path = tmp_path / "pool.bin"
    path.write_bytes(bytes(PAGE * 8))
    dax, dram = _storage_config(str(path), PAGE * 4), _storage_config(None, 0)
    for config, expected in ((dax, dax.l1_manager_config), (dram, None)):
        ctx = MPCacheServerContext(with_shadow_l1(config, MemorySegment.CXL))
        try:
            assert ctx.devdax_l1_config == expected
        finally:
            ctx.close()


def test_servers_of_one_pool_borrow_each_others_kv(cluster: _Cluster) -> None:
    """After discovery the borrower reads the owner's chunk through its own
    mapping of the pool, without local capacity, and the owner's read lock is
    held until the borrower's last reader finished."""
    owner, borrower = cluster.owner, cluster.borrower
    cluster.store(37)
    cluster.discover()
    for name, peer in (("owner", "borrower"), ("borrower", "owner")):
        assert cluster.controllers[name].report_status()["p2p_peers"] == [peer]

    used_before = borrower.get_l1_usage()
    l1_owners = cluster.borrow()
    assert borrower.get_l1_usage() == used_before
    read, objects = borrower.unsafe_read([KEY], l1_owners)
    assert read == [KEY]
    view = objects[0]
    view_l1 = borrower.describe_l1_memory()[cast(L1ManagerId, view.get_l1_manager())]
    assert view_l1.memory_tags == CXL_SHADOW
    assert view.tensor is not None and torch.all(view.tensor == 37)
    del view, objects
    (owner_l1,) = [m for m in l1_managers_of(owner) if m.get_memory_tags() == CXL_LOCAL]
    assert not owner_l1.is_key_evictable(KEY)
    borrower.finish_read([KEY], l1_owners=l1_owners)
    deadline = time.monotonic() + 10
    while not owner_l1.is_key_evictable(KEY):
        assert time.monotonic() < deadline, "the owner's lock was not returned"
        time.sleep(0.01)


@pytest.mark.parametrize("new_id", ["owner", "owner-2"])
def test_view_borrowed_before_an_owner_restart_is_not_read(
    cluster: _Cluster, new_id: str
) -> None:
    """The poll that sees the owner's new session ends the views borrowed
    before it, also when the owner came back under another instance id and
    the coordinator still lists the old one. Once their readers finished, the
    next poll reconnects the owner, and a new request for the same key borrows
    afresh."""
    borrower, controller = cluster.borrower, cluster.controllers["borrower"]
    cluster.store(37)
    cluster.discover()
    l1_owners = cluster.borrow()
    assert borrower.unsafe_read([KEY], l1_owners)[0] == [KEY]

    (entry,) = [i for i in cluster.instances if i["instance_id"] == "owner"]
    slab = DevDaxSlab.from_metadata(entry["metadata"])
    assert slab is not None
    metadata = replace(slab, session_id="restarted").to_metadata()
    if new_id == "owner":
        entry["metadata"] = metadata
    else:
        cluster.instances.append(
            {
                **entry,
                "instance_id": new_id,
                "mq_port": len(cluster.instances) + 1,
                "metadata": metadata,
                "registration_time": 1.0,
            }
        )
    cluster.discover()
    assert borrower.unsafe_read([KEY], l1_owners)[0] == []
    assert controller.report_status()["p2p_peers"] == []

    borrower.finish_read([KEY], l1_owners=l1_owners)
    cluster.discover()
    assert controller.report_status()["p2p_peers"] == [new_id]
    l1_owners = cluster.borrow()
    assert borrower.unsafe_read([KEY], l1_owners)[0] == [KEY]
    borrower.finish_read([KEY], l1_owners=l1_owners)


@pytest.mark.parametrize("restarted", [True, False])
def test_new_request_reads_while_an_older_one_holds_a_dead_view(
    cluster: _Cluster, monkeypatch: pytest.MonkeyPatch, restarted: bool
) -> None:
    """A reader that never finished with a view of the old adapter does not
    fail requests that borrow the key after the reconnect, whether the owner
    restarted or was only missing from the listing for a while."""
    monkeypatch.setattr(cxl_mod, "READ_WINDOW_S", 0.0)
    borrower, controller = cluster.borrower, cluster.controllers["borrower"]
    cluster.store(37)
    cluster.discover()
    older = cluster.borrow()
    (entry,) = [i for i in cluster.instances if i["instance_id"] == "owner"]
    address = entry["ip"]
    if restarted:
        slab = DevDaxSlab.from_metadata(entry["metadata"])
        assert slab is not None
        entry["metadata"] = replace(slab, session_id="restarted").to_metadata()
    else:
        entry["ip"] = ""
        while controller.report_status()["p2p_peers"]:
            cluster.discover()
    entry["ip"] = address
    cluster.discover()
    assert controller.report_status()["p2p_peers"] == ["owner"]

    newer = cluster.borrow()
    read, objects = borrower.unsafe_read([KEY], newer)
    assert read == [KEY] and objects[0].tensor is not None
    assert torch.all(objects[0].tensor == 37)
    del objects
    for l1_owners in (older, newer):
        borrower.finish_read([KEY], l1_owners=l1_owners)


def test_lookups_after_the_owner_grows_log_nothing(
    cluster: _Cluster, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """An owner whose Device-DAX L1 grew at runtime still lends its first
    range, and answering a peer's lookup logs nothing."""
    log = MagicMock()
    monkeypatch.setattr(devdax_mod, "logger", log)
    cluster.owner.add_l1_devdax_device(str(tmp_path / "pool.bin"), PAGE * 4, PAGE * 4)
    cluster.store(37)
    cluster.discover()
    for _request in range(3):
        cluster.borrower.finish_read([KEY], l1_owners=cluster.borrow())
    log.warning.assert_not_called()
