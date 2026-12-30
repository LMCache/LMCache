# SPDX-License-Identifier: Apache-2.0
"""OrchestratorGdrL2Adapter against a real orchestrator process and a fake
transfer channel that copies between byte buffers."""

# Standard
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Callable, TypeVar
from unittest.mock import patch
import ctypes
import time

# Third Party
import pytest
import torch

# First Party
from lmcache.v1.common.transfer_channel.api import (
    TransferChannelAddress,
    TransferChannelTransferResult,
)
from lmcache.v1.distributed.api import (
    MemoryLayoutDesc,
    MemoryResidency,
    MemorySegment,
    MemoryTags,
    ObjectKey,
    ObjectKeyIdentity,
)
from lmcache.v1.distributed.l2_adapters import (
    orchestrator_gdr_l2_adapter as adapter_mod,
)
from lmcache.v1.distributed.l2_adapters.orchestrator_gdr_l2_adapter import (
    ROLE_BORROW,
    ROLE_STORE,
    OrchestratorGdrL2Adapter,
    OrchestratorGdrL2AdapterConfig,
)
from lmcache.v1.distributed.memory_manager import ShadowL1MemoryManager
from lmcache.v1.memory_management import BorrowedMemoryObj
from lmcache.v1.memory_orchestrator import memory_node
from lmcache.v1.memory_orchestrator.client import MemoryOrchestratorClient
from lmcache.v1.memory_orchestrator.memory_node import MemoryNode, MemoryNodeConfig
from tests.v1.memory_orchestrator.harness import (
    REGION_ID,
    Orchestrator,
    running_orchestrator,
)

ALIGN = 4096
CAPACITY = 64 * ALIGN
L1_BYTES = 16 * ALIGN
GPU_BYTES = 8 * ALIGN
LAYOUT = MemoryLayoutDesc(shapes=[torch.Size((2, 2048))], dtypes=[torch.bfloat16])
OBJ_BYTES = 2 * 2048 * 2
NODE_URL = "memory-node:7800"
WAIT_S = 10.0

_T = TypeVar("_T")


def _key(name: str) -> ObjectKey:
    return ObjectKey(
        identity=ObjectKeyIdentity(
            chunk_hash=name.encode(), model_name="model", kv_rank=0
        )
    )


class _LocalObj:
    """The part of a local L1 object a store reads: layout and L1 offset."""

    def __init__(self, shm_offset: int) -> None:
        self.shm_offset = shm_offset

    def get_shapes(self) -> list[torch.Size]:
        return LAYOUT.shapes

    def get_dtypes(self) -> list[torch.dtype]:
        return LAYOUT.dtypes


class _FakeChannel:
    """Transfer channel context and client in one: the remote region, the
    local L1 and the registered local regions are byte buffers, and a
    transfer is a copy that finishes at once."""

    def __init__(self, align: int = ALIGN) -> None:
        self.align = align
        self.region = bytearray(CAPACITY)
        self.l1 = bytearray(L1_BYTES)
        self.local_regions: dict[int, bytearray] = {}
        self.reads: list[int] = []
        self.removed: list[str] = []
        self.fail_writes = False

    @property
    def align_bytes(self) -> int:
        return self.align

    def get_transfer_channel_client(self, url: str) -> "_FakeChannel":
        assert url == NODE_URL
        return self

    def remove_transfer_channel_client(self, url: str) -> None:
        self.removed.append(url)

    def get_transfer_channel_address(
        self, extents: list[tuple[int, int]], region: int | None = None
    ) -> list[TransferChannelAddress]:
        return [TransferChannelAddress(offset=o, size=s) for o, s in extents]

    def submit_read(
        self,
        local: list[TransferChannelAddress],
        remote: list[TransferChannelAddress],
        local_region: int | None = None,
    ) -> int:
        assert local_region is not None
        target = self.local_regions[local_region]
        for dst, src in zip(local, remote, strict=True):
            assert src.offset % self.align == 0
            target[dst.offset : dst.offset + dst.size] = self.region[
                src.offset : src.offset + src.size
            ]
        self.reads.append(len(local))
        return len(self.reads)

    def submit_write(
        self,
        local: list[TransferChannelAddress],
        remote: list[TransferChannelAddress],
    ) -> int:
        if not self.fail_writes:
            for src, dst in zip(local, remote, strict=True):
                assert dst.offset % self.align == 0
                self.region[dst.offset : dst.offset + dst.size] = self.l1[
                    src.offset : src.offset + src.size
                ]
        self._last_write = len(local)
        return 1

    def query_status(self, task_id: int) -> TransferChannelTransferResult:
        ok = not self.fail_writes
        size = self._last_write if task_id == 1 and hasattr(self, "_last_write") else 1
        return TransferChannelTransferResult(True, [ok] * size)

    def cancel(self, task_id: int) -> bool:
        return True


@pytest.fixture()
def orchestrator(tmp_path: Path) -> Iterator[Orchestrator]:
    with running_orchestrator(
        tmp_path / "state",
        capacity_bytes=CAPACITY,
        alignment_bytes=ALIGN,
        log_path=tmp_path / "orchestrator.log",
    ) as running:
        yield running


def _config(orchestrator: Orchestrator, role: str, **kwargs: Any):
    return OrchestratorGdrL2AdapterConfig(
        orchestrator.endpoint,
        REGION_ID,
        NODE_URL,
        f"server-a-{role}",
        role=role,
        **kwargs,
    )


@contextmanager
def _adapter(
    orchestrator: Orchestrator, channel: _FakeChannel, role: str, **kwargs: Any
) -> Iterator[OrchestratorGdrL2Adapter]:
    with patch.object(
        adapter_mod, "get_transfer_channel_context", return_value=channel
    ):
        adapter = OrchestratorGdrL2Adapter(_config(orchestrator, role, **kwargs))
    try:
        yield adapter
    finally:
        adapter.close()


def _wait(poll: Callable[[], _T | None]) -> _T:
    deadline = time.monotonic() + WAIT_S
    while time.monotonic() < deadline:
        result = poll()
        if result is not None:
            return result
        time.sleep(0.005)
    raise AssertionError(f"no result within {WAIT_S}s")


def _wait_until(condition: Callable[[], bool]) -> None:
    _wait(lambda: True if condition() else None)


def _store(adapter: OrchestratorGdrL2Adapter, keys, objects):
    task_id = adapter.submit_store_task(keys, objects)
    return _wait(lambda: adapter.pop_completed_store_tasks().get(task_id))


def _lookup(adapter: OrchestratorGdrL2Adapter, keys) -> list[bool]:
    task_id = adapter.submit_lookup_and_lock_task(keys, {})
    bitmap = _wait(lambda: adapter.query_lookup_and_lock_result(task_id))
    return [bitmap.test(i) for i in range(len(keys))]


def _load(adapter: OrchestratorGdrL2Adapter, keys) -> tuple[list[bool], list[Any]]:
    _, placeholders = ShadowL1MemoryManager().allocate(LAYOUT, len(keys))
    task_id = adapter.submit_load_task(keys, placeholders)
    bitmap = adapter.query_load_result(task_id)
    assert bitmap is not None
    return [bitmap.test(i) for i in range(len(keys))], placeholders


def _usage(orchestrator: Orchestrator):
    client = MemoryOrchestratorClient(orchestrator.endpoint, REGION_ID, "probe")
    try:
        client.describe_region()
        # Usage needs a registered client.
        client.register(
            layout_fingerprint=client.describe_region().layout_fingerprint,
            mapped_bytes=CAPACITY,
            visibility_mode="coherent",
        )
        return client.usage()
    finally:
        client.close()


def _fill(channel: _FakeChannel, count: int) -> list[_LocalObj]:
    """Put ``count`` distinct objects into the fake local L1."""
    objects = []
    for i in range(count):
        offset = i * OBJ_BYTES
        channel.l1[offset : offset + OBJ_BYTES] = bytes([i + 1]) * OBJ_BYTES
        objects.append(_LocalObj(offset))
    return objects


def test_store_then_borrow_reads_the_stored_bytes(orchestrator: Orchestrator) -> None:
    channel = _FakeChannel()
    keys = [_key("a"), _key("b")]
    with (
        _adapter(orchestrator, channel, ROLE_STORE) as store,
        _adapter(orchestrator, channel, ROLE_BORROW) as borrow,
    ):
        result = _store(store, keys, _fill(channel, 2))
        assert result.is_successful()
        assert result.bytes_transferred() == 2 * OBJ_BYTES

        assert _lookup(borrow, keys + [_key("missing")]) == [True, True, False]
        bound, placeholders = _load(borrow, keys)
        assert bound == [True, True]
        assert borrow.get_local_borrow_count() == 2
        assert all(obj.is_valid() and obj.is_remote for obj in placeholders)
        assert placeholders[0].source == placeholders[1].source
        # The unlock after a load releases nothing: the leases are bound.
        borrow.submit_unlock(keys)

        channel.local_regions[7] = bytearray(GPU_BYTES)
        read = placeholders[0].read_many(
            7, [(placeholders[0], 0), (placeholders[1], OBJ_BYTES)]
        )
        assert read.is_finished() and read.succeeded()
        # One submit for both objects of the region.
        assert channel.reads == [2]
        staged = channel.local_regions[7]
        assert staged[:OBJ_BYTES] == bytes([1]) * OBJ_BYTES
        assert staged[OBJ_BYTES : 2 * OBJ_BYTES] == bytes([2]) * OBJ_BYTES
        assert _usage(orchestrator).read_leases == 2

        for obj in placeholders:
            obj.release()
        assert borrow.get_local_borrow_count() == 0
        _wait_until(lambda: _usage(orchestrator).read_leases == 0)


def test_store_of_a_committed_key_writes_nothing(orchestrator: Orchestrator) -> None:
    channel = _FakeChannel()
    with _adapter(orchestrator, channel, ROLE_STORE) as store:
        objects = _fill(channel, 1)
        assert _store(store, [_key("a")], objects).bytes_transferred() == OBJ_BYTES
        again = _store(store, [_key("a")], objects)
        assert again.is_successful()
        assert again.bytes_transferred() == 0


def test_failed_write_aborts_and_the_key_stays_a_miss(
    orchestrator: Orchestrator,
) -> None:
    channel = _FakeChannel()
    with (
        _adapter(orchestrator, channel, ROLE_STORE) as store,
        _adapter(orchestrator, channel, ROLE_BORROW) as borrow,
    ):
        channel.fail_writes = True
        assert not _store(store, [_key("a")], _fill(channel, 1)).is_successful()
        assert _lookup(borrow, [_key("a")]) == [False]
        usage = _usage(orchestrator)
        assert (usage.writing, usage.valid, usage.consumed) == (0, 0, 1)


def test_unlock_releases_a_reservation_that_was_not_loaded(
    orchestrator: Orchestrator,
) -> None:
    channel = _FakeChannel()
    with (
        _adapter(orchestrator, channel, ROLE_STORE) as store,
        _adapter(orchestrator, channel, ROLE_BORROW) as borrow,
    ):
        _store(store, [_key("a")], _fill(channel, 1))
        assert _lookup(borrow, [_key("a")]) == [True]
        assert _usage(orchestrator).read_leases == 1
        borrow.submit_unlock([_key("a")])
        _wait_until(lambda: _usage(orchestrator).read_leases == 0)
        # Nothing is left to bind.
        assert _load(borrow, [_key("a")])[0] == [False]


def test_released_object_refuses_a_read(orchestrator: Orchestrator) -> None:
    channel = _FakeChannel()
    with (
        _adapter(orchestrator, channel, ROLE_STORE) as store,
        _adapter(orchestrator, channel, ROLE_BORROW) as borrow,
    ):
        _store(store, [_key("a")], _fill(channel, 1))
        _lookup(borrow, [_key("a")])
        _, (obj,) = _load(borrow, [_key("a")])
        obj.release()
        channel.local_regions[7] = bytearray(GPU_BYTES)
        read = obj.read_many(7, [(obj, 0)])
        assert read.is_finished() and not read.succeeded()
        assert channel.reads == []


def test_close_refuses_while_an_object_is_borrowed(orchestrator: Orchestrator) -> None:
    channel = _FakeChannel()
    with (
        _adapter(orchestrator, channel, ROLE_STORE) as store,
        _adapter(orchestrator, channel, ROLE_BORROW) as borrow,
    ):
        _store(store, [_key("a")], _fill(channel, 1))
        _lookup(borrow, [_key("a")])
        _, (obj,) = _load(borrow, [_key("a")])
        with pytest.raises(RuntimeError, match="live borrowed objects"):
            borrow.close()
        obj.release()
    assert channel.removed == [NODE_URL, NODE_URL]


def test_close_releases_unbound_reservations(orchestrator: Orchestrator) -> None:
    channel = _FakeChannel()
    with _adapter(orchestrator, channel, ROLE_STORE) as store:
        _store(store, [_key("a")], _fill(channel, 1))
        with _adapter(orchestrator, channel, ROLE_BORROW) as borrow:
            assert _lookup(borrow, [_key("a")]) == [True]
        assert _usage(orchestrator).read_leases == 0


def test_roles_split_the_work(orchestrator: Orchestrator) -> None:
    channel = _FakeChannel()
    with (
        _adapter(orchestrator, channel, ROLE_STORE) as store,
        _adapter(orchestrator, channel, ROLE_BORROW) as borrow,
    ):
        # The borrow role writes nothing.
        result = _store(borrow, [_key("a")], _fill(channel, 1))
        assert result.is_successful() and result.bytes_transferred() == 0
        _store(store, [_key("b")], _fill(channel, 1))
        # The store role answers no lookup.
        assert _lookup(store, [_key("b")]) == [False]
        assert _lookup(borrow, [_key("a")]) == [False]
        assert _usage(orchestrator).read_leases == 0


def test_tags_follow_the_role(orchestrator: Orchestrator) -> None:
    borrow = _config(orchestrator, ROLE_BORROW)
    store = _config(orchestrator, ROLE_STORE)
    assert borrow.get_wanted_l1_memory_tags() == (
        MemoryTags(MemorySegment.DRAM, MemoryResidency.SHADOW),
    )
    assert store.get_wanted_l1_memory_tags() == (
        MemoryTags(MemorySegment.DRAM, MemoryResidency.LOCAL),
    )


def test_config_rejects_bad_values() -> None:
    with pytest.raises(ValueError, match="role"):
        OrchestratorGdrL2AdapterConfig("o:1", "r", "n:1", "c", role="both")
    with pytest.raises(ValueError, match="lease_ttl_s"):
        OrchestratorGdrL2AdapterConfig(
            "o:1", "r", "n:1", "c", lease_ttl_s=5.0, load_timeout_s=5.0
        )
    with pytest.raises(ValueError, match="Invalid orchestrator_gdr config"):
        OrchestratorGdrL2AdapterConfig.from_dict({"region_id": "r"})
    config = OrchestratorGdrL2AdapterConfig.from_dict(
        {
            "orchestrator_url": "o:1",
            "region_id": "r",
            "memory_node_url": "n:1",
            "client_id": "c",
            "role": "store",
            "transfer_listen_url": "0.0.0.0:7600",
        }
    )
    assert config.role == ROLE_STORE
    assert config.transfer_advertise_url == "0.0.0.0:7600"


def test_alignment_mismatch_is_refused(orchestrator: Orchestrator) -> None:
    channel = _FakeChannel(align=2 * ALIGN)
    with (
        patch.object(adapter_mod, "get_transfer_channel_context", return_value=channel),
        pytest.raises(ValueError, match="alignment"),
    ):
        OrchestratorGdrL2Adapter(_config(orchestrator, ROLE_BORROW))


def test_borrow_role_needs_an_existing_transfer_channel(
    orchestrator: Orchestrator,
) -> None:
    with (
        patch.object(
            adapter_mod, "get_transfer_channel_context", side_effect=RuntimeError
        ),
        pytest.raises(RuntimeError, match="needs a transfer channel"),
    ):
        OrchestratorGdrL2Adapter(_config(orchestrator, ROLE_BORROW))


def test_memory_node_registers_the_whole_region(orchestrator: Orchestrator) -> None:
    config = MemoryNodeConfig(
        orchestrator_url=orchestrator.endpoint,
        region_id=REGION_ID,
        listen_url="127.0.0.1:0",
        advertise_url=NODE_URL,
    )
    contract = memory_node.describe_region(config)
    assert (contract.capacity_bytes, contract.alignment_bytes) == (CAPACITY, ALIGN)

    registered: dict[str, Any] = {}

    class _Context:
        closed = False

        def get_num_connected_clients(self) -> int:
            return 0

        def close(self) -> None:
            self.closed = True

    def create(engine, l1_memory_desc, listen_url, advertise_url):
        registered.update(
            engine=engine, desc=l1_memory_desc, listen=listen_url, adv=advertise_url
        )
        return _Context()

    with patch.object(memory_node, "create_transfer_channel_context", create):
        node = MemoryNode(config, contract)
    desc = registered["desc"]
    assert (desc.size, desc.align_bytes) == (CAPACITY, ALIGN)
    assert (registered["engine"], registered["adv"]) == ("nixl", NODE_URL)
    # The registered address is the mapping: its first and last bytes are
    # writable.
    view = (ctypes.c_char * CAPACITY).from_address(desc.ptr)
    view[0] = b"\x01"
    view[CAPACITY - 1] = b"\x02"
    assert (view[0], view[CAPACITY - 1]) == (b"\x01", b"\x02")
    del view
    assert node.num_connected_clients == 0
    node.close()
    node.close()
    assert node.num_connected_clients == 0


def test_bound_object_is_a_borrowed_placeholder(orchestrator: Orchestrator) -> None:
    channel = _FakeChannel()
    with (
        _adapter(orchestrator, channel, ROLE_STORE) as store,
        _adapter(orchestrator, channel, ROLE_BORROW) as borrow,
    ):
        _store(store, [_key("a")], _fill(channel, 1))
        _lookup(borrow, [_key("a")])
        _, (obj,) = _load(borrow, [_key("a")])
        assert isinstance(obj, BorrowedMemoryObj)
        # The extent offset is the transfer address, aligned in the region.
        assert obj.meta.address % ALIGN == 0
        assert obj.get_size() == OBJ_BYTES
        obj.release()
