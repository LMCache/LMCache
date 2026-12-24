# SPDX-License-Identifier: Apache-2.0
"""Per-key L1 placement, owner completion, and overlapping read contracts."""

# Standard
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any, cast
from unittest.mock import Mock
import dataclasses
import logging
import threading

# Third Party
import msgspec
import pytest
import torch

# First Party
from lmcache.cli.commands.trace._dispatch import ReplayContext, build_default_dispatcher
from lmcache.v1.distributed import pending_fill
from lmcache.v1.distributed.api import (
    L1ManagerId,
    MemoryLayoutDesc,
    MemoryResidency,
    MemorySegment,
    MemoryTags,
    ObjectKey,
)
from lmcache.v1.distributed.config import (
    EvictionConfig,
    L1ManagerConfig,
    L1MemoryManagerConfig,
    StorageManagerConfig,
)
from lmcache.v1.distributed.error import L1Error, L1ReconfigureError
from lmcache.v1.distributed.internal_api import L1ManagerInterface, L1MemoryInfo
from lmcache.v1.distributed.l1_manager.base import BaseL1Manager
from lmcache.v1.distributed.storage_manager import StorageManager
from lmcache.v1.mp_observability.event import Event, EventType
from lmcache.v1.mp_observability.trace import codecs
from lmcache.v1.mp_observability.trace import decorator as trace_decorator
from lmcache.v1.mp_observability.trace.reader import TraceReader
from lmcache.v1.mp_observability.trace.recorder import StorageTraceRecorder
from tests.v1.distributed.utils import (
    ROUND_ROBIN_WRITE_POLICY,
    SCRIPTED_WRITE_POLICY,
    ScriptedWritePolicy,
    delete_l1_keys,
    l1_managers_of,
    record_l1_managers,
    single_row_spec,
)
import lmcache.v1.distributed.storage_manager as storage_manager_module
import lmcache.v1.memory_management as memory_management

LAYOUT = MemoryLayoutDesc(shapes=[torch.Size([1024])], dtypes=[torch.float32])
DRAM_LOCAL = MemoryTags(MemorySegment.DRAM, MemoryResidency.LOCAL)
CXL_LOCAL = MemoryTags(MemorySegment.CXL, MemoryResidency.LOCAL)
# An id no L1 manager in these tests was given.
UNREGISTERED_L1 = L1ManagerId(2**62)
StorageFactory = Callable[..., tuple[StorageManager, tuple[BaseL1Manager, ...]]]


def key(index: int) -> ObjectKey:
    """Return a deterministic test key."""
    return ObjectKey(ObjectKey.IntHash2Bytes(index), "overflow-test", 0)


@pytest.fixture(autouse=True)
def _record_l1_managers(monkeypatch: pytest.MonkeyPatch) -> None:
    record_l1_managers(monkeypatch)


@pytest.fixture
def storage_factory(monkeypatch: pytest.MonkeyPatch) -> Iterator[StorageFactory]:
    """Use real CPU allocators and L1 lifecycle; replace only host pinning."""
    monkeypatch.setattr(
        memory_management,
        "_allocate_cpu_memory",
        lambda size, *args, **kwargs: torch.empty(size, dtype=torch.uint8),
    )
    monkeypatch.setattr(memory_management, "_free_cpu_memory", lambda *a, **k: None)
    stores: list[StorageManager] = []

    def create(
        sizes: tuple[int, ...] = (4096, 4096),
        write_policy: str = "default",
        read_ttls: tuple[int, ...] | None = None,
    ) -> tuple[StorageManager, tuple[BaseL1Manager, ...]]:
        ttls = read_ttls or (300,) * len(sizes)
        configs = [
            L1ManagerConfig(
                L1MemoryManagerConfig(size_in_bytes=size, use_lazy=False, shm_name=""),
                tag="_default" if index == 0 else f"l1-{index}",
                read_ttl_seconds=ttl,
            )
            for index, (size, ttl) in enumerate(zip(sizes, ttls, strict=True))
        ]
        store = StorageManager(
            StorageManagerConfig(
                l1_manager_config=configs[0],
                eviction_config=EvictionConfig("noop"),
                l1_manager_configs=configs,
                write_policy=write_policy,
            )
        )
        stores.append(store)
        managers = tuple(cast(BaseL1Manager, m) for m in l1_managers_of(store))
        return store, managers

    yield create
    for store in reversed(stores):
        store.close()


def _wrap_reserve_write(
    monkeypatch: pytest.MonkeyPatch, managers: tuple[BaseL1Manager, ...]
) -> list[Mock]:
    """Wrap every manager's ``reserve_write`` so calls can be counted."""
    attempts = []
    for manager in managers:
        attempt = Mock(wraps=manager.reserve_write)
        monkeypatch.setattr(manager, "reserve_write", attempt)
        attempts.append(attempt)
    return attempts


@pytest.mark.parametrize(
    "restriction",
    [
        {},
        {"allowed_l1_memory_tags": None},
        {"allowed_l1_memory_tags": frozenset({DRAM_LOCAL})},
    ],
    ids=["omitted", "none", "every_l1_allowed"],
)
def test_default_policy_places_every_key_in_the_first_l1(
    storage_factory: StorageFactory,
    monkeypatch: pytest.MonkeyPatch,
    restriction: dict[str, Any],
) -> None:
    store, (primary, fallback) = storage_factory((8192, 8192))
    _, fallback_attempt = _wrap_reserve_write(monkeypatch, (primary, fallback))
    objects, owners = store.reserve_write([key(1), key(2)], LAYOUT, **restriction)
    assert set(objects) == {key(1), key(2)}
    assert all(o.get_l1_manager() == primary.l1_manager_id for o in objects.values())
    store.finish_write(list(objects), owners)
    assert primary.get_object_state(key(1)) is not None
    assert fallback.get_object_state(key(1)) is None
    fallback_attempt.assert_not_called()


def test_policy_sees_the_request_keys_and_manager_ids_on_every_call(
    storage_factory: StorageFactory, monkeypatch: pytest.MonkeyPatch
) -> None:
    store, managers = storage_factory((8192, 8192), SCRIPTED_WRITE_POLICY)
    calls: list[tuple[list[ObjectKey], list[int]]] = []

    def answer(
        keys: list[ObjectKey], l1_managers: list[L1ManagerInterface]
    ) -> dict[L1ManagerId, list[ObjectKey]]:
        calls.append((list(keys), [m.l1_manager_id for m in l1_managers]))
        return {l1_managers[0].l1_manager_id: keys}

    monkeypatch.setattr(ScriptedWritePolicy, "answer", answer)
    store.reserve_write([key(1)], LAYOUT)
    store.reserve_write([key(2), key(3)], LAYOUT)
    ids = [m.l1_manager_id for m in managers]
    assert calls == [([key(1)], ids), ([key(2), key(3)], ids)]


def test_split_policy_routes_each_key_to_its_selected_l1(
    storage_factory: StorageFactory,
) -> None:
    store, (primary, fallback) = storage_factory((8192, 8192), ROUND_ROBIN_WRITE_POLICY)
    keys = [key(1), key(2), key(3), key(4)]
    objects, owners = store.reserve_write(keys, LAYOUT)
    assert list(objects) == keys
    assert [owners[k] for k in keys] == [
        primary.l1_manager_id,
        fallback.l1_manager_id,
        primary.l1_manager_id,
        fallback.l1_manager_id,
    ]
    store.finish_write(list(objects), owners)
    assert [primary.get_object_state(k) is not None for k in keys] == [
        True,
        False,
        True,
        False,
    ]
    assert [fallback.get_object_state(k) is not None for k in keys] == [
        False,
        True,
        False,
        True,
    ]
    assert primary.get_memory_usage()[0] == fallback.get_memory_usage()[0] == 8192


@pytest.mark.parametrize("completion", ["finish_write", "abort_write"])
@pytest.mark.parametrize(
    ("sizes", "write_policy"),
    [((8192,), "default"), ((8192, 8192), ROUND_ROBIN_WRITE_POLICY)],
    ids=["single_l1", "multi_l1"],
)
def test_returned_owners_complete_or_release_every_reservation(
    storage_factory: StorageFactory,
    sizes: tuple[int, ...],
    write_policy: str,
    completion: str,
) -> None:
    """The owners ``reserve_write`` returns are the ``l1_owners`` completion takes."""
    store, managers = storage_factory(sizes, write_policy)
    by_id = {m.l1_manager_id: m for m in managers}
    keys = [key(1), key(2)]
    objects, owners = store.reserve_write(keys, LAYOUT)
    assert set(objects) == set(owners) == set(keys)
    getattr(store, completion)(keys, owners)
    for k in keys:
        holder = by_id[owners[k]]
        assert (holder.get_object_state(k) is not None) == (
            completion == "finish_write"
        )
    assert all(m.report_status()["write_locked_count"] == 0 for m in managers)
    if completion == "abort_write":
        assert all(m.get_memory_usage()[0] == 0 for m in managers)


@pytest.mark.parametrize("completion", ["finish_write", "abort_write"])
def test_allowed_l1_memory_tags_reserve_only_in_an_allowed_l1(
    storage_factory: StorageFactory,
    monkeypatch: pytest.MonkeyPatch,
    completion: str,
) -> None:
    """Keys go to an allowed L1 although the policy would pick the first L1,
    and the returned owners complete or release them there."""
    store, (dram, cxl) = storage_factory((8192, 8192))
    monkeypatch.setattr(cxl, "get_memory_tags", lambda: CXL_LOCAL)
    keys = [key(1), key(2)]
    objects, owners = store.reserve_write(
        keys, LAYOUT, allowed_l1_memory_tags=frozenset({CXL_LOCAL})
    )
    assert list(objects) == list(owners) == keys
    assert set(owners.values()) == {cxl.l1_manager_id}
    assert dram.get_memory_usage()[0] == 0
    getattr(store, completion)(keys, owners)
    for k in keys:
        assert dram.get_object_state(k) is None
        assert (cxl.get_object_state(k) is not None) == (completion == "finish_write")
    assert all(m.report_status()["write_locked_count"] == 0 for m in (dram, cxl))
    if completion == "abort_write":
        assert cxl.get_memory_usage()[0] == 0


def test_write_policy_chooses_among_the_allowed_l1s_only(
    storage_factory: StorageFactory, monkeypatch: pytest.MonkeyPatch
) -> None:
    store, (dram, cxl, other_dram) = storage_factory(
        (8192, 8192, 8192), SCRIPTED_WRITE_POLICY
    )
    monkeypatch.setattr(cxl, "get_memory_tags", lambda: CXL_LOCAL)
    offered: list[list[L1ManagerId]] = []

    def answer(
        keys: list[ObjectKey], l1_managers: list[L1ManagerInterface]
    ) -> dict[L1ManagerId, list[ObjectKey]]:
        offered.append([m.l1_manager_id for m in l1_managers])
        return {l1_managers[-1].l1_manager_id: keys}

    monkeypatch.setattr(ScriptedWritePolicy, "answer", answer)
    _, owners = store.reserve_write(
        [key(1)], LAYOUT, allowed_l1_memory_tags=frozenset({DRAM_LOCAL})
    )
    # The allowed L1s, still in placement order.
    assert offered == [[dram.l1_manager_id, other_dram.l1_manager_id]]
    assert owners == {key(1): other_dram.l1_manager_id}


def test_write_policy_answer_outside_the_allowed_l1s_raises(
    storage_factory: StorageFactory, monkeypatch: pytest.MonkeyPatch
) -> None:
    store, (dram, cxl) = storage_factory((8192, 8192), SCRIPTED_WRITE_POLICY)
    monkeypatch.setattr(cxl, "get_memory_tags", lambda: CXL_LOCAL)
    monkeypatch.setattr(
        ScriptedWritePolicy,
        "answer",
        lambda keys, _l1_managers: {dram.l1_manager_id: keys},
    )
    with pytest.raises(ValueError, match="write policy"):
        store.reserve_write(
            [key(1)], LAYOUT, allowed_l1_memory_tags=frozenset({CXL_LOCAL})
        )
    assert dram.get_memory_usage()[0] == cxl.get_memory_usage()[0] == 0


@pytest.mark.parametrize(
    "allowed",
    [frozenset(), frozenset({CXL_LOCAL})],
    ids=["empty", "no_l1_has_the_tags"],
)
def test_key_with_no_eligible_l1_is_not_reserved(
    storage_factory: StorageFactory, allowed: frozenset[MemoryTags]
) -> None:
    store, managers = storage_factory((8192, 8192))
    assert store.reserve_write([key(1)], LAYOUT, allowed_l1_memory_tags=allowed) == (
        {},
        {},
    )
    assert all(m.get_memory_usage()[0] == 0 for m in managers)
    assert all(m.report_status()["write_locked_count"] == 0 for m in managers)
    # Nothing was left reserved: an unrestricted write still takes the key.
    objects, _ = store.reserve_write([key(1)], LAYOUT)
    assert list(objects) == [key(1)]


@pytest.mark.parametrize("sizes", [(8192,), (8192, 8192)], ids=["single", "multi"])
def test_unreserved_keys_are_in_neither_returned_mapping(
    storage_factory: StorageFactory, sizes: tuple[int, ...]
) -> None:
    store, managers = storage_factory(sizes)
    objects, owners = store.reserve_write([key(1)], LAYOUT)
    store.finish_write(list(objects), owners)
    # key(1) is already resident, so only key(2) is reserved.
    objects, owners = store.reserve_write([key(1), key(2)], LAYOUT)
    assert set(objects) == set(owners) == {key(2)}
    store.finish_write(list(objects), owners)
    assert all(m.report_status()["write_locked_count"] == 0 for m in managers)


def test_oom_on_the_selected_l1_does_not_fall_back(
    storage_factory: StorageFactory, monkeypatch: pytest.MonkeyPatch
) -> None:
    store, (primary, fallback) = storage_factory((4096, 8192))
    primary_attempt, fallback_attempt = _wrap_reserve_write(
        monkeypatch, (primary, fallback)
    )
    keys = [key(1), key(2)]
    # The batch does not fit the selected L1 even though the other one is idle.
    assert store.reserve_write(keys, LAYOUT) == ({}, {})
    primary_attempt.assert_called_once()
    assert primary_attempt.call_args.kwargs["keys"] == keys
    fallback_attempt.assert_not_called()
    assert primary.get_memory_usage()[0] == 0
    assert fallback.get_memory_usage()[0] == 0


@pytest.mark.parametrize("bad", ["unregistered", "duplicate", "unplaced"])
def test_invalid_policy_answers_raise_before_any_reservation(
    storage_factory: StorageFactory, monkeypatch: pytest.MonkeyPatch, bad: str
) -> None:
    store, managers = storage_factory((4096, 4096), SCRIPTED_WRITE_POLICY)
    attempts = _wrap_reserve_write(monkeypatch, managers)
    primary_id, fallback_id = (m.l1_manager_id for m in managers)

    def answer(
        keys: list[ObjectKey], _l1_managers: list[L1ManagerInterface]
    ) -> dict[L1ManagerId, list[ObjectKey]]:
        if bad == "unregistered":
            return {primary_id: [keys[0]], UNREGISTERED_L1: [keys[1]]}
        if bad == "duplicate":
            return {primary_id: keys, fallback_id: [keys[1]]}
        return {primary_id: keys[:1]}

    monkeypatch.setattr(ScriptedWritePolicy, "answer", answer)
    with pytest.raises(ValueError, match="write policy"):
        store.reserve_write([key(1), key(2)], LAYOUT)
    for attempt in attempts:
        attempt.assert_not_called()
    assert all(m.get_memory_usage()[0] == 0 for m in managers)


def test_exception_is_not_capacity_failure(
    storage_factory: StorageFactory, monkeypatch: pytest.MonkeyPatch
) -> None:
    store, (primary, _) = storage_factory((4096, 4096))
    monkeypatch.setattr(
        primary, "reserve_write", Mock(side_effect=RuntimeError("failure"))
    )
    with pytest.raises(RuntimeError, match="failure"):
        store.reserve_write([key(1)], LAYOUT)


def test_same_key_copies_finish_only_the_selected_owner(
    storage_factory: StorageFactory,
) -> None:
    store, (primary, fallback) = storage_factory((4096, 4096))
    objects = []
    for manager in (primary, fallback):
        error, obj = manager.reserve_write(
            [key(1)], [False], LAYOUT, tag="storage_manager"
        )[key(1)]
        assert error == L1Error.SUCCESS and obj is not None
        objects.append(obj)
    assert objects[0].get_l1_manager() != objects[1].get_l1_manager()
    store.finish_write([key(1)], {key(1): objects[1].get_l1_manager()})
    assert primary.reserve_read([key(1)])[key(1)][0] == L1Error.KEY_NOT_EXIST
    assert primary.report_status()["write_locked_count"] == 1
    assert fallback.reserve_read([key(1)])[key(1)][0] == L1Error.SUCCESS
    fallback.finish_read([key(1)])
    assert primary.report_status()["write_locked_count"] == 1


def test_unknown_or_missing_owner_is_not_guessed(
    storage_factory: StorageFactory,
) -> None:
    store, _ = storage_factory((4096, 4096))
    with pytest.raises(ValueError, match="registered L1 owner"):
        store.finish_write([key(1)], {key(1): UNREGISTERED_L1})
    with pytest.raises(ValueError, match="registered L1 owner"):
        store.finish_write([key(1)], {})


def test_multi_manager_owner_resolution(
    storage_factory: StorageFactory,
) -> None:
    store, managers = storage_factory((4096, 4096))
    # A key no L1 holds is simply not found, with or without owners.
    assert store.unsafe_read([key(1)]) == ([], [])
    # An owner id that is not a registered L1, or a missing owner, is an error.
    for operation in (store.finish_read, store.unsafe_read):
        with pytest.raises(ValueError, match="registered L1 owner"):
            operation([key(1)], l1_owners={key(1): UNREGISTERED_L1})
        with pytest.raises(ValueError, match="registered L1 owner"):
            operation([key(1)], l1_owners={})
    for legacy_operation in (
        store.get_l1_devdax_arena_statuses,
        lambda: store.add_l1_devdax_device("/unused", 4096),
        lambda: store.remove_l1_devdax_device("/unused"),
    ):
        with pytest.raises(L1ReconfigureError, match="not Device-DAX backed"):
            legacy_operation()
    assert store.memcheck()
    assert store.get_l1_usage() == (0, 8192)
    assert set(store.report_status()["l1_managers"]) == {"_default", "l1-1"}
    store.publish_capacity()


@pytest.mark.parametrize("sizes", [(8192,), (8192, 16384)])
def test_describe_l1_memory_keys_each_l1_by_the_owner_id_it_reports(
    storage_factory: StorageFactory, sizes: tuple[int, ...]
) -> None:
    """The description names each L1 by the id writes, prefetches and objects use."""
    store, _ = storage_factory(sizes, ROUND_ROBIN_WRITE_POLICY)
    described = store.describe_l1_memory()
    assert len(described) == len(sizes)
    # Round-robin placement puts one key in each L1.
    keys = [key(i) for i in range(len(sizes))]
    objects, owners = store.reserve_write(keys, LAYOUT)
    assert set(owners.values()) == set(described)
    assert {k: o.get_l1_manager() for k, o in objects.items()} == owners
    store.finish_write(list(objects), owners)
    result = store.query_prefetch_status(
        store.submit_prefetch_task(
            single_row_spec(keys, LAYOUT, allowed_l2_memory_tags=frozenset())
        )
    )
    assert result is not None and result.l1_owners == owners
    store.finish_read(keys, l1_owners=result.l1_owners)


def test_describe_l1_memory_reports_the_tags_and_buffer_of_each_l1(
    storage_factory: StorageFactory,
) -> None:
    """Each entry carries its own L1's memory tags and registerable buffer."""
    store, _ = storage_factory((8192, 16384), ROUND_ROBIN_WRITE_POLICY)
    described = store.describe_l1_memory()
    assert all(info.memory_tags == DRAM_LOCAL for info in described.values())
    descs = {owner: info.memory_desc for owner, info in described.items()}
    assert sorted(d.size for d in descs.values() if d is not None) == [8192, 16384]
    objects, owners = store.reserve_write([key(1), key(2)], LAYOUT)
    # Each object lies inside the buffer described under its owner id.
    for k, obj in objects.items():
        desc = descs[owners[k]]
        assert desc is not None and obj.tensor is not None
        assert desc.ptr <= obj.tensor.data_ptr() < desc.ptr + desc.size
    store.abort_write(list(objects), owners)


def test_describe_l1_memory_reports_the_read_ttl_of_each_l1(
    storage_factory: StorageFactory,
) -> None:
    """L1s configured with different read TTLs are described with their own."""
    store, (primary, second) = storage_factory((4096, 4096), read_ttls=(120, 45))
    described = store.describe_l1_memory()
    assert described[primary.l1_manager_id].read_ttl_seconds == 120
    assert described[second.l1_manager_id].read_ttl_seconds == 45


def test_describe_l1_memory_reports_an_l1_without_a_buffer_as_none(
    storage_factory: StorageFactory, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An L1 that exposes no registerable buffer is described with no buffer."""
    cxl = MemoryTags(MemorySegment.CXL, MemoryResidency.LOCAL)
    create = storage_manager_module.create_l1_managers

    def create_with_unregisterable_second(
        configs: list[L1ManagerConfig],
    ) -> list[L1ManagerInterface]:
        managers = create(configs)
        monkeypatch.setattr(managers[1], "get_l1_memory_desc", lambda: None)
        monkeypatch.setattr(managers[1], "get_memory_tags", lambda: cxl)
        return managers

    monkeypatch.setattr(
        storage_manager_module, "create_l1_managers", create_with_unregisterable_second
    )
    store, (primary, second) = storage_factory((8192, 8192))
    described = store.describe_l1_memory()
    assert described[second.l1_manager_id] == L1MemoryInfo(
        memory_tags=cxl, memory_desc=None, read_ttl_seconds=300
    )
    assert described[primary.l1_manager_id].memory_tags == DRAM_LOCAL
    assert described[primary.l1_manager_id].memory_desc is not None


def test_describe_l1_memory_is_a_snapshot_the_caller_owns(
    storage_factory: StorageFactory,
) -> None:
    """Entries are immutable and a changed result does not change later calls."""
    store, _ = storage_factory((8192, 8192))
    described = store.describe_l1_memory()
    info = next(iter(described.values()))
    with pytest.raises(dataclasses.FrozenInstanceError):
        info.memory_tags = MemoryTags(  # type: ignore[misc]
            MemorySegment.CXL, MemoryResidency.LOCAL
        )
    described.clear()
    again = store.describe_l1_memory()
    assert len(again) == 2
    assert {o: i.memory_tags for o, i in again.items()} == {
        o: i.memory_tags for o, i in store.describe_l1_memory().items()
    }


def test_reads_without_owners_fan_out_with_a_warning(
    storage_factory: StorageFactory,
) -> None:
    """A read that names no owners finds the key on whichever L1 holds it."""
    store, (primary, fallback) = storage_factory((4096, 4096), ROUND_ROBIN_WRITE_POLICY)
    objects, owners = store.reserve_write([key(1), key(2)], LAYOUT)
    assert objects[key(2)].get_l1_manager() == fallback.l1_manager_id
    store.finish_write(list(objects), owners)
    handle = store.submit_prefetch_task(
        single_row_spec([key(1), key(2)], LAYOUT, allowed_l2_memory_tags=frozenset())
    )
    result = store.query_prefetch_status(handle)
    assert result is not None and result.hit_cells[0].popcount() == 2

    class _Collect(logging.Handler):
        records: list[logging.LogRecord] = []

        def emit(self, record: logging.LogRecord) -> None:
            self.records.append(record)

    handler = _Collect()
    sm_logger = logging.getLogger("lmcache.v1.distributed.storage_manager")
    sm_logger.addHandler(handler)
    try:
        found, read = store.unsafe_read([key(2)])
        assert found == [key(2)] and read[0].get_l1_manager() == fallback.l1_manager_id
        store.finish_read([key(1), key(2)])
    finally:
        sm_logger.removeHandler(handler)
    # Every owner-less call on several L1s is announced.
    assert [r.levelno for r in handler.records] == [logging.WARNING] * 2
    assert all("probing every L1" in r.getMessage() for r in handler.records)
    assert primary.report_status()["read_locked_count"] == 0
    assert fallback.report_status()["read_locked_count"] == 0


@pytest.mark.parametrize("ok", [True, False])
def test_unsafe_read_waits_for_pending_fills(
    storage_factory: StorageFactory, ok: bool
) -> None:
    """A read waits for a pipelined load to write its objects, unless the
    caller waits itself; an object whose fill failed is not returned."""
    store, _ = storage_factory((8192,))
    objects, owners = store.reserve_write([key(1)], LAYOUT)
    store.finish_write(list(objects), owners)
    handle = store.submit_prefetch_task(
        single_row_spec([key(1)], LAYOUT, allowed_l2_memory_tags=frozenset())
    )
    result = store.query_prefetch_status(handle)
    assert result is not None and result.hit_cells[0].popcount() == 1
    fill = pending_fill.FillTracker([objects[key(1)]])
    try:
        with pending_fill.deferred_fill_waits():
            found, _ = store.unsafe_read([key(1)])
        assert found == [key(1)]

        reads: list[list[ObjectKey]] = []
        reader = threading.Thread(
            target=lambda: reads.append(store.unsafe_read([key(1)])[0])
        )
        reader.start()
        reader.join(timeout=0.2)
        assert reader.is_alive()

        fill.settle(ok)
        reader.join(timeout=5)
        assert reads == [[key(1)] if ok else []]
    finally:
        fill.release()
        store.finish_read([key(1)], l1_owners=result.l1_owners)


def test_single_manager_write_prefetch_and_read(
    storage_factory: StorageFactory,
) -> None:
    store, (manager,) = storage_factory((4096,))
    objects, owners = store.reserve_write([key(1)], LAYOUT)
    tensor = objects[key(1)].tensor
    assert tensor is not None
    tensor.fill_(7)
    store.finish_write(list(objects), owners)
    handle = store.submit_prefetch_task(
        single_row_spec([key(1)], LAYOUT, allowed_l2_memory_tags=frozenset())
    )
    result = store.query_prefetch_status(handle)
    assert result is not None and result.hit_cells[0].popcount() == 1
    assert result.l1_owners == {key(1): manager.l1_manager_id}
    _, read = store.unsafe_read([key(1)], result.l1_owners)
    tensor = read[0].tensor
    assert tensor is not None and torch.all(tensor == 7)
    store.finish_read([key(1)], l1_owners=result.l1_owners)
    assert manager.report_status()["read_locked_count"] == 0
    assert store.memcheck()
    assert store.get_l1_usage() == (4096, 4096)
    assert store.report_status()["l1_manager"] == manager.report_status()
    store.publish_capacity()


@pytest.mark.parametrize("complete", ["finish_write", "abort_write"])
def test_writer_tag_separates_reservations_of_one_key(
    storage_factory: StorageFactory, complete: str
) -> None:
    """Writers with one tag exclude each other. Writers with different tags both
    reserve the key, and completing one leaves the other's reservation alone."""
    store, (l1,) = storage_factory((16384,))
    keys = [key(1)]
    _, owners = store.reserve_write(keys, LAYOUT)
    assert store.reserve_write(keys, LAYOUT) == ({}, {})
    objects, other_owners = store.reserve_write(keys, LAYOUT, writer_tag="other")
    assert list(objects) == keys
    assert store.reserve_write(keys, LAYOUT, writer_tag="other") == ({}, {})

    getattr(store, complete)(keys, other_owners, writer_tag="other")
    assert l1.report_status()["write_locked_count"] == 1
    assert (l1.get_object_state(key(1)) is not None) == (complete == "finish_write")

    store.finish_write(keys, owners)
    assert l1.report_status()["write_locked_count"] == 0
    assert l1.get_object_state(key(1)) is not None
    assert store.get_l1_usage()[0] == 4096


@pytest.mark.parametrize(
    "restriction",
    [{}, {"allowed_l1_memory_tags": frozenset({DRAM_LOCAL})}],
    ids=["without_allowed_l1_memory_tags", "with_allowed_l1_memory_tags"],
)
@pytest.mark.parametrize("writer", [{}, {"writer_tag": "other"}])
def test_single_l1_completion_trace_replays_without_process_local_owners(
    storage_factory: StorageFactory,
    monkeypatch: pytest.MonkeyPatch,
    restriction: dict[str, Any],
    writer: dict[str, Any],
) -> None:
    """Completion records no owners and replays on a fresh L1, for reservations
    recorded with and without ``allowed_l1_memory_tags`` and ``writer_tag``."""
    source, (source_l1,) = storage_factory((4096,))
    events: list[Event] = []
    bus = Mock()
    bus.publish.side_effect = events.append
    monkeypatch.setattr(trace_decorator, "get_event_bus", lambda: bus)
    trace_decorator.set_tracing_enabled(True)
    try:
        objects, owners = source.reserve_write(
            [key(1)], LAYOUT, **restriction, **writer
        )
        source.finish_write(list(objects), owners, **writer)
    finally:
        trace_decorator.set_tracing_enabled(False)

    prefix = "lmcache.v1.distributed.storage_manager.StorageManager."
    assert [event.metadata["qualname"] for event in events] == [
        prefix + "reserve_write",
        prefix + "finish_write",
    ]
    assert events[-1].metadata["args"]["keys"] == [key(1)]
    assert "l1_owners" not in events[-1].metadata["args"]
    target, (target_l1,) = storage_factory((4096,))
    assert target_l1.l1_manager_id != source_l1.l1_manager_id
    dispatcher = build_default_dispatcher()
    replay = ReplayContext(target)
    for event in events:
        qualname = event.metadata["qualname"]
        assert dispatcher.has(qualname)
        payload = msgspec.msgpack.encode(codecs.encode_args(event.metadata["args"]))
        dispatcher.dispatch(
            qualname,
            replay,
            codecs.decode_args(msgspec.msgpack.decode(payload)),
        )
    assert target_l1.get_object_state(key(1)) is not None


def test_read_release_trace_redacts_owners_and_replays_on_single_l1(
    storage_factory: StorageFactory,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Owner redaction preserves live release and a replayable on-disk record."""
    source, (source_l1,) = storage_factory((4096,))
    target, (target_l1,) = storage_factory((4096,))
    keys = [key(1)]
    for store, manager in ((source, source_l1), (target, target_l1)):
        objects, owners = store.reserve_write(keys, LAYOUT)
        store.finish_write(list(objects), owners)
        assert manager.reserve_read(keys, read_locks=2)[keys[0]][0] == L1Error.SUCCESS
        assert manager.report_status()["read_locked_count"] == 1
    assert target_l1.l1_manager_id != source_l1.l1_manager_id
    owners = {keys[0]: source_l1.l1_manager_id}
    release = Mock(wraps=source._finish_read_objects)
    monkeypatch.setattr(source, "_finish_read_objects", release)

    path = str(tmp_path / "read-release.lct")
    saved_gate = trace_decorator.is_tracing_enabled()
    recorder = StorageTraceRecorder(path)
    bus = Mock()
    # Deliver synchronously through the production subscriber, without a
    # drain-thread sleep or an alternate serialization path.
    bus.publish.side_effect = recorder.get_subscriptions()[EventType.TRACE_CALL]
    try:
        with monkeypatch.context() as capture:
            capture.setattr(trace_decorator, "get_event_bus", lambda: bus)
            source.finish_read(keys, read_locks=2, l1_owners=owners)
    finally:
        recorder.close()
        trace_decorator.set_tracing_enabled(saved_gate)

    release.assert_called_once_with(keys, 2, owners)
    assert release.call_args.args[0] is keys
    assert release.call_args.args[2] is owners
    assert source_l1.report_status()["read_locked_count"] == 0
    with TraceReader(path) as reader:
        records = list(reader.records())
    qualname = "lmcache.v1.distributed.storage_manager.StorageManager.finish_read"
    assert [record.qualname for record in records] == [qualname]
    bus.publish.assert_called_once()
    event = bus.publish.call_args.args[0]
    assert event.metadata["qualname"] == qualname
    assert event.metadata["args"] == {"keys": keys, "read_locks": 2}
    decoded = codecs.decode_args(records[0].args)
    assert decoded == {"keys": keys, "read_locks": 2}
    assert recorder.dropped_count == 0

    dispatcher = build_default_dispatcher()
    assert dispatcher.has(qualname)
    dispatcher.dispatch(qualname, ReplayContext(target), decoded)
    assert target_l1.report_status()["read_locked_count"] == 0


def test_overlapping_reads_preserve_each_selected_owner(
    storage_factory: StorageFactory,
) -> None:
    store, (primary, fallback) = storage_factory((4096, 4096))
    # The first lookup retains the fallback copy. A later store creates the
    # same key in the primary while that earlier read remains in flight.
    fallback.reserve_write([key(1)], [False], LAYOUT)
    fallback.finish_write([key(1)])
    first = store.query_prefetch_status(
        store.submit_prefetch_task(
            single_row_spec([key(1)], LAYOUT, allowed_l2_memory_tags=frozenset())
        )
    )
    primary.reserve_write([key(1)], [False], LAYOUT)
    primary.finish_write([key(1)])
    second = store.query_prefetch_status(
        store.submit_prefetch_task(
            single_row_spec([key(1)], LAYOUT, allowed_l2_memory_tags=frozenset())
        )
    )
    assert first is not None and second is not None
    assert first.l1_owners == {key(1): fallback.l1_manager_id}
    assert second.l1_owners == {key(1): primary.l1_manager_id}
    store.finish_read([key(1)], l1_owners=second.l1_owners)
    assert primary.report_status()["read_locked_count"] == 0
    assert fallback.report_status()["read_locked_count"] == 1
    store.finish_read([key(1)], l1_owners=first.l1_owners)
    assert fallback.report_status()["read_locked_count"] == 0


def test_failed_peer_lookup_releases_earlier_locks(
    storage_factory: StorageFactory,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store, (primary, fallback) = storage_factory((4096, 4096))
    objects, owners = store.reserve_write([key(1)], LAYOUT)
    store.finish_write(list(objects), owners)
    monkeypatch.setattr(
        fallback, "reserve_read", Mock(side_effect=RuntimeError("lookup failed"))
    )
    with pytest.raises(RuntimeError, match="lookup failed"):
        store.submit_prefetch_task(single_row_spec([key(1)], LAYOUT, num_kv_readers=4))
    assert primary.report_status()["read_locked_count"] == 0
    assert store.memcheck()


def test_finish_read_with_prefetch_owners_releases_every_l1(
    storage_factory: StorageFactory,
) -> None:
    """One finish_read with the prefetch owners releases keys split across L1s."""
    store, (primary, fallback) = storage_factory((8192, 8192), ROUND_ROBIN_WRITE_POLICY)
    keys = [key(1), key(2), key(3), key(4)]
    objects, owners = store.reserve_write(keys, LAYOUT)
    store.finish_write(list(objects), owners)
    result = store.query_prefetch_status(
        store.submit_prefetch_task(
            single_row_spec(keys, LAYOUT, allowed_l2_memory_tags=frozenset())
        )
    )
    assert result is not None and result.hit_cells[0].popcount() == len(keys)
    assert set(result.l1_owners.values()) == {
        primary.l1_manager_id,
        fallback.l1_manager_id,
    }
    assert primary.report_status()["read_locked_count"] == 2
    assert fallback.report_status()["read_locked_count"] == 2
    store.finish_read(keys, l1_owners=result.l1_owners)
    assert primary.report_status()["read_locked_count"] == 0
    assert fallback.report_status()["read_locked_count"] == 0
    assert store.memcheck()


@pytest.mark.parametrize("locked_index", [0, 1])
def test_delete_keeps_a_key_while_any_copy_is_locked(
    storage_factory: StorageFactory, locked_index: int
) -> None:
    store, managers = storage_factory((4096, 4096))
    keys = [key(1)]
    for manager in managers:
        manager.reserve_write(keys, [False], LAYOUT)
        manager.finish_write(keys)
    managers[locked_index].reserve_read(keys)
    assert delete_l1_keys(store, keys) == (0, 1)
    managers[locked_index].finish_read(keys)
    assert delete_l1_keys(store, keys) == (1, 0)


def test_delete_keys_reaches_only_the_l1s_with_the_selected_tags(
    storage_factory: StorageFactory, monkeypatch: pytest.MonkeyPatch
) -> None:
    store, (dram, other) = storage_factory((4096, 4096))
    cxl_local = MemoryTags(MemorySegment.CXL, MemoryResidency.LOCAL)
    monkeypatch.setattr(other, "get_memory_tags", lambda: cxl_local)
    keys = [key(1)]
    for manager in (dram, other):
        manager.reserve_write(keys, [False], LAYOUT)
        manager.finish_write(keys)
    store.delete_keys(keys, l1_memory_tags=frozenset({cxl_local}), l2_memory_tags=None)
    assert dram.get_object_state(key(1)) is not None
    assert other.get_object_state(key(1)) is None
