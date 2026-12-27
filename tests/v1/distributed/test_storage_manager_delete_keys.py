# SPDX-License-Identifier: Apache-2.0
"""Contract of ``StorageManager.delete_keys``: tiers are selected by memory tags."""

# Standard
from collections.abc import Callable, Iterator
import time

# Third Party
import pytest
import torch

# First Party
from lmcache.v1.distributed.api import (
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
from lmcache.v1.distributed.l2_adapters.config import (
    L2AdapterConfigBase,
    L2AdaptersConfig,
)
from lmcache.v1.distributed.l2_adapters.mock_l2_adapter import MockL2AdapterConfig
from lmcache.v1.distributed.storage_manager import StorageManager
from tests.v1.distributed.utils import (
    l1_managers_of,
    record_l1_managers,
    single_row_spec,
)
import lmcache.v1.memory_management as memory_management

LAYOUT = MemoryLayoutDesc(shapes=[torch.Size([1024])], dtypes=[torch.float32])
L1_TAGS = frozenset({MemoryTags(MemorySegment.DRAM, MemoryResidency.LOCAL)})
# The mock L2 adapter reports local storage.
L2_TAGS = frozenset({MemoryTags(MemorySegment.STORAGE, MemoryResidency.LOCAL)})
UNUSED_TAGS = frozenset({MemoryTags(MemorySegment.VRAM, MemoryResidency.REMOTE)})
KEY = ObjectKey(ObjectKey.IntHash2Bytes(1), "delete-keys-test", 0)
MISSING = ObjectKey(ObjectKey.IntHash2Bytes(2), "delete-keys-test", 0)

StorageFactory = Callable[..., StorageManager]


@pytest.fixture(autouse=True)
def _record_l1_managers(monkeypatch: pytest.MonkeyPatch) -> None:
    record_l1_managers(monkeypatch)


@pytest.fixture
def storage_factory(monkeypatch: pytest.MonkeyPatch) -> Iterator[StorageFactory]:
    """Build a one-L1 storage manager on real CPU allocators; replace only
    host pinning."""
    monkeypatch.setattr(
        memory_management,
        "_allocate_cpu_memory",
        lambda size, *args, **kwargs: torch.empty(size, dtype=torch.uint8),
    )
    monkeypatch.setattr(memory_management, "_free_cpu_memory", lambda *a, **k: None)
    stores: list[StorageManager] = []

    def create(num_l2: int = 0) -> StorageManager:
        adapters: list[L2AdapterConfigBase] = [
            MockL2AdapterConfig(max_size_gb=0.01, mock_bandwidth_gb=10.0)
            for _ in range(num_l2)
        ]
        store = StorageManager(
            StorageManagerConfig(
                l1_manager_config=L1ManagerConfig(
                    L1MemoryManagerConfig(
                        size_in_bytes=1 << 20, use_lazy=False, shm_name=""
                    )
                ),
                eviction_config=EvictionConfig("noop"),
                l2_adapter_config=L2AdaptersConfig(adapters=adapters),
            )
        )
        stores.append(store)
        return store

    yield create
    for store in reversed(stores):
        store.close()


def _wait_for(predicate: Callable[[], bool], timeout: float = 10.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.02)
    return predicate()


def _in_l1(sm: StorageManager, key: ObjectKey) -> bool:
    (manager,) = l1_managers_of(sm)
    return manager.get_object_state(key) is not None  # type: ignore[attr-defined]


def _in_l2(sm: StorageManager, key: ObjectKey, index: int = 0) -> bool:
    _, adapter = sm.l2_adapters()[index]
    return adapter.debug_has_key(key)  # type: ignore[attr-defined]


def _write(sm: StorageManager, key: ObjectKey) -> None:
    reserved, owners = sm.reserve_write([key], LAYOUT)
    assert set(reserved) == {key}
    sm.finish_write([key], owners)


def _write_to_both_tiers(sm: StorageManager, key: ObjectKey) -> None:
    """Write ``key`` and wait until every L2 adapter holds it and L1 is
    unlocked again."""
    _write(sm, key)
    (manager,) = l1_managers_of(sm)
    adapters = range(len(sm.l2_adapters()))
    assert _wait_for(
        lambda: all(_in_l2(sm, key, i) for i in adapters)
        and manager.is_key_evictable(key)
    )


def test_l1_tags_delete_from_l1_and_leave_l2(storage_factory: StorageFactory) -> None:
    """Only the L1 tier is named: the L1 copy goes, a missing key is a no-op,
    and nothing is submitted to L2."""
    sm = storage_factory(num_l2=1)
    _write_to_both_tiers(sm, KEY)

    sm.delete_keys([KEY, MISSING], l1_memory_tags=L1_TAGS, l2_memory_tags=None)

    assert not _in_l1(sm, KEY)
    assert _in_l2(sm, KEY)


def test_l2_tags_submit_to_l2_and_leave_l1(storage_factory: StorageFactory) -> None:
    """Only the L2 tier is named: the adapter deletes, L1 keeps its copy."""
    sm = storage_factory(num_l2=1)
    _write_to_both_tiers(sm, KEY)

    sm.delete_keys([KEY], l1_memory_tags=None, l2_memory_tags=L2_TAGS)

    # The L2 delete is only submitted, so wait for it.
    assert _wait_for(lambda: not _in_l2(sm, KEY))
    assert _in_l1(sm, KEY)


@pytest.mark.parametrize(
    "l1_tags, l2_tags",
    [(None, None), (frozenset(), frozenset()), (UNUSED_TAGS, UNUSED_TAGS)],
    ids=["none", "empty", "non_matching"],
)
def test_tags_that_select_nothing_delete_nothing(
    storage_factory: StorageFactory,
    l1_tags: frozenset[MemoryTags] | None,
    l2_tags: frozenset[MemoryTags] | None,
) -> None:
    """``None``, an empty set and tags no tier reports select nothing, even
    with ``force``."""
    sm = storage_factory(num_l2=1)
    _write_to_both_tiers(sm, KEY)

    sm.delete_keys([KEY], l1_memory_tags=l1_tags, l2_memory_tags=l2_tags, force=True)

    assert _in_l1(sm, KEY)
    assert _in_l2(sm, KEY)


def test_a_raising_adapter_does_not_stop_the_others(
    storage_factory: StorageFactory, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An L2 adapter whose delete raises is skipped: the call does not raise,
    L1 is deleted and the other selected adapters still get the delete."""
    sm = storage_factory(num_l2=2)
    _write_to_both_tiers(sm, KEY)
    _, failing = sm.l2_adapters()[0]

    def raise_on_delete(keys: list[ObjectKey]) -> None:
        raise RuntimeError("backend down")

    monkeypatch.setattr(failing, "delete", raise_on_delete)

    sm.delete_keys([KEY], l1_memory_tags=L1_TAGS, l2_memory_tags=L2_TAGS)

    assert not _in_l1(sm, KEY)
    assert _wait_for(lambda: not _in_l2(sm, KEY, 1))
    assert _in_l2(sm, KEY, 0)


def test_both_tiers_must_be_stated(storage_factory: StorageFactory) -> None:
    """Neither tier argument has a default."""
    sm = storage_factory()
    with pytest.raises(TypeError):
        sm.delete_keys([KEY], l1_memory_tags=L1_TAGS)  # type: ignore[call-arg]
    with pytest.raises(TypeError):
        sm.delete_keys([KEY], l2_memory_tags=None)  # type: ignore[call-arg]


def test_read_locked_key_stays_without_force_and_goes_with_force(
    storage_factory: StorageFactory,
) -> None:
    """``force`` reaches the L1 manager: it deletes a read-locked key."""
    sm = storage_factory()
    _write(sm, KEY)
    handle = sm.submit_prefetch_task(single_row_spec([KEY], LAYOUT))
    status = sm.query_prefetch_status(handle)
    assert status is not None and status.hit_cells[0].count_leading_ones() == 1

    sm.delete_keys([KEY], l1_memory_tags=L1_TAGS, l2_memory_tags=None)
    assert _in_l1(sm, KEY)

    sm.delete_keys([KEY], l1_memory_tags=L1_TAGS, l2_memory_tags=None, force=True)
    assert not _in_l1(sm, KEY)


def test_live_reservation_stays_without_force_and_goes_with_force(
    storage_factory: StorageFactory,
) -> None:
    """A key with a live write reservation is kept unless ``force``."""
    sm = storage_factory()

    def staged() -> int:
        return sm.report_status()["l1_manager"]["staging_object_count"]

    objects, _ = sm.reserve_write([KEY], LAYOUT)
    assert set(objects) == {KEY}

    sm.delete_keys([KEY], l1_memory_tags=L1_TAGS, l2_memory_tags=None)
    assert staged() == 1

    sm.delete_keys([KEY], l1_memory_tags=L1_TAGS, l2_memory_tags=None, force=True)
    assert staged() == 0
