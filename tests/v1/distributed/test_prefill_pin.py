# SPDX-License-Identifier: Apache-2.0
"""Prefill write pins live on the L1 object state, keep the key resident until
a real lookup takes the read lock over, and disappear with the object."""

# Standard
from collections.abc import Callable, Iterator, Sequence
from contextlib import ExitStack
from typing import cast
from unittest.mock import MagicMock
import time

# Third Party
import pytest
import torch

# First Party
from lmcache.v1.distributed.api import (
    L1ManagerId,
    MemoryLayoutDesc,
    MemoryResidency,
    MemorySegment,
    MemoryTags,
    ObjectKey,
    PrefetchLockMode,
    PrefetchResult,
)
from lmcache.v1.distributed.config import (
    EvictionConfig,
    L1ManagerConfig,
    L1MemoryManagerConfig,
    StorageManagerConfig,
    with_shadow_l1,
)
from lmcache.v1.distributed.error import L1Error
from lmcache.v1.distributed.l1_manager import ShadowL1Manager
from lmcache.v1.distributed.l1_manager.base import BaseL1Manager
from lmcache.v1.distributed.storage_manager import StorageManager
from lmcache.v1.memory_management import BorrowedMemoryObj
from tests.v1.distributed.utils import (
    ROUND_ROBIN_WRITE_POLICY,
    SCRIPTED_WRITE_POLICY,
    ScriptedWritePolicy,
    l1_managers_of,
    record_l1_managers,
    single_row_spec,
    wait_until,
)
import lmcache.v1.memory_management as memory_management

LAYOUT = MemoryLayoutDesc(shapes=[torch.Size([1024])], dtypes=[torch.float32])
OBJECT_BYTES = LAYOUT.shapes[0].numel() * 4
UNREGISTERED_L1 = L1ManagerId(2**62)
DRAM_LOCAL = frozenset({MemoryTags(MemorySegment.DRAM, MemoryResidency.LOCAL)})

StorageFactory = Callable[..., tuple[StorageManager, tuple[BaseL1Manager, ...]]]


def key(index: int) -> ObjectKey:
    """Return a deterministic test key."""
    return ObjectKey(ObjectKey.IntHash2Bytes(index), "prefill-pin", 0)


@pytest.fixture(autouse=True)
def _record_l1_managers(monkeypatch: pytest.MonkeyPatch) -> None:
    record_l1_managers(monkeypatch)


@pytest.fixture
def storage_factory(monkeypatch: pytest.MonkeyPatch) -> Iterator[StorageFactory]:
    """Build StorageManagers on real CPU allocators; replace only host pinning."""
    monkeypatch.setattr(
        memory_management,
        "_allocate_cpu_memory",
        lambda size, *args, **kwargs: torch.empty(size, dtype=torch.uint8),
    )
    monkeypatch.setattr(memory_management, "_free_cpu_memory", lambda *a, **k: None)
    stores: list[StorageManager] = []

    def create(
        size: int = 1 << 20,
        read_ttl: int = 300,
        eviction: EvictionConfig | None = None,
        write_policy: str = "default",
        shadow: bool = False,
        num_l1: int = 1,
    ) -> tuple[StorageManager, tuple[BaseL1Manager, ...]]:
        l1_config = L1ManagerConfig(
            L1MemoryManagerConfig(size_in_bytes=size, use_lazy=False, shm_name=""),
            read_ttl_seconds=read_ttl,
        )
        l1_configs = [
            L1ManagerConfig(
                L1MemoryManagerConfig(size_in_bytes=size, use_lazy=False, shm_name=""),
                read_ttl_seconds=read_ttl,
                tag="_default" if index == 0 else f"l1-{index}",
            )
            for index in range(num_l1)
        ]
        config = StorageManagerConfig(
            l1_manager_config=l1_config if num_l1 == 1 else l1_configs[0],
            eviction_config=eviction or EvictionConfig("noop"),
            write_policy=write_policy,
            l1_manager_configs=l1_configs,
        )
        if shadow:
            config = with_shadow_l1(config, MemorySegment.DRAM)
        store = StorageManager(config)
        stores.append(store)
        managers = tuple(cast(BaseL1Manager, m) for m in l1_managers_of(store))
        return store, managers

    yield create
    for store in reversed(stores):
        store.close()


def _pin_store(
    store: StorageManager,
    keys: list[ObjectKey],
    *,
    read_locks: int = 1,
) -> dict[ObjectKey, L1ManagerId]:
    """Reserve and finish ``keys`` through the prefill-pin admission path."""
    reserved, owners = store.reserve_write(keys, LAYOUT)
    assert set(reserved) == set(keys)
    store._finish_write_and_reserve_read(  # noqa: SLF001
        keys, owners, read_locks=read_locks
    )
    return owners


def _lookup_hit(
    store: StorageManager,
    keys: list[ObjectKey],
    *,
    num_kv_readers: int = 1,
    lock_mode: PrefetchLockMode = PrefetchLockMode.LOCK,
) -> PrefetchResult:
    """Run one prefetch/lookup and return its completed result."""
    handle = store.submit_prefetch_task(
        single_row_spec(
            keys, LAYOUT, num_kv_readers=num_kv_readers, lock_mode=lock_mode
        )
    )
    result = store.query_prefetch_status(handle)
    assert result is not None
    return result


def test_pin_survives_lru_eviction_and_hands_over_to_lookup(
    storage_factory: StorageFactory,
) -> None:
    """A pinned prefill key outlives LRU pressure, a lookup hands the pin over
    to its own lock, and the released key becomes deletable."""
    store, (manager,) = storage_factory(
        size=2 * OBJECT_BYTES,
        eviction=EvictionConfig("LRU", trigger_watermark=0.01, eviction_ratio=1.0),
    )
    pinned = key(1)
    filler = key(2)
    owners = _pin_store(store, [pinned])

    # The pin holds one read lock but is not prefetch-locked bytes.
    state = manager.get_object_state(pinned)  # type: ignore[attr-defined]
    assert state is not None and state.pending_prefill_pin_locks == 1
    assert manager.report_status()["read_locked_count"] == 1
    assert manager.get_prefetch_locked_bytes() == 0
    assert manager.is_key_evictable(pinned) is False

    # Fill the remaining capacity with an unpinned key.
    reserved, filler_owners = store.reserve_write([filler], LAYOUT)
    assert set(reserved) == {filler}
    store.finish_write([filler], filler_owners)

    # The LRU controller evicts only the unlocked filler.
    assert wait_until(
        lambda: manager.get_object_state(filler) is None,  # type: ignore[attr-defined]
        timeout=5.0,
    )
    assert manager.get_object_state(pinned) is not None  # type: ignore[attr-defined]
    assert manager.report_status()["read_locked_count"] == 1

    # Decode lookup on the same server takes the pin over as its own lock.
    result = _lookup_hit(store, [pinned])
    assert result.l1_owners == {pinned: owners[pinned]}
    state = manager.get_object_state(pinned)  # type: ignore[attr-defined]
    assert state is not None and state.pending_prefill_pin_locks == 0
    assert manager.report_status()["read_locked_count"] == 1
    assert manager.is_key_evictable(pinned) is False
    assert manager.get_prefetch_locked_bytes() == OBJECT_BYTES

    # Releasing the decode lock leaves the key unlocked and deletable.
    store.finish_read([pinned], l1_owners=result.l1_owners)
    assert manager.report_status()["read_locked_count"] == 0
    assert manager.is_key_evictable(pinned) is True
    assert manager.delete([pinned])[pinned] == L1Error.SUCCESS


def test_handover_leaves_the_lookup_with_one_lock_per_reader(
    storage_factory: StorageFactory,
) -> None:
    """Handing one pin to a two-reader lookup leaves only the lookup's two
    locks; releasing one reader keeps the key locked."""
    store, (manager,) = storage_factory()
    pinned = key(2)
    owners = _pin_store(store, [pinned])

    result = _lookup_hit(store, [pinned], num_kv_readers=2)
    assert result.l1_owners == {pinned: owners[pinned]}
    state = manager.get_object_state(pinned)  # type: ignore[attr-defined]
    assert state is not None and state.pending_prefill_pin_locks == 0
    assert manager.is_key_evictable(pinned) is False

    store.finish_read([pinned], read_locks=1, l1_owners=result.l1_owners)
    assert manager.report_status()["read_locked_count"] == 1
    assert manager.is_key_evictable(pinned) is False
    store.finish_read([pinned], read_locks=1, l1_owners=result.l1_owners)
    assert manager.report_status()["read_locked_count"] == 0
    assert manager.is_key_evictable(pinned) is True


def test_handover_reuses_the_pin_without_an_extra_lock(
    storage_factory: StorageFactory,
) -> None:
    """A direct reader takes the pin over, so releasing its own lock leaves
    the object unlocked rather than leaking an extra pin lock."""
    store, (manager,) = storage_factory()
    pinned = key(3)
    _pin_store(store, [pinned])
    state = manager.get_object_state(pinned)  # type: ignore[attr-defined]
    assert state is not None and state.pending_prefill_pin_locks == 1

    assert manager.reserve_read([pinned])[pinned][0] == L1Error.SUCCESS
    assert state.pending_prefill_pin_locks == 0
    assert manager.is_key_evictable(pinned) is False
    assert manager.finish_read([pinned])[pinned] == L1Error.SUCCESS
    assert manager.is_key_evictable(pinned) is True


def test_multiple_pins_are_consumed_one_lookup_at_a_time(
    storage_factory: StorageFactory,
) -> None:
    """Two marked admissions leave two pending locks; each lookup takes one."""
    store, (manager,) = storage_factory()
    pinned = key(4)
    owners = _pin_store(store, [pinned])
    staged = manager.reserve_write(
        [pinned], [False], LAYOUT, tag="storage_manager", allow_resident=True
    )
    assert staged[pinned][0] == L1Error.SUCCESS
    store._finish_write_and_reserve_read(  # noqa: SLF001
        [pinned], {pinned: owners[pinned]}
    )
    state = manager.get_object_state(pinned)  # type: ignore[attr-defined]
    assert state is not None and state.pending_prefill_pin_locks == 2

    first = _lookup_hit(store, [pinned])
    assert state.pending_prefill_pin_locks == 1
    store.finish_read([pinned], l1_owners=first.l1_owners)
    assert manager.is_key_evictable(pinned) is False

    second = _lookup_hit(store, [pinned])
    assert state.pending_prefill_pin_locks == 0
    store.finish_read([pinned], l1_owners=second.l1_owners)
    assert manager.is_key_evictable(pinned) is True


def test_expired_pin_is_dropped_without_releasing_lookup_lock(
    storage_factory: StorageFactory,
) -> None:
    """A lapsed pin is cleared and does not decrement the fresh lookup lock."""
    store, (manager,) = storage_factory(read_ttl=1)
    pinned = key(5)
    owners = _pin_store(store, [pinned])
    time.sleep(1.2)

    result = _lookup_hit(store, [pinned])
    assert result.l1_owners == {pinned: owners[pinned]}
    state = manager.get_object_state(pinned)  # type: ignore[attr-defined]
    assert state is not None and state.pending_prefill_pin_locks == 0
    assert manager.report_status()["read_locked_count"] == 1
    assert manager.is_key_evictable(pinned) is False

    store.finish_read([pinned], l1_owners=result.l1_owners)
    assert manager.report_status()["read_locked_count"] == 0
    assert manager.is_key_evictable(pinned) is True


def test_no_lock_warm_prefetch_does_not_consume_pin(
    storage_factory: StorageFactory,
) -> None:
    """A NO_LOCK lookup releases its own lock when it finishes, so it must
    leave the pending pin holding the key."""
    store, (manager,) = storage_factory()
    pinned = key(6)
    owners = _pin_store(store, [pinned])

    result = _lookup_hit(store, [pinned], lock_mode=PrefetchLockMode.NO_LOCK)
    assert result.l1_owners == {}
    state = manager.get_object_state(pinned)  # type: ignore[attr-defined]
    assert state is not None and state.pending_prefill_pin_locks == 1
    assert manager.report_status()["read_locked_count"] == 1
    assert manager.is_key_evictable(pinned) is False
    assert manager.get_prefetch_locked_bytes() == 0

    # A real lookup then takes the pin over and release empties the lock.
    result = _lookup_hit(store, [pinned])
    assert result.l1_owners == {pinned: owners[pinned]}
    assert state.pending_prefill_pin_locks == 0
    store.finish_read([pinned], l1_owners=result.l1_owners)
    assert manager.report_status()["read_locked_count"] == 0


def test_l2_offload_read_does_not_consume_pin(
    storage_factory: StorageFactory,
) -> None:
    """The internal read an L2 offload takes keeps the pin after it releases."""
    store, (manager,) = storage_factory()
    pinned = key(7)
    _pin_store(store, [pinned])
    state = manager.get_object_state(pinned)  # type: ignore[attr-defined]
    assert state is not None and state.pending_prefill_pin_locks == 1

    assert manager._reserve_read_keeping_pins([pinned])[pinned][0] == (  # noqa: SLF001
        L1Error.SUCCESS
    )
    assert state.pending_prefill_pin_locks == 1
    assert manager.finish_read([pinned])[pinned] == L1Error.SUCCESS
    assert state.pending_prefill_pin_locks == 1
    assert manager.report_status()["read_locked_count"] == 1
    assert manager.is_key_evictable(pinned) is False


def test_pin_tracks_each_owner_and_hands_over_per_owner(
    storage_factory: StorageFactory,
) -> None:
    """Keys pinned in two L1 managers are handed over in the manager each
    lookup hits."""
    store, (first, second) = storage_factory(
        num_l1=2, write_policy=ROUND_ROBIN_WRITE_POLICY
    )
    keys = [key(8), key(9)]
    reserved, owners = store.reserve_write(keys, LAYOUT)
    assert set(reserved) == set(keys)
    assert owners[keys[0]] == first.l1_manager_id
    assert owners[keys[1]] == second.l1_manager_id
    store._finish_write_and_reserve_read(keys, owners)  # noqa: SLF001
    assert first.report_status()["read_locked_count"] == 1
    assert second.report_status()["read_locked_count"] == 1

    result = _lookup_hit(store, keys)
    assert result.l1_owners == owners
    # Each manager handed its pin over and still holds the lookup's lock.
    assert first.report_status()["read_locked_count"] == 1
    assert second.report_status()["read_locked_count"] == 1
    first_state = first.get_object_state(keys[0])  # type: ignore[attr-defined]
    second_state = second.get_object_state(keys[1])  # type: ignore[attr-defined]
    assert first_state is not None and first_state.pending_prefill_pin_locks == 0
    assert second_state is not None and second_state.pending_prefill_pin_locks == 0

    store.finish_read(keys, l1_owners=result.l1_owners)
    assert first.report_status()["read_locked_count"] == 0
    assert second.report_status()["read_locked_count"] == 0


def test_failed_l1_admission_is_not_pinned(
    storage_factory: StorageFactory,
) -> None:
    """A key L1 refuses to admit does not acquire a pending pin."""
    store, (manager,) = storage_factory()
    rejected = key(10)
    reserved, owners = store.reserve_write([rejected], LAYOUT)
    assert set(reserved) == {rejected}
    # A mismatched tag makes L1 report KEY_NOT_EXIST for the reservation.
    store._finish_write_and_reserve_read(  # noqa: SLF001
        [rejected], owners, writer_tag="not-the-reserver"
    )
    assert manager.get_object_state(rejected) is None  # type: ignore[attr-defined]
    assert manager.report_status()["read_locked_count"] == 0
    # The original reservation is still staged and can be aborted.
    store.abort_write([rejected], owners)
    assert manager.report_status()["staging_object_count"] == 0


def test_pin_lifetime_ends_with_object_without_lookup(
    storage_factory: StorageFactory,
) -> None:
    """Removing the object removes its pending pin, so a later unmarked
    object for the same key carries no stale pin."""
    store, (manager,) = storage_factory()
    pinned = key(11)
    _pin_store(store, [pinned])
    state = manager.get_object_state(pinned)  # type: ignore[attr-defined]
    assert state is not None and state.pending_prefill_pin_locks == 1

    store.clear(force=True)
    assert manager.get_object_state(pinned) is None  # type: ignore[attr-defined]
    assert not hasattr(store, "_prefill_pins")

    reserved, owners = store.reserve_write([pinned], LAYOUT)
    assert set(reserved) == {pinned}
    store.finish_write([pinned], owners)
    new_state = manager.get_object_state(pinned)  # type: ignore[attr-defined]
    assert new_state is not None and new_state.pending_prefill_pin_locks == 0
    result = _lookup_hit(store, [pinned])
    assert result.l1_owners == owners
    assert manager.is_key_evictable(pinned) is False
    store.finish_read([pinned], l1_owners=result.l1_owners)
    assert manager.is_key_evictable(pinned) is True


def test_non_forced_clear_and_delete_keep_live_pin_and_object(
    storage_factory: StorageFactory,
) -> None:
    """Non-forced clear/delete keep a pinned key and its pin intact."""
    store, (manager,) = storage_factory()
    pinned = key(12)
    owners = _pin_store(store, [pinned])

    store.clear(force=False)
    assert manager.get_object_state(pinned) is not None  # type: ignore[attr-defined]
    assert manager.is_key_evictable(pinned) is False

    store.delete_keys(
        [pinned], l1_memory_tags=DRAM_LOCAL, l2_memory_tags=None, force=False
    )
    assert manager.get_object_state(pinned) is not None  # type: ignore[attr-defined]
    state = manager.get_object_state(pinned)  # type: ignore[attr-defined]
    assert state is not None and state.pending_prefill_pin_locks == 1

    result = _lookup_hit(store, [pinned])
    assert result.l1_owners == owners
    assert state.pending_prefill_pin_locks == 0
    assert manager.is_key_evictable(pinned) is False
    store.finish_read([pinned], l1_owners=result.l1_owners)
    assert manager.is_key_evictable(pinned) is True


def test_forced_delete_then_unmarked_restore_keeps_lookup_lock(
    storage_factory: StorageFactory,
) -> None:
    """A forced delete clears the pin so a restored object's lock is safe."""
    store, (manager,) = storage_factory()
    pinned = key(13)
    _pin_store(store, [pinned])
    store.delete_keys(
        [pinned], l1_memory_tags=DRAM_LOCAL, l2_memory_tags=None, force=True
    )
    assert manager.get_object_state(pinned) is None  # type: ignore[attr-defined]

    reserved, owners = store.reserve_write([pinned], LAYOUT)
    assert set(reserved) == {pinned}
    store.finish_write([pinned], owners)
    result = _lookup_hit(store, [pinned])
    assert result.l1_owners == owners
    assert manager.is_key_evictable(pinned) is False
    store.finish_read([pinned], l1_owners=result.l1_owners)
    assert manager.is_key_evictable(pinned) is True


def test_expired_pin_delete_and_restore_does_not_release_lock(
    storage_factory: StorageFactory,
) -> None:
    """A lapsed pin deleted with its object does not decrement a restored
    object's lookup lock."""
    store, (manager,) = storage_factory(read_ttl=1)
    pinned = key(14)
    _pin_store(store, [pinned])
    time.sleep(1.2)
    # Both the pin and its read lock lapsed, so the key is deletable.
    assert manager.delete([pinned])[pinned] == L1Error.SUCCESS

    reserved, new_owners = store.reserve_write([pinned], LAYOUT)
    assert set(reserved) == {pinned}
    store.finish_write([pinned], new_owners)

    result = _lookup_hit(store, [pinned])
    assert result.l1_owners == new_owners
    assert manager.is_key_evictable(pinned) is False
    store.finish_read([pinned], l1_owners=result.l1_owners)
    assert manager.is_key_evictable(pinned) is True


def test_delete_keys_removes_only_the_selected_owner_pin(
    storage_factory: StorageFactory, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A tag-selected forced delete removes only the selected L1 object and
    its pin."""
    store, (first, second) = storage_factory(
        num_l1=2, write_policy=ROUND_ROBIN_WRITE_POLICY
    )
    cxl_local = MemoryTags(MemorySegment.CXL, MemoryResidency.LOCAL)
    monkeypatch.setattr(second, "get_memory_tags", lambda: cxl_local)
    keys = [key(15), key(16)]
    reserved, owners = store.reserve_write(keys, LAYOUT)
    assert set(reserved) == set(keys)
    assert owners[keys[0]] == first.l1_manager_id
    assert owners[keys[1]] == second.l1_manager_id
    store._finish_write_and_reserve_read(keys, owners)  # noqa: SLF001

    store.delete_keys(
        keys, l1_memory_tags=frozenset({cxl_local}), l2_memory_tags=None, force=True
    )

    assert second.get_object_state(keys[1]) is None  # type: ignore[attr-defined]
    assert first.get_object_state(keys[0]) is not None  # type: ignore[attr-defined]
    first_state = first.get_object_state(keys[0])  # type: ignore[attr-defined]
    assert first_state is not None and first_state.pending_prefill_pin_locks == 1
    assert first.is_key_evictable(keys[0]) is False


def test_adopting_resident_object_adds_to_its_pending_pins(
    storage_factory: StorageFactory,
) -> None:
    """A second marked writer staging a resident key discards its staging
    object and records its read locks on the resident state."""
    _, (manager,) = storage_factory()
    pinned = key(17)
    assert manager.reserve_write([pinned], [False], LAYOUT, tag="first")[pinned][0] == (
        L1Error.SUCCESS
    )
    assert (
        manager.reserve_write([pinned], [False], LAYOUT, tag="second")[pinned][0]
        == L1Error.SUCCESS
    )

    first = manager._finish_write_and_reserve_read_with_pin(  # noqa: SLF001
        [pinned], tag="first"
    )
    err1, obj1 = first[pinned]
    assert err1 == L1Error.SUCCESS and obj1 is not None
    state = manager.get_object_state(pinned)  # type: ignore[attr-defined]
    assert state is not None and state.pending_prefill_pin_locks == 1

    second = manager._finish_write_and_reserve_read_with_pin(  # noqa: SLF001
        [pinned], tag="second"
    )
    err2, obj2 = second[pinned]
    assert err2 == L1Error.SUCCESS and obj2 is obj1
    assert state.pending_prefill_pin_locks == 2

    # The two pins hand over as two independent reader locks.
    assert manager.reserve_read([pinned])[pinned][0] == L1Error.SUCCESS
    assert state.pending_prefill_pin_locks == 1
    assert manager.finish_read([pinned])[pinned] == L1Error.SUCCESS
    assert manager.is_key_evictable(pinned) is False

    assert manager.reserve_read([pinned])[pinned][0] == L1Error.SUCCESS
    assert state.pending_prefill_pin_locks == 0
    assert manager.finish_read([pinned])[pinned] == L1Error.SUCCESS
    assert manager.is_key_evictable(pinned) is True


class _Lease:
    """A controllable lease for one borrowed shadow view."""

    def __init__(self) -> None:
        self.valid = True
        self.releases = 0

    def is_valid(self) -> bool:
        return self.valid and self.releases == 0

    def release(self) -> None:
        self.releases += 1

    @property
    def pair(self):
        return self.is_valid, self.release


class _Read:
    def read_many(self, region_id: int, targets: Sequence) -> "_Read":
        return self

    def is_finished(self) -> bool:
        return True

    def succeeded(self) -> bool:
        return True


def test_shadow_owner_falls_back_to_finish_write_without_pinning(
    storage_factory: StorageFactory,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Shadow views are admitted by finish_write only and never pinned."""
    stack = ExitStack()
    try:
        store, (_, shadow) = cast(
            tuple[StorageManager, tuple[BaseL1Manager, ...]],
            storage_factory(write_policy=SCRIPTED_WRITE_POLICY, shadow=True),
        )
        assert isinstance(shadow, ShadowL1Manager)
        ScriptedWritePolicy.answer = lambda keys, l1_managers: {
            l1_managers[1].l1_manager_id: list(keys)
        }
        stack.callback(setattr, ScriptedWritePolicy, "answer", None)

        pinned = key(18)
        reserved, owners = store.reserve_write([pinned], LAYOUT)
        assert owners[pinned] == shadow.l1_manager_id
        obj = reserved[pinned]
        assert isinstance(obj, BorrowedMemoryObj)
        lease = _Lease()
        obj.bind(lease.pair, read_many=_Read().read_many, address=0, source="peer")

        finish_write = MagicMock(wraps=shadow.finish_write)
        monkeypatch.setattr(shadow, "finish_write", finish_write)

        store._finish_write_and_reserve_read([pinned], owners)  # noqa: SLF001

        finish_write.assert_called_once_with([pinned], tag="storage_manager")
        assert shadow.report_status()["read_locked_count"] == 0
        state = shadow.get_object_state(pinned)  # type: ignore[attr-defined]
        assert state is not None and state.pending_prefill_pin_locks == 0
        assert lease.releases == 0
    finally:
        stack.close()


def test_missing_or_unregistered_owner_raises(
    storage_factory: StorageFactory,
) -> None:
    """Like finish_write, an owner-less key is rejected."""
    store, _ = storage_factory()
    unknown = key(19)
    with pytest.raises(ValueError, match="no registered L1 owner"):
        store._finish_write_and_reserve_read([unknown], {})  # noqa: SLF001
    with pytest.raises(ValueError, match="no registered L1 owner"):
        store._finish_write_and_reserve_read(  # noqa: SLF001
            [unknown], {unknown: UNREGISTERED_L1}
        )
