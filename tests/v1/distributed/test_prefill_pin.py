# SPDX-License-Identifier: Apache-2.0
"""Prefill write pins survive eviction until a lookup on the same server takes
its own read lock, then hand that lock over."""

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
    request_id: str | None = None,
) -> dict[ObjectKey, L1ManagerId]:
    """Reserve and finish ``keys`` through the prefill-pin API."""
    reserved, owners = store.reserve_write(keys, LAYOUT)
    assert set(reserved) == set(keys)
    store.finish_write_and_reserve_read(keys, owners, request_id=request_id)
    return owners


def _lookup_hit(store: StorageManager, keys: list[ObjectKey]) -> PrefetchResult:
    """Run one lookup and return its completed result."""
    handle = store.submit_prefetch_task(single_row_spec(keys, LAYOUT))
    result = store.query_prefetch_status(handle)
    assert result is not None
    return result


def test_pin_survives_lru_eviction_and_hands_over_to_lookup(
    storage_factory: StorageFactory,
) -> None:
    """A pinned prefill key outlives LRU pressure, a lookup hands the pin
    over to its own lock, and the released key becomes deletable."""
    store, (manager,) = storage_factory(
        size=2 * OBJECT_BYTES,
        eviction=EvictionConfig("LRU", trigger_watermark=0.01, eviction_ratio=1.0),
    )
    pinned = key(1)
    filler = key(2)
    owners = _pin_store(store, [pinned], request_id="prefill-1")

    # The pin holds one read lock but is not prefetch-locked bytes.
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

    # Decode lookup on the same server locks the key, then the pin hands over.
    handle = store.submit_prefetch_task(single_row_spec([pinned], LAYOUT))
    result = store.query_prefetch_status(handle)
    assert result is not None
    assert result.l1_owners == {pinned: owners[pinned]}
    # One lock remains: the decode lookup's own lock.
    assert manager.report_status()["read_locked_count"] == 1
    assert manager.is_key_evictable(pinned) is False
    assert manager.get_prefetch_locked_bytes() == OBJECT_BYTES

    # Releasing the decode lock leaves the key unlocked and deletable.
    store.finish_read([pinned], l1_owners=result.l1_owners)
    assert manager.report_status()["read_locked_count"] == 0
    assert manager.is_key_evictable(pinned) is True
    assert manager.delete([pinned])[pinned] == L1Error.SUCCESS


def test_handover_is_idempotent_and_spares_decode_locks(
    storage_factory: StorageFactory,
) -> None:
    """A repeated handover does not release the lookup's own read locks."""
    store, (manager,) = storage_factory()
    pinned = key(3)
    owners = _pin_store(store, [pinned])
    owner = owners[pinned]

    handle = store.submit_prefetch_task(
        single_row_spec([pinned], LAYOUT, num_kv_readers=2)
    )
    result = store.query_prefetch_status(handle)
    assert result is not None
    assert result.l1_owners == {pinned: owner}
    # Pin (1) released, two decode readers remain: one locked object.
    assert manager.report_status()["read_locked_count"] == 1

    # A second handover finds no pending pin and changes nothing.
    store._handover_prefill_pins(owner, [pinned])
    assert manager.report_status()["read_locked_count"] == 1
    assert manager.is_key_evictable(pinned) is False

    result_owners = result.l1_owners
    store.finish_read([pinned], read_locks=1, l1_owners=result_owners)
    assert manager.report_status()["read_locked_count"] == 1
    store.finish_read([pinned], read_locks=1, l1_owners=result_owners)
    assert manager.report_status()["read_locked_count"] == 0
    assert manager.is_key_evictable(pinned) is True


def test_expired_pin_is_dropped_without_releasing_lookup_lock(
    storage_factory: StorageFactory,
) -> None:
    """A pin past the L1 read TTL is dropped and does not decrement the
    lookup lock that replaced it."""
    store, (manager,) = storage_factory(read_ttl=1)
    pinned = key(4)
    owners = _pin_store(store, [pinned])
    time.sleep(1.2)

    handle = store.submit_prefetch_task(single_row_spec([pinned], LAYOUT))
    result = store.query_prefetch_status(handle)
    assert result is not None
    assert result.l1_owners == {pinned: owners[pinned]}
    # Only the fresh lookup lock is held; the expired pin was not released.
    assert manager.report_status()["read_locked_count"] == 1
    assert manager.is_key_evictable(pinned) is False

    store.finish_read([pinned], l1_owners=result.l1_owners)
    assert manager.report_status()["read_locked_count"] == 0


def test_pin_tracks_each_owner_and_hands_over_per_owner(
    storage_factory: StorageFactory,
) -> None:
    """Keys pinned in two L1 managers are handed over in the manager each
    lookup hits."""
    store, (first, second) = storage_factory(
        num_l1=2, write_policy=ROUND_ROBIN_WRITE_POLICY
    )
    keys = [key(7), key(8)]
    reserved, owners = store.reserve_write(keys, LAYOUT)
    assert set(reserved) == set(keys)
    assert owners[keys[0]] == first.l1_manager_id
    assert owners[keys[1]] == second.l1_manager_id
    store.finish_write_and_reserve_read(keys, owners, request_id="prefill-2")
    assert first.report_status()["read_locked_count"] == 1
    assert second.report_status()["read_locked_count"] == 1

    handle = store.submit_prefetch_task(single_row_spec(keys, LAYOUT))
    result = store.query_prefetch_status(handle)
    assert result is not None
    assert result.l1_owners == owners
    # Each manager released its pin but still holds the lookup's own lock.
    assert first.report_status()["read_locked_count"] == 1
    assert second.report_status()["read_locked_count"] == 1

    store.finish_read(keys, l1_owners=result.l1_owners)
    assert first.report_status()["read_locked_count"] == 0
    assert second.report_status()["read_locked_count"] == 0


def test_failed_l1_admission_is_not_registered_as_pin(
    storage_factory: StorageFactory,
) -> None:
    """A key L1 refuses to admit is not recorded as a pending pin."""
    store, (manager,) = storage_factory()
    rejected = key(9)
    reserved, owners = store.reserve_write([rejected], LAYOUT)
    assert set(reserved) == {rejected}
    # A mismatched tag makes L1 report KEY_NOT_EXIST for the reservation.
    store.finish_write_and_reserve_read(
        [rejected], owners, writer_tag="not-the-reserver"
    )
    assert store._prefill_pins == {}
    assert manager.report_status()["read_locked_count"] == 0
    # The original reservation is still staged and can be aborted.
    store.abort_write([rejected], owners)
    assert manager.report_status()["staging_object_count"] == 0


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

        pinned = key(5)
        reserved, owners = store.reserve_write([pinned], LAYOUT)
        assert owners[pinned] == shadow.l1_manager_id
        obj = reserved[pinned]
        assert isinstance(obj, BorrowedMemoryObj)
        lease = _Lease()
        obj.bind(lease.pair, read_many=_Read().read_many, address=0, source="peer")

        finish_write = MagicMock(wraps=shadow.finish_write)
        forbidden = MagicMock()
        monkeypatch.setattr(shadow, "finish_write", finish_write)
        monkeypatch.setattr(shadow, "finish_write_and_reserve_read", forbidden)

        store.finish_write_and_reserve_read([pinned], owners, request_id="shadow")

        finish_write.assert_called_once_with([pinned], tag="storage_manager")
        forbidden.assert_not_called()
        assert shadow.report_status()["read_locked_count"] == 0
        assert shadow.get_object_state(pinned) is not None  # type: ignore[attr-defined]
        assert lease.releases == 0
        assert store._prefill_pins == {}
    finally:
        stack.close()


def test_missing_or_unregistered_owner_raises(
    storage_factory: StorageFactory,
) -> None:
    """Like finish_write, an owner-less key is rejected."""
    store, _ = storage_factory()
    unknown = key(6)
    with pytest.raises(ValueError, match="no registered L1 owner"):
        store.finish_write_and_reserve_read([unknown], {})
    with pytest.raises(ValueError, match="no registered L1 owner"):
        store.finish_write_and_reserve_read([unknown], {unknown: UNREGISTERED_L1})


# ---------------------------------------------------------------------------
# Pin lifetime across forced clear / delete and object replacement
# ---------------------------------------------------------------------------


def test_forced_clear_then_unmarked_restore_keeps_lookup_lock(
    storage_factory: StorageFactory,
) -> None:
    """Reviewer sequence 1: an unmarked restore after a forced clear must not
    have its lookup lock released by the old pin."""
    store, (manager,) = storage_factory()
    pinned = key(10)
    _pin_store(store, [pinned], request_id="prefill-clear")
    assert manager.report_status()["read_locked_count"] == 1

    store.clear(force=True)
    assert manager.get_object_state(pinned) is None  # type: ignore[attr-defined]
    assert store._prefill_pins == {}

    reserved, owners = store.reserve_write([pinned], LAYOUT)
    assert set(reserved) == {pinned}
    store.finish_write([pinned], owners)
    assert manager.report_status()["read_locked_count"] == 0

    result = _lookup_hit(store, [pinned])
    assert result.l1_owners == owners
    # Only the lookup's own lock is held and keeps the key un-evictable.
    assert manager.is_key_evictable(pinned) is False
    store.finish_read([pinned], l1_owners=result.l1_owners)
    assert manager.is_key_evictable(pinned) is True


def test_forced_clear_then_marked_restore_tracks_each_lookup_lock(
    storage_factory: StorageFactory,
) -> None:
    """Reviewer sequence 2: a marked restore after a forced clear keeps its
    own pin, and two lookups release only that pin."""
    store, (manager,) = storage_factory()
    pinned = key(11)
    _pin_store(store, [pinned], request_id="prefill-old")
    store.clear(force=True)

    owners = _pin_store(store, [pinned], request_id="prefill-new")
    assert manager.report_status()["read_locked_count"] == 1

    first = _lookup_hit(store, [pinned])
    assert first.l1_owners == owners
    # The new pin handed over; the first lookup's own lock remains.
    assert manager.is_key_evictable(pinned) is False
    assert store._prefill_pins == {}

    second = _lookup_hit(store, [pinned])
    assert second.l1_owners == owners
    assert manager.is_key_evictable(pinned) is False

    store.finish_read([pinned], l1_owners=first.l1_owners)
    assert manager.is_key_evictable(pinned) is False
    store.finish_read([pinned], l1_owners=second.l1_owners)
    assert manager.is_key_evictable(pinned) is True


def test_forced_delete_keys_drops_pin_for_restored_object(
    storage_factory: StorageFactory,
) -> None:
    """A forced delete clears the pin so a restored object's lock is safe."""
    store, (manager,) = storage_factory()
    pinned = key(12)
    _pin_store(store, [pinned], request_id="prefill-delete")
    store.delete_keys(
        [pinned], l1_memory_tags=DRAM_LOCAL, l2_memory_tags=None, force=True
    )
    assert manager.get_object_state(pinned) is None  # type: ignore[attr-defined]
    assert store._prefill_pins == {}

    reserved, owners = store.reserve_write([pinned], LAYOUT)
    assert set(reserved) == {pinned}
    store.finish_write([pinned], owners)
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
    pinned = key(13)
    owners = _pin_store(store, [pinned], request_id="prefill-keep")
    owner = owners[pinned]
    pin_key = (owner, pinned)
    pins_before = list(store._prefill_pins[pin_key])

    store.clear(force=False)
    assert manager.get_object_state(pinned) is not None  # type: ignore[attr-defined]
    assert manager.is_key_evictable(pinned) is False
    assert store._prefill_pins[pin_key] == pins_before

    store.delete_keys(
        [pinned], l1_memory_tags=DRAM_LOCAL, l2_memory_tags=None, force=False
    )
    assert manager.get_object_state(pinned) is not None  # type: ignore[attr-defined]
    assert store._prefill_pins[pin_key] == pins_before

    result = _lookup_hit(store, [pinned])
    assert result.l1_owners == owners
    assert manager.is_key_evictable(pinned) is False
    assert pin_key not in store._prefill_pins
    store.finish_read([pinned], l1_owners=result.l1_owners)
    assert manager.is_key_evictable(pinned) is True


def test_repeated_marked_admission_adopts_resident_token(
    storage_factory: StorageFactory,
) -> None:
    """A second marked admission of a resident key locks the resident object
    and registers its token, keeping two independent pins."""
    store, (manager,) = storage_factory()
    pinned = key(14)
    owners = _pin_store(store, [pinned], request_id="first")
    owner = owners[pinned]
    state = manager.get_object_state(pinned)  # type: ignore[attr-defined]
    assert state is not None
    resident_token = state.token  # type: ignore[attr-defined]

    staged = manager.reserve_write(
        [pinned], [False], LAYOUT, tag="storage_manager", allow_resident=True
    )
    assert staged[pinned][0] == L1Error.SUCCESS
    store.finish_write_and_reserve_read([pinned], {pinned: owner}, request_id="second")

    assert manager.get_object_state(pinned) is state  # type: ignore[attr-defined]
    pins = store._prefill_pins[(owner, pinned)]
    assert [pin.request_id for pin in pins] == ["first", "second"]
    assert [pin.token for pin in pins] == [resident_token, resident_token]

    first = _lookup_hit(store, [pinned])
    assert manager.is_key_evictable(pinned) is False
    store.finish_read([pinned], l1_owners=first.l1_owners)
    # The second pin still holds its lock.
    assert manager.is_key_evictable(pinned) is False

    second = _lookup_hit(store, [pinned])
    assert manager.is_key_evictable(pinned) is False
    store.finish_read([pinned], l1_owners=second.l1_owners)
    assert manager.is_key_evictable(pinned) is True
    assert (owner, pinned) not in store._prefill_pins


def test_stale_token_pin_does_not_release_replaced_object_lock(
    storage_factory: StorageFactory,
) -> None:
    """A pin left behind by a manager-level forced clear cannot decrement a
    replaced object's read lock."""
    store, (manager,) = storage_factory()
    pinned = key(15)
    owners = _pin_store(store, [pinned], request_id="stale")
    owner = owners[pinned]
    stale_pin = store._prefill_pins[(owner, pinned)][0]
    # Bypass StorageManager.clear so the old pin stays registered, as it can
    # when the L1 object disappears while the pin bookkeeping races it.
    manager.clear(force=True)
    assert store._prefill_pins[(owner, pinned)] == [stale_pin]

    reserved, new_owners = store.reserve_write([pinned], LAYOUT)
    assert set(reserved) == {pinned}
    store.finish_write([pinned], new_owners)
    new_state = manager.get_object_state(pinned)  # type: ignore[attr-defined]
    assert new_state is not None and new_state.token != stale_pin.token  # type: ignore[attr-defined]

    result = _lookup_hit(store, [pinned])
    assert result.l1_owners == new_owners
    # The stale pin was dropped without releasing the lookup's own lock.
    assert manager.is_key_evictable(pinned) is False
    assert (owner, pinned) not in store._prefill_pins
    store.finish_read([pinned], l1_owners=result.l1_owners)
    assert manager.is_key_evictable(pinned) is True


def test_handover_skips_stale_pin_and_finds_matching_new_pin(
    storage_factory: StorageFactory,
) -> None:
    """With a stale pin ahead of a new pin for the same key, handover skips
    the stale one and still releases the matching new pin."""
    store, (manager,) = storage_factory()
    pinned = key(16)
    owners = _pin_store(store, [pinned], request_id="old")
    owner = owners[pinned]
    stale_pin = store._prefill_pins[(owner, pinned)][0]
    manager.clear(force=True)

    _pin_store(store, [pinned], request_id="new")
    pins = store._prefill_pins[(owner, pinned)]
    assert len(pins) == 2
    assert pins[0] is stale_pin
    assert pins[1].token != stale_pin.token  # type: ignore[attr-defined]

    result = _lookup_hit(store, [pinned])
    assert result.l1_owners == owners
    # Only the new pin's lock was released; the lookup's lock remains.
    assert manager.is_key_evictable(pinned) is False
    assert (owner, pinned) not in store._prefill_pins
    store.finish_read([pinned], l1_owners=result.l1_owners)
    assert manager.is_key_evictable(pinned) is True


def test_handover_warning_stops_after_first_failed_pin(
    storage_factory: StorageFactory, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A non-stale handover failure consumes at most one live pin per key."""
    store, (manager,) = storage_factory()
    pinned = key(18)
    owners = _pin_store(store, [pinned], request_id="first")
    owner = owners[pinned]
    staged = manager.reserve_write(
        [pinned], [False], LAYOUT, tag="storage_manager", allow_resident=True
    )
    assert staged[pinned][0] == L1Error.SUCCESS
    store.finish_write_and_reserve_read([pinned], {pinned: owner}, request_id="second")
    assert len(store._prefill_pins[(owner, pinned)]) == 2

    finish_read = MagicMock(return_value=L1Error.KEY_IN_WRONG_STATE)
    monkeypatch.setattr(manager, "_finish_read_if_object_token", finish_read)

    store._handover_prefill_pins(owner, [pinned])

    finish_read.assert_called_once()
    assert len(store._prefill_pins[(owner, pinned)]) == 1


def test_expired_pin_after_ttl_delete_and_restore_does_not_release_lock(
    storage_factory: StorageFactory,
) -> None:
    """An expired pin dropped on handover does not decrement a restored
    object's lookup lock."""
    store, (manager,) = storage_factory(read_ttl=1)
    pinned = key(17)
    owners = _pin_store(store, [pinned], request_id="expired")
    owner = owners[pinned]
    time.sleep(1.2)
    # Both the pin and its read lock lapsed, so the key is deletable.
    assert manager.delete([pinned])[pinned] == L1Error.SUCCESS

    reserved, new_owners = store.reserve_write([pinned], LAYOUT)
    assert set(reserved) == {pinned}
    store.finish_write([pinned], new_owners)

    result = _lookup_hit(store, [pinned])
    assert result.l1_owners == new_owners
    assert manager.is_key_evictable(pinned) is False
    assert (owner, pinned) not in store._prefill_pins
    store.finish_read([pinned], l1_owners=result.l1_owners)
    assert manager.is_key_evictable(pinned) is True


def test_delete_keys_cleans_only_the_selected_owner_pin(
    storage_factory: StorageFactory, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A tag-selected delete clears pins only for the selected L1 manager."""
    store, (first, second) = storage_factory(
        num_l1=2, write_policy=ROUND_ROBIN_WRITE_POLICY
    )
    cxl_local = MemoryTags(MemorySegment.CXL, MemoryResidency.LOCAL)
    monkeypatch.setattr(second, "get_memory_tags", lambda: cxl_local)
    keys = [key(18), key(19)]
    reserved, owners = store.reserve_write(keys, LAYOUT)
    assert set(reserved) == set(keys)
    assert owners[keys[0]] == first.l1_manager_id
    assert owners[keys[1]] == second.l1_manager_id
    store.finish_write_and_reserve_read(keys, owners, request_id="multi")
    first_pins_before = list(store._prefill_pins[(first.l1_manager_id, keys[0])])

    store.delete_keys(
        keys, l1_memory_tags=frozenset({cxl_local}), l2_memory_tags=None, force=True
    )

    assert second.get_object_state(keys[1]) is None  # type: ignore[attr-defined]
    assert (second.l1_manager_id, keys[1]) not in store._prefill_pins
    assert first.get_object_state(keys[0]) is not None  # type: ignore[attr-defined]
    assert store._prefill_pins[(first.l1_manager_id, keys[0])] == first_pins_before
    assert first.is_key_evictable(keys[0]) is False


def test_l1_admission_returns_resident_token_on_adoption(
    storage_factory: StorageFactory,
) -> None:
    """A second writer adopting a resident object returns the resident
    token, not the discarded staging object's token."""
    _, (manager,) = storage_factory()
    pinned = key(20)
    assert manager.reserve_write([pinned], [False], LAYOUT, tag="first")[pinned][0] == (
        L1Error.SUCCESS
    )
    assert (
        manager.reserve_write([pinned], [False], LAYOUT, tag="second")[pinned][0]
        == L1Error.SUCCESS
    )

    first = manager._finish_write_and_reserve_read_with_tokens(  # noqa: SLF001
        [pinned], tag="first"
    )
    err1, obj1, token1 = first[pinned]
    assert err1 == L1Error.SUCCESS and obj1 is not None and token1 is not None
    state = manager.get_object_state(pinned)  # type: ignore[attr-defined]
    assert state is not None and state.token == token1  # type: ignore[attr-defined]

    second = manager._finish_write_and_reserve_read_with_tokens(  # noqa: SLF001
        [pinned], tag="second"
    )
    err2, obj2, token2 = second[pinned]
    assert err2 == L1Error.SUCCESS
    assert obj2 is obj1
    assert token2 == token1

    # Two read locks were taken; release them one at a time.
    assert manager.finish_read([pinned], read_locks=1)[pinned] == L1Error.SUCCESS
    assert manager.is_key_evictable(pinned) is False
    assert manager.finish_read([pinned], read_locks=1)[pinned] == L1Error.SUCCESS
    assert manager.is_key_evictable(pinned) is True


def test_l1_finish_read_if_object_token_rejects_stale_token(
    storage_factory: StorageFactory,
) -> None:
    """The token-checked finish_read never releases a replaced object's lock."""
    _, (manager,) = storage_factory()
    pinned = key(21)
    manager.reserve_write([pinned], [False], LAYOUT)
    admission = manager._finish_write_and_reserve_read_with_tokens(  # noqa: SLF001
        [pinned]
    )
    err, _obj, old_token = admission[pinned]
    assert err == L1Error.SUCCESS and old_token is not None
    manager.finish_read([pinned])
    assert manager.delete([pinned])[pinned] == L1Error.SUCCESS

    manager.reserve_write([pinned], [False], LAYOUT)
    manager.finish_write([pinned])
    assert manager.reserve_read([pinned])[pinned][0] == L1Error.SUCCESS
    new_token = manager._object_token(pinned)  # noqa: SLF001
    assert new_token is not None and new_token != old_token

    assert (
        manager._finish_read_if_object_token(pinned, old_token)  # noqa: SLF001
        == L1Error.KEY_NOT_EXIST
    )
    assert manager.is_key_evictable(pinned) is False
    assert (
        manager._finish_read_if_object_token(pinned, new_token)  # noqa: SLF001
        == L1Error.SUCCESS
    )
    assert manager.is_key_evictable(pinned) is True
    # A matching token on an unlocked object keeps finish_read's semantics.
    assert (
        manager._finish_read_if_object_token(pinned, new_token)  # noqa: SLF001
        == L1Error.KEY_IN_WRONG_STATE
    )


def test_close_clears_prefill_pins(storage_factory: StorageFactory) -> None:
    """Closing the storage manager drops every pending pin."""
    # The fixture installs CPU allocators; this store is closed once, here.
    store = StorageManager(
        StorageManagerConfig(
            l1_manager_config=L1ManagerConfig(
                L1MemoryManagerConfig(
                    size_in_bytes=1 << 20, use_lazy=False, shm_name=""
                )
            ),
            eviction_config=EvictionConfig("noop"),
        )
    )
    _pin_store(store, [key(22)], request_id="prefill-close")
    assert store._prefill_pins

    store.close()
    assert store._prefill_pins == {}
