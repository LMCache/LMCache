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
    MemorySegment,
    ObjectKey,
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
