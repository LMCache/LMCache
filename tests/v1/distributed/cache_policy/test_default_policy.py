# SPDX-License-Identifier: Apache-2.0
"""The default policy evicts what the eviction controllers evict today."""

# Standard
from contextlib import closing
from unittest.mock import MagicMock, call
import random
import threading

# Third Party
import pytest
import torch

# First Party
from lmcache.v1.distributed.api import (
    REPLACES_UNFULL_CHUNK_ATTRIBUTE,
    CacheEvent,
    CacheEventType,
    MemoryLayoutDesc,
    MemoryResidency,
    MemorySegment,
    MemoryTags,
    ObjectKey,
    Tier,
)
from lmcache.v1.distributed.cache_policy.actions import Delete
from lmcache.v1.distributed.cache_policy.default_policy import DefaultCachePolicy
from lmcache.v1.distributed.cache_policy.view import (
    CacheView,
    LocationInfo,
    LocationStatus,
)
from lmcache.v1.distributed.config import (
    EvictionConfig,
    L1ManagerConfig,
    L1MemoryManagerConfig,
)
from lmcache.v1.distributed.internal_api import L1ManagerListener
from lmcache.v1.distributed.l1_manager import DramL1Manager
from lmcache.v1.distributed.l2_adapters.base import AdapterUsage, L2AdapterInterface
from lmcache.v1.distributed.l2_adapters.config import L2AdapterConfigBase
from lmcache.v1.distributed.l2_adapters.mock_l2_adapter import MockL2AdapterConfig
from lmcache.v1.distributed.storage_controllers.eviction_controller import (
    L1EvictionController,
    L2AdapterEvictionState,
    L2EvictionController,
)

L1 = MemoryTags(MemorySegment.DRAM, MemoryResidency.LOCAL, id="_default")
OTHER_L1 = MemoryTags(MemorySegment.CXL, MemoryResidency.LOCAL, id="cxl")
L2 = MemoryTags(MemorySegment.STORAGE, MemoryResidency.REMOTE, id="s3")
LAYOUT = MemoryLayoutDesc([torch.Size([1024])], [torch.float32])  # 4 KiB


def _keys(*chunks: int) -> list[ObjectKey]:
    return [ObjectKey(ObjectKey.IntHash2Bytes(i), "policy-test", 0) for i in chunks]


def _l1_config(eviction: EvictionConfig) -> L1ManagerConfig:
    """An L1 with room for 40 objects of ``LAYOUT``."""
    memory = L1MemoryManagerConfig(size_in_bytes=40 * 4096, use_lazy=False, shm_name="")
    return L1ManagerConfig(memory_config=memory, eviction=eviction)


def _l2_config(eviction: EvictionConfig | None) -> L2AdapterConfigBase:
    config = MockL2AdapterConfig(max_size_gb=1, mock_bandwidth_gb=1)
    config.eviction_config = eviction
    return config


class _View(CacheView):
    """Locations whose used and total bytes the test sets. Without them, a
    location is one that was removed after the view listed it."""

    def __init__(
        self, *locations: tuple[MemoryTags, L1ManagerConfig | L2AdapterConfigBase]
    ) -> None:
        self._infos = [LocationInfo("server", tags, c) for tags, c in locations]
        self.usage = {tags.id: (90, 100) for tags, _ in locations}

    def locations(self, tier: Tier = Tier.ALL) -> list[LocationInfo]:
        return self._infos

    def info(self, location: MemoryTags) -> LocationInfo:
        self.status(location)
        return next(info for info in self._infos if info.tags == location)

    def status(self, location: MemoryTags) -> LocationStatus:
        return LocationStatus(*self.usage[location.id], draining=False)


class _Events(L1ManagerListener):
    """Sends an L1 manager's callbacks to a policy as events."""

    def __init__(self, policy: DefaultCachePolicy) -> None:
        self._policy = policy
        self.deleted: list[ObjectKey] = []

    def on_l1_keys_reserved_read(self, keys: list[ObjectKey]) -> None:
        pass

    def on_l1_keys_read_finished(self, keys: list[ObjectKey]) -> None:
        pass

    def on_l1_keys_reserved_write(self, keys: list[ObjectKey]) -> None:
        _send(self._policy, CacheEventType.RESERVE, L1, keys)

    def on_l1_keys_write_finished(self, keys: list[ObjectKey]) -> None:
        _send(self._policy, CacheEventType.STORE, L1, keys)

    def on_l1_keys_finish_write_and_reserve_read(self, keys: list[ObjectKey]) -> None:
        _send(self._policy, CacheEventType.STORE, L1, keys)

    def on_l1_keys_deleted_by_manager(self, keys: list[ObjectKey]) -> None:
        self.deleted.extend(keys)
        _send(self._policy, CacheEventType.DELETE, L1, keys)

    def on_l1_keys_accessed(self, keys: list[ObjectKey]) -> None:
        _send(self._policy, CacheEventType.ACCESS, L1, keys)


class _OnePass(threading.Event):
    """A stop flag that ends a controller's loop after one pass."""

    def wait(self, timeout: float | None = None) -> bool:
        ended = self.is_set()
        self.set()
        return ended


def _run_one_pass(controller: L1EvictionController | L2EvictionController) -> None:
    """Run the controller's own loop once, in this thread and without a wait."""
    controller._stop_flag = _OnePass()
    controller._eviction_loop()


def _send(
    policy: DefaultCachePolicy,
    event_type: CacheEventType,
    location: MemoryTags,
    keys: list[ObjectKey],
) -> None:
    policy.on_event(CacheEvent(event_type, location, keys, [0] * len(keys)))


def _write(l1: DramL1Manager, keys: list[ObjectKey]) -> None:
    reserved = l1.reserve_write(keys, [False] * len(keys), LAYOUT)
    l1.finish_write([key for key in keys if reserved[key][1] is not None])


def _victims(policy: DefaultCachePolicy) -> dict[str, list[ObjectKey]]:
    """Ask the policy once: the keys it wants deleted, by location id."""
    victims = {}
    for action in policy.get_eviction_actions():
        assert isinstance(action, Delete)
        victims[action.location.id] = action.keys
    return victims


@pytest.mark.parametrize(
    "eviction",
    [
        EvictionConfig("LRU", trigger_watermark=0.6, eviction_ratio=0.25),
        EvictionConfig("FIFO", trigger_watermark=0.95, eviction_ratio=0.05),
        EvictionConfig("ARC", trigger_watermark=0.6, eviction_ratio=0.25),
        EvictionConfig("noop", trigger_watermark=0.6),
    ],
    ids=lambda eviction: eviction.eviction_policy,
)
def test_real_l1_loses_the_keys_its_controller_deletes(
    eviction: EvictionConfig,
) -> None:
    """In a random run of writes, hits and deletes, the policy names on every
    tick the keys that L1EvictionController then deletes, in the same order."""
    rng = random.Random(6958)
    evicting_ticks = 0
    with closing(DramL1Manager(_l1_config(eviction))) as l1:
        view = _View((L1, l1.config))
        policy = DefaultCachePolicy(view)
        events = _Events(policy)
        l1.register_listener(events)
        controller = L1EvictionController(l1, eviction)
        for _ in range(400):
            first = rng.randrange(120)
            keys = _keys(*range(first, first + rng.randint(1, 5)))
            operation = rng.choice(["write", "write", "hit", "delete"])
            if operation == "write":
                # Read by FIFO, ignored by the others.
                replaced = _keys(rng.randrange(120))[0].chunk_hash
                keys[0].extra_attributes[REPLACES_UNFULL_CHUNK_ATTRIBUTE] = replaced
                _write(l1, keys)
            elif operation == "hit":
                l1.touch_keys(keys)
            else:
                l1.delete(keys[:1])

            view.usage[L1.id] = l1.get_memory_usage()
            victims = _victims(policy)
            events.deleted.clear()
            _run_one_pass(controller)
            assert victims == ({L1.id: events.deleted} if events.deleted else {})
            evicting_ticks += bool(victims)

    assert (evicting_ticks > 40) == (eviction.eviction_policy != "noop")


def test_real_l1_keeps_evicting_behind_locked_keys() -> None:
    """The controller skips locked keys while it picks. The policy cannot see a
    lock: it steps over the keys that the L1 refused on an earlier tick."""
    keys = _keys(*range(10))
    eviction = EvictionConfig("LRU", trigger_watermark=0.1, eviction_ratio=0.3)
    with closing(DramL1Manager(_l1_config(eviction))) as l1:
        view = _View((L1, l1.config))
        policy = DefaultCachePolicy(view)
        l1.register_listener(_Events(policy))
        for key in keys:
            _write(l1, [key])
        l1.reserve_read(keys[:4])

        ticks = []
        for _ in range(3):
            view.usage[L1.id] = l1.get_memory_usage()
            ticks.append(_victims(policy)[L1.id])
            l1.delete(ticks[-1])

        assert ticks == [keys[0:3], keys[3:6], keys[6:8]]
        left = [key for key in keys if l1.get_object_state(key) is not None]
        assert left == keys[:4] + keys[8:]


def test_a_refused_key_is_named_again() -> None:
    """When no other key is left, after its next event, and once the L1 has
    been below its watermark."""
    view = _View((L1, _l1_config(EvictionConfig("LRU"))))
    policy = DefaultCachePolicy(view)
    a, b = _keys(1, 2)
    _send(policy, CacheEventType.RESERVE, L1, [a])  # a write that never finished
    _send(policy, CacheEventType.STORE, L1, [b])

    ticks = [_victims(policy).get(L1.id) for _ in range(4)]
    assert ticks == [[a], [b], None, [a]]

    _send(policy, CacheEventType.ACCESS, L1, [a])
    assert [_victims(policy)[L1.id] for _ in range(2)] == [[b], [a]]

    view.usage[L1.id] = (10, 100)
    assert _victims(policy) == {}
    view.usage[L1.id] = (90, 100)
    assert _victims(policy) == {L1.id: [b]}


def test_an_l2_is_asked_again_for_keys_it_is_still_deleting() -> None:
    """An L2 only submits a delete. Stepping over those keys as for an L1 would
    empty a slow adapter; the controller asks for the same keys again, too."""
    eviction = EvictionConfig("LRU", eviction_ratio=0.2)
    adapter = MagicMock(spec=L2AdapterInterface)
    adapter.get_usage.return_value = AdapterUsage(90, 100)
    controller = L2EvictionController([L2AdapterEvictionState(0, adapter, eviction)])
    listener = adapter.register_listener.call_args.args[0]
    policy = DefaultCachePolicy(_View((L2, _l2_config(eviction))))
    keys = _keys(*range(10))
    listener.on_l2_keys_stored(keys, [1] * 10)
    _send(policy, CacheEventType.STORE, L2, keys)

    ticks: list[list[ObjectKey]] = []
    for tick in range(3):
        if tick == 2:
            listener.on_l2_keys_deleted(ticks[0])
            _send(policy, CacheEventType.DELETE, L2, ticks[0])
        ticks.append(_victims(policy)[L2.id])
        _run_one_pass(controller)

    assert ticks == [[keys[9], keys[8]], [keys[9], keys[8]], [keys[7]]]
    assert adapter.delete.call_args_list == [call(victims) for victims in ticks]


@pytest.mark.parametrize(
    ("location", "config", "usage", "evicted"),
    [
        (L1, _l1_config(EvictionConfig("LRU", 0.8, 0.5)), (80, 100), 2),
        (L1, _l1_config(EvictionConfig("LRU", 0.8, 0.5)), (79, 100), 0),
        (L1, _l1_config(EvictionConfig("noop")), (100, 100), 0),
        (L1, _l1_config(EvictionConfig("LRU", 0.0)), (0, 0), 0),
        (L2, _l2_config(EvictionConfig("LRU", 0.8, 0.1)), (95, 100), 1),
        (L2, _l2_config(EvictionConfig("LRU")), (95, 0), 0),
        (L2, _l2_config(None), (100, 100), 0),
    ],
    ids=[
        "at its watermark",
        "below its watermark",
        "never evicted, as a shared Device-DAX L1",
        "without memory, as a shadow L1",
        "ratio below one key",
        "L2 of unknown capacity",
        "L2 without eviction settings",
    ],
)
def test_a_location_is_evicted_by_its_own_settings(
    location: MemoryTags,
    config: L1ManagerConfig | L2AdapterConfigBase,
    usage: tuple[int, int],
    evicted: int,
) -> None:
    """Next to an L1 with other settings, which loses all four keys."""
    neighbour = _l1_config(EvictionConfig("FIFO", 0.5, 1.0))
    view = _View((location, config), (OTHER_L1, neighbour))
    view.usage[location.id] = usage
    policy = DefaultCachePolicy(view)
    keys = _keys(0, 1, 2, 3)
    for key in keys:
        _send(policy, CacheEventType.STORE, location, [key])
        _send(policy, CacheEventType.STORE, OTHER_L1, [key])

    expected = {OTHER_L1.id: keys}
    if evicted:
        expected[location.id] = keys[:evicted]
    assert _victims(policy) == expected


def test_a_removed_location_is_skipped_and_forgotten() -> None:
    """A new adapter under the same id starts with an empty history."""
    view = _View((L2, _l2_config(EvictionConfig("LRU", eviction_ratio=1.0))))
    policy = DefaultCachePolicy(view)
    _send(policy, CacheEventType.STORE, L2, _keys(1))

    usage = view.usage.pop(L2.id)
    assert _victims(policy) == {}
    _send(policy, CacheEventType.CONFIG, L2, [])

    view.usage[L2.id] = usage
    _send(policy, CacheEventType.STORE, L2, _keys(2))
    assert _victims(policy) == {L2.id: _keys(2)}


def test_eviction_by_tenant_quota_is_rejected() -> None:
    with pytest.raises(ValueError, match="s3.*IsolatedLRU"):
        DefaultCachePolicy(_View((L2, _l2_config(EvictionConfig("IsolatedLRU")))))
