# SPDX-License-Identifier: Apache-2.0
"""Tests for the unfull-chunk L1: the FIFO eviction policy, its configuration
and how unfull-chunk keys reach it through the write policy."""

# Standard
from dataclasses import replace
from types import SimpleNamespace
import time

# Third Party
import pytest
import torch

# First Party
from lmcache.v1.distributed.api import (
    REPLACES_UNFULL_CHUNK_ATTRIBUTE,
    UNFULL_CHUNK_ATTRIBUTE,
    MemoryLayoutDesc,
    ObjectKey,
    is_l1_only,
    is_unfull_chunk,
)
from lmcache.v1.distributed.config import (
    UNFULL_CHUNK_L1_EVICTION_RATIO,
    UNFULL_CHUNK_L1_TAG,
    UNFULL_CHUNK_L1_TRIGGER_WATERMARK,
    EvictionConfig,
    L1ManagerConfig,
    L1MemoryManagerConfig,
    StorageManagerConfig,
    parse_args,
)
from lmcache.v1.distributed.error import L1Error
from lmcache.v1.distributed.eviction_policy import (
    FIFOEvictionPolicy,
    LRUEvictionPolicy,
)
from lmcache.v1.distributed.eviction_policy.factory import CreateEvictionPolicy
from lmcache.v1.distributed.internal_api import L1ManagerInterface
from lmcache.v1.distributed.l2_adapters.config import L2AdaptersConfig
from lmcache.v1.distributed.storage_manager import StorageManager
from tests.v1.distributed.utils import (
    delete_l1_keys,
    l1_managers_of,
    record_l1_managers,
    single_row_spec,
)
import lmcache.v1.distributed.config as config_module

MiB = 1024 * 1024
L1_ARGS = ["--l1-size-gb", "1", "--eviction-policy", "LRU"]
LAYOUT = MemoryLayoutDesc(shapes=[torch.Size([16, 1, 8])], dtypes=[torch.uint8])


def _key(i: int, tail: bool = False) -> ObjectKey:
    """A key; ``tail`` marks it as the key of an unfull chunk."""
    key = ObjectKey(chunk_hash=ObjectKey.IntHash2Bytes(i), model_name="m", kv_rank=0)
    if tail:
        key.extra_attributes[UNFULL_CHUNK_ATTRIBUTE] = True
    return key


def _config(unfull_chunk_l1_size_in_bytes: int = 16 * MiB) -> StorageManagerConfig:
    return StorageManagerConfig(
        l1_manager_config=L1ManagerConfig(
            memory_config=L1MemoryManagerConfig(
                size_in_bytes=16 * MiB, use_lazy=False, align_bytes=0x1000
            ),
            write_ttl_seconds=600,
            read_ttl_seconds=300,
        ),
        eviction_config=EvictionConfig(eviction_policy="LRU"),
        l2_adapter_config=L2AdaptersConfig(adapters=[]),
        unfull_chunk_l1_size_in_bytes=unfull_chunk_l1_size_in_bytes,
    )


@pytest.fixture(autouse=True)
def _record_l1_managers(monkeypatch: pytest.MonkeyPatch) -> None:
    record_l1_managers(monkeypatch)


@pytest.fixture
def manager():
    manager = StorageManager(_config())
    yield manager
    manager.close()


def _l1s(manager: StorageManager) -> tuple[L1ManagerInterface, L1ManagerInterface]:
    """Return the first L1 and the unfull-chunk L1, created after it."""
    peer, tail_l1 = l1_managers_of(manager)
    assert tail_l1.config.tag == UNFULL_CHUNK_L1_TAG
    return peer, tail_l1


def _write(
    manager: StorageManager,
    keys: list[ObjectKey],
    layout: MemoryLayoutDesc = LAYOUT,
) -> None:
    reserved, owners = manager.reserve_write(keys, layout)
    assert set(reserved) == set(keys)
    manager.finish_write(keys, owners)


def _resident(l1_manager: L1ManagerInterface, keys: list[ObjectKey]) -> list[bool]:
    read = l1_manager.reserve_read(keys)
    found = [k for k in keys if read[k][0] is L1Error.SUCCESS]
    if found:
        l1_manager.finish_read(found)
    return [k in found for k in keys]


def _prefetch_hits(manager: StorageManager, keys: list[ObjectKey]) -> int:
    handle = manager.submit_prefetch_task(single_row_spec(keys, LAYOUT))
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline:
        result = manager.query_prefetch_status(handle)
        if result is not None:
            return result.hit_cells[0].count_leading_ones()
        time.sleep(0.01)
    raise AssertionError("prefetch did not finish")


# ---------------------------------------------------------------- FIFO policy


def test_fifo_evicts_in_creation_order_and_ignores_touches():
    """Unlike LRU, a touch does not move a key: the oldest stored goes first."""
    keys = [_key(i) for i in range(4)]
    fifo, lru = FIFOEvictionPolicy(), LRUEvictionPolicy()
    for policy in (fifo, lru):
        for key in keys:  # one store per tail
            policy.on_keys_created([key])
        policy.on_keys_touched([keys[0]])

    def first_victim(policy: LRUEvictionPolicy) -> ObjectKey:
        (action,) = policy.get_eviction_actions(0.25)
        return action.keys[0]

    assert first_victim(fifo) == keys[0]
    assert first_victim(lru) == keys[1]


def test_fifo_evicts_first_the_tail_a_new_tail_replaces():
    """A created key naming a replaced tail moves that tail to the eviction
    end, ahead of older tails; a name nobody holds changes nothing."""
    fifo = FIFOEvictionPolicy()
    for i in range(3):
        fifo.on_keys_created([_key(i, tail=True)])
    for i, replaced in ((3, 1), (4, 99)):
        new = _key(i, tail=True)
        new.extra_attributes[REPLACES_UNFULL_CHUNK_ATTRIBUTE] = ObjectKey.IntHash2Bytes(
            replaced
        )
        fifo.on_keys_created([new])

    (action,) = fifo.get_eviction_actions(0.4)
    assert action.keys == [_key(1), _key(0)]


def test_fifo_moves_a_replaced_tail_only_once_the_new_tail_is_written():
    """A reserved key naming a replaced tail leaves that tail in place, so a
    store that never finishes demotes nothing; the finished write moves it."""
    fifo = FIFOEvictionPolicy()
    for i in range(2):
        fifo.on_keys_created([_key(i, tail=True)])
    new = _key(2, tail=True)
    new.extra_attributes[REPLACES_UNFULL_CHUNK_ATTRIBUTE] = _key(1).chunk_hash

    fifo.on_keys_reserved([new])
    (action,) = fifo.get_eviction_actions(0.1)
    assert action.keys == [_key(0)]

    fifo.on_keys_created([new])
    (action,) = fifo.get_eviction_actions(0.1)
    assert action.keys == [_key(1)]


def test_unfull_chunk_l1_evicts_a_replaced_tail_before_older_ones():
    """Through the storage manager: once a tail naming a replaced one is
    written and the pool reaches its watermark, the next eviction pass takes
    the replaced tail, not the oldest."""
    # One 64 MiB pin chunk: a host that pins memory rounds the pool up to
    # whole chunks, so size the objects from the pool's own total. 18 tails
    # stay under the 0.95 watermark; the 19th crosses it.
    manager = StorageManager(_config(unfull_chunk_l1_size_in_bytes=64 * MiB))
    try:
        _, tail_l1 = _l1s(manager)
        _, tail_total = tail_l1.get_memory_usage()
        object_bytes = tail_total // 19 // 4096 * 4096
        layout = MemoryLayoutDesc(
            shapes=[torch.Size([object_bytes])], dtypes=[torch.uint8]
        )
        tails = [_key(i, tail=True) for i in range(18)]
        for tail in tails:
            _write(manager, [tail], layout)
        new = _key(18, tail=True)
        new.extra_attributes[REPLACES_UNFULL_CHUNK_ATTRIBUTE] = tails[5].chunk_hash
        _write(manager, [new], layout)

        deadline = time.monotonic() + 10
        while _resident(tail_l1, [tails[5]]) == [True]:
            assert time.monotonic() < deadline, "the replaced tail was not evicted"
            time.sleep(0.05)
        assert _resident(tail_l1, [tails[0], new]) == [True, True]
    finally:
        manager.close()


def test_fifo_is_built_from_the_eviction_config():
    policy = CreateEvictionPolicy(EvictionConfig(eviction_policy="FIFO"))
    assert isinstance(policy, FIFOEvictionPolicy)


# ------------------------------------------------------------- configuration


def test_unfull_chunk_l1_size_flag_adds_to_the_l1_size():
    config = parse_args(L1_ARGS + ["--unfull-chunk-l1-size-gb", "0.5"])
    assert config.l1_manager_config.memory_config.size_in_bytes == 1 << 30
    assert config.unfull_chunk_l1_size_in_bytes == 1 << 29


def test_unfull_chunk_l1_is_off_by_default():
    config = parse_args(L1_ARGS)
    assert config.unfull_chunk_l1_size_in_bytes == 0
    assert len(config.l1_manager_configs) == 1


@pytest.mark.parametrize("size", ["-1", "nan", "inf"])
def test_unfull_chunk_l1_size_flag_rejects_bad_sizes(size: str):
    with pytest.raises(ValueError, match="unfull-chunk-l1-size-gb"):
        parse_args(L1_ARGS + ["--unfull-chunk-l1-size-gb", size])


def test_negative_unfull_chunk_l1_size_is_rejected():
    with pytest.raises(ValueError, match="unfull_chunk_l1_size_in_bytes"):
        _config(unfull_chunk_l1_size_in_bytes=-1)


def test_configured_l1_cannot_take_the_unfull_chunk_l1_tag():
    with pytest.raises(ValueError, match="reserved"):
        StorageManagerConfig(
            l1_manager_config=L1ManagerConfig(
                memory_config=L1MemoryManagerConfig(
                    size_in_bytes=16 * MiB, use_lazy=False
                ),
                tag=UNFULL_CHUNK_L1_TAG,
            ),
            eviction_config=EvictionConfig(eviction_policy="LRU"),
        )


def test_reinitializing_the_config_keeps_one_unfull_chunk_l1():
    """``replace`` runs initialization again on the appended list."""
    config = replace(_config())
    assert [c.tag for c in config.l1_manager_configs] == [
        "_default",
        UNFULL_CHUNK_L1_TAG,
    ]


@pytest.mark.parametrize("use_lazy", [False, True])
def test_unfull_chunk_l1_follows_the_first_l1_lazy_setting(
    monkeypatch: pytest.MonkeyPatch, use_lazy: bool
):
    """A host that supports pinning keeps each L1's ``use_lazy`` as given."""
    monkeypatch.setattr(
        config_module,
        "current_device_spec",
        SimpleNamespace(is_pin_supported=True, backend_name="cuda"),
    )
    config = StorageManagerConfig(
        l1_manager_config=L1ManagerConfig(
            memory_config=L1MemoryManagerConfig(
                size_in_bytes=16 * MiB, use_lazy=use_lazy
            ),
        ),
        eviction_config=EvictionConfig(eviction_policy="LRU"),
        unfull_chunk_l1_size_in_bytes=16 * MiB,
    )
    first, tail = config.l1_manager_configs
    assert first.memory_config.use_lazy is use_lazy
    assert tail.memory_config.use_lazy is use_lazy


def test_unfull_chunk_l1_config_is_appended_as_a_fifo_dram_pool():
    config = _config(unfull_chunk_l1_size_in_bytes=8 * MiB)
    first, tail = config.l1_manager_configs
    assert first is config.l1_manager_config
    assert tail.tag == UNFULL_CHUNK_L1_TAG
    assert tail.memory_config.size_in_bytes == 8 * MiB
    assert tail.memory_config.shm_name == ""
    assert tail.memory_config.align_bytes == 0x1000
    assert tail.write_ttl_seconds == 600
    assert tail.read_ttl_seconds == 300
    assert tail.eviction is not None
    assert tail.eviction.eviction_policy == "FIFO"
    assert tail.eviction.trigger_watermark == UNFULL_CHUNK_L1_TRIGGER_WATERMARK
    assert tail.eviction.eviction_ratio == UNFULL_CHUNK_L1_EVICTION_RATIO


# ---------------------------------------------------- storage manager routing


def test_unfull_chunk_mark_does_not_change_identity():
    plain, marked = _key(1), _key(1, tail=True)
    assert not is_unfull_chunk(plain) and is_unfull_chunk(marked)
    assert not is_l1_only(plain) and is_l1_only(marked)
    assert plain == marked


def test_unfull_chunk_keys_go_to_the_unfull_chunk_l1_and_the_rest_to_the_first(
    manager: StorageManager,
):
    full, tail = [_key(0), _key(1)], [_key(2, tail=True)]
    _, owners = manager.reserve_write(full + tail, LAYOUT)
    peer, tail_l1 = _l1s(manager)
    assert {owners[k] for k in full} == {peer.l1_manager_id}
    assert owners[tail[0]] == tail_l1.l1_manager_id
    manager.finish_write(full + tail, owners)

    assert _resident(tail_l1, tail + full) == [True, False, False]
    assert _resident(peer, tail + full) == [False, True, True]


def test_unfull_chunk_l1_is_reported_under_its_tag(manager: StorageManager):
    status = manager.report_status()
    assert status["l1_managers"][UNFULL_CHUNK_L1_TAG]["is_healthy"]


def test_without_an_unfull_chunk_l1_unfull_chunk_keys_go_to_the_first_l1():
    manager = StorageManager(_config(unfull_chunk_l1_size_in_bytes=0))
    try:
        (l1_manager,) = l1_managers_of(manager)
        keys = [_key(0), _key(1, tail=True)]
        _, owners = manager.reserve_write(keys, LAYOUT)
        assert owners == {k: l1_manager.l1_manager_id for k in keys}
        manager.finish_write(keys, owners)
        assert _resident(l1_manager, keys) == [True, True]
    finally:
        manager.close()


def test_prefetch_finds_a_tail_only_in_the_unfull_chunk_l1(manager: StorageManager):
    """A lookup of the tail key hits the tail and the read releases it."""
    tail = [_key(1, tail=True)]
    _write(manager, tail)

    assert _prefetch_hits(manager, tail) == 1
    with manager.read_prefetched_results(tail) as objs:
        assert objs is not None and len(objs) == 1
    manager.finish_read(tail)
    # Every lock was released, so the tail can be deleted.
    assert delete_l1_keys(manager, tail) == (1, 0)


def test_prefetch_of_full_chunks_and_a_tail_in_one_row_hits_both(
    manager: StorageManager,
):
    full, tail = [_key(0), _key(1)], [_key(2, tail=True)]
    _write(manager, full + tail)

    assert _prefetch_hits(manager, full + tail) == 3
    manager.finish_read(full + tail)
    assert delete_l1_keys(manager, full + tail) == (3, 0)


def test_delete_keys_reaches_the_unfull_chunk_l1(manager: StorageManager):
    tail = [_key(1, tail=True)]
    _write(manager, tail)
    _, tail_l1 = _l1s(manager)

    assert delete_l1_keys(manager, tail) == (1, 0)
    assert _resident(tail_l1, tail) == [False]


def test_l1_usage_counts_the_unfull_chunk_l1(manager: StorageManager):
    """Compared with the L1s' own totals, not the configured sizes: a host
    that pins memory may round a pool up."""
    peer, tail_l1 = _l1s(manager)
    used_before, total = manager.get_l1_usage()
    _, peer_total = peer.get_memory_usage()
    _, tail_total = tail_l1.get_memory_usage()
    assert tail_total >= 16 * MiB
    assert total == peer_total + tail_total
    _write(manager, [_key(1, tail=True)])
    used_after, _ = manager.get_l1_usage()
    assert used_after > used_before


def test_delete_keys_keeps_a_locked_tail(manager: StorageManager):
    """A tail a lookup still holds is kept, not deleted, and goes once the
    lock is released (dropping a replaced tail relies on this)."""
    tail = [_key(1, tail=True)]
    _write(manager, tail)
    assert _prefetch_hits(manager, tail) == 1

    assert delete_l1_keys(manager, tail) == (0, 1)
    manager.finish_read(tail)
    assert delete_l1_keys(manager, tail) == (1, 0)
