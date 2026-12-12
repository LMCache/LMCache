# SPDX-License-Identifier: Apache-2.0
"""Tests for L1KeyLog: the L1 chunk hashes a server serves to its peers.

The log is attached to a real DramL1Manager, and what a peer would hold is
rebuilt from its answers with PeerL1Keys, as the P2P controller does.
"""

# Standard
import random
import time

# Third Party
import pytest
import torch

# First Party
from lmcache import torch_dev, torch_device_type
from lmcache.v1.distributed.api import MemoryLayoutDesc, ObjectKey
from lmcache.v1.distributed.config import L1ManagerConfig, L1MemoryManagerConfig
from lmcache.v1.distributed.error import L1Error
from lmcache.v1.distributed.l1_key_log import L1KeyLog
from lmcache.v1.distributed.peer_l1_keys import (
    L1KeysAnswer,
    PeerL1Keys,
    hashes_to_bytes,
    l1_key_hash,
)
from tests.v1.distributed.utils import should_use_lazy_alloc

try:
    # First Party
    from lmcache.v1.distributed.l1_manager import DramL1Manager
except ImportError:
    pytest.skip("L1 manager cannot be imported", allow_module_level=True)

if not torch_dev.is_available():
    pytest.skip(
        f"Requires available {torch_device_type} runtime", allow_module_level=True
    )

_LAYOUT = MemoryLayoutDesc(shapes=[torch.Size([16, 2, 64])], dtypes=[torch.bfloat16])


@pytest.fixture
def l1():
    manager = DramL1Manager(
        L1ManagerConfig(
            memory_config=L1MemoryManagerConfig(
                size_in_bytes=64 * 1024 * 1024,
                use_lazy=should_use_lazy_alloc(),
                init_size_in_bytes=64 * 1024 * 1024,
                align_bytes=0x1000,
            ),
            write_ttl_seconds=600,
            read_ttl_seconds=300,
        )
    )
    yield manager
    manager.close()


@pytest.fixture
def log(l1):
    log = L1KeyLog()
    l1.register_listener(log)
    return log


def _key(chunk: int, kv_rank: int = 0) -> ObjectKey:
    return ObjectKey(
        chunk_hash=ObjectKey.IntHash2Bytes(chunk), model_name="m", kv_rank=kv_rank
    )


def _write(l1, keys: list[ObjectKey], temporary: bool = False) -> None:
    reserved = l1.reserve_write(keys, [temporary] * len(keys), _LAYOUT)
    assert all(err == L1Error.SUCCESS for err, _ in reserved.values())
    assert all(err == L1Error.SUCCESS for err in l1.finish_write(keys).values())


def _hashes(*keys: ObjectKey) -> set[int]:
    return {l1_key_hash(key.chunk_hash) for key in keys}


def _held(log: L1KeyLog) -> set[int]:
    snapshot = log.read(epoch=-1, since=0).snapshot
    assert snapshot is not None
    return set(snapshot.tolist())


def _poll(log: L1KeyLog, peer: PeerL1Keys) -> None:
    """Apply one answer to ``peer`` as the controller does over RPC."""
    cursor = peer.cursor
    read = log.read(*cursor)
    snapshot = read.snapshot is not None
    answer = L1KeysAnswer(
        True,
        "peer",
        read.epoch,
        read.seq,
        snapshot,
        hashes_to_bytes(read.snapshot if snapshot else read.added),
        hashes_to_bytes(read.removed),
    )
    peer.apply(answer, cursor, time.monotonic())


def _peer_held(peer: PeerL1Keys) -> set[int]:
    assert peer.view is not None
    return set(peer.view[0].tolist())


def test_written_keys_are_held_until_deleted(l1, log):
    a, b = _key(1), _key(2)
    _write(l1, [a, b])
    assert _held(log) == _hashes(a, b)
    l1.delete([a])
    assert _held(log) == _hashes(b)


def test_a_chunk_hash_is_held_while_any_of_its_objects_is(l1, log):
    rank0, rank1 = _key(7, kv_rank=0), _key(7, kv_rank=1)
    _write(l1, [rank0, rank1])
    l1.delete([rank0])
    assert _held(log) == _hashes(rank1)
    l1.delete([rank1])
    assert _held(log) == set()


def test_prefetched_temporary_keys_are_held_until_their_read_finishes(l1, log):
    key = _key(3)
    l1.reserve_write([key], [True], _LAYOUT)
    l1.finish_write_and_reserve_read([key])
    assert _held(log) == _hashes(key)
    l1.finish_read([key])
    assert _held(log) == set()


def test_temporary_keys_finished_by_finish_write_are_not_listed(l1, log):
    # L1 notifies no listener of them, and frees them after one read.
    _write(l1, [_key(4)], temporary=True)
    assert _held(log) == set()


def test_a_discarded_reservation_does_not_remove_a_held_key(l1, log):
    key = _key(5)
    _write(l1, [key])
    l1.reserve_write([key], [False], _LAYOUT, tag="other", allow_resident=True)
    l1.finish_write_and_delete([key], tag="other")
    assert _held(log) == _hashes(key)


def test_clear_empties_the_set(l1, log):
    _write(l1, [_key(i) for i in range(4)])
    l1.clear()
    assert _held(log) == set()


def test_changes_since_a_poll_bring_a_peer_to_the_held_set(l1, log):
    rng = random.Random(0)
    peer = PeerL1Keys(max_age=60.0)
    resident: set[ObjectKey] = set()
    for _ in range(30):
        for _ in range(rng.randint(1, 6)):
            key = _key(rng.randrange(12), kv_rank=rng.randrange(2))
            if key in resident:
                l1.delete([key])
                resident.discard(key)
            else:
                _write(l1, [key])
                resident.add(key)
        _poll(log, peer)
        assert _peer_held(peer) == _hashes(*resident) == _held(log)


def test_a_hash_removed_and_added_back_between_polls_stays_held_once(l1, log):
    key = _key(9)
    peer = PeerL1Keys(max_age=60.0)
    _write(l1, [key])
    _poll(log, peer)
    l1.delete([key])
    _write(l1, [key])
    _poll(log, peer)
    assert peer.view is not None
    assert peer.view[0].tolist() == sorted(_hashes(key))


def test_a_reader_of_another_epoch_gets_a_snapshot(l1, log):
    _write(l1, [_key(1)])
    current = log.read(epoch=-1, since=0)
    assert log.read(epoch=current.epoch, since=current.seq).snapshot is None
    assert log.read(epoch=current.epoch + 1, since=current.seq).snapshot is not None
    assert L1KeyLog().read(current.epoch, current.seq).snapshot is not None


def test_a_reader_ahead_of_the_log_gets_a_snapshot(l1, log):
    _write(l1, [_key(1)])
    current = log.read(epoch=-1, since=0)
    assert log.read(current.epoch, current.seq + 1).snapshot is not None


def test_a_reader_more_changes_behind_than_hashes_held_gets_a_snapshot(l1, log):
    first = log.read(epoch=-1, since=0)
    keys = [_key(i) for i in range(4)]
    _write(l1, keys)
    l1.delete(keys[1:])
    read = log.read(first.epoch, first.seq)
    assert read.snapshot is not None
    assert set(read.snapshot.tolist()) == _hashes(keys[0])
