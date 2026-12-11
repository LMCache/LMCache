# SPDX-License-Identifier: Apache-2.0
"""PeerL1Keys and the 64-bit hash wire encoding."""

# Standard
import time

# Third Party
import numpy as np
import pytest

# First Party
from lmcache.v1.distributed.api import ObjectKey
from lmcache.v1.distributed.peer_l1_keys import (
    L1KeysAnswer,
    PeerL1Keys,
    hashes_from_bytes,
    hashes_to_bytes,
    l1_key_hash,
)


def _key(i: int, rank: int = 0) -> ObjectKey:
    return ObjectKey(
        chunk_hash=i.to_bytes(32, "little"),
        model_name="m",
        kv_rank=ObjectKey.ComputeKVRank(2, rank, 2, rank),
    )


def _bytes(*keys: ObjectKey) -> bytes:
    return hashes_to_bytes(
        np.array([l1_key_hash(key.chunk_hash) for key in keys], dtype=np.uint64)
    )


def _answer(
    added=(), removed=(), *, snapshot: bool, epoch: int = 5, seq: int = 1
) -> L1KeysAnswer:
    return L1KeysAnswer(
        True, "peer", epoch, seq, snapshot, _bytes(*added), _bytes(*removed)
    )


def _snapshot(peer: PeerL1Keys, *keys: ObjectKey, epoch: int = 5, seq: int = 1):
    peer.apply(
        _answer(keys, snapshot=True, epoch=epoch, seq=seq),
        peer.cursor,
        time.monotonic(),
    )


def _changes(peer: PeerL1Keys, added=(), removed=(), epoch: int = 5, seq: int = 2):
    peer.apply(
        _answer(added, removed, snapshot=False, epoch=epoch, seq=seq),
        peer.cursor,
        time.monotonic(),
    )


def test_hashes_round_trip_through_the_encoding():
    hashes = np.array([0, 1, 2**64 - 1, l1_key_hash(b"chunk")], dtype=np.uint64)
    assert hashes_from_bytes(hashes_to_bytes(hashes)).tolist() == hashes.tolist()
    assert hashes_from_bytes(b"").tolist() == []


def test_decode_rejects_what_is_not_whole_uint64s():
    with pytest.raises(ValueError):
        hashes_from_bytes(b"1234")


def test_excludes_all_only_with_a_fresh_set_that_holds_no_key():
    peer = PeerL1Keys(max_age=3.0)
    other = _key(2)
    assert not peer.excludes_all([other])  # no set yet: ask the peer
    _snapshot(peer, _key(1))
    assert peer.excludes_all([other])
    assert not peer.excludes_all([other, _key(1, rank=1)])  # any rank holds
    assert peer.excludes_all([])
    assert peer.view is not None
    peer.view = (peer.view[0], time.monotonic() - 3.1)
    assert not peer.excludes_all([other])  # stale: ask the peer


def test_an_empty_set_excludes_every_key():
    peer = PeerL1Keys(max_age=3.0)
    _snapshot(peer)
    assert peer.excludes_all([_key(1), _key(2)])


def test_changes_add_and_remove_hashes():
    peer = PeerL1Keys(max_age=3.0)
    _snapshot(peer, _key(1), _key(2))
    # A hash the set already holds is not added twice; one it lacks is not
    # an error to remove.
    _changes(peer, added=[_key(2), _key(3)], removed=[_key(1), _key(4)])
    assert not peer.excludes_all([_key(2)])
    assert not peer.excludes_all([_key(3)])
    assert peer.excludes_all([_key(1), _key(4)])
    _changes(peer, removed=[_key(2)], seq=3)
    assert peer.excludes_all([_key(2)])  # held once, so removed for good
    assert peer.cursor == (5, 3)


@pytest.mark.parametrize(
    "answer",
    [
        _answer(snapshot=False, epoch=6, seq=2),  # another epoch
        _answer(snapshot=False, seq=0),  # seq went back
        L1KeysAnswer(True, "peer", 5, 2, False, b"1234", b""),  # malformed
    ],
)
def test_an_answer_that_does_not_apply_drops_the_set(answer):
    peer = PeerL1Keys(max_age=3.0)
    _snapshot(peer, _key(1))
    with pytest.raises(ValueError):
        peer.apply(answer, peer.cursor, time.monotonic())
    assert peer.view is None
    assert peer.cursor == (-1, 0)


def test_an_answer_to_an_older_cursor_does_not_apply():
    """A late snapshot must not replace a set already moved past it."""
    peer = PeerL1Keys(max_age=3.0)
    cursor = peer.cursor
    _snapshot(peer, _key(1))
    with pytest.raises(ValueError):
        peer.apply(_answer([_key(2)], snapshot=True), cursor, time.monotonic())
    assert peer.view is None


def test_changes_without_a_set_do_not_apply():
    peer = PeerL1Keys(max_age=3.0)
    with pytest.raises(ValueError):
        _changes(peer, added=[_key(1)], epoch=-1)
    assert peer.view is None


def test_peers_asked_about_one_list_and_then_another_answer_each():
    """The prefetch controller passes one list to every peer; a new list
    must be judged on its own keys."""
    a, b = PeerL1Keys(max_age=3.0), PeerL1Keys(max_age=3.0)
    _snapshot(a, _key(1))
    _snapshot(b, _key(2))
    first = [_key(1)]
    assert not a.excludes_all(first) and b.excludes_all(first)
    second = [_key(2)]
    assert a.excludes_all(second) and not b.excludes_all(second)


def test_a_list_changed_in_place_is_judged_on_its_new_keys():
    peer = PeerL1Keys(max_age=3.0)
    _snapshot(peer, _key(1))
    keys = [_key(2)]
    assert peer.excludes_all(keys)
    keys[0] = _key(1)
    assert not peer.excludes_all(keys)
