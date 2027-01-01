# SPDX-License-Identifier: Apache-2.0

"""Compare native key batches with the current IPC-to-storage expansion."""

# Standard
from operator import attrgetter
from typing import Any
import ctypes
import gc
import sys
import threading
import weakref

# Third Party
import pytest

# First Party
from lmcache.v1.common.custom_types import CHUNK_HASH_BYTES, IPCCacheServerKey
from lmcache.v1.common.identity import ObjectKeyIdentity
from lmcache.v1.distributed import api

native = pytest.importorskip("lmcache.v1.distributed._rust_core")
Batch = native.ObjectKeyBatch
identity_fields = attrgetter(
    "chunk_hash", "kv_rank", "model_name", "object_group_id", "cache_salt", "tags"
)


@pytest.mark.parametrize("worker_id", [None, 1])
def test_batch_matches_ipc_expansion(worker_id: int | None) -> None:
    hashes = [bytes([n]) * CHUNK_HASH_BYTES for n in range(4)]
    config = {"lmcache.tag.region": "west", "ignored": True}
    ipc = IPCCacheServerKey.from_chunk_hashes(
        "m", 2, worker_id, hashes, end=64, cache_salt="s", request_configs=config
    )
    workers = range(2) if worker_id is None else [worker_id]
    ranks = [api.ObjectKey.ComputeKVRank(2, w, 2, w) for w in workers]
    groups = [0, 4]
    expected = api.ipc_key_to_object_keys(
        ipc, hashes[1:3], groups, api.DEFAULT_SHARD_REPLICATION_DESC, chunk_size=16
    )
    for group, keys in zip(groups, expected, strict=True):
        args = (ranks, "m", group, "s", {"region": "west", "chunk_size": "16"})
        batch = Batch.from_packed(ipc.chunk_hashes, CHUNK_HASH_BYTES, 1, 3, *args)
        expected_fields = [identity_fields(k.identity) for k in keys]
        assert [identity_fields(k) for k in batch] == expected_fields
        assert batch.matches(Batch(hashes[1:3], *args))
        assert not batch.has_duplicates()


def test_mapping_items_are_snapshotted_as_yielded() -> None:
    class Tags(dict[str, str]):
        def items(self) -> Any:
            pair = ["region", "west"]
            yield pair
            pair[:] = ["tenant", "a"]
            yield pair

    tags = Tags(region="east")
    expected = {"region": "west", "tenant": "a"}
    assert native.ObjectKeyIdentity(b"x", 0, "m", tags=tags).tags == expected
    assert Batch([b"x"], [0], "m", tags=tags)[0].tags == expected


@pytest.mark.skipif(
    getattr(sys, "_is_gil_enabled", lambda: True)(),
    reason="requires free-threaded Python with the GIL disabled",
)
def test_batch_snapshots_concurrently_mutated_tags() -> None:
    stable = {str(i): "value" for i in range(64)}
    expanded = {**stable, "region": "west"}
    tags = stable.copy()
    started, stop = threading.Event(), threading.Event()

    def mutate() -> None:
        while not stop.is_set():
            tags["region"] = "west"
            started.set()
            del tags["region"]

    worker = threading.Thread(target=mutate)
    worker.start()
    try:
        assert started.wait(timeout=5)
        for _ in range(200):
            assert Batch([b"x"], [0], "m", tags=tags)[0].tags in (stable, expanded)
    finally:
        stop.set()
        worker.join()


@pytest.mark.parametrize(
    "hashes", [[b"aa", b"bb", b"cc"], [b"a", b"bc", b"d"], [b"", b"", b""]]
)
def test_batch_sequence(hashes: list[bytes]) -> None:
    ranks = [3, 2]
    batch = Batch(hashes, ranks, "m")
    expected = [native.ObjectKeyIdentity(h, r, "m") for h in hashes for r in ranks]
    assert batch.matches(Batch.from_identities(expected))
    assert batch.has_duplicates() == (len(set(hashes)) != len(hashes))
    hashes.clear()
    ranks.clear()
    assert list(batch.select([4, 1, 1])) == [expected[4], expected[1], expected[1]]
    views = [(batch, expected), (batch[::-2], expected[::-2]), (batch[3:1], [])]
    for view, rows in views:
        assert list(view) == rows
        reverse = reversed(view)
        assert iter(reverse) is reverse
        assert list(reverse) == rows[::-1]
    assert batch[-1] == expected[-1]
    assert list(batch[::-2][1:]) == expected[::-2][1:]
    with pytest.raises(ValueError):
        batch[::0]


def test_batch_index_errors() -> None:
    batch = Batch([b"a", b"b"], [0], "m")
    get_item = ctypes.PYFUNCTYPE(ctypes.py_object, ctypes.py_object, ctypes.c_ssize_t)(
        ("PySequence_GetItem", ctypes.pythonapi)
    )
    assert len(batch) == 2
    assert get_item(batch, -1).chunk_hash == b"b"
    with pytest.raises(IndexError):
        get_item(batch, -len(batch) - 1)
    for i in (-len(batch) - 1, len(batch), 2**100):
        with pytest.raises(IndexError):
            batch[i]
    view = batch.select([1])
    for i in (len(view), 2**100, -1, -(2**100)):
        with pytest.raises(OverflowError if i < 0 else IndexError):
            view.select([0, i])

    class OverflowingIndex:
        def __index__(self) -> int:
            raise OverflowError("overflow in __index__")

    with pytest.raises(OverflowError, match="overflow in __index__"):
        batch[OverflowingIndex()]
    with pytest.raises(OverflowError, match="overflow in __index__"):
        batch.select([OverflowingIndex()])


def test_packed_views_outlive_inputs() -> None:
    hashes = [b"aa", b"bb", b"cc"]
    ranks, tags = [-(2**90), 2**90], {"region": "west"}
    args = (ranks, "model\ud800", 1, "tenant", tags)
    expected = list(Batch(hashes, *args))
    order = [0, 3, 0, 1]
    view = Batch.from_packed(b"".join(hashes), 2, 0, 3, *args)[::-1].select(order)
    ranks.clear()
    tags.clear()
    rows = [expected[5], expected[2], expected[5], expected[4]]
    assert list(view) == rows
    assert list(reversed(view)) == rows[::-1]
    assert list(view[1::2].select([1, 0])) == [rows[3], rows[1]]
    assert set(view) == set(rows)
    assert view.has_duplicates()
    assert not view[1:].has_duplicates()
    assert list(view.select([])) == []


@pytest.mark.parametrize(
    "width,start,end",
    [(0, 0, 1), (3, 0, 1), (2, -1, 1), (2, 2, 1), (2, 0, 3), (2, 0, 2**100)],
)
def test_packed_rejects_invalid_ranges(width: int, start: int, end: int) -> None:
    with pytest.raises(ValueError, match="invalid packed chunk hash range"):
        Batch.from_packed(b"aabb", width, start, end, [0], "m", 0, "", {})


def test_empty_views_release_packed_bytes() -> None:
    data = bytes(64)
    refs = sys.getrefcount(data)
    batch = Batch.from_packed(data, 8, 0, 8, [0], "m", 0, "", {})
    assert sys.getrefcount(data) > refs
    empty_slice = batch.select([2, 1])[:0]
    empty_selection = batch.select([])
    del batch
    assert len(empty_slice) == len(empty_selection) == 0
    assert sys.getrefcount(data) == refs


def test_empty_batches() -> None:
    for hashes, ranks in (([], [0]), ([b"x"], [])):
        batch = Batch(hashes, ranks, "m")
        data = b"".join(hashes)
        packed = Batch.from_packed(data, 1, 0, len(data), ranks, "m", 0, "", {})
        assert batch.matches(packed)
        assert len(batch) == 0
        assert list(batch[::-1]) == []
        with pytest.raises(IndexError):
            batch[0]
        with pytest.raises(IndexError):
            batch.select([0])
    with pytest.raises(ValueError, match="model_name"):
        Batch.from_packed(b"", 1, 0, 0, [], "a@b", 0, "", {})


def test_grid_duplicates_on_either_axis() -> None:
    assert Batch([b"x", b"x"], [1, 2], "m").has_duplicates()
    assert Batch.from_packed(b"xy", 1, 0, 2, [1, 1], "m", 0, "", {}).has_duplicates()


def test_packed_copies_bytes_subclasses() -> None:
    class Payload(bytes):
        key: ObjectKeyIdentity

    payload = Payload(b"aabb")
    payload.key = ObjectKeyIdentity(b"aa", 0, "m")
    marker = weakref.ref(payload.key)
    batch = Batch.from_packed(payload, 2, 0, 2, [0], "model", 0, "", {})
    del payload
    gc.collect()
    assert marker() is None
    assert batch[1].chunk_hash == b"bb"
    with pytest.raises(TypeError):
        Batch.from_packed(bytearray(b"ab"), 2, 0, 1, [0], "model", 0, "", {})


def test_mixed_batch_snapshots_identities_in_order() -> None:
    first = ObjectKeyIdentity(b"x", 2**90, "m", cache_salt="tenant")
    other = native.ObjectKeyIdentity(b"x", 2**90, "m", 5)
    tagged = ObjectKeyIdentity(b"y", -(2**90), "other", tags={"k": "v"})
    keys = [first, other, tagged, first]
    expected = [identity_fields(key) for key in keys]
    ref = weakref.ref(first)
    batch = Batch.from_identities(keys)
    del keys, first
    gc.collect()
    assert ref() is None
    assert [identity_fields(key) for key in batch] == expected
    assert [key.has_tags for key in batch] == [False, False, True, False]
    assert batch.has_duplicates()
    assert not batch[:-1].has_duplicates()
    assert batch.matches(Batch.from_identities(list(batch)))
    assert not batch.matches(batch[::-1])
    assert not batch.matches(batch[1:])
    assert list(batch[::-1].select([2, 1])) == [other, batch[2]]
