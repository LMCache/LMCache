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
from lmcache.v1.distributed.api import (
    DEFAULT_SHARD_REPLICATION_DESC,
    ObjectKey,
    ipc_key_to_object_keys,
)

native = pytest.importorskip("lmcache.v1.distributed._rust_core")
Batch = native.ObjectKeyBatch
identity_fields = attrgetter(
    "chunk_hash", "kv_rank", "model_name", "object_group_id", "cache_salt", "tags"
)


@pytest.mark.parametrize("worker_id", [None, 1])
def test_batch_matches_ipc_expansion(worker_id: int | None) -> None:
    hashes = [bytes([n]) * CHUNK_HASH_BYTES for n in range(4)]
    ipc = IPCCacheServerKey.from_chunk_hashes(
        "model",
        2,
        worker_id,
        hashes,
        end=64,
        cache_salt="tenant",
        request_configs={"lmcache.tag.region": "west", "ignored": True},
    )
    ranks = [
        ObjectKey.ComputeKVRank(2, worker, 2, worker)
        for worker in (range(2) if worker_id is None else [worker_id])
    ]
    groups = [0, 4]
    expected = ipc_key_to_object_keys(
        ipc, hashes[1:3], groups, DEFAULT_SHARD_REPLICATION_DESC, chunk_size=16
    )
    for group, keys in zip(groups, expected, strict=True):
        args = (ranks, "model", group, "tenant", {"region": "west", "chunk_size": "16"})
        batch = Batch.from_packed(ipc.chunk_hashes, CHUNK_HASH_BYTES, 1, 3, *args)
        assert [identity_fields(k) for k in batch] == [
            identity_fields(k.identity) for k in keys
        ]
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
    started = threading.Event()
    stop = threading.Event()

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
            batch = Batch([b"x"], [0], "m", tags=tags)
            assert batch[0].tags in (stable, expanded)
    finally:
        stop.set()
        worker.join()


def test_batch_sequence() -> None:
    hashes, ranks = [b"", b"a", b"bc"], [3, 2]
    batch = Batch(hashes, ranks, "model")
    expected = [native.ObjectKeyIdentity(h, r, "model") for h in hashes for r in ranks]
    hashes.clear()
    ranks.clear()
    assert list(batch) == expected
    assert batch[-1] == expected[-1]
    assert list(batch[::-2][1:]) == expected[::-2][1:]
    assert list(batch.select([4, 1, 1])) == [expected[4], expected[1], expected[1]]
    assert list(batch[3:1]) == []
    for i in (-len(batch) - 1, len(batch), 2**100):
        with pytest.raises(IndexError):
            batch[i]
    with pytest.raises(ValueError):
        batch[::0]

    class OverflowingIndex:
        def __index__(self) -> int:
            raise OverflowError("overflow in __index__")

    with pytest.raises(OverflowError, match="overflow in __index__"):
        batch[OverflowingIndex()]
    with pytest.raises(OverflowError, match="overflow in __index__"):
        batch.select([OverflowingIndex()])


def test_sequence_c_api_normalizes_negative_index_once() -> None:
    get_length = ctypes.PYFUNCTYPE(ctypes.c_ssize_t, ctypes.py_object)(
        ("PyObject_Length", ctypes.pythonapi)
    )
    get_item = ctypes.PYFUNCTYPE(ctypes.py_object, ctypes.py_object, ctypes.c_ssize_t)(
        ("PySequence_GetItem", ctypes.pythonapi)
    )
    batch = Batch([b"a", b"b", b"c"], [0], "model")
    assert get_length(batch) == len(batch)
    assert get_item(batch, -1).chunk_hash == b"c"
    with pytest.raises(IndexError):
        get_item(batch, -len(batch) - 1)

    reverse_iter = reversed(batch)
    assert iter(reverse_iter) is reverse_iter
    assert [key.chunk_hash for key in reverse_iter] == [b"c", b"b", b"a"]
    assert [key.chunk_hash for key in reversed(batch[::-2])] == [b"a", b"c"]
    assert list(reversed(batch[:0])) == []


def test_packed_views_outlive_inputs() -> None:
    payload = b"".join([b"aa", b"bb", b"cc"])
    ranks, tags = [-(2**90), 2**90], {"region": "west"}
    batch = Batch.from_packed(payload, 2, 0, 3, ranks, "model\ud800", 1, "tenant", tags)
    expected = list(
        Batch([b"aa", b"bb", b"cc"], ranks, "model\ud800", 1, "tenant", tags)
    )
    view = batch[::-1].select([0, 3, 0, 1])
    del payload, batch
    ranks.clear()
    tags.clear()
    rows = [expected[5], expected[2], expected[5], expected[4]]
    assert list(view) == rows
    assert list(reversed(view)) == rows[::-1]
    assert list(view[::2].select([1, 0])) == [rows[2], rows[0]]
    assert {key: i for i, key in enumerate(expected)}[view[0]] == 5
    assert view.has_duplicates()
    assert not view[1:].has_duplicates()
    assert list(view.select([])) == []
    for i in (len(view), 2**100):
        with pytest.raises(IndexError):
            view.select([0, i])
    for i in (-1, -(2**100)):
        with pytest.raises(OverflowError):
            view.select([i])


@pytest.mark.parametrize(
    "width,start,end",
    [(0, 0, 1), (3, 0, 1), (2, -1, 1), (2, 2, 1), (2, 0, 3), (2, 0, 2**100)],
)
def test_packed_rejects_invalid_ranges(width: int, start: int, end: int) -> None:
    with pytest.raises(ValueError, match="invalid packed chunk hash range"):
        Batch.from_packed(b"aabb", width, start, end, [0], "m", 0, "", {})


def test_empty_batches() -> None:
    for hashes, ranks in (([], [0]), ([b"x"], [])):
        packed = Batch.from_packed(
            b"".join(hashes), 1, 0, len(hashes), ranks, "m", 0, "", {}
        )
        batch = Batch(hashes, ranks, "m")
        assert batch.matches(packed)
        assert len(batch) == 0
        assert list(batch[::-1]) == []
        with pytest.raises(IndexError):
            batch[0]
        with pytest.raises(IndexError):
            batch.select([0])
    with pytest.raises(ValueError, match="model_name"):
        Batch.from_packed(b"", 1, 0, 0, [], "a@b", 0, "", {})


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
    keys = [
        first,
        other,
        ObjectKeyIdentity(b"y", -(2**90), "other", tags={"k": "v"}),
        first,
    ]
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


def test_grid_duplicates_on_either_axis() -> None:
    assert Batch([b"x", b"x"], [1, 2], "m").has_duplicates()
    assert Batch.from_packed(b"xy", 1, 0, 2, [1, 1], "m", 0, "", {}).has_duplicates()
