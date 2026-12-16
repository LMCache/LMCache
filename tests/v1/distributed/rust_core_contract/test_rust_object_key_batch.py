# SPDX-License-Identifier: Apache-2.0

"""Compare native key batches with the current IPC-to-storage expansion."""

# Standard
from collections import UserDict
from typing import Any
import ctypes
import gc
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


@pytest.mark.parametrize("worker_id", [None, 1])
def test_batch_matches_ipc_expansion(worker_id: int | None) -> None:
    ipc_key = IPCCacheServerKey.from_token_ids(
        model_name="model",
        world_size=2,
        worker_id=worker_id,
        token_ids=[1, 2],
        cache_salt="tenant-a",
        request_configs={"lmcache.tag.tenant": "a", "ignored": True},
    )
    hashes = [b"one", b"longer-hash", b"one"]
    groups = [0, 4]
    ranks = [
        ObjectKey.ComputeKVRank(2, worker, 2, worker)
        for worker in (range(2) if worker_id is None else [worker_id])
    ]
    expected_groups = ipc_key_to_object_keys(
        ipc_key, hashes, groups, DEFAULT_SHARD_REPLICATION_DESC, chunk_size=16
    )

    for group, expected in zip(groups, expected_groups, strict=True):
        batch = native.ObjectKeyBatch(
            hashes,
            ranks,
            ipc_key.model_name,
            group,
            ipc_key.cache_salt,
            {"tenant": "a", "chunk_size": "16"},
        )
        _assert_matches_expansion(batch, expected)


def _assert_matches_expansion(batch: Any, expected: list[ObjectKey]) -> None:
    assert len(batch) == len(expected)
    for actual, key in zip(batch, expected, strict=True):
        identity = key.identity
        assert actual.chunk_hash == identity.chunk_hash
        assert actual.kv_rank == identity.kv_rank
        assert actual.model_name == identity.model_name
        assert actual.object_group_id == identity.object_group_id
        assert actual.cache_salt == identity.cache_salt
        assert actual.tags == identity.tags


def test_native_keys_respect_dict_subclass_items() -> None:
    class RegionTags(dict[str, str]):
        def items(self) -> Any:
            return {"region": "west"}.items()

    tags = RegionTags(region="east")
    identity = native.ObjectKeyIdentity(b"chunk", 0, "model", tags=tags)
    batch = native.ObjectKeyBatch([b"chunk"], [0], "model", tags=tags)

    assert identity.tags == {"region": "west"}
    assert batch[0].tags == {"region": "west"}


def test_native_keys_accept_mapping_items_as_lists() -> None:
    class ListPairTags(UserDict[str, str]):
        def items(self) -> Any:
            return [["region", "west"]]

    tags = ListPairTags(region="west")
    identity = native.ObjectKeyIdentity(b"chunk", 0, "model", tags=tags)
    batch = native.ObjectKeyBatch([b"chunk"], [0], "model", tags=tags)

    assert identity.tags == {"region": "west"}
    assert batch[0].tags == {"region": "west"}


def test_native_keys_snapshot_reused_mapping_pairs() -> None:
    class ReusedPairTags(UserDict[str, str]):
        def items(self) -> Any:
            pair = ["", ""]
            for name, value in self.data.items():
                pair[:] = [name, value]
                yield pair

    expected = {"region": "west", "tenant": "a"}
    tags = ReusedPairTags(expected)
    identity = native.ObjectKeyIdentity(b"chunk", 0, "model", tags=tags)
    batch = native.ObjectKeyBatch([b"chunk"], [0], "model", tags=tags)

    assert identity.tags == expected
    assert batch[0].tags == expected


def test_batch_indexing_and_slices_keep_sequence_order() -> None:
    batch = native.ObjectKeyBatch([b"", b"a", b"bc"], [3, 2], "model")
    expected = [(b"", 3), (b"", 2), (b"a", 3), (b"a", 2), (b"bc", 3), (b"bc", 2)]

    assert [(key.chunk_hash, key.kv_rank) for key in batch] == expected
    assert (batch[-1].chunk_hash, batch[-1].kv_rank) == expected[-1]
    with pytest.raises(IndexError):
        batch[-len(batch) - 1]
    with pytest.raises(IndexError):
        batch[len(batch)]
    with pytest.raises(ValueError):
        batch[::0]

    sliced = batch[::-2][1:]
    assert type(sliced) is native.ObjectKeyBatch
    assert [(key.chunk_hash, key.kv_rank) for key in sliced] == expected[::-2][1:]
    assert list(batch[3:1]) == []


def test_batch_distinguishes_index_errors_from_integer_overflow() -> None:
    class OverflowingIndex:
        def __index__(self) -> int:
            raise OverflowError("overflow in __index__")

    batch = native.ObjectKeyBatch([b"a"], [0], "model")
    with pytest.raises(OverflowError, match="overflow in __index__"):
        batch[OverflowingIndex()]
    with pytest.raises(IndexError):
        batch[2**100]


def test_sequence_c_api_normalizes_negative_index_once() -> None:
    get_length = ctypes.PYFUNCTYPE(ctypes.c_ssize_t, ctypes.py_object)(
        ("PyObject_Length", ctypes.pythonapi)
    )
    get_item = ctypes.PYFUNCTYPE(ctypes.py_object, ctypes.py_object, ctypes.c_ssize_t)(
        ("PySequence_GetItem", ctypes.pythonapi)
    )
    batch = native.ObjectKeyBatch([b"a", b"b", b"c"], [0], "model")
    assert get_length(batch) == len(batch)
    assert get_item(batch, -1).chunk_hash == b"c"
    with pytest.raises(IndexError):
        get_item(batch, -len(batch) - 1)

    reverse_iter = reversed(batch)
    assert iter(reverse_iter) is reverse_iter
    assert [key.chunk_hash for key in reverse_iter] == [b"c", b"b", b"a"]
    assert [key.chunk_hash for key in reversed(batch[::-2])] == [b"a", b"c"]
    assert list(reversed(batch[:0])) == []


def test_batch_snapshots_inputs_and_retains_keys_after_it_is_released() -> None:
    hashes = [b"first", b"last"]
    ranks = [2**80]
    tags = {"tenant": "a"}
    batch = native.ObjectKeyBatch(hashes, ranks, "model\ud800", tags=tags)
    view = batch[1:]
    key = batch[0]
    hashes.clear()
    ranks[0] = 0
    tags["tenant"] = "other"
    del batch

    expected = native.ObjectKeyIdentity(
        b"first", 2**80, "model\ud800", tags={"tenant": "a"}
    )
    assert {key: "hit"}[expected] == "hit"
    assert view[0] == native.ObjectKeyIdentity(
        b"last", 2**80, "model\ud800", tags={"tenant": "a"}
    )


@pytest.mark.parametrize(("hashes", "ranks"), [([], [0]), ([b"a"], [])])
def test_batch_with_no_hashes_or_ranks_is_empty(
    hashes: list[bytes], ranks: list[int]
) -> None:
    batch = native.ObjectKeyBatch(hashes, ranks, "model")
    assert len(batch) == 0
    assert list(batch[::-1]) == []
    with pytest.raises(IndexError):
        batch[0]


@pytest.mark.parametrize("worker_id", [None, 1])
def test_packed_range_matches_ipc_expansion(worker_id: int | None) -> None:
    hashes = [bytes([n]) * CHUNK_HASH_BYTES for n in range(4)]
    ipc = IPCCacheServerKey.from_chunk_hashes(
        "model",
        2,
        worker_id,
        hashes,
        end=64,
        cache_salt="tenant",
        request_configs={"lmcache.tag.region": "west"},
    )
    ranks = [
        ObjectKey.ComputeKVRank(2, worker, 2, worker)
        for worker in (range(2) if worker_id is None else [worker_id])
    ]
    (expected,) = ipc_key_to_object_keys(
        ipc, ipc.split_chunk_hashes()[1:3], [4], DEFAULT_SHARD_REPLICATION_DESC
    )
    batch = native.ObjectKeyBatch.from_packed(
        ipc.chunk_hashes,
        CHUNK_HASH_BYTES,
        1,
        3,
        ranks,
        ipc.model_name,
        4,
        ipc.cache_salt,
        {"region": "west"},
    )
    _assert_matches_expansion(batch, expected)
    assert list(batch.select([len(batch) - 1, 0])) == [batch[-1], batch[0]]


def test_packed_views_share_the_list_constructor_contract() -> None:
    payload = b"".join([b"aa", b"bb", b"cc"])
    ranks = [-(2**90), 2**90]
    tags = {"region": "west"}
    batch = native.ObjectKeyBatch.from_packed(
        payload, 2, 0, 3, ranks, "model", 1, "tenant", tags
    )
    expected = list(
        native.ObjectKeyBatch([b"aa", b"bb", b"cc"], ranks, "model", 1, "tenant", tags)
    )
    view = batch[::-1].select([0, 3, 0, 1])
    del payload, batch
    ranks.clear()
    tags.clear()
    rows = [expected[5], expected[2], expected[5], expected[4]]
    assert list(view) == rows
    assert list(reversed(view)) == rows[::-1]
    assert view[-1] == rows[-1]
    assert list(view[::2].select([1, 0])) == [rows[2], rows[0]]
    assert {key: i for i, key in enumerate(expected)}[view[0]] == 5


def test_select_uses_current_view_positions() -> None:
    batch = native.ObjectKeyBatch([b"", b"x", b"yz"], [1, 0], "model")
    view = batch.select([4, 1, 1, 0])[::-1]
    assert list(view.select([2, 0, 3])) == [batch[1], batch[0], batch[4]]
    assert list(view.select([])) == []
    with pytest.raises(IndexError):
        view.select([0, len(view)])
    with pytest.raises(IndexError):
        view.select([2**100])
    with pytest.raises(OverflowError):
        view.select([-1])


@pytest.mark.parametrize(
    ("width", "start", "end"),
    [
        (-1, 0, 1),
        (2, -1, 1),
        (2, 0, -1),
        (0, 0, 1),
        (3, 0, 1),
        (2, 2, 1),
        (2, 0, 3),
        (2**100, 0, 1),
        (2, 2**100, 1),
        (2, 0, 2**100),
    ],
)
def test_packed_rejects_invalid_ranges(width: int, start: int, end: int) -> None:
    with pytest.raises(ValueError, match="invalid packed chunk hash range"):
        native.ObjectKeyBatch.from_packed(
            b"aabb", width, start, end, [0], "model", 0, "", {}
        )


@pytest.mark.parametrize(
    ("payload", "start", "end", "ranks"),
    [(b"", 0, 0, [0]), (b"aabb", 2, 2, [0]), (b"aabb", 0, 2, [])],
)
def test_empty_packed_batch(
    payload: bytes, start: int, end: int, ranks: list[int]
) -> None:
    batch = native.ObjectKeyBatch.from_packed(
        payload, 2, start, end, ranks, "model", 0, "", {}
    )
    assert list(reversed(batch.select([]))) == []
    with pytest.raises(IndexError):
        batch.select([0])


def test_packed_validates_context_even_for_empty_batches() -> None:
    with pytest.raises(ValueError, match="model_name"):
        native.ObjectKeyBatch.from_packed(b"", 1, 0, 0, [], "a@b", 0, "", {})


def test_packed_copies_bytes_subclasses() -> None:
    class Marker:
        pass

    class Payload(bytes):
        marker: Marker

    payload = Payload(b"aabb")
    payload.marker = Marker()
    marker = weakref.ref(payload.marker)
    batch = native.ObjectKeyBatch.from_packed(payload, 2, 0, 2, [0], "model", 0, "", {})
    del payload
    gc.collect()
    assert marker() is None
    assert batch[1].chunk_hash == b"bb"


def test_packed_rejects_mutable_buffers() -> None:
    with pytest.raises(TypeError):
        native.ObjectKeyBatch.from_packed(
            bytearray(b"ab"), 2, 0, 1, [0], "model", 0, "", {}
        )


def test_mixed_batch_matches_reconstructed_lookup() -> None:
    pairs = [(b"aa", 0), (b"aa", 1), (b"bb", 0), (b"bb", 1)]
    keys = ObjectKeyIdentity.for_chunks(pairs, "model", 4, "tenant", {"zone": "a"})
    packed = native.ObjectKeyBatch.from_packed(
        b"aabb", 2, 0, 2, [0, 1], "model", 4, "tenant", {"zone": "a"}
    )
    other = native.ObjectKeyIdentity(b"aa", 0, "model", 5, "tenant", {"zone": "a"})
    mixed = native.ObjectKeyBatch.from_identities([keys[3], other, *keys, keys[0]])
    assert mixed[1] == other
    assert mixed[2:6].matches(packed)
    assert mixed[::-1].select([1, 2, 3, 4]).matches(packed[::-1])
    assert not mixed[2:].matches(packed)
    assert not packed.matches(packed[::-1])
    assert mixed.has_duplicates()
    assert not mixed[1:6].has_duplicates()
    assert packed.select([2, 2]).has_duplicates()
    assert mixed[:0].matches(native.ObjectKeyBatch.from_identities([]))
    assert not mixed[:0].has_duplicates()


def test_mixed_batch_snapshots_all_identity_fields() -> None:
    original = ObjectKeyIdentity(b"x", 2**90, "m")
    identities = [
        original,
        ObjectKeyIdentity(b"x", 2**90, "other"),
        ObjectKeyIdentity(b"x", 2**90, "m", cache_salt="tenant"),
        ObjectKeyIdentity(b"x", 2**90, "m", tags={"k": "v"}),
        ObjectKeyIdentity(b"x", -(2**90), "m"),
    ]
    ref = weakref.ref(identities[1])
    batch = native.ObjectKeyBatch.from_identities(identities)
    identities.clear()
    gc.collect()
    assert ref() is None
    assert not batch.has_duplicates()
    assert [key.has_tags for key in batch] == [False, False, False, True, False]
    assert batch.matches(native.ObjectKeyBatch.from_identities(list(batch)))
    assert not batch[:1].matches(batch[2:3])
    assert batch[-1].kv_rank == -(2**90)
    assert batch[2].cache_salt == "tenant"
    assert batch[3].tags == {"k": "v"}
