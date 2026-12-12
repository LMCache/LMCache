# SPDX-License-Identifier: Apache-2.0

"""Compare native key batches with the current IPC-to-storage expansion."""

# Standard
from collections import UserDict
from typing import Any
import ctypes

# Third Party
import pytest

# First Party
from lmcache.v1.common.custom_types import IPCCacheServerKey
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
