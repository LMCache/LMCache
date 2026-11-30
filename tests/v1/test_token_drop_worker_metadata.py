# SPDX-License-Identifier: Apache-2.0
"""Absolute post-compaction resident KV lengths in worker metadata."""

# Third Party
import pytest

pytest.importorskip("vllm")

# First Party
from lmcache.integration.vllm.lmcache_mp_metadata import (  # noqa: E402
    LMCacheMPWorkerMetadata,
)


@pytest.mark.parametrize(
    ("left", "right", "expected"),
    [
        ({}, {"req": 8}, {"req": 8}),
        ({"req": 8}, {}, {"req": 8}),
        ({"req": 8}, {"req": 8}, {"req": 8}),
        ({"first": 4}, {"second": 8}, {"first": 4, "second": 8}),
    ],
)
def test_aggregate_resident_lengths(
    left: dict[str, int],
    right: dict[str, int],
    expected: dict[str, int],
) -> None:
    lhs = LMCacheMPWorkerMetadata(
        {"req": 1}, failed_store_requests={"failed-left"}, resident_kv_updates=left
    )
    rhs = LMCacheMPWorkerMetadata(
        {"req": 2}, failed_store_requests={"failed-right"}, resident_kv_updates=right
    )
    original_left, original_right = dict(left), dict(right)
    merged = lhs.aggregate(rhs)

    assert isinstance(merged, LMCacheMPWorkerMetadata)
    assert merged.completed_store_requests == {"req": 3}
    assert merged.failed_store_requests == {"failed-left", "failed-right"}
    assert merged.resident_kv_updates == expected
    assert merged.resident_kv_updates is not left
    assert merged.resident_kv_updates is not right
    assert lhs.resident_kv_updates == original_left
    assert rhs.resident_kv_updates == original_right


def test_conflicting_resident_lengths_rejected() -> None:
    lhs = LMCacheMPWorkerMetadata({}, resident_kv_updates={"td": 8})
    rhs = LMCacheMPWorkerMetadata({}, resident_kv_updates={"td": 6})
    with pytest.raises(ValueError, match="Conflicting"):
        lhs.aggregate(rhs)
    assert lhs.resident_kv_updates == {"td": 8}
    assert rhs.resident_kv_updates == {"td": 6}


def test_store_only_metadata_preserves_empty_resident_updates() -> None:
    lhs = LMCacheMPWorkerMetadata({"normal": 1})
    rhs = LMCacheMPWorkerMetadata({"normal": 1}, {"normal"})
    merged = lhs.aggregate(rhs)

    assert isinstance(merged, LMCacheMPWorkerMetadata)
    assert merged.completed_store_requests == {"normal": 2}
    assert merged.failed_store_requests == {"normal"}
    assert merged.resident_kv_updates == {}
    assert merged.resident_kv_updates is not lhs.resident_kv_updates
    assert merged.resident_kv_updates is not rhs.resident_kv_updates
    assert lhs.resident_kv_updates is not rhs.resident_kv_updates
