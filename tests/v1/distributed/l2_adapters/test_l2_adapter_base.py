# SPDX-License-Identifier: Apache-2.0
"""
Unit tests for the L2 adapter base class accounting + AdapterUsage.

The base class owns ``_total_bytes_used`` / ``_bytes_by_cache_salt`` and
exposes them through ``get_usage()``. Adapters drive accounting by passing
``sizes`` to ``_notify_keys_stored`` / ``_notify_keys_deleted``.
"""

# Standard
from collections.abc import Iterator
import select
import threading

# Third Party
import pytest
import torch

# First Party
from lmcache.lmcache_native import Bitmap
from lmcache.v1.distributed.api import (
    GroupedObjectKeys,
    MemoryLayoutDesc,
    MemoryResidency,
    MemorySegment,
    MemoryTags,
    ObjectKey,
)
from lmcache.v1.distributed.internal_api import L2AdapterListener, L2StoreResult
from lmcache.v1.distributed.l2_adapters.base import (
    AdapterUsage,
    L2AdapterInterface,
    L2TaskId,
)
from lmcache.v1.distributed.l2_adapters.mock_l2_adapter import (
    MockL2Adapter,
    MockL2AdapterConfig,
)
from lmcache.v1.memory_management import (
    MemoryFormat,
    MemoryObjMetadata,
    TensorMemoryObj,
)
from lmcache.v1.platform import consume_fd


def _make_key(chunk_id: int, salt: str = "") -> ObjectKey:
    return ObjectKey(
        chunk_hash=ObjectKey.IntHash2Bytes(chunk_id),
        model_name="m",
        kv_rank=0,
        cache_salt=salt,
    )


class _StubAdapter(L2AdapterInterface):
    """Minimal adapter that satisfies the abstract surface so we can
    exercise base-class behavior in isolation."""

    def get_store_event_fd(self) -> int:
        return -1

    def get_lookup_and_lock_event_fd(self) -> int:
        return -1

    def get_load_event_fd(self) -> int:
        return -1

    def submit_store_task(self, keys, objects):
        return 0

    def pop_completed_store_tasks(self) -> dict[L2TaskId, L2StoreResult]:
        return {}

    def submit_lookup_and_lock_task(
        self, keys, group_layout_descs: dict[int, MemoryLayoutDesc]
    ):
        return 0

    def query_lookup_and_lock_result(self, task_id):
        return None

    def submit_unlock(self, keys):
        return None

    def submit_load_task(self, keys, objects):
        return 0

    def query_load_result(self, task_id):
        return None

    def get_memory_tags(self) -> MemoryTags:
        return MemoryTags(MemorySegment.STORAGE, MemoryResidency.LOCAL)

    def close(self) -> None:
        return None


# ---------------------------------------------------------------------------
# AdapterUsage
# ---------------------------------------------------------------------------


class TestAdapterUsage:
    def test_usage_fraction_in_range(self):
        u = AdapterUsage(total_bytes_used=50, total_capacity_bytes=100)
        assert u.usage_fraction == 0.5

    def test_usage_fraction_zero_capacity_returns_minus_one(self):
        # ``-1`` is the legacy "no eviction signal" sentinel — kept so
        # eviction-controller callers can keep using ``< 0`` shortcuts.
        u = AdapterUsage(total_bytes_used=0, total_capacity_bytes=0)
        assert u.usage_fraction == -1.0

    def test_usage_fraction_negative_capacity_returns_minus_one(self):
        u = AdapterUsage(total_bytes_used=10, total_capacity_bytes=-1)
        assert u.usage_fraction == -1.0

    def test_bytes_by_cache_salt_default_empty(self):
        u = AdapterUsage(total_bytes_used=0, total_capacity_bytes=100)
        assert u.bytes_by_cache_salt == {}

    def test_frozen(self):
        # Standard
        from dataclasses import FrozenInstanceError

        u = AdapterUsage(total_bytes_used=1, total_capacity_bytes=2)
        with pytest.raises(FrozenInstanceError):
            u.total_bytes_used = 5  # type: ignore[misc]


# ---------------------------------------------------------------------------
# supports_global_eviction
# ---------------------------------------------------------------------------


class TestSupportsGlobalEviction:
    def test_default_no_capacity_means_no_eviction(self):
        a = _StubAdapter()
        assert a.supports_global_eviction is False
        assert a.get_usage().usage_fraction == -1.0

    def test_positive_capacity_supports_global_eviction(self):
        a = _StubAdapter(max_capacity_bytes=1024)
        assert a.supports_global_eviction is True

    def test_zero_capacity_explicit_means_no_eviction(self):
        a = _StubAdapter(max_capacity_bytes=0)
        assert a.supports_global_eviction is False


# ---------------------------------------------------------------------------
# Base-class byte accounting
# ---------------------------------------------------------------------------


class TestBaseAccounting:
    def test_store_increments_aggregate_and_by_cache_salt(self):
        a = _StubAdapter(max_capacity_bytes=10_000)
        k_alice = _make_key(1, salt="alice")
        k_bob = _make_key(2, salt="bob")
        k_alice2 = _make_key(3, salt="alice")
        a._notify_keys_stored([k_alice, k_bob, k_alice2], [100, 200, 50])
        u = a.get_usage()
        assert u.total_bytes_used == 350
        assert u.bytes_by_cache_salt == {"alice": 150, "bob": 200}

    def test_delete_decrements_aggregate_and_by_cache_salt(self):
        a = _StubAdapter(max_capacity_bytes=10_000)
        k_alice = _make_key(1, salt="alice")
        k_bob = _make_key(2, salt="bob")
        a._notify_keys_stored([k_alice, k_bob], [100, 200])
        a._notify_keys_deleted([k_alice], [100])
        u = a.get_usage()
        assert u.total_bytes_used == 200
        assert u.bytes_by_cache_salt == {"bob": 200}

    def test_cache_salt_bucket_dropped_when_zero(self):
        """Per-``cache_salt`` bookkeeping should not retain stale ``0``
        entries — it keeps the snapshot compact and avoids memory
        growth across many short-lived salts."""
        a = _StubAdapter(max_capacity_bytes=10_000)
        k = _make_key(1, salt="alice")
        a._notify_keys_stored([k], [100])
        a._notify_keys_deleted([k], [100])
        u = a.get_usage()
        assert u.total_bytes_used == 0
        assert "alice" not in u.bytes_by_cache_salt
        assert u.bytes_by_cache_salt == {}

    def test_empty_salt_is_a_real_bucket(self):
        """Un-salted traffic accumulates under the empty-string key.
        ``bytes_by_cache_salt`` must reflect that so legacy/unisolated traffic
        is observable too."""
        a = _StubAdapter(max_capacity_bytes=10_000)
        k = _make_key(1, salt="")
        a._notify_keys_stored([k], [100])
        u = a.get_usage()
        assert u.bytes_by_cache_salt == {"": 100}

    def test_get_usage_filters_zero_buckets(self):
        """Snapshot only includes positive-byte buckets."""
        a = _StubAdapter(max_capacity_bytes=10_000)
        # Manually inject a ``0`` entry as if accounting drift left one
        # behind.
        a._bytes_by_cache_salt["ghost"] = 0
        a._bytes_by_cache_salt["alice"] = 100
        a._total_bytes_used = 100
        u = a.get_usage()
        assert u.bytes_by_cache_salt == {"alice": 100}

    def test_size_list_length_mismatch_raises(self):
        """``zip(strict=True)`` catches caller bugs where keys/sizes drift
        out of sync — that would silently corrupt accounting otherwise."""
        a = _StubAdapter(max_capacity_bytes=10_000)
        with pytest.raises(ValueError):
            a._notify_keys_stored([_make_key(1)], [100, 200])

    def test_underflow_clamps_to_zero(self):
        """A delete that would drive ``_total_bytes_used`` negative
        clamps to 0 (and logs a warning, observable via stderr).
        Without the clamp the sentinel ``usage_fraction == -1`` would
        silently disable eviction across the whole adapter."""
        a = _StubAdapter(max_capacity_bytes=10_000)
        k = _make_key(1, salt="alice")
        a._notify_keys_stored([k], [100])
        # Delete reports a larger size than was stored — caller bug.
        a._notify_keys_deleted([k], [500])
        u = a.get_usage()
        assert u.total_bytes_used == 0  # clamped, not -400
        assert u.usage_fraction == 0.0  # not the -1 sentinel

    def test_get_usage_returns_immutable_by_cache_salt_view(self):
        """``bytes_by_cache_salt`` is a read-only ``Mapping`` so a caller
        cannot mutate the snapshot or the adapter's live state."""
        a = _StubAdapter(max_capacity_bytes=10_000)
        k = _make_key(1, salt="alice")
        a._notify_keys_stored([k], [100])
        u = a.get_usage()
        # MappingProxyType raises TypeError on mutation attempts.
        with pytest.raises(TypeError):
            u.bytes_by_cache_salt["bob"] = 999  # type: ignore[index]
        # Original snapshot still intact.
        assert dict(u.bytes_by_cache_salt) == {"alice": 100}

    def test_get_usage_snapshot_is_detached(self):
        """A held ``AdapterUsage`` reference does not see later
        accounting changes — each call returns a fresh snapshot."""
        a = _StubAdapter(max_capacity_bytes=10_000)
        k1 = _make_key(1, salt="alice")
        a._notify_keys_stored([k1], [100])
        u1 = a.get_usage()
        a._notify_keys_stored([_make_key(2, salt="bob")], [200])
        # u1 is the snapshot at the earlier moment.
        assert u1.total_bytes_used == 100
        assert dict(u1.bytes_by_cache_salt) == {"alice": 100}
        # Live state is now 300 / {alice, bob}.
        u2 = a.get_usage()
        assert u2.total_bytes_used == 300
        assert dict(u2.bytes_by_cache_salt) == {"alice": 100, "bob": 200}

    def test_zero_size_notify_is_listener_only(self):
        """Calling ``_notify_keys_stored`` with size=0 fires the listener
        but leaves byte counters untouched. Used by the native connector
        to bump LRU on a re-store without double-counting bytes."""
        a = _StubAdapter(max_capacity_bytes=10_000)
        lst = _RecordingListener()
        a.register_listener(lst)
        k = _make_key(1, salt="alice")
        a._notify_keys_stored([k], [100])
        # Re-store with size=0 — listener fires, bytes unchanged.
        a._notify_keys_stored([k], [0])
        u = a.get_usage()
        assert u.total_bytes_used == 100
        assert dict(u.bytes_by_cache_salt) == {"alice": 100}
        # Listener fired twice (LRU policy can move_to_end on second).
        assert lst.stored == [[k], [k]]

    def test_concurrent_stores_thread_safe(self):
        """Accounting is held under ``_usage_lock``; concurrent notifies
        from many threads must not lose updates."""
        a = _StubAdapter(max_capacity_bytes=10_000_000)
        n_threads = 8
        per_thread = 100

        def worker(idx: int):
            keys = [_make_key(i + idx * per_thread) for i in range(per_thread)]
            sizes = [10] * per_thread
            a._notify_keys_stored(keys, sizes)

        threads = [threading.Thread(target=worker, args=(i,)) for i in range(n_threads)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        assert a.get_usage().total_bytes_used == n_threads * per_thread * 10


# ---------------------------------------------------------------------------
# Listener notifications still fire (regression guard for the refactor)
# ---------------------------------------------------------------------------


class _RecordingListener(L2AdapterListener):
    """Concrete ``L2AdapterListener`` that captures notify calls so tests
    can assert listener invocation."""

    def __init__(self) -> None:
        self.stored: list[list[ObjectKey]] = []
        self.accessed: list[list[ObjectKey]] = []
        self.deleted: list[list[ObjectKey]] = []

    def on_l2_keys_stored(self, keys: list[ObjectKey], sizes: list[int]) -> None:
        self.stored.append(list(keys))

    def on_l2_keys_accessed(self, keys: list[ObjectKey]) -> None:
        self.accessed.append(list(keys))

    def on_l2_keys_deleted(self, keys: list[ObjectKey]) -> None:
        self.deleted.append(list(keys))


class TestListenersStillFire:
    def test_store_notify_fires_listener(self):
        a = _StubAdapter(max_capacity_bytes=1000)
        lst = _RecordingListener()
        a.register_listener(lst)
        k = _make_key(1, salt="alice")
        a._notify_keys_stored([k], [100])
        assert lst.stored == [[k]]

    def test_delete_notify_fires_listener(self):
        a = _StubAdapter(max_capacity_bytes=1000)
        lst = _RecordingListener()
        a.register_listener(lst)
        k = _make_key(1, salt="alice")
        a._notify_keys_stored([k], [100])
        a._notify_keys_deleted([k], [100])
        assert lst.deleted == [[k]]

    def test_accessed_notify_unchanged_signature(self):
        """``_notify_keys_accessed`` does not affect bytes — its signature
        is unchanged from before the refactor."""
        a = _StubAdapter()
        lst = _RecordingListener()
        a.register_listener(lst)
        k = _make_key(1)
        a._notify_keys_accessed([k])
        assert lst.accessed == [[k]]


# ---------------------------------------------------------------------------
# Default 2D lookup-and-lock (row-preserving pair built on the flat pair)
# ---------------------------------------------------------------------------

_LAYOUT_A = MemoryLayoutDesc(shapes=[torch.Size([1])], dtypes=[torch.float32])
_LAYOUT_B = MemoryLayoutDesc(shapes=[torch.Size([2])], dtypes=[torch.float16])


class _FlatRecordingAdapter(MockL2Adapter):
    """In-memory adapter that implements only the flat pair and records the
    arguments of every flat submit, so the inherited 2D pair is the base
    class default."""

    def __init__(self) -> None:
        super().__init__(MockL2AdapterConfig(max_size_gb=0.01, mock_bandwidth_gb=10.0))
        self.flat_submits: list[
            tuple[list[ObjectKey], dict[int, MemoryLayoutDesc]]
        ] = []

    def submit_lookup_and_lock_task(
        self, keys: list[ObjectKey], group_layout_descs: dict[int, MemoryLayoutDesc]
    ) -> L2TaskId:
        self.flat_submits.append((keys, group_layout_descs))
        return super().submit_lookup_and_lock_task(keys, group_layout_descs)


def _memory_obj(size: int = 16) -> TensorMemoryObj:
    meta = MemoryObjMetadata(
        shape=torch.Size([size]),
        dtype=torch.float32,
        address=0,
        phy_size=size * 4,
        fmt=MemoryFormat.KV_2LTD,
        ref_count=1,
    )
    return TensorMemoryObj(
        torch.zeros(size, dtype=torch.float32), meta, parent_allocator=None
    )


def _wait_fd(event_fd: int) -> None:
    poller = select.poll()
    poller.register(event_fd, select.POLLIN)
    assert poller.poll(5000), "event fd was never signaled"
    consume_fd(event_fd)


def _store(adapter: L2AdapterInterface, keys: list[ObjectKey]) -> None:
    adapter.submit_store_task(keys, [_memory_obj() for _ in keys])
    _wait_fd(adapter.get_store_event_fd())
    adapter.pop_completed_store_tasks()


def _bits(bitmap: Bitmap) -> list[bool]:
    return [bitmap.test(i) for i in range(len(bitmap))]


def _flat_lookup(adapter: L2AdapterInterface, keys: list[ObjectKey]) -> list[bool]:
    task_id = adapter.submit_lookup_and_lock_task(keys, {})
    _wait_fd(adapter.get_lookup_and_lock_event_fd())
    result = adapter.query_lookup_and_lock_result(task_id)
    assert result is not None
    adapter.submit_unlock(keys)
    return _bits(result)


def _lookup_2d(
    adapter: L2AdapterInterface,
    key_groups: list[GroupedObjectKeys],
    skip: list[Bitmap] | None = None,
) -> list[list[bool]]:
    task_id = adapter.submit_lookup_and_lock_2d_task(key_groups, skip)
    _wait_fd(adapter.get_lookup_and_lock_event_fd())
    result = adapter.query_lookup_and_lock_2d_result(task_id, key_groups)
    assert result is not None
    adapter.submit_unlock([key for row in key_groups for key in row.keys])
    return [_bits(row) for row in result]


@pytest.fixture
def flat_adapter() -> Iterator[_FlatRecordingAdapter]:
    adapter = _FlatRecordingAdapter()
    yield adapter
    adapter.close()


def _uneven_key_groups() -> list[GroupedObjectKeys]:
    """Three rows of 3, 0 and 2 keys in two object groups."""
    return [
        GroupedObjectKeys(
            keys=[_make_key(0), _make_key(1), _make_key(2)],
            object_group_id=0,
            layout_desc=_LAYOUT_A,
        ),
        GroupedObjectKeys(keys=[], object_group_id=1, layout_desc=_LAYOUT_B),
        GroupedObjectKeys(
            keys=[_make_key(10), _make_key(11)],
            object_group_id=1,
            layout_desc=_LAYOUT_B,
        ),
    ]


class TestDefaultLookupAndLock2D:
    def test_result_is_the_flat_result_cut_into_rows(
        self, flat_adapter: _FlatRecordingAdapter
    ) -> None:
        key_groups = _uneven_key_groups()
        flat_keys = [key for row in key_groups for key in row.keys]
        _store(flat_adapter, [_make_key(0), _make_key(2), _make_key(11)])
        flat_bits = _flat_lookup(flat_adapter, flat_keys)
        flat_adapter.flat_submits.clear()

        rows = _lookup_2d(flat_adapter, key_groups)

        assert rows == [[True, False, True], [], [False, True]]
        assert [bit for row in rows for bit in row] == flat_bits
        # The default submits the rows flattened in row order, with one
        # layout per object group taken from the rows.
        assert flat_adapter.flat_submits == [
            (flat_keys, {0: _LAYOUT_A, 1: _LAYOUT_B}),
        ]

    def test_skip_mask_is_ignored(self, flat_adapter: _FlatRecordingAdapter) -> None:
        key_groups = _uneven_key_groups()
        _store(flat_adapter, [_make_key(0), _make_key(2), _make_key(11)])
        expected = _lookup_2d(flat_adapter, key_groups)
        skip = [Bitmap(3, 3), Bitmap(0), Bitmap(2, 2)]

        # A set result bit is a held lock even on a skipped cell, so the
        # default, which ignores the hint, reports the same rows.
        assert _lookup_2d(flat_adapter, key_groups, skip) == expected

    def test_query_returns_none_while_the_flat_task_is_pending(self) -> None:
        # _StubAdapter's flat query never completes.
        adapter = _StubAdapter()
        key_groups = _uneven_key_groups()
        task_id = adapter.submit_lookup_and_lock_2d_task(key_groups)
        assert adapter.query_lookup_and_lock_2d_result(task_id, key_groups) is None

    def test_query_without_key_groups_raises(self) -> None:
        adapter = _StubAdapter()
        task_id = adapter.submit_lookup_and_lock_2d_task(_uneven_key_groups())
        with pytest.raises(ValueError, match="key_groups"):
            adapter.query_lookup_and_lock_2d_result(task_id)
