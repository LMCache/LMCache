# SPDX-License-Identifier: Apache-2.0
"""Parameterized CPU lifecycle & lock-conservation conformance tests for L2 adapters."""

# Future
from __future__ import annotations

# Standard
from collections.abc import Iterator
from pathlib import Path
import select
import threading
import time
import warnings

# Third Party
import pytest
import torch

# First Party
from lmcache.lmcache_native import Bitmap
from lmcache.v1.distributed.api import MemoryLayoutDesc, ObjectKey
from lmcache.v1.distributed.config import L1ManagerConfig, L1MemoryManagerConfig
from lmcache.v1.distributed.internal_api import L2AdapterListener, L2StoreResult
from lmcache.v1.distributed.l1_manager import DramL1Manager
from lmcache.v1.distributed.l2_adapters.base import L2AdapterInterface, L2TaskId
from lmcache.v1.distributed.l2_adapters.fault_inject_l2_adapter import (
    FaultInjectL2Adapter,
)
from lmcache.v1.distributed.l2_adapters.fs_l2_adapter import (
    FSL2Adapter,
    FSL2AdapterConfig,
)
from lmcache.v1.distributed.l2_adapters.mock_l2_adapter import (
    MockL2Adapter,
    MockL2AdapterConfig,
)
from lmcache.v1.distributed.l2_adapters.serde_wrapper import SerdeL2AdapterWrapper
from lmcache.v1.distributed.serde import SerdeProcessor, SerdeTaskId
from lmcache.v1.memory_management import (
    MemoryFormat,
    MemoryObj,
    MemoryObjMetadata,
    TensorMemoryObj,
)
from lmcache.v1.platform import consume_fd, create_event_notifier
import lmcache.v1.memory_management as memory_management

_EMPTY_LAYOUT = MemoryLayoutDesc(shapes=[], dtypes=[])

# FSL2Adapter is intentionally lock-free (submit_unlock is a no-op and a
# concurrent delete turns a subsequent load into a clean miss).
_SUPPORTS_READ_LOCKS = {
    "mock": True,
    "fs": False,
    "fault_inject_mock": True,
    "serde_mock": True,
}

_KINDS = ["mock", "fs", "fault_inject_mock", "serde_mock"]


class _RecordingListener(L2AdapterListener):
    def __init__(self) -> None:
        self.stored: list[tuple[list[ObjectKey], list[int]]] = []
        self.accessed: list[list[ObjectKey]] = []
        self.deleted: list[list[ObjectKey]] = []

    def on_l2_keys_stored(self, keys: list[ObjectKey], sizes: list[int]) -> None:
        self.stored.append((list(keys), list(sizes)))

    def on_l2_keys_accessed(self, keys: list[ObjectKey]) -> None:
        self.accessed.append(list(keys))

    def on_l2_keys_deleted(self, keys: list[ObjectKey]) -> None:
        self.deleted.append(list(keys))


def _make_key(chunk_id: int, salt: str = "s0") -> ObjectKey:
    return ObjectKey(
        chunk_hash=ObjectKey.IntHash2Bytes(chunk_id),
        model_name="conformance-model",
        kv_rank=0,
        cache_salt=salt,
    )


def _make_obj(num_floats: int = 256, fill: float = 1.0) -> TensorMemoryObj:
    raw = torch.empty(num_floats, dtype=torch.float32)
    raw.fill_(fill)
    meta = MemoryObjMetadata(
        shape=torch.Size([num_floats]),
        dtype=torch.float32,
        address=0,
        phy_size=num_floats * 4,
        fmt=MemoryFormat.KV_2LTD,
        ref_count=1,
        shapes=[torch.Size([num_floats])],
        dtypes=[torch.float32],
    )
    return TensorMemoryObj(raw, meta, parent_allocator=None)


def _wait_fd(efd: int, timeout_s: float = 5.0) -> None:
    poll = select.poll()
    poll.register(efd, select.POLLIN)
    events = poll.poll(timeout_s * 1000)
    assert events, f"Timed out waiting on event fd {efd}"
    try:
        consume_fd(efd)
    except BlockingIOError:
        pass


def _store(
    adapter: L2AdapterInterface, keys: list[ObjectKey], objs: list[TensorMemoryObj]
) -> dict[L2TaskId, L2StoreResult]:
    tid = adapter.submit_store_task(keys, list(objs))
    deadline = time.monotonic() + 5.0
    while time.monotonic() < deadline:
        _wait_fd(adapter.get_store_event_fd(), timeout_s=2.0)
        done = adapter.pop_completed_store_tasks()
        if tid in done:
            return done
    raise TimeoutError(f"Store task {tid} did not complete")


def _lookup_and_lock(adapter: L2AdapterInterface, keys: list[ObjectKey]) -> Bitmap:
    tid = adapter.submit_lookup_and_lock_task(keys, {0: _EMPTY_LAYOUT})
    deadline = time.monotonic() + 5.0
    while time.monotonic() < deadline:
        _wait_fd(adapter.get_lookup_and_lock_event_fd(), timeout_s=2.0)
        res = adapter.query_lookup_and_lock_result(tid)
        if res is not None:
            return res
    raise TimeoutError(f"Lookup task {tid} did not complete")


def _load(
    adapter: L2AdapterInterface, keys: list[ObjectKey], objs: list[TensorMemoryObj]
) -> Bitmap:
    tid = adapter.submit_load_task(keys, list(objs))
    deadline = time.monotonic() + 5.0
    while time.monotonic() < deadline:
        _wait_fd(adapter.get_load_event_fd(), timeout_s=2.0)
        res = adapter.query_load_result(tid)
        if res is not None:
            return res
    raise TimeoutError(f"Load task {tid} did not complete")


class _CopySerde(SerdeProcessor):
    """Minimal byte-copying SerdeProcessor for CPU conformance tests."""

    def __init__(self) -> None:
        self._serialize_notifier = create_event_notifier()
        self._deserialize_notifier = create_event_notifier()
        self._lock = threading.Lock()
        self._next_id = 0
        self._ser_done: dict[SerdeTaskId, bool] = {}
        self._deser_done: dict[SerdeTaskId, bool] = {}

    def get_serialize_event_fd(self) -> int:
        return self._serialize_notifier.fileno()

    def get_deserialize_event_fd(self) -> int:
        return self._deserialize_notifier.fileno()

    def submit_serialize(
        self,
        src_objs: list[MemoryObj],
        dst_objs: list[MemoryObj],
        keys: list[ObjectKey],
    ) -> SerdeTaskId:
        for src, dst in zip(src_objs, dst_objs, strict=True):
            assert src.tensor is not None and dst.tensor is not None
            n = min(src.get_size(), dst.get_size())
            dst.tensor.view(torch.uint8).reshape(-1)[:n].copy_(
                src.tensor.view(torch.uint8).reshape(-1)[:n]
            )
        with self._lock:
            self._next_id += 1
            tid = self._next_id
            self._ser_done[tid] = True
        self._serialize_notifier.notify()
        return tid

    def query_serialize_result(self, task_id: SerdeTaskId) -> bool | None:
        with self._lock:
            return self._ser_done.pop(task_id, None)

    def submit_deserialize(
        self,
        src_objs: list[MemoryObj],
        dst_objs: list[MemoryObj],
        keys: list[ObjectKey],
    ) -> SerdeTaskId:
        for src, dst in zip(src_objs, dst_objs, strict=True):
            assert src.tensor is not None and dst.tensor is not None
            n = min(src.get_size(), dst.get_size())
            dst.tensor.view(torch.uint8).reshape(-1)[:n].copy_(
                src.tensor.view(torch.uint8).reshape(-1)[:n]
            )
        with self._lock:
            self._next_id += 1
            tid = self._next_id
            self._deser_done[tid] = True
        self._deserialize_notifier.notify()
        return tid

    def query_deserialize_result(self, task_id: SerdeTaskId) -> bool | None:
        with self._lock:
            return self._deser_done.pop(task_id, None)

    def estimate_serialized_size(self, layout_desc: MemoryLayoutDesc) -> int:
        return 4096

    def close(self) -> None:
        self._serialize_notifier.close()
        self._deserialize_notifier.close()


def _make_adapter(
    kind: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> tuple[L2AdapterInterface, DramL1Manager | None]:
    if kind == "mock":
        return (
            MockL2Adapter(
                MockL2AdapterConfig(max_size_gb=0.001, mock_bandwidth_gb=10.0)
            ),
            None,
        )
    if kind == "fs":
        return FSL2Adapter(FSL2AdapterConfig(base_path=str(tmp_path / "fs"))), None
    if kind == "fault_inject_mock":
        inner = MockL2Adapter(
            MockL2AdapterConfig(max_size_gb=0.001, mock_bandwidth_gb=10.0)
        )
        return FaultInjectL2Adapter(inner, rate=0.0, seed=0, gap_indices=()), None
    if kind == "serde_mock":
        monkeypatch.setattr(
            memory_management,
            "_allocate_cpu_memory",
            lambda size, *args, **kwargs: torch.empty(size, dtype=torch.uint8),
        )
        monkeypatch.setattr(memory_management, "_free_cpu_memory", lambda *a, **k: None)
        l1 = DramL1Manager(
            L1ManagerConfig(
                L1MemoryManagerConfig(
                    size_in_bytes=16 * 4096, use_lazy=False, shm_name=""
                )
            )
        )
        inner = MockL2Adapter(
            MockL2AdapterConfig(max_size_gb=0.001, mock_bandwidth_gb=10.0)
        )
        return SerdeL2AdapterWrapper(inner, _CopySerde(), l1), l1
    raise ValueError(kind)


@pytest.fixture
def adapter_bundle(
    request: pytest.FixtureRequest, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> Iterator[tuple[L2AdapterInterface, _RecordingListener, str]]:
    kind = request.param
    adp, l1 = _make_adapter(kind, tmp_path, monkeypatch)
    listener = _RecordingListener()
    adp.register_listener(listener)
    try:
        yield adp, listener, kind
    finally:
        try:
            adp.close()
        except Exception:
            pass
        if l1 is not None:
            try:
                l1.close()
            except Exception:
                pass


@pytest.mark.parametrize("adapter_bundle", _KINDS, indirect=True)
def test_c0_distinct_event_fds(adapter_bundle) -> None:
    """C0: Store, lookup_and_lock, and load event fds are 3 distinct valid fds."""
    adp, _, _ = adapter_bundle
    fds = [
        adp.get_store_event_fd(),
        adp.get_lookup_and_lock_event_fd(),
        adp.get_load_event_fd(),
    ]
    assert all(isinstance(fd, int) and fd >= 0 for fd in fds)
    assert len(set(fds)) == 3


@pytest.mark.parametrize("adapter_bundle", _KINDS, indirect=True)
def test_c1_delete_skips_read_locked_keys(adapter_bundle) -> None:
    """C1: Read-locked keys survive delete() on lock-supporting adapters."""
    adp, _, kind = adapter_bundle
    k_locked = _make_key(1)
    k_unlocked = _make_key(2)
    obj1, obj2 = _make_obj(256, 3.0), _make_obj(256, 4.0)
    res = _store(adp, [k_locked, k_unlocked], [obj1, obj2])
    assert all(v.is_successful() for v in res.values())

    lock_bm = _lookup_and_lock(adp, [k_locked])
    assert lock_bm.test(0)

    adp.delete([k_locked, k_unlocked])

    bm_after = _lookup_and_lock(adp, [k_unlocked])
    assert not bm_after.test(0)

    dst = _make_obj(256, 0.0)
    load_bm = _load(adp, [k_locked], [dst])
    if _SUPPORTS_READ_LOCKS[kind]:
        assert load_bm.test(0)
        assert dst.tensor is not None and obj1.tensor is not None
        assert torch.allclose(dst.tensor, obj1.tensor)

        # After unlocking, delete removes k_locked.
        adp.submit_unlock([k_locked])
        time.sleep(0.05)
        adp.delete([k_locked])
        bm_final = _lookup_and_lock(adp, [k_locked])
        assert not bm_final.test(0)
    else:
        # Lock-free adapters degrade a concurrent delete+load to a clean miss.
        assert not load_bm.test(0)


@pytest.mark.parametrize("adapter_bundle", _KINDS, indirect=True)
def test_c2_double_delete_and_duplicate_unlock_idempotent(adapter_bundle) -> None:
    """C2: Double delete, missing delete, and duplicate unlock never underflow."""
    adp, _, _ = adapter_bundle
    k1 = _make_key(10, salt="alpha")
    k_missing = _make_key(999, salt="alpha")
    obj1 = _make_obj(256, 2.0)

    _store(adp, [k1], [obj1])
    adp.submit_unlock([k1, k_missing])
    adp.submit_unlock([k1])
    time.sleep(0.05)

    # Re-locking after excess unlocks must still protect k1 until unlocked.
    bm = _lookup_and_lock(adp, [k1])
    assert bm.test(0)
    adp.submit_unlock([k1])
    time.sleep(0.05)

    adp.delete([k1, k_missing])
    adp.delete([k1, k_missing])
    usage = adp.get_usage()
    assert usage.total_bytes_used == 0
    assert dict(usage.bytes_by_cache_salt) == {}


@pytest.mark.parametrize("adapter_bundle", _KINDS, indirect=True)
def test_c3_usage_accounting_exactness_and_restore_idempotency(
    adapter_bundle,
) -> None:
    """C3: Duplicate stores must not double-count usage; delete restores to zero."""
    adp, _, _ = adapter_bundle
    k1 = _make_key(21, salt="tenant-a")
    k2 = _make_key(22, salt="tenant-b")
    obj1, obj2 = _make_obj(256, 1.0), _make_obj(512, 2.0)

    r1 = _store(adp, [k1], [obj1])
    sz1 = next(iter(r1.values())).bytes_transferred()
    r2 = _store(adp, [k2], [obj2])
    sz2 = next(iter(r2.values())).bytes_transferred()
    assert sz1 > 0 and sz2 > 0
    # Re-store k1 (already exists) -> usage must stay sz1 + sz2.
    _store(adp, [k1], [obj1])

    usage = adp.get_usage()
    assert usage.total_bytes_used == sz1 + sz2
    assert dict(usage.bytes_by_cache_salt) == {"tenant-a": sz1, "tenant-b": sz2}

    adp.delete([k1])
    usage2 = adp.get_usage()
    assert usage2.total_bytes_used == sz2
    assert dict(usage2.bytes_by_cache_salt) == {"tenant-b": sz2}

    adp.delete([k2])
    usage3 = adp.get_usage()
    assert usage3.total_bytes_used == 0
    assert dict(usage3.bytes_by_cache_salt) == {}


@pytest.mark.parametrize("adapter_bundle", _KINDS, indirect=True)
def test_c4_close_idempotency(adapter_bundle) -> None:
    """C4: Calling close() twice must be idempotent and never raise."""
    adp, _, _ = adapter_bundle
    adp.close()
    adp.close()


@pytest.mark.parametrize("adapter_bundle", _KINDS, indirect=True)
def test_c5_post_close_ops_fail_cleanly(adapter_bundle) -> None:
    """C5: get_usage/delete after close() never raise or leak unawaited coroutines."""
    adp, _, _ = adapter_bundle
    k1 = _make_key(31)
    adp.close()
    usage = adp.get_usage()
    assert usage.total_bytes_used >= 0
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", RuntimeWarning)
        adp.delete([k1])
    unawaited = [w for w in caught if "never awaited" in str(w.message)]
    assert not unawaited, f"Unawaited coroutine warning after close(): {unawaited}"
