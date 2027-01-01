# SPDX-License-Identifier: Apache-2.0
"""CPU unit tests for CUDA VMM context binding and atomic IPC ``close()``.

Exercises ``VmmCudaIPCWrapper`` and ``RawCudaIPCWrapper`` without requiring a
GPU, ``cupy``, or ``cuda-bindings`` by stubbing the driver/runtime interfaces:

- ``VmmCudaIPCWrapper.to_tensor()`` and ``VmmCudaIPCWrapper.close()`` bind the
  target device's primary CUDA context on threads that have no current context
  (e.g., fresh gRPC registration threads and reaper/rollback threads).
- ``VmmCudaIPCWrapper.close()`` tears down ``cuMemUnmap`` -> ``cuMemAddressFree``
  -> ``cuMemRelease`` sequentially, skipping ``cuMemAddressFree`` when
  ``cuMemUnmap`` fails while still releasing the allocation handle.
- Concurrent ``close()`` calls on both ``RawCudaIPCWrapper`` and
  ``VmmCudaIPCWrapper`` atomically claim ``_opens`` (and ``_fd``) under
  ``_MAPPINGS_LOCK``, preventing refcount underflow UAF and OS FD double-close.
"""

# Future
from __future__ import annotations

# Standard
from collections.abc import Iterator
from contextlib import contextmanager, nullcontext
from types import SimpleNamespace
from typing import Any, Literal
import os
import sys
import threading

# Third Party
import pytest
import torch

# First Party
from lmcache.v1.platform.base.ipc_wire import TensorMetadata
from lmcache.v1.platform.devices.cuda import ipc_wrapper as ipc_mod
from lmcache.v1.platform.devices.cuda import utils as cuda_utils
from lmcache.v1.platform.devices.cuda.ipc_wire import RawCudaIPCData, VmmCudaIPCData
from lmcache.v1.platform.devices.cuda.ipc_wrapper import (
    RawCudaIPCWrapper,
    VmmCudaIPCWrapper,
    _VmmMapping,
)
from lmcache.v1.platform.devices.rocm.ipc_wire import VmmRocmIPCData
from lmcache.v1.platform.devices.rocm.ipc_wrapper import VmmRocmIPCWrapper

_ALLOC_SIZE = 2 * 1024 * 1024
_ALLOC_OFFSET = 4096
_NBYTES = 16


@pytest.fixture(autouse=True)
def _isolate_mapping_registries() -> Iterator[None]:
    """Snapshot and restore process-wide IPC mapping registries around tests."""
    saved_raw = dict(ipc_mod._MAPPED_ALLOCATIONS)
    saved_vmm = dict(ipc_mod._MAPPED_VMM_ALLOCATIONS)
    ipc_mod._MAPPED_ALLOCATIONS.clear()
    ipc_mod._MAPPED_VMM_ALLOCATIONS.clear()
    try:
        yield
    finally:
        ipc_mod._MAPPED_ALLOCATIONS.clear()
        ipc_mod._MAPPED_ALLOCATIONS.update(saved_raw)
        ipc_mod._MAPPED_VMM_ALLOCATIONS.clear()
        ipc_mod._MAPPED_VMM_ALLOCATIONS.update(saved_vmm)


class _FakeCUresult:
    CUDA_SUCCESS = 0
    CUDA_ERROR_INVALID_VALUE = 1
    CUDA_ERROR_INVALID_CONTEXT = 201


class _FakeCUmemAllocationHandleType:
    CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR = 1
    CU_MEM_HANDLE_TYPE_FABRIC = 8


class _FakeCUmemLocationType:
    CU_MEM_LOCATION_TYPE_DEVICE = 1


class _FakeCUmemAccessFlags:
    CU_MEM_ACCESS_FLAGS_PROT_READWRITE = 3


class _FakeCUmemAccessDesc:
    def __init__(self) -> None:
        self.location = SimpleNamespace(type=0, id=0)
        self.flags = 0


class _FakeVmmDriver:
    """Thread-aware CUDA driver double that enforces active CUDA contexts."""

    CUresult = _FakeCUresult
    CUmemAllocationHandleType = _FakeCUmemAllocationHandleType
    CUmemLocationType = _FakeCUmemLocationType
    CUmemAccess_flags = _FakeCUmemAccessFlags
    CUmemAccessDesc = _FakeCUmemAccessDesc

    def __init__(
        self,
        *,
        unmap_err: int = _FakeCUresult.CUDA_SUCCESS,
        free_err: int = _FakeCUresult.CUDA_SUCCESS,
        release_err: int = _FakeCUresult.CUDA_SUCCESS,
    ) -> None:
        self._tls = threading.local()
        self.events: list[str] = []
        self.live_handles: set[int] = set()
        self.live_va: set[int] = set()
        self.live_mappings: set[int] = set()
        self.primary_ctx_refs: dict[int, int] = {}
        self._next_handle = 100
        self._next_va = 0x7F00_0000_0000
        self._unmap_err = unmap_err
        self._free_err = free_err
        self._release_err = release_err

    def current_ctx(self) -> int:
        return int(getattr(self._tls, "ctx", 0))

    def _require_ctx(self) -> bool:
        return self.current_ctx() != 0

    def cuCtxGetCurrent(self) -> tuple[int, int]:
        return (self.CUresult.CUDA_SUCCESS, self.current_ctx())

    def cuDeviceGet(self, device_index: int) -> tuple[int, int]:
        return (self.CUresult.CUDA_SUCCESS, device_index)

    def cuDevicePrimaryCtxRetain(self, device: int) -> tuple[int, int]:
        self.primary_ctx_refs[device] = self.primary_ctx_refs.get(device, 0) + 1
        return (self.CUresult.CUDA_SUCCESS, 1000 + device)

    def cuCtxSetCurrent(self, ctx: int) -> tuple[int]:
        self._tls.ctx = int(ctx)
        self.events.append(f"cuCtxSetCurrent:{int(ctx) - 1000}")
        return (self.CUresult.CUDA_SUCCESS,)

    def cuDevicePrimaryCtxRelease(self, device: int) -> tuple[int]:
        self.primary_ctx_refs[device] = self.primary_ctx_refs.get(device, 0) - 1
        return (self.CUresult.CUDA_SUCCESS,)

    def cuMemImportFromShareableHandle(
        self, _shareable: object, _handle_type: object
    ) -> tuple[int, int]:
        self.events.append("cuMemImportFromShareableHandle")
        if not self._require_ctx():
            return (self.CUresult.CUDA_ERROR_INVALID_CONTEXT, 0)
        handle = self._next_handle
        self._next_handle += 1
        self.live_handles.add(handle)
        return (self.CUresult.CUDA_SUCCESS, handle)

    def cuMemAddressReserve(
        self, _size: int, _alignment: int, _addr: int, _flags: int
    ) -> tuple[int, int]:
        self.events.append("cuMemAddressReserve")
        if not self._require_ctx():
            return (self.CUresult.CUDA_ERROR_INVALID_CONTEXT, 0)
        base = self._next_va
        self._next_va += _ALLOC_SIZE
        self.live_va.add(base)
        return (self.CUresult.CUDA_SUCCESS, base)

    def cuMemMap(
        self, base: int, _size: int, _offset: int, _handle: int, _flags: int
    ) -> tuple[int]:
        self.events.append("cuMemMap")
        if not self._require_ctx():
            return (self.CUresult.CUDA_ERROR_INVALID_CONTEXT,)
        self.live_mappings.add(base)
        return (self.CUresult.CUDA_SUCCESS,)

    def cuMemSetAccess(
        self, _base: int, _size: int, _descs: list[object], _count: int
    ) -> tuple[int]:
        self.events.append("cuMemSetAccess")
        if not self._require_ctx():
            return (self.CUresult.CUDA_ERROR_INVALID_CONTEXT,)
        return (self.CUresult.CUDA_SUCCESS,)

    def cuMemUnmap(self, base: int, _size: int) -> tuple[int]:
        self.events.append("cuMemUnmap")
        if not self._require_ctx():
            return (self.CUresult.CUDA_ERROR_INVALID_CONTEXT,)
        if self._unmap_err != self.CUresult.CUDA_SUCCESS:
            return (self._unmap_err,)
        self.live_mappings.discard(base)
        return (self.CUresult.CUDA_SUCCESS,)

    def cuMemAddressFree(self, base: int, _size: int) -> tuple[int]:
        self.events.append("cuMemAddressFree")
        if not self._require_ctx():
            return (self.CUresult.CUDA_ERROR_INVALID_CONTEXT,)
        if self._free_err != self.CUresult.CUDA_SUCCESS:
            return (self._free_err,)
        self.live_va.discard(base)
        return (self.CUresult.CUDA_SUCCESS,)

    def cuMemRelease(self, handle: int) -> tuple[int]:
        self.events.append("cuMemRelease")
        if not self._require_ctx():
            return (self.CUresult.CUDA_ERROR_INVALID_CONTEXT,)
        if self._release_err != self.CUresult.CUDA_SUCCESS:
            return (self._release_err,)
        self.live_handles.discard(handle)
        return (self.CUresult.CUDA_SUCCESS,)


def _make_fake_cupy() -> SimpleNamespace:
    class _UnownedMemory:
        def __init__(self, ptr: int, size: int, owner: object = None) -> None:
            self.ptr = ptr
            self.size = size
            self.owner = owner

    class _MemoryPointer:
        def __init__(self, mem: _UnownedMemory, offset: int) -> None:
            self.mem = mem
            self.offset = offset

    class _NdArray:
        def __init__(
            self, size: int, dtype: object = None, memptr: object = None
        ) -> None:
            self.size = size
            self.dtype = dtype
            self.memptr = memptr

    return SimpleNamespace(
        uint8="uint8",
        ndarray=_NdArray,
        cuda=SimpleNamespace(
            Device=lambda _idx: nullcontext(),
            UnownedMemory=_UnownedMemory,
            MemoryPointer=_MemoryPointer,
        ),
    )


def _make_vmm_wrapper(
    *,
    export_id: bytes | None = None,
    kind: Literal["posix_fd", "fabric"] = "fabric",
    device_uuid: str = "gpu-uuid-0",
    cls: type[VmmCudaIPCWrapper] = VmmCudaIPCWrapper,
) -> VmmCudaIPCWrapper:
    eid = export_id if export_id is not None else b"0123456789abcdef"
    wire_cls = VmmRocmIPCData if cls is VmmRocmIPCWrapper else VmmCudaIPCData
    data = wire_cls(
        version=1,
        metadata=TensorMetadata("float32", (4,), (1,), 0, device_uuid),
        export_id=eid,
        kind=kind,
        fabric_blob=(b"\xab" * 64) if kind == "fabric" else None,
        alloc_size=_ALLOC_SIZE,
        alloc_offset=_ALLOC_OFFSET,
        nbytes=_NBYTES,
    )
    return cls.from_wire(data)


def _make_raw_wrapper(
    *,
    ipc_handle: bytes | None = None,
    device_uuid: str = "gpu-uuid-0",
) -> RawCudaIPCWrapper:
    handle = ipc_handle if ipc_handle is not None else (b"\xcd" * 64)
    data = RawCudaIPCData(
        version=1,
        metadata=TensorMetadata("float32", (4,), (1,), 0, device_uuid),
        ipc_handle=handle,
        alloc_offset=0,
        nbytes=_NBYTES,
    )
    return RawCudaIPCWrapper.from_wire(data)


class _ContendedLock:
    """Lock proxy that deterministically queues N threads before releasing."""

    def __init__(self, target_waiters: int) -> None:
        self._lock = threading.Lock()
        self._meta_lock = threading.Lock()
        self._waiters = 0
        self._target_waiters = target_waiters
        self.all_waiting = threading.Event()

    def hold(self) -> None:
        self._lock.acquire()

    def release_hold(self) -> None:
        self._lock.release()

    def locked(self) -> bool:
        return self._lock.locked()

    def __enter__(self) -> bool:
        with self._meta_lock:
            self._waiters += 1
            if self._waiters >= self._target_waiters:
                self.all_waiting.set()
        return self._lock.acquire()

    def __exit__(self, *exc: object) -> None:
        self._lock.release()


def _install_fake_cuda_env(
    monkeypatch: pytest.MonkeyPatch,
    driver: _FakeVmmDriver,
    device_index: int,
) -> None:
    """Patch torch.cuda.device, cupy, dlpack, and cuda bindings on CPU."""

    @contextmanager
    def _fake_cuda_device(dev: int) -> Iterator[None]:
        # Mirror real PyTorch: torch.cuda.device(dev) does not eagerly bind the
        # driver context when dev == 0 is already the thread-local default.
        driver.events.append(f"device_enter:{dev}")
        try:
            yield
        finally:
            driver.events.append(f"device_exit:{dev}")

    monkeypatch.setattr(torch.cuda, "device", _fake_cuda_device)
    monkeypatch.setitem(sys.modules, "cupy", _make_fake_cupy())
    monkeypatch.setattr(
        torch,
        "from_dlpack",
        lambda arr: torch.zeros(arr.size, dtype=torch.uint8),
    )
    fake_cuda = SimpleNamespace(driver=driver)
    monkeypatch.setattr(cuda_utils, "_cuda", fake_cuda)
    monkeypatch.setattr(ipc_mod, "_cuda", fake_cuda)
    monkeypatch.setattr(
        VmmCudaIPCWrapper,
        "_get_device_index_from_uuid",
        staticmethod(lambda _uuid: device_index),
    )


@pytest.mark.parametrize("device_index", [0, 2])
def test_vmm_to_tensor_and_close_bind_context_on_unbound_threads(
    monkeypatch: pytest.MonkeyPatch,
    device_index: int,
) -> None:
    """Fresh threads without a CUDA context bind primary context before driver calls."""
    driver = _FakeVmmDriver()
    _install_fake_cuda_env(monkeypatch, driver, device_index)
    wrapper = _make_vmm_wrapper()

    # 1. Import on a fresh gRPC-like thread with no active CUDA context.
    import_result: dict[str, Any] = {}

    def _import_worker() -> None:
        assert driver.current_ctx() == 0
        try:
            import_result["tensor"] = wrapper.to_tensor()
        except BaseException as exc:  # pragma: no cover - surfaced below
            import_result["error"] = exc

    t_import = threading.Thread(target=_import_worker)
    t_import.start()
    t_import.join(timeout=5.0)
    assert not t_import.is_alive()
    assert "error" not in import_result, import_result.get("error")

    tensor = import_result["tensor"]
    assert tensor.dtype == torch.float32
    assert tuple(tensor.shape) == (4,)
    assert tuple(tensor.stride()) == (1,)
    assert driver.events == [
        f"device_enter:{device_index}",
        f"cuCtxSetCurrent:{device_index}",
        "cuMemImportFromShareableHandle",
        "cuMemAddressReserve",
        "cuMemMap",
        "cuMemSetAccess",
        f"device_exit:{device_index}",
    ]
    assert driver.primary_ctx_refs == {device_index: 0}
    assert len(driver.live_handles) == 1
    assert len(driver.live_va) == 1
    assert len(driver.live_mappings) == 1

    # 2. Close on a separate fresh reaper/rollback thread with no active context.
    driver.events.clear()
    close_errors: list[BaseException] = []

    def _reaper_worker() -> None:
        assert driver.current_ctx() == 0
        try:
            wrapper.close()
        except BaseException as exc:  # pragma: no cover - surfaced below
            close_errors.append(exc)

    t_close = threading.Thread(target=_reaper_worker)
    t_close.start()
    t_close.join(timeout=5.0)
    assert not t_close.is_alive()
    assert not close_errors

    assert driver.events == [
        f"device_enter:{device_index}",
        f"cuCtxSetCurrent:{device_index}",
        "cuMemUnmap",
        "cuMemAddressFree",
        "cuMemRelease",
        f"device_exit:{device_index}",
    ]
    assert driver.primary_ctx_refs == {device_index: 0}
    assert not driver.live_handles
    assert not driver.live_va
    assert not driver.live_mappings
    assert wrapper._export_id not in ipc_mod._MAPPED_VMM_ALLOCATIONS

    # Idempotent second close issues no additional driver calls.
    driver.events.clear()
    wrapper.close()
    assert driver.events == []


def test_vmm_close_skips_address_free_when_unmap_fails_but_releases_handle(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When cuMemUnmap fails, skip cuMemAddressFree but still call cuMemRelease."""
    driver = _FakeVmmDriver(unmap_err=_FakeCUresult.CUDA_ERROR_INVALID_VALUE)
    _install_fake_cuda_env(monkeypatch, driver, device_index=0)

    wrapper = _make_vmm_wrapper()
    base_ptr = 0x7F00_1000_0000
    alloc_handle = 42
    driver.live_handles.add(alloc_handle)
    driver.live_va.add(base_ptr)
    driver.live_mappings.add(base_ptr)
    ipc_mod._MAPPED_VMM_ALLOCATIONS[wrapper._export_id] = _VmmMapping(
        base_ptr=base_ptr,
        alloc_handle=alloc_handle,
        refcount=1,
    )
    wrapper._opens = 1

    wrapper.close()

    assert driver.events == [
        "device_enter:0",
        "cuCtxSetCurrent:0",
        "cuMemUnmap",
        "cuMemRelease",
        "device_exit:0",
    ]
    assert "cuMemAddressFree" not in driver.events
    assert not driver.live_handles
    assert wrapper._export_id not in ipc_mod._MAPPED_VMM_ALLOCATIONS


def test_vmm_close_still_releases_handle_when_address_free_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When cuMemAddressFree fails after unmap, cuMemRelease still runs."""
    driver = _FakeVmmDriver(free_err=_FakeCUresult.CUDA_ERROR_INVALID_VALUE)
    _install_fake_cuda_env(monkeypatch, driver, device_index=0)

    wrapper = _make_vmm_wrapper()
    base_ptr = 0x7F00_2000_0000
    alloc_handle = 43
    driver.live_handles.add(alloc_handle)
    driver.live_va.add(base_ptr)
    driver.live_mappings.add(base_ptr)
    ipc_mod._MAPPED_VMM_ALLOCATIONS[wrapper._export_id] = _VmmMapping(
        base_ptr=base_ptr,
        alloc_handle=alloc_handle,
        refcount=1,
    )
    wrapper._opens = 1

    wrapper.close()

    assert driver.events == [
        "device_enter:0",
        "cuCtxSetCurrent:0",
        "cuMemUnmap",
        "cuMemAddressFree",
        "cuMemRelease",
        "device_exit:0",
    ]
    assert not driver.live_mappings
    assert not driver.live_handles


def test_vmm_close_concurrent_refcount_decrement_happens_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Concurrent close() on one VMM wrapper must not underflow a shared refcount."""
    driver = _FakeVmmDriver()
    _install_fake_cuda_env(monkeypatch, driver, device_index=0)

    export_id = b"fedcba9876543210"
    w1 = _make_vmm_wrapper(export_id=export_id)
    w2 = _make_vmm_wrapper(export_id=export_id)
    base_ptr = 0x7F00_3000_0000
    alloc_handle = 55
    driver.live_handles.add(alloc_handle)
    driver.live_va.add(base_ptr)
    driver.live_mappings.add(base_ptr)
    entry = _VmmMapping(base_ptr=base_ptr, alloc_handle=alloc_handle, refcount=2)
    ipc_mod._MAPPED_VMM_ALLOCATIONS[export_id] = entry
    w1._opens = 1
    w2._opens = 1

    contended = _ContendedLock(target_waiters=2)
    monkeypatch.setattr(ipc_mod, "_MAPPINGS_LOCK", contended)

    errors: list[BaseException] = []

    def _close_w1() -> None:
        try:
            w1.close()
        except BaseException as exc:  # pragma: no cover - surfaced below
            errors.append(exc)

    contended.hold()
    threads = [threading.Thread(target=_close_w1) for _ in range(2)]
    try:
        for t in threads:
            t.start()
        assert contended.all_waiting.wait(timeout=5.0)
    finally:
        contended.release_hold()

    for t in threads:
        t.join(timeout=5.0)
        assert not t.is_alive()

    assert not errors
    # w1's single open was subtracted exactly once; w2's live mapping remains intact.
    assert w1._opens == 0
    assert entry.refcount == 1
    assert export_id in ipc_mod._MAPPED_VMM_ALLOCATIONS
    assert driver.events == []
    assert len(driver.live_mappings) == 1
    assert len(driver.live_handles) == 1

    # Closing w2 releases the final reference and unmaps exactly once.
    w2.close()
    assert export_id not in ipc_mod._MAPPED_VMM_ALLOCATIONS
    assert not driver.live_mappings
    assert not driver.live_va
    assert not driver.live_handles


def test_raw_close_concurrent_refcount_decrement_happens_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Concurrent close() on one RawCudaIPCWrapper must not underflow refcount."""
    closed_ptrs: list[int] = []
    cuda_success = 0

    def _fake_close_mem_handle(ptr: int) -> tuple[int]:
        closed_ptrs.append(ptr)
        return (cuda_success,)

    fake_runtime = SimpleNamespace(
        cudaError_t=SimpleNamespace(cudaSuccess=cuda_success),
        cudaIpcCloseMemHandle=_fake_close_mem_handle,
    )
    monkeypatch.setattr(ipc_mod, "_cuda", SimpleNamespace(runtime=fake_runtime))
    monkeypatch.setattr(torch.cuda, "device", lambda _dev: nullcontext())
    monkeypatch.setattr(
        RawCudaIPCWrapper,
        "_get_device_index_from_uuid",
        staticmethod(lambda _uuid: 0),
    )

    handle = b"\xef" * 64
    w1 = _make_raw_wrapper(ipc_handle=handle)
    w2 = _make_raw_wrapper(ipc_handle=handle)
    base_ptr = 0x7F00_4000_0000
    entry = [base_ptr, 2]
    ipc_mod._MAPPED_ALLOCATIONS[handle] = entry
    w1._opens = 1
    w2._opens = 1

    contended = _ContendedLock(target_waiters=2)
    monkeypatch.setattr(ipc_mod, "_MAPPINGS_LOCK", contended)

    errors: list[BaseException] = []

    def _close_w1() -> None:
        try:
            w1.close()
        except BaseException as exc:  # pragma: no cover - surfaced below
            errors.append(exc)

    contended.hold()
    threads = [threading.Thread(target=_close_w1) for _ in range(2)]
    try:
        for t in threads:
            t.start()
        assert contended.all_waiting.wait(timeout=5.0)
    finally:
        contended.release_hold()

    for t in threads:
        t.join(timeout=5.0)
        assert not t.is_alive()

    assert not errors
    assert w1._opens == 0
    assert entry[1] == 1
    assert handle in ipc_mod._MAPPED_ALLOCATIONS
    assert closed_ptrs == []

    # Closing w2 releases the final reference and unmaps exactly once.
    w2.close()
    assert handle not in ipc_mod._MAPPED_ALLOCATIONS
    assert closed_ptrs == [base_ptr]


def test_vmm_close_concurrent_fd_closed_exactly_once_outside_lock(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Concurrent close() on a POSIX-fd wrapper closes the OS fd once outside lock."""
    wrapper = _make_vmm_wrapper(kind="posix_fd")
    wrapper._fd = 777

    contended = _ContendedLock(target_waiters=2)
    monkeypatch.setattr(ipc_mod, "_MAPPINGS_LOCK", contended)

    closed_fds: list[int] = []
    lock_states_during_close: list[bool] = []

    def _fake_os_close(fd: int) -> None:
        lock_states_during_close.append(contended.locked())
        closed_fds.append(fd)

    monkeypatch.setattr(os, "close", _fake_os_close)

    errors: list[BaseException] = []

    def _close_worker() -> None:
        try:
            wrapper.close()
        except BaseException as exc:  # pragma: no cover - surfaced below
            errors.append(exc)

    contended.hold()
    threads = [threading.Thread(target=_close_worker) for _ in range(2)]
    try:
        for t in threads:
            t.start()
        assert contended.all_waiting.wait(timeout=5.0)
    finally:
        contended.release_hold()

    for t in threads:
        t.join(timeout=5.0)
        assert not t.is_alive()

    assert not errors
    assert closed_fds == [777]
    assert lock_states_during_close == [False]
    assert wrapper.fd_payload() is None


def test_vmm_close_still_closes_fd_when_unmap_raises(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An already-claimed _fd is still closed if context binding raises."""
    wrapper = _make_vmm_wrapper(kind="posix_fd")
    wrapper._fd = 778
    wrapper._opens = 1
    ipc_mod._MAPPED_VMM_ALLOCATIONS[wrapper._export_id] = _VmmMapping(
        base_ptr=0x7F00_5000_0000,
        alloc_handle=99,
        refcount=1,
    )

    closed_fds: list[int] = []
    monkeypatch.setattr(os, "close", closed_fds.append)
    monkeypatch.setattr(torch.cuda, "device", lambda _dev: nullcontext())
    monkeypatch.setattr(
        VmmCudaIPCWrapper,
        "_get_device_index_from_uuid",
        staticmethod(lambda _uuid: 0),
    )

    def _fail_bind(_device_index: int) -> None:
        raise RuntimeError("bind failed")

    monkeypatch.setattr(wrapper, "_bind_context", _fail_bind)
    monkeypatch.setattr(wrapper, "_driver", lambda: _FakeVmmDriver())

    with pytest.raises(RuntimeError, match="bind failed"):
        wrapper.close()

    assert closed_fds == [778]
    assert wrapper.fd_payload() is None


def test_vmm_rocm_subclass_honors_driver_and_bind_context_overrides(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """VmmRocmIPCWrapper keeps its _bind_context no-op and _driver hooks."""
    driver = _FakeVmmDriver()
    # HIP binds context implicitly on device selection; simulate that in device().
    device_events: list[str] = []

    @contextmanager
    def _fake_hip_device(dev: int) -> Iterator[None]:
        device_events.append(f"hip_device_enter:{dev}")
        prev = driver.current_ctx()
        driver._tls.ctx = 1000 + dev
        try:
            yield
        finally:
            driver._tls.ctx = prev
            device_events.append(f"hip_device_exit:{dev}")

    monkeypatch.setattr(torch.cuda, "device", _fake_hip_device)
    monkeypatch.setitem(sys.modules, "cupy", _make_fake_cupy())
    monkeypatch.setattr(
        torch,
        "from_dlpack",
        lambda arr: torch.zeros(arr.size, dtype=torch.uint8),
    )
    monkeypatch.setattr(
        VmmRocmIPCWrapper,
        "_get_device_index_from_uuid",
        staticmethod(lambda _uuid: 1),
    )
    monkeypatch.setattr(VmmRocmIPCWrapper, "_driver", staticmethod(lambda: driver))

    wrapper = _make_vmm_wrapper(cls=VmmRocmIPCWrapper)
    tensor = wrapper.to_tensor()
    assert tuple(tensor.shape) == (4,)
    wrapper.close()

    assert device_events == [
        "hip_device_enter:1",
        "hip_device_exit:1",
        "hip_device_enter:1",
        "hip_device_exit:1",
    ]
    assert "cuCtxSetCurrent:1" not in driver.events
    assert not driver.live_mappings
    assert not driver.live_va
    assert not driver.live_handles
