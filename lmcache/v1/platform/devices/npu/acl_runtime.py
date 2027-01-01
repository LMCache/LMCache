# SPDX-License-Identifier: Apache-2.0
"""Access ACL Host memory operations and borrow thread contexts for HIXL."""

# Standard
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from types import ModuleType
from typing import Protocol, TypeVar, cast
import ctypes
import ctypes.util
import glob
import os

# First Party
from lmcache.v1.common.logging import init_logger

logger = init_logger(__name__)


# acl.rt.get_context reports this when the calling thread has no context.
_ACL_ERROR_RT_CONTEXT_NULL = 107002


def check_acl_status(code: int, operation: str) -> None:
    """Check an ACL operation's return code.

    Args:
        code: ACL status code; zero indicates success.
        operation: Operation name to include in the error message.

    Returns:
        None when the status indicates success.

    Raises:
        RuntimeError: The status is nonzero; includes the operation and code.
    """
    status = int(code)
    if status != 0:
        raise RuntimeError(f"{operation} failed | ACL Error Code: {status}")


def _load_acl_rt() -> ModuleType:
    """Require the official Python binding for HIXL context operations."""
    try:
        # Third Party
        from acl import rt
    except (ImportError, OSError) as exc:
        raise RuntimeError(
            "HIXL requires the official CANN acl Python package"
        ) from exc
    return rt


def _get_current_context(runtime: ModuleType) -> int | None:
    """Return a borrowed handle, treating only context-null as an empty thread."""
    context, code = runtime.get_context()
    if code == _ACL_ERROR_RT_CONTEXT_NULL:
        return None
    check_acl_status(code, "acl.rt.get_context")
    return context or None


def prepare_acl_context(device_id: int) -> int:
    """Select a logical NPU device and return its nonempty ACL context.

    The initialization thread keeps the selected device. The caller must keep
    the borrowed context and runtime alive through HIXL cleanup.

    Args:
        device_id: Logical NPU device within this process's visible devices.

    Returns:
        A borrowed, nonempty ACL context handle.

    Raises:
        RuntimeError: Device selection fails, the device differs, or no context
            is available.
    """
    # Third Party
    import torch

    runtime = _load_acl_rt()
    # torch_npu adds this namespace at runtime.
    torch.npu.set_device(device_id)  # type: ignore[attr-defined]
    actual_device, code = runtime.get_device()
    check_acl_status(code, "acl.rt.get_device")
    if actual_device != device_id:
        raise RuntimeError(
            f"ACL device mismatch: requested {device_id}, current {actual_device}"
        )
    context = _get_current_context(runtime)
    if not context:
        raise RuntimeError(f"No current ACL context for device {device_id}")
    return context


@contextmanager
def use_acl_context(target_context: int) -> Iterator[None]:
    """Set the calling thread's context for one HIXL call, then restore it.

    Restore a nonempty previous context even if it equals the target: HIXL may
    change it during the call. If none existed, leave the target installed.
    Entry failures propagate; restoration failures are logged without replacing
    the call's result or exception. The caller manages Engine lifetime and locks.

    Args:
        target_context: Nonempty borrowed ACL context to install on this thread.

    Yields:
        None while the target context is installed.

    Raises:
        RuntimeError: Reading or setting the context on entry fails.
        Exception: An exception from the call body is propagated unchanged.
    """
    runtime = _load_acl_rt()
    previous = _get_current_context(runtime)
    check_acl_status(runtime.set_context(target_context), "acl.rt.set_context")
    try:
        yield
    finally:
        if previous:
            try:
                check_acl_status(runtime.set_context(previous), "acl.rt.set_context")
            except RuntimeError:
                logger.warning("Failed to restore previous ACL context", exc_info=True)


class HostRegistration(Protocol):
    """ACL operations for mapping a caller-owned Host range."""

    def host_register(self, ptr: int, size: int, flags: int) -> tuple[int, int]: ...
    def host_unregister(self, ptr: int) -> int: ...


class HostAllocation(Protocol):
    """ACL operations for allocating and releasing owned Host bytes."""

    def malloc_host(self, size: int) -> tuple[int, int]: ...
    def free_host(self, ptr: int) -> int: ...


class _HostRegistration(HostRegistration):
    def __init__(self, lib: ctypes.CDLL) -> None:
        self._lib = lib
        lib.aclrtHostRegister.restype = ctypes.c_int32
        lib.aclrtHostRegister.argtypes = [
            ctypes.c_void_p,
            ctypes.c_uint64,
            ctypes.c_int32,
            ctypes.POINTER(ctypes.c_void_p),
        ]
        lib.aclrtHostUnregister.restype = ctypes.c_int32
        lib.aclrtHostUnregister.argtypes = [ctypes.c_void_p]

    def host_register(self, ptr: int, size: int, flags: int) -> tuple[int, int]:
        dev_ptr = ctypes.c_void_p()
        ret = self._lib.aclrtHostRegister(
            ctypes.c_void_p(ptr),
            ctypes.c_uint64(size),
            ctypes.c_int32(flags),
            ctypes.byref(dev_ptr),
        )
        return dev_ptr.value or 0, ret

    def host_unregister(self, ptr: int) -> int:
        return self._lib.aclrtHostUnregister(ctypes.c_void_p(ptr))


class _HostAllocation(HostAllocation):
    def __init__(self, lib: ctypes.CDLL) -> None:
        self._lib = lib
        lib.aclrtMallocHost.restype = ctypes.c_int32
        lib.aclrtMallocHost.argtypes = [
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.c_size_t,
        ]
        lib.aclrtFreeHost.restype = ctypes.c_int32
        lib.aclrtFreeHost.argtypes = [ctypes.c_void_p]

    def malloc_host(self, size: int) -> tuple[int, int]:
        ptr = ctypes.c_void_p()
        ret = self._lib.aclrtMallocHost(ctypes.byref(ptr), ctypes.c_size_t(size))
        return ptr.value or 0, ret

    def free_host(self, ptr: int) -> int:
        return self._lib.aclrtFreeHost(ctypes.c_void_p(ptr))


def _libascendcl_paths() -> Iterator[str]:
    """Try CANN install paths before find_library, which may fork ldconfig."""
    home = os.environ.get("ASCEND_HOME_PATH")
    if home:
        yield os.path.join(home, "lib64", "libascendcl.so")
    else:
        yield from sorted(
            glob.glob("/usr/local/Ascend/cann*/*-linux/lib64/libascendcl.so")
        )
    found = ctypes.util.find_library("ascendcl")
    if found:
        yield found


_T = TypeVar("_T")


def _load_host_ops(
    names: tuple[str, str], adapter: Callable[[ctypes.CDLL], _T]
) -> _T | None:
    """Select a complete pair of operations before either one is called."""
    try:
        # Third Party
        from acl import rt
    except (ImportError, OSError) as exc:
        logger.debug("CANN acl.rt unavailable: %s", exc)
    else:
        if all(callable(getattr(rt, name, None)) for name in names):
            return cast(_T, rt)

    for path in _libascendcl_paths():
        try:
            ops = adapter(ctypes.CDLL(path))
        except (OSError, AttributeError):
            continue
        logger.info("Using %s for ACL %s/%s", path, *names)
        return ops
    return None


def load_host_registration() -> HostRegistration | None:
    """Load paired Host registration operations without requiring availability.

    Returns:
        Registration and unregistration operations from the official ACL Python
        binding or a ctypes adapter, or None if neither is available. The caller
        decides whether to fall back when registration is unavailable.
    """
    return _load_host_ops(("host_register", "host_unregister"), _HostRegistration)


def load_host_allocation() -> HostAllocation:
    """Load a matching Host allocator and deallocator from one ACL binding.

    Returns:
        Paired allocation and free operations from the official ACL Python
        binding or a ctypes adapter. Use this pair for both allocation and
        release of each owned Host buffer.

    Raises:
        RuntimeError: Neither binding provides both allocation and free.
    """
    ops = _load_host_ops(("malloc_host", "free_host"), _HostAllocation)
    if ops is None:
        raise RuntimeError(
            "NPU Host allocation requires acl.rt.malloc_host/free_host "
            "or aclrtMallocHost/aclrtFreeHost in libascendcl"
        )
    return ops
