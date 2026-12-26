# SPDX-License-Identifier: Apache-2.0
"""NPU host-memory pinning: try the CANN ``acl`` module first, then
``libascendcl`` via ctypes."""

# Standard
from typing import Protocol, cast
import ctypes
import ctypes.util
import glob
import os
import threading

# First Party
from lmcache.v1.common.logging import init_logger
from lmcache.v1.common.utils import round_down, round_up
from lmcache.v1.platform.base.pin_memory import PinMemoryBackend

logger = init_logger(__name__)

#: ``aclrtHostRegisterType``: ``ACL_HOST_REGISTER_MAPPED`` is the only defined
#: value.
_ACL_HOST_REGISTER_MAPPED = 0

#: AscendCL status codes for duplicate/already-unregistered host ranges.
_ACL_HOST_MEMORY_ALREADY_REGISTERED = 507910
_ACL_HOST_MEMORY_NOT_REGISTERED = 507911

_ACL_SUCCESS = 0

try:
    _PAGE_SIZE = os.sysconf("SC_PAGESIZE")
except (AttributeError, ValueError, OSError):
    _PAGE_SIZE = 4096


class _AclRuntime(Protocol):
    """``acl.rt`` surface required for host-memory registration.

    Satisfied by the CANN ``acl.rt`` module and by
    :class:`_LibascendclRuntime`. ``host_register`` returns
    ``(dev_ptr, ret_code)`` mirroring the C out-param; the device-mapped
    alias is unused -- torch ``copy_`` keeps addressing the original host
    pointer.
    """

    def host_register(self, ptr: int, size: int, flags: int) -> tuple[int, int]:
        """Register one host range; return ``(dev_ptr, ret_code)``."""
        ...

    def host_unregister(self, ptr: int) -> int:
        """Unregister one host range; return the AscendCL status code."""
        ...


class _LibascendclRuntime(_AclRuntime):
    """Adapter giving a ctypes-loaded ``libascendcl`` the ``acl.rt`` shape."""

    def __init__(self, lib: ctypes.CDLL) -> None:
        """Adapt an already symbol-bound library handle."""
        self._lib = lib

    def host_register(self, ptr: int, size: int, flags: int) -> tuple[int, int]:
        """Call ``aclrtHostRegister``; return ``(dev_ptr, ret_code)``."""
        dev_ptr = ctypes.c_void_p(0)
        ret = self._lib.aclrtHostRegister(
            ctypes.c_void_p(ptr),
            ctypes.c_uint64(size),
            ctypes.c_int32(flags),
            ctypes.byref(dev_ptr),
        )
        return dev_ptr.value or 0, ret

    def host_unregister(self, ptr: int) -> int:
        """Call ``aclrtHostUnregister``; return the AscendCL status code."""
        return self._lib.aclrtHostUnregister(ctypes.c_void_p(ptr))


def _load_acl_rt() -> _AclRuntime | None:
    """Return the CANN ``acl.rt`` runtime module for host registration.

    The vendor module shares the runtime instance ``torch_npu`` already
    loaded, so registrations issued through it are visible to
    ``copy_(..., non_blocking=True)``.

    Returns:
        ``acl.rt``, or ``None`` when the module or its register/unregister
        entry points are unavailable.
    """
    try:
        # Third Party
        import acl
    except ImportError as exc:
        logger.debug("NpuPinMemoryBackend: CANN acl module unavailable: %s", exc)
        return None

    rt = getattr(acl, "rt", None)
    if (
        rt is None
        or not callable(getattr(rt, "host_register", None))
        or not callable(getattr(rt, "host_unregister", None))
    ):
        logger.debug("NpuPinMemoryBackend: acl.rt host registration unavailable")
        return None
    return cast(_AclRuntime, rt)


def _candidate_lib_paths() -> list[str]:
    """Return ``libascendcl`` search candidates, most-specific first.

    Honors ``$ASCEND_HOME_PATH`` and the standard CANN install layout
    (``/usr/local/Ascend/cann*/<arch>-linux/lib64``). Filesystem probes
    only: :func:`ctypes.util.find_library` forks ``ldconfig``.
    """
    home = os.environ.get("ASCEND_HOME_PATH")
    if home:
        return [os.path.join(home, "lib64", "libascendcl.so")]
    return sorted(glob.glob("/usr/local/Ascend/cann*/*-linux/lib64/libascendcl.so"))


def _bind_libascendcl(paths: list[str]) -> ctypes.CDLL | None:
    """dlopen the first path whose register/unregister symbols bind.

    ``dlopen`` returns the instance already loaded by ``torch_npu`` when one
    exists, so the handle shares ``torch_npu``'s device context.

    Returns:
        The bound library, or ``None`` when every candidate fails.
    """
    for path in paths:
        try:
            lib = ctypes.CDLL(path)
            lib.aclrtHostRegister.restype = ctypes.c_int32
            lib.aclrtHostRegister.argtypes = [
                ctypes.c_void_p,
                ctypes.c_uint64,
                ctypes.c_int32,
                ctypes.POINTER(ctypes.c_void_p),
            ]
            lib.aclrtHostUnregister.restype = ctypes.c_int32
            lib.aclrtHostUnregister.argtypes = [ctypes.c_void_p]
            logger.info("NpuPinMemoryBackend: loaded libascendcl from %s", path)
            return lib
        except (OSError, AttributeError):
            continue
    return None


def _load_libascendcl() -> _LibascendclRuntime | None:
    """Load ``libascendcl`` via ctypes as an ``acl.rt``-shaped fallback.

    The :func:`ctypes.util.find_library` probe forks ``ldconfig`` and is
    only paid when the cheap candidates fail.

    Returns:
        The adapted runtime, or ``None`` when no usable library is found.
    """
    lib = _bind_libascendcl(_candidate_lib_paths())
    if lib is None:
        found = ctypes.util.find_library("ascendcl")
        if found:
            lib = _bind_libascendcl([found])
    if lib is None:
        logger.warning(
            "NpuPinMemoryBackend: libascendcl not available; NPU host "
            "pinning disabled, D2H/H2D will be synchronous"
        )
        return None
    return _LibascendclRuntime(lib)


def _torch_npu_available() -> bool:
    """Whether ``torch`` exposes a usable ``torch.npu``.

    Returns:
        True when ``torch.npu`` is present and reports at least one usable
        device, False otherwise.
    """
    try:
        # Third Party
        import torch

        npu = getattr(torch, "npu", None)
        if npu is not None and npu.is_available():
            return True
        logger.info(
            "NpuPinMemoryBackend: NPU unavailable; host pinning disabled "
            "(copies will be synchronous)"
        )
        return False
    except Exception as exc:
        logger.warning(
            "NpuPinMemoryBackend: cannot probe NPU availability for "
            "pinning: %r; copies will be synchronous",
            exc,
        )
        return False


class NpuPinMemoryBackend(PinMemoryBackend):
    """Pin host memory for NPU DMA via AscendCL host registration.

    Each range is registered with ``aclrtHostRegister(MAPPED)`` on every
    visible device context, and unregistered on the same contexts. This
    makes a shared host arena usable by all visible NPUs without relying on
    a single context's registration being global.

    AscendCL requires a page-aligned ``ptr`` and a page-multiple ``size``,
    so registrations are widened to whole pages and keyed by the caller's
    original pointer (:meth:`unpin_memory` reverses them with that key).
    ``_rt`` is the single availability flag -- ``None`` when the NPU is
    unavailable, no binding loaded, or a context failure latched the
    backend off. ACL contexts are thread-local; ``_tls`` tracks which
    threads already have one.
    """

    def __init__(self) -> None:
        """Discover a runtime binding without raising on Ascend-less hosts.

        The NPU is probed first because no ACL context can be established
        without ``torch.npu``; library discovery (the ``acl`` module, then
        ``libascendcl`` via ctypes) is skipped when it is absent. Probing
        here keeps :attr:`is_pin_supported` accurate before the first pin.
        """
        self._registrations: dict[int, tuple[int, list[int]]] = {}
        self._tls = threading.local()
        if _torch_npu_available():
            self._rt: _AclRuntime | None = _load_acl_rt() or _load_libascendcl()
        else:
            self._rt = None

    def _ensure_context(self) -> bool:
        """Ensure an ACL device context is current on the calling thread.

        ``aclrtHostRegister`` fails with ``107002`` when the thread has no
        current context, and torch_npu only creates one on first device
        use -- so a thread that only manages host memory establishes one
        here on its first pin.

        Returns:
            True when a context is current. False latches the backend off
            by clearing ``_rt``.
        """
        if getattr(self._tls, "ensured", False):
            return True
        try:
            # Third Party
            import torch

            npu = getattr(torch, "npu", None)
            if npu is None:
                # Defensive: torch.npu vanished after __init__ (e.g. tests
                # monkeypatching it away); treat as unavailable.
                self._rt = None
                logger.warning(
                    "NpuPinMemoryBackend: torch.npu disappeared after "
                    "construction; host pinning disabled"
                )
                return False
            try:
                # Re-bind the current device instead of a hardcoded index so
                # worker ranks already bound to device N are not shifted.
                npu.set_device(npu.current_device())
            except Exception:
                # current_device() can raise before torch_npu initializes;
                # device 0 is the fallback.
                npu.set_device(0)
        except Exception as exc:
            # set_device can raise on a broken CANN setup.
            self._rt = None
            logger.warning(
                "NpuPinMemoryBackend: cannot establish NPU context for "
                "pinning: %r; copies will be synchronous",
                exc,
            )
            return False
        self._tls.ensured = True
        return True

    def _pin_all_devices(self, ptr: int, base: int, reg_size: int) -> bool:
        """Register ``base`` for every visible NPU context with MAPPED."""
        rt = self._rt
        if rt is None:
            return False
        # Third Party
        import torch

        npu = getattr(torch, "npu", None)
        if npu is None:
            return False
        try:
            device_count = int(npu.device_count())
            previous_device = int(npu.current_device())
        except Exception as exc:
            logger.warning(
                "NpuPinMemoryBackend: cannot enumerate NPU devices for "
                "host pinning: %r",
                exc,
            )
            return False
        if device_count <= 0:
            return False

        registered_devices: list[int] = []
        try:
            for device in range(device_count):
                npu.set_device(device)
                _, ret = rt.host_register(base, reg_size, _ACL_HOST_REGISTER_MAPPED)
                ret = int(ret)
                if ret == _ACL_SUCCESS:
                    registered_devices.append(device)
                elif ret == _ACL_HOST_MEMORY_ALREADY_REGISTERED:
                    continue
                else:
                    logger.warning(
                        "aclrtHostRegister failed: ptr=%#x base=%#x size=%d "
                        "device=%d ret=%d; rolling back",
                        ptr,
                        base,
                        reg_size,
                        device,
                        ret,
                    )
                    self._rollback_registrations(rt, npu, base, registered_devices)
                    return False
            if not registered_devices:
                logger.warning(
                    "aclrtHostRegister registered no device context for "
                    "ptr=%#x base=%#x size=%d",
                    ptr,
                    base,
                    reg_size,
                )
                return False
            self._registrations[ptr] = (base, registered_devices)
            return True
        except Exception as exc:
            logger.warning(
                "aclrtHostRegister failed for ptr=%#x size=%d: %s",
                ptr,
                reg_size,
                exc,
            )
            self._rollback_registrations(rt, npu, base, registered_devices)
            return False
        finally:
            try:
                npu.set_device(previous_device)
            except Exception as exc:
                logger.warning(
                    "NpuPinMemoryBackend: failed to restore NPU device %d "
                    "after host pinning: %r",
                    previous_device,
                    exc,
                )

    def _rollback_registrations(
        self,
        rt: _AclRuntime,
        npu: object,
        base: int,
        devices: list[int],
    ) -> None:
        """Best-effort unregistration of partially completed host pins."""
        for device in reversed(devices):
            try:
                npu.set_device(device)  # type: ignore[attr-defined]
                ret = int(rt.host_unregister(base))
                if ret not in (
                    _ACL_SUCCESS,
                    _ACL_HOST_MEMORY_NOT_REGISTERED,
                ):
                    logger.warning(
                        "NpuPinMemoryBackend: rollback aclrtHostUnregister "
                        "failed for base=%#x device=%d ret=%d",
                        base,
                        device,
                        ret,
                    )
            except Exception as exc:
                logger.warning(
                    "NpuPinMemoryBackend: rollback unregister failed for "
                    "base=%#x device=%d: %r",
                    base,
                    device,
                    exc,
                )

    def pin_memory(self, ptr: int, size: int, flags: int = 0) -> bool:
        """Page-lock ``[ptr, ptr + size)`` for async NPU DMA.

        The range is registered with ``aclrtHostRegister(MAPPED)`` on every
        visible device context so each card can use the shared host arena.

        Args:
            ptr: Raw host pointer to the memory region.
            size: Region size in bytes.
            flags: Unused for the NPU backend.

        Returns:
            True if registration succeeded, False otherwise (callers degrade
            to synchronous copies).
        """
        rt = self._rt
        if rt is None or ptr == 0 or size <= 0:
            return False
        if not self._ensure_context():
            return False

        base = round_down(ptr, _PAGE_SIZE)
        reg_size = round_up(size + (ptr - base), _PAGE_SIZE)
        return self._pin_all_devices(ptr, base, reg_size)

    def _unpin_all_devices(self, ptr: int, base: int, devices: list[int]) -> bool:
        """Unregister host registrations on their owning device contexts."""
        rt = self._rt
        if rt is None:
            return False
        # Third Party
        import torch

        npu = getattr(torch, "npu", None)
        if npu is None:
            return False
        try:
            previous_device = int(npu.current_device())
        except Exception as exc:
            logger.warning(
                "NpuPinMemoryBackend: cannot get current NPU device for unpinning: %r",
                exc,
            )
            return False

        remaining = list(devices)
        failed = False
        try:
            for device in list(devices):
                try:
                    npu.set_device(device)
                    ret = int(rt.host_unregister(base))
                except Exception as exc:
                    logger.warning(
                        "aclrtHostUnregister failed for ptr=%#x base=%#x device=%d: %s",
                        ptr,
                        base,
                        device,
                        exc,
                    )
                    failed = True
                    continue
                if ret in (_ACL_SUCCESS, _ACL_HOST_MEMORY_NOT_REGISTERED):
                    if device in remaining:
                        remaining.remove(device)
                else:
                    logger.warning(
                        "aclrtHostUnregister failed: ptr=%#x base=%#x device=%d ret=%d",
                        ptr,
                        base,
                        device,
                        ret,
                    )
                    failed = True
        finally:
            try:
                npu.set_device(previous_device)
            except Exception as exc:
                logger.warning(
                    "NpuPinMemoryBackend: failed to restore NPU device %d "
                    "after unpinning: %r",
                    previous_device,
                    exc,
                )
                failed = True
        if remaining:
            self._registrations[ptr] = (base, remaining)
        else:
            self._registrations.pop(ptr, None)
        return not failed

    def unpin_memory(self, ptr: int) -> bool:
        """Unregister a previously pinned region.

        The bookkeeping entry is only dropped on success, so a failed
        unregistration can be retried with the same pointer.

        Args:
            ptr: The original pointer passed to :meth:`pin_memory`.

        Returns:
            True if unregistration succeeded or nothing was registered for
            ``ptr``; False when the backend is unavailable or AscendCL
            reports an error.
        """
        rt = self._rt
        if rt is None:
            return False
        record = self._registrations.get(ptr)
        if record is None:
            return True
        return self._unpin_all_devices(ptr, record[0], record[1])

    def supports_lazy_l1(self) -> bool:
        """Return whether lazy host registration is available on this NPU."""
        return self.is_pin_supported

    @property
    def is_pin_supported(self) -> bool:
        """Whether AscendCL host registration is usable.

        Returns:
            True while a runtime binding is loaded; construction-time
            unavailability or a context-failure latch clears it.
        """
        return self._rt is not None
