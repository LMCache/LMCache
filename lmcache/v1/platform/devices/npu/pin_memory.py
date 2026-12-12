# SPDX-License-Identifier: Apache-2.0
"""NPU host-memory pinning: try the CANN ``acl`` module first, then
``libascendcl`` via ctypes."""

# Standard
import os
import threading

# First Party
from lmcache.v1.common.logging import init_logger
from lmcache.v1.common.utils import round_down, round_up
from lmcache.v1.platform.base.pin_memory import PinMemoryBackend
from lmcache.v1.platform.devices.npu.acl_runtime import load_host_registration

logger = init_logger(__name__)

#: ``aclrtHostRegisterType``: ``ACL_HOST_REGISTER_MAPPED`` is the only defined
#: value.
_ACL_HOST_REGISTER_MAPPED = 0

_ACL_SUCCESS = 0

try:
    _PAGE_SIZE = os.sysconf("SC_PAGESIZE")
except (AttributeError, ValueError, OSError):
    _PAGE_SIZE = 4096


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
    """Pin host memory for NPU DMA via AscendCL ``aclrtHostRegister``.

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
        self._registered_bases: dict[int, int] = {}
        self._tls = threading.local()
        if _torch_npu_available():
            self._rt = load_host_registration()
            if self._rt is None:
                logger.warning(
                    "ACL host registration unavailable; NPU copies will be synchronous"
                )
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

    def pin_memory(self, ptr: int, size: int, flags: int = 0) -> bool:
        """Page-lock ``[ptr, ptr + size)`` for async NPU DMA.

        Args:
            ptr: Raw host pointer to the memory region.
            size: Region size in bytes.
            flags: Unused; AscendCL's only register type is
                ``ACL_HOST_REGISTER_MAPPED``.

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
        try:
            _, ret = rt.host_register(base, reg_size, _ACL_HOST_REGISTER_MAPPED)
        except Exception as exc:
            logger.warning(
                "aclrtHostRegister failed for ptr=%#x size=%d: %s", ptr, size, exc
            )
            return False
        if ret != _ACL_SUCCESS:
            logger.warning(
                "aclrtHostRegister failed: ptr=%#x base=%#x size=%d ret=%d; "
                "D2H/H2D will be synchronous",
                ptr,
                base,
                reg_size,
                ret,
            )
            return False
        self._registered_bases[ptr] = base
        return True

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
        base = self._registered_bases.get(ptr)
        if base is None:
            return True
        try:
            ret = rt.host_unregister(base)
        except Exception as exc:
            logger.warning("aclrtHostUnregister failed for ptr=%#x: %s", ptr, exc)
            return False
        if ret != _ACL_SUCCESS:
            logger.warning(
                "aclrtHostUnregister failed: ptr=%#x base=%#x ret=%d", ptr, base, ret
            )
            return False
        del self._registered_bases[ptr]
        return True

    @property
    def is_pin_supported(self) -> bool:
        """Whether AscendCL host registration is usable.

        Returns:
            True while a runtime binding is loaded; construction-time
            unavailability or a context-failure latch clears it.
        """
        return self._rt is not None
