# SPDX-License-Identifier: Apache-2.0
"""Ascend NPU platform primitives.

Registers :class:`NpuDeviceSpec` with the device-detection registry so
LMCache resolves ``torch.npu`` as an accelerator instead of falling back
to the CPU stub.  ``torch.npu`` is contributed by the ``torch_npu``
package, so it is visible on a bare ``import torch``.

Scope: the MP native core is built with LMCache as ``lmcache.npu_ops``.  The
out-of-tree ``lmcache_ascend`` plugin remains an optional activation hook for
hardware-specific patches; this package wires device detection, backend
selection, and the in-tree ops binding.
"""

# Future
from __future__ import annotations

# Standard
from typing import TYPE_CHECKING, Any

# First Party
from lmcache.v1.platform.base.device_spec import DeviceSpec
from lmcache.v1.platform.base.pin_memory import PinMemoryBackend
from lmcache.v1.platform.devices.npu.pin_memory import NpuPinMemoryBackend

if TYPE_CHECKING:
    # First Party
    from lmcache.v1.platform.base.cache_context import BaseCacheContext
    from lmcache.v1.platform.base.device_ops import DeviceOps
    from lmcache.v1.platform.base.event_ipc import EventIPCBackend
    from lmcache.v1.platform.devices.npu.ipc_wrapper import NpuIPCWrapper

# ---------------------------------------------------------------------------
# Device detection registry entry
# ---------------------------------------------------------------------------


class NpuDeviceSpec(DeviceSpec):
    """Ascend NPU device specification for the detection registry."""

    _event_backend_cache: "EventIPCBackend | None" = None

    @property
    def device_type(self) -> str:
        return "npu"

    @property
    def torch_module_name(self) -> str:
        return "npu"

    @property
    def ops_cls(self) -> type[DeviceOps]:
        # First Party
        from lmcache.v1.platform.devices.npu.device_ops import NpuDeviceOps

        return NpuDeviceOps

    @property
    def pin_memory_backend(self) -> type[PinMemoryBackend] | None:
        return NpuPinMemoryBackend

    def supports_lazy_l1(self) -> bool:
        """Check whether lazy host registration is available on NPUs."""
        backend = self._get_pin_backend()
        assert isinstance(backend, NpuPinMemoryBackend)
        return backend.supports_lazy_l1()

    @property
    def ipc_wrapper_cls(self) -> "type[NpuIPCWrapper]":
        """Plane-aggregating KV-cache IPC wrapper for Ascend."""
        # First Party
        from lmcache.v1.platform.devices.npu.ipc_wrapper import NpuIPCWrapper

        return NpuIPCWrapper

    @property
    def event_ipc_backend(self) -> "EventIPCBackend":
        """Return the cached torch_npu event IPC backend."""
        backend = self._event_backend_cache
        if backend is None:
            # First Party
            from lmcache.v1.platform.devices.npu.event_ipc import NpuEventIPCBackend

            backend = NpuEventIPCBackend()
            self._event_backend_cache = backend
        return backend

    def is_lmcache_driven_available(self) -> bool:
        """Ascend NPU has the full IPC stack for LMCache-driven transfer."""
        return True

    def get_stream_handle(self, stream: object) -> int:
        """Return Ascend's native handle for ``stream``."""
        handle = getattr(stream, "npu_stream", None)
        if not isinstance(handle, int) or handle == 0:
            raise RuntimeError(
                "NPU stream does not expose a non-zero integer npu_stream."
            )
        return handle

    def create_cache_context(self, *args: Any, **kwargs: Any) -> "BaseCacheContext":
        """Create the NPU cache context for LMCache-driven transfer."""
        # First Party
        from lmcache.v1.platform.devices.npu.cache_context import NpuCacheContext

        return NpuCacheContext(*args, **kwargs)

    def is_available(self) -> bool:
        """Check NPU availability without importing ``lmcache.__init__``.

        ``torch.npu`` is absent on non-Ascend hosts, and availability probing
        can raise when the CANN runtime is misconfigured, so the exception is
        swallowed and reported as "unavailable".

        Returns:
            bool: ``True`` when ``torch.npu`` is present and reports at
            least one usable device, ``False`` otherwise.
        """
        try:
            # Third Party
            import torch

            return hasattr(torch, "npu") and torch.npu.is_available()
        except Exception:
            return False
