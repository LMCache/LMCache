# SPDX-License-Identifier: Apache-2.0
"""CPU-specific platform primitives.

Defines :class:`CpuDeviceSpec` for the device registry.  The spec's
:attr:`~CpuDeviceSpec.ipc_wrapper_cls` binds
:class:`~lmcache.v1.platform.devices.cpu.shm.CpuShmTensorWrapper` to the
``"cpu"`` device, so the multiprocess adapter can dispatch by
``tensor.device.type`` without any if/elif chain.

:class:`CpuDeviceSpec` also participates in the ``DeviceSpec`` registry so
callers can resolve the CPU cache-context implementation via
:func:`lmcache.v1.platform.get_device_spec`. It intentionally reports
``is_available() == False`` so that ``_detect_device`` never picks it
up during auto-detection -- CPU is exclusively reached through the
``StubCPUDevice`` fallback path.
"""

# Future
from __future__ import annotations

# Standard
from typing import TYPE_CHECKING, Any

# First Party
from lmcache.v1.platform.base.device_spec import DeviceSpec
from lmcache.v1.platform.transfer_mode import MPTransferMode

if TYPE_CHECKING:
    # First Party
    from lmcache.v1.platform.base.cache_context import BaseCacheContext
    from lmcache.v1.platform.base.device_ops import DeviceOps
    from lmcache.v1.platform.base.event_ipc import EventIPCBackend
    from lmcache.v1.platform.base.ipc_wrapper import DeviceIPCWrapper


class CpuDeviceSpec(DeviceSpec):
    """CPU device specification for the detection registry.

    Keeps ``device_type="cpu"`` aligned with the accelerator-specific
    resolution path by exposing an :attr:`ipc_wrapper_cls` binding, so
    callers dispatching on ``tensor.device.type`` never fall through
    to the bare :class:`DeviceSpec` fallback when the CPU backend is
    installed.

    Also used for ``get_device_spec("cpu")`` lookups (e.g. by
    :func:`lmcache.v1.platform.cache_context.create_cache_context`).
    """

    _event_backend_cache: "EventIPCBackend | None" = None

    @property
    def device_type(self) -> str:
        return "cpu"

    @property
    def torch_module_name(self) -> str:
        return "cpu"

    def has_unified_memory(self, device: object) -> bool:
        """Return True: the device memory is the host memory."""
        return True

    @property
    def event_ipc_backend(self) -> "EventIPCBackend":
        """Return the stub-backed CPU event IPC backend."""
        backend = self._event_backend_cache
        if backend is None:
            # First Party
            from lmcache.v1.platform.base.event_ipc import DefaultEventIPCBackend
            from lmcache.v1.platform.devices.cpu.stub_cpu_device import StubCPUDevice

            backend = DefaultEventIPCBackend(
                event_module=StubCPUDevice("cpu"),
                device_type=self.device_type,
            )
            self._event_backend_cache = backend
        return backend

    @property
    def ipc_wrapper_cls(self) -> type[DeviceIPCWrapper] | None:
        # First Party
        from lmcache.v1.platform.devices.cpu.shm import CpuShmTensorWrapper

        return CpuShmTensorWrapper

    def is_lmcache_driven_available(self) -> bool:
        """The CPU SHM wrapper serves the lmcache-driven path (opt-in)."""
        return True

    def default_mp_transfer_mode(self) -> MPTransferMode:
        """CPU workers default to the portable engine-driven data path.

        The SHM-based lmcache-driven path is available (see
        :meth:`is_lmcache_driven_available`) but stays opt-in: ``auto``
        keeps CPU on engine-driven transfer unless the caller forces
        ``lmcache_driven`` explicitly.
        """
        return MPTransferMode.ENGINE_DRIVEN

    def create_cache_context(self, *args: Any, **kwargs: Any) -> "BaseCacheContext":
        # First Party
        from lmcache.v1.platform.devices.cpu.cache_context import CPUCacheContext

        return CPUCacheContext(*args, **kwargs)

    @property
    def ops_cls(self) -> type[DeviceOps]:
        # First Party
        from lmcache.v1.platform.devices.cpu.device_ops import CpuDeviceOps

        return CpuDeviceOps
