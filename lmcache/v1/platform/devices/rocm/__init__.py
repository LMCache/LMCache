# SPDX-License-Identifier: Apache-2.0
"""ROCm platform primitives built on PyTorch's CUDA-compatible surface."""

# Future
from __future__ import annotations

# Standard
from typing import TYPE_CHECKING

# First Party
from lmcache.v1.common.logging import init_logger
from lmcache.v1.platform.base.pin_memory import PinMemoryBackend
from lmcache.v1.platform.devices.cuda import CudaDeviceSpec
from lmcache.v1.platform.ipc_policy import get_ipc_policy

if TYPE_CHECKING:
    # First Party
    from lmcache.v1.platform.base.event_ipc import EventIPCBackend
    from lmcache.v1.platform.base.ipc_wrapper import DeviceIPCWrapper

logger = init_logger(__name__)


class RocmDeviceSpec(CudaDeviceSpec):
    """ROCm device specification for the detection registry."""

    @property
    def backend_name(self) -> str:
        """Return the LMCache-specific ROCm backend selector."""
        return "rocm"

    @property
    def event_ipc_backend(self) -> EventIPCBackend:
        """Return the ROCm event IPC backend.

        With isolated IPC off this is :class:`ReusingEventIPCBackend`, which
        reuses interprocess events (see
        ``lmcache.v1.platform.devices.rocm.event_reuse``). With
        ``LMCACHE_ROCM_HOST_EVENT_WAIT`` set it is
        :class:`RocmHostWaitEventIPCBackend`, which reuses events too and whose
        ``wait_event`` waits on the host (see
        ``lmcache.v1.platform.devices.rocm.event_ipc``). With isolated IPC on,
        the CUDA selection applies unchanged and the variable is ignored with
        a warning. The backend is chosen on the first read and cached.
        """
        backend = self._event_backend_cache
        if backend is not None:
            return backend

        # Imported on access, as for the other capabilities of a spec (see
        # ``DeviceSpec.ops_cls``): resolving a spec must not pull backends
        # into the platform package's import graph.
        # First Party
        from lmcache.v1.platform.devices.rocm.event_ipc import (
            ENV_ROCM_HOST_EVENT_WAIT,
            RocmHostWaitEventIPCBackend,
            is_rocm_host_event_wait_enabled,
        )
        from lmcache.v1.platform.devices.rocm.event_reuse import ReusingEventIPCBackend

        host_wait = is_rocm_host_event_wait_enabled()
        if get_ipc_policy().isolated_ipc:
            if host_wait:
                logger.warning(
                    "%s is ignored with isolated IPC: the timeline-semaphore "
                    "event backend has no host event wait",
                    ENV_ROCM_HOST_EVENT_WAIT,
                )
            return super().event_ipc_backend

        # Third Party
        import torch

        if not host_wait:
            backend = ReusingEventIPCBackend(
                event_module=torch.cuda, device_type=self.device_type
            )
            self._event_backend_cache = backend
            return backend

        backend = RocmHostWaitEventIPCBackend(
            event_module=torch.cuda, device_type=self.device_type
        )
        self._event_backend_cache = backend
        logger.info(
            "ROCm host event wait enabled (%s): event waits block the calling "
            "thread instead of the stream",
            ENV_ROCM_HOST_EVENT_WAIT,
        )
        return backend

    @property
    def ipc_wrapper_cls(self) -> type[DeviceIPCWrapper] | None:
        """Return the KV-cache IPC wrapper class; the VMM one is ROCm-specific."""
        if get_ipc_policy().use_vmm_api:
            # First Party
            from lmcache.v1.platform.devices.rocm.ipc_wrapper import (
                VmmRocmIPCWrapper,
            )

            return VmmRocmIPCWrapper
        return super().ipc_wrapper_cls

    @property
    def ipc_wrapper_types(self) -> tuple[type[DeviceIPCWrapper], ...]:
        """Return the CUDA wrappers plus the HIP VMM one."""
        # First Party
        from lmcache.v1.platform.devices.rocm.ipc_wrapper import VmmRocmIPCWrapper

        return (*super().ipc_wrapper_types, VmmRocmIPCWrapper)

    @property
    def pin_memory_backend(self) -> type[PinMemoryBackend] | None:
        """Return the ROCm host-memory pinning backend."""
        # First Party
        from lmcache.v1.platform.devices.rocm.pin_memory import (
            RocmPinMemoryBackend,
        )

        return RocmPinMemoryBackend

    def is_available(self) -> bool:
        """Check ROCm availability through PyTorch's ``torch.cuda`` API."""
        try:
            # Third Party
            import torch

            return (
                torch.cuda.is_available()
                and getattr(getattr(torch, "version", None), "hip", None) is not None
            )
        except Exception:
            return False
