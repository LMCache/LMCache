# SPDX-License-Identifier: Apache-2.0
"""Base class for platform device specification.

Each built-in accelerator sub-package under ``platform/devices`` provides a
concrete :class:`DeviceSpec` subclass that describes how to detect the device
and which ops backend to load. External
packages can expose the same class through the ``lmcache.device_plugins``
Python entry-point group.

The :mod:`~lmcache.v1.platform` module discovers these subclasses automatically
from :mod:`lmcache.v1.platform.devices` at import time via
``pkgutil.iter_modules``: it imports each backend sub-package, inspects its
module namespace for
:class:`DeviceSpec` subclasses, instantiates them, and uses the
resulting objects for device detection and backend selection.

No manual registration call is required. Built-in implementations are found
from their sub-package; external implementations are found from installed
package metadata.

:class:`DeviceSpec` itself is instantiable and doubles as the fallback
implementation used when no accelerator sub-package matches the
detected device: all capabilities default to a safe "no-op / False"
behaviour, and ``device_type`` / ``torch_module_name`` default to an
empty string that concrete backends override.
"""

# Future
from __future__ import annotations

# Standard
from typing import TYPE_CHECKING, Any

# First Party
from lmcache.v1.platform.base.pin_memory import PinMemoryBackend
from lmcache.v1.platform.transfer_mode import MPTransferMode

if TYPE_CHECKING:
    # Third Party
    import torch

    # First Party
    from lmcache.v1.platform.base.cache_context import BaseCacheContext
    from lmcache.v1.platform.base.device_ops import DeviceOps
    from lmcache.v1.platform.base.event_ipc import EventIPCBackend
    from lmcache.v1.platform.base.ipc_wrapper import DeviceIPCWrapper


class DeviceSpec:
    """Description of a hardware accelerator backend.

    Subclasses override the properties / methods below to describe a
    concrete accelerator. Built-in subclasses are auto-discovered from the
    ``platform.devices`` package, while external subclasses are registered as Python
    entry points.

    Instantiating :class:`DeviceSpec` directly yields the fallback
    implementation with "no-op / all False" semantics -- this is the
    behaviour used when no registered backend matches the device.
    """

    # Cached pin-memory backend instance (lazy-initialized).
    _pin_backend_cache: PinMemoryBackend | None = None
    # Cached DeviceOps singleton instance (lazy-initialized).
    _ops_cache: DeviceOps | None = None

    @property
    def device_type(self) -> str:
        """The ``torch.device.type`` string this spec handles.

        Concrete backends override this; the base returns an empty
        string so a bare ``DeviceSpec()`` instance is never mistaken
        for a real device.
        """
        return ""

    @property
    def backend_name(self) -> str:
        """Unique LMCache backend identifier for explicit backend selection.

        ``device_type`` is tied to torch device naming, so multiple specs may
        legitimately share it (for example, two different implementations of
        one torch device type). ``backend_name`` is the LMCache-specific
        disambiguator for those cases and must therefore be unique across all
        registered specs.

        The base implementation reuses :attr:`device_type`, which keeps today's
        built-in backends unchanged. Specialised backends that share a
        ``device_type`` with another implementation should override this with a
        distinct lowercase name.
        """
        return self.device_type

    @property
    def torch_module_name(self) -> str:
        """Attribute name on the ``torch`` package for the device module.

        A name ``"<name>"`` corresponds to ``torch.<name>``. The base
        returns an empty string; concrete backends override it.
        """
        return ""

    @property
    def ops_cls(self) -> type[DeviceOps]:
        """DeviceOps subclass providing this platform's operation surface.

        Lazy by design: the import happens on *access*, not at class-definition
        or DeviceSpec-discovery time, so resolving a spec never drags the torch
        baseline (or a native .so) into the platform package's import graph.
        The base returns the torch/CPU baseline; accelerator specs override.

        Returns:
            type[DeviceOps]: The base DeviceOps torch/CPU baseline class for the
            fallback spec. Accelerator subclasses override this property to
            return their backend-specific DeviceOps subclass.
        """
        # First Party
        from lmcache.v1.platform.base.device_ops import DeviceOps

        return DeviceOps

    def get_ops(self) -> DeviceOps:
        """Return the cached :class:`DeviceOps` singleton for this spec.

        Lazy-initialized on first access.  Calls :meth:`ensure_native`
        so native ops are bound before the instance is used.  The same
        instance is reused process-wide for a given spec.
        """
        ops = self._ops_cache
        if ops is None:
            ops = self.ops_cls()
            ops.ensure_native()
            self._ops_cache = ops
        return ops

    def is_available(self) -> bool:
        """Return ``True`` when the device is usable on this system.

        This method must NOT import from ``lmcache.__init__`` to avoid
        circular dependencies.  Use ``import torch`` directly instead.
        The fallback implementation always returns ``False`` so that
        auto-detection never picks it up.
        """
        return False

    def is_lmcache_driven_available(self) -> bool:
        """Return ``True`` when the device can serve the lmcache-driven path.

        The base default is ``False``: the fallback spec and devices
        without a handle-transfer stack (KV wrapper factory, event IPC)
        stay on the engine-driven data path. Devices with a complete
        stack override this to return ``True``, or to probe at runtime.
        """
        return False

    def default_mp_transfer_mode(self) -> MPTransferMode:
        """Default MP transfer mode when neither the caller nor
        ``LMCACHE_MP_TRANSFER_MODE`` specifies one.

        Worker-side ``auto`` resolves to this value. The base
        implementation derives it from :meth:`is_lmcache_driven_available`:
        devices with a lmcache-driven stack default to ``LMCACHE_DRIVEN``,
        everything else falls back to ``ENGINE_DRIVEN``. Devices whose
        lmcache-driven stack is available but opt-in only override this to
        ``ENGINE_DRIVEN``.

        Implementations must return a concrete mode: returning ``AUTO``
        would silently route to the engine-driven path.

        Returns:
            The derived (or overridden) concrete
            :class:`MPTransferMode` member.
        """
        if self.is_lmcache_driven_available():
            return MPTransferMode.LMCACHE_DRIVEN
        return MPTransferMode.ENGINE_DRIVEN

    def create_stream(self, device: torch.device) -> Any:
        """Acquire a default-priority stream for the device.

        Backends may override the Torch constructor to perform native setup,
        including pool initialization, with the GIL released.

        Args:
            device: Device on which the stream will execute.

        Returns:
            The backend's Torch stream object.

        Raises:
            RuntimeError: If the Torch backend is inactive or cannot create a stream.
        """
        return self._get_torch_module().Stream(device=device)

    def current_stream(self, device: object) -> object:
        """Return the current stream for ``device`` on the active platform."""
        return self._get_torch_module().current_stream(device)

    def get_stream_handle(self, stream: object) -> int:
        """Return a native stream handle; platforms must override this method."""
        raise NotImplementedError(
            f"DeviceSpec for device_type={self.device_type!r} does not provide "
            "a native stream handle."
        )

    def synchronize_stream(self, stream: Any) -> None:
        """Wait until work already enqueued on ``stream`` has completed."""
        stream.synchronize()

    def synchronize_device(self, device: object) -> None:
        """Wait until work already enqueued on ``device`` has completed."""
        self._get_torch_module().synchronize(device=device)

    def create_stream_event(self, device: object) -> object:
        """Create an event used to observe completion on ``device``'s stream."""
        return self._get_torch_module().Event()

    def record_stream_event(self, event: Any, stream: object) -> None:
        """Record ``event`` after work already queued on ``stream``."""
        event.record(stream)

    def is_stream_event_complete(self, event: object) -> bool:
        """Return whether a previously recorded stream event has completed."""
        event_object: Any = event
        return event_object.query()

    @property
    def event_ipc_backend(self) -> "EventIPCBackend | None":
        """Return the device-event IPC backend for this device, if supported.

        Concrete device specifications must explicitly provide an event IPC
        backend when they support cross-process event synchronization.

        Returns:
            The device's ``EventIPCBackend``, or ``None`` when unsupported.
        """
        return None

    @property
    def pin_memory_backend(self) -> type[PinMemoryBackend] | None:
        """PinMemoryBackend subclass for this device, or None for default.

        Subclasses that support host-memory pinning should override this
        property and return the appropriate backend class.  Use a lazy
        import inside the property body to avoid heavy imports at class
        definition time.
        """
        return None

    @property
    def ipc_wrapper_cls(self) -> type[DeviceIPCWrapper] | None:
        """:class:`DeviceIPCWrapper` subclass used to ship KV tensors across
        the multiprocess wire for this device, or ``None`` when the
        device has no IPC wrapper support.

        Subclasses that participate in the LMCache multiprocess KV
        transfer path override this property and return their concrete
        wrapper class.  Use a lazy import inside the property body to
        avoid dragging accelerator-specific modules into the platform
        base import graph.

        The wrapper class is expected to expose a ``wrap(tensor)``
        classmethod that returns a serializable
        :class:`DeviceIPCWrapper` instance ready for the wire.
        """
        return None

    @property
    def ipc_wrapper_types(self) -> tuple[type[DeviceIPCWrapper], ...]:
        """Every :class:`DeviceIPCWrapper` subclass this device can receive.

        Each wrapper's ``wire_type`` joins the set of descriptors that
        :meth:`DeviceIPCWrapper.Deserialize` accepts, so a device brings its
        own wire format without editing the platform base. The default is
        :attr:`ipc_wrapper_cls` alone. Override it when the exporting process
        can pick among several wrappers, so the receiver accepts each of them.

        Returns:
            The receivable wrapper classes; empty when the device has no IPC
            wrapper support.
        """
        wrapper_cls = self.ipc_wrapper_cls
        return () if wrapper_cls is None else (wrapper_cls,)

    def _get_pin_backend(self) -> PinMemoryBackend:
        """Return the cached pin-memory backend, instantiating on first use."""
        backend = self._pin_backend_cache
        if backend is None:
            backend_cls = self.pin_memory_backend or PinMemoryBackend
            backend = backend_cls()
            self._pin_backend_cache = backend
        return backend

    def pin_memory(self, ptr: int, size: int, flags: int = 0) -> bool:
        """Pin a host memory region for DMA access.

        Args:
            ptr: Raw pointer (data_ptr) to the memory region.
            size: Size in bytes of the region to pin.
            flags: Platform-specific registration flags passed to the
                backend's host-register call; ``0`` requests the default.

        Returns:
            True if pinning succeeded, False otherwise.
        """
        return self._get_pin_backend().pin_memory(ptr, size, flags)

    def unpin_memory(self, ptr: int) -> bool:
        """Unpin a previously pinned host memory region.

        Args:
            ptr: Raw pointer (data_ptr) to the memory region.

        Returns:
            True if unpinning succeeded, False otherwise.
        """
        return self._get_pin_backend().unpin_memory(ptr)

    @property
    def is_pin_supported(self) -> bool:
        """Whether the current platform supports memory pinning."""
        return self._get_pin_backend().is_pin_supported

    # ------------------------------------------------------------------
    # Cache context factory
    # ------------------------------------------------------------------

    def create_cache_context(self, *args: Any, **kwargs: Any) -> "BaseCacheContext":
        """Instantiate the ``BaseCacheContext`` implementation for this device.

        Subclasses that ship a ``cache_context`` module must override
        this hook: perform a lazy import of the
        concrete subclass and forward ``*args`` / ``**kwargs`` verbatim
        so the call site in
        :func:`lmcache.v1.platform.cache_context.create_cache_context`
        stays backend-agnostic.

        The default implementation raises :class:`NotImplementedError`
        so a missing override surfaces loudly instead of silently
        falling back to another backend's path.
        """
        raise NotImplementedError(
            "DeviceSpec for device_type=%r does not provide a "
            "BaseCacheContext implementation." % self.device_type
        )

    def _get_torch_module(self) -> Any:
        """Return the active torch device module, rejecting mismatched types."""
        # First Party
        from lmcache.v1.platform._device_detect import get_torch_device

        torch_module, active_device_type = get_torch_device()
        if active_device_type != self.device_type:
            raise RuntimeError(
                "Cannot use stream execution for device type "
                f"{self.device_type!r} while {active_device_type!r} is active."
            )
        return torch_module
