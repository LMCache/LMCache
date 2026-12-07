# SPDX-License-Identifier: Apache-2.0
"""Ascend NPU device-event IPC backend."""

# Future
from __future__ import annotations

# Standard
import os
from typing import Any

# First Party
from lmcache.v1.common.logging import init_logger
from lmcache.v1.platform.base.event_ipc import DefaultEventIPCBackend

logger = init_logger(__name__)


def _torch_npu_module() -> Any:
    """Return ``torch.npu``, failing closed when torch_npu is absent."""
    # Third Party
    import torch

    npu = getattr(torch, "npu", None)
    if npu is None:
        raise RuntimeError(
            "torch_npu is not installed; NPU interprocess events are unavailable."
        )
    return npu


def _handle_summary(handle: bytes) -> str:
    """Return a stable diagnostic summary of an event handle."""
    return f"len={len(handle)} head={handle[:16].hex()}"


class NpuEventIPCBackend(DefaultEventIPCBackend):
    """Event IPC backend over torch_npu interprocess events.

    torch_npu implements the CUDA-style event ABI (``interprocess=True``,
    ``ipc_handle``, ``from_ipc_handle``), so the default adapter applies
    directly. ``check_event_support`` also validates runtime acceptance of
    ``interprocess=True``; the Python API can exist without runtime support.

    CANN device event resources (notify slots backing each
    ``aclrtCreateEvent``) are far scarcer than CUDA's, so the exported-event
    liveness window shrinks from the historical 2048 to a small ring;
    aged-out events are settled via ``synchronize()`` before their last
    reference is dropped, so ``aclrtDestroyEvent`` reclaims them
    deterministically. Without this, a long-serving MP worker accumulates
    live driver events until event creation fails with error 207001
    ("driver error: out of memory").
    """

    _DEFAULT_RING_SIZE = 128
    _RING_SIZE_ENV = "LMCACHE_NPU_EVENT_RING_SIZE"

    def __init__(
        self,
        event_module: Any | None = None,
        exported_event_ring_size: int | None = None,
    ) -> None:
        """Create an NPU event IPC backend.

        Args:
            event_module: Optional torch.npu-like module. Defaults to the
                installed torch_npu; injectable for tests.
            exported_event_ring_size: Liveness-window size for exported
                events. Defaults to the ``LMCACHE_NPU_EVENT_RING_SIZE``
                environment variable or 128.
        """
        if exported_event_ring_size is None:
            exported_event_ring_size = self._ring_size_from_env()
        super().__init__(
            event_module=(
                event_module if event_module is not None else _torch_npu_module()
            ),
            device_type="npu",
            exported_event_ring_size=exported_event_ring_size,
        )

    def check_event_support(self, device: object) -> None:
        """Validate the event IPC API and runtime constructor on ``device``.

        Call during initialization or KV-cache registration. torch_npu checks
        runtime IPC support in the event constructor before lazy native-event
        initialization. The temporary event is released without recording or
        exporting it, so this check queues no stream work. It does not verify
        cross-process handle import or synchronization.

        Args:
            device: Target device accepted by ``torch.npu.device``. The
                caller's current device is restored on success or failure.

        Raises:
            RuntimeError: If the IPC API is missing or the runtime rejects
                interprocess event construction. The native error is retained
                as the cause of a construction failure.
        """
        super().check_event_support(device)
        with self._event_module.device(device):  # type: ignore[attr-defined]
            try:
                probe = self.create_event(device)
            except RuntimeError as exc:
                raise RuntimeError(
                    f"Cannot create an NPU interprocess event on {device}: {exc}"
                ) from exc
            del probe

    def export_event(self, event: object, device: object) -> bytes:
        """Serialize an event for another process.

        Unlike CUDA, where an event carries its own device, CANN derives an
        interprocess handle from the calling thread's current device, so the
        serialization runs with ``device`` pinned current regardless of the
        caller's ambient device (e.g. a multi-device server handler thread).
        Source-event liveness pinning is inherited from the default backend.

        Args:
            event: Backend-native event to export.
            device: Device that owns the event.

        Returns:
            Serialized event handle.
        """
        with self._event_module.device(device):  # type: ignore[attr-defined]
            return super().export_event(event, device)

    def import_event(self, handle: bytes, device: object) -> object:
        """Import a serialized event handle, diagnosing failures.

        Args:
            handle: Serialized event handle from another process.
            device: Device on which to import.

        Returns:
            The imported backend-native event.

        Raises:
            RuntimeError: When the underlying import fails, enriched with
                the handle summary and target device for triage.
        """
        try:
            return super().import_event(handle, device)
        except Exception as exc:
            logger.warning(
                "NPU event import failed: device=%s %s error=%s",
                device,
                _handle_summary(handle),
                exc,
            )
            raise

    def _on_event_evicted(self, event: Any) -> None:
        """Settle an event before its last reference is dropped.

        Args:
            event: The evicted backend-native event.
        """
        try:
            event.synchronize()  # type: ignore[attr-defined]
        except Exception:
            logger.warning(
                "NPU exported-event reclaim: synchronize failed; "
                "dropping reference anyway.",
                exc_info=True,
            )

    def _ring_size_from_env(self) -> int:
        """Resolve the ring size from ``LMCACHE_NPU_EVENT_RING_SIZE``.

        An unset or empty variable means "not configured"; a non-numeric
        value must not take down backend construction, so it falls back to
        the default with a warning. Values below 1 are still rejected by
        the base class, giving the caller a clear config error.

        Returns:
            The configured ring size, or ``_DEFAULT_RING_SIZE``.
        """
        raw = os.environ.get(self._RING_SIZE_ENV)
        if raw is None or not raw.strip():
            return self._DEFAULT_RING_SIZE
        try:
            return int(raw)
        except ValueError:
            logger.warning(
                "Ignoring invalid %s=%r; using default %d.",
                self._RING_SIZE_ENV,
                raw,
                self._DEFAULT_RING_SIZE,
            )
            return self._DEFAULT_RING_SIZE
