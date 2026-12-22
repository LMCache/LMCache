# SPDX-License-Identifier: Apache-2.0
"""Optional native preparation for PyTorch IPC storage reconstruction."""

# Standard
from typing import Protocol


class IPCMapping(Protocol):
    """A temporary reference to a process-local IPC memory mapping."""

    def close(self) -> None:
        """Release this reference after the storage importer has finished."""


def preopen_ipc_mapping(
    device_type: str, device_index: int, handle: bytes
) -> IPCMapping | None:
    """Open a mapping for reuse by the backend's PyTorch storage importer.

    Args:
        device_type: Torch device type used to resolve the receiving backend.
        device_index: Receiver-local device ordinal.
        handle: Nonempty memory handle in the backend's byte format.

    Returns:
        A temporary mapping to keep alive until storage import completes. The
        caller closes it even if storage import fails. If no native binding is
        available, return ``None`` and let the storage importer open the mapping.

    Raises:
        RuntimeError: If the backend cannot be resolved or mapping fails.
    """
    # First Party
    from lmcache.v1.platform import resolve_device_ops

    return resolve_device_ops(device_type).preopen_ipc_mapping(device_index, handle)
