# SPDX-License-Identifier: Apache-2.0
"""XPU IPC wire descriptor."""

# First Party
from lmcache.v1.platform.base.ipc_wire import IPCData, NonNegative


class XpuIPCData(IPCData, tag="xpu"):
    """PyTorch shared XPU storage descriptor.

    The handle mirrors ``UntypedStorage._share_device_``: device, memory
    handle, storage size, storage offset, ref-counter handle, ref-counter
    offset, event handle and event-sync flag. Its layout matches the CUDA
    descriptor; the separate tag keeps the device type explicit.
    """

    handle: tuple[
        int,
        bytes | None,
        NonNegative,
        NonNegative,
        bytes | None,
        NonNegative,
        bytes | None,
        bool,
    ]

    def __post_init__(self) -> None:
        if self.metadata.byte_span() > self.handle[2]:
            raise ValueError("IPC view exceeds XPU storage")
