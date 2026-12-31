# SPDX-License-Identifier: Apache-2.0
"""File DMA: reads borrowed files into GPU staging the kernels scatter from.

Any L2 adapter can use it by binding STORAGE shadow L1 views whose source is
file://<path>. It never writes.
"""

# Standard
from collections.abc import Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from functools import cache
from typing import cast
import ctypes
import os

# Third Party
import torch

# First Party
from lmcache import torch_dev
from lmcache.v1.common.logging import init_logger
from lmcache.v1.gpu_connector.gds_backends.cufile import Backend
from lmcache.v1.memory_management import BorrowedMemoryObj, MemoryObj, PendingRead
from lmcache.v1.multiprocess.object_group_transfer.nic_dma import NicDmaContext
from lmcache.v1.platform.base.dma_resources import SlotStaging

logger = init_logger(__name__)

# O_DIRECT needs offsets and lengths on this boundary.
PAGE_BYTES = 4096
# One cuFile registration, and so one read, covers at most this.
_REGISTRATION_BYTES = 16 * 1024 * 1024
_IO_THREADS = 16


@cache
def _cufile() -> Backend:
    return Backend()


@cache
def _io_threads() -> ThreadPoolExecutor:
    return ThreadPoolExecutor(_IO_THREADS, "lmcache-file-dma")


def read_file(path: str, size: int, buffer: torch.Tensor, offset: int) -> None:
    """Read a file's first bytes into GPU memory through cuFile.

    Args:
        path: The file.
        size: How many bytes; the read is rounded up to a page.
        buffer: Page-aligned GPU memory, registered with cuFile in parts of
            _REGISTRATION_BYTES.
        offset: Where the bytes go in the buffer, on a page.

    Raises:
        OSError: If the file is missing, short or unreadable.
    """
    # Third Party
    from cufile.bindings import cuFileRead

    torch_dev.set_device(buffer.device)
    fd = os.open(path, os.O_RDONLY | os.O_DIRECT)
    handle = None
    try:
        handle = _cufile().register_handle(fd)
        pos = 0
        while pos < size:
            start = (offset + pos) % _REGISTRATION_BYTES
            base = ctypes.c_void_p(buffer[offset + pos - start :].data_ptr())
            wanted = min(size - pos, _REGISTRATION_BYTES - start)
            padded = -(-wanted // PAGE_BYTES) * PAGE_BYTES
            # The binding declares the ssize_t unsigned: -1 looks huge.
            count = ctypes.c_ssize_t(cuFileRead(handle, base, padded, pos, start)).value
            if count < wanted:
                raise OSError(f"Read {count} of {wanted} bytes at {pos} of {path}")
            pos += wanted
    except Exception:
        logger.exception("File DMA read failed")
        raise
    finally:
        if handle is not None:
            _cufile().deregister_handle(handle)
        os.close(fd)


class _FileRead(PendingRead):
    """A read on an I/O thread."""

    def __init__(self, future: "Future[None]") -> None:
        self._future = future

    def is_finished(self) -> bool:
        """Return whether the read stopped."""
        return self._future.done()

    def succeeded(self) -> bool:
        """Return whether every byte arrived."""
        return self._future.exception() is None


class FileDmaContext(NicDmaContext):
    """The NIC DMA's waves, with staging that cuFile fills from files."""

    def _allocate_staging(self, slots: int) -> SlotStaging:
        staging = self._cache_context.allocate_dma_staging(slots, PAGE_BYTES)
        self._registered: list[torch.Tensor] = []
        try:
            for part in staging.buffer.split(_REGISTRATION_BYTES):
                _cufile().register_buffer(part)
                self._registered.append(part)
        except Exception:
            self._deregister_staging()
            raise
        return staging

    def _deregister_staging(self) -> None:
        while self._registered:
            _cufile().deregister_buffer(self._registered.pop())

    def _start_read(self, targets: Sequence[tuple[MemoryObj, int]]) -> PendingRead:
        # Views of one source are the same file.
        def read() -> None:
            for obj, offset in targets:
                path = cast(BorrowedMemoryObj, obj).source.removeprefix("file://")
                read_file(path, obj.get_size(), self._slots.buffer, offset)

        return _FileRead(_io_threads().submit(read))
