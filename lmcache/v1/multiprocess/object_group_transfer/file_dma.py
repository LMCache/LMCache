# SPDX-License-Identifier: Apache-2.0
"""File DMA: reads borrowed files into GPU staging the kernels scatter from.

Any L2 adapter can use it by binding STORAGE shadow L1 views whose source is
file://<path>. It never writes.
"""

# Standard
from collections.abc import Iterator, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import ExitStack
from functools import cache
from queue import SimpleQueue
from typing import cast
import ctypes
import os

# Third Party
import torch

# First Party
from lmcache import torch_dev
from lmcache.v1.common.logging import init_logger
from lmcache.v1.gpu_connector._gds_backends import create_backend
from lmcache.v1.gpu_connector.gds_backends._file import FileGDSBackend
from lmcache.v1.gpu_connector.gds_backends.base import Submission
from lmcache.v1.memory_management import BorrowedMemoryObj, PendingRead
from lmcache.v1.multiprocess.object_group_transfer.nic_dma import (
    NicDmaContext,
    NicDmaEngine,
)
from lmcache.v1.platform import stream as platform_stream
from lmcache.v1.platform.base.cache_context import BaseCacheContext
from lmcache.v1.platform.base.dma_resources import SlotStaging

logger = init_logger(__name__)

# O_DIRECT needs offsets and lengths on this boundary.
PAGE_BYTES = 4096
# Each read must stay within one registered buffer.
_REGISTRATION_BYTES = 16 * 1024 * 1024
_IO_THREADS = 16


@cache
def _cufile() -> FileGDSBackend:
    return cast(FileGDSBackend, create_backend("cufile"))


@cache
def _io_threads() -> ThreadPoolExecutor:
    return ThreadPoolExecutor(_IO_THREADS, "lmcache-file-dma")


def _stream_backend(name: str) -> FileGDSBackend | None:
    """None for cuFile, whose reads block the I/O thread."""
    if name == "cufile":
        return None
    backend = create_backend(name)
    if not isinstance(backend, FileGDSBackend):
        raise ValueError(f"FILE_DMA needs a regular file backend, got {backend.name}")
    # "auto" can also select cuFile.
    return None if backend.name == "cufile" else backend


def _read_regions(size: int, offset: int) -> Iterator[tuple[int, int, int, int]]:
    """Split at registration boundaries. Yield the file offset, buffer
    offset within the registration, payload length and padded length."""
    pos = 0
    while pos < size:
        start = (offset + pos) % _REGISTRATION_BYTES
        wanted = min(size - pos, _REGISTRATION_BYTES - start)
        padded = -(-wanted // PAGE_BYTES) * PAGE_BYTES
        yield pos, start, wanted, padded
        pos += wanted


def _check_read(path: str, pos: int, wanted: int, count: int) -> None:
    # A file may end inside the padding.
    if count < wanted:
        raise OSError(f"Read {count} of {wanted} bytes at {pos} of {path}")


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
        for pos, start, wanted, padded in _read_regions(size, offset):
            base = ctypes.c_void_p(buffer[offset + pos - start :].data_ptr())
            # The binding declares the ssize_t unsigned: -1 looks huge.
            count = ctypes.c_ssize_t(cuFileRead(handle, base, padded, pos, start)).value
            _check_read(path, pos, wanted, count)
    finally:
        if handle is not None:
            _cufile().deregister_handle(handle)
        os.close(fd)


# Keep the native arguments and the byte count before padding for each read.
_Submissions = list[tuple[Submission, int]]


class _StreamReader:
    """Each worker borrows an I/O stream for one file, leaving the stream
    that scatters free."""

    def __init__(
        self, backend: FileGDSBackend, context: BaseCacheContext, resources: ExitStack
    ) -> None:
        self._backend = backend
        self._streams: SimpleQueue[tuple[object, int]] = SimpleQueue()
        self._unconfirmed: SimpleQueue[tuple[object, ExitStack, _Submissions]] = (
            SimpleQueue()
        )
        used = {platform_stream.stream_handle(context.device, context.stream)}
        for _ in range(_IO_THREADS):
            stream = context.create_dma_stream()
            raw = platform_stream.stream_handle(context.device, stream)
            if raw in used:
                raise ValueError("FILE_DMA requires independent I/O streams")
            used.add(raw)
            backend.register_stream(raw)
            resources.callback(backend.deregister_stream, raw)
            self._streams.put((stream, raw))

    @property
    def abandoned(self) -> bool:
        """A stream failed to drain and may still write to staging."""
        return not self._unconfirmed.empty()

    def __call__(self, path: str, size: int, buffer: torch.Tensor, offset: int) -> None:
        if self.abandoned:
            raise RuntimeError("A FILE_DMA stream could not be drained")
        torch_dev.set_device(buffer.device)
        with ExitStack() as opened:
            fd = os.open(path, os.O_RDONLY | os.O_DIRECT)
            handle = opened.enter_context(self._backend.open_handle(fd, path))
            stream, raw = self._streams.get_nowait()
            pending: _Submissions = []
            try:
                # Some backends require the submitted stream to be current.
                with torch_dev.stream(stream):
                    for pos, start, wanted, padded in _read_regions(size, offset):
                        base = buffer.data_ptr() + offset + pos - start
                        sub = handle.read_async(base, padded, pos, start, raw)
                        pending.append((sub, wanted))
            finally:
                # A failed submission does not cancel the earlier reads.
                try:
                    if pending:
                        platform_stream.synchronize_stream(buffer.device, stream)
                except BaseException:
                    # The device may still use the file, stream and arguments.
                    self._unconfirmed.put((stream, opened.pop_all(), pending))
                    raise
                self._streams.put((stream, raw))
            for sub, wanted in pending:
                _check_read(path, sub.file_offset.value, wanted, sub.bytes_done)


# Keep all registrations and tensors alive if a DMA may still land after close.
_abandoned_reads: SimpleQueue[tuple[_StreamReader, ExitStack]] = SimpleQueue()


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
    """The NIC DMA's waves, with a GDS backend reading files into staging."""

    def __init__(
        self,
        engine: NicDmaEngine,
        cache_context: BaseCacheContext,
        *,
        backend: str,
    ) -> None:
        """
        Args:
            engine: Shared watcher for borrowed reads.
            cache_context: Supplies staging slots and dedicated I/O streams.
            backend: A regular-file GDS backend name or ``auto``.

        Raises:
            ValueError: If the backend cannot serve regular files on this platform.
        """
        self._backend_name = backend
        self._stream_reader: _StreamReader | None = None
        super().__init__(engine, cache_context)

    def _allocate_staging(self, slots: int) -> SlotStaging:
        backend = _stream_backend(self._backend_name)
        with ExitStack() as resources:
            if backend is None:
                staging = self._cache_context.allocate_dma_staging(slots, PAGE_BYTES)
                backend = _cufile()
            else:
                staging = self._cache_context.allocate_dma_staging(
                    slots, PAGE_BYTES, buffer_alignment=backend.buffer_alignment
                )
                resources.callback(backend.close_driver)
                self._stream_reader = _StreamReader(
                    backend, self._cache_context, resources
                )
            for part in staging.buffer.split(_REGISTRATION_BYTES):
                backend.register_buffer(part)
                resources.callback(backend.deregister_buffer, part)
            self._resources = resources.pop_all()
        return staging

    def _retain_retired_staging(self) -> None:
        """Keep both halves' resources even if only one wave retired."""
        super()._retain_retired_staging()
        # A read in the other half may fail to drain even after close returns.
        if self._stream_reader is not None:
            _abandoned_reads.put((self._stream_reader, self._resources))

    def _deregister_staging(self) -> None:
        if self._stream_reader is not None and self._stream_reader.abandoned:
            logger.error(
                "FILE_DMA staging retained because an I/O stream did not drain"
            )
            _abandoned_reads.put((self._stream_reader, self._resources))
            return
        self._resources.close()
        self._stream_reader = None

    def _start_read(
        self, targets: Sequence[tuple[BorrowedMemoryObj, int]]
    ) -> PendingRead:
        # Views of one source are the same file.
        def read() -> None:
            reader = self._stream_reader or read_file
            try:
                for obj, offset in targets:
                    path = obj.source.removeprefix("file://")
                    reader(path, obj.get_size(), self._slots.buffer, offset)
            except Exception:
                logger.exception("File DMA read failed")
                raise

        return _FileRead(_io_threads().submit(read))
