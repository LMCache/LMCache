# SPDX-License-Identifier: Apache-2.0
"""File DMA engine: files read into staging, then scattered. It only reads.

With unified memory, FileDmaContext has each view read itself into pinned host
staging, which the kernels read directly. Otherwise FileGpuDmaContext reads the
views' files into GPU staging through cuFile.

The engine knows no file system. Any L2 adapter, local or remote, can use it by
binding STORAGE shadow L1 views whose source is file://<path> and whose
read_many takes a host address as its region id.
"""

# Standard
from collections.abc import Callable, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from functools import cache
from typing import Any, NamedTuple, Protocol, cast
import ctypes
import os
import threading
import time

# Third Party
import torch

# First Party
from lmcache import torch_dev
from lmcache.v1.common.logging import init_logger
from lmcache.v1.gpu_connector.gds_backends.cufile import Backend
from lmcache.v1.memory_management import BorrowedMemoryObj, MemoryObj, PendingRead
from lmcache.v1.multiprocess.object_group_transfer.api import (
    BulkyTransfer,
    StepTransfer,
)
from lmcache.v1.multiprocess.object_group_transfer.base_dma import DMAEngine
from lmcache.v1.multiprocess.object_group_transfer.dma_context import DMAContext
from lmcache.v1.multiprocess.object_group_transfer.nic_dma import NicDmaContext
from lmcache.v1.platform import stream as platform_stream
from lmcache.v1.platform.base.cache_context import BaseCacheContext
from lmcache.v1.platform.base.dma_resources import SlotStaging
import lmcache.lmcache_native as lmcache_native

logger = init_logger(__name__)

# Covers the disk block a read's length is rounded up to.
STAGING_ALIGNMENT = 64 * 1024

# Reads, and the kernels after them, must finish within this.
TIMEOUT_S = 60.0

# cuFile needs offsets and lengths on this boundary to read past the page cache.
PAGE_BYTES = 4096
# One cuFile registration covers at most this.
_REGISTRATION_BYTES = 16 * 1024 * 1024
_IO_THREADS = 16
FILE_URL = "file://"

# Slots a read or kernel may still use: kept, never freed.
_abandoned_slots: list[SlotStaging] = []


class _SelfReading(Protocol):
    """An object that can read its file into host memory."""

    def get_size(self) -> int: ...

    def read_many(
        self, region_id: int, targets: Sequence[tuple[Any, int]]
    ) -> PendingRead: ...


class _StalledReads(RuntimeError):
    """Reads that may still write to their regions."""

    def __init__(self, reads: list[PendingRead]) -> None:
        super().__init__("File reads did not finish")
        self.reads = reads


def _wait(checks: Sequence[Callable[[], bool]]) -> None:
    """Poll until every check is true; RuntimeError after TIMEOUT_S."""
    deadline = time.monotonic() + TIMEOUT_S
    pause = 20e-6
    while not all(check() for check in checks):
        if time.monotonic() > deadline:
            raise RuntimeError("File staging is still in use")
        time.sleep(pause)
        pause = min(2 * pause, 500e-6)


class FileDmaEngine(DMAEngine):
    """Stages objects by having each read itself into its region."""

    def stage(
        self,
        memory_objs: Sequence[MemoryObj],
        buffers: Sequence[torch.Tensor],
        direction: "lmcache_native.TransferDirection",
    ) -> None:
        """Read the objects into host regions and wait for the reads.

        Args:
            memory_objs: Objects with a read_many.
            buffers: One host staging region per object.
            direction: Must be H2D.

        Raises:
            NotImplementedError: For D2H.
            ValueError: If an object and its region differ in size.
            RuntimeError: If a read failed or did not finish in time.
        """
        if direction != lmcache_native.TransferDirection.H2D:
            raise NotImplementedError("The file DMA engine only reads")
        reads: list[PendingRead] = []
        try:
            objs = cast(Sequence[_SelfReading], memory_objs)
            for obj, buffer in zip(objs, buffers, strict=True):
                if obj.get_size() != buffer.numel():
                    raise ValueError("An object and its region differ in size")
                reads.append(obj.read_many(buffer.data_ptr(), [(obj, 0)]))
            _wait([read.is_finished for read in reads])
        except Exception as error:
            if not all(read.is_finished() for read in reads):
                raise _StalledReads(reads) from error
            raise
        if not all(read.succeeded() for read in reads):
            raise RuntimeError("A file read failed")


class FileDmaContext(DMAContext):
    """Objects staged in pinned host slots of its own, allocated on first use.

    Two sets of slots take turns, so a step's reads overlap the last step's
    kernels.
    """

    needs_unified_memory = True

    def __init__(self, engine: FileDmaEngine, cache_context: BaseCacheContext) -> None:
        """
        Args:
            engine: Reads the objects.
            cache_context: The cache context the steps fill.
        """
        super().__init__(engine, cache_context)
        # Each set with checks for what may still use it: true once over.
        self._slot_sets: list[tuple[SlotStaging, list[Callable[[], bool]]]] = []

    def maybe_execute_bulky_transfer(self, transfer: BulkyTransfer) -> bool:
        """Take no run whole: each batch is a step."""
        return False

    def run_step(self, step: StepTransfer) -> None:
        """Run one step in the slots the last step did not use.

        Args:
            step: A retrieve step.

        Raises:
            RuntimeError: If the slots stayed in use, or a read failed.
        """
        context = self._cache_context
        while len(self._slot_sets) < 2:
            slots = context.allocate_dma_staging(
                context.max_batch_size, STAGING_ALIGNMENT, torch.device("cpu")
            )
            self._slot_sets.append((slots, []))
        self._slot_sets.reverse()
        self._staging, uses = self._slot_sets[0]
        _wait(uses)
        uses.clear()
        try:
            super().run_step(step)
        except _StalledReads as error:
            uses.extend(read.is_finished for read in error.reads)
            raise
        kernels = platform_stream.record_completion_event(
            context.device, platform_stream.current_stream(context.device)
        )
        uses.append(kernels.is_complete)

    def close(self) -> None:
        """Free the slots, except those still in use."""
        for slots, uses in self._slot_sets:
            try:
                _wait(uses)
            except RuntimeError:
                _abandoned_slots.append(slots)
                logger.exception("File DMA host staging slots kept")
        self._slot_sets = []


class FileTarget(NamedTuple):
    """A file's first size bytes, and where they go in a buffer."""

    path: str
    size: int
    offset: int


class _FileRead(PendingRead):
    """Done when every piece is."""

    def __init__(self, pieces: "list[Future[None]]") -> None:
        self._pieces = pieces

    def is_finished(self) -> bool:
        """Return whether every piece stopped."""
        return all(piece.done() for piece in self._pieces)

    def succeeded(self) -> bool:
        """Return whether every byte arrived."""
        return all(piece.exception() is None for piece in self._pieces)


class _File:
    """One open, registered file, closed by the last of its pieces."""

    def __init__(self, target: FileTarget, pieces: int) -> None:
        self._target = target
        self._left = pieces
        self._lock = threading.Lock()
        self._fd = -1
        self._handle: ctypes.c_void_p | None = None

    def handle(self) -> ctypes.c_void_p:
        """Open the file on first use."""
        with self._lock:
            if self._handle is None:
                fd = os.open(self._target.path, os.O_RDONLY | os.O_DIRECT)
                try:
                    self._handle = _cufile().register_handle(fd)
                except Exception:
                    os.close(fd)
                    raise
                self._fd = fd
            return self._handle

    def piece_done(self) -> None:
        """Close the file after its last piece."""
        with self._lock:
            self._left -= 1
            if self._left or self._handle is None:
                return
            _cufile().deregister_handle(self._handle)
            os.close(self._fd)


@cache
def _cufile() -> Backend:
    return Backend()


@cache
def _io_threads() -> ThreadPoolExecutor:
    """The process's file readers, shared by its cache contexts."""
    return ThreadPoolExecutor(_IO_THREADS, "lmcache-file-dma")


def _check_read(returned: int, wanted: int, path: str) -> None:
    """Raise OSError unless a read returned at least the wanted bytes.

    Args:
        returned: What cuFileRead returned, as the binding's size_t.
        wanted: The payload bytes of the piece.
        path: The file, for the message.
    """
    # An ssize_t the binding declares unsigned: -1 would pass as a huge count.
    count = ctypes.c_ssize_t(returned).value
    if count < wanted:
        raise OSError(f"cuFileRead of {path} returned {count}, wanted {wanted}")


class CuFileReader:
    """Reads files into one GPU buffer through cuFile."""

    def __init__(self, buffer: torch.Tensor) -> None:
        """Register the buffer.

        Args:
            buffer: Flat uint8 GPU memory of whole pages.

        Raises:
            ValueError: If it does not start and end on a page.
            RuntimeError: If cuFile refuses it.
        """
        if buffer.data_ptr() % PAGE_BYTES or buffer.numel() % PAGE_BYTES:
            raise ValueError("A file read buffer needs whole aligned pages")
        self._parts: list[torch.Tensor] = []
        try:
            for part in buffer.split(_REGISTRATION_BYTES):
                _cufile().register_buffer(part)
                self._parts.append(part)
        except Exception:
            self.close()
            raise

    def close(self) -> None:
        """Deregister the buffer; no read into it may be running."""
        while self._parts:
            _cufile().deregister_buffer(self._parts.pop())

    def read(self, targets: Sequence[FileTarget]) -> PendingRead:
        """Start reading files into the buffer.

        Args:
            targets: The files; offsets on a page, with room to round each
                size up to one.

        Returns:
            The read; failed if a file is missing, short or unreadable.

        Raises:
            ValueError: If an offset is not on a page.
        """
        futures: list[Future[None]] = []
        for target in targets:
            if target.offset % PAGE_BYTES:
                raise ValueError("A read starts on a page")
            pieces = []
            pos = 0
            while pos < target.size:
                index, start = divmod(target.offset + pos, _REGISTRATION_BYTES)
                size = min(target.size - pos, _REGISTRATION_BYTES - start)
                pieces.append((self._parts[index], start, pos, size))
                pos += size
            file = _File(target, len(pieces))
            futures += [
                _io_threads().submit(self._read_piece, file, target.path, *piece)
                for piece in pieces
            ]
        return _FileRead(futures)

    @staticmethod
    def _read_piece(
        file: _File, path: str, part: torch.Tensor, start: int, pos: int, size: int
    ) -> None:
        # Third Party
        from cufile.bindings import cuFileRead

        try:
            torch_dev.set_device(part.device)
            padded = -(-size // PAGE_BYTES) * PAGE_BYTES
            base = ctypes.c_void_p(part.data_ptr())
            _check_read(cuFileRead(file.handle(), base, padded, pos, start), size, path)
        except Exception:
            logger.exception("File DMA read failed")
            raise
        finally:
            file.piece_done()


class FileGpuDmaContext(NicDmaContext):
    """Files read into registered GPU staging, for GPUs without unified memory.

    The waves are those of the NIC DMA; only what reads into the staging
    differs.
    """

    def _staging_align_bytes(self) -> int:
        return PAGE_BYTES

    def _register_staging(self, buffer: torch.Tensor) -> None:
        self._reader = CuFileReader(buffer)

    def _deregister_staging(self) -> None:
        self._reader.close()

    def _start_read(
        self, targets: Sequence[tuple[BorrowedMemoryObj, int]]
    ) -> PendingRead:
        if not all(obj.is_valid() for obj, _ in targets):
            raise RuntimeError("A borrowed file's lease has ended")
        return self._reader.read(
            [
                FileTarget(obj.source.removeprefix(FILE_URL), obj.get_size(), offset)
                for obj, offset in targets
            ]
        )
