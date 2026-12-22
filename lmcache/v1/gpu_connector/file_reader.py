# SPDX-License-Identifier: Apache-2.0
"""Whole files read into registered GPU memory through cuFile.

Design: docs/design/v1/multiprocess/object_group_transfer/file_dma.md.
"""

# Standard
from collections.abc import Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from typing import NamedTuple
import ctypes
import os
import threading

# Third Party
import torch

# First Party
from lmcache.v1.common.logging import init_logger
from lmcache.v1.gpu_connector.gds_backends.cufile import Backend
from lmcache.v1.memory_management import PendingRead

logger = init_logger(__name__)

ALIGN_BYTES = 4096
# One cuFile registration covers at most this.
_REGISTRATION_BYTES = 16 * 1024 * 1024
_IO_THREADS = 16


class FileTarget(NamedTuple):
    """A file's first size bytes, and where they go in a region."""

    path: str
    size: int
    offset: int


class _Read(PendingRead):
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

    def __init__(self, backend: Backend, target: FileTarget, pieces: int) -> None:
        self._backend = backend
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
                    self._handle = self._backend.register_handle(fd)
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
            self._backend.deregister_handle(self._handle)
            os.close(self._fd)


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
    """Reads files on its own threads into regions of GPU memory."""

    align_bytes = ALIGN_BYTES

    def __init__(self) -> None:
        self._backend = Backend()
        self._regions: dict[int, list[torch.Tensor]] = {}
        self._pool = ThreadPoolExecutor(_IO_THREADS, "lmcache-file-dma")
        self._next_region = 1
        self._lock = threading.Lock()

    def has_region(self, region_id: int) -> bool:
        """Return whether region_id is a region of this reader."""
        return region_id in self._regions

    def register_region(self, buffer: torch.Tensor) -> int:
        """Register a flat uint8 GPU buffer that starts on a page.

        Returns:
            The region id for read_many.
        """
        if buffer.data_ptr() % ALIGN_BYTES or buffer.numel() % ALIGN_BYTES:
            raise ValueError("A region needs whole aligned pages")
        parts: list[torch.Tensor] = []
        try:
            for part in buffer.split(_REGISTRATION_BYTES):
                self._backend.register_buffer(part)
                parts.append(part)
        except Exception:
            for part in parts:
                self._backend.deregister_buffer(part)
            raise
        with self._lock:
            region_id = self._next_region
            self._next_region += 1
            self._regions[region_id] = parts
        logger.info(
            "File DMA region %d: %d MiB, %d I/O threads",
            region_id,
            buffer.numel() >> 20,
            _IO_THREADS,
        )
        return region_id

    def deregister_region(self, region_id: int) -> None:
        """Release a region; no read into it may be running."""
        for part in self._regions.pop(region_id):
            self._backend.deregister_buffer(part)

    def read_many(self, region_id: int, targets: Sequence[FileTarget]) -> PendingRead:
        """Start reading files into a region.

        Args:
            region_id: From register_region.
            targets: The files; offsets on a page, with room to round each
                size up to one.

        Returns:
            The read; failed if a file is missing, short or unreadable.
        """
        parts = self._regions[region_id]
        futures: list[Future[None]] = []
        for target in targets:
            if target.offset % ALIGN_BYTES:
                raise ValueError("A read starts on a page")
            pieces = []
            pos = 0
            while pos < target.size:
                index, start = divmod(target.offset + pos, _REGISTRATION_BYTES)
                payload = min(target.size - pos, _REGISTRATION_BYTES - start)
                pieces.append((parts[index], start, pos, payload))
                pos += payload
            file = _File(self._backend, target, len(pieces))
            futures += [
                self._pool.submit(self._read, file, target.path, *piece)
                for piece in pieces
            ]
        return _Read(futures)

    def _read(
        self,
        file: _File,
        path: str,
        part: torch.Tensor,
        start: int,
        pos: int,
        size: int,
    ) -> None:
        # Third Party
        from cufile.bindings import cuFileRead

        try:
            torch.cuda.set_device(part.device)
            padded = -(-size // ALIGN_BYTES) * ALIGN_BYTES
            base = ctypes.c_void_p(part.data_ptr())
            _check_read(cuFileRead(file.handle(), base, padded, pos, start), size, path)
        except Exception:
            logger.exception("File DMA read failed")
            raise
        finally:
            file.piece_done()


_reader: CuFileReader | None = None
_reader_lock = threading.Lock()


def get_gpu_file_reader() -> CuFileReader:
    """Return the process's reader, made on first use."""
    global _reader
    with _reader_lock:
        if _reader is None:
            _reader = CuFileReader()
        return _reader
