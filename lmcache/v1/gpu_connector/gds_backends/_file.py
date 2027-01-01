# SPDX-License-Identifier: Apache-2.0
"""Optional helpers for backends with registered POSIX descriptors."""

# Standard
from abc import abstractmethod
from typing import Any
import fcntl
import os

# First Party
from lmcache.v1.gpu_connector.gds_backends.base import GDSBackend, GDSHandle

# Name of the slab file inside the GDS L1 directory.
SLAB_FILE_NAME = "lmcache_gds_slab.bin"


def _preallocate_slab(fd: int, size: int) -> None:
    """Truncate and preallocate a locked slab descriptor to ``size`` bytes."""
    os.ftruncate(fd, 0)
    if hasattr(os, "posix_fallocate"):
        os.posix_fallocate(fd, 0, size)
    else:
        # macOS lacks posix_fallocate; size the slab via ftruncate for local CPU tests.
        os.ftruncate(fd, size)


class FDGDSBackend(GDSBackend):
    """Share native descriptor registration with FDGDSHandle."""

    @abstractmethod
    def open_handle(self, fd: int, path: str) -> "FDGDSHandle":
        """Take ownership of fd; return a registered handle or close fd on failure."""

    @abstractmethod
    def register_handle(self, fd: int) -> Any:
        """Return a native registration, leaving fd ownership with the caller."""

    @abstractmethod
    def deregister_handle(self, handle: Any) -> None:
        """Release a native registration without closing its descriptor."""


class FileGDSBackend(FDGDSBackend):
    """Create and preallocate a regular file before registering it for IO."""

    def open_slab(self, location: str, size: int, direct_io: bool) -> GDSHandle:
        """Create ``location/lmcache_gds_slab.bin`` and return its owning handle.

        Acquires a non-blocking exclusive ``flock`` on the slab descriptor before
        truncating or allocating so a second live owner cannot corrupt an active
        slab. The lock remains held until :meth:`GDSHandle.close` (or process
        exit) closes the descriptor. Lock, allocation, and registration failures
        propagate after closing any descriptor opened by this method.

        Args:
            location: Directory that holds ``lmcache_gds_slab.bin``.
            size: Slab size in bytes.
            direct_io: Whether to open the slab descriptor with ``O_DIRECT``.

        Returns:
            The owning handle of the exclusively locked, registered slab.

        Raises:
            RuntimeError: If another live handle or process already holds the
                exclusive lock on ``location/lmcache_gds_slab.bin``.
            OSError: If directory creation, opening, locking, or allocation fails.
        """
        os.makedirs(location, exist_ok=True)
        path = os.path.join(location, SLAB_FILE_NAME)
        # Do not pass O_TRUNC: open() would truncate a live owner's slab
        # before flock() runs.
        flags = os.O_CREAT | os.O_RDWR
        if direct_io:
            flags |= os.O_DIRECT
        fd = os.open(path, flags, 0o644)
        try:
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise RuntimeError(
                    f"GDS slab file is already in use: {path}. "
                    "Use a distinct --gds-l1-path for each process."
                ) from exc
            _preallocate_slab(fd, size)
        except BaseException:
            os.close(fd)
            raise
        return self.open_handle(fd, path)


class FDGDSHandle(GDSHandle):
    """Own a POSIX descriptor and its native registration."""

    def __init__(self, backend: FDGDSBackend, fd: int, handle: Any, path: str) -> None:
        super().__init__(path)
        self._backend = backend
        self._fd = fd
        self._handle = handle

    @property
    def fd(self) -> int:
        """Return the owned descriptor, or -1 after close()."""
        return self._fd

    def close(self) -> None:
        """Deregister and close fd once, even if deregistration fails."""
        if self._fd < 0:
            return
        try:
            self._backend.deregister_handle(self._handle)
        finally:
            try:
                os.close(self._fd)
            finally:
                self._fd = -1
