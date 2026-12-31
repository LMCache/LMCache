# SPDX-License-Identifier: Apache-2.0
"""Local disk tier for MP unfull chunks, separate from full-chunk L2 policy.

One file holds one object group of one KV rank. The first line is a bounded
JSON header. Contiguous CPU regions follow in registered order, without
allocator padding. Only the caller's layout determines allocation sizes.
"""

# Standard
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from hashlib import sha256
from io import BufferedReader
from pathlib import Path
from typing import TYPE_CHECKING
import math
import os
import stat
import tempfile
import time

# Third Party
import msgspec
import torch

# First Party
from lmcache.v1.common.logging import init_logger
from lmcache.v1.distributed.api import (
    UNFULL_CHUNK_ATTRIBUTE,
    MemoryLayoutDesc,
    ObjectKey,
)

if os.name == "posix":
    # Standard
    import fcntl

if TYPE_CHECKING:
    # First Party
    from lmcache.v1.multiprocess.engine_module import ModuleBuildContext

logger = init_logger(__name__)
_MAX_HEADER = 16384
_PREFIX = "lmcache-tail-"


class _Header(msgspec.Struct, forbid_unknown_fields=True):
    """V1 framing. The checksum covers the header with empty sha256 and the data."""

    version: int
    identity: str
    valid_tokens: int
    chunk_size: int
    dtype: list[str]
    shape: list[list[int]]
    temporary_unfull_chunk: bool
    sha256: str = ""


@dataclass(frozen=True)
class _TailKey:
    """Trusted MP identity and registered layout of one partial object."""

    key: ObjectKey
    valid_tokens: int
    chunk_size: int
    layout: MemoryLayoutDesc

    def __post_init__(self) -> None:
        """Reject invalid lengths and empty regions before doing any I/O."""
        if (
            type(self.valid_tokens) is not int
            or type(self.chunk_size) is not int
            or not 0 < self.valid_tokens < self.chunk_size
        ):
            raise ValueError("expected 0 < valid_tokens < chunk_size")
        if not self.layout.shapes or any(
            not shape or min(shape) <= 0 for shape in self.layout.shapes
        ):
            raise ValueError("tail regions must have positive dimensions")

    def refill_key(self) -> ObjectKey:
        """Route restored objects through the dedicated L1 write policy."""
        return ObjectKey(
            identity=self.key.identity,
            extra_attributes={
                **self.key.extra_attributes,
                UNFULL_CHUNK_ATTRIBUTE: True,
            },
        )

    def header(self, temporary: bool = False) -> _Header:
        """Bind the manifest to all matching fields, excluding request hints."""
        identity = msgspec.json.encode(self.key.to_encoded_object_key())
        return _Header(
            version=1,
            identity=sha256(identity).hexdigest(),
            valid_tokens=self.valid_tokens,
            chunk_size=self.chunk_size,
            dtype=[str(dtype) for dtype in self.layout.dtypes],
            shape=[list(shape) for shape in self.layout.shapes],
            temporary_unfull_chunk=temporary,
        )

    @property
    def nbytes(self) -> int:
        """Return the exact logical byte length of all regions combined."""
        return sum(
            shape.numel() * dtype.itemsize
            for shape, dtype in zip(self.layout.shapes, self.layout.dtypes, strict=True)
        )


@dataclass(frozen=True)
class _Tail:
    """Verified CPU tensors sharing one owned buffer, in registration order."""

    tensors: tuple[torch.Tensor, ...]
    valid_tokens: int
    temporary_unfull_chunk: bool


class _UnfullTailStore:
    """Disk cache shared by a server's store, lookup and clear handlers.

    Args:
        directory: Dedicated directory on a local filesystem.
        max_bytes: Positive budget for committed files including headers.
        ttl_seconds: Idle lifetime on disk. Zero disables expiry.

    Raises:
        ValueError: For invalid capacity or TTL.
        OSError: If the platform lacks POSIX locks or the directory cannot be opened.
    """

    def __init__(self, directory: Path, max_bytes: int, ttl_seconds: float = 0) -> None:
        if os.name != "posix":
            raise OSError("MP tail persistence requires POSIX directory locks")
        if max_bytes <= 0 or not math.isfinite(ttl_seconds) or ttl_seconds < 0:
            raise ValueError("expected positive max_bytes and non-negative finite TTL")
        self._directory = directory
        self._max_bytes = max_bytes
        self._ttl = ttl_seconds
        directory.mkdir(mode=0o700, parents=True, exist_ok=True)
        with self._locked():
            for path in directory.glob(f".{_PREFIX}*.tmp"):
                path.unlink()
            self._trim()

    @classmethod
    def for_server(cls, build: "ModuleBuildContext") -> "_UnfullTailStore | None":
        """Share one store across the serial module factories of an enabled server.

        Keep the tensor dependencies out of CLI-only configuration imports.

        Args:
            build: Configuration and resource owners of this MP server.

        Returns:
            The shared disk cache, or None when disabled.

        Raises:
            ValueError: If the server has no dedicated L1 for restored tails.
        """
        config = build.mp_config
        if not config.persist_unfull_chunks:
            return None
        if not build.engine_context.stores_unfull_chunks:
            raise ValueError(
                "--persist-unfull-chunks requires a positive --unfull-chunk-l1-size-gb"
            )
        if build.unfull_tail_store is None:
            build.unfull_tail_store = cls(
                Path(config.unfull_chunk_dir),
                config.unfull_chunk_max_bytes,
                config.unfull_chunk_ttl_seconds,
            )
        return build.unfull_tail_store

    def save(
        self,
        key: _TailKey,
        tensors: tuple[torch.Tensor, ...],
        *,
        temporary_unfull_chunk: bool = False,
    ) -> None:
        """Atomically replace one object from matching CPU tensors.

        Args:
            key: Trusted identity, valid length and layout.
            tensors: One tensor per registered region. Must remain stable until return.
            temporary_unfull_chunk: Delete the entry on its first successful read.

        Raises:
            ValueError: If the tensors or header do not fit the format.
            OSError: If the write fails. Oversize entries are skipped.
        """
        header = key.header(temporary_unfull_chunk)
        digest = sha256(msgspec.json.encode(header))
        regions = []
        for tensor, shape, dtype in zip(
            tensors, key.layout.shapes, key.layout.dtypes, strict=True
        ):
            if (
                tensor.device.type != "cpu"
                or tensor.shape != shape
                or tensor.dtype != dtype
            ):
                raise ValueError("expected CPU tensors matching the registered layout")
            region = memoryview(
                tensor.detach().contiguous().view(torch.uint8).flatten().numpy()
            )
            digest.update(region)
            regions.append(region)
        header.sha256 = digest.hexdigest()
        line = msgspec.json.encode(header) + b"\n"
        if len(line) > _MAX_HEADER:
            raise ValueError("tail header too large")
        if len(line) + key.nbytes > self._max_bytes:
            return
        with self._locked() as directory_fd:
            with tempfile.NamedTemporaryFile(
                dir=self._directory, prefix=f".{_PREFIX}", suffix=".tmp", delete=False
            ) as stream:
                staging = Path(stream.name)
                try:
                    stream.write(line)
                    stream.writelines(regions)
                    stream.flush()
                    os.fsync(stream.fileno())
                    os.replace(staging, self._path(key))
                finally:
                    staging.unlink(missing_ok=True)
            self._trim()
            os.fsync(directory_fd)

    def load(self, key: _TailKey, *, consume: bool = True) -> _Tail | None:
        """Read a verified object, or return None for a miss or invalid file.

        Args:
            key: Trusted expected identity, length and layout.
            consume: False for MP prefetch, which records a hit only once
                every rank and object group has a read lock.

        Returns:
            CPU tensors and their valid length. A consuming read deletes a
            temporary file or refreshes the recency of a persistent file.
        """
        path = self._path(key)
        try:
            with self._locked() as directory_fd:
                with self._open(path) as stream:
                    header = self._read_header(stream, key)
                    payload = bytearray(key.nbytes)
                    if stream.readinto(payload) != len(payload) or stream.read(1):
                        raise ValueError("invalid tail payload length")
                    digest = sha256(
                        msgspec.json.encode(key.header(header.temporary_unfull_chunk))
                    )
                    digest.update(payload)
                    if digest.hexdigest() != header.sha256:
                        raise ValueError("invalid tail checksum")
                if consume:
                    self._record_hit(path, header, directory_fd)
        except FileNotFoundError:
            return None
        except (ValueError, msgspec.DecodeError, OSError):
            logger.exception("Cannot reload tail %s", path.name)
            return None

        tensors = []
        offset = 0
        for shape, dtype in zip(key.layout.shapes, key.layout.dtypes, strict=True):
            tensor = torch.frombuffer(
                payload, dtype=dtype, count=shape.numel(), offset=offset
            )
            tensors.append(tensor.view(shape))
            offset += tensor.nbytes
        return _Tail(tuple(tensors), header.valid_tokens, header.temporary_unfull_chunk)

    def record_hit(self, key: _TailKey) -> None:
        """Consume a locked MP hit, even when it was already resident in L1.

        Args:
            key: The matched candidate's identity and layout.
        """
        path = self._path(key)
        try:
            with self._locked() as directory_fd:
                with self._open(path) as stream:
                    header = self._read_header(stream, key)
                self._record_hit(path, header, directory_fd)
        except FileNotFoundError:
            return
        except (ValueError, msgspec.DecodeError, OSError):
            logger.exception("Cannot update tail %s", path.name)

    def clear(self) -> None:
        """Remove persisted tails without touching unrelated files."""
        with self._locked() as directory_fd:
            for path in self._entries():
                path.unlink()
            os.fsync(directory_fd)

    @contextmanager
    def _locked(self) -> Iterator[int]:
        """Serialize updates across threads and overlapping server restarts."""
        fd = os.open(self._directory, os.O_RDONLY | os.O_DIRECTORY)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX)
            yield fd
        finally:
            os.close(fd)

    def _path(self, key: _TailKey) -> Path:
        name = sha256(msgspec.json.encode(key.header())).hexdigest()
        return self._directory / f"{_PREFIX}{name}.tail"

    def _entries(self) -> Iterator[Path]:
        for path in self._directory.glob(f"{_PREFIX}*.tail"):
            digest = path.stem.removeprefix(_PREFIX)
            if len(digest) == 64 and all(c in "0123456789abcdef" for c in digest):
                yield path

    def _trim(self) -> None:
        """Use mtime as durable LRU order, including after capacity changes."""
        entries = []
        total = 0
        for path in self._entries():
            info = path.lstat()
            if not stat.S_ISREG(info.st_mode):
                continue
            if self._ttl and time.time() - info.st_mtime >= self._ttl:
                path.unlink()
                continue
            total += info.st_size
            entries.append((info.st_mtime_ns, path, info.st_size))
        if total > self._max_bytes:
            for _, path, size in sorted(entries):
                path.unlink()
                total -= size
                if total <= self._max_bytes:
                    break

    @contextmanager
    def _open(self, path: Path) -> Iterator[BufferedReader]:
        """Reject links and special files; expire idle entries before reading."""
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
        with open(fd, "rb") as stream:
            info = os.fstat(fd)
            if not stat.S_ISREG(info.st_mode) or info.st_size > self._max_bytes:
                raise ValueError("invalid tail file")
            if self._ttl and time.time() - info.st_mtime >= self._ttl:
                path.unlink()
                raise FileNotFoundError(path)
            yield stream

    def _read_header(self, stream: BufferedReader, key: _TailKey) -> _Header:
        """Validate every field and the exact file size before allocating."""
        line = stream.readline(_MAX_HEADER)
        if (
            not line.endswith(b"\n")
            or os.fstat(stream.fileno()).st_size != len(line) + key.nbytes
        ):
            raise ValueError("invalid tail framing")
        header = msgspec.json.decode(line, type=_Header)
        expected = key.header(header.temporary_unfull_chunk)
        expected.sha256 = header.sha256
        if header != expected:
            raise ValueError("tail metadata does not match the requested layout")
        return header

    def _record_hit(self, path: Path, header: _Header, directory_fd: int) -> None:
        if header.temporary_unfull_chunk:
            path.unlink()
            os.fsync(directory_fd)
        else:
            os.utime(path, follow_symlinks=False)
