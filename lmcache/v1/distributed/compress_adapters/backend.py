# SPDX-License-Identifier: Apache-2.0
"""Abstract base class and registry for accelerated compression backends."""

# Standard
from collections.abc import Callable, Sequence
import abc


class AccelCompressBackend(abc.ABC):
    """ABC for accelerated compression backends.

    Implementations are thread-safe. The batch calls
    :meth:`compress_blocks` / :meth:`decompress_blocks` are the ones the serde
    uses, so a backend can keep every block of a call in flight at once.
    """

    @property
    @abc.abstractmethod
    def codec(self) -> str:
        """Name of the block format this backend writes and reads.

        It is recorded in every container header (at most 8 ASCII bytes), and
        a backend only decodes blocks whose header names its own codec.
        Backends that read each other's blocks return the same name.
        """
        raise NotImplementedError

    @property
    def lossy_bits(self) -> int:
        """Low bits per element dropped before compression; 0 if lossless.

        Recorded in every container header, so a reader can tell whether the
        data it decodes was truncated.
        """
        return 0

    @abc.abstractmethod
    def compress(self, src: memoryview, dst: memoryview) -> int:
        """Compress src into dst.

        Args:
            src: Source data (read-only).
            dst: Pre-allocated destination buffer.

        Returns:
            Number of bytes written to dst.
        """
        raise NotImplementedError

    @abc.abstractmethod
    def decompress(self, src: memoryview, dst: memoryview) -> int:
        """Decompress src into dst.

        Args:
            src: Compressed data (read-only).
            dst: Pre-allocated destination buffer.

        Returns:
            Number of bytes written to dst.
        """
        raise NotImplementedError

    @abc.abstractmethod
    def max_compressed_length(self, src_size: int) -> int:
        """Return the worst-case compressed size for a given input size.

        Used to pre-allocate the destination buffer before compression.
        """
        raise NotImplementedError

    @property
    def max_block_size(self) -> int | None:
        """Largest input a single compress call accepts, or ``None`` if unlimited.

        The blocked container splits every group into blocks no larger than
        this, so that each block is exactly one codec call.
        """
        return None

    def compress_blocks(
        self, srcs: Sequence[memoryview], dsts: Sequence[memoryview]
    ) -> list[int]:
        """Compress a batch of blocks.

        Backends with a batch API should override this to submit all blocks in
        a single call; the default compresses them one at a time.

        Args:
            srcs: Source block views.
            dsts: Destination views, one per block, non-overlapping.

        Returns:
            The compressed size of each block, in order.
        """
        return [self.compress(s, d) for s, d in zip(srcs, dsts, strict=True)]

    def decompress_blocks(
        self, srcs: Sequence[memoryview], dsts: Sequence[memoryview]
    ) -> list[int]:
        """Decompress a batch of blocks.

        Args:
            srcs: Compressed block views.
            dsts: Destination views, one per block, non-overlapping.

        Returns:
            The decompressed size of each block, in order.
        """
        return [self.decompress(s, d) for s, d in zip(srcs, dsts, strict=True)]

    @abc.abstractmethod
    def close(self) -> None:
        """Release any resources held by the backend."""
        raise NotImplementedError


BackendFactory = Callable[[dict[str, object]], AccelCompressBackend]

_BACKEND_FACTORIES: dict[str, BackendFactory] = {}


def register_compress_backend(name: str, factory: BackendFactory) -> None:
    """Register a compression backend under a name.

    Args:
        name: Backend name, used in the serde config's ``"backend"`` field.
        factory: Callable that takes the serde's backend-specific kwargs
            (every key the serde itself does not use) and returns a backend.

    Raises:
        ValueError: If ``name`` is already registered.
    """
    if name in _BACKEND_FACTORIES:
        raise ValueError(f"Compression backend already registered: {name!r}")
    _BACKEND_FACTORIES[name] = factory


def get_registered_compress_backends() -> list[str]:
    """Return the registered compression backend names."""
    return list(_BACKEND_FACTORIES)


def create_compress_backend(
    name: str, kwargs: dict[str, object]
) -> AccelCompressBackend:
    """Build the backend registered under ``name``.

    Raises:
        ValueError: If no backend is registered under ``name``.
    """
    factory = _BACKEND_FACTORIES.get(name)
    if factory is None:
        raise ValueError(
            f"Unknown accel_kv_compress backend: {name!r}. "
            f"Registered: {sorted(_BACKEND_FACTORIES)}"
        )
    return factory(kwargs)
