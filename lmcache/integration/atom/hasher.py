# SPDX-License-Identifier: Apache-2.0
"""The chunk hasher LMCache hands to ATOM's scheduler.

The external-connector API keeps the chunk-hash chain on the scheduler: ATOM
asks the backend for a hasher, computes each chunk once, caches it on the
sequence and sends the slice it is transferring. The hasher therefore names its
scheme and chunk size so the backend can compare them at handshake; the server
itself does not check the scheme.
"""

# Future
from __future__ import annotations

# Standard
from collections.abc import Sequence
from typing import Any, Protocol, runtime_checkable

# First Party
from lmcache.v1.client.chunk_hashes import lmcache_chunk_hashes

DEFAULT_HASH_ALGORITHM = "blake3"


@runtime_checkable
class ChunkHasher(Protocol):
    """Chunk-hash chain the backend provides to the scheduler."""

    scheme: str
    """Hash scheme identifier the backend compares at handshake."""

    chunk_tokens: int
    """Tokens per chunk this hasher expects."""

    def chain(
        self,
        tokens: Sequence[int],
        start_chunk: int,
        prev: bytes | None,
    ) -> bytes:
        """Return one 32-byte hash per complete chunk in ``tokens``."""
        ...


class TokenChainHasher(ChunkHasher):
    """LMCache's chunk hasher, over the same hashing the server uses.

    Args:
        chunk_size: Tokens per chunk; required, because it must match the
            server's chunking.
        hash_algorithm: Only ``blake3`` is supported; the server's chain is
            blake3-only.
    """

    def __init__(
        self, chunk_size: int, hash_algorithm: str = DEFAULT_HASH_ALGORITHM
    ) -> None:
        if chunk_size < 1:
            raise ValueError(f"chunk_size must be >= 1, got {chunk_size}")
        if hash_algorithm != DEFAULT_HASH_ALGORITHM:
            raise ValueError(
                f"Only {DEFAULT_HASH_ALGORITHM!r} is supported, got {hash_algorithm!r}"
            )
        self.chunk_tokens = chunk_size
        self.scheme = f"lmcache-{DEFAULT_HASH_ALGORITHM}-{chunk_size}-v1"

    def chain(
        self,
        tokens: Sequence[int],
        start_chunk: int = 0,
        prev: bytes | None = None,
    ) -> bytes:
        """Return one hash per complete chunk, chained on ``prev``.

        Args:
            tokens: One or more complete chunks, in order.
            start_chunk: Chunk index the first hash belongs to; informational,
                the roll comes from ``prev``.
            prev: Previous chunk's hash, or ``None`` for the first chunk.

        Returns:
            ``32 * (len(tokens) / chunk_tokens)`` bytes.

        Raises:
            ValueError: If ``tokens`` is not a whole number of chunks, which
                would make the chain disagree with the server.
        """
        if len(tokens) % self.chunk_tokens:
            raise ValueError(
                f"chunk has {len(tokens)} tokens, expected a multiple of "
                f"{self.chunk_tokens}"
            )
        del start_chunk
        return lmcache_chunk_hashes(list(tokens), self.chunk_tokens, prev)

    def stats(self) -> dict[str, Any]:
        """Return the hasher's identity, for the backend's stats report."""
        return {
            "scheme": self.scheme,
            "chunk_tokens": self.chunk_tokens,
            "hash_algorithm": DEFAULT_HASH_ALGORITHM,
        }


__all__ = ["ChunkHasher", "TokenChainHasher"]
