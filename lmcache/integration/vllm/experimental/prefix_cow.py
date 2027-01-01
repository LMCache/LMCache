# SPDX-License-Identifier: Apache-2.0
"""Private selection on restored SDK KV and file-backed CPU snapshots."""

# Standard
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Protocol
import hashlib
import math
import mmap
import os

# Third Party
import torch

# First Party
from lmcache.integration.vllm.experimental.prefix_integrity import PIAReport
from lmcache.integration.vllm.experimental.prefix_policy import (
    PrefixRoute,
    prefix_route,
)
from lmcache.v1.common.cache_kind import LMCacheSDKCacheKind


class _DenseReader(Protocol):
    """Read-only operations required to fork a complete dense prefix."""

    @property
    def kind(self) -> LMCacheSDKCacheKind: ...

    @property
    def chunk_size(self) -> int: ...

    def retrieve(
        self,
        tokens: Sequence[int],
        cache_salt: str,
        *,
        request_configs: dict[str, object],
    ) -> tuple[torch.Tensor, object | None] | None: ...


@dataclass(frozen=True)
class PrivateKV:
    """Owned packed SDK tensor, original per-head positions and logical length."""

    kv: torch.Tensor
    positions: torch.Tensor
    logical_length: int


def select_private_kv(dense: torch.Tensor, positions: torch.Tensor) -> PrivateKV:
    """Gather independent K and V rows while preserving logical positions.

    Args:
        dense: SDK KV [2, layers, tokens, flattened heads] on CPU or device.
        positions: Increasing int64 [layers, kept, heads] on the same device.

    Returns:
        Fresh packed KV and a private copy of the selection. Index validation
        synchronizes the device, so use this outside the serving hot path.

    Raises:
        ValueError: Invalid shape, dtype, order, device or position bounds.
    """
    if (
        dense.ndim != 4
        or dense.shape[0] != 2
        or not dense.numel()
        or positions.ndim != 3
        or positions.dtype != torch.long
        or positions.device != dense.device
        or not positions.numel()
    ):
        raise ValueError("Expected SDK KV and int64 [layers, kept, heads] positions")
    layers, kept, heads = positions.shape
    _, n_layers, tokens, width = dense.shape
    if layers != n_layers or kept > tokens or width % heads:
        raise ValueError("Incompatible selection shape")
    if (
        (positions < 0).any()
        or (positions >= tokens).any()
        or (positions[:, 1:] <= positions[:, :-1]).any()
    ):
        raise ValueError("Positions must increase within each layer and head")
    dim = width // heads
    index = positions.unsqueeze(-1).expand(2, layers, kept, heads, dim)
    source = dense.detach().reshape(2, layers, tokens, heads, dim)
    packed = torch.gather(source, 2, index).reshape(2, layers, kept, width)
    return PrivateKV(packed, positions.clone(), tokens)


def copy_selected_pages(
    cache: torch.Tensor,
    source: torch.Tensor,
    destination: torch.Tensor,
    positions: torch.Tensor,
) -> None:
    """Copy selected NHD entries into caller-owned, disjoint private blocks.

    Args:
        cache: Contiguous [blocks, 2, block_size, kv_heads, head_dim] layer.
        source: Original logical-to-physical slot vector, pinned until completion.
        destination: Exclusive private slots, one per packed token.
        positions: Increasing [kept, kv_heads] indices into source. All indices
            must be int64 tensors on the cache device.

    Raises:
        ValueError: Bad geometry, index range, ordering or page alias.

    Validation can synchronize. Keep the destination unpublished until all
    layers and stream events succeed. Discard it on asynchronous failure.
    """
    if (
        cache.ndim != 5
        or cache.shape[1] != 2
        or not cache.is_contiguous()
        or not cache.numel()
        or source.ndim != 1
        or destination.ndim != 1
        or positions.shape != (destination.numel(), cache.shape[3])
        or not destination.numel()
        or not source.numel()
        or any(
            t.device != cache.device or t.dtype != torch.long
            for t in (source, destination, positions)
        )
    ):
        raise ValueError("Invalid paged KV geometry or indices")
    size = cache.shape[2]
    capacity = cache.shape[0] * size
    slots = torch.cat((source, destination))
    if (
        (slots < 0).any()
        or (slots >= capacity).any()
        or destination.unique().numel() != destination.numel()
        or torch.isin(destination // size, source // size).any()
        or (positions < 0).any()
        or (positions >= source.numel()).any()
        or (positions[1:] <= positions[:-1]).any()
    ):
        raise ValueError("Invalid slot, overlapping pages or invalid selection")
    selected = source[positions]
    heads = torch.arange(cache.shape[3], device=cache.device)
    cache[destination[:, None] // size, :, destination[:, None] % size, heads] = cache[
        selected // size, :, selected % size, heads
    ]


def retrieve_private_kv(
    report: PIAReport,
    reader: _DenseReader,
    tokens: Sequence[int],
    cache_salt: str,
    configs: Mapping[str, object],
    positions: torch.Tensor,
) -> PrivateKV | None:
    """Retrieve full dense KV through the offline SDK and privately select rows.

    Args:
        report: Operator-pinned scheduler report.
        reader: Idle SDK KV context for the matching dense model.
        tokens: Complete, chunk-aligned prefix IDs.
        cache_salt: Isolation salt used by the dense producer.
        configs: Request selector plus trusted writer identity tags.
        positions: Per-head indices as in select_private_kv.

    Returns:
        A private branch, or None on denial, miss or short retrieval.

    Raises:
        ValueError: Invalid geometry, cache kind or recurrent state.
        LMCacheSDKError: The SDK failed during retrieval.
    """
    if prefix_route(report, configs) is not PrefixRoute.RESTORE_ONLY:
        return None
    if reader.kind is not LMCacheSDKCacheKind.KV:
        raise ValueError("Expected an SDK KV context")
    if not tokens or len(tokens) % reader.chunk_size:
        raise ValueError("Expected a complete, chunk-aligned prefix")
    tags = {k: v for k, v in configs.items() if k.startswith("lmcache.tag.")}
    tags["lmcache.tag.pia_base"] = report.digest
    result = reader.retrieve(tokens, cache_salt, request_configs=tags)
    if result is None:
        return None
    dense, state = result
    if state is not None:
        raise ValueError("Cannot branch recurrent state")
    if dense.shape[2] != len(tokens):
        return None
    return select_private_kv(dense, positions)


@dataclass(frozen=True)
class DenseSnapshot:
    """Descriptor for a trusted, write-once local CPU fixture."""

    path: Path
    shape: tuple[int, ...]
    dtype: torch.dtype
    sha256: str

    @classmethod
    def publish(cls, path: Path, dense: torch.Tensor) -> "DenseSnapshot":
        """Atomically publish a fully materialized SDK CPU tensor once.

        Args:
            path: New file in a trusted existing directory.
            dense: Stable, completed CPU tensor [2, layers, tokens, width].

        Returns:
            Snapshot descriptor with a digest of the raw bytes.

        Raises:
            ValueError: Invalid tensor.
            OSError: Publication failed, including an existing destination.
        """
        if (
            dense.device.type != "cpu"
            or dense.ndim != 4
            or dense.shape[0] != 2
            or not dense.numel()
        ):
            raise ValueError("Expected nonempty CPU SDK KV")
        # A byte view also supports bfloat16 without converting the payload.
        data = memoryview(dense.detach().contiguous().view(torch.uint8).numpy()).cast(
            "B"
        )
        with NamedTemporaryFile(dir=path.parent) as staged:
            staged.write(data)
            staged.flush()
            os.fsync(staged.fileno())
            os.link(staged.name, path)
        return cls(
            path, tuple(dense.shape), dense.dtype, hashlib.sha256(data).hexdigest()
        )

    def fork(self) -> torch.Tensor:
        """Return a writable private CPU mapping of this snapshot.

        Each call verifies the file digest and does not modify the base.
        Keep the file immutable while branches are live.

        Raises:
            ValueError: Wrong file size or digest.
            OSError: Cannot open or map the file.
        """
        size = math.prod(self.shape) * self.dtype.itemsize
        with self.path.open("rb") as source:
            if os.fstat(source.fileno()).st_size != size:
                raise ValueError("Snapshot size mismatch")
            mapping = mmap.mmap(source.fileno(), size, access=mmap.ACCESS_COPY)
        if hashlib.sha256(mapping).hexdigest() != self.sha256:
            mapping.close()
            raise ValueError("Snapshot digest mismatch")
        # frombuffer retains a reference to the mapping for the tensor lifetime.
        return torch.frombuffer(mapping, dtype=self.dtype).reshape(self.shape)
