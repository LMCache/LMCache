# SPDX-License-Identifier: Apache-2.0
"""Opt-in KeyWi directional logit certificates (arXiv:2612.31856, §3.2–3.3).

Load explicitly with
``--server-module '{"module_path":"lmcache.v1.multiprocess.plugin_modules.keywi"}'``.

For small probes, send the JSON tensors keys, reconstructed and queries
(optionally prefill) to the keywi.certify server-module method. MP modules
can instead prepare a witness once and certify successive device queries.
Only the caller decides whether to restore keys. No cache data is retained
by the server module or sent to a new HTTP endpoint.
"""

# Future
from __future__ import annotations

# Standard
from dataclasses import dataclass
from typing import Literal
import math
import threading

# Third Party
from pydantic import ConfigDict, Field
from pydantic.dataclasses import dataclass as validated_dataclass
import msgspec
import torch

# First Party
from lmcache.v1.multiprocess.engine_context import MPCacheServerContext
from lmcache.v1.multiprocess.engine_module import (
    DiscoverableModule,
    EngineModule,
    ModuleBuildContext,
)
from lmcache.v1.multiprocess.ext_server_module import server_module_handler

_Queries = list[list[list[list[float]]]]
_Keys = list[_Queries]


def _group_queries(
    queries: torch.Tensor,
    coefficients: torch.Tensor,
    head_dim: int,
    window: int | None = None,
) -> torch.Tensor:
    """Pool contiguous query heads sharing each KV head without repeating keys.

    Args:
        queries: Current or calibration queries of shape [B, Hq, Q, D].
        coefficients: Keys or retained coefficients [B, N, Hkv, T, rank].
        head_dim: Original key dimension D.
        window: If provided, use the last window positions of each head.

    Returns:
        Query vectors grouped as [B, Hkv, (Hq / Hkv) * Q, D].

    Raises:
        ValueError: The query shape, dtype or device is incompatible.
    """
    batch, _, heads, _, _ = coefficients.shape
    if (
        queries.ndim != 4
        or 0 in queries.shape
        or queries.size(0) != batch
        or queries.size(1) % heads
        or queries.size(-1) != head_dim
        or not queries.is_floating_point()
        or queries.device != coefficients.device
    ):
        raise ValueError("expected compatible [batch, query heads, positions, dim]")
    if window is not None:
        queries = queries[:, :, -window:]
    return queries.reshape(batch, heads, -1, head_dim).double()


def _split(
    vectors: torch.Tensor, indices: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Split vectors into retained coefficients and an omitted L2 norm.

    Args:
        vectors: Key residuals or grouped queries with coordinates last.
        indices: Retained axes broadcastable over the batch and head axes.

    Returns:
        Signed coefficients and a norm per vector. Explicitly zeroing the
        selected axes avoids cancellation from subtracting squared norms.
    """
    axes = indices.unsqueeze(-2).expand(*vectors.shape[:-1], -1)
    return vectors.gather(-1, axes), torch.linalg.vector_norm(
        vectors.scatter(-1, axes, 0.0), dim=-1
    )


class _Probe(msgspec.Struct, forbid_unknown_fields=True):
    """Small, CPU-only calibration request for the server-module envelope."""

    keys: _Keys
    reconstructed: _Keys
    queries: _Queries
    prefill: _Queries | None = None


@validated_dataclass(
    frozen=True, config=ConfigDict(strict=True, extra="forbid", allow_inf_nan=False)
)
class _KeyWiConfig:
    """Explicit loading enables the module unless disabled in the spec.

    The calibration window and rank only affect compact witnesses. The
    request policy marks every block for fallback if any block exceeds epsilon.
    """

    epsilon: float = Field(default=0.05, ge=0)
    calibration_window: int = Field(default=128, gt=0)
    rank: int = Field(default=8, gt=0)
    fallback_policy: Literal["block", "request"] = "block"
    enabled: bool = True


@dataclass(frozen=True)
class _Projection:
    """Retained coordinates per KV head and two L2 bounds per key."""

    indices: torch.Tensor
    rounding: torch.Tensor
    omitted: torch.Tensor


@dataclass(frozen=True)
class _Witness:
    """Caller-owned signed residuals, optionally projected to selected axes."""

    coefficients: torch.Tensor
    head_dim: int
    projection: _Projection | None


@dataclass(frozen=True)
class _Certificate:
    """Block mask [B, N] and signed extrema and magnitude [B, N, Hq]."""

    certified: torch.Tensor
    signed_min: torch.Tensor
    signed_max: torch.Tensor
    max_abs: torch.Tensor

    @property
    def decisions(self) -> list[list[str]]:
        """Return one named compression decision per batch item and block."""
        return [
            ["CERTIFIED_COMPRESSED" if ok else "FALLBACK_FULL_PRECISION" for ok in row]
            for row in self.certified.tolist()
        ]


class _KeyWiModule(DiscoverableModule, EngineModule):
    """Directional logit certification for the MP server-module SDK."""

    module_name = "keywi"

    def __init__(self, ctx: MPCacheServerContext, config: _KeyWiConfig) -> None:
        self._ctx = ctx
        self._config = config
        # Only lifecycle and aggregates are shared across concurrent RPCs.
        self._lock = threading.Lock()
        self._closed = False
        self._total = 0
        self._fallbacks = 0
        self._peak = 0.0

    @classmethod
    def create(cls, build_ctx: ModuleBuildContext) -> _KeyWiModule | None:
        """Validate the server-module spec and start the module unless disabled.

        Args:
            build_ctx: MP assembly context and module-specific JSON settings.

        Returns:
            A running module, or None when explicitly disabled.

        Raises:
            ValueError: Invalid settings or unknown configuration fields.
        """
        config = _KeyWiConfig(**build_ctx.config_for(cls))
        return cls(build_ctx.engine_context, config) if config.enabled else None

    @property
    def context(self) -> MPCacheServerContext:
        """Return the shared MP context."""
        return self._ctx

    @torch.no_grad()
    def prepare(
        self,
        keys: torch.Tensor,
        reconstructed: torch.Tensor,
        prefill: torch.Tensor | None = None,
    ) -> _Witness:
        """Encode post-RoPE key residuals while original keys are available.

        Args:
            keys: Floating keys [batch, blocks, KV heads, tokens, head dim].
            reconstructed: Decoded keys of the same shape and device.
            prefill: Optional [batch, query heads, positions, head dim] queries.
                Use the latest calibration window to select the highest-energy
                coordinates per KV head, breaking ties by lower coordinate.

        Returns:
            Full residuals or a compact FP16 witness with separate rounding
            and omitted-component bounds. The caller owns its lifetime.

        Raises:
            ValueError: Invalid tensor shapes, devices or data types.
            RuntimeError: The module is closed.
        """
        with self._lock:
            self._check_open()
        if (
            keys.ndim != 5
            or 0 in keys.shape
            or reconstructed.shape != keys.shape
            or not keys.is_floating_point()
            or not reconstructed.is_floating_point()
            or keys.device != reconstructed.device
        ):
            raise ValueError(
                "expected matching floating [batch, blocks, KV heads, tokens, dim]"
            )
        # Promote before subtracting. Double contractions also avoid TF32 and
        # ambient autocast changing decisions close to the threshold.
        residual = keys.double() - reconstructed.double()
        dim = keys.size(-1)
        if prefill is None:
            return _Witness(residual, dim, None)

        pooled = _group_queries(prefill, keys, dim, self._config.calibration_window)
        energy = pooled.square().mean(-2)
        if not torch.isfinite(energy).all():
            raise ValueError("non-finite calibration energy")
        indices = energy.argsort(descending=True, stable=True)[..., : self._config.rank]
        selected, omitted = _split(residual, indices.unsqueeze(1))
        # Saturation, like ordinary FP16 rounding, is covered by the error norm.
        limit = torch.finfo(torch.float16).max
        stored = selected.clamp(-limit, limit).half()
        rounding = torch.linalg.vector_norm(selected - stored.double(), dim=-1)
        return _Witness(stored, dim, _Projection(indices, rounding, omitted))

    @torch.no_grad()
    def certify(self, witness: _Witness, queries: torch.Tensor) -> _Certificate:
        """Check all current query directions against a prepared witness.

        Args:
            witness: Output of prepare, reusable across reads.
            queries: Floating [batch, query heads, directions, head dim] on
                the witness device. Each contiguous group shares a KV head.
                Supply pre-scaled queries for scaled dot-product logits.

        Returns:
            Signed interval extrema per query head and a decision per block.
            All absolute endpoints must be at most epsilon for certification.

        Raises:
            ValueError: Incompatible queries or non-finite bounds.
            RuntimeError: The module is closed.
        """
        with self._lock:
            self._check_open()
        coefficients = witness.coefficients
        grouped = _group_queries(queries, coefficients, witness.head_dim)
        projection = witness.projection
        shape = (*coefficients.shape[:2], queries.size(1), -1)
        transposed = coefficients.double().transpose(-1, -2)
        if projection is None:
            scores = grouped.unsqueeze(1) @ transposed
            lower, upper = torch.aminmax(scores.reshape(shape), dim=-1)
        else:
            selected, tail = _split(grouped, projection.indices)
            center = selected.unsqueeze(1) @ transposed
            # Eq. (3), identity dictionary. A query in the retained span
            # incurs no penalty for residual energy outside that span.
            norm = torch.linalg.vector_norm(selected, dim=-1)
            rounding = norm[:, None, :, :, None] * projection.rounding.unsqueeze(-2)
            omitted = tail[:, None, :, :, None] * projection.omitted.unsqueeze(-2)
            radius = rounding + omitted
            lower = (center - radius).reshape(shape).amin(-1)
            upper = (center + radius).reshape(shape).amax(-1)
        max_abs = torch.maximum(lower.abs(), upper.abs())
        certified = max_abs.amax(-1) <= self._config.epsilon
        if self._config.fallback_policy == "request":
            certified = certified.all().expand_as(certified)

        # Transfer only two scalars to the host for the MP status snapshot.
        peak, accepted = torch.stack((max_abs.amax(), certified.sum())).tolist()
        if not math.isfinite(peak):
            raise ValueError("non-finite directional bound")
        with self._lock:
            self._check_open()
            self._total += certified.numel()
            self._fallbacks += certified.numel() - int(accepted)
            self._peak = max(self._peak, peak)
        return _Certificate(certified, lower, upper, max_abs)

    @server_module_handler("keywi.certify")
    def certify_request(self, payload: bytes) -> bytes:
        """Evaluate a small CPU probe through the existing extension envelope.

        Args:
            payload: JSON arrays as in prepare and certify, limited to 1 MiB
                and at most 1,048,576 query-key pairs.

        Returns:
            JSON decisions, signed_min, signed_max and max_abs arrays.

        Raises:
            ValueError: Invalid, oversized or incompatible input.
            RuntimeError: The module is closed.
        """
        if len(payload) > 1 << 20:
            raise ValueError("KeyWi probe exceeds 1 MiB")
        request = msgspec.json.decode(payload, type=_Probe)
        keys = torch.tensor(request.keys, dtype=torch.float64, device="cpu")
        reconstructed = torch.tensor(
            request.reconstructed, dtype=torch.float64, device="cpu"
        )
        queries = torch.tensor(request.queries, dtype=torch.float64, device="cpu")
        prefill = (
            torch.tensor(request.prefill, dtype=torch.float64, device="cpu")
            if request.prefill is not None
            else None
        )
        witness = self.prepare(keys, reconstructed, prefill)
        # A small wire request can still describe a very large Cartesian product.
        if queries.numel() // witness.head_dim * keys.size(1) * keys.size(3) > 1 << 20:
            raise ValueError("too many query-key pairs for a KeyWi probe")
        result = self.certify(witness, queries)
        return msgspec.json.encode(
            {
                "decisions": result.decisions,
                "signed_min": result.signed_min.tolist(),
                "signed_max": result.signed_max.tolist(),
                "max_abs": result.max_abs.tolist(),
            }
        )

    def report_status(self) -> dict[str, dict[str, int | float]]:
        """Snapshot cumulative block counts, certified ratio and peak bound."""
        with self._lock:
            return {
                self.module_name: {
                    "is_healthy": not self._closed,
                    "total_blocks": self._total,
                    "certified_block_ratio": (
                        (self._total - self._fallbacks) / self._total
                        if self._total
                        else 0.0
                    ),
                    "fallback_count": self._fallbacks,
                    "max_observed_directional_residual": self._peak,
                }
            }

    def close(self) -> None:
        """Stop accepting work idempotently, leaving the shared context alone."""
        with self._lock:
            self._closed = True

    def _check_open(self) -> None:
        """Require an active module while holding the lifecycle lock."""
        if self._closed:
            raise RuntimeError("KeyWi module is closed")
