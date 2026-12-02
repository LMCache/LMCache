# SPDX-License-Identifier: Apache-2.0
"""Per-request token-dropping configuration."""

# Future
from __future__ import annotations

# Standard
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from importlib.metadata import entry_points
from typing import TYPE_CHECKING, Literal, Protocol, cast

if TYPE_CHECKING:
    # Third Party
    import torch

    # First Party
    from lmcache.integration.vllm.experimental.token_drop_kv import KVReadView


def build_token_drop_algorithm(spec: TokenDropSpec) -> TokenDropAlgorithm:
    """Construct the request's selected external token-drop algorithm.

    Args:
        spec: Registered algorithm name and opaque request-local configuration.

    Returns:
        A fresh plugin implementing the selection contract.

    Raises:
        ValueError: No matching entry point or more than one match.
        ImportError: The plugin cannot be loaded.
    """
    matches = [
        entry_point
        for entry_point in entry_points(group="lmcache.token_drop_algorithms")
        if entry_point.name == spec.algorithm
    ]
    if not matches:
        raise ValueError(
            f"No token-drop algorithm plugin registered for {spec.algorithm!r}"
        )
    if len(matches) != 1:
        raise ValueError(
            f"Multiple token-drop algorithm plugins registered for {spec.algorithm!r}"
        )
    factory = cast(Callable[[dict[str, object]], TokenDropAlgorithm], matches[0].load())
    return factory(dict(spec.config))


def parse_token_drop_spec(
    request_configs: Mapping[str, object] | None,
) -> TokenDropSpec | None:
    """Return a validated per-request algorithm envelope, if present.

    Args:
        request_configs: Request-local KV transfer parameters or None.

    Returns:
        TokenDropSpec containing the plugin name and opaque configuration,
        or None if the request has not opted in.

    Raises:
        ValueError: A supplied envelope, algorithm name or config is invalid.
    """
    if not request_configs or "lmcache.token_drop" not in request_configs:
        return None

    raw = request_configs["lmcache.token_drop"]
    if not isinstance(raw, Mapping):
        raise ValueError("lmcache.token_drop must be a mapping")

    unknown = set(raw) - {"algorithm", "config"}
    if unknown:
        raise ValueError(
            f"Unsupported lmcache.token_drop keys: {sorted(unknown, key=str)}"
        )

    algorithm = raw.get("algorithm")
    if not isinstance(algorithm, str) or not algorithm:
        raise ValueError("lmcache.token_drop.algorithm must be a non-empty string")

    config = raw.get("config")
    if not isinstance(config, Mapping):
        raise ValueError("lmcache.token_drop.config must be a mapping")

    return TokenDropSpec(algorithm=algorithm, config=dict(config))


class TokenDropAlgorithm(Protocol):
    """Request-local selection contract implemented by external token-dropping plugins.

    The worker owns native KV mutation. A plugin owns only its observation
    history and returns positions in the current resident sequence.
    """

    def should_observe_token_queries(
        self, phase: Literal["prefill", "decode"], decoded_tokens_before_step: int
    ) -> int:
        """Return the number of trailing Q tokens to observe in this step.

        Args:
            phase: Current request phase.
            decoded_tokens_before_step: Logical decoded tokens before this step.

        Returns:
            Nonnegative requested observation count, capped by the worker at
            the scheduled token count.
        """
        ...

    def observe_token_queries(self, layer_queries: Mapping[str, torch.Tensor]) -> None:
        """Consume complete post-RoPE Q observations for this request.

        Args:
            layer_queries: Layer name to observed Q tensor; borrow for this call
                only. Copy any data retained by the plugin.
        """
        ...

    def should_compact_kv(
        self,
        phase: Literal["prefill", "decode"],
        resident_kv_tokens: int,
        decoded_tokens_before_step: int,
    ) -> bool:
        """Decide whether to select retained positions for this step.

        Args:
            phase: Current request phase.
            resident_kv_tokens: Absolute physical KV length after allocation.
            decoded_tokens_before_step: Logical decoded tokens before this step.

        Returns:
            Whether to run selection after the scheduled forward.
        """
        ...

    def select_kept_token_positions(
        self, kv_by_layer: Mapping[str, KVReadView]
    ) -> Mapping[str, torch.Tensor]:
        """Select positions without mutating native KV.

        Args:
            kv_by_layer: Borrowed selection-only KV views keyed by layer name.

        Returns:
            One integer [kept_tokens, kv_heads] tensor per layer, with equal
            retained counts and in-range resident indices on the KV device.
        """
        ...


@dataclass(frozen=True)
class TokenDropSpec:
    """The algorithm and its opaque request-local configuration."""

    algorithm: str
    config: Mapping[str, object]


@dataclass
class LMCacheMPTokenDropRequestState:
    """Scheduler-provided request data; the worker assigns its batch row."""

    request_id: str
    algorithm: str
    config: dict[str, object]
    resident_kv_tokens: int
    physical_block_ids: list[int] | None
    # The worker uses this with token counts to decide when to observe queries
    # and compact KV.
    phase: Literal["prefill", "decode"]
    num_decoded_tokens: int
    num_new_tokens: int
    worker_row: int = -1
