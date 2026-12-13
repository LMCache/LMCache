# SPDX-License-Identifier: Apache-2.0
"""Node-local warm-prefetch operations (submit + status).

:class:`PrefetchService` resolves a token sequence, or chunks named by key, to
per-rank keys and submits
a **warm** load (retained, unlocked) from L2 into L1, returning a ``request_id``
the caller polls. It validates its own inputs and raises transport-agnostic
domain errors (see :mod:`cache_control.errors`); the HTTP layer maps those to
status codes. It owns the node's :class:`WarmPrefetchJobs` table.
"""

# Standard
from collections.abc import Mapping
from dataclasses import replace
from typing import Any

# First Party
from lmcache.v1.common.custom_types import IPCCacheServerKey
from lmcache.v1.distributed.api import (
    FULL_ATTENTION_WINDOW_CHUNKS,
    ObjectKey,
    Tier,
)
from lmcache.v1.multiprocess.cache_control.errors import (
    InvalidRequest,
    NotFound,
    Unavailable,
)
from lmcache.v1.multiprocess.cache_control.key_resolver import (
    hash_token_ids,
    lookup_ipc_key,
    named_chunks_of_keys,
)
from lmcache.v1.multiprocess.engine_context import PrefetchLayout
from lmcache.v1.multiprocess.warm_prefetch import (
    COMPLETED,
    UNKNOWN,
    WarmPrefetchJobs,
)

# Warm prefetch loads from L2 into L1; other directions are rejected.
_SOURCE_TIER = Tier.L2
_TARGET_TIER = Tier.L1


class PrefetchService:
    """Submit and poll warm prefetches on one node.

    Args:
        engine: The node's cache engine (resolves tokens and runs the load).
    """

    def __init__(self, engine: Any) -> None:
        self._engine = engine
        self._jobs = WarmPrefetchJobs()

    def submit(
        self,
        model_name: str,
        world_size: int,
        token_ids: list[int],
        cache_salt: str,
        source_tier: Tier,
        target_tier: Tier,
        *,
        tags: Mapping[str, str] | None = None,
    ) -> dict[str, object]:
        """Submit a warm prefetch of a token sequence's chunks from L2 into L1.

        Returns:
            ``{"request_id", "chunks", "status": "submitted"}``, or
            ``{"chunks": 0, "status": "noop"}`` for a sub-chunk sequence.

        Raises:
            InvalidRequest: unsupported direction, token cap exceeded, or an
                invalid key field.
            Unavailable: no layout registered for the model (not on this node).
        """
        _check_direction(source_tier, target_tier)
        try:
            hasher, resolve_keys = self._resolve_layout(
                lookup_ipc_key(model_name, world_size, cache_salt, tags=tags)
            )
            chunk_hashes = hash_token_ids(hasher, token_ids)
            if not chunk_hashes:
                return {"chunks": 0, "status": "noop"}
            key_groups = resolve_keys(chunk_hashes)
        except ValueError as exc:
            raise InvalidRequest(str(exc)) from None
        request_id = self._jobs.submit(self._engine.storage_manager, key_groups)
        return {
            "request_id": request_id,
            "chunks": len(chunk_hashes),
            "status": "submitted",
        }

    def submit_keys(
        self, keys: list[ObjectKey], source_tier: Tier, target_tier: Tier
    ) -> dict[str, object]:
        """Submit a warm prefetch of the chunks ``keys`` name, from L2 into L1.

        A key names its chunk: the chunk is warmed in every object group and
        rank, whichever group and rank the key carries, so a caller holding
        one key per chunk (from the directory, say) warms the whole chunk.
        The named chunks need not be a contiguous prefix -- this reaches a
        chunk in the middle of a prompt without its prefix chunks.

        Args:
            keys: Keys naming the chunks, in the order to load them. They
                must agree on model, world size, cache salt and tags.
            source_tier: Tier to load from (only ``l2``).
            target_tier: Tier to load into (only ``l1``).

        Returns:
            ``{"request_id", "chunks", "status": "submitted"}``.

        Raises:
            InvalidRequest: unsupported direction, keys that disagree on
                model, world size, cache salt or tags, keys whose ``kv_rank``
                packs no world size, or a registered group without a layout.
            Unavailable: no layout registered for the model (not on this node).
        """
        _check_direction(source_tier, target_tier)
        try:
            chunks_to_warm = named_chunks_of_keys(keys)
            _, resolve_keys = self._resolve_layout(
                lookup_ipc_key(
                    chunks_to_warm.model_name,
                    chunks_to_warm.world_size,
                    chunks_to_warm.cache_salt,
                    tags=chunks_to_warm.tags,
                )
            )
            key_groups = resolve_keys(chunks_to_warm.chunk_hashes)
        except ValueError as exc:
            raise InvalidRequest(str(exc)) from None
        # The named chunks need not be a contiguous prefix, so there is no
        # trailing window to keep: each must be loaded.
        key_groups = [
            replace(row, sliding_window_size=FULL_ATTENTION_WINDOW_CHUNKS)
            for row in key_groups
        ]
        request_id = self._jobs.submit(self._engine.storage_manager, key_groups)
        return {
            "request_id": request_id,
            "chunks": len(chunks_to_warm.chunk_hashes),
            "status": "submitted",
        }

    def status(self, request_id: str) -> dict[str, object]:
        """Report a job's status, finalizing it on the first completed poll.

        Returns:
            ``{"request_id", "status": "pending"}`` or ``{"request_id",
            "status": "completed", "found_keys", "total_keys"}``.

        Raises:
            NotFound: unknown id (already completed-and-consumed, or never
                submitted).
        """
        status = self._jobs.poll(self._engine.storage_manager, request_id)
        if status.state == UNKNOWN:
            raise NotFound(
                f"unknown prefetch request_id={request_id!r} "
                f"(already completed or never submitted)"
            )
        if status.state == COMPLETED:
            return {
                "request_id": request_id,
                "status": COMPLETED,
                "found_keys": status.found_keys,
                "total_keys": status.total_keys,
            }
        return {"request_id": request_id, "status": status.state}

    def _resolve_layout(self, key: IPCCacheServerKey) -> PrefetchLayout:
        registration = (
            self._engine.context.layout_desc_registry.resolve_prefetch_layout(key)
        )
        if registration is None:
            raise Unavailable(
                f"no layout registered for model_name={key.model_name!r} "
                f"world_size={key.world_size}; the model has not allocated "
                f"KV cache on this node yet"
            )
        return registration


def _check_direction(source_tier: Tier, target_tier: Tier) -> None:
    """Reject any prefetch direction but L2 -> L1.

    Raises:
        InvalidRequest: unsupported direction.
    """
    if source_tier != _SOURCE_TIER or target_tier != _TARGET_TIER:
        raise InvalidRequest(
            f"unsupported prefetch direction {source_tier.value!r}->"
            f"{target_tier.value!r}; only {_SOURCE_TIER.value!r}->"
            f"{_TARGET_TIER.value!r}"
        )
