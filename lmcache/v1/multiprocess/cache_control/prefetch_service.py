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
from lmcache.v1.common.attn_window import AttnWindowDesc
from lmcache.v1.distributed.api import (
    FULL_ATTENTION_WINDOW_CHUNKS,
    MemoryLayoutDesc,
    ObjectKey,
    ShardReplicationDesc,
    Tier,
    ipc_key_to_grouped_object_keys,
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
        engine_id: str | None = None,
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
        engine_id, group_layout_descs, attn_desc, shard_replication_desc = (
            self._registered_descs(model_name, world_size, engine_id)
        )
        registry = self._engine.context.layout_desc_registry
        try:
            chunk_hashes = hash_token_ids(
                registry.get_token_hasher(model_name, world_size, engine_id), token_ids
            )
            if not chunk_hashes:
                return {"chunks": 0, "status": "noop"}
            key_groups = ipc_key_to_grouped_object_keys(
                lookup_ipc_key(
                    model_name, world_size, cache_salt, tags=tags, engine_id=engine_id
                ),
                chunk_hashes,
                list(range(attn_desc.num_object_groups)),
                group_layout_descs,
                attn_desc,
                shard_replication_desc,
            )
        except ValueError as exc:
            raise InvalidRequest(str(exc)) from None
        request_id = self._jobs.submit(self._engine.storage_manager, key_groups)
        return {
            "request_id": request_id,
            "chunks": len(chunk_hashes),
            "status": "submitted",
        }

    def submit_keys(
        self,
        keys: list[ObjectKey],
        source_tier: Tier,
        target_tier: Tier,
        *,
        engine_id: str | None = None,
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
            engine_id: Optional engine group for the layout selection.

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
        except ValueError as exc:
            raise InvalidRequest(str(exc)) from None
        engine_id, group_layout_descs, attn_desc, shard_replication_desc = (
            self._registered_descs(
                chunks_to_warm.model_name, chunks_to_warm.world_size, engine_id
            )
        )
        try:
            key_groups = ipc_key_to_grouped_object_keys(
                lookup_ipc_key(
                    chunks_to_warm.model_name,
                    chunks_to_warm.world_size,
                    chunks_to_warm.cache_salt,
                    tags=chunks_to_warm.tags,
                    engine_id=engine_id,
                ),
                chunks_to_warm.chunk_hashes,
                list(range(attn_desc.num_object_groups)),
                group_layout_descs,
                attn_desc,
                shard_replication_desc,
            )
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

    def _registered_descs(
        self, model_name: str, world_size: int, engine_id: str | None
    ) -> tuple[
        str | None, dict[int, MemoryLayoutDesc], AttnWindowDesc, ShardReplicationDesc
    ]:
        """Read the layouts, attention windows and shard replication the model
        registered on this node.

        Raises:
            Unavailable: no layout registered for the model.
        """
        registry = self._engine.context.layout_desc_registry
        # Every object group the model registered, each with its own layout
        # and attention window -- the same rows the lookup path submits. One
        # layout for group 0 would warm a fraction of each chunk under
        # --separate-object-groups and report success.
        unregistered = Unavailable(
            f"no layout registered for model_name={model_name!r} "
            f"world_size={world_size}; the model has not allocated "
            f"KV cache on this node yet"
        )
        group_layout_descs = registry.find_group_layout_descs(
            model_name, world_size, engine_id
        )
        if group_layout_descs is None and engine_id is None:
            candidates = registry.list_engine_ids(model_name, world_size)
            if len(candidates) > 1:
                raise InvalidRequest("Multiple engine layouts match; specify engine_id")
            if candidates:
                (engine_id,) = candidates
                group_layout_descs = registry.find_group_layout_descs(
                    model_name, world_size, engine_id
                )
        if not group_layout_descs:
            raise unregistered
        try:
            attn_desc = registry.find_attn_desc(model_name, world_size, engine_id)
            shard_replication_desc = registry.find_shard_replication_desc(
                model_name, world_size, engine_id
            )
        except ValueError:
            # Unregistered between the two reads: the same answer, not a
            # malformed request.
            raise unregistered from None
        return engine_id, group_layout_descs, attn_desc, shard_replication_desc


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
