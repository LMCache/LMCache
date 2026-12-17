# SPDX-License-Identifier: Apache-2.0
"""LMCache's engine-neutral description of a serving engine's KV cache groups.

An *engine group* is one distinct paged-block address space exposed by the
serving engine (e.g. one of vLLM's hybrid KV cache groups): block IDs are only
meaningful within a single group, and layers from different groups must never be
merged into one LMCache KV group. Engine group ids are assumed dense and
consecutive starting from 0.

LMCache's neutral KV cache spec is simply a ``list[EngineGroupInfo]`` (passed as
a ``Sequence[EngineGroupInfo]`` where only order matters). The group order is
the protocol-visible LMCache group order used by store/retrieve block IDs. An
empty list means a single non-hybrid group (the default for engines that do not
report KV cache group metadata). Engine-specific conversion belongs in the
corresponding ``lmcache.integration.<engine>`` package, not here.
"""

# Standard
from collections.abc import Mapping, Sequence
from typing import cast
import enum

# Third Party
import msgspec


class CacheCategory(str, enum.Enum):
    """Engine spec type of a KV cache group.

    ``UNKNOWN`` is the empty string, the proto3 zero value, so a peer that
    predates the field decodes to it over both msgspec and gRPC. Consumers
    must not treat ``UNKNOWN`` as attention.
    """

    UNKNOWN = ""
    ATTENTION = "attention"
    RECURRENT = "recurrent"


class StateComponentDesc(msgspec.Struct, frozen=True):
    """Where one recurrent state (e.g. Mamba ``conv`` or ``ssm``) sits in a page.

    A recurrent-state group is transferred through a synthetic attention-shaped view
    whose dtype and dims are addressing metadata only. This records the real
    dtype and shape of one state so a consumer can read its bytes directly.
    """

    byte_offset: int
    """Offset from the start of the page of one layer in one block, in bytes;
    the same for every layer and block. In a chunk tensor each layer holds its
    blocks' pages back to back, ``PartContentDesc.page_bytes`` apart."""

    byte_length: int
    """Bytes of real data, excluding alignment padding."""

    dtype_str: str
    """Torch dtype name without the ``torch.`` prefix (e.g. ``"float32"``),
    matching ``GroupLayout.dtype_str``."""

    shape: tuple[int, ...]
    """Per-block shape of the state."""


class PartContentDesc(msgspec.Struct, frozen=True):
    """What one kernel group's tensor in a chunk holds.

    Sent with ``GroupLayout`` at registration so the server knows a group's
    content even when its transfer view looks like attention K/V.
    """

    cache_category: CacheCategory = CacheCategory.UNKNOWN
    """Engine spec type of the group."""

    state_components: tuple[StateComponentDesc, ...] = ()
    """The page's states in order, for a recurrent group whose layout is known;
    empty otherwise."""

    page_bytes: int = 0
    """Bytes of one layer's page for one block in the chunk tensor, set when
    ``state_components`` is non-empty."""


class EngineGroupInfo(msgspec.Struct, frozen=True):
    """One LMCache KV group: layers of one engine group that share a copy kernel.

    Carries the layer indices and which engine group they belong to. Several
    ``EngineGroupInfo`` instances may share the same ``engine_group_id`` when
    one engine group is split by physical transfer identity (e.g. differing
    hidden dims). A ``list[EngineGroupInfo]`` is carried verbatim in the
    ``REGISTER_KV_CACHE`` IPC payload; the request transport handles
    encoding/decoding.
    """

    engine_group_id: int
    """Engine group these layers live in (one distinct paged-block address
    space). Selects which request block-id list applies. Dense from 0."""

    layer_indices: tuple[int, ...] = ()
    """Registered KV tensor indices assigned to this group."""

    tokens_per_block: int = 0
    """Logical tokens covered by one paged chunk (one engine block ID) of
    this engine group, as declared by the engine's KV cache spec
    (``kv_cache_spec.block_size`` for vLLM). ``0`` means the engine did not
    report it; consumers then fall back to the physical slot count detected
    from the registered tensors (i.e. the group is treated as
    uncompressed)."""

    sw_size_tokens: int = -1
    """Sliding window size in tokens for the layers of this group.
    ``-1`` means the layers are not sliding-window attention."""

    extra_object_group_tag: int = 0
    """Connector-private extra-group tag under ``--separate-object-groups``:
    ``0`` = a regular group; ``> 0`` = an extra group (e.g. the CacheBlend
    fused-aux pool) bucketed by tag, after the regular groups. Defaulted
    field: wire-compatible with old payloads."""

    recurrent_state: bool = False
    """Pages hold recurrent state snapshots (Mamba/GDN) rather than attention
    KV; the one-block window reflects restore semantics and blend full-window
    forcing must not widen it. Defaulted field: wire-compatible."""

    tp_replicas: int = 1
    """Number of consecutive kv ranks that hold identical copies of this
    group (one tensor-parallel group's workers): ranks
    ``[k * tp_replicas, (k + 1) * tp_replicas)`` for each ``k``. Under
    decode context parallelism those ranks hold ``dcp_shards`` token shards
    instead of full copies; each shard is keyed by the first of them holding
    it, so they store ``dcp_shards`` objects between them. ``1`` stores per
    rank. Defaulted field: wire-compatible."""

    dcp_shards: int = 1
    """Token shards the ``tp_replicas`` consecutive kv ranks are split into
    (decode context parallelism): rank ``w`` holds shard ``w % dcp_shards``,
    shared by ``tp_replicas // dcp_shards`` ranks. ``1`` without DCP.
    Defaulted field: wire-compatible."""

    cache_category: CacheCategory = CacheCategory.UNKNOWN
    """Engine spec type of this group. Unlike ``recurrent_state``, which drives
    restore semantics and is set only for Mamba groups in a cacheable mode,
    this reports the spec type alone. Defaulted field: wire-compatible."""

    state_components: tuple[StateComponentDesc, ...] = ()
    """Real layout of a recurrent group's page, in state order; empty when
    the layout is not known (see ``PartContentDesc.state_components``).
    Defaulted field: wire-compatible."""


def num_engine_groups(groups: Sequence[EngineGroupInfo]) -> int:
    """Return the number of engine groups (block-id lists per transfer request).

    Engine group ids are assumed dense and consecutive from 0.

    Args:
        groups: The LMCache KV groups, in protocol order.

    Returns:
        ``max(engine_group_id) + 1``, or ``1`` for an empty ``groups`` (single
        non-hybrid group).
    """
    if not groups:
        return 1
    return max(group.engine_group_id for group in groups) + 1


def num_engine_group_infos(groups: Sequence[EngineGroupInfo]) -> int:
    """Return the number of LMCache KV groups visible to transfer requests.

    Args:
        groups: The LMCache KV groups, in protocol order.

    Returns:
        ``len(groups)``, or ``1`` for an empty ``groups`` (single non-hybrid
        group).
    """
    if not groups:
        return 1
    return len(groups)


def is_kv_writer(groups: Sequence[EngineGroupInfo], kv_worker_id: int) -> bool:
    """Whether kv rank ``kv_worker_id`` stores at least one of ``groups``.

    The server keys a group's object by the first of every ``tp_replicas``
    consecutive ranks that holds its token shard, so rank ``w`` writes a
    group iff ``w % tp_replicas < dcp_shards``: every rank when
    ``tp_replicas == 1``. A rank that writes no group skips STORE: the server
    would resolve its request to a key another rank writes and reserve
    nothing for it.

    Args:
        groups: The registered engine group infos; empty is the single
            non-hybrid group, stored by every rank.
        kv_worker_id: This worker's kv rank within its server's world.

    Returns:
        ``True`` if this rank is the keyed rank of at least one group.
    """
    return not groups or any(
        kv_worker_id % group.tp_replicas < group.dcp_shards for group in groups
    )


def _engine_group_id_per_view(
    groups: Sequence[EngineGroupInfo],
) -> tuple[int, ...]:
    """Return, per LMCache group, the engine group it draws block IDs from.

    Args:
        groups: The LMCache KV groups, in protocol order.

    Returns:
        A tuple whose length equals the number of LMCache groups (i.e.
        :func:`num_engine_group_infos`); element ``i`` is the engine group id
        that LMCache group ``i`` reads block IDs from. ``(0,)`` for an empty
        ``groups`` (single non-hybrid group).
    """
    if not groups:
        return (0,)
    return tuple(group.engine_group_id for group in groups)


def engine_group_layer_indices(
    groups: Sequence[EngineGroupInfo],
) -> list[list[int]]:
    """Return each engine group's layer indices, ordered by engine group id.

    Several ``EngineGroupInfo`` may share one ``engine_group_id``; their
    ``layer_indices`` are unioned into that group's entry.

    Args:
        groups: The LMCache KV groups, in protocol order.

    Returns:
        One sorted ``list[int]`` of layer indices per engine group, indexed by
        engine group id (dense from 0). Empty when ``groups`` is empty (a single
        non-hybrid group with no per-group split).
    """
    if not groups:
        return []
    num_groups = max(group.engine_group_id for group in groups) + 1
    per_group: list[list[int]] = [[] for _ in range(num_groups)]
    for group in groups:
        per_group[group.engine_group_id].extend(group.layer_indices)
    return [sorted(indices) for indices in per_group]


def expand_engine_block_ids(
    groups: Sequence[EngineGroupInfo],
    engine_side_block_ids: Sequence[Sequence[int]] | Sequence[int],
) -> list[list[int]]:
    """Expand the engine-side block id list to the list per LMCache kernel group.

    The serving engine reports block IDs per engine group. LMCache transfer
    requests are indexed by LMCache KV group, so each LMCache group reuses the
    block IDs from its source engine group.

    Args:
        groups: The LMCache KV groups, in protocol order.
        engine_side_block_ids: Block IDs indexed by engine group id, i.e. one
            inner ``list[int]`` per engine group (element ``g`` is engine group
            ``g``'s block list).

    Returns:
        Block IDs re-indexed by LMCache group order: one inner list per LMCache
        group, copied from that group's source engine group.
    """
    # Back-compat: older vLLM connectors emit a flat Sequence[int] for the
    # single (non-hybrid) engine group instead of one inner list per group.
    # Normalize both shapes to a concrete list[list[int]] so downstream
    # indexing is unambiguous for both runtime and mypy.
    if not engine_side_block_ids or isinstance(engine_side_block_ids[0], int):
        per_group: Sequence[Sequence[int]] = [
            cast("Sequence[int]", engine_side_block_ids)
        ]
    else:
        per_group = cast("Sequence[Sequence[int]]", engine_side_block_ids)
    return [
        list(per_group[engine_group_id])
        for engine_group_id in _engine_group_id_per_view(groups)
    ]


def slice_block_ids_per_group(
    allocated_block_ids: Mapping[int, Sequence[int]],
    group_tokens_per_block: Sequence[int],
    start_token_idx: int,
    end_token_idx: int,
    *,
    include_unfull_chunk: bool = False,
) -> list[list[int]]:
    """Slice each engine group's block IDs for a token range.

    The range is given in tokens — the only unit shared by every engine
    group. A group whose paged chunks each cover ``tokens_per_block`` tokens
    holds one block ID per ``tokens_per_block`` tokens, so the range is
    divided by that group's ``tokens_per_block``. Example: over the same 256
    tokens, a tokens_per_block-64 group gets 4 IDs while a
    tokens_per_block-256 group gets 1.

    Args:
        allocated_block_ids: Block IDs keyed by engine group id; a missing group
            yields an empty list.
        group_tokens_per_block: Each group's tokens-per-paged-chunk, in
            engine-group order. Every value must divide both range endpoints;
            ``0`` marks a scratch group, which slices to an empty list.
        start_token_idx: Range start token index, inclusive.
        end_token_idx: Range end token index, exclusive.
        include_unfull_chunk: The range ends with an unfull chunk, so
            ``end_token_idx`` need not align: each group covers it with the
            block holding its last token.

    Returns:
        One block-ID list per engine group, in engine-group order.

    Raises:
        ValueError: If the range does not align to a group's chunk boundary.
    """
    sliced: list[list[int]] = []
    for engine_group_idx, tokens_per_block in enumerate(group_tokens_per_block):
        if tokens_per_block == 0:
            sliced.append([])
            continue
        if start_token_idx % tokens_per_block != 0 or (
            end_token_idx % tokens_per_block != 0 and not include_unfull_chunk
        ):
            raise ValueError(
                f"token range [{start_token_idx}, {end_token_idx}) does not "
                f"align to group {engine_group_idx} tokens_per_block "
                f"{tokens_per_block}"
            )
        group_block_ids = allocated_block_ids.get(engine_group_idx, [])
        sliced.append(
            list(
                group_block_ids[
                    start_token_idx // tokens_per_block : -(
                        -end_token_idx // tokens_per_block
                    )
                ]
            )
        )
    return sliced


# Sentinel ``per_layer_engine_group_idx`` value: a KV tensor tagged with it is
# excluded from every LMCache group (used for cross-layer KV-sharing layers; see
# ``create_engine_group_infos_from_vllm``).
EXCLUDED_ENGINE_GROUP = -1


def get_engine_group_indices(
    groups: Sequence[EngineGroupInfo],
    num_registered_layers: int,
) -> list[int] | None:
    """Return the engine group index for each registered KV tensor.

    Args:
        groups: The LMCache KV groups, in protocol order.
        num_registered_layers: Number of KV tensors registered with the server,
            i.e. the length of the per-layer mapping to produce.

    Returns:
        A list of length ``num_registered_layers`` mapping each registered
        tensor index to its engine group id, or ``None`` when there is no group
        metadata (empty ``groups`` or zero layers) so callers fall back to
        single-group behavior. Registered tensors not referenced by any group
        are marked with ``EXCLUDED_ENGINE_GROUP`` (cross-layer KV-sharing layers
        whose KV lives in their target owner's blocks); downstream grouping
        skips them.

    Raises:
        ValueError: If a group references a layer index outside
            ``[0, num_registered_layers)``.
    """
    if not groups or num_registered_layers == 0:
        return None

    # Default to "excluded": layers no group references are intentionally left
    # out of grouping (e.g. KV-sharing layers aliasing a target owner's cache).
    per_layer_engine_group_idx = [EXCLUDED_ENGINE_GROUP] * num_registered_layers

    for group in groups:
        for layer_idx in group.layer_indices:
            if layer_idx < 0 or layer_idx >= num_registered_layers:
                raise ValueError(
                    f"Layer index {layer_idx} is outside registered layer "
                    f"range [0, {num_registered_layers})"
                )
            per_layer_engine_group_idx[layer_idx] = group.engine_group_id

    return per_layer_engine_group_idx
