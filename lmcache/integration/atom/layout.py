# SPDX-License-Identifier: Apache-2.0
"""Convert ATOM's store layout into LMCache engine groups.

ATOM describes its KV store as named tensors plus the kernel groups that read
them; LMCache registers the same information as :class:`EngineGroupInfo`
values. The descriptor shapes here mirror ``atom/kv_transfer/offload/mp/api.py``
in the external-connector API (v1), so ATOM can hand its own objects over
unchanged and LMCache owns the conversion to its registration payload.

The input is duck-typed: any object carrying ``tensor_names``,
``engine_group_id``, ``tokens_per_block`` and the optional fields works, which
keeps LMCache testable without importing ATOM.
"""

# Future
from __future__ import annotations

# Standard
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

# First Party
from lmcache.v1.common.group_view import EngineGroupInfo


@dataclass(frozen=True)
class AtomKernelGroup:
    """One ATOM kernel group, as the external-connector API defines it.

    Attributes:
        tensor_names: Names of the tensors this group reads.
        engine_group_id: Engine group these tensors live in; dense from 0.
        tokens_per_block: Tokens one engine block id covers in this group.
        sw_size_tokens: Sliding-window size in tokens, ``-1`` when unused.
        recurrent_state: Whether the pages hold recurrent state (Mamba/GDN).
        extra_object_group_tag: Connector-private extra-group tag, ``0`` for a
            regular group.
        tp_replicas: Consecutive KV ranks holding identical copies of this
            group; ATOM reports its collapse factor here.
        dcp_shards: Token shards those ranks are split into under decode
            context parallelism; ``1`` without DCP.
    """

    tensor_names: tuple[str, ...]
    engine_group_id: int
    tokens_per_block: int
    sw_size_tokens: int = -1
    recurrent_state: bool = False
    extra_object_group_tag: int = 0
    tp_replicas: int = 1
    dcp_shards: int = 1


@dataclass(frozen=True)
class AtomStoreLayout:
    """ATOM's store layout: the tensors, the groups that read them, state spec.

    Attributes:
        tensors: Named tensors ATOM registered, in registration order.
        groups: Kernel groups reading those tensors.
        num_blocks: Engine block count ATOM registered. ``None`` keeps the
            older constructor usable; when set it must be a positive integer.
        native_state: ATOM's native-state spec, carried for the transfer path.
            The groups of the state image are ordinary ``KernelGroup`` values in
            ``groups``, so this is not read here: one registration path covers
            PAGE and state groups alike, and only the transfer conversion needs
            the spec to expand per-group block ids.
    """

    tensors: Mapping[str, Any]
    groups: tuple[AtomKernelGroup, ...] = field(default_factory=tuple)
    num_blocks: int | None = None
    native_state: Any | None = None


def _field(group: Any, name: str) -> Any:
    """Read one descriptor field, failing loudly when it is absent."""
    try:
        return getattr(group, name)
    except AttributeError as exc:
        raise ValueError(
            f"ATOM kernel group {group!r} has no {name!r}; expected a descriptor "
            "with tensor_names, engine_group_id and tokens_per_block"
        ) from exc


def _optional_field(group: Any, name: str, default: Any) -> Any:
    """Read one descriptor field, falling back to the API's default."""
    return getattr(group, name, default)


def engine_group_infos_from_atom(
    layout: AtomStoreLayout,
    *,
    separate_object_groups: bool = False,
) -> tuple[tuple[str, ...], list[EngineGroupInfo]]:
    """Build LMCache engine groups from an ATOM store layout.

    Tensor names are resolved to their registration index here, because that is
    what LMCache's registration payload carries; ATOM names its tensors and
    never has to know the ordering LMCache uses.

    Args:
        layout: ATOM's store layout: named tensors, kernel groups, optional
            native-state spec.
        separate_object_groups: Whether the server keeps one object group per
            kernel group. When set, groups may disagree on
            ``(tp_replicas, dcp_shards)``; otherwise all groups share one
            object group and must agree.

    Returns:
        The tensors in registration order, plus one :class:`EngineGroupInfo`
        per kernel group in input order. Returning the order keeps registration
        from having a second source.

    Raises:
        ValueError: If there are no groups or tensors, a group names an unknown
            or already claimed tensor, a tensor is read by no group, engine group
            ids are not dense from 0, a token count is not positive, a group's
            replication factors are invalid, ``num_blocks`` is not positive,
            or groups disagree on their replication factors while
            ``separate_object_groups`` is false.
    """
    descriptors = list(layout.groups)
    if not descriptors:
        raise ValueError("ATOM registered no kernel groups")
    tensor_names = list(layout.tensors)
    if not tensor_names:
        raise ValueError("ATOM registered no tensors")
    tensor_index = {name: index for index, name in enumerate(tensor_names)}
    if len(tensor_index) != len(tensor_names):
        raise ValueError("ATOM tensor names must be unique")
    if layout.num_blocks is not None:
        if type(layout.num_blocks) is not int or layout.num_blocks < 1:
            raise ValueError(
                f"ATOM num_blocks must be a positive integer, got {layout.num_blocks!r}"
            )

    infos: list[EngineGroupInfo] = []
    claimed: dict[str, int] = {}
    group_ids: set[int] = set()
    factors: set[tuple[int, int]] = set()

    for index, descriptor in enumerate(descriptors):
        engine_group_id = int(_field(descriptor, "engine_group_id"))
        tokens_per_block = int(_field(descriptor, "tokens_per_block"))
        names = tuple(str(name) for name in _field(descriptor, "tensor_names"))

        if tokens_per_block < 1:
            raise ValueError(
                f"ATOM kernel group {index} covers {tokens_per_block} tokens per "
                "block; a group must cover at least one"
            )
        if not names:
            raise ValueError(f"ATOM kernel group {index} names no tensors")
        layer_indices: list[int] = []
        for name in names:
            if name not in tensor_index:
                raise ValueError(
                    f"ATOM kernel group {index} names tensor {name!r}, which is "
                    f"not registered (known: {sorted(tensor_index)[:4]}...)"
                )
            if name in claimed:
                raise ValueError(
                    f"tensor {name!r} appears in kernel groups "
                    f"{claimed[name]} and {index}"
                )
            claimed[name] = index
            layer_indices.append(tensor_index[name])
        group_ids.add(engine_group_id)

        tp_replicas = int(_optional_field(descriptor, "tp_replicas", 1))
        dcp_shards = int(_optional_field(descriptor, "dcp_shards", 1))
        if tp_replicas < 1:
            raise ValueError(
                f"engine group {engine_group_id}: tp_replicas must be >= 1, "
                f"got {tp_replicas}"
            )
        if dcp_shards < 1:
            raise ValueError(
                f"engine group {engine_group_id}: dcp_shards must be >= 1, "
                f"got {dcp_shards}"
            )
        if dcp_shards > tp_replicas:
            raise ValueError(
                f"engine group {engine_group_id}: dcp_shards ({dcp_shards}) cannot "
                f"exceed tp_replicas ({tp_replicas})"
            )
        if tp_replicas % dcp_shards:
            raise ValueError(
                f"engine group {engine_group_id}: tp_replicas ({tp_replicas}) must "
                f"be divisible by dcp_shards ({dcp_shards})"
            )
        factors.add((tp_replicas, dcp_shards))

        infos.append(
            EngineGroupInfo(
                engine_group_id=engine_group_id,
                layer_indices=tuple(layer_indices),
                tokens_per_block=tokens_per_block,
                sw_size_tokens=int(_optional_field(descriptor, "sw_size_tokens", -1)),
                recurrent_state=bool(
                    _optional_field(descriptor, "recurrent_state", False)
                ),
                extra_object_group_tag=int(
                    _optional_field(descriptor, "extra_object_group_tag", 0)
                ),
                tp_replicas=tp_replicas,
                dcp_shards=dcp_shards,
            )
        )

    if group_ids != set(range(len(group_ids))):
        raise ValueError(
            f"ATOM engine group ids must be dense from 0; got {sorted(group_ids)}"
        )
    if len(factors) > 1 and not separate_object_groups:
        raise ValueError(
            "ATOM groups share one object group, so they must agree on "
            f"(tp_replicas, dcp_shards); got {sorted(factors)}. Register groups "
            "with the same factors, or split them into separate layouts."
        )
    unclaimed = [name for name in tensor_names if name not in claimed]
    if unclaimed:
        raise ValueError(f"ATOM tensors {unclaimed} are not read by any kernel group")
    return tuple(tensor_names), infos


def page_kernel_groups(
    tensor_names: Sequence[Sequence[str]],
    *,
    tokens_per_block: int,
    tp_replicas: int,
    dcp_shards: int,
) -> tuple[AtomKernelGroup, ...]:
    """Build PAGE kernel groups from ATOM's per-group tensor names.

    PAGE registers every group as engine group ``0`` and lets LMCache repeat the
    group id across physically distinct tensors; this keeps that shape in one
    place instead of an inline comprehension.

    Args:
        tensor_names: Tensor names per registered group, in order.
        tokens_per_block: ATOM's block size in tokens.
        tp_replicas: Consecutive ranks holding identical copies of each group.
        dcp_shards: Token shards those ranks are split into.

    Returns:
        One :class:`AtomKernelGroup` per tensor group.

    Raises:
        ValueError: If there are no groups or a group is empty.
    """
    if not tensor_names:
        raise ValueError("ATOM published no PAGE tensor groups")
    groups: list[AtomKernelGroup] = []
    for index, names in enumerate(tensor_names):
        resolved = tuple(str(name) for name in names)
        if not resolved:
            raise ValueError(f"PAGE tensor group {index} is empty")
        groups.append(
            AtomKernelGroup(
                tensor_names=resolved,
                engine_group_id=0,
                tokens_per_block=tokens_per_block,
                tp_replicas=tp_replicas,
                dcp_shards=dcp_shards,
            )
        )
    return tuple(groups)


__all__ = [
    "AtomKernelGroup",
    "AtomStoreLayout",
    "engine_group_infos_from_atom",
    "page_kernel_groups",
]
