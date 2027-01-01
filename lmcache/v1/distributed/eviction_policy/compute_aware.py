# SPDX-License-Identifier: Apache-2.0
"""Compute-aware leaf-first eviction policy for MP L1 and L2 caches."""

# Standard
from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
import math
import random
import threading

# First Party
from lmcache.v1.distributed.api import (
    CHUNK_POSITION_ATTRIBUTE,
    PARENT_CHUNK_HASH_ATTRIBUTE,
    EncodedObjectKey,
    ObjectKey,
)
from lmcache.v1.distributed.eviction import EvictionPolicy
from lmcache.v1.distributed.internal_api import (
    EvictionAction,
    EvictionDestination,
)

_GroupId = tuple[str, int, int, str, tuple[tuple[str, str], ...]]


def _validate_sample_size(value: int) -> int:
    """Validate that ``sample_size`` is an integer >= 1.

    Args:
        value: Candidate sample size.

    Returns:
        The validated sample size.

    Raises:
        ValueError: If ``value`` is a boolean, not an ``int``, or < 1.
    """
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"sample_size must be an integer >= 1, got {value!r}")
    return value


def _validate_cost_param(value: float, name: str, *, allow_zero: bool) -> float:
    """Validate a finite numeric cost parameter.

    Args:
        value: Candidate cost parameter value.
        name: Parameter name for error messages.
        allow_zero: Whether ``0.0`` is permitted.

    Returns:
        The validated float value.

    Raises:
        ValueError: If ``value`` is a boolean, non-numeric, non-finite, or
            outside the permitted range.
    """
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
    ):
        raise ValueError(f"{name} must be a finite number, got {value!r}")
    if allow_zero:
        if value < 0:
            raise ValueError(f"{name} must be >= 0, got {value!r}")
    else:
        if value <= 0:
            raise ValueError(f"{name} must be > 0, got {value!r}")
    return float(value)


def _encode_object_key(key: ObjectKey) -> dict[str, object]:
    """Encode an ``ObjectKey`` into a pure JSON-compatible dict.

    Args:
        key: Object key to encode.

    Returns:
        JSON-serializable dict matching :class:`EncodedObjectKey` fields.
    """
    encoded = key.to_encoded_object_key()
    return {
        "chunk_hash_hex": encoded.chunk_hash_hex,
        "model_name": encoded.model_name,
        "kv_rank": encoded.kv_rank,
        "object_group_id": encoded.object_group_id,
        "cache_salt": encoded.cache_salt,
        "tags": dict(encoded.tags),
    }


def _decode_object_key(raw: Mapping[str, object]) -> ObjectKey:
    """Decode an ``ObjectKey`` from a dict produced by :func:`_encode_object_key`.

    Args:
        raw: Encoded key mapping.

    Returns:
        Reconstructed :class:`ObjectKey`.

    Raises:
        ValueError: If any field is missing or violates ``ObjectKey`` invariants.
    """
    try:
        chunk_hash_hex = raw["chunk_hash_hex"]
        model_name = raw["model_name"]
        kv_rank = raw["kv_rank"]
    except KeyError as exc:
        raise ValueError(f"missing encoded key field: {exc}") from exc
    object_group_id = raw.get("object_group_id", 0)
    cache_salt = raw.get("cache_salt", "")
    raw_tags = raw.get("tags", {})

    if not isinstance(chunk_hash_hex, str) or not isinstance(model_name, str):
        raise ValueError("chunk_hash_hex and model_name must be strings")
    if (
        isinstance(kv_rank, bool)
        or not isinstance(kv_rank, int)
        or isinstance(object_group_id, bool)
        or not isinstance(object_group_id, int)
    ):
        raise ValueError("kv_rank and object_group_id must be integers")
    if not isinstance(cache_salt, str) or not isinstance(raw_tags, Mapping):
        raise ValueError("cache_salt must be str and tags must be a mapping")

    tags = {str(k): str(v) for k, v in raw_tags.items()}
    return EncodedObjectKey(
        chunk_hash_hex=chunk_hash_hex,
        model_name=model_name,
        kv_rank=kv_rank,
        object_group_id=object_group_id,
        cache_salt=cache_salt,
        tags=tags,
    ).to_object_key()


def _fallback_group_id(key: ObjectKey) -> _GroupId:
    """Return the identity grouping tuple used for fallback batch chaining.

    Args:
        key: Object key to group.

    Returns:
        Tuple identifying the sequence stream for ``key``.
    """
    return (
        key.model_name,
        key.kv_rank,
        key.object_group_id,
        key.cache_salt,
        tuple(key.identity.tags.items()),
    )


def _dedupe_keys(keys: list[ObjectKey]) -> list[ObjectKey]:
    """Deduplicate keys in first-seen order, keeping the latest explicit metadata.

    Args:
        keys: Input key batch that may contain repeated ``ObjectKey`` entries.

    Returns:
        List of unique keys in first-seen order. When a duplicate carries
        explicit :data:`CHUNK_POSITION_ATTRIBUTE` or
        :data:`PARENT_CHUNK_HASH_ATTRIBUTE`, it replaces the earlier copy at
        its first-seen slot.
    """
    if len(keys) <= 1:
        return keys
    seen_idx: dict[ObjectKey, int] = {}
    deduped: list[ObjectKey] = []
    for key in keys:
        idx = seen_idx.get(key)
        if idx is None:
            seen_idx[key] = len(deduped)
            deduped.append(key)
        elif (
            CHUNK_POSITION_ATTRIBUTE in key.extra_attributes
            or PARENT_CHUNK_HASH_ATTRIBUTE in key.extra_attributes
        ):
            deduped[idx] = key
    return deduped


def _extract_explicit_metadata(
    key: ObjectKey,
) -> tuple[int | None, ObjectKey | None]:
    """Extract explicit chunk depth and parent key from ``key.extra_attributes``.

    Args:
        key: Object key whose ``extra_attributes`` to inspect.

    Returns:
        ``(pos, parent_key)`` where ``pos`` is ``None`` when
        :data:`CHUNK_POSITION_ATTRIBUTE` is absent, and ``parent_key`` is
        ``None`` when :data:`PARENT_CHUNK_HASH_ATTRIBUTE` is absent,
        ``pos == 0``, or the parent hash equals ``key.chunk_hash``.
    """
    attrs = key.extra_attributes
    raw_pos = attrs.get(CHUNK_POSITION_ATTRIBUTE)
    pos: int | None = None
    if (
        raw_pos is not None
        and not isinstance(raw_pos, bool)
        and isinstance(raw_pos, int)
    ):
        pos = max(0, raw_pos)

    parent_key: ObjectKey | None = None
    raw_parent = attrs.get(PARENT_CHUNK_HASH_ATTRIBUTE)
    if (
        isinstance(raw_parent, bytes)
        and (pos is None or pos > 0)
        and raw_parent != key.chunk_hash
    ):
        parent_key = ObjectKey(identity=replace(key.identity, chunk_hash=raw_parent))
    return pos, parent_key


def _resolve_batch_metadata(
    keys: list[ObjectKey],
) -> list[tuple[ObjectKey, int, ObjectKey | None, bool, bool]]:
    """Resolve ``(key, pos, parent_key, has_explicit_pos, has_explicit_parent)``.

    Deduplicates repeated keys within ``keys`` in first-seen order before
    resolving metadata. Prefers explicit :data:`CHUNK_POSITION_ATTRIBUTE` and
    :data:`PARENT_CHUNK_HASH_ATTRIBUTE` on each key; when absent, chains
    forward-ordered keys within each identity group starting at ``pos = 0``.

    Args:
        keys: Forward-ordered keys passed to reserve or create callbacks.

    Returns:
        One metadata tuple per unique input key.
    """
    unique_keys = _dedupe_keys(keys)
    group_state: dict[_GroupId, tuple[int, ObjectKey]] = {}
    resolved: list[tuple[ObjectKey, int, ObjectKey | None, bool, bool]] = []
    for key in unique_keys:
        explicit_pos, explicit_parent = _extract_explicit_metadata(key)
        has_explicit_pos = explicit_pos is not None
        has_explicit_parent = explicit_parent is not None
        group = _fallback_group_id(key)
        prev = group_state.get(group)

        if explicit_pos is not None:
            pos = explicit_pos
            parent_key = explicit_parent
        elif prev is None:
            pos = 0
            parent_key = explicit_parent
        else:
            prev_pos, prev_key = prev
            pos = prev_pos + 1
            parent_key = (
                explicit_parent
                if has_explicit_parent
                else (prev_key if prev_key != key else None)
            )

        group_state[group] = (pos, key)
        resolved.append((key, pos, parent_key, has_explicit_pos, has_explicit_parent))
    return resolved


def _validate_acyclic_parent_graph(
    parent_by_key: Mapping[ObjectKey, ObjectKey | None],
    pos_by_key: Mapping[ObjectKey, int],
) -> None:
    """Validate that a checkpoint's parent graph is acyclic and depth-ordered.

    Args:
        parent_by_key: Mapping from each resident key to its optional parent.
        pos_by_key: Mapping from each resident key to its chunk depth ``pos``.

    Raises:
        ValueError: If any cycle, self-loop, or non-increasing depth edge
            (``parent.pos >= child.pos``) exists among resident entries.
    """
    for key, parent_key in parent_by_key.items():
        if parent_key is None:
            continue
        if parent_key == key:
            raise ValueError("self-loop detected in checkpoint parent graph")
        parent_pos = pos_by_key.get(parent_key)
        if parent_pos is not None and parent_pos >= pos_by_key[key]:
            raise ValueError(
                "non-increasing depth edge in checkpoint parent graph: "
                f"parent pos {parent_pos} >= child pos {pos_by_key[key]}"
            )

    # 3-color traversal: 0 = unvisited, 1 = visiting, 2 = visited.
    color: dict[ObjectKey, int] = {}
    for start_key in parent_by_key:
        if color.get(start_key, 0) != 0:
            continue
        path: list[ObjectKey] = []
        curr: ObjectKey | None = start_key
        while curr is not None and curr in parent_by_key:
            curr_color = color.get(curr, 0)
            if curr_color == 1:
                raise ValueError("cycle detected in checkpoint parent graph")
            if curr_color == 2:
                break
            color[curr] = 1
            path.append(curr)
            curr = parent_by_key[curr]
        for node in path:
            color[node] = 2


@dataclass(slots=True)
class _TrackedEntry:
    """Resident prefix-tree node tracked by :class:`ComputeAwareEvictionPolicy`."""

    pos: int
    last_access_clock: int
    parent_key: ObjectKey | None
    resident_children: set[ObjectKey]


class ComputeAwareEvictionPolicy(EvictionPolicy):
    """Leaf-first compute-aware eviction policy for prefix KV caches.

    Tracks parent-child prefix links among resident chunks so only current
    deepest resident leaf chunks (zero resident children) are eligible eviction
    candidates. Evicting leaves iteratively peels stale or cheap prefixes from
    their deepest end inward without punching holes in contiguous prefixes.

    Each leaf is scored with a per-request logical clock::

        score = (base_cost + depth_weight * pos) / max(
            1, request_clock - last_access_clock
        )

    Lower scores are evicted first, breaking ties by older ``last_access_clock``
    and then larger ``pos`` (deeper suffix first).

    Thread Safety:
        All public methods are protected by a single lock.
    """

    def __init__(
        self,
        default_destination: EvictionDestination = EvictionDestination.DISCARD,
        sample_size: int = 64,
        base_cost: float = 1.0,
        depth_weight: float = 1.0,
        seed: int | None = 0,
    ) -> None:
        """Initialize the compute-aware eviction policy.

        Args:
            default_destination: Destination used when no destination has been
                registered by an eviction controller.
            sample_size: Maximum number of eligible leaves sampled per eviction
                step. Must be an integer >= 1.
            base_cost: Constant per-chunk recomputation cost term. Must be a
                finite float > 0.
            depth_weight: Linear cost weight per 0-based chunk depth ``pos``.
                Must be a finite float >= 0.
            seed: Optional seed for the instance-owned ``random.Random``.

        Raises:
            ValueError: If ``sample_size < 1``, ``base_cost <= 0``,
                ``depth_weight < 0``, or a numeric parameter is non-finite or a
                boolean.
        """
        self._sample_size = _validate_sample_size(sample_size)
        self._base_cost = _validate_cost_param(base_cost, "base_cost", allow_zero=False)
        self._depth_weight = _validate_cost_param(
            depth_weight, "depth_weight", allow_zero=True
        )
        self._rng = random.Random(seed)
        self._lock = threading.Lock()
        self._default_destination = default_destination
        self._destinations: list[EvictionDestination] = []

        # Monotonic per-request logical clock.
        self._request_clock: int = 0
        # Keys reserved via on_keys_reserved and awaiting on_keys_created.
        self._pending_admissions: set[ObjectKey] = set()
        # All currently tracked resident keys -> prefix-tree metadata.
        self._entries: dict[ObjectKey, _TrackedEntry] = {}
        # O(1) swap-remove pool of resident keys with zero resident children.
        self._leaf_list: list[ObjectKey] = []
        self._leaf_index: dict[ObjectKey, int] = {}
        # Children whose parent_key is not currently resident, keyed by parent_key.
        self._waiting_children: dict[ObjectKey, set[ObjectKey]] = {}

    @property
    def name(self) -> str:
        """Name of this policy's section in a durable checkpoint.

        Returns:
            ``"compute_aware_eviction_policy"``.
        """
        return "compute_aware_eviction_policy"

    def capture(self) -> Mapping[str, object]:
        """Capture tracked prefix tree and logical-clock state for checkpointing.

        Persists the exact prefix-tree topology, chunk depths, per-entry
        ``last_access_clock`` values, pending admissions, and ``request_clock``.
        Sampling RNG state is per-instance and is not persisted.

        Returns:
            A JSON-compatible dictionary holding ``request_clock``, ``entries``,
            and ``pending_admissions`` using encoded ``ObjectKey`` records.
        """
        with self._lock:
            return {
                "request_clock": self._request_clock,
                "entries": [
                    {
                        "key": _encode_object_key(key),
                        "pos": entry.pos,
                        "last_access_clock": entry.last_access_clock,
                        "parent_chunk_hash_hex": (
                            entry.parent_key.chunk_hash.hex()
                            if entry.parent_key is not None
                            else None
                        ),
                    }
                    for key, entry in self._entries.items()
                ],
                "pending_admissions": [
                    _encode_object_key(key) for key in self._pending_admissions
                ],
            }

    def restore(self, state: Mapping[str, object]) -> None:
        """Replace tracked state with a previously captured checkpoint mapping.

        Restores the exact prefix-tree topology, depths, pending admissions,
        and logical clock atomically; sampling RNG state remains per-instance
        and is unchanged. Validation runs completely before mutating state, so
        an invalid checkpoint leaves existing state intact.

        Args:
            state: A mapping produced by :meth:`capture` (including after JSON
                round-tripping).

        Raises:
            ValueError: If an encoded key or entry field in ``state`` is
                malformed, contains duplicate keys, or contains a cyclic or
                non-increasing-depth parent graph.
        """
        raw_clock = state.get("request_clock", 0)
        if (
            isinstance(raw_clock, bool)
            or not isinstance(raw_clock, int)
            or raw_clock < 0
        ):
            raise ValueError(
                f"request_clock must be a non-negative integer, got {raw_clock!r}"
            )
        raw_entries = state.get("entries", [])
        raw_pending = state.get("pending_admissions", [])
        if not isinstance(raw_entries, list) or not isinstance(raw_pending, list):
            raise ValueError("entries and pending_admissions must be lists")

        decoded_entries: list[tuple[ObjectKey, int, int, ObjectKey | None]] = []
        parent_by_key: dict[ObjectKey, ObjectKey | None] = {}
        pos_by_key: dict[ObjectKey, int] = {}
        for item in raw_entries:
            if not isinstance(item, Mapping):
                raise ValueError("each entry in checkpoint must be a mapping")
            raw_key = item.get("key")
            if not isinstance(raw_key, Mapping):
                raise ValueError("entry key must be a mapping")
            key = _decode_object_key(raw_key)
            if key in parent_by_key:
                raise ValueError("duplicate key in checkpoint entries")

            raw_pos = item.get("pos")
            raw_last_clock = item.get("last_access_clock")
            if isinstance(raw_pos, bool) or not isinstance(raw_pos, int) or raw_pos < 0:
                raise ValueError(
                    f"entry pos must be a non-negative integer, got {raw_pos!r}"
                )
            if (
                isinstance(raw_last_clock, bool)
                or not isinstance(raw_last_clock, int)
                or raw_last_clock < 0
            ):
                raise ValueError(
                    "entry last_access_clock must be a non-negative integer, "
                    f"got {raw_last_clock!r}"
                )

            raw_parent_hex = item.get("parent_chunk_hash_hex")
            parent_key: ObjectKey | None = None
            if raw_parent_hex is not None:
                if not isinstance(raw_parent_hex, str):
                    raise ValueError(
                        "parent_chunk_hash_hex must be a string or None, "
                        f"got {type(raw_parent_hex).__name__}"
                    )
                parent_hash = bytes.fromhex(raw_parent_hex)
                if parent_hash == key.chunk_hash:
                    raise ValueError("self-loop detected in checkpoint parent graph")
                parent_key = ObjectKey(
                    identity=replace(key.identity, chunk_hash=parent_hash)
                )

            parent_by_key[key] = parent_key
            pos_by_key[key] = raw_pos
            decoded_entries.append((key, raw_pos, raw_last_clock, parent_key))

        _validate_acyclic_parent_graph(parent_by_key, pos_by_key)

        decoded_pending: set[ObjectKey] = set()
        for raw_key in raw_pending:
            if not isinstance(raw_key, Mapping):
                raise ValueError("pending_admissions elements must be mappings")
            decoded_pending.add(_decode_object_key(raw_key))

        with self._lock:
            self._request_clock = raw_clock
            self._entries.clear()
            self._leaf_list.clear()
            self._leaf_index.clear()
            self._waiting_children.clear()
            self._pending_admissions.clear()

            for key, pos, last_clock, _ in decoded_entries:
                self._entries[key] = _TrackedEntry(
                    pos=pos,
                    last_access_clock=last_clock,
                    parent_key=None,
                    resident_children=set(),
                )
            for key, _, _, parent_key in decoded_entries:
                entry = self._entries[key]
                if parent_key is not None:
                    entry.parent_key = parent_key
                    parent_entry = self._entries.get(parent_key)
                    if parent_entry is not None:
                        parent_entry.resident_children.add(key)
                    else:
                        self._waiting_children.setdefault(parent_key, set()).add(key)
            for key, entry in self._entries.items():
                if not entry.resident_children:
                    self._add_leaf(key)
            self._pending_admissions = {
                key for key in decoded_pending if key in self._entries
            }

    def register_eviction_destination(self, destination: EvictionDestination) -> None:
        """Register an eviction destination for returned eviction actions.

        Args:
            destination: The eviction destination to register.
        """
        with self._lock:
            if destination not in self._destinations:
                self._destinations.append(destination)

    def on_keys_reserved(self, keys: list[ObjectKey]) -> None:
        """Track keys reserved for creation so abandoned writes stay evictable.

        Deduplicates repeated keys within ``keys``, advances the per-request
        logical clock once for a non-empty batch, stamps every key in ``keys``
        with that clock, inserts untracked keys into the prefix tree, and
        records them as pending admissions so a subsequent
        :meth:`on_keys_created` does not count as a second hit.

        Args:
            keys: Keys reserved for creation, in forward sequence order when
                explicit chunk metadata attributes are absent.
        """
        if not keys:
            return
        resolved = _resolve_batch_metadata(keys)
        with self._lock:
            self._request_clock += 1
            clock = self._request_clock
            for (
                key,
                pos,
                parent_key,
                has_explicit_pos,
                has_explicit_parent,
            ) in resolved:
                self._upsert_entry(
                    key=key,
                    pos=pos,
                    parent_key=parent_key,
                    has_explicit_pos=has_explicit_pos,
                    has_explicit_parent=has_explicit_parent,
                    clock=clock,
                    update_clock=True,
                )
                self._pending_admissions.add(key)

    def on_keys_created(self, keys: list[ObjectKey]) -> None:
        """Finalize pending admissions or admit newly created keys.

        Deduplicates repeated keys within ``keys``. Keys previously recorded by
        :meth:`on_keys_reserved` are cleared from pending admissions without
        advancing their recency clock (while updating explicit
        ``CHUNK_POSITION_ATTRIBUTE`` / ``PARENT_CHUNK_HASH_ATTRIBUTE`` metadata
        if supplied). Keys not pending admission advance the logical clock once
        for the batch and are stamped with that clock.

        Args:
            keys: Keys that became resident after a completed write.
        """
        if not keys:
            return
        resolved = _resolve_batch_metadata(keys)
        with self._lock:
            batch_clock: int | None = None
            for (
                key,
                pos,
                parent_key,
                has_explicit_pos,
                has_explicit_parent,
            ) in resolved:
                if key in self._pending_admissions:
                    self._pending_admissions.remove(key)
                    if key in self._entries:
                        self._upsert_entry(
                            key=key,
                            pos=pos,
                            parent_key=parent_key,
                            has_explicit_pos=has_explicit_pos,
                            has_explicit_parent=has_explicit_parent,
                            clock=self._request_clock,
                            update_clock=False,
                        )
                        continue
                if batch_clock is None:
                    self._request_clock += 1
                    batch_clock = self._request_clock
                self._upsert_entry(
                    key=key,
                    pos=pos,
                    parent_key=parent_key,
                    has_explicit_pos=has_explicit_pos,
                    has_explicit_parent=has_explicit_parent,
                    clock=batch_clock,
                    update_clock=True,
                )

    def on_keys_touched(self, keys: list[ObjectKey]) -> None:
        """Record a request-level access across tracked keys.

        If at least one key in ``keys`` is currently tracked, increments the
        per-request logical clock once and stamps every tracked key in ``keys``
        with that same clock value. Repeated keys in ``keys`` are idempotent.

        Args:
            keys: Keys accessed by a single request.
        """
        if not keys:
            return
        with self._lock:
            if not any(key in self._entries for key in keys):
                return
            self._request_clock += 1
            clock = self._request_clock
            for key in keys:
                entry = self._entries.get(key)
                if entry is not None:
                    entry.last_access_clock = clock

    def on_keys_removed(self, keys: list[ObjectKey]) -> None:
        """Remove confirmed-deleted keys and update resident parent/leaf links.

        Each removed key is detached from its parent's resident child set
        (promoting the parent to the leaf pool if it has no remaining resident
        children). If a removed key still has resident children, their
        ``parent_key`` is preserved and parked in waiting state so re-admitting
        the parent later re-attaches them cleanly; removing those children
        clears the waiting entry.

        Args:
            keys: Keys confirmed deleted by the L1 manager or L2 adapter.
        """
        if not keys:
            return
        with self._lock:
            for key in keys:
                self._pending_admissions.discard(key)
                entry = self._entries.pop(key, None)
                if entry is None:
                    continue
                self._remove_leaf(key)
                if entry.parent_key is not None:
                    self._detach_from_parent(key, entry.parent_key)
                if entry.resident_children:
                    waiting = self._waiting_children.setdefault(key, set())
                    for child_key in entry.resident_children:
                        child_entry = self._entries.get(child_key)
                        if child_entry is not None and child_entry.parent_key == key:
                            waiting.add(child_key)
                    if not waiting:
                        del self._waiting_children[key]

    def get_eviction_actions(
        self,
        expected_ratio: float,
        key_eligible_filter: Callable[[ObjectKey], bool] | None = None,
        cache_salt: str | None = None,
    ) -> list[EvictionAction]:
        """Select leaf-first compute-aware eviction victims without mutating
        resident tracking state.

        Simulates iterative leaf peeling from the resident prefix tree until
        ``target_count`` victims are chosen or no eligible leaf remains.
        Ineligible (locked/pinned) leaves are excluded, which keeps their
        ancestors protected from eviction and preserves contiguous prefixes.

        Args:
            expected_ratio: Approximate fraction of tracked keys to evict,
                clamped to ``[0.0, 1.0]``. A positive ratio selects at least
                one eligible key when available.
            key_eligible_filter: Optional predicate returning ``True`` if a key
                may be evicted.
            cache_salt: Ignored because this policy is global and non-isolated.

        Returns:
            Empty list if no eligible victims exist or ``expected_ratio <= 0``;
            otherwise a single-element list containing the chosen victims in
            peeling order and the active eviction destination.

        Notes:
            Multi-step leaf-to-root peeling within a single call uses the
            call-time ``key_eligible_filter`` snapshot to meet
            ``expected_ratio`` per eviction cycle (matching ``LRU`` and
            ``ARC``). If a child becomes locked concurrently before deletion
            executes and only its parent is deleted, :meth:`on_keys_removed`
            parks the surviving child in waiting state without breaking tree
            liveness.
        """
        del cache_salt
        with self._lock:
            num_entries = len(self._entries)
            if num_entries == 0:
                return []

            clamped_ratio = max(0.0, min(1.0, expected_ratio))
            target_count = int(num_entries * clamped_ratio)
            if clamped_ratio > 0 and target_count == 0:
                target_count = 1
            if target_count == 0:
                return []

            destination = (
                self._destinations[0]
                if self._destinations
                else self._default_destination
            )

            # Fast path for single-victim unfiltered selection: O(sample_size)
            # without copying the full leaf pool.
            if target_count == 1 and key_eligible_filter is None:
                if not self._leaf_list:
                    return []
                best_idx = self._pick_single_victim_index(self._leaf_list)
                return [
                    EvictionAction(
                        keys=[self._leaf_list[best_idx]],
                        destination=destination,
                    )
                ]

            entries = self._entries
            current_clock = self._request_clock
            base_cost = self._base_cost
            depth_weight = self._depth_weight

            eligible_keys: list[ObjectKey] = []
            eligible_ranks: list[tuple[float, int, int]] = []
            for key in self._leaf_list:
                if key_eligible_filter is not None and not key_eligible_filter(key):
                    continue
                entry = entries[key]
                age = current_clock - entry.last_access_clock
                if age < 1:
                    age = 1
                eligible_keys.append(key)
                eligible_ranks.append(
                    (
                        (base_cost + depth_weight * entry.pos) / age,
                        entry.last_access_clock,
                        -entry.pos,
                    )
                )
            if not eligible_keys:
                return []

            keys_to_evict: list[ObjectKey] = []
            evicted: set[ObjectKey] = set()
            rem_children: dict[ObjectKey, int] = {}

            while len(keys_to_evict) < target_count and eligible_keys:
                best_idx = self._pick_rank_index(eligible_ranks)
                victim = eligible_keys[best_idx]
                last_key = eligible_keys.pop()
                last_rank = eligible_ranks.pop()
                if best_idx < len(eligible_keys):
                    eligible_keys[best_idx] = last_key
                    eligible_ranks[best_idx] = last_rank

                keys_to_evict.append(victim)
                evicted.add(victim)

                parent = entries[victim].parent_key
                if parent is None:
                    continue
                parent_entry = entries.get(parent)
                if parent_entry is None:
                    continue
                remaining = (
                    rem_children.get(parent, len(parent_entry.resident_children)) - 1
                )
                rem_children[parent] = remaining
                if remaining == 0 and parent not in evicted:
                    if key_eligible_filter is None or key_eligible_filter(parent):
                        age = current_clock - parent_entry.last_access_clock
                        if age < 1:
                            age = 1
                        eligible_keys.append(parent)
                        eligible_ranks.append(
                            (
                                (base_cost + depth_weight * parent_entry.pos) / age,
                                parent_entry.last_access_clock,
                                -parent_entry.pos,
                            )
                        )

            if not keys_to_evict:
                return []
            return [EvictionAction(keys=keys_to_evict, destination=destination)]

    def _upsert_entry(
        self,
        key: ObjectKey,
        pos: int,
        parent_key: ObjectKey | None,
        has_explicit_pos: bool,
        has_explicit_parent: bool,
        clock: int,
        update_clock: bool,
    ) -> None:
        """Insert a new tracked entry or refresh an existing one (lock held)."""
        existing = self._entries.get(key)
        if existing is not None:
            if update_clock:
                existing.last_access_clock = clock
            if has_explicit_pos and existing.pos != pos:
                existing.pos = pos
                self._enforce_depth_invariant_around(key, existing)
            if has_explicit_parent or (has_explicit_pos and pos == 0):
                self._set_parent(key, existing, parent_key)
            return

        entry = _TrackedEntry(
            pos=pos,
            last_access_clock=clock,
            parent_key=None,
            resident_children=set(),
        )
        self._entries[key] = entry

        waiting = self._waiting_children.pop(key, None)
        if waiting is not None:
            for child_key in waiting:
                child_entry = self._entries.get(child_key)
                if child_entry is None or child_entry.parent_key != key:
                    continue
                if entry.pos >= child_entry.pos or self._would_create_cycle(
                    child_key, key
                ):
                    child_entry.parent_key = None
                    continue
                entry.resident_children.add(child_key)

        if not entry.resident_children:
            self._add_leaf(key)
        if parent_key is not None:
            self._set_parent(key, entry, parent_key)

    def _enforce_depth_invariant_around(
        self,
        key: ObjectKey,
        entry: _TrackedEntry,
    ) -> None:
        """Drop any incident resident link that violates ``parent.pos < child.pos``."""
        if entry.parent_key is not None:
            parent_entry = self._entries.get(entry.parent_key)
            if parent_entry is not None and parent_entry.pos >= entry.pos:
                self._detach_from_parent(key, entry.parent_key)
                entry.parent_key = None
        if entry.resident_children:
            invalid_children = [
                child_key
                for child_key in entry.resident_children
                if (child_entry := self._entries.get(child_key)) is not None
                and entry.pos >= child_entry.pos
            ]
            for child_key in invalid_children:
                entry.resident_children.discard(child_key)
                child_entry = self._entries.get(child_key)
                if child_entry is not None and child_entry.parent_key == key:
                    child_entry.parent_key = None
            if not entry.resident_children:
                self._add_leaf(key)

    def _would_create_cycle(
        self,
        child_key: ObjectKey,
        proposed_parent: ObjectKey,
    ) -> bool:
        """Return whether linking ``proposed_parent -> child_key`` creates a cycle."""
        if proposed_parent == child_key:
            return True
        child_entry = self._entries.get(child_key)
        if (
            child_entry is not None
            and not child_entry.resident_children
            and child_key not in self._waiting_children
        ):
            # Leaf with no waiting children has no descendants at all.
            return False

        curr: ObjectKey | None = proposed_parent
        visited: set[ObjectKey] = set()
        while curr is not None and curr not in visited:
            if curr == child_key:
                return True
            visited.add(curr)
            curr_entry = self._entries.get(curr)
            curr = curr_entry.parent_key if curr_entry is not None else None
        return False

    def _set_parent(
        self,
        key: ObjectKey,
        entry: _TrackedEntry,
        new_parent: ObjectKey | None,
    ) -> None:
        """Update ``entry.parent_key`` while enforcing depth order and acyclicity."""
        if new_parent is not None:
            parent_entry = self._entries.get(new_parent)
            if (
                new_parent == key
                or (parent_entry is not None and parent_entry.pos >= entry.pos)
                or self._would_create_cycle(key, new_parent)
            ):
                new_parent = None
        old_parent = entry.parent_key
        if old_parent == new_parent:
            return
        if old_parent is not None:
            self._detach_from_parent(key, old_parent)
        entry.parent_key = new_parent
        if new_parent is None:
            return
        parent_entry = self._entries.get(new_parent)
        if parent_entry is not None:
            parent_entry.resident_children.add(key)
            self._remove_leaf(new_parent)
        else:
            self._waiting_children.setdefault(new_parent, set()).add(key)

    def _detach_from_parent(self, child_key: ObjectKey, parent_key: ObjectKey) -> None:
        """Detach ``child_key`` from ``parent_key`` and promote parent if leaf."""
        parent_entry = self._entries.get(parent_key)
        if parent_entry is not None:
            parent_entry.resident_children.discard(child_key)
            if not parent_entry.resident_children:
                self._add_leaf(parent_key)
            return
        waiting = self._waiting_children.get(parent_key)
        if waiting is not None:
            waiting.discard(child_key)
            if not waiting:
                del self._waiting_children[parent_key]

    def _add_leaf(self, key: ObjectKey) -> None:
        """Add ``key`` to the O(1) swap-remove leaf pool if not present."""
        if key in self._leaf_index:
            return
        self._leaf_index[key] = len(self._leaf_list)
        self._leaf_list.append(key)

    def _remove_leaf(self, key: ObjectKey) -> None:
        """Remove ``key`` from the O(1) swap-remove leaf pool if present."""
        idx = self._leaf_index.pop(key, None)
        if idx is None:
            return
        last_key = self._leaf_list.pop()
        if idx < len(self._leaf_list):
            self._leaf_list[idx] = last_key
            self._leaf_index[last_key] = idx

    def _pick_single_victim_index(self, candidates: list[ObjectKey]) -> int:
        """Pick the index in ``candidates`` minimizing ``(score, clock, -pos)``."""
        num_candidates = len(candidates)
        current_clock = self._request_clock
        base_cost = self._base_cost
        depth_weight = self._depth_weight
        entries = self._entries

        if num_candidates <= self._sample_size:
            best_idx = 0
            first_entry = entries[candidates[0]]
            first_age = current_clock - first_entry.last_access_clock
            if first_age < 1:
                first_age = 1
            best_rank = (
                (base_cost + depth_weight * first_entry.pos) / first_age,
                first_entry.last_access_clock,
                -first_entry.pos,
            )
            for idx in range(1, num_candidates):
                entry = entries[candidates[idx]]
                age = current_clock - entry.last_access_clock
                if age < 1:
                    age = 1
                rank = (
                    (base_cost + depth_weight * entry.pos) / age,
                    entry.last_access_clock,
                    -entry.pos,
                )
                if rank < best_rank:
                    best_rank = rank
                    best_idx = idx
            return best_idx

        randrange = self._rng.randrange
        best_idx = randrange(num_candidates)
        first_entry = entries[candidates[best_idx]]
        first_age = current_clock - first_entry.last_access_clock
        if first_age < 1:
            first_age = 1
        best_rank = (
            (base_cost + depth_weight * first_entry.pos) / first_age,
            first_entry.last_access_clock,
            -first_entry.pos,
        )
        for _ in range(self._sample_size - 1):
            idx = randrange(num_candidates)
            entry = entries[candidates[idx]]
            age = current_clock - entry.last_access_clock
            if age < 1:
                age = 1
            rank = (
                (base_cost + depth_weight * entry.pos) / age,
                entry.last_access_clock,
                -entry.pos,
            )
            if rank < best_rank:
                best_rank = rank
                best_idx = idx
        return best_idx

    def _pick_rank_index(self, ranks: list[tuple[float, int, int]]) -> int:
        """Pick the index in ``ranks`` with minimum precomputed rank tuple."""
        num_candidates = len(ranks)
        if num_candidates <= self._sample_size:
            best_idx = 0
            best_rank = ranks[0]
            for idx in range(1, num_candidates):
                rank = ranks[idx]
                if rank < best_rank:
                    best_rank = rank
                    best_idx = idx
            return best_idx

        randrange = self._rng.randrange
        best_idx = randrange(num_candidates)
        best_rank = ranks[best_idx]
        for _ in range(self._sample_size - 1):
            idx = randrange(num_candidates)
            rank = ranks[idx]
            if rank < best_rank:
                best_rank = rank
                best_idx = idx
        return best_idx
