# SPDX-License-Identifier: Apache-2.0
"""Fleet-wide key directory for the MP coordinator.

Maps each :class:`ObjectKey` to its placements (instance, tier, backend,
size) across the fleet, built by consuming the cache-event stream the
ingest layer has already ordered, deduped, and fenced. Eventually
consistent: lookups are hints to be validated at the owner. L1
placements die with their reporter's incarnation; L2 placements persist.

See ``docs/design/v1/mp_coordinator/views/key_directory.md``.
"""

# Future
from __future__ import annotations

# Standard
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Literal, cast
import threading

# Third Party
import numpy as np

# First Party
from lmcache.v1.common.logging import init_logger
from lmcache.v1.distributed.api import ObjectKey, Tier
from lmcache.v1.mp_coordinator.api import (
    UNKNOWN_TOKEN_OFFSET,
    BlendMatch,
    BlendNamespace,
    CacheEventBatch,
    CacheEventEntry,
    CacheEventType,
)
from lmcache.v1.mp_coordinator.blend_index import BlendIndex, BlendIndexStats
from lmcache.v1.mp_coordinator.metric_sources import register_metric_source
from lmcache.v1.mp_coordinator.persistence.durable_component import (
    DurableComponent,
    PersistenceType,
)
from lmcache.v1.mp_coordinator.utils.histogram import CHUNK_COUNT_BOUNDS, Histogram
from lmcache.v1.mp_coordinator.views.base import View

if TYPE_CHECKING:
    # First Party
    from lmcache.v1.mp_coordinator.config import MPCoordinatorConfig
    from lmcache.v1.mp_coordinator.discovery import Registry

# First Party
from lmcache.v1.mp_coordinator.utils.encoding import decode_key, encode_key

logger = init_logger(__name__)

# Token ids are held as ``uint32``: a few hundred bytes per chunk instead
# of the ~10 KB a ``tuple[int, ...]`` of boxed ints costs, and content
# comparison against a query window stays vectorized.
_TOKEN_DTYPE = np.uint32

_CAPTURED_TOKEN_DTYPE = np.dtype("<u4")
"""Token ids are captured little-endian regardless of host order, so a
capture written on one machine restores on another."""

# Shared empty array for chunks whose content is unknown.
_NO_TOKENS = np.empty(0, dtype=_TOKEN_DTYPE)


@dataclass(frozen=True)
class Placement:
    """One live placement of a key, as returned by directory lookups.

    Attributes:
        instance_id: The emitter that most recently reported the placement.
        incarnation: The reporting instance's incarnation at report time.
        tier: Tier the bytes live on (``l1`` or ``l2``).
        backend: Backend within the tier.
        size_bytes: Size the owner reported at store time.
        shared: ``True`` when the backend is a fleet-shared pool (see
            :class:`CacheEventBatch`).
    """

    instance_id: str
    incarnation: int
    tier: Tier
    backend: str
    size_bytes: int
    shared: bool = False


@dataclass(frozen=True)
class ChunkPlacement:
    """A place holding some of a chunk's keys, as returned by chunk
    listings. A chunk's keys may be spread over several places, such as
    each node holding its own ranks' shares.

    Attributes:
        instance_id: The emitter that reported the placement.
        tier: Tier the bytes live on (``l1`` or ``l2``).
        backend: Backend within the tier.
        shared: ``True`` when the backend is a fleet-shared pool.
    """

    instance_id: str
    tier: Tier
    backend: str
    shared: bool = False


@dataclass(frozen=True)
class DirectoryChunk:
    """One chunk of the directory: every stored key sharing a chunk hash,
    model, cache salt and tags, whatever its rank, object group or world
    size.

    Attributes:
        chunk_hash: The chunk's hash.
        model_name: Model the chunk was stored for.
        cache_salt: Per-tenant isolation salt.
        tags: Matching tags supplied when the chunk was stored.
        world_sizes: The world sizes the chunk is stored at, ascending.
        placements: Each place any of its keys is held, once per
            instance, tier and backend, in first-seen order.
        num_tokens: Token ids known for the chunk (``0`` = unknown).
        access_count: The most ``ACCESS`` entries applied to any one of its
            keys -- roughly how often the chunk was read in its busiest
            setup. A heuristic: keys are counted apart and can differ (other
            world sizes serve other requests, a windowed group skips
            out-of-window chunks, an L2 load adds an access, a re-stored key
            starts again from 0), and adding them would count one read once
            per rank.
    """

    chunk_hash: bytes
    model_name: str
    cache_salt: str
    tags: dict[str, str]
    world_sizes: tuple[int, ...]
    placements: tuple[ChunkPlacement, ...]
    num_tokens: int
    access_count: int


LookupType = Literal["prefix", "non_prefix"]


@dataclass
class LookupStats:
    """Lookups of one type served since this process started.

    Attributes:
        lookups: Lookup requests served.
        chunks_requested: Chunks the lookups asked for.
        chunks_found: Chunks the lookups found; ``chunks_found /
            chunks_requested`` is the hit rate.
        chunks_found_per_request: How many chunks each lookup found.
    """

    lookups: int = 0
    chunks_requested: int = 0
    chunks_found: int = 0
    chunks_found_per_request: Histogram = field(
        default_factory=lambda: Histogram.with_bounds(CHUNK_COUNT_BOUNDS)
    )


@dataclass(frozen=True)
class DirectoryStats:
    """A point-in-time summary of directory contents.

    Attributes:
        num_keys: Keys with at least one placement.
        num_placements: Total placements across all keys.
        l1_keys_by_instance: Keys each instance reported L1 placements
            for; its stream cursor lives on the ingest gate.
        blend: How much of the directory is fragment-matchable.
        blend_lookup_enabled: Whether non-prefix (blend) lookups are on;
            when off, ``blend`` describes an empty, unused index.
        l1_count: Placements currently recorded in L1.
        l1_size_bytes: Reported logical bytes across the L1 placements.
        l2_count: Placements currently recorded in L2.
        l2_size_bytes: Reported logical bytes across the L2 placements.
        lookups: Lookups served, keyed by type: ``prefix``
            (``/directory/lookup``) and ``non_prefix``
            (``/directory/blend-lookup``). Both are present, from 0.
    """

    num_keys: int
    num_placements: int
    l1_keys_by_instance: dict[str, int]
    blend: BlendIndexStats
    blend_lookup_enabled: bool
    l1_count: int
    l1_size_bytes: int
    l2_count: int
    l2_size_bytes: int
    lookups: dict[str, LookupStats]


@dataclass
class _TierPlacementStats:
    """Incrementally maintained placement totals for one cache tier."""

    count: int = 0
    size_bytes: int = 0


@dataclass
class _KeyRecord:
    """Directory value for one key: its placements, recency, and
    number of accesses applied to it."""

    placements: list[Placement] = field(default_factory=list)
    last_access: float = 0.0
    access_count: int = 0


@dataclass
class _ChunkTally:
    """A chunk's matching keys, gathered while listing chunks: their world
    sizes, highest access count, and whether each ``(instance_id, tier,
    backend)`` holding them is a shared pool."""

    world_sizes: set[int] = field(default_factory=set)
    access_count: int = 0
    placements: dict[tuple[str, Tier, str], bool] = field(default_factory=dict)


@dataclass
class _TokenBinding:
    """Token content for one chunk hash plus the keys sharing it (dropped
    when the last key goes). ``token_ids`` is empty until a
    token-bearing ``STORE`` entry arrives. ``missing`` holds the keys that
    lost their last placement while other keys kept the binding alive: a
    chunk is loadable only with every key, so a namespace with a missing
    key holds no blend claim until that key is stored again."""

    token_ids: np.ndarray
    token_offset: int
    keys: set[ObjectKey]
    missing: set[ObjectKey] = field(default_factory=set)

    def is_missing_a_key_in(self, namespace: BlendNamespace) -> bool:
        """Return whether a key of ``namespace`` has no placement left."""
        return any(
            BlendNamespace.from_object_key(key) == namespace for key in self.missing
        )


class KeyDirectory(View):
    """Thread-safe in-memory key directory built from cache events.

    Mutations arrive through the ingest layer's two consumer hooks,
    :meth:`consume` and :meth:`fence_instance`; reads through
    :meth:`lookup` and :meth:`stats`. Its contents survive a
    coordinator restart through :meth:`capture` and :meth:`restore`.

    Fragment (blend) lookup is off until :meth:`enable_blend_lookup` is
    called, so a fleet that does not run CacheBlend hashes no content.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._directory: dict[ObjectKey, _KeyRecord] = {}
        self._placement_stats = {
            Tier.L1: _TierPlacementStats(),
            Tier.L2: _TierPlacementStats(),
        }
        # instance_id → keys it reported L1 placements for. The reverse
        # index that makes fencing proportional to the instance's own
        # keys instead of a full directory scan.
        self._l1_keys_by_instance: dict[str, set[ObjectKey]] = {}
        # chunk hash → tokens + keys, for chunk hashes of >= 1 record.
        self._token_bindings: dict[bytes, _TokenBinding] = {}
        # Derived from the bindings; owns its own lock (order: self → index).
        # A real (1 KiB) index rather than None keeps blend_stats() branch-free;
        # enable_blend_lookup() swaps in one sized to the fleet's chunk size.
        self._blend_index = BlendIndex()
        self._blend_lookup_enabled = False
        self._blend_chunk_size: int | None = None
        self._blend_probe_stride = 1
        self._lookups: dict[LookupType, LookupStats] = {
            "prefix": LookupStats(),
            "non_prefix": LookupStats(),
        }
        register_metric_source(self)

    @classmethod
    def from_config(
        cls, config: "MPCoordinatorConfig", views: "Registry[View]"
    ) -> "KeyDirectory":
        """Build the directory, indexing chunk content only if asked.

        Blend lookup lives here rather than at the call site because the
        window it matches on is the fleet chunk size -- the same value the
        directory keys on.

        Args:
            config: The coordinator configuration.
            views: Unused; the directory depends on nothing.
        """
        directory = cls()
        if config.enable_blend_lookup:
            directory.enable_blend_lookup(
                chunk_size=config.chunk_size, probe_stride=config.blend_probe_stride
            )
        return directory

    def get_durable_components(self) -> tuple[DurableComponent, ...]:
        """Return this directory: nothing else knows what the fleet cached.

        Returns:
            Itself.
        """
        return (self,)

    def enable_blend_lookup(self, chunk_size: int, probe_stride: int) -> None:
        """Start indexing chunk content so :meth:`blend_match` can serve.

        Call once at startup. Chunks stored before the call are not
        retroactively indexed.

        Args:
            chunk_size: The index's match window; must equal the MP
                servers' chunk size.
            probe_stride: Query positions between probes.

        Raises:
            ValueError: If ``chunk_size`` or ``probe_stride`` is < 1.
        """
        with self._lock:
            self._blend_index = BlendIndex(
                chunk_size=chunk_size, probe_stride=probe_stride
            )
            self._blend_lookup_enabled = True
            self._blend_chunk_size = chunk_size
            self._blend_probe_stride = probe_stride

    def bind_chunk_size(self, chunk_size: int) -> None:
        """Rebuild the optional blend index for the fleet's finalized size."""
        with self._lock:
            if not self._blend_lookup_enabled or self._blend_chunk_size == chunk_size:
                return

            blend_index = BlendIndex(
                chunk_size=chunk_size, probe_stride=self._blend_probe_stride
            )
            for chunk_hash, binding in self._token_bindings.items():
                if (
                    not binding.token_ids.size
                    or binding.token_offset == UNKNOWN_TOKEN_OFFSET
                ):
                    continue
                namespaces = {
                    BlendNamespace.from_object_key(key) for key in binding.keys
                }
                for namespace in namespaces:
                    if binding.is_missing_a_key_in(namespace):
                        continue
                    blend_index.add(
                        binding.token_ids,
                        chunk_hash,
                        binding.token_offset,
                        namespace,
                    )
            self._blend_index = blend_index
            self._blend_chunk_size = chunk_size

    def consume(self, batch: CacheEventBatch) -> None:
        """Apply one gate-admitted batch, idempotently: re-storing
        upserts the placement (and its token binding), deleting an
        absent placement is a no-op.

        Args:
            batch: The admitted batch.
        """
        with self._lock:
            l1_keys = self._l1_keys_by_instance.setdefault(batch.instance_id, set())
            for entry in batch.entries:
                self._apply_entry(l1_keys, batch, entry)

    def lookup(self, keys: list[ObjectKey]) -> list[list[Placement]]:
        """Return the known placements for each requested key.

        Args:
            keys: The keys to look up.

        Returns:
            One placement list per requested key, in request order —
            empty for unknown keys. Each list is sorted by
            ``(instance_id, tier, backend)``.
        """
        with self._lock:
            results: list[list[Placement]] = []
            for key in keys:
                record = self._directory.get(key)
                if record is None:
                    results.append([])
                    continue
                results.append(
                    sorted(
                        record.placements,
                        key=lambda p: (p.instance_id, p.tier.value, p.backend),
                    )
                )
            return results

    def record_lookup(
        self, lookup_type: LookupType, chunks_requested: int, chunks_found: int
    ) -> None:
        """Count one lookup request served, for :meth:`stats`.

        Called by the lookup endpoints rather than by :meth:`lookup`, so
        the coordinator's own lookups (eviction routing, deletes) are not
        counted as requests served.

        Args:
            lookup_type: ``prefix`` or ``non_prefix``.
            chunks_requested: Chunks the request asked for; a lookup by
                keys counts each key as one chunk.
            chunks_found: Chunks with at least one placement.
        """
        with self._lock:
            lookup_stats = self._lookups[lookup_type]
            lookup_stats.lookups += 1
            lookup_stats.chunks_requested += chunks_requested
            lookup_stats.chunks_found += chunks_found
            lookup_stats.chunks_found_per_request.observe(chunks_found)

    def get_stored_keys_of_chunks(self, keys: list[ObjectKey]) -> list[ObjectKey]:
        """Return every stored copy of the chunks ``keys`` name.

        A key names its chunk: the copies are the stored keys that share its
        chunk hash, model, cache salt, tags and world size, in any object
        group and on any kv rank. A delete by key uses this, so any one of a
        chunk's keys removes the whole chunk rather than one rank's share of
        it. Another world size's copy is a different parallel setup's
        object and is left alone -- unless the key's ``kv_rank`` packs no
        world size, which names the chunk in every world size; such a key
        is no stored key and is not returned itself.

        Args:
            keys: Keys naming the chunks.

        Returns:
            Each key, then the other stored copies of its chunk ordered by
            ``(object_group_id, kv_rank)``; a key reached twice is returned
            once, at its first position.
        """
        with self._lock:
            stored_copies: dict[ObjectKey, None] = {}
            for key in keys:
                if ObjectKey.WorldSizeFromKVRank(key.kv_rank):
                    stored_copies[key] = None
                stored_copies.update(
                    dict.fromkeys(
                        sorted(
                            self._get_stored_copies_of_chunk(key),
                            key=lambda copy: (copy.object_group_id, copy.kv_rank),
                        )
                    )
                )
            return list(stored_copies)

    def get_keys_across_object_groups(self, keys: list[ObjectKey]) -> list[ObjectKey]:
        """Return each key with its stored copies in other object groups.

        Token-addressed lookups and deletes resolve object group ``0``; under
        ``--separate-object-groups`` the same chunk is also stored in other
        groups, and this reaches them through the chunk-hash index.

        Args:
            keys: The resolved keys.

        Returns:
            Each key with the stored keys that differ from it only in
            ``object_group_id``, in ascending group order.
        """
        with self._lock:
            expanded_keys: list[ObjectKey] = []
            for key in keys:
                key_in_each_group = [key, *self._get_stored_keys_in_other_groups(key)]
                key_in_each_group.sort(key=lambda group_key: group_key.object_group_id)
                expanded_keys.extend(key_in_each_group)
            return expanded_keys

    def _get_stored_copies_of_chunk(self, key: ObjectKey) -> list[ObjectKey]:
        """Return the stored keys of ``key``'s chunk in its parallel setup:
        same chunk hash, model, salt, tags and world size, any group or rank.
        A key of world size ``0`` matches every world size.

        Call under the directory lock.
        """
        chunk_binding = self._token_bindings.get(key.chunk_hash)
        if chunk_binding is None:
            return []
        world_size = ObjectKey.WorldSizeFromKVRank(key.identity.kv_rank)
        return [
            stored_key
            for stored_key in chunk_binding.keys
            if world_size
            in (0, ObjectKey.WorldSizeFromKVRank(stored_key.identity.kv_rank))
            and replace(
                stored_key.identity,
                object_group_id=key.identity.object_group_id,
                kv_rank=key.identity.kv_rank,
            )
            == key.identity
        ]

    def _get_stored_keys_in_other_groups(self, key: ObjectKey) -> list[ObjectKey]:
        """Return the stored keys that differ from ``key`` only in object group.

        Call under the directory lock.
        """
        chunk_binding = self._token_bindings.get(key.chunk_hash)
        if chunk_binding is None:
            return []
        return [
            stored_key
            for stored_key in chunk_binding.keys
            if stored_key.object_group_id != key.object_group_id
            and replace(
                stored_key,
                identity=replace(
                    stored_key.identity, object_group_id=key.object_group_id
                ),
            )
            == key
        ]

    def get_token_ids(self, chunk_hashes: list[bytes]) -> list[tuple[int, ...]]:
        """Return the known token ids for each requested chunk hash.

        Args:
            chunk_hashes: ``ObjectKey.chunk_hash`` values to look up.

        Returns:
            One token-id tuple per hash, in request order — empty for
            unknown chunks.
        """
        with self._lock:
            return [
                tuple(binding.token_ids.tolist())
                if (binding := self._token_bindings.get(chunk_hash)) is not None
                else ()
                for chunk_hash in chunk_hashes
            ]

    def get_access_counts(self, keys: list[ObjectKey]) -> list[int]:
        """Return the number of ``ACCESS`` entries applied to each key.

        Args:
            keys: The keys to look up.

        Returns:
            One count per requested key, in request order.
        """
        with self._lock:
            return [
                record.access_count
                if (record := self._directory.get(key)) is not None
                else 0
                for key in keys
            ]

    def blend_match(
        self, tokens: np.ndarray, namespace: BlendNamespace
    ) -> list[BlendMatch]:
        """Find chunks ``namespace`` can retrieve, anywhere in ``tokens``.

        Unlike :meth:`lookup` the query need not be a prefix. Matches name
        a ``chunk_hash`` only, which the caller expands with its own
        model, salt, and world size, so they are restricted to chunks some
        instance stored in ``namespace``. Takes the blend index's lock,
        not the directory's.

        Args:
            tokens: The query token ids.
            namespace: The requester's retrieval namespace.

        Returns:
            Matches in ascending ``cur_st`` order, at most one per chunk;
            empty when :meth:`enable_blend_lookup` was never called. They
            may overlap in the query, so callers that scatter them must
            resolve overlaps themselves.
        """
        if not self._blend_lookup_enabled:
            return []
        return self._blend_index.match(tokens, namespace)

    def blend_stats(self) -> BlendIndexStats:
        """Return a point-in-time summary of the blend index.

        Returns:
            Distinct contents, total chunks, and the filter size.
        """
        return self._blend_index.stats()

    def list_keys(
        self,
        tier: Tier = Tier.ALL,
        instance_id: str = "",
        backend: str = "",
        offset: int = 0,
        limit: int = 1000,
    ) -> tuple[int, dict[ObjectKey, list[Placement]]]:
        """List keys whose placements match the filters, one page at a time.

        A snapshot for inspection: iteration order is the directory's
        insertion order and is not stable across mutations, so pages of
        a changing directory may skip or repeat keys.

        Args:
            tier: Keep placements on this tier (``all`` keeps every tier).
            instance_id: Keep placements reported by this instance
                (empty keeps every instance).
            backend: Keep placements on this backend (empty keeps every
                backend).
            offset: Matching keys to skip.
            limit: Maximum keys to return.

        Returns:
            ``(total, page)``: the number of keys with at least one
            matching placement, and the ``[offset, offset + limit)``
            slice of them as an ordered mapping of key → its matching
            placements.

        Raises:
            ValueError: If ``offset`` or ``limit`` is negative.
        """
        if offset < 0:
            raise ValueError(f"offset must be >= 0 (got {offset})")
        if limit < 0:
            raise ValueError(f"limit must be >= 0 (got {limit})")
        with self._lock:
            total = 0
            page: dict[ObjectKey, list[Placement]] = {}
            for key, record in self._directory.items():
                placements = [
                    p
                    for p in record.placements
                    if (tier == Tier.ALL or p.tier == tier)
                    and (not instance_id or p.instance_id == instance_id)
                    and (not backend or p.backend == backend)
                ]
                if not placements:
                    continue
                if total >= offset and len(page) < limit:
                    page[key] = placements
                total += 1
            return total, page

    def list_chunks(
        self,
        tier: Tier = Tier.ALL,
        instance_id: str = "",
        backend: str = "",
        offset: int = 0,
        limit: int = 1000,
    ) -> tuple[int, list[DirectoryChunk]]:
        """List chunks with a placement matching the filters, one page at a
        time.

        A chunk groups every key that shares its chunk hash, model, cache
        salt and tags, so a chunk stored on several ranks, object groups or
        world sizes is one entry, never split across pages. A snapshot for
        inspection, like :meth:`list_keys`: pages of a changing directory
        may skip or repeat chunks.

        Args:
            tier: Keep placements on this tier (``all`` keeps every tier).
            instance_id: Keep placements reported by this instance
                (empty keeps every instance).
            backend: Keep placements on this backend (empty keeps every
                backend).
            offset: Matching chunks to skip.
            limit: Maximum chunks to return.

        Returns:
            ``(total, page)``: the number of chunks with at least one
            matching placement, and the ``[offset, offset + limit)`` slice
            of them in the order their first key entered the directory,
            each counting only its matching placements.

        Raises:
            ValueError: If ``offset`` or ``limit`` is negative.
        """
        if offset < 0:
            raise ValueError(f"offset must be >= 0 (got {offset})")
        if limit < 0:
            raise ValueError(f"limit must be >= 0 (got {limit})")
        with self._lock:
            # A chunk's keys need not be adjacent in the directory, so every
            # matching chunk is gathered before the page is cut.
            tallies: dict[tuple[bytes, str, str, tuple], _ChunkTally] = {}
            for key, record in self._directory.items():
                placements = [
                    p
                    for p in record.placements
                    if (tier == Tier.ALL or p.tier == tier)
                    and (not instance_id or p.instance_id == instance_id)
                    and (not backend or p.backend == backend)
                ]
                if not placements:
                    continue
                chunk_id = (
                    key.chunk_hash,
                    key.model_name,
                    key.cache_salt,
                    tuple(sorted(key.identity.tags.items())),
                )
                tally = tallies.setdefault(chunk_id, _ChunkTally())
                tally.world_sizes.add(ObjectKey.WorldSizeFromKVRank(key.kv_rank))
                tally.access_count = max(tally.access_count, record.access_count)
                for p in placements:
                    where = (p.instance_id, p.tier, p.backend)
                    tally.placements[where] = tally.placements.get(where) or p.shared
            page = [
                DirectoryChunk(
                    chunk_hash=chunk_hash,
                    model_name=model_name,
                    cache_salt=cache_salt,
                    tags=dict(tags),
                    world_sizes=tuple(sorted(tally.world_sizes)),
                    placements=tuple(
                        ChunkPlacement(
                            instance_id=where_instance,
                            tier=where_tier,
                            backend=where_backend,
                            shared=shared,
                        )
                        for (
                            where_instance,
                            where_tier,
                            where_backend,
                        ), shared in tally.placements.items()
                    ),
                    num_tokens=len(binding.token_ids)
                    if (binding := self._token_bindings.get(chunk_hash)) is not None
                    else 0,
                    access_count=tally.access_count,
                )
                for (chunk_hash, model_name, cache_salt, tags), tally in list(
                    tallies.items()
                )[offset : offset + limit]
            ]
            return len(tallies), page

    def fence_instance(self, instance_id: str) -> None:
        """Remove every **L1** placement reported by ``instance_id``.

        L2 placements survive: their bytes persist across the reporter's
        restarts and leave only via ``DELETE`` events.

        Args:
            instance_id: The instance whose L1 placements to drop.
        """
        with self._lock:
            removed = self._drop_l1_placements(instance_id)
            self._l1_keys_by_instance.pop(instance_id, None)
        if removed:
            logger.info(
                "Fenced instance %s: dropped %d L1 placement(s)",
                instance_id,
                removed,
            )

    @property
    def name(self) -> str:
        """Name of the directory's section in a checkpoint."""
        return "key_directory"

    @property
    def persistence_type(self) -> PersistenceType:
        """Placements come from the event stream, so they are checkpoint
        state: losing them costs hit rate, not correctness."""
        return PersistenceType.CHECKPOINT

    def capture(self) -> Mapping[str, object]:
        """Return the directory's contents.

        Returns:
            ``{"keys": [(key, last_access, access_count, [placement, ...]), ...],
            "bindings": [(chunk_hash, token_offset, token bytes), ...],
            "l1_keys_by_instance": {instance_id: [key index, ...]}}``.
            The blend index is derived, so it is absent. Missing keys are
            not captured: a restored chunk is claimed by the keys it still
            has until one of them leaves.
        """
        with self._lock:
            keys = [
                (
                    encode_key(key),
                    record.last_access,
                    record.access_count,
                    [_encode_placement(p) for p in record.placements],
                )
                for key, record in self._directory.items()
            ]
            positions = {key: index for index, key in enumerate(self._directory)}
            return {
                "keys": keys,
                "bindings": [
                    (
                        chunk_hash,
                        binding.token_offset,
                        binding.token_ids.astype(
                            _CAPTURED_TOKEN_DTYPE, copy=False
                        ).tobytes(),
                    )
                    for chunk_hash, binding in self._token_bindings.items()
                ],
                "l1_keys_by_instance": {
                    instance_id: [positions[key] for key in l1_keys if key in positions]
                    for instance_id, l1_keys in self._l1_keys_by_instance.items()
                },
            }

    def restore(self, state: Mapping[str, object]) -> None:
        """Load a captured directory into an empty one.

        Call once at startup. Blend fingerprints are re-derived, so
        :meth:`enable_blend_lookup` must run first for restored chunks to
        be fragment-matchable.

        Args:
            state: A :meth:`capture` value.

        Raises:
            ValueError: If the directory already holds keys, or the
                captured state contains an invalid placement tier, or the
                reverse index cites a key position that does not exist.
        """
        captured_keys = cast(
            "list[tuple[object, float, int, list[object]]]", state["keys"]
        )
        bindings = cast("list[tuple[bytes, int, bytes]]", state["bindings"])
        l1_by_instance = cast("Mapping[str, list[int]]", state["l1_keys_by_instance"])
        with self._lock:
            if self._directory or self._l1_keys_by_instance:
                raise ValueError(
                    "restore() requires an empty directory (holds "
                    f"{len(self._directory)} keys, "
                    f"{len(self._l1_keys_by_instance)} instances)"
                )
            key_table = []
            for encoded_key, last_access, access_count, placements in captured_keys:
                key = decode_key(encoded_key)
                key_table.append(key)
                decoded_placements = [_decode_placement(p) for p in placements]
                invalid_tiers = [
                    placement.tier
                    for placement in decoded_placements
                    if placement.tier not in (Tier.L1, Tier.L2)
                ]
                if invalid_tiers:
                    raise ValueError(
                        "captured placements must use tier l1 or l2, got "
                        f"{invalid_tiers[0]}"
                    )
                self._directory[key] = _KeyRecord(
                    placements=decoded_placements,
                    last_access=last_access,
                    access_count=access_count,
                )
                for placement in decoded_placements:
                    self._adjust_placement_stats(
                        placement,
                        count_delta=1,
                        size_bytes_delta=placement.size_bytes,
                    )
                self._add_token_binding(key)
            for chunk_hash, token_offset, raw_tokens in bindings:
                binding = self._token_bindings.get(chunk_hash)
                if binding is None:
                    # Content no surviving key references: nothing owns it.
                    continue
                token_ids = np.frombuffer(
                    raw_tokens, dtype=_CAPTURED_TOKEN_DTYPE
                ).astype(_TOKEN_DTYPE, copy=False)
                token_ids.flags.writeable = False
                binding.token_ids = token_ids
                binding.token_offset = token_offset
                for held in binding.keys:
                    self._claim_binding(chunk_hash, binding, held)
            for instance_id, positions_ in l1_by_instance.items():
                for position in positions_:
                    if not 0 <= position < len(key_table):
                        raise ValueError(
                            f"{instance_id!r} cites key position {position} "
                            f"of {len(key_table)}"
                        )
                self._l1_keys_by_instance[instance_id] = {
                    key_table[position] for position in positions_
                }

    def stats(self) -> DirectoryStats:
        """Return a point-in-time summary of directory contents.

        Reads running totals, so its cost does not grow with the number of
        keys: a metrics scrape calls it while ingest waits on the same lock.
        """
        blend = self._blend_index.stats()
        with self._lock:
            l1_stats = self._placement_stats[Tier.L1]
            l2_stats = self._placement_stats[Tier.L2]
            return DirectoryStats(
                num_keys=len(self._directory),
                num_placements=l1_stats.count + l2_stats.count,
                l1_keys_by_instance={
                    instance_id: len(keys)
                    for instance_id, keys in self._l1_keys_by_instance.items()
                },
                blend=blend,
                blend_lookup_enabled=self._blend_lookup_enabled,
                l1_count=l1_stats.count,
                l1_size_bytes=l1_stats.size_bytes,
                l2_count=l2_stats.count,
                l2_size_bytes=l2_stats.size_bytes,
                lookups={
                    lookup_type: replace(
                        stats,
                        chunks_found_per_request=stats.chunks_found_per_request.copy(),
                    )
                    for lookup_type, stats in self._lookups.items()
                },
            )

    # -- Internals (call with self._lock held) --------------------------------

    def _apply_entry(
        self,
        l1_keys: set[ObjectKey],
        batch: CacheEventBatch,
        entry: CacheEventEntry,
    ) -> None:
        """Apply one entry under the directory lock, maintaining
        ``l1_keys`` (the emitter's L1 reverse index)."""
        key = entry.key.to_object_key()
        if batch.event_type == CacheEventType.STORE:
            record = self._directory.get(key)
            if record is None:
                record = _KeyRecord()
                self._directory[key] = record
                self._add_token_binding(key)
            placement = Placement(
                instance_id=batch.instance_id,
                incarnation=batch.incarnation,
                tier=batch.tier,
                backend=batch.backend,
                size_bytes=entry.size_bytes,
                shared=batch.shared,
            )
            index = self._find_placement(record.placements, batch)
            if index is None:
                record.placements.append(placement)
                self._adjust_placement_stats(
                    placement,
                    count_delta=1,
                    size_bytes_delta=placement.size_bytes,
                )
            else:
                old_placement = record.placements[index]
                record.placements[index] = placement
                self._adjust_placement_stats(
                    placement,
                    count_delta=0,
                    size_bytes_delta=placement.size_bytes - old_placement.size_bytes,
                )
            if entry.token_ids:
                self._create_token_binding(key, entry)
            record.last_access = max(record.last_access, batch.ts)
            if batch.tier == Tier.L1:
                l1_keys.add(key)
        elif batch.event_type == CacheEventType.DELETE:
            record = self._directory.get(key)
            if record is None:
                return
            index = self._find_placement(record.placements, batch)
            if index is not None:
                placement = record.placements.pop(index)
                self._adjust_placement_stats(
                    placement,
                    count_delta=-1,
                    size_bytes_delta=-placement.size_bytes,
                )
            if not record.placements:
                del self._directory[key]
                self._remove_token_binding(key)
            if batch.tier == Tier.L1 and not any(
                p.tier == Tier.L1 and p.instance_id == batch.instance_id
                for p in record.placements
            ):
                l1_keys.discard(key)
        elif batch.event_type == CacheEventType.ACCESS:
            record = self._directory.get(key)
            if record is not None:
                record.last_access = max(record.last_access, batch.ts)
                record.access_count += 1

    @staticmethod
    def _find_placement(
        placements: list[Placement], batch: CacheEventBatch
    ) -> int | None:
        """Return the index of the placement whose identity matches
        ``batch``, or ``None`` if absent."""
        for index, placement in enumerate(placements):
            if (
                placement.shared == batch.shared
                and (batch.shared or placement.instance_id == batch.instance_id)
                and placement.tier == batch.tier
                and placement.backend == batch.backend
            ):
                return index
        return None

    def _drop_l1_placements(self, instance_id: str) -> int:
        """Remove and count the **L1** placements ``instance_id`` reported."""
        l1_keys = self._l1_keys_by_instance.get(instance_id)
        if l1_keys is None:
            return 0
        removed = 0
        for key in l1_keys:
            record = self._directory.get(key)
            if record is None:
                continue
            kept = []
            for placement in record.placements:
                if placement.tier == Tier.L1 and placement.instance_id == instance_id:
                    self._adjust_placement_stats(
                        placement,
                        count_delta=-1,
                        size_bytes_delta=-placement.size_bytes,
                    )
                    removed += 1
                else:
                    kept.append(placement)
            if kept:
                record.placements = kept
            else:
                del self._directory[key]
                self._remove_token_binding(key)
        l1_keys.clear()
        return removed

    def _adjust_placement_stats(
        self,
        placement: Placement,
        count_delta: int,
        size_bytes_delta: int,
    ) -> None:
        """Adjust one tier's aggregate under the directory lock."""
        tier_stats = self._placement_stats.get(placement.tier)
        if tier_stats is None:
            raise ValueError(f"placement tier must be l1 or l2, got {placement.tier}")
        tier_stats.count += count_delta
        tier_stats.size_bytes += size_bytes_delta

    def _create_token_binding(self, key: ObjectKey, entry: CacheEventEntry) -> None:
        """Record ``entry``'s token content on ``key``'s chunk binding.

        Token ids outside ``uint32`` leave the binding as it was, so one
        bad entry is a lookup miss rather than a failed batch. An entry
        whose ``token_offset`` is
        :data:`~lmcache.v1.mp_coordinator.api.UNKNOWN_TOKEN_OFFSET` fills
        the binding's content but is not indexed: a fragment match with
        no stored position would re-RoPE from the wrong source.

        Args:
            key: The stored key whose chunk binding to fill.
            entry: The store entry carrying the token ids and offset.
        """
        chunk_hash = key.chunk_hash
        try:
            token_ids = np.asarray(entry.token_ids, dtype=_TOKEN_DTYPE)
        except (OverflowError, TypeError, ValueError):
            logger.warning(
                "Ignoring token ids for chunk %s: values outside uint32",
                chunk_hash.hex(),
            )
            return
        token_ids.flags.writeable = False
        binding = self._token_bindings[chunk_hash]
        # Content changed under a known hash: retire the stale fingerprint.
        replaced = (
            self._blend_lookup_enabled
            and bool(binding.token_ids.size)
            and not np.array_equal(binding.token_ids, token_ids)
        )
        if replaced:
            self._blend_index.remove_chunk(binding.token_ids, chunk_hash)
        fresh_content = replaced or not binding.token_ids.size
        binding.token_ids = token_ids
        binding.token_offset = entry.token_offset
        if fresh_content:
            # Other namespaces' keys may have attached while the binding had
            # no content, so claim it for all of them. Steady-state stores
            # take the single-key path instead of rehashing per rank.
            for held in binding.keys:
                self._claim_binding(chunk_hash, binding, held)
        else:
            self._claim_binding(chunk_hash, binding, key)

    def _add_token_binding(self, key: ObjectKey) -> None:
        """Index ``key`` under its chunk's token binding, creating an
        empty binding on first reference. A key joining a binding that
        already has content claims it for the key's namespace, unless
        another key of that namespace is still missing."""
        binding = self._token_bindings.get(key.chunk_hash)
        if binding is None:
            self._token_bindings[key.chunk_hash] = _TokenBinding(
                token_ids=_NO_TOKENS, token_offset=UNKNOWN_TOKEN_OFFSET, keys={key}
            )
            return
        binding.keys.add(key)
        binding.missing.discard(key)
        self._claim_binding(key.chunk_hash, binding, key)

    def _remove_token_binding(self, key: ObjectKey) -> None:
        """Remove ``key``, which lost its last placement, from its chunk's
        token binding. The key's namespace loses its blend claim on the
        chunk at once, and the binding is dropped with its last key."""
        binding = self._token_bindings.get(key.chunk_hash)
        if binding is None:
            return
        binding.keys.discard(key)
        if self._blend_lookup_enabled and binding.token_ids.size:
            # Each rank and object group holds a different part of the
            # chunk, so no server can assemble it without this key.
            self._blend_index.remove_claim(
                binding.token_ids,
                key.chunk_hash,
                BlendNamespace.from_object_key(key),
            )
        if binding.keys:
            binding.missing.add(key)
        else:
            del self._token_bindings[key.chunk_hash]

    def _claim_binding(
        self, chunk_hash: bytes, binding: _TokenBinding, key: ObjectKey
    ) -> None:
        """Claim ``chunk_hash`` in the blend index for ``key``'s namespace.

        A no-op while blend lookup is off, before the binding has content,
        without a stored position, or while a key of that namespace is
        missing.
        """
        if not self._blend_lookup_enabled:
            return
        if not binding.token_ids.size or binding.token_offset == UNKNOWN_TOKEN_OFFSET:
            return
        namespace = BlendNamespace.from_object_key(key)
        if binding.is_missing_a_key_in(namespace):
            return
        self._blend_index.add(
            binding.token_ids, chunk_hash, binding.token_offset, namespace
        )


# -- Durable encoding ---------------------------------------------------------
#
# Positional tuples rather than mappings: a capture runs on the caller's
# thread over a fleet's worth of keys, and per-key field names cost more
# than the fields themselves.


def _encode_placement(placement: Placement) -> tuple[str, int, str, str, int, bool]:
    """Flatten a placement for a capture."""
    return (
        placement.instance_id,
        placement.incarnation,
        placement.tier.value,
        placement.backend,
        placement.size_bytes,
        placement.shared,
    )


def _decode_placement(encoded: object) -> Placement:
    """Rebuild a placement from :func:`_encode_placement`."""
    instance_id, incarnation, tier, backend, size_bytes, shared = cast(
        "tuple[str, int, str, str, int, bool]", encoded
    )
    return Placement(
        instance_id=instance_id,
        incarnation=incarnation,
        tier=Tier(tier),
        backend=backend,
        size_bytes=size_bytes,
        shared=shared,
    )
