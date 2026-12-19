# SPDX-License-Identifier: Apache-2.0
"""Shared context and layout descriptor registry for engine modules."""

# Standard
from dataclasses import dataclass, field, replace
from typing import TypedDict
import threading

# First Party
from lmcache.v1.common.attn_window import DEFAULT_ATTN_WINDOW_DESC, AttnWindowDesc
from lmcache.v1.common.cache_kind import LMCacheSDKCacheKind
from lmcache.v1.common.custom_types import IPCCacheServerKey
from lmcache.v1.common.logging import init_logger
from lmcache.v1.common.token_hasher import TokenHasher
from lmcache.v1.distributed.api import (
    DEFAULT_SHARD_REPLICATION_DESC,
    REPLACES_UNFULL_CHUNK_ATTRIBUTE,
    UNFULL_CHUNK_ATTRIBUTE,
    L1ManagerId,
    MemoryLayoutDesc,
    ObjectKey,
    ShardReplicationDesc,
    ipc_key_to_object_keys,
)
from lmcache.v1.distributed.config import UNFULL_CHUNK_L1_TAG, StorageManagerConfig
from lmcache.v1.distributed.storage_manager import StorageManager
from lmcache.v1.mp_observability.event import EventType
from lmcache.v1.mp_observability.event_bus import EventBus, get_event_bus
from lmcache.v1.multiprocess.session import Session, SessionManager
from lmcache.v1.transport.errors import InvalidRequestError

logger = init_logger(__name__)


class ShmPoolInfo(TypedDict):
    """Shared-memory pool metadata returned during registration."""

    shm_name: str
    pool_size: int


@dataclass(frozen=True)
class _Registration:
    """One worker's active KV cache registration."""

    worker_id: int | None
    """The registering worker's id, or ``None`` when the registration does
    not carry one."""
    layout_desc: MemoryLayoutDesc
    attn_desc: AttnWindowDesc
    group_layout_descs: dict[int, MemoryLayoutDesc]
    group_unfull_chunk_layout_descs: dict[int, MemoryLayoutDesc]
    """Per-group tail layouts, defaulting to the full-chunk layouts."""
    shard_replication_desc: ShardReplicationDesc


@dataclass
class LayoutDescEntry:
    """One registration key's active registrations and the descriptors
    lookups use.

    Every registration change replaces the entry, so a lookup that captured
    one keeps a consistent view. Entries compare by those descriptors, not
    by the registrations behind them."""

    model_key: tuple[str, int]
    """The ``(model_name, world_size)`` of every registration."""
    registrations: list[_Registration] = field(compare=False)
    """Active registrations, oldest first."""
    chunk_size: int
    """Effective chunk size every registration uses."""
    token_hasher: TokenHasher = field(compare=False)
    """Token hasher every registration uses."""
    layout_desc: MemoryLayoutDesc
    attn_desc: AttnWindowDesc
    """Cross-chunk attention windows of all object groups, in object-group
    order."""
    group_layout_descs: dict[int, MemoryLayoutDesc]
    """Per-group layout descriptors."""
    group_unfull_chunk_layout_descs: dict[int, MemoryLayoutDesc]
    """Per-group tail layouts, defaulting to the full-chunk layouts."""
    shard_replication_desc: ShardReplicationDesc
    """How each object group is spread over the kv ranks."""


def _merge_registrations(
    model_key: tuple[str, int],
    registrations: list[_Registration],
    chunk_size: int,
    token_hasher: TokenHasher,
) -> LayoutDescEntry:
    """Combine a key's active registrations into the descriptors lookups use.

    A pipeline stage registers only the object groups of its own layers, so
    the registration with the most groups (the latest among ties) describes
    them all; a group id means the same KV on every stage that registers it.
    A group that not every registering worker stores is restricted to the
    workers that do (:meth:`ShardReplicationDesc.storing_workers`), and a
    worker whose layout of a group differs keeps its own
    (``ShardReplicationDesc.rank_layout_descs``).

    Args:
        model_key: The ``(model_name, world_size)`` of the registrations.
        registrations: The key's active registrations, oldest first; not
            empty.
        chunk_size: The effective chunk size of the registrations.
        token_hasher: The token hasher of the registrations.

    Returns:
        The key's entry.
    """
    base = max(reversed(registrations), key=lambda r: r.attn_desc.num_object_groups)
    num_groups = base.attn_desc.num_object_groups
    registered = {r.worker_id for r in registrations}
    storing_workers: list[frozenset[int] | None] = []
    for group in range(num_groups):
        owners = {
            r.worker_id for r in registrations if group < r.attn_desc.num_object_groups
        }
        # A registration without a worker id may be any worker.
        if owners == registered or None in owners:
            storing_workers.append(None)
        else:
            storing_workers.append(frozenset(w for w in owners if w is not None))

    world_size = base.attn_desc.world_size
    rank_layout_descs = {
        (
            group,
            ObjectKey.ComputeKVRank(world_size, r.worker_id, world_size, r.worker_id),
        ): layout
        for r in registrations
        if r.worker_id is not None
        for group, layout in r.group_layout_descs.items()
        if layout != base.group_layout_descs[group]
    }
    shard_replication_desc = base.shard_replication_desc
    if rank_layout_descs or any(workers is not None for workers in storing_workers):
        shard_replication_desc = ShardReplicationDesc(
            group_tp_replicas=tuple(
                shard_replication_desc.tp_replicas(g) for g in range(num_groups)
            ),
            group_dcp_shards=tuple(
                shard_replication_desc.dcp_shards(g) for g in range(num_groups)
            ),
            group_storing_workers=tuple(storing_workers),
            rank_layout_descs=rank_layout_descs,
        )
    return LayoutDescEntry(
        model_key=model_key,
        registrations=registrations,
        chunk_size=chunk_size,
        token_hasher=token_hasher,
        layout_desc=base.layout_desc,
        attn_desc=base.attn_desc,
        group_layout_descs=base.group_layout_descs,
        group_unfull_chunk_layout_descs=base.group_unfull_chunk_layout_descs,
        shard_replication_desc=shard_replication_desc,
    )


def check_chunk_hash_key(ctx: "MPCacheServerContext", key: IPCCacheServerKey) -> None:
    """Reject a chunk-hash key the server cannot use.

    KV-event and coordinator reporting bind every stored chunk to its token
    ids (``MP_TOKENS``) and drop store records that have none. A key carrying
    client-computed chunk hashes has no token ids, so its stores would never
    be reported. Its hashes must also be one per complete chunk of
    ``[0, end)`` at the registration's chunk size (see
    :meth:`IPCCacheServerKey.check_chunk_hash_count`); an unregistered key is
    left to the caller.

    Args:
        ctx: The server context.
        key: Key of an incoming lookup, lock release or transfer.

    Raises:
        ValueError: If ``key`` carries ``chunk_hashes`` while token bindings
            have subscribers, or not one per complete chunk of ``[0, end)``.
    """
    if not key.chunk_hashes:
        return
    if ctx.event_bus.has_subscribers(EventType.MP_TOKENS):
        raise ValueError(
            "Keys carrying client-computed chunk hashes have no token ids, "
            "which KV-event and coordinator reporting need; start the server "
            "with --kv-event-log-size 0 (or --disable-observability) and "
            "without --coordinator-event-reporting or --trace-level events, "
            "or turn off client chunk hashes"
        )
    registry = ctx.layout_desc_registry
    if registry.find(key.model_name, key.world_size) is not None:
        key.check_chunk_hash_count(
            registry.get_chunk_size(key.model_name, key.world_size)
        )


def finish_lookup_read(
    ctx: "MPCacheServerContext",
    key: IPCCacheServerKey,
    obj_keys: list[ObjectKey],
    l1_owners: dict[ObjectKey, L1ManagerId] | None = None,
    desc: ShardReplicationDesc | None = None,
) -> None:
    """Release a lookup's read locks on ``obj_keys``, each object group the
    count its prefetch reserved (:meth:`ShardReplicationDesc.num_kv_readers`).

    Args:
        ctx: The server context owning the registry and storage manager.
        key: The lookup's IPC key, naming the registration.
        obj_keys: The object keys to release.
        l1_owners: The L1 manager that holds each key, when known.
        desc: Shard counts captured by the original lookup, if available.
    """
    desc = desc or ctx.layout_desc_registry.find_shard_replication_desc(
        key.model_name, key.world_size
    )
    by_read_locks: dict[int, list[ObjectKey]] = {}
    for obj_key in obj_keys:
        by_read_locks.setdefault(
            desc.num_kv_readers(obj_key.object_group_id), []
        ).append(obj_key)
    for read_locks, group_keys in by_read_locks.items():
        ctx.storage_manager.finish_read(
            group_keys, read_locks=read_locks, l1_owners=l1_owners
        )


def validate_shard_geometry(world_size: int, tp_replicas: int, dcp_shards: int) -> None:
    """Validate the rank grouping and the number of token shards per group."""
    if (
        world_size <= 0
        or not 1 <= dcp_shards <= tp_replicas
        or world_size % tp_replicas
        or tp_replicas % dcp_shards
    ):
        raise InvalidRequestError(
            f"Invalid shard geometry: world_size={world_size}, "
            f"tp_replicas={tp_replicas}, dcp_shards={dcp_shards}. "
            "World size must be positive and divisible by the replica count, "
            "which must be positive and divisible by the positive shard count."
        )


def _shard_geometry(desc: ShardReplicationDesc) -> tuple[tuple[int, int], ...]:
    groups = tuple(
        (desc.tp_replicas(group_id), desc.dcp_shards(group_id))
        for group_id in range(desc.num_object_groups)
    )
    return groups if any(group != (1, 1) for group in groups) else ()


_LayoutKey = str | tuple[str, int] | tuple[str, LMCacheSDKCacheKind]


def _layout_key(model: str, size: int, engine_id: str | None) -> _LayoutKey:
    """A worker can register both KV and query tensors under one engine ID."""
    if engine_id is None:
        return model, size
    query = LMCacheSDKCacheKind.QUERY
    return (engine_id, query) if query.base_model_name(model) != model else engine_id


class LayoutDescRegistry:
    """Layouts keyed by engine ID or a legacy (model, world size) pair.

    Reads without an ID prefer the legacy registration, then equivalent
    engine registrations. Writes and explicit IDs always address one entry.

    Modules write to this thread-safe registry when KV caches are registered.
    Consumers read the layout, chunk size, and token hasher from the same entry
    so object geometry and key derivation cannot diverge. Multiple worker
    instances can share an entry, which remains until the last matching
    registration is unregistered.
    """

    def __init__(self) -> None:
        self._registry: dict[_LayoutKey, LayoutDescEntry] = {}
        self._lock = threading.Lock()

    def register(
        self,
        model_name: str,
        world_size: int,
        layout_desc: MemoryLayoutDesc,
        chunk_size: int,
        hash_algorithm: str,
        attn_desc: AttnWindowDesc = DEFAULT_ATTN_WINDOW_DESC,
        group_layout_descs: dict[int, MemoryLayoutDesc] | None = None,
        group_unfull_chunk_layout_descs: dict[int, MemoryLayoutDesc] | None = None,
        shard_replication_desc: ShardReplicationDesc = DEFAULT_SHARD_REPLICATION_DESC,
        engine_id: str | None = None,
        worker_id: int | None = None,
    ) -> None:
        """Register a layout for an engine or a legacy model and world size.

        Workers sharing an engine ID must agree on model and world size.
        Each call adds one active registration under the engine ID, or under
        ``(model_name, world_size)`` without one, whose shard geometry must
        match the active registrations'. Lookups use the descriptors of the
        registration with the most object groups (the latest among ties).
        When registering workers store different groups, as pipeline stages
        do, a group is looked up only on the workers that registered it
        (:meth:`ShardReplicationDesc.storing_workers`).

        Args:
            model_name: The model name.
            world_size: The world size.
            layout_desc: The memory layout descriptor.
            chunk_size: Effective chunk size for this registration.
            hash_algorithm: Hash algorithm for this registration.
            attn_desc: Cross-chunk attention windows of all object groups, in
                object-group order. Defaults to a single full-attention group.
            group_layout_descs: Maps object_group_id to that group's layout
                (each group is a separate keyed allocation); ``None`` derives
                one entry per object group in ``attn_desc``, all sharing
                ``layout_desc``.
            group_unfull_chunk_layout_descs: Maps object_group_id to the layout of
                that group's unfull-chunk objects; ``None`` when they use
                ``group_layout_descs``.
            shard_replication_desc: How each object group is spread over the kv ranks.
                Empty (the default) stores every group per rank; otherwise it
                describes every object group of ``attn_desc``.
            engine_id: Shared worker and scheduler registration ID, if supplied.
            worker_id: The registering worker's id within ``world_size`` (the
                ``worker_id`` its store keys carry), or ``None`` when the
                registration does not carry one; its groups then count as
                stored by every worker.

        Raises:
            ValueError: If the chunk size, hash algorithm, or shard geometry
                conflicts with an active registration, or the shard geometry
                is invalid for the world size and object groups.
        """
        model_key = (model_name, world_size)
        key = _layout_key(model_name, world_size, engine_id)
        attn_desc = replace(attn_desc, world_size=world_size)
        if (
            shard_replication_desc.num_object_groups
            and shard_replication_desc.num_object_groups != attn_desc.num_object_groups
        ):
            raise ValueError(
                "LayoutDescRegistry: shard_replication_desc describes "
                f"{shard_replication_desc.num_object_groups} object groups but "
                f"attn_desc has {attn_desc.num_object_groups}"
            )
        for group_id in range(attn_desc.num_object_groups):
            validate_shard_geometry(
                world_size,
                shard_replication_desc.tp_replicas(group_id),
                shard_replication_desc.dcp_shards(group_id),
            )
        geometry = _shard_geometry(shard_replication_desc)
        if not geometry:
            shard_replication_desc = DEFAULT_SHARD_REPLICATION_DESC

        if group_layout_descs is None:
            group_layout_descs = {
                gid: layout_desc for gid in range(attn_desc.num_object_groups)
            }
        group_unfull_chunk_layout_descs = (
            group_unfull_chunk_layout_descs or group_layout_descs
        )
        registration = _Registration(
            worker_id=worker_id,
            layout_desc=layout_desc,
            attn_desc=attn_desc,
            group_layout_descs=group_layout_descs,
            group_unfull_chunk_layout_descs=group_unfull_chunk_layout_descs,
            shard_replication_desc=shard_replication_desc,
        )
        with self._lock:
            entry = self._registry.get(key)
            if entry is None:
                self._registry[key] = _merge_registrations(
                    model_key,
                    [registration],
                    chunk_size,
                    TokenHasher(chunk_size=chunk_size, hash_algorithm=hash_algorithm),
                )
                return

            if entry.model_key != model_key:
                raise InvalidRequestError(
                    f"Engine {engine_id!r} already registered for {entry.model_key!r}"
                )
            if entry.chunk_size != chunk_size:
                raise ValueError(
                    f"KV cache registration {key!r} already uses chunk size "
                    f"{entry.chunk_size}; cannot register chunk size {chunk_size}"
                )
            if entry.token_hasher.hash_algorithm_name != hash_algorithm:
                raise ValueError(
                    f"KV cache registration {key!r} already uses hash algorithm "
                    f"{entry.token_hasher.hash_algorithm_name!r}; cannot register "
                    f"hash algorithm {hash_algorithm!r}"
                )
            if _shard_geometry(entry.shard_replication_desc) != geometry:
                raise InvalidRequestError(
                    f"KV cache registration {key!r} conflicts with the active "
                    "shard geometry"
                )
            self._registry[key] = _merge_registrations(
                model_key,
                [*entry.registrations, registration],
                entry.chunk_size,
                entry.token_hasher,
            )

    def unregister(
        self,
        model_name: str,
        world_size: int,
        engine_id: str | None = None,
        worker_id: int | None = None,
    ) -> None:
        """Release one worker's registration and remove the layout after the
        last one.

        Removes the most recent registration made with ``worker_id`` under
        the key, if any.

        Args:
            model_name: The model name.
            world_size: The world size.
            engine_id: The ID used at registration, if supplied.
            worker_id: The worker id the registration was made with.
        """
        model_key = (model_name, world_size)
        key = _layout_key(model_name, world_size, engine_id)
        with self._lock:
            entry = self._registry.get(key)
            if entry is None or entry.model_key != model_key:
                return
            registrations = entry.registrations
            matches = [
                i for i, r in enumerate(registrations) if r.worker_id == worker_id
            ]
            if not matches:
                return
            remaining = registrations[: matches[-1]] + registrations[matches[-1] + 1 :]
            if not remaining:
                self._registry.pop(key)
                return
            self._registry[key] = _merge_registrations(
                model_key, remaining, entry.chunk_size, entry.token_hasher
            )

    def get_by_engine_id(self, engine_id: str) -> LayoutDescEntry | None:
        """Return the active KV registration for this engine."""
        with self._lock:
            return self._registry.get(engine_id)

    def get_registration(
        self, model_name: str, world_size: int, engine_id: str | None = None
    ) -> LayoutDescEntry | None:
        """Select one stable registration, or None for a missing or ambiguous layout."""
        with self._lock:
            return self._find_entry(model_name, world_size, engine_id)

    def find(
        self, model_name: str, world_size: int, engine_id: str | None = None
    ) -> MemoryLayoutDesc | None:
        """Look up a layout descriptor by (model_name, world_size).

        Args:
            model_name: The model name.
            world_size: The world size.

        Returns:
            The layout descriptor if found, otherwise None.
        """
        entry = self.get_registration(model_name, world_size, engine_id)
        return entry.layout_desc if entry else None

    def get_chunk_size(
        self, model_name: str, world_size: int, engine_id: str | None = None
    ) -> int:
        """Return the effective chunk size registered for a model and world size.

        Args:
            model_name: Registered model name.
            world_size: Registered KV world size.

        Returns:
            The effective chunk size.

        Raises:
            ValueError: If the model and world size are not registered.
        """
        return self.require_registration(model_name, world_size, engine_id).chunk_size

    def get_token_hasher(
        self, model_name: str, world_size: int, engine_id: str | None = None
    ) -> TokenHasher:
        """Return the token hasher registered for a model and world size.

        Args:
            model_name: Registered model name.
            world_size: Registered KV world size.

        Returns:
            The registered token hasher.

        Raises:
            ValueError: If the model and world size are not registered.
        """
        entry = self.require_registration(model_name, world_size, engine_id)
        return entry.token_hasher

    def find_group_layout_descs(
        self, model_name: str, world_size: int, engine_id: str | None = None
    ) -> dict[int, MemoryLayoutDesc] | None:
        """Look up per-object-group layout descriptors, or ``None``."""
        entry = self.get_registration(model_name, world_size, engine_id)
        return entry.group_layout_descs if entry else None

    def find_group_shard_geometry(
        self, model_name: str, world_size: int
    ) -> tuple[tuple[int, ...], ShardReplicationDesc] | None:
        """Read the object group IDs and shard replication from one registration.

        Args:
            model_name: Registered model name.
            world_size: Registered KV world size.

        Returns:
            The group IDs and their replication descriptor, or None when the
            registration is absent or has no groups.
        """
        with self._lock:
            geometries = {
                (tuple(entry.group_layout_descs), entry.shard_replication_desc)
                for entry in self._matches(model_name, world_size)
                if entry.group_layout_descs
            }
            return next(iter(geometries)) if len(geometries) == 1 else None

    def find_group_unfull_chunk_layout_descs(
        self, model_name: str, world_size: int, engine_id: str | None = None
    ) -> dict[int, MemoryLayoutDesc] | None:
        """Look up per-object-group layouts of unfull-chunk objects.

        Args:
            model_name: The model name.
            world_size: The world size.

        Returns:
            The registered unfull-chunk layouts, the per-group layouts when
            none were registered, or ``None`` if the pair is not registered.
        """
        entry = self.get_registration(model_name, world_size, engine_id)
        return entry.group_unfull_chunk_layout_descs if entry else None

    def find_attn_desc(
        self, model_name: str, world_size: int, engine_id: str | None = None
    ) -> AttnWindowDesc:
        """Look up the attention-window descriptor for a pair.

        Args:
            model_name: The model name.
            world_size: The world size.

        Returns:
            The :class:`AttnWindowDesc` registered for the pair.

        Raises:
            ValueError: If no descriptor is registered for the pair. Callers
                must register the KV cache (which establishes the pair) before
                looking up its windows.
        """
        return self.require_registration(model_name, world_size, engine_id).attn_desc

    def find_shard_replication_desc(
        self, model_name: str, world_size: int, engine_id: str | None = None
    ) -> ShardReplicationDesc:
        """Look up how each object group is spread over the kv ranks.

        Args:
            model_name: The model name.
            world_size: The world size.

        Returns:
            The :class:`ShardReplicationDesc` registered for the pair; the default
            (every group stored per rank) when the registration gave none.

        Raises:
            ValueError: If no descriptor is registered for the pair.
        """
        entry = self.require_registration(model_name, world_size, engine_id)
        return entry.shard_replication_desc

    def require_registration(
        self, model_name: str, world_size: int, engine_id: str | None = None
    ) -> LayoutDescEntry:
        """Return the selected registration or raise ValueError if unavailable."""
        entry = self.get_registration(model_name, world_size, engine_id)
        if entry is None:
            raise ValueError(
                f"No KV cache registered for model {model_name!r} with world "
                f"size {world_size}"
            )
        return entry

    def _matches(self, model: str, size: int) -> list[LayoutDescEntry]:
        entry = self._registry.get((model, size))
        if entry is not None:
            return [entry]
        return [
            entry
            for entry in self._registry.values()
            if entry.model_key == (model, size)
        ]

    def _find_entry(
        self, model: str, size: int, engine_id: str | None
    ) -> LayoutDescEntry | None:
        if engine_id is not None:
            entry = self._registry.get(_layout_key(model, size, engine_id))
            return (
                entry
                if entry is not None and entry.model_key == (model, size)
                else None
            )
        matches = self._matches(model, size)
        if not matches:
            return None
        first = matches[0]
        algorithm = first.token_hasher.hash_algorithm_name
        for other in matches[1:]:
            if first != other or other.token_hasher.hash_algorithm_name != algorithm:
                return None
        return first


class MPCacheServerContext:
    """Shared infrastructure for all engine modules.

    Holds the storage manager, token hasher, session manager, event bus,
    and layout descriptor registry. Modules receive this context at init
    and use it for shared operations.

    Args:
        storage_manager_config: Configuration for the storage manager.
        chunk_size: Immutable server minimum chunk size for KV cache operations.
            Clients resolve model-specific effective sizes before registration.
        hash_algorithm: Hash algorithm for token hashing.
        separate_object_groups: Whether to split kernel groups into one object
            group per sliding-window size at KV-cache registration. Default
            True.
        null_block_id: Engine block ID that denotes absent KV data.
        session_ttl_seconds: Idle seconds before a request session is reaped.
        requires_global_chunk_size: Whether registrations must use the server
            chunk size for CacheBlend or Coordinator compatibility.
    """

    def __init__(
        self,
        storage_manager_config: StorageManagerConfig,
        chunk_size: int = 256,
        hash_algorithm: str = "blake3",
        separate_object_groups: bool = True,
        full_sw_kv: bool = False,
        null_block_id: int = 0,
        session_ttl_seconds: float = SessionManager.DEFAULT_SESSION_TTL,
        requires_global_chunk_size: bool = False,
    ) -> None:
        self._default_chunk_size = chunk_size
        self._null_block_id = null_block_id
        self._hash_algorithm = hash_algorithm
        self._requires_global_chunk_size = requires_global_chunk_size
        self._separate_object_groups = separate_object_groups
        self._full_sw_kv = full_sw_kv

        self.shm_pool_info: ShmPoolInfo = self._compute_shm_pool_info(
            storage_manager_config
        )
        self._storage_manager = StorageManager(storage_manager_config)
        self._stores_unfull_chunks = any(
            m.config.tag == UNFULL_CHUNK_L1_TAG
            for m in self._storage_manager.l1_managers()
        )
        if not self._stores_unfull_chunks:
            logger.info(
                "No unfull-chunk L1 (--unfull-chunk-l1-size-gb 0): "
                "unfull chunks are not stored"
            )
        self._default_token_hasher = TokenHasher(
            chunk_size=chunk_size, hash_algorithm=hash_algorithm
        )
        self._session_manager = SessionManager(
            self._default_token_hasher, ttl=session_ttl_seconds
        )
        self._event_bus = get_event_bus()
        self._layout_desc_registry = LayoutDescRegistry()

    def close(self) -> None:
        """
        Tear down sessions and every storage manager, including its GDS context.
        """
        self._session_manager.close()
        self._storage_manager.close()

    @property
    def stores_unfull_chunks(self) -> bool:
        """Whether a STORE also writes the key's unfull chunk (its tail).

        True when the storage manager has an unfull-chunk L1
        (``--unfull-chunk-l1-size-gb`` above 0), the only place tails are
        kept. Without one the full chunks of the same STORE are still written.
        """
        return self._stores_unfull_chunks

    @property
    def default_chunk_size(self) -> int:
        """Return the immutable server minimum chunk size."""
        return self._default_chunk_size

    @property
    def hash_algorithm_name(self) -> str:
        """Hash algorithm used for token hashing."""
        return self._hash_algorithm

    def validate_chunk_size(self, chunk_size: int) -> None:
        """Validate an effective chunk size against server-wide constraints.

        Args:
            chunk_size: Effective logical tokens per registered chunk.

        Raises:
            ValueError: If the size is below the server chunk size, or
                differs from the server chunk size when one global size is
                required.
        """
        if chunk_size < self._default_chunk_size:
            raise ValueError(
                f"chunk_size must be at least the server minimum "
                f"{self._default_chunk_size}, got {chunk_size}"
            )
        if self._requires_global_chunk_size and chunk_size != self._default_chunk_size:
            raise ValueError(
                "CacheBlend or Coordinator requires one global chunk size: "
                f"the server uses {self._default_chunk_size}, but the KV cache "
                f"registration uses {chunk_size}. Configure --chunk-size to a "
                "value compatible with every connected model."
            )

    @property
    def null_block_id(self) -> int:
        """Engine block ID that denotes absent KV data."""
        return self._null_block_id

    @property
    def separate_object_groups(self) -> bool:
        """Whether to split kernel groups into per-sliding-window object groups."""
        return self._separate_object_groups

    @property
    def full_sw_kv(self) -> bool:
        """Whether sliding-window groups cache full per-chunk KV (no window cutting)."""
        return self._full_sw_kv

    @property
    def storage_manager(self) -> StorageManager:
        """The storage manager instance."""
        return self._storage_manager

    def get_read_owners(self, request_id: str) -> dict[ObjectKey, L1ManagerId] | None:
        """Get the exact prefetch owners for a request, or None for legacy single L1.

        Args:
            request_id: Request whose lookup acquired the read locks.

        Raises:
            ValueError: A multi-L1 retrieve has no live lookup session.
        """
        if not self._storage_manager.is_multi_l1:
            return None
        session = self._session_manager.get(request_id)
        if session is None:
            raise ValueError("Multi-L1 retrieve requires a live prefetch session")
        return session.get_prefetch_owners()

    @property
    def default_token_hasher(self) -> TokenHasher:
        """Return the token hasher built from the server defaults."""
        return self._default_token_hasher

    @property
    def session_manager(self) -> SessionManager:
        """The session manager for request lifecycle tracking."""
        return self._session_manager

    @property
    def event_bus(self) -> EventBus:
        """The event bus for observability events."""
        return self._event_bus

    @property
    def layout_desc_registry(self) -> LayoutDescRegistry:
        """Return the registered layouts and their hashing metadata."""
        return self._layout_desc_registry

    def resolve_obj_keys(
        self,
        key: IPCCacheServerKey,
        object_group_ids: list[int],
        token_hasher: TokenHasher,
        engine_id: str | None = None,
    ) -> list[list[ObjectKey]]:
        """Resolve per-object-group object keys from an IPC cache key.

        Uses the session manager to track token state and the token hasher
        to compute chunk hashes for the requested range; a key carrying
        client-computed chunk hashes supplies them directly. A partial chunk
        past the last chunk boundary is not included; see
        :meth:`resolve_unfull_chunk_obj_keys`.

        Args:
            key: IPC cache key describing model/session/token range.
            object_group_ids: Object group ids to produce keys for.
            token_hasher: Hasher registered for the key's model and world size.
            engine_id: Optional ID from the worker registration.

        Returns:
            The i-th element is the list of ObjectKeys for
            ``object_group_ids[i]``.

        Raises:
            ValueError: If ``key.worker_id`` is ``None``, no KV cache is
                registered for the key's ``(model_name, world_size)``, or
                the key carries chunk hashes while cache events need token
                ids or not one per complete chunk of ``[0, end)`` (see
                :func:`check_chunk_hash_key`).
        """
        check_chunk_hash_key(self, key)
        registration = self.layout_desc_registry.require_registration(
            key.model_name, key.world_size, engine_id
        )
        shard_replication_desc = registration.shard_replication_desc
        chunk_size = token_hasher.chunk_size
        session = self.session_manager.get_or_create(key.request_id, token_hasher)
        session.update_from_key(key)
        if session.lookup_ipc_key is None:
            session.lookup_ipc_key = key.no_worker_id_version()
            session.lookup_layout = registration
        # A partial chunk past the last chunk boundary is not a full chunk;
        # an unfull chunk's key comes from resolve_unfull_chunk_obj_keys.
        full_chunk_end = key.end - key.end % chunk_size
        chunk_hashes = [
            TokenHasher.hash_to_bytes(h)
            for h in session.get_hashes(key.start, full_chunk_end)
        ]
        if key.worker_id is None:
            raise ValueError("Must resolve keys with worker_id != None")
        return ipc_key_to_object_keys(
            key, chunk_hashes, object_group_ids, shard_replication_desc
        )

    def resolve_unfull_chunk_obj_keys(
        self,
        key: IPCCacheServerKey,
        object_group_ids: list[int],
        token_hasher: TokenHasher,
        engine_id: str | None = None,
    ) -> list[ObjectKey]:
        """Resolve the object key of the unfull chunk that ends ``key``'s range.

        Args:
            key: IPC cache key whose ``end`` is not chunk-aligned (see
                :meth:`IPCCacheServerKey.has_unfull_chunk`).
            object_group_ids: Object group ids to produce keys for.
            token_hasher: Hasher registered for the key's model and world size.
            engine_id: Optional ID from the worker registration.

        Returns:
            One object key per entry of ``object_group_ids``, in order. Each
            key is tagged with the registration's effective full chunk size
            and marked ``UNFULL_CHUNK_ATTRIBUTE``: the write policy places it in
            the unfull-chunk L1, and it is never stored to L2.
            When this unfull chunk replaces an older one that the request's
            own lookup locked, each key also carries that one's hash in
            ``REPLACES_UNFULL_CHUNK_ATTRIBUTE``.

        Raises:
            ValueError: If ``key.worker_id`` is ``None`` or ``key.end`` is
                chunk-aligned.
        """
        if key.worker_id is None:
            raise ValueError("Must resolve keys with worker_id != None")
        session = self.session_manager.get_or_create(key.request_id, token_hasher)
        session.set_tokens(key.token_bytes)
        unfull_hash = TokenHasher.hash_to_bytes(session.get_unfull_chunk_hash(key.end))
        unfull_keys = [
            group_keys[0]
            for group_keys in ipc_key_to_object_keys(
                key,
                [unfull_hash],
                object_group_ids,
                self.layout_desc_registry.find_shard_replication_desc(
                    key.model_name, key.world_size, engine_id
                ),
                token_hasher.chunk_size,
            )
        ]
        replaced_hash = self._replaced_unfull_chunk_hash(
            key, session, unfull_hash, token_hasher.chunk_size
        )
        # Each key owns its extra_attributes copy.
        for unfull_key in unfull_keys:
            unfull_key.extra_attributes[UNFULL_CHUNK_ATTRIBUTE] = True
            if replaced_hash is not None:
                unfull_key.extra_attributes[REPLACES_UNFULL_CHUNK_ATTRIBUTE] = (
                    replaced_hash
                )
        return unfull_keys

    @staticmethod
    def _replaced_unfull_chunk_hash(
        key: IPCCacheServerKey,
        session: Session,
        unfull_hash: bytes,
        chunk_size: int,
    ) -> bytes | None:
        """Find the older unfull chunk saved by the request from the earlier
        rounds that will be invalidated and replaced by this request.

        Args:
            key: The key whose unfull chunk is being resolved.
            session: The request's session, as its lookup left it, with its
                tokens set from ``key``.
            unfull_hash: The hash of the unfull chunk ending ``key``.
            chunk_size: Effective full chunk size of the registered context.

        Returns:
            The old unfull chunk's hash, or None when ``key.end`` is off the
            grid (a longer prompt's lookup never probes it), the request's
            lookup locked no unfull chunk below ``key.end``, or the unfull
            chunk ending ``key`` is the one it locked (a retrieve, or a
            store of the same tokens).
        """
        lookup_key = session.lookup_ipc_key
        if lookup_key is None or session.prefetch_hit_chunks < 0:
            return None
        grid = int(
            (lookup_key.request_configs or {}).get("lmcache.hint.unfull_chunk_grid", 0)
        )
        if not grid or key.end % grid:
            return None
        locked = {obj_key.chunk_hash for obj_key in session.get_prefetch_owners()}
        if unfull_hash in locked:
            return None
        hit_tokens = session.prefetch_hit_chunks * chunk_size
        last_boundary = min(lookup_key.end, hit_tokens + chunk_size - 1, key.end - 1)
        # The lookup's candidates, as it ordered them: its exact end, then
        # its grid points, longest first.
        candidates = (
            [lookup_key.end] if hit_tokens < lookup_key.end <= last_boundary else []
        )
        candidates.extend(
            boundary
            for boundary in range(last_boundary // grid * grid, hit_tokens, -grid)
            if boundary != lookup_key.end
        )
        for boundary in candidates:
            candidate = TokenHasher.hash_to_bytes(
                session.get_unfull_chunk_hash(boundary)
            )
            if candidate in locked:
                return candidate
        return None

    @staticmethod
    def _compute_shm_pool_info(
        storage_manager_config: StorageManagerConfig,
    ) -> ShmPoolInfo:
        """Compute normalized SHM pool metadata from storage config.

        Returns an empty pool (disabled SHM transport) when ``shm_name`` is
        empty or lazy memory mode is enabled. Otherwise strips any leading ``/``
        and ensures the name starts with ``lmcache_l1_pool_``.
        """
        if len(storage_manager_config.l1_manager_configs) != 1:
            return {"shm_name": "", "pool_size": 0}
        mem_cfg = storage_manager_config.l1_manager_config.memory_config
        shm_name = mem_cfg.shm_name or ""
        if not shm_name or mem_cfg.use_lazy or mem_cfg.devdax_path:
            return {"shm_name": "", "pool_size": 0}
        bare = shm_name.lstrip("/")
        if not bare.startswith("lmcache_l1_pool_"):
            shm_name = f"lmcache_l1_pool_{bare}"
        return {"shm_name": shm_name, "pool_size": mem_cfg.size_in_bytes}
