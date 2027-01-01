# SPDX-License-Identifier: Apache-2.0
"""Engine-driven KV cache transfer operations for the MPCacheServer."""

# Standard
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from functools import partial
from typing import Any
import threading
import time

# Third Party
import torch

# First Party
from lmcache.v1.common.attn_window import AttnWindowDesc
from lmcache.v1.common.custom_types import (
    IPCCacheServerKey,
    PrepareRetrieveResponse,
    PrepareStoreResponse,
    RegisterEngineDrivenContextPayload,
    RegisterEngineDrivenContextResponse,
)
from lmcache.v1.common.logging import init_logger
from lmcache.v1.common.periodic_thread import (
    ThreadLevel,
    ThreadRunSummary,
    create_periodic_thread,
)
from lmcache.v1.common.token_hasher import TokenHasher
from lmcache.v1.common.transfer_context import EngineDrivenContextMetadata
from lmcache.v1.common.utils import _lmcache_nvtx_annotate
from lmcache.v1.distributed.api import (
    L1ManagerId,
    MemoryLayoutDesc,
    ObjectKey,
    get_request_tags,
)
from lmcache.v1.mp_observability.event import Event, EventType, next_transfer_key
from lmcache.v1.multiprocess.engine_context import MPCacheServerContext, ShmPoolInfo
from lmcache.v1.multiprocess.engine_module import (
    DiscoverableModule,
    EngineModule,
    InstanceLivenessTarget,
    ModuleBuildContext,
    drop_mirrored_instance_state,
)
from lmcache.v1.multiprocess.request_handler import HandlerType, request_handler
from lmcache.v1.transport.errors import InvalidRequestError

# Local
from .server_transfer import (
    ShmTransferStrategy,
    TransferKey,
    TransferStrategy,
    abort_shm_write,
    create_transfer_strategy,
)

logger = init_logger(__name__)

_TRANSFER_OBSERVATION_TIMEOUT_SECONDS = 120.0
_DEFAULT_SHM_WRITE_TTL_SECONDS = 600.0


def _resolve_shm_write_ttl_seconds(storage_manager: Any) -> float:
    """Return the minimum positive L1 write-lease TTL, or the 600s default."""
    l1_managers_fn = getattr(storage_manager, "l1_managers", None)
    if not callable(l1_managers_fn):
        return _DEFAULT_SHM_WRITE_TTL_SECONDS
    try:
        managers = l1_managers_fn()
    except Exception:
        return _DEFAULT_SHM_WRITE_TTL_SECONDS
    ttls: list[float] = []
    if isinstance(managers, Iterable):
        for manager in managers:
            config = getattr(manager, "config", None)
            ttl = getattr(config, "write_ttl_seconds", None)
            if isinstance(ttl, (int, float)) and not isinstance(ttl, bool) and ttl > 0:
                ttls.append(float(ttl))
    return min(ttls) if ttls else _DEFAULT_SHM_WRITE_TTL_SECONDS


@dataclass
class EngineDrivenContextEntry:
    """Registered non-GPU context metadata for a single worker instance.

    Attributes:
        metadata: Layout metadata describing the non-CUDA chunk format.
        model_name: The name of the model associated with this context.
        world_size: The world size associated with this context.
        token_hasher: Registered hasher that defines the effective chunk size.
        last_seen: ``time.monotonic()`` of the most recent activity from this
            instance (register, PING, prepare/commit). Drives reaping.
        worker_set_id: ID shared by workers that can be unregistered together.
        has_liveness_signal: True once the instance has sent at least one
            PING. Selects the reap window. Latched only by PING.
    """

    metadata: EngineDrivenContextMetadata
    model_name: str
    world_size: int
    token_hasher: TokenHasher
    last_seen: float = 0.0
    has_liveness_signal: bool = False
    worker_set_id: str | None = None
    engine_id: str | None = None

    @property
    def chunk_size(self) -> int:
        """Return the effective logical tokens per LMCache chunk."""
        return self.token_hasher.chunk_size


class EngineDrivenTransferModule(
    DiscoverableModule, InstanceLivenessTarget, EngineModule
):
    """Handles Engine-driven KV cache transfer operations.

    Owns non-GPU context registrations and provides handlers for
    register, unregister, prepare/commit store, and prepare/commit retrieve
    of CPU-serialized KV caches. Publishes MP transfer events from successful
    preparation through commit, including worker copies and RPC overhead.
    Owns a periodic task that expires abandoned observations independently of
    worker reaping; ``close`` stops it before releasing module state.

    Args:
        ctx: The shared engine context.
    """

    module_name = "engine_driven_transfer"
    _liveness_targets: Iterable[InstanceLivenessTarget] = ()

    @classmethod
    def create(cls, build_ctx: ModuleBuildContext) -> EngineModule | None:
        """Build unless the transfer mode excludes the engine-driven path."""
        mode = build_ctx.mp_config.supported_transfer_mode
        if mode == "lmcache_driven":
            return None
        module = cls(build_ctx.engine_context)
        module._liveness_targets = build_ctx.liveness_targets
        build_ctx.registration_targets["register_kv_cache_engine_driven_context"] = (
            module
        )
        return module

    def __init__(self, ctx: MPCacheServerContext) -> None:
        self._ctx = ctx
        self._engine_driven_contexts: dict[int, EngineDrivenContextEntry] = {}
        self._strategies: dict[int, TransferStrategy] = {}
        # Guards _engine_driven_contexts and _strategies together (the reaper
        # mutates them outside the request handlers). Leaf lock, never held
        # with _pending_shm_lock.
        self._lock = threading.Lock()
        # Reserved keys of each pending SHM store, mapped to their L1 owner.
        self._pending_shm_writes: dict[TransferKey, dict[ObjectKey, L1ManagerId]] = {}
        self._pending_shm_write_times: dict[TransferKey, float] = {}
        self._shm_write_ttl_seconds = _resolve_shm_write_ttl_seconds(
            self._ctx.storage_manager
        )
        self._pending_shm_reads: dict[TransferKey, list[ObjectKey]] = {}
        self._pending_shm_lock = threading.Lock()
        self._shm_pool_info: ShmPoolInfo = self._ctx.shm_pool_info
        # Values retain the START event and monotonic preparation time.
        # Includes request_id because IPCCacheServerKey equality excludes it.
        self._pending_transfers: dict[
            tuple[EventType, int, str, IPCCacheServerKey], tuple[Event, float]
        ] = {}
        self._unread_retrieve_pages: dict[
            tuple[int, str, IPCCacheServerKey],
            tuple[int, "list[list[ObjectKey]] | None", list[int]],
        ] = {}
        self._observation_cleanup = create_periodic_thread(
            name=f"lmcache-mp-transfer-observations-{id(self):x}",
            interval=_TRANSFER_OBSERVATION_TIMEOUT_SECONDS / 4,
            execute_fn=self._cleanup_expired_transfer_observations,
            level=ThreadLevel.MEDIUM,
        )
        self._observation_cleanup.start()

    @property
    def context(self) -> MPCacheServerContext:
        """Return the shared engine context. Exposed for testing only."""
        return self._ctx

    def report_status(self) -> dict:
        """Return non-GPU transfer module status information.

        Returns:
            A dict containing registered non-CUDA instance IDs and
            per-instance context metadata.
        """
        registered_non_cuda_ids: list[int] = []
        non_cuda_context_meta: dict[str, dict] = {}

        with self._lock:
            entries = dict(self._engine_driven_contexts)
        for instance_id, entry in entries.items():
            registered_non_cuda_ids.append(instance_id)
            non_cuda_context_meta[str(instance_id)] = {
                "model_name": entry.model_name,
                "world_size": entry.world_size,
                "block_size": entry.metadata.block_size,
                "use_mla": entry.metadata.use_mla,
            }

        return {
            "registered_non_cuda_instance_ids": registered_non_cuda_ids,
            "non_cuda_context_meta": non_cuda_context_meta,
        }

    def close(self) -> None:
        """Stop observation cleanup, release registrations and end observations."""
        self._observation_cleanup.stop()
        with self._lock:
            self._engine_driven_contexts.clear()
            self._strategies.clear()
            pending = list(self._pending_transfers.values())
            self._pending_transfers.clear()
            self._unread_retrieve_pages.clear()
        with self._pending_shm_lock:
            self._pending_shm_writes.clear()
            self._pending_shm_write_times.clear()
            self._pending_shm_reads.clear()
        for event, _ in pending:
            self._publish_transfer_end(event, False)

    def touch_instance(self, instance_id: int) -> bool:
        """Refresh the worker's last-seen time and mark it ping-proven.

        A no-op if the instance is not tracked.

        Args:
            instance_id: The worker instance ID.

        Returns:
            True if the registration exists, otherwise False.
        """
        now = time.monotonic()
        with self._lock:
            entry = self._engine_driven_contexts.get(instance_id)
            if entry is not None:
                entry.last_seen = now
                entry.has_liveness_signal = True
            return entry is not None

    def list_worker_sets(self) -> list[str]:
        """Return the worker-set IDs of current registrations."""
        with self._lock:
            return sorted(
                {
                    entry.worker_set_id
                    for entry in self._engine_driven_contexts.values()
                    if entry.worker_set_id
                }
            )

    def tracked_instance_count(self) -> int:
        """Return the number of currently registered non-GPU instances."""
        with self._lock:
            return len(self._engine_driven_contexts)

    def reap_stale_instances(
        self, reap_timeout_s: float, registration_grace_s: float
    ) -> list[int]:
        """Reap silent registrations and release their resources.

        A ping-proven instance is judged against ``reap_timeout_s``; one that
        has never pinged against the larger ``registration_grace_s``.

        Args:
            reap_timeout_s: Silence budget for ping-proven instances.
            registration_grace_s: Silence budget for never-pinged instances.

        Returns:
            The instance IDs reaped this scan.
        """
        now = time.monotonic()
        reaped: list[tuple[int, EngineDrivenContextEntry]] = []
        with self._lock:
            stale_ids = [
                iid
                for iid, entry in self._engine_driven_contexts.items()
                if now - entry.last_seen
                > (
                    reap_timeout_s
                    if entry.has_liveness_signal
                    else registration_grace_s
                )
            ]
            for iid in stale_ids:
                entry = self._engine_driven_contexts.pop(iid)
                self._strategies.pop(iid, None)
                reaped.append((iid, entry))
        for iid, entry in reaped:
            self._release_entry(iid, entry)
            logger.warning(
                "Reaped non-GPU instance %d: silent for %.1fs (pinged=%s)",
                iid,
                now - entry.last_seen,
                entry.has_liveness_signal,
            )
        return [iid for iid, _ in reaped]

    def _resolve_for_transfer(
        self, instance_id: int
    ) -> tuple[EngineDrivenContextEntry, TransferStrategy]:
        """Return (entry, strategy) for a transfer, refreshing last_seen.

        Pair-atomicity guarantees the entry exists whenever the strategy
        does. Refreshes last_seen (no latch) so an active worker is not
        reaped mid-transfer.

        Args:
            instance_id: The worker instance ID.

        Returns:
            The entry and its transfer strategy.

        Raises:
            ValueError: If the instance is not registered (or was reaped).
        """
        now = time.monotonic()
        with self._lock:
            entry = self._engine_driven_contexts.get(instance_id)
            strategy = self._strategies.get(instance_id)
            if entry is None or strategy is None:
                raise ValueError(
                    "non-GPU context not registered (or reaped) for "
                    f"instance ID {instance_id}"
                )
            entry.last_seen = now
            return entry, strategy

    def _release_entry(self, instance_id: int, entry: EngineDrivenContextEntry) -> None:
        """Release resources for a popped entry (run outside the lock).

        Closes pending transfer observations, sweeps the instance's pending
        SHM transfers and unregisters its layout descriptor.

        Args:
            instance_id: The popped instance ID.
            entry: The popped entry.
        """
        with self._lock:
            stale = [k for k in self._pending_transfers if k[1] == instance_id]
            pending = [self._pending_transfers.pop(k) for k in stale]
            unread = [
                (k[2], self._unread_retrieve_pages.pop(k))
                for k in list(self._unread_retrieve_pages)
                if k[0] == instance_id
            ]
        for event, _ in pending:
            self._publish_transfer_end(event, False)
        for key, pages in unread:
            self._release_pages_from(key, entry, *pages)
        with self._pending_shm_lock:
            stale_writes = [k for k in self._pending_shm_writes if k[0] == instance_id]
            stale_reads = [k for k in self._pending_shm_reads if k[0] == instance_id]
            write_owners = [self._pending_shm_writes.pop(k) for k in stale_writes]
            for k in stale_writes:
                self._pending_shm_write_times.pop(k, None)
            read_obj_keys = [self._pending_shm_reads.pop(k) for k in stale_reads]

        for owners in write_owners:
            if owners:
                self._ctx.storage_manager.finish_write(
                    list(owners.keys()), l1_owners=owners
                )
        for obj_keys in read_obj_keys:
            if obj_keys:
                self._ctx.storage_manager.finish_read(obj_keys)

        self._ctx.layout_desc_registry.unregister(
            entry.model_name, entry.world_size, entry.engine_id
        )

    @staticmethod
    def _make_transfer_key(key: IPCCacheServerKey, instance_id: int) -> TransferKey:
        return (instance_id, key, tuple(get_request_tags(key.request_configs).items()))

    def _resolve_single_group_obj_keys(
        self,
        key: IPCCacheServerKey,
        token_hasher: TokenHasher,
        engine_id: str | None = None,
    ) -> list[ObjectKey]:
        """Resolve object keys for the single object group used by
        non-GPU transfers."""
        return self._ctx.resolve_obj_keys(key, [0], token_hasher, engine_id)[0]

    def _group_keys_for(
        self, entry: "EngineDrivenContextEntry", key: IPCCacheServerKey
    ) -> "list[list[ObjectKey]] | None":
        """Return group-major keys for any explicit group layouts, else None."""
        layouts = entry.metadata.group_layouts
        if not layouts:
            return None
        return self._ctx.resolve_obj_keys(
            key, list(range(len(layouts))), entry.token_hasher, entry.engine_id
        )

    @request_handler()
    def register_kv_cache_engine_driven_context(
        self,
        payload: RegisterEngineDrivenContextPayload,
    ) -> RegisterEngineDrivenContextResponse:
        """Register non-CUDA KV layout metadata for non-GPU context mode.

        The worker context retains the layout registry's token hasher for
        transfer sessions and chunk arithmetic.

        Args:
            payload: Struct containing all registration fields
                (instance_id, model_name, world_size, block_size,
                num_layers, hidden_dim_size, dtype_str, use_mla, chunk_size,
                num_physical_slots, group_layouts, worker_set_id, engine_id,
                inline_only).

        Raises:
            ValueError: If the payload has an invalid dtype, chunk geometry,
                or metadata that conflicts with an existing registration.
        """
        worker_set_id = payload.worker_set_id or None
        shm_name = self._shm_pool_info["shm_name"]
        pool_size = self._shm_pool_info["pool_size"]
        self._ctx.validate_chunk_size(payload.chunk_size)
        if payload.block_size <= 0:
            raise ValueError(f"block_size must be positive, got {payload.block_size}")
        if payload.chunk_size % payload.block_size:
            raise ValueError(
                f"chunk_size {payload.chunk_size} must be a multiple of "
                f"block_size {payload.block_size}"
            )

        num_physical_slots = payload.num_physical_slots
        if num_physical_slots <= 0:
            raise ValueError(
                f"num_physical_slots must be positive, got {num_physical_slots}"
            )

        now = time.monotonic()
        with self._lock:
            existing = self._engine_driven_contexts.get(payload.instance_id)
            if existing is not None:
                if existing.worker_set_id != worker_set_id:
                    raise InvalidRequestError(
                        "worker_set_id cannot change for a registered instance"
                    )
                if (
                    existing.model_name != payload.model_name
                    or existing.world_size != payload.world_size
                    or existing.chunk_size != payload.chunk_size
                    or existing.engine_id != payload.engine_id
                ):
                    raise ValueError(
                        f"Instance {payload.instance_id} is already registered "
                        f"with model={existing.model_name!r}, "
                        f"world_size={existing.world_size}, "
                        f"chunk_size={existing.chunk_size}"
                    )
                existing.last_seen = now
                logger.info(
                    "Instance %d already registered (non-GPU); refreshing liveness",
                    payload.instance_id,
                )
                uses_shm = isinstance(
                    self._strategies[payload.instance_id], ShmTransferStrategy
                )
                return RegisterEngineDrivenContextResponse(
                    shm_name=shm_name if uses_shm else "",
                    pool_size=pool_size if uses_shm else 0,
                    null_block_id=self._ctx.null_block_id,
                )

        if payload.inline_only:
            shm_name, pool_size = "", 0

        dtype = getattr(torch, payload.dtype_str, None)
        if dtype is None or not isinstance(dtype, torch.dtype):
            raise ValueError(
                f"Invalid dtype_str '{payload.dtype_str}': must be a valid torch dtype "
                "attribute name (e.g. 'float16' for torch.float16, "
                "'bfloat16' for torch.bfloat16, 'float32' for torch.float32)."
            )

        shape = (
            torch.Size(
                [payload.num_layers, num_physical_slots, payload.hidden_dim_size]
            )
            if payload.use_mla
            else torch.Size(
                [2, payload.num_layers, num_physical_slots, payload.hidden_dim_size]
            )
        )
        layout_desc = MemoryLayoutDesc(shapes=[shape], dtypes=[dtype])
        group_layouts: list[MemoryLayoutDesc] | None = None
        if payload.group_layouts:
            group_layouts = []
            for gl in payload.group_layouts:
                g_dtype = getattr(torch, gl.dtype_str, None)
                if g_dtype is None or not isinstance(g_dtype, torch.dtype):
                    raise ValueError(
                        f"Invalid group dtype_str '{gl.dtype_str}' in "
                        "engine-driven registration"
                    )
                g_slots = gl.num_physical_slots
                if g_slots <= 0:
                    raise ValueError(
                        f"Group num_physical_slots must be positive, got {g_slots}"
                    )
                # Plane count is per group: a two-plane K/V group can sit
                # beside a one-plane index cache. Legacy workers report 0, so
                # fall back to the top-level flag they were sized by.
                g_single_plane = gl.kv_size == 1 if gl.kv_size else payload.use_mla
                g_shape = (
                    torch.Size([gl.num_layers, g_slots, gl.hidden_dim_size])
                    if g_single_plane
                    else torch.Size([2, gl.num_layers, g_slots, gl.hidden_dim_size])
                )
                group_layouts.append(
                    MemoryLayoutDesc(shapes=[g_shape], dtypes=[g_dtype])
                )
        group_windows: list[int] | None = None
        if payload.group_layouts:
            group_windows = []
            for gl in payload.group_layouts:
                if gl.window_chunks < 0:
                    raise ValueError(
                        f"Invalid group window_chunks {gl.window_chunks} in "
                        "engine-driven registration"
                    )
                group_windows.append(gl.window_chunks or -1)
        metadata = EngineDrivenContextMetadata(
            layout_desc=layout_desc,
            block_size=payload.block_size,
            use_mla=payload.use_mla,
            group_layouts=group_layouts,
            group_windows=group_windows,
        )
        if group_layouts:
            # The lookup/prefetch path fans its object-group lookups out over
            # the registered AttnWindowDesc's group count. A hybrid-KV worker
            # stores and retrieves ``len(group_layouts)`` object groups, but the
            # default single-group desc makes lookup prefetch only group 0 --
            # every later group then misses at retrieve (unsafe_read finds no
            # read-locked objects) and vLLM consumes the unloaded blocks. Match
            # the desc's group count to the worker's, with each group's own
            # window and kind: sliding-window and recurrent-state groups need
            # only their trailing chunks for a hit, and the worker never stores
            # their all-null earlier chunks, so a full-prefix window would make
            # every lookup on such a model miss.
            assert group_windows is not None
            attn_desc = AttnWindowDesc(
                num_chunks_in_sw=group_windows,
                world_size=payload.world_size,
                group_kinds=tuple(
                    "recurrent" if gl.recurrent else "attention"
                    for gl in payload.group_layouts
                ),
            )
            self._ctx.layout_desc_registry.register(
                payload.model_name,
                payload.world_size,
                layout_desc,
                payload.chunk_size,
                self._ctx.hash_algorithm_name,
                attn_desc=attn_desc,
                group_layout_descs=dict(enumerate(group_layouts)),
                engine_id=payload.engine_id,
            )
        else:
            self._ctx.layout_desc_registry.register(
                payload.model_name,
                payload.world_size,
                layout_desc,
                payload.chunk_size,
                self._ctx.hash_algorithm_name,
                engine_id=payload.engine_id,
            )
        token_hasher = self._ctx.layout_desc_registry.get_token_hasher(
            payload.model_name, payload.world_size, payload.engine_id
        )
        # Build the entry and strategy outside the lock, then insert the pair
        # atomically so a concurrent reap can never strand one without the
        # other. REGISTER is SERIALIZED, so it is the sole inserter.
        entry = EngineDrivenContextEntry(
            metadata=metadata,
            model_name=payload.model_name,
            world_size=payload.world_size,
            token_hasher=token_hasher,
            last_seen=now,
            has_liveness_signal=False,
            worker_set_id=worker_set_id,
            engine_id=payload.engine_id,
        )
        strategy: TransferStrategy = create_transfer_strategy(
            self._ctx.storage_manager,
            read_owner_resolver=self._ctx.get_read_owners,
            shm_name=shm_name,
            pool_size=pool_size,
            pending_writes=self._pending_shm_writes,
            pending_reads=self._pending_shm_reads,
            pending_lock=self._pending_shm_lock,
            transfer_key_factory=self._make_transfer_key,
            pending_write_times=self._pending_shm_write_times,
            write_ttl_seconds=self._shm_write_ttl_seconds,
            clock=lambda: time.monotonic(),
        )
        with self._lock:
            self._engine_driven_contexts[payload.instance_id] = entry
            self._strategies[payload.instance_id] = strategy

        logger.info(
            "Registered non-GPU context for instance %d (model=%s, world_size=%d)",
            payload.instance_id,
            payload.model_name,
            payload.world_size,
        )
        return RegisterEngineDrivenContextResponse(
            shm_name=shm_name,
            pool_size=pool_size,
            null_block_id=self._ctx.null_block_id,
        )

    @request_handler(operation="unregister_kv_cache_engine_driven_context")
    def unregister_kv_cache(
        self, instance_id: int | None = None, worker_set_id: str | None = None
    ) -> None:
        """Remove one instance or every current registration in a worker set.

        For set cleanup, the caller must confirm all workers have stopped.

        Args:
            instance_id: Individual worker ID, mutually exclusive with the set.
            worker_set_id: Non-empty opaque execution-unit ID, or None.

        Raises:
            InvalidRequestError: Unless exactly one valid target is supplied.
        """
        if (instance_id is None) == (worker_set_id is None) or worker_set_id == "":
            raise InvalidRequestError(
                "Specify exactly one instance_id or non-empty worker_set_id"
            )
        with self._lock:
            ids = (
                [instance_id]
                if instance_id is not None
                else [
                    iid
                    for iid, entry in self._engine_driven_contexts.items()
                    if entry.worker_set_id == worker_set_id
                ]
            )
            popped = [
                (iid, self._engine_driven_contexts.pop(iid))
                for iid in ids
                if iid in self._engine_driven_contexts
            ]
            for iid, _ in popped:
                self._strategies.pop(iid, None)
        if not popped and instance_id is not None:
            logger.warning(
                "No registered non-GPU context found for instance ID %d",
                instance_id,
            )
        if worker_set_id is not None and popped:
            logger.warning(
                "Unregistering worker set %r. All workers must have stopped",
                worker_set_id,
            )
        for iid, entry in popped:
            self._release_entry(iid, entry)
            logger.info("Unregistered non-CUDA context for instance ID %d", iid)
        if worker_set_id is not None:
            drop_mirrored_instance_state(
                self._liveness_targets, (iid for iid, _ in popped)
            )
            logger.info(
                "Worker set %r released %d engine-driven instances",
                worker_set_id,
                len(popped),
            )

    @request_handler(
        HandlerType.BLOCKING,
        requires_client_affinity=True,
    )
    @_lmcache_nvtx_annotate
    def prepare_store(
        self,
        key: IPCCacheServerKey,
        instance_id: int,
        skipped_chunks: tuple[tuple[int, ...], ...] = (),
    ) -> PrepareStoreResponse:
        """Prepare a store and begin observing a non-empty worker transfer.

        Args:
            key: Cache key for the token range to store.
            instance_id: Worker instance identifier.
            skipped_chunks: Per LMCache group, the chunk positions the worker
                will not store because every engine block in them is the null
                block. Empty means none; otherwise one entry per registered
                group. Only grouped-protocol workers send it.

        Returns:
            PrepareStoreResponse with empty slots for inline mode.

        Raises:
            ValueError: If ``skipped_chunks`` does not have one entry per
                registered group or names a chunk outside the key's range.
        """
        entry, strategy = self._resolve_for_transfer(instance_id)
        group_keys = self._group_keys_for(entry, key)
        if skipped_chunks:
            if group_keys is None or len(skipped_chunks) != len(group_keys):
                raise ValueError(
                    f"skipped_chunks has {len(skipped_chunks)} groups for "
                    f"{0 if group_keys is None else len(group_keys)} registered "
                    f"groups (instance_id={instance_id})"
                )
            for gid, (skips, g_keys) in enumerate(
                zip(skipped_chunks, group_keys, strict=True)
            ):
                if any(not 0 <= idx < len(g_keys) for idx in skips):
                    raise ValueError(
                        f"skipped_chunks for group {gid} is outside its "
                        f"{len(g_keys)} chunks (instance_id={instance_id})"
                    )
        response = strategy.prepare_store(
            key=key,
            instance_id=instance_id,
            context=entry.metadata,
            resolve_obj_keys=partial(
                self._resolve_single_group_obj_keys, engine_id=entry.engine_id
            ),
            token_hasher=entry.token_hasher,
            group_keys=group_keys,
            skipped_chunks=skipped_chunks,
        )
        session = self._ctx.session_manager.get_or_create(
            key.request_id, entry.token_hasher
        )
        session.extras["store_start_time"] = time.perf_counter()
        self._start_transfer(
            key,
            instance_id,
            entry,
            EventType.MP_STORE_START,
            response.context,
            group_keys,
            skipped_chunks,
        )
        return response

    @request_handler(
        HandlerType.BLOCKING,
        requires_client_affinity=True,
    )
    @_lmcache_nvtx_annotate
    def commit_store(
        self,
        key: IPCCacheServerKey,
        instance_id: int,
        cpu_data: bytes,
        chunk_start: int = 0,
        chunk_count: int = 0,
    ) -> bool:
        """Commit CPU chunks and publish completion, including failed commits.

        A large inline store arrives as several pages of the same prepared
        key. The transfer completes on the page that reaches the last chunk,
        or on the first failed page.

        Args:
            key: Cache key for the token range to store.
            instance_id: Worker instance identifier.
            cpu_data: Typed inline CPU tensor payload produced by the worker.
            chunk_start: First chunk position of this page within ``key``.
            chunk_count: Chunks in this page; ``0`` means through the last
                chunk, so the default commits the whole range.

        Returns:
            ``True`` when all reserved objects are written, otherwise ``False``.

        Raises:
            ValueError: If no non-GPU context is registered for the given
                instance ID, or the page is outside the key's chunks.
        """
        entry, strategy = self._resolve_for_transfer(instance_id)
        chunk_size = entry.chunk_size
        last_page = chunk_count == 0
        session = self._ctx.session_manager.get_or_create(
            key.request_id, entry.token_hasher
        )
        resolve_obj_keys = partial(
            self._resolve_single_group_obj_keys, engine_id=entry.engine_id
        )
        st = None
        result = False
        try:
            chunk_range = self._page_range(key, chunk_start, chunk_count, chunk_size)
            result = strategy.commit_store(
                key=key,
                instance_id=instance_id,
                cpu_data=cpu_data,
                context=entry.metadata,
                resolve_obj_keys=resolve_obj_keys,
                token_hasher=entry.token_hasher,
                group_keys=self._group_keys_for(entry, key),
                chunk_range=chunk_range,
            )
        finally:
            if last_page or not result:
                st = session.extras.pop("store_start_time", None)
                self._finish_transfer(
                    key, instance_id, EventType.MP_STORE_START, result
                )
        if last_page and st is not None and result:
            num_tokens = len(resolve_obj_keys(key, entry.token_hasher)) * chunk_size
            logger.info(
                "Stored %d tokens in %.3f seconds",
                num_tokens,
                time.perf_counter() - st,
            )
        return result

    def _page_range(
        self,
        key: IPCCacheServerKey,
        chunk_start: int,
        chunk_count: int,
        chunk_size: int,
    ) -> tuple[int, int]:
        """Resolve a page to ``[start, end)`` chunk positions within ``key``.

        Raises:
            ValueError: If the page is outside the key's chunks.
        """
        total = (key.end - key.start) // chunk_size
        end = total if chunk_count == 0 else chunk_start + chunk_count
        if chunk_start < 0 or chunk_count < 0 or end > total or chunk_start > end:
            raise ValueError(
                f"chunk page start={chunk_start} count={chunk_count} is outside "
                f"the key's {total} chunks"
            )
        return chunk_start, end

    @request_handler(
        HandlerType.BLOCKING,
        requires_client_affinity=True,
    )
    @_lmcache_nvtx_annotate
    def prepare_retrieve(
        self,
        key: IPCCacheServerKey,
        instance_id: int,
        chunk_start: int = 0,
        chunk_count: int = 0,
    ) -> PrepareRetrieveResponse:
        """Prepare prefetched chunks and begin observing a successful transfer.

        A large inline retrieve is read as several pages. Windows are
        computed over the whole key, so each page returns its part of every
        group's window. The transfer starts on the first page. A page that
        fails, or succeeds without inline data (an SHM server's answer, which
        an inline worker cannot read), ends it and releases the read locks of
        the pages after it, which the worker no longer requests. If the worker
        stops after a successful page instead, ``commit_retrieve`` releases the
        unread pages and records the transfer as failed.

        Args:
            key: Cache key for the token range to retrieve.
            instance_id: Worker instance identifier.
            chunk_start: First chunk position of this page within ``key``.
            chunk_count: Chunks in this page; ``0`` means through the last
                chunk, so the default reads the whole range.

        Returns:
            PrepareRetrieveResponse with serialized data on hit.

        Raises:
            ValueError: If no non-GPU context is registered for the given
                instance ID, or the page is outside the key's chunks.
        """
        entry, strategy = self._resolve_for_transfer(instance_id)
        chunk_size = entry.chunk_size
        start, end = self._page_range(key, chunk_start, chunk_count, chunk_size)
        total = (key.end - key.start) // chunk_size
        whole = (start, end) == (0, total)
        group_keys = self._group_keys_for(entry, key)
        group_first_chunk: list[int] = []
        windows = entry.metadata.group_windows
        if group_keys is not None and windows is not None:
            # Serve each group's in-window suffix only, as prefetch locked it:
            # a sliding-window or recurrent group's earlier chunks are not
            # needed and were never stored.
            narrowed: list[list[ObjectKey]] = []
            for g_keys, window in zip(group_keys, windows, strict=True):
                first = 0 if window < 0 else max(0, len(g_keys) - window)
                group_first_chunk.append(first)
                narrowed.append(g_keys[first:])
            group_keys = narrowed
        window_keys = group_keys
        window_firsts = group_first_chunk
        full_obj_keys = partial(
            self._resolve_single_group_obj_keys, engine_id=entry.engine_id
        )
        resolve_obj_keys: Callable[[IPCCacheServerKey, TokenHasher], list[ObjectKey]]
        resolve_obj_keys = full_obj_keys
        if not whole:
            if group_keys is not None:
                firsts = group_first_chunk or [0] * len(group_keys)
                group_keys = [
                    g_keys[max(start, first) - first : max(end, first) - first]
                    for g_keys, first in zip(group_keys, firsts, strict=True)
                ]
                group_first_chunk = [max(start, first) for first in firsts]
            else:

                def page_keys(
                    key: IPCCacheServerKey, token_hasher: TokenHasher
                ) -> list[ObjectKey]:
                    keys = full_obj_keys(key, token_hasher)
                    return keys[start:end]

                resolve_obj_keys = page_keys

        try:
            response = strategy.prepare_retrieve(
                key=key,
                instance_id=instance_id,
                resolve_obj_keys=resolve_obj_keys,
                token_hasher=entry.token_hasher,
                group_keys=group_keys,
                group_first_chunk=group_first_chunk,
            )
        except Exception:
            if not whole:
                self._abandon_retrieve(
                    key,
                    entry,
                    instance_id,
                    chunk_start,
                    end,
                    window_keys,
                    window_firsts,
                )
            raise
        session = self._ctx.session_manager.get_or_create(
            key.request_id, entry.token_hasher
        )
        if chunk_start == 0:
            session.extras["retrieve_start_time"] = time.perf_counter()
            if response.success:
                self._start_transfer(
                    key,
                    instance_id,
                    entry,
                    EventType.MP_RETRIEVE_START,
                    response.context,
                    window_keys,
                )
        if whole:
            return response
        if not (response.success and response.data):
            self._abandon_retrieve(
                key,
                entry,
                instance_id,
                chunk_start,
                end,
                window_keys,
                window_firsts,
            )
        else:
            page_key = (instance_id, key.request_id, key)
            with self._lock:
                if end < total:
                    self._unread_retrieve_pages[page_key] = (
                        end,
                        window_keys,
                        window_firsts,
                    )
                else:
                    self._unread_retrieve_pages.pop(page_key, None)
        return response

    def _abandon_retrieve(
        self,
        key: IPCCacheServerKey,
        entry: EngineDrivenContextEntry,
        instance_id: int,
        chunk_start: int,
        end: int,
        window_keys: "list[list[ObjectKey]] | None",
        window_firsts: list[int],
    ) -> None:
        """End a paged retrieve after page ``[chunk_start, end)``.

        The page's own locks are released by the strategy or at
        ``commit_retrieve``; the pages after it are never requested, so their
        prefetch read locks are released here.
        """
        with self._lock:
            self._unread_retrieve_pages.pop((instance_id, key.request_id, key), None)
        if chunk_start > 0:
            self._finish_transfer(key, instance_id, EventType.MP_RETRIEVE_START, False)
        self._release_pages_from(key, entry, end, window_keys, window_firsts)

    def _release_pages_from(
        self,
        key: IPCCacheServerKey,
        entry: EngineDrivenContextEntry,
        end: int,
        window_keys: "list[list[ObjectKey]] | None",
        window_firsts: list[int],
    ) -> None:
        """Release the prefetch read locks of chunks at ``end`` and later."""
        if window_keys is None:
            remaining = self._resolve_single_group_obj_keys(
                key, entry.token_hasher, entry.engine_id
            )[end:]
        else:
            firsts = window_firsts or [0] * len(window_keys)
            remaining = [
                obj_key
                for g_keys, first in zip(window_keys, firsts, strict=True)
                for obj_key in g_keys[max(end, first) - first :]
            ]
        if remaining:
            self._ctx.storage_manager.finish_read(
                remaining, l1_owners=self._ctx.get_read_owners(key.request_id)
            )

    @request_handler(
        HandlerType.BLOCKING,
        requires_client_affinity=True,
    )
    @_lmcache_nvtx_annotate
    def commit_retrieve(
        self,
        key: IPCCacheServerKey,
        instance_id: int,
        failed: bool = False,
    ) -> bool:
        """Finalize a retrieve and publish its transfer completion.

        Args:
            key: Cache key identifying the prepared retrieve.
            instance_id: Worker instance identifier.
            failed: The worker did not get or apply the data, so the transfer
                is recorded as failed.

        Returns:
            Whether the transfer is recorded as successful.
        """
        entry, strategy = self._resolve_for_transfer(instance_id)
        session = self._ctx.session_manager.get_or_create(
            key.request_id, entry.token_hasher
        )
        st = session.extras.pop("retrieve_start_time", None)
        with self._lock:
            unread = self._unread_retrieve_pages.pop(
                (instance_id, key.request_id, key), None
            )
        result = False
        try:
            if unread is not None:
                self._release_pages_from(key, entry, *unread)
            result = strategy.commit_retrieve(key=key, instance_id=instance_id)
            result = result and unread is None and not failed
        finally:
            self._finish_transfer(key, instance_id, EventType.MP_RETRIEVE_START, result)
        if st is not None:
            keys = self._resolve_single_group_obj_keys(
                key, entry.token_hasher, entry.engine_id
            )
            num_tokens = len(keys) * entry.chunk_size
            logger.info(
                "Retrieved %d tokens in %.3f seconds",
                num_tokens,
                time.perf_counter() - st,
            )
        return result

    def _start_transfer(
        self,
        key: IPCCacheServerKey,
        instance_id: int,
        entry: EngineDrivenContextEntry,
        event_type: EventType,
        context: dict[str, Any],
        group_keys: list[list[ObjectKey]] | None,
        skipped_chunks: tuple[tuple[int, ...], ...] = (),
    ) -> None:
        """Observe the worker handoff after prepare, through its commit.

        CPU timestamps include RPC, worker gather/scatter and serialization,
        not just device DMA. The device label names the server's CPU endpoint.
        SHM responses report only reserved slots; empty stores need no commit.

        Args:
            key: Request and token range identifying the transfer.
            instance_id: Registered worker instance identifier.
            entry: Worker metadata defining inline object layouts.
            event_type: Store or retrieve START event type.
            context: Prepare response context, including slots for SHM.
            group_keys: Per-group object keys, already windowed for retrieve,
                or ``None`` for the single-group token range.
            skipped_chunks: Validated per-group chunk positions omitted by store.
        """
        slots = context.get("slots")
        if slots is not None:
            # SHM Path: Slots already exclude skipped chunks and describe
            # reserved bytes.
            count = len(slots)
            total_bytes = sum(slot["length"] for slot in slots)
        else:
            # Inline Path: Derive payload bytes from unskipped group
            # counts and layouts, using the already-windowed keys for retrieve.
            counts = (
                [len(keys) for keys in group_keys]
                if group_keys is not None
                else [(key.end - key.start) // entry.chunk_size]
            )
            if skipped_chunks:
                counts = [
                    count - len(set(skips))
                    for count, skips in zip(counts, skipped_chunks, strict=True)
                ]
            layouts = entry.metadata.group_layouts or [entry.metadata.layout_desc]
            count = sum(counts)
            total_bytes = sum(
                n
                * sum(
                    shape.numel() * dtype.itemsize
                    for shape, dtype in zip(layout.shapes, layout.dtypes, strict=True)
                )
                for n, layout in zip(counts, layouts, strict=True)
            )
        if count == 0:
            return
        count_name = (
            "stored_count"
            if event_type == EventType.MP_STORE_START
            else "retrieved_count"
        )
        event = Event(
            event_type=event_type,
            session_id=key.request_id,
            metadata={
                "device": "cpu",
                "engine_id": instance_id,
                "model_name": entry.model_name,
                "cache_salt": key.cache_salt,
                "transfer_key": next_transfer_key(key.request_id),
                "transfer_mode": "engine_driven",
                "total_bytes": total_bytes,
                "num_tokens": key.end - key.start,
                count_name: count,
            },
        )
        submitted = (
            EventType.MP_STORE_SUBMITTED
            if event_type == EventType.MP_STORE_START
            else EventType.MP_RETRIEVE_SUBMITTED
        )
        with self._lock:
            pending_key = (event_type, instance_id, key.request_id, key)
            previous = self._pending_transfers.pop(pending_key, None)
            if previous is not None:
                self._publish_transfer_end(previous[0], False)
            self._pending_transfers[pending_key] = (event, time.monotonic())
            self._ctx.event_bus.publish(
                Event(submitted, session_id=key.request_id, metadata={"device": "cpu"})
            )
            self._ctx.event_bus.publish(event)

    def _finish_transfer(
        self,
        key: IPCCacheServerKey,
        instance_id: int,
        start_type: EventType,
        success: bool,
    ) -> None:
        """Finish a prepared transfer, including failed commits."""
        with self._lock:
            pending = self._pending_transfers.pop(
                (start_type, instance_id, key.request_id, key), None
            )
        if pending is not None:
            self._publish_transfer_end(pending[0], success)

    def _publish_transfer_end(self, start: Event, success: bool) -> None:
        """Close a transfer; failed or abandoned transfers report zero volume."""
        metadata = start.metadata.copy()
        if not success:
            for name in (
                "total_bytes",
                "num_tokens",
                "stored_count",
                "retrieved_count",
            ):
                if name in metadata:
                    metadata[name] = 0
        end_type = (
            EventType.MP_STORE_END
            if start.event_type == EventType.MP_STORE_START
            else EventType.MP_RETRIEVE_END
        )
        self._ctx.event_bus.publish(
            Event(end_type, session_id=start.session_id, metadata=metadata)
        )

    def _cleanup_expired_transfer_observations(self) -> ThreadRunSummary:
        """End observations older than 120 seconds and expire stale SHM writes.

        Observation expiry publishes a zero-volume END event independently of
        worker reaping and heartbeats, leaving live SHM reservations intact
        while their L1 write lease is still valid so a slow commit can still
        succeed. Once an uncommitted SHM store PREPARE outlives the L1 write
        lease TTL, its record in ``_pending_shm_writes`` is removed and its
        staging reservation aborted rather than finalized via ``finish_write``.
        """
        now = time.monotonic()
        with self._lock:
            expired = [
                key
                for key, (_, started_at) in self._pending_transfers.items()
                if now - started_at > _TRANSFER_OBSERVATION_TIMEOUT_SECONDS
            ]
            pending = [self._pending_transfers.pop(key)[0] for key in expired]
        for event in pending:
            logger.warning(
                "Expired engine-driven transfer observation %s without commit",
                event.metadata["transfer_key"],
            )
            self._publish_transfer_end(event, False)

        with self._pending_shm_lock:
            expired_shm_keys = [
                transfer_key
                for transfer_key in self._pending_shm_writes
                if (
                    (prepared_at := self._pending_shm_write_times.get(transfer_key))
                    is not None
                    and now - prepared_at >= self._shm_write_ttl_seconds
                )
            ]
            expired_shm_writes = [
                self._pending_shm_writes.pop(transfer_key)
                for transfer_key in expired_shm_keys
            ]
            for transfer_key in expired_shm_keys:
                self._pending_shm_write_times.pop(transfer_key, None)
        for transfer_key, owners in zip(
            expired_shm_keys, expired_shm_writes, strict=True
        ):
            logger.warning(
                "Expired abandoned SHM store reservation for instance %d "
                "(request_id=%s) after write lease TTL (%.1fs)",
                transfer_key[0],
                transfer_key[1].request_id,
                self._shm_write_ttl_seconds,
            )
            abort_shm_write(self._ctx.storage_manager, owners)

        message = f"expired={len(pending)}"
        if expired_shm_writes:
            message = f"{message}, expired_shm_writes={len(expired_shm_writes)}"
        return ThreadRunSummary(success=True, message=message)
