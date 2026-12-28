# SPDX-License-Identifier: Apache-2.0
"""LMCache-driven KV cache transfer operations for the MPCacheServer."""

# Standard
from collections import deque
from collections.abc import Iterable, Iterator
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, field
from functools import cached_property
from typing import Any, Callable, Sequence
import threading
import time

# Third Party
import torch

# First Party
from lmcache import torch_dev, torch_device_type
from lmcache.v1.common.custom_types import EngineType, IPCCacheServerKey, KVEventProfile
from lmcache.v1.common.group_view import EngineGroupInfo
from lmcache.v1.common.kv_layer_groups import ObjectGroupInfo
from lmcache.v1.common.logging import init_logger
from lmcache.v1.common.token_codec import unpack_token_ids
from lmcache.v1.common.token_hasher import TokenHasher
from lmcache.v1.common.utils import LayoutHints, _lmcache_nvtx_annotate
from lmcache.v1.distributed.api import (
    L1ManagerId,
    MemoryLayoutDesc,
    MemoryTags,
    ObjectKey,
    ShardReplicationDesc,
)
from lmcache.v1.memory_management import MemoryObj
from lmcache.v1.mp_observability.event import Event, EventType, next_transfer_key
from lmcache.v1.mp_observability.event_bus import EventBus
from lmcache.v1.multiprocess.deferred import Deferred
from lmcache.v1.multiprocess.engine_context import (
    MPCacheServerContext,
    validate_shard_geometry,
)
from lmcache.v1.multiprocess.engine_module import (
    DiscoverableModule,
    EngineModule,
    InstanceLivenessTarget,
    ModuleBuildContext,
    drop_mirrored_instance_state,
)
from lmcache.v1.multiprocess.native_completion import (
    DeviceHostFuncDispatcher,
    submit_callback_to_stream,
)
from lmcache.v1.multiprocess.object_group_transfer import (
    DeferredBlockIds,
    build_dma_contexts,
    downsample_and_stage_block_ids,
    get_unfull_chunk_layout_desc,
    get_unfull_chunk_staging_buffer,
    retrieve_dma_contexts,
    split_unfull_chunk_block_ids,
    transfer_kv_per_object_group,
    transfer_unfull_chunk,
    trim_unfull_chunk_block_ids,
)
from lmcache.v1.multiprocess.object_group_transfer.dma_context import (
    DMAFlushResult,
    UnconfirmedDMAError,
)
from lmcache.v1.multiprocess.request_handler import HandlerType, request_handler
from lmcache.v1.platform.base.cache_context import BaseCacheContext
from lmcache.v1.platform.base.event_ipc import (
    EventIPCBackend,
    get_event_ipc_backend,
)
from lmcache.v1.platform.base.ipc_wrapper import KVCache, set_fd_resolver
from lmcache.v1.platform.cache_context import create_cache_context
from lmcache.v1.platform.fd_channel import (
    FdChannelServer,
    fd_channel_path,
    is_fd_channel_supported,
)
from lmcache.v1.transport.errors import InvalidRequestError
import lmcache.lmcache_native as lmcache_native

logger = init_logger(__name__)

#: How long ``close()`` lets queued context releases finish at shutdown. A
#: release behind a stuck stream never finishes, so shutdown must not wait
#: for it without a bound.
_SHUTDOWN_RELEASE_TIMEOUT_S = 30.0

# How often closing a cache context logs while retrieve handlers still run.
_CLOSE_WAIT_LOG_S = 30.0


def get_layout_desc(
    cache_context: BaseCacheContext,
    num_tokens: int,
    object_group_id: int,
) -> MemoryLayoutDesc:
    """Get the memory layout description for a specific object group.

    The returned layout describes the single memory object that backs
    ``object_group_id``: one (shape, dtype) entry per kernel group in that
    object group, in the kernel groups' declared layout order. Kernel groups
    may have different shapes and dtypes.

    Args:
        cache_context: The cache context containing the KV cache information.
        num_tokens: The number of tokens to determine the layout for.
        object_group_id: Index of the object group whose layout to build.

    Returns:
        MemoryLayoutDesc: The memory layout description containing shapes and
        dtypes, one entry per kernel group in the object group.
    """
    object_group = cache_context.kv_layer_groups_manager.object_groups[object_group_id]
    shapes_and_dtypes = [
        cache_context.get_kernel_group_shape_dtype(num_tokens, kernel_group_idx)
        for kernel_group_idx in object_group.kernel_group_indices
    ]
    shapes, dtypes = zip(*shapes_and_dtypes, strict=False)
    return MemoryLayoutDesc(shapes=list(shapes), dtypes=list(dtypes))


def all_null_chunk_masks(
    block_ids: Sequence[Sequence[int]],
    object_groups: Sequence[ObjectGroupInfo],
    blocks_per_chunk: Sequence[int],
    num_chunks: int,
    null_block_id: int = 0,
) -> list[list[bool]]:
    """Mark, per object group, the chunks whose engine block ids are all null.

    A chunk is null for an object group when every block ID of every kernel
    group equals the server's null marker. Align-mode Mamba/linear
    layers produce such chunks: only the block holding the last recurrent state
    is real, so every earlier chunk is null. These chunks must not be stored --
    the null block carries no valid KV, and object keys are content hashes, so
    committing them would serve garbage to a later prefix hit.

    Args:
        block_ids: Raw per-kernel-group engine block ids (before any downsample),
            indexed by kernel-group index.
        object_groups: The object groups, indexed by object-group id.
        blocks_per_chunk: Blocks in one chunk per kernel group, indexed by
            kernel-group index.
        num_chunks: Number of chunks in the request.
        null_block_id: Server-wide block ID denoting absent data. Defaults to
            the historical vLLM null block zero.

    Returns:
        ``mask[g][i]`` is True iff chunk ``i`` is all-null for object group ``g``.
    """
    masks: list[list[bool]] = []
    for group in object_groups:
        chunk_null: list[bool] = []
        for i in range(num_chunks):
            is_null = True
            for kg in group.kernel_group_indices:
                bpc = blocks_per_chunk[kg]
                if any(
                    block != null_block_id
                    for block in block_ids[kg][i * bpc : (i + 1) * bpc]
                ):
                    is_null = False
                    break
            chunk_null.append(is_null)
        masks.append(chunk_null)
    return masks


def _fold_shard_replication_desc(
    object_groups: Sequence[ObjectGroupInfo],
    engine_group_infos: Sequence[EngineGroupInfo],
) -> ShardReplicationDesc:
    """Fold ``EngineGroupInfo.tp_replicas`` / ``dcp_shards`` per object group.

    Args:
        object_groups: The registration's object groups, each naming its
            kernel group indices.
        engine_group_infos: The registration's engine group infos, one per
            kernel group; empty means nothing is replicated.

    Returns:
        A :class:`ShardReplicationDesc` with one entry per object group, in
        object-group order, or the empty default when no object group is
        replicated.
    """
    if not engine_group_infos:
        return ShardReplicationDesc()
    replicas = tuple(
        min(engine_group_infos[i].tp_replicas for i in g.kernel_group_indices)
        for g in object_groups
    )
    if not any(r > 1 for r in replicas):
        return ShardReplicationDesc()
    # DCP is deployment-wide: every replicated kernel group carries it.
    return ShardReplicationDesc(
        group_tp_replicas=replicas,
        group_dcp_shards=tuple(
            max(engine_group_infos[i].dcp_shards for i in g.kernel_group_indices)
            if r > 1
            else 1
            for g, r in zip(object_groups, replicas, strict=True)
        ),
    )


@dataclass(eq=False)
class _RetrieveCompletion:
    """Completes one retrieve and answers its request, once.

    Attributes:
        cache_context: Where the retrieve's work is queued; dropped once
            finished, so a late caller does not keep it alive.
        event_backend: Records and exports event.
        event: The completion event, recorded behind the last kernel.
        read_completion: The L1 owner of each key the retrieve holds a read
            lock on, released with ``finish_read``. Empty if it holds none.
        event_bus: Publishes end_event.
        end_event: MP_RETRIEVE_END; finish adds num_tokens.
        tokens_if_succeeded: The num_tokens of a retrieve that succeeded.
        started_at: time.perf_counter() when the retrieve started.
        response: The reply: (event handle, succeeded).
    """

    cache_context: BaseCacheContext | None
    event_backend: EventIPCBackend
    event: object
    read_completion: dict[ObjectKey, L1ManagerId]
    event_bus: EventBus
    end_event: Event
    tokens_if_succeeded: int
    started_at: float
    response: Deferred[tuple[bytes, bool]] = field(default_factory=Deferred, init=False)
    _lock: threading.Lock = field(
        default_factory=threading.Lock, init=False, repr=False
    )

    def finish(self, outcome: DMAFlushResult) -> None:
        """Complete the retrieve: record the event behind the last kernel,
        release the read locks, publish the end event and answer.

        The only place a retrieve is completed. Any thread may call it;
        only the first call has an effect, and a later one returns once the
        first has queued its work. It does not raise: an error becomes the
        reply, and the read locks are released even if the event cannot be
        recorded.

        UNCONFIRMED keeps the read locks and answers UnconfirmedDMAError.

        Args:
            outcome: OK if the blocks will hold the cached bytes.
        """
        succeeded = outcome is DMAFlushResult.OK
        # The lock covers the work queued on the stream, so a second caller
        # (close failing the retrieve) returns only once that work is queued.
        # The reply is set after it, so the Deferred's callbacks run unlocked.
        with self._lock:
            cache_context, self.cache_context = self.cache_context, None
            if cache_context is None:
                return
            failure: Exception | None = None
            handle = b""
            num_tokens = 0
            try:
                with (
                    torch_dev.device(cache_context.device),
                    torch_dev.stream(cache_context.stream),
                ):
                    try:
                        self.event_backend.record_event(
                            self.event, cache_context.stream
                        )
                        handle = self.event_backend.export_event(
                            self.event, cache_context.device
                        )
                    except Exception as error:
                        logger.exception("Cannot record the completion event")
                        failure = error
                    if (
                        self.read_completion
                        and outcome is not DMAFlushResult.UNCONFIRMED
                    ):
                        submit_callback_to_stream(
                            cache_context.cupy_stream,
                            "finish_read",
                            self.read_completion,
                        )
                    if succeeded and failure is None:
                        num_tokens = self.tokens_if_succeeded
                    self.end_event.metadata["num_tokens"] = num_tokens
                    self.event_bus.publish_on_stream(
                        cache_context.cupy_stream, self.end_event
                    )
            except Exception as error:
                # Unanswered, the client's later requests would wait.
                logger.exception("Cannot complete the retrieve")
                failure = error
        if outcome is DMAFlushResult.UNCONFIRMED:
            failure = UnconfirmedDMAError("A retrieve's DMA may still be running")
        if failure is not None:
            self.response.set_exception(failure)
            return
        if succeeded:
            logger.info(
                "Retrieved %d tokens in %.3f seconds",
                num_tokens,
                time.perf_counter() - self.started_at,
            )
        self.response.set_result((handle, succeeded))


@dataclass
class ContextEntry:
    """Registered cache context metadata for a single worker instance.

    The concrete type is whatever :func:`create_cache_context` returned
    for the wrapper list at registration time -- a
    :class:`GPUCacheContext` for CUDA-IPC wrappers, a
    :class:`CPUCacheContext` for POSIX-SHM wrappers. Both expose
    the same ``kv_tensors`` / ``engine_kv_format`` / ``num_layers`` / ...
    duck-typed surface, so downstream consumers stay agnostic.

    Args:
        cache_context: Platform cache context (GPU or CPU) managing
            shape and pointers to the registered KV cache tensors.
        model_name: The name of the model associated with this KV cache.
        world_size: The world size associated with this KV cache.
        token_hasher: Registered hasher that defines the effective chunk size.
        last_seen: ``time.monotonic()`` of the most recent activity from
            this instance (register, PING, store, or retrieve). Drives reaping.
        has_liveness_signal: True once the instance has sent at least one
            PING. Selects the reap window (timeout vs registration grace).
            Latched only by PING, never by traffic.
        event_backend: Cached event backend selected for this context's device.
        event_profile: Native identity contract retained until unregister, reap
            or shutdown. None retains current event behavior.
        worker_set_id: ID shared by workers that can be unregistered together.
        shard_geometry: Non-default shard geometry in kernel group order.
    """

    cache_context: BaseCacheContext
    model_name: str
    world_size: int
    token_hasher: TokenHasher
    last_seen: float = 0.0
    has_liveness_signal: bool = False
    event_backend: EventIPCBackend | None = None
    event_profile: KVEventProfile | None = None
    worker_set_id: str | None = None
    shard_geometry: tuple[tuple[int, int], ...] = ()
    engine_id: str | None = None
    _running_retrieves: int = field(default=0, init=False, repr=False)
    _pending_retrieves: list[_RetrieveCompletion] = field(
        default_factory=list, init=False, repr=False
    )
    _closed: bool = field(default=False, init=False, repr=False)
    _retrieves_changed: threading.Condition = field(
        default_factory=threading.Condition, init=False, repr=False
    )

    @contextmanager
    def running_retrieve(self) -> Iterator[bool]:
        """Run a retrieve's device work inside; close waits for it.

        Yields:
            False if the entry is closed: the handler must then not use the
            cache context.
        """
        with self._retrieves_changed:
            admitted = not self._closed
            if admitted:
                self._running_retrieves += 1
        if not admitted:
            yield False
            return
        try:
            yield True
        finally:
            with self._retrieves_changed:
                self._running_retrieves -= 1
                self._retrieves_changed.notify_all()

    def add_pending_retrieve(self, completion: _RetrieveCompletion) -> None:
        """Have close fail a retrieve that is still pending then. Call inside
        running_retrieve.

        Args:
            completion: The retrieve's completion.
        """
        with self._retrieves_changed:
            self._pending_retrieves = [
                pending
                for pending in self._pending_retrieves
                if not pending.response.query()
            ]
            self._pending_retrieves.append(completion)

    def close(self) -> None:
        """Wait for running retrieve handlers, close the DMA contexts (each
        reports what it had in flight), fail the retrieves still pending,
        then close the cache context.

        Their replies are (event handle, False) and their read locks are
        released before the context goes away.
        """
        with self._retrieves_changed:
            self._closed = True
            while not self._retrieves_changed.wait_for(
                lambda: self._running_retrieves == 0, timeout=_CLOSE_WAIT_LOG_S
            ):
                logger.warning(
                    "Closing a cache context waits for %d retrieve handler(s)",
                    self._running_retrieves,
                )
        self.cache_context.close_dma_contexts()
        with self._retrieves_changed:
            pending, self._pending_retrieves = self._pending_retrieves, []
        for completion in pending:
            completion.finish(DMAFlushResult.FAILED)
        self.cache_context.close()

    @property
    def chunk_size(self) -> int:
        """Return the effective logical tokens per LMCache chunk."""
        return self.token_hasher.chunk_size


class ContextReleaser:
    """Releases detached cache contexts on one thread per device.

    Releasing a context drains its stream and unmaps the worker's IPC
    segments, and both wait for the device. A stream that waits on the event
    of a worker that died never drains (LMCache#4676). On the MQ main loop
    (UNREGISTER) such a release stops every request from every instance; on
    the reaper thread it stops all later reaping. Here a stuck release only
    delays the releases queued after it on the same device.

    Args:
        release: Releases one batch of entries of a single device. It
            receives the only remaining references to them and clears the
            list.
    """

    def __init__(self, release: Callable[[list[ContextEntry]], None]) -> None:
        self._release = release
        self._cond = threading.Condition()
        self._queues: dict[str, deque[list[ContextEntry]]] = {}
        # Entries submitted and not yet released, per device.
        self._pending: dict[str, int] = {}
        self._threads: dict[str, threading.Thread] = {}
        # Monotonic start of the batch each device's thread is releasing.
        self._running_since: dict[str, float] = {}
        self._closed = False

    def submit(self, entries: list[ContextEntry]) -> None:
        """Queue entries for release on their devices' threads.

        Args:
            entries: Detached entries. The list is cleared, so the queue
                holds the only references.
        """
        if not entries:
            return
        by_device: dict[str, list[ContextEntry]] = {}
        for entry in entries:
            by_device.setdefault(str(entry.cache_context.device), []).append(entry)
        del entry
        entries.clear()
        with self._cond:
            for device, batch in by_device.items():
                self._queues.setdefault(device, deque()).append(batch)
                self._pending[device] = self._pending.get(device, 0) + len(batch)
                if device not in self._threads:
                    thread = threading.Thread(
                        target=self._run,
                        args=(device,),
                        name=f"lmcache-mp-release-{device}",
                        daemon=True,
                    )
                    self._threads[device] = thread
                    thread.start()
            # Drop this frame's references before a release thread can run
            # the reclaim, which needs the entries to be unreferenced.
            del batch
            by_device.clear()
            self._cond.notify_all()

    def _run(self, device: str) -> None:
        """Release the batches queued for ``device`` in order."""
        queue = self._queues[device]
        while True:
            with self._cond:
                self._cond.wait_for(lambda: bool(queue) or self._closed)
                if not queue:
                    return
                batch = queue.popleft()
                self._running_since[device] = time.monotonic()
            count = len(batch)
            try:
                self._release(batch)
            except Exception:
                logger.exception("Releasing cache contexts on %s failed", device)
            finally:
                batch.clear()
                with self._cond:
                    del self._running_since[device]
                    self._pending[device] -= count
                    if not self._pending[device]:
                        del self._pending[device]
                    self._cond.notify_all()

    def pending_by_device(self) -> dict[str, int]:
        """Return the number of entries not yet released, per device."""
        with self._cond:
            return dict(self._pending)

    def stuck_devices(self, timeout: float) -> dict[str, float]:
        """Return the devices whose current release exceeds ``timeout``.

        Args:
            timeout: Seconds a single batch may take to release.

        Returns:
            Device to seconds its current release has been running.
        """
        now = time.monotonic()
        with self._cond:
            return {
                device: now - since
                for device, since in self._running_since.items()
                if now - since > timeout
            }

    def wait_idle(self, timeout: float) -> bool:
        """Wait until every submitted entry has been released.

        Args:
            timeout: Maximum seconds to wait.

        Returns:
            True if nothing is pending, False on timeout.
        """
        with self._cond:
            return self._cond.wait_for(lambda: not self._pending, timeout)

    def close(self, timeout: float) -> bool:
        """Let queued releases finish for up to ``timeout`` s, then stop.

        A release still running after the timeout keeps its daemon thread;
        it is abandoned rather than waited for.

        Args:
            timeout: Maximum seconds to wait for queued releases.

        Returns:
            True if every release finished.
        """
        with self._cond:
            self._closed = True
            self._cond.notify_all()
            drained = self._cond.wait_for(lambda: not self._pending, timeout)
            pending = dict(self._pending)
        if not drained:
            logger.warning(
                "Shutting down with cache-context releases still pending "
                "(per device): %s",
                pending,
            )
        return drained


class LMCacheDrivenTransferModule(
    DiscoverableModule, InstanceLivenessTarget, EngineModule
):
    """Handles LMCache-driven KV cache transfer operations.

    Owns GPU context registrations and provides handlers for
    register, unregister, store, and retrieve of GPU KV caches.

    Args:
        ctx: The shared engine context.
        fd_socket_path: Socket path at which to receive the POSIX fds that
            workers deliver for their IPC handles (VMM memory exported as
            fds), or ``""`` to disable the channel. Unsupported platforms
            skip it at INFO level; socket failures on supported platforms
            log ERROR. Registrations without fd handles do not need it.
        release_stuck_timeout_s: Seconds a context release may run before its
            device is quarantined (see :meth:`quarantined_devices`); 0
            disables quarantine.
    """

    module_name = "lmcache_driven_transfer"
    _release_stuck_timeout_s: float = 0.0
    _liveness_targets: Iterable[InstanceLivenessTarget] = ()

    @classmethod
    def create(cls, build_ctx: ModuleBuildContext) -> EngineModule | None:
        """Build unless the transfer mode excludes the LMCache-driven path."""
        mode = build_ctx.mp_config.supported_transfer_mode
        if mode == "engine_driven":
            return None
        module = cls(
            build_ctx.engine_context,
            fd_socket_path=fd_channel_path(build_ctx.mp_config.port),
            release_stuck_timeout_s=(build_ctx.mp_config.release_stuck_timeout_seconds),
        )
        module._liveness_targets = build_ctx.liveness_targets
        build_ctx.registration_targets["register_kv_cache"] = module
        return module

    def __init__(
        self,
        ctx: MPCacheServerContext,
        fd_socket_path: str = "",
        release_stuck_timeout_s: float = 0.0,
    ) -> None:
        self._ctx = ctx
        self._cache_contexts: dict[int, ContextEntry] = {}
        # Guards all reads/writes of _cache_contexts. The reaper mutates it
        # outside the request handlers, so register/unregister/store/retrieve and
        # report_status all serialize through this lock. Held only for dict
        # ops -- never across context creation, layout-registry calls, or
        # empty_cache (leaf-lock invariant: no thread holds two locks).
        self._lock = threading.Lock()
        # Detached contexts are released here, never on the caller's thread.
        self._releaser = ContextReleaser(self._release_entries)
        # A device whose release runs longer than this is quarantined; 0
        # disables quarantine.
        self._release_stuck_timeout_s = release_stuck_timeout_s
        self._reported_quarantine: set[str] = set()

        # Route finish_write / finish_read through a C++ host
        # callback so the driver thread doesn't acquire the GIL.
        self._device_host_func_dispatcher = DeviceHostFuncDispatcher()
        self._device_host_func_dispatcher.register(
            "finish_write",
            self._finish_write,
            payload_type=dict[ObjectKey, L1ManagerId],
        )
        self._device_host_func_dispatcher.register(
            "abort_write",
            self._abort_write,
            payload_type=dict[ObjectKey, L1ManagerId],
        )
        self._device_host_func_dispatcher.register(
            "finish_read",
            self._finish_read,
            payload_type=dict[ObjectKey, L1ManagerId],
        )
        self._device_host_func_dispatcher.register(
            "release_imported_event",
            self._release_imported_event,
            payload_type=tuple[int, int],
        )
        self._device_host_func_dispatcher.start()

        # None when no path is configured, the platform is unsupported, or
        # channel initialization fails. Workers without fd handles do not need it.
        self._fd_channel: FdChannelServer | None = None
        if fd_socket_path:
            if not is_fd_channel_supported():
                logger.info(
                    "Skipping the fd channel: unsupported on this platform; "
                    "KV cache IPC handles requiring POSIX fds cannot register"
                )
            else:
                try:
                    self._fd_channel = FdChannelServer(fd_socket_path)
                except OSError:
                    logger.exception(
                        "Cannot serve the fd channel at %s; workers whose KV cache "
                        "IPC handles are POSIX fds (VMM) cannot register",
                        fd_socket_path,
                    )
                else:
                    set_fd_resolver(self._fd_channel.take)

    def _release_imported_event(self, payload: tuple[int, int]) -> None:
        """Drop an imported worker event; the stream wait queued on it has run.

        Args:
            payload: ``(instance_id, import_token)`` of the imported event.
        """
        instance_id, import_token = payload
        entry = self.get_and_touch_context_entry(instance_id)
        if entry is not None:
            entry.cache_context.release_imported_event(import_token)

    def _finish_write(self, l1_owners: dict[ObjectKey, L1ManagerId]) -> None:
        """Admit a store's reserved objects once their device copies landed.

        Args:
            l1_owners: The L1 manager that reserved each stored key.
        """
        self._ctx.storage_manager.finish_write(
            list(l1_owners.keys()), l1_owners=l1_owners
        )

    def _finish_read(self, l1_owners: dict[ObjectKey, L1ManagerId]) -> None:
        """Release a retrieve's read locks once its device copies landed.

        Args:
            l1_owners: The L1 manager holding the read lock of each key.
        """
        self._ctx.storage_manager.finish_read(
            list(l1_owners.keys()), l1_owners=l1_owners
        )

    def _abort_write(self, l1_owners: dict[ObjectKey, L1ManagerId]) -> None:
        """Discard a failed store's reserved objects once their copies drained.

        Args:
            l1_owners: The L1 manager that reserved each key.
        """
        self._ctx.storage_manager.abort_write(list(l1_owners.keys()), l1_owners)

    def register_host_func(self, kind: str, handler: Any, payload_type: Any) -> None:
        """Register *handler* for *kind* on the per-process device host-func
        dispatcher (stream-ordered callbacks without a driver-thread GIL
        acquire); pair with ``submit_callback_to_stream``."""
        self._device_host_func_dispatcher.register(kind, handler, payload_type)

    @property
    def context(self) -> MPCacheServerContext:
        """Return the shared engine context. Exposed for testing only."""
        return self._ctx

    def get_and_touch_context_entry(self, instance_id: int) -> ContextEntry | None:
        """Return the entry for ``instance_id``, refreshing its last-seen time.

        The refresh keeps an actively transferring worker from being reaped
        even if its PINGs are briefly delayed. Does not latch the
        ping-proven flag -- only PINGs do that.

        Args:
            instance_id: The worker instance ID.

        Returns:
            The entry, or None if the instance is not (or no longer) tracked.
        """
        now = time.monotonic()
        with self._lock:
            entry = self._cache_contexts.get(instance_id)
            if entry is not None:
                entry.last_seen = now
            return entry

    def context_entries_snapshot(self) -> dict[int, ContextEntry]:
        """Return a shallow copy of the registry for iteration or status.

        Returns:
            A new dict mapping instance ID to entry; does not refresh
            last-seen times.
        """
        with self._lock:
            return dict(self._cache_contexts)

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
            entry = self._cache_contexts.get(instance_id)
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
                    for entry in self._cache_contexts.values()
                    if entry.worker_set_id
                }
            )

    def tracked_instance_count(self) -> int:
        """Return the number of currently registered instances."""
        with self._lock:
            return len(self._cache_contexts)

    def reap_stale_instances(
        self, reap_timeout_s: float, registration_grace_s: float
    ) -> list[int]:
        """Reap GPU registrations that have gone silent.

        A ping-proven instance is judged against ``reap_timeout_s``; one
        that has never pinged against the larger ``registration_grace_s``.

        Args:
            reap_timeout_s: Silence budget for ping-proven instances.
            registration_grace_s: Silence budget for never-pinged instances.

        Returns:
            The instance IDs reaped this scan.
        """
        now = time.monotonic()
        reaped: list[tuple[int, ContextEntry]] = []
        with self._lock:
            stale_ids = [
                iid
                for iid, entry in self._cache_contexts.items()
                if now - entry.last_seen
                > (
                    reap_timeout_s
                    if entry.has_liveness_signal
                    else registration_grace_s
                )
            ]
            for iid in stale_ids:
                reaped.append((iid, self._cache_contexts.pop(iid)))
        reaped_ids: list[int] = []
        entries: list[ContextEntry] = []
        for iid, e in reaped:
            logger.warning(
                "Reaped GPU instance %d: silent for %.1fs (pinged=%s)",
                iid,
                now - e.last_seen,
                e.has_liveness_signal,
            )
            reaped_ids.append(iid)
            entries.append(e)
        if reaped:
            del e  # a bound name would pin the final entry (see _release_entries)
            reaped.clear()
            self._submit_release(entries)
        return reaped_ids

    def _submit_release(self, entries: list[ContextEntry]) -> None:
        """Hand detached entries to their devices' release threads.

        The layout registrations are dropped here, so the registry stops
        counting the instances at once; the device work runs later.

        Args:
            entries: The only remaining references to the detached entries.
                The list is cleared.
        """
        if not entries:
            return
        for entry in entries:
            self._ctx.layout_desc_registry.unregister(
                entry.model_name, entry.world_size, entry.engine_id
            )
        del entry
        self._releaser.submit(entries)

    def wait_for_releases(self, timeout: float) -> bool:
        """Wait until every detached context has been released.

        Args:
            timeout: Maximum seconds to wait.

        Returns:
            True if no release is pending, False on timeout.
        """
        return self._releaser.wait_idle(timeout)

    def quarantined_devices(self) -> dict[str, float]:
        """Return the devices whose context release is stuck.

        A release first waits for the context's running retrieves, then drains
        its stream and unmaps. One that runs longer than the stuck timeout is
        almost always waiting on a stream that will not drain, typically one
        queued behind the event of a worker that died. Nothing in the process
        can cancel that wait, so the device keeps the context's mappings and
        its later releases queue behind it. The device is quarantined: REGISTER
        on it is refused and ``/healthcheck`` reports the server unhealthy,
        because restarting the server is the only way to get that memory back.
        The quarantine lifts if the release finishes after all.

        Returns:
            Device to seconds its release has been stuck; empty when
            quarantine is disabled.
        """
        if self._release_stuck_timeout_s <= 0:
            return {}
        stuck = self._releaser.stuck_devices(self._release_stuck_timeout_s)
        with self._lock:
            for device in stuck.keys() - self._reported_quarantine:
                logger.error(
                    "Quarantining %s: a cache-context release has been stuck "
                    "for %.0fs, so its device memory cannot be reclaimed. "
                    "REGISTER on %s is refused; restart the server to reclaim it",
                    device,
                    stuck[device],
                    device,
                )
            for device in self._reported_quarantine - stuck.keys():
                logger.warning(
                    "Lifting the quarantine of %s: its release finished", device
                )
            self._reported_quarantine = set(stuck)
        return stuck

    def unhealthy_reasons(self) -> list[str]:
        """Return why this module makes the server unhealthy, if it does."""
        return [
            f"context release stuck on {device} for {seconds:.0f}s; restart the "
            "server to reclaim its device memory"
            for device, seconds in sorted(self.quarantined_devices().items())
        ]

    def _check_not_quarantined(self, kv_caches: KVCache) -> None:
        """Refuse a registration whose KV cache lives on a quarantined device.

        Runs before anything is imported: rolling back an import on that
        device would unmap it, and an unmap waits for the stuck stream.

        Raises:
            RuntimeError: If a wrapper's device is quarantined.
        """
        quarantined = self.quarantined_devices()
        if not quarantined:
            return
        for wrapper in kv_caches:
            device_uuid = getattr(wrapper, "device_uuid", None)
            if device_uuid is None:
                continue
            index = type(wrapper)._get_device_index_from_uuid(device_uuid)
            device = f"{torch_device_type}:{index}"
            if device in quarantined:
                raise RuntimeError(
                    f"Refusing to register on {device}: it is quarantined because "
                    f"a cache-context release has been stuck for "
                    f"{quarantined[device]:.0f}s"
                )

    def _release_entries(self, entries: list[ContextEntry]) -> None:
        """Release a batch of entries and reclaim their device memory.

        Runs on a release thread of :class:`ContextReleaser`.

        Args:
            entries: The only remaining references to the released entries.
                The list is cleared before memory is reclaimed.
        """
        if not entries:
            return
        for entry in entries:
            entry.close()
        del entry
        entries.clear()
        # ipc_collect() only unmaps a CUDA-IPC-imported segment once its last
        # tensor reference is gone (LMCache#4014), hence the clear() above.
        torch_dev.empty_cache()
        ipc_collect = getattr(torch_dev, "ipc_collect", None)
        if ipc_collect is not None:
            # Backends without IPC collection omit this optional operation.
            ipc_collect()

    def report_status(self) -> dict:
        """Return GPU transfer module status information.

        Returns:
            A dict containing registered GPU instance IDs and
            per-instance KV cache layout metadata.
        """
        registered_gpu_ids: list[int] = []
        cache_context_meta: dict[str, dict] = {}

        for instance_id, entry in self.context_entries_snapshot().items():
            registered_gpu_ids.append(instance_id)
            ctx = entry.cache_context
            cache_context_meta[str(instance_id)] = {
                "model_name": entry.model_name,
                "engine_id": entry.engine_id,
                "world_size": entry.world_size,
                "chunk_size": entry.chunk_size,
                "kv_cache_layout": ctx.report_status(),
            }

        return {
            "registered_gpu_ids": registered_gpu_ids,
            "cache_context_meta": cache_context_meta,
            "pending_releases": self._releaser.pending_by_device(),
            "quarantined_devices": self.quarantined_devices(),
        }

    def close(self) -> None:
        """Release GPU resources owned by this module."""
        with self._lock:
            entries = list(self._cache_contexts.values())
            self._cache_contexts.clear()
        self._submit_release(entries)
        self._releaser.close(_SHUTDOWN_RELEASE_TIMEOUT_S)
        # Stop the drain thread before storage_manager.close() so any
        # in-flight completions reach a live storage manager, and after the
        # entries closed: closing one can queue a read-lock release.
        self._device_host_func_dispatcher.stop()
        if self._fd_channel is not None:
            set_fd_resolver(None)
            self._fd_channel.close()

    @request_handler()
    def register_kv_cache(
        self,
        instance_id: int,
        kv_caches: KVCache,
        model_name: str,
        world_size: int,
        engine_type: EngineType,
        layout_hints: LayoutHints,
        engine_group_infos: list[EngineGroupInfo],
        event_profile: KVEventProfile | None,
        chunk_size: int | None = None,
        worker_set_id: str | None = None,
        engine_id: str | None = None,
    ) -> KVEventProfile | None:
        """Register the KV cache tensors for a given GPU instance ID.

        Args:
            instance_id: The GPU instance ID (such as PID).
            kv_caches: The KV cache tensor wrappers from the
                serving engine.
            model_name: The name of the model associated with this KV cache.
            world_size: The world size associated with this KV cache.
            engine_type: Which serving engine produced the caches.
                Forwarded to GPUCacheContext for format detection.
            layout_hints: See LayoutHints.  Forwarded to
                GPUCacheContext for GPU KV format detection.
            engine_group_infos: Engine-neutral KV cache group metadata
                (already decoded by the request transport).
            event_profile: Optional native identity contract. All active
                registrations for the same model/world must agree, including
                whether a profile is present. This does not change event output.
            chunk_size: Effective logical tokens per LMCache chunk, or
                ``None`` to use the server default.
            worker_set_id: Optional opaque lifecycle ID for external set cleanup.

        Returns:
            The profile recorded for this registration, or None when absent.

        Raises:
            InvalidRequestError: If the profile conflicts with an active
                registration, has invalid world/block geometry, or the engine
                groups are not one full-attention block address space.
            ValueError: If the chunk size is invalid, conflicts with an
                existing model layout, or the instance is already registered
                with different metadata.

        Profile validation precedes context creation, layout registration and
        liveness refresh. Rejection leaves existing registrations untouched.
        """
        worker_set_id = worker_set_id or None
        chunk_size = self._ctx.default_chunk_size if chunk_size is None else chunk_size
        self._ctx.validate_chunk_size(chunk_size)
        if event_profile is not None:
            if world_size <= 0 or chunk_size % event_profile.block_size:
                raise InvalidRequestError(
                    "KV event profile requires a positive world size and "
                    "a block size that divides the registered chunk size"
                )
            if not engine_group_infos or any(
                group.engine_group_id != 0
                or group.sw_size_tokens != -1
                or group.recurrent_state
                or group.extra_object_group_tag != 0
                or group.tokens_per_block != event_profile.block_size
                for group in engine_group_infos
            ):
                raise InvalidRequestError(
                    "KV event profile requires one full-attention engine group "
                    "with the declared block size"
                )
        for group in engine_group_infos:
            validate_shard_geometry(world_size, group.tp_replicas, group.dcp_shards)
        shard_geometry = tuple(
            (group.tp_replicas, group.dcp_shards) for group in engine_group_infos
        )
        if all(group == (1, 1) for group in shard_geometry):
            shard_geometry = ()
        now = time.monotonic()
        # NOOP-register: an already-registered instance (e.g. a recovering
        # worker re-registering on its first ping) refreshes its last-seen
        # time so a stale entry is not reaped right after recovery. REGISTER
        # is a SERIALIZED handler, so it is the sole inserter.
        with self._lock:
            existing = self._cache_contexts.get(instance_id)
            if existing is not None and existing.worker_set_id != worker_set_id:
                raise InvalidRequestError(
                    "worker_set_id cannot change for a registered instance"
                )
            for registered_id, entry in self._cache_contexts.items():
                same_context = (entry.model_name, entry.world_size) == (
                    model_name,
                    world_size,
                )
                if (
                    same_context
                    and entry.engine_id == engine_id
                    and entry.event_profile != event_profile
                ):
                    raise InvalidRequestError(
                        f"KV event profile conflicts with registration {registered_id} "
                        f"for model {model_name!r}, world size {world_size}"
                    )
            if existing is not None and (
                event_profile is not None or existing.event_profile is not None
            ):
                if (existing.model_name, existing.world_size) != (
                    model_name,
                    world_size,
                ):
                    raise InvalidRequestError(
                        "KV event registration instance context mismatch"
                    )
            if existing is not None:
                if (
                    existing.model_name != model_name
                    or existing.world_size != world_size
                    or existing.chunk_size != chunk_size
                    or existing.engine_id != engine_id
                ):
                    raise ValueError(
                        f"Instance {instance_id} is already registered with "
                        f"model={existing.model_name!r}, "
                        f"world_size={existing.world_size}, "
                        f"chunk_size={existing.chunk_size}"
                    )
                if existing.shard_geometry != shard_geometry:
                    raise InvalidRequestError(
                        f"Instance {instance_id} is already registered with "
                        "different shard geometry"
                    )
                existing.last_seen = now
                logger.info(
                    "Instance %d already registered; refreshing liveness",
                    instance_id,
                )
                return existing.event_profile

        self._check_not_quarantined(kv_caches)
        # Build the context and layout descriptor outside the lock.
        cache_context = self._create_cache_context(
            kv_caches,
            instance_id=instance_id,
            engine_type=engine_type,
            layout_hints=layout_hints or None,
            engine_group_infos=engine_group_infos,
            chunk_size=chunk_size,
        )
        with ExitStack() as rollback:
            rollback.callback(cache_context.close)
            build_dma_contexts(cache_context, self._l1_memory_tags)
            rollback.pop_all()
        kv_groups_manager = cache_context.kv_layer_groups_manager
        num_object_groups = kv_groups_manager.num_object_groups
        event_backend = get_event_ipc_backend(cache_context.device)
        event_backend.check_event_support(cache_context.device)
        layout_desc = get_layout_desc(cache_context, chunk_size, object_group_id=0)
        # One layout per object group, also in the single-group case: no
        # None special-casing downstream (group 0 maps to the merged layout).
        group_layout_descs = {
            gid: get_layout_desc(cache_context, chunk_size, object_group_id=gid)
            for gid in range(num_object_groups)
        }
        group_unfull_chunk_layout_descs = {
            gid: get_unfull_chunk_layout_desc(cache_context, gid)
            for gid in range(num_object_groups)
        }
        attn_desc = kv_groups_manager.get_attn_desc()
        try:
            self._ctx.layout_desc_registry.register(
                model_name,
                world_size,
                layout_desc,
                chunk_size,
                self._ctx.hash_algorithm_name,
                attn_desc=attn_desc,
                group_layout_descs=group_layout_descs,
                group_unfull_chunk_layout_descs=group_unfull_chunk_layout_descs,
                shard_replication_desc=_fold_shard_replication_desc(
                    kv_groups_manager.object_groups, engine_group_infos
                ),
                engine_id=engine_id,
            )
        except ValueError:
            cache_context.close()
            raise

        token_hasher = self._ctx.layout_desc_registry.get_token_hasher(
            model_name, world_size, engine_id
        )
        with self._lock:
            self._cache_contexts[instance_id] = ContextEntry(
                cache_context=cache_context,
                model_name=model_name,
                world_size=world_size,
                token_hasher=token_hasher,
                last_seen=now,
                has_liveness_signal=False,
                event_backend=event_backend,
                event_profile=event_profile,
                worker_set_id=worker_set_id,
                shard_geometry=shard_geometry,
                engine_id=engine_id,
            )

        logger.info(
            "Registered KV cache for GPU ID %d with %d layers",
            instance_id,
            cache_context.num_layers,
        )
        return event_profile

    @request_handler()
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
            if instance_id is not None:
                ids = [instance_id] if instance_id in self._cache_contexts else []
            else:
                ids = [
                    iid
                    for iid, entry in self._cache_contexts.items()
                    if entry.worker_set_id == worker_set_id
                ]
            entries = [self._cache_contexts.pop(iid) for iid in ids]
        if not entries and instance_id is not None:
            logger.warning(
                "No registered GPU context found for instance ID %d", instance_id
            )
            return

        if worker_set_id is not None and ids:
            logger.warning(
                "Unregistering worker set %r. All workers must have stopped",
                worker_set_id,
            )

        # Keep the entries only in this list so _release_entries' reclaim
        # actually unmaps the IPC segments. The release runs on the device's
        # release thread: it can wait on a stuck stream, and this handler runs
        # on the MQ main loop.
        self._submit_release(entries)
        for iid in ids:
            logger.info("Unregistered KV cache for GPU ID %d", iid)
        if worker_set_id is not None:
            drop_mirrored_instance_state(self._liveness_targets, ids)
            logger.info(
                "Worker set %r released %d GPU instances", worker_set_id, len(ids)
            )

    @request_handler(
        HandlerType.BLOCKING,
        requires_client_affinity=True,
    )
    @_lmcache_nvtx_annotate
    def store(
        self,
        key: IPCCacheServerKey,
        instance_id: int,
        gpu_block_ids: list[list[int]],
        event_ipc_handle: bytes,
    ) -> tuple[bytes, bool]:
        """Store the GPU KV cache blocks to CPU; see store_with_chunk_mask."""
        handle, ok, _ = self.store_with_chunk_mask(
            key, instance_id, gpu_block_ids, event_ipc_handle
        )
        return handle, ok

    def store_with_chunk_mask(
        self,
        key: IPCCacheServerKey,
        instance_id: int,
        gpu_block_ids: list[list[int]],
        event_ipc_handle: bytes,
        skip_chunks: list[bool] | None = None,
        mask_object_groups: Sequence[int] | None = None,
    ) -> tuple[bytes, bool, list[bool]]:
        """Store the GPU KV cache blocks to CPU.

        Args:
            key: The IPC key for the KV cache blocks.
                Must have worker_id != None (worker store operation).
            instance_id: The GPU instance ID (such as PID).
            gpu_block_ids: GPU block IDs to store, indexed by LMCache KV
                group index.
            event_ipc_handle: The IPC handle of the event to wait on.
            skip_chunks: Optional per-chunk mask; True chunks are not stored
                (and report False in the returned mask).
            mask_object_groups: Object groups the returned mask checks; None
                checks every object group. A caller that reads only some
                groups passes those.

        Returns:
            A tuple where the first element is the IPC handle of the event
            that signals the completion of the store operation, and the second
            element indicates whether the store operation completed without a
            fatal error (not whether every requested chunk was stored; see
            Notes). The event handle is empty when no device work was submitted.
            The third element marks per chunk whether every object group in
            ``mask_object_groups`` (default: every object group) committed it.

        Raises:
            RuntimeError: If the backend does not support IPC event handles.

        Notes:
            All-or-nothing. If ``gpu_block_ids`` do not fully cover every chunk
            ``key`` resolves to for every LMCache group (e.g. a caller/protocol
            bug) or a copy fails, the whole store is skipped and nothing is
            committed; a subsequent retrieve misses and the engine recomputes.
            The boolean result reports whether the store completed without
            such a failure.
            On failure, the reservations are aborted on the copy stream after
            queued GPU writes drain.
            A key addressing an unfull chunk (``key.has_unfull_chunk``) also
            stores that chunk in the same transaction; its block IDs follow
            the full chunks' in every group, and its mask entry comes last.
        """
        st = time.perf_counter()

        entry = self.get_and_touch_context_entry(instance_id)
        if entry is None:
            # The worker can reconnect to a replacement server before its next
            # registration probe. No device work was submitted in that window,
            # so return an empty completion-event handle and a terminal False
            # response instead of leaving the request future unanswered. Echoing the
            # producer handle would make the originating process import its own
            # IPC event, which is invalid on HIP.
            logger.warning(
                "Rejecting STORE for unregistered GPU instance ID %d",
                instance_id,
            )
            return b"", False, []
        cache_context = entry.cache_context
        model_name = entry.model_name
        chunk_size = entry.chunk_size
        event_backend = entry.event_backend
        if event_backend is None:
            raise RuntimeError("Registered cache context has no event backend")

        num_object_groups = cache_context.kv_layer_groups_manager.num_object_groups
        obj_keys_per_obj_group = self._ctx.resolve_obj_keys(
            key, list(range(num_object_groups)), entry.token_hasher, entry.engine_id
        )
        unfull_obj_keys = (
            self._ctx.resolve_unfull_chunk_obj_keys(
                key, list(range(num_object_groups)), entry.token_hasher, entry.engine_id
            )
            if key.has_unfull_chunk(chunk_size)
            else []
        )
        num_chunks = len(obj_keys_per_obj_group[0])

        # NOTE: different engine groups may have different block sizes, so
        # ``blocks_per_chunk[i]`` is the number of blocks in one chunk for
        # group ``i``.
        blocks_per_chunk = [
            cache_context.calculate_num_blocks(chunk_size, group_idx)
            for group_idx in range(
                cache_context.kv_layer_groups_manager.num_kernel_groups
            )
        ]
        gpu_block_ids, unfull_block_ids = split_unfull_chunk_block_ids(
            gpu_block_ids, blocks_per_chunk, num_chunks, bool(unfull_obj_keys)
        )

        with (
            torch_dev.device(cache_context.device),
            torch_dev.stream(cache_context.stream),
        ):
            event = event_backend.create_event(cache_context.device)

            # Fail closed: every LMCache group must have block IDs covering all
            # chunks. A short list (e.g. a caller/protocol bug) would otherwise
            # drive the transfer kernel to read out-of-bounds GPU memory, so skip
            # the whole store and commit nothing rather than caching a partial or
            # garbage entry. A later request can store it once the block IDs are
            # complete. Checked on the raw block ids, before cutting drops the
            # per-chunk blocks that sliding-window groups do not need.
            if any(
                len(group_block_ids) < num_chunks * bpc
                for group_block_ids, bpc in zip(
                    gpu_block_ids, blocks_per_chunk, strict=True
                )
            ):
                logger.warning(
                    "STORE block ID underflow for request_id=%s: each group needs "
                    "num_chunks * blocks_per_chunk block IDs for %d chunks "
                    "(per-group blocks_per_chunk=%s); skipping the store.",
                    key.request_id,
                    num_chunks,
                    blocks_per_chunk,
                )
                event_backend.record_event(event, cache_context.stream)
                return (
                    event_backend.export_event(event, cache_context.device),
                    False,
                    [],
                )

            # Chunks whose block ids are all the null block (e.g. align-mode
            # Mamba chunks holding no real state) carry no valid KV and must not
            # be committed. Computed on the raw block ids before downsampling
            # mutates them.
            null_block_id = self._ctx.null_block_id
            skipped_chunks = all_null_chunk_masks(
                gpu_block_ids,
                cache_context.kv_layer_groups_manager.object_groups,
                blocks_per_chunk,
                num_chunks,
                null_block_id,
            )

            block_ids_per_group_gpu = downsample_and_stage_block_ids(
                cache_context, gpu_block_ids
            )

            producer_event = event_backend.import_event(
                event_ipc_handle, cache_context.device
            )
            event_backend.wait_event(producer_event, cache_context.stream)
            import_token = cache_context.hold_imported_event(producer_event)
            submit_callback_to_stream(
                cache_context.cupy_stream,
                "release_imported_event",
                (instance_id, import_token),
            )

            # CPU-synchronous sentinel: a GPU store is about to be enqueued.
            # Must be published via publish() (not publish_on_stream) so the
            # drain thread sees it before MP_REQUEST_END can race MP_STORE_END.
            self._ctx.event_bus.publish(
                Event(
                    event_type=EventType.MP_STORE_SUBMITTED,
                    session_id=key.request_id,
                    metadata={"device": str(cache_context.device)},
                )
            )

            # Worker 0 only: bindings depend on token content alone, so one
            # report covers every rank's keys. Published before finish_write
            # is enqueued so the token bindings precede the write-finished
            # events on the bus.
            if key.worker_id == 0 and self._ctx.event_bus.has_subscribers(
                EventType.MP_TOKENS
            ):
                self._publish_token_bindings(key, obj_keys_per_obj_group[0], chunk_size)

            transfer_key = next_transfer_key(key.request_id)
            self._ctx.event_bus.publish_on_stream(
                cache_context.cupy_stream,
                Event(
                    event_type=EventType.MP_STORE_START,
                    session_id=key.request_id,
                    metadata={
                        "device": str(cache_context.device),
                        "engine_id": instance_id,
                        "model_name": model_name,
                        "transfer_key": transfer_key,
                    },
                ),
            )

            reserved_dict: dict[ObjectKey, MemoryObj] = {}
            all_dict: dict[ObjectKey, MemoryObj] = {}
            # Captured before any copy runs, so a failed store aborts per owner.
            l1_owners: dict[ObjectKey, L1ManagerId] = {}
            total_bytes: int = 0
            store_succeeded = False
            try:
                for obj_group_id in range(num_object_groups):
                    obj_keys = obj_keys_per_obj_group[obj_group_id]
                    skip_mask = skipped_chunks[obj_group_id]
                    if skip_chunks is not None:
                        skip_mask = [
                            s or (i < len(skip_chunks) and skip_chunks[i])
                            for i, s in enumerate(skip_mask)
                        ]
                    keys_to_reserve = [
                        k for i, k in enumerate(obj_keys) if not skip_mask[i]
                    ]
                    layout_desc = get_layout_desc(
                        cache_context,
                        chunk_size,
                        object_group_id=obj_group_id,
                    )
                    (
                        reserved_dict,
                        reserved_owners,
                    ) = self._ctx.storage_manager.reserve_write(
                        keys_to_reserve, layout_desc
                    )
                    all_dict.update(reserved_dict)
                    l1_owners.update(reserved_owners)
                    if reserved_dict:
                        total_bytes += next(
                            iter(reserved_dict.values())
                        ).get_size() * len(reserved_dict)

                    # Keys not in reserved_dict (all-null chunks skipped above, or
                    # skipped by the storage manager) become None entries; the
                    # helper skips them for D2H.
                    memory_objs: list[MemoryObj | None] = [
                        reserved_dict.get(obj_key) for obj_key in obj_keys
                    ]

                    # NOTE: batch_size must stay 1 for store.
                    cache_context.transfer_object_group(
                        block_ids_per_group_gpu,
                        memory_objs,
                        object_group_id=obj_group_id,
                        batch_size=1,
                        skip_first_n_tokens=0,
                        direction=lmcache_native.TransferDirection.D2H,
                        transfer_key=transfer_key,
                        block_ids_host=gpu_block_ids,
                    )

                if unfull_obj_keys:
                    (
                        unfull_reserved,
                        unfull_copied_bytes,
                    ) = self._store_unfull_chunk_objects(
                        cache_context,
                        key,
                        unfull_obj_keys,
                        unfull_block_ids,
                        l1_owners,
                        chunk_size,
                    )
                    all_dict.update(unfull_reserved)
                    total_bytes += unfull_copied_bytes

                store_succeeded = True
            except UnconfirmedDMAError:
                # A write may still land in the reserved slab space: keep the
                # reservations rather than abort them.
                l1_owners = {}
                raise
            except Exception:
                logger.exception("Cannot store keys due to exception")
            finally:
                event_backend.record_event(event, cache_context.stream)
                # Fail closed: commit the reserved objects only when every chunk
                # copied successfully; otherwise the whole store is skipped.
                stored_count = len(all_dict) if store_succeeded else 0
                if stored_count:
                    submit_callback_to_stream(
                        cache_context.cupy_stream,
                        "finish_write",
                        l1_owners,
                    )
                else:
                    total_bytes = 0
                    if l1_owners:
                        # Abort after the partial copies drain, not at write TTL.
                        submit_callback_to_stream(
                            cache_context.cupy_stream, "abort_write", l1_owners
                        )
                # Report only chunks that actually stored, plus the unfull
                # chunk's tokens when every object group stored it.
                stored_chunks = (
                    sum(
                        any(keys[i] in all_dict for keys in obj_keys_per_obj_group)
                        for i in range(num_chunks)
                    )
                    if stored_count
                    else 0
                )
                num_tokens = stored_chunks * chunk_size
                if (
                    stored_count
                    and unfull_obj_keys
                    and all(k in all_dict for k in unfull_obj_keys)
                ):
                    num_tokens += key.end % chunk_size
                self._ctx.event_bus.publish_on_stream(
                    cache_context.cupy_stream,
                    Event(
                        event_type=EventType.MP_STORE_END,
                        session_id=key.request_id,
                        metadata={
                            "stored_count": stored_count,
                            "device": str(cache_context.device),
                            "engine_id": instance_id,
                            "model_name": model_name,
                            "total_bytes": total_bytes,
                            "num_tokens": num_tokens,
                            "transfer_key": transfer_key,
                        },
                    ),
                )

        ed = time.perf_counter()
        if num_tokens:
            logger.info(
                "Stored %d of %d requested tokens in %.3f seconds",
                num_tokens,
                num_chunks * chunk_size
                + (key.end % chunk_size if unfull_obj_keys else 0),
                ed - st,
            )

        # A chunk is stored only when every checked object group committed
        # its key.
        mask_gids = (
            range(num_object_groups)
            if mask_object_groups is None
            else [g for g in mask_object_groups if 0 <= g < num_object_groups]
        )
        stored_mask = [
            store_succeeded
            and all(obj_keys_per_obj_group[g][i] in all_dict for g in mask_gids)
            for i in range(num_chunks)
        ]
        if unfull_obj_keys:
            stored_mask.append(
                store_succeeded
                and all(unfull_obj_keys[g] in all_dict for g in mask_gids)
            )
        return (
            event_backend.export_event(event, cache_context.device),
            store_succeeded,
            stored_mask,
        )

    def _create_cache_context(
        self,
        kv_caches: KVCache,
        *,
        instance_id: int,
        engine_type: EngineType,
        layout_hints: LayoutHints | None,
        engine_group_infos: Sequence[EngineGroupInfo],
        chunk_size: int,
    ) -> BaseCacheContext:
        """Build the cache context for a newly registered instance.

        ``instance_id`` is the registering instance. The default ignores it;
        a subclass can use it to look up per-instance data that its worker
        sent before registering. Overrides using the base context transfer
        implementation must pass ``object_group_transfer`` at construction.
        The caller builds the DMA contexts of whatever this returns.

        Args:
            kv_caches: Wrapped engine KV cache tensors.
            instance_id: Registering worker instance identifier.
            engine_type: Serving engine that owns the tensors.
            layout_hints: Optional engine-provided layout metadata.
            engine_group_infos: Engine-neutral KV group metadata.
            chunk_size: Effective logical tokens per LMCache chunk.

        Returns:
            The platform cache context for this registration.
        """
        return create_cache_context(
            kv_caches,
            chunk_size,
            layout_hints=layout_hints,
            engine_group_infos=engine_group_infos,
            engine_type=engine_type,
            separate_object_groups=self._ctx.separate_object_groups,
            full_sw_kv=self._ctx.full_sw_kv,
            object_group_transfer=transfer_kv_per_object_group,
        )

    @request_handler(
        HandlerType.BLOCKING,
        requires_client_affinity=True,
    )
    @_lmcache_nvtx_annotate
    def retrieve(
        self,
        key: IPCCacheServerKey,
        instance_id: int,
        gpu_block_ids: list[list[int]],
        event_ipc_handle: bytes,
        skip_first_n_tokens: int = 0,
    ) -> Deferred[tuple[bytes, bool]]:
        """Retrieve the CPU KV cache and put into GPU blocks.

        Args:
            key: The IPC key for the KV cache blocks.
                Must have worker_id != None (worker retrieve operation).
            instance_id: The GPU instance ID (such as PID).
            gpu_block_ids: GPU block IDs to retrieve into, indexed by LMCache
                KV group index.
            event_ipc_handle: The IPC handle of the event to wait on.
            skip_first_n_tokens: Number of tokens to skip writing at
                the start of the retrieve range. This avoids overwriting
                APC-shared GPU blocks that may be read concurrently by other
                requests.

        Returns:
            A Deferred of a tuple where the first element is the IPC handle
            of the event that signals the completion of the retrieve operation,
            and the second element indicates whether the key was successfully
            retrieved. The event handle is empty when no device work was
            submitted. It completes once all device work is queued: before
            this method returns, unless a DMA context reports later. An error
            recording the event is its exception.

        Raises:
            RuntimeError: If the backend does not support IPC event handles.

        Note:
            A key addressing an unfull chunk (``key.has_unfull_chunk``) also
            retrieves that chunk, which the lookup read-locked, in the same
            transaction; its block IDs follow the full chunks' in every group.
            ``skip_first_n_tokens`` counts from ``key.start``, so it reaches
            the unfull chunk only when the range has no full chunk (the
            engine's prefix cache already holds part of the unfull chunk).
        """
        st = time.perf_counter()

        entry = self.get_and_touch_context_entry(instance_id)
        if entry is None:
            # See store(): there is no completion event because no device work
            # was submitted. The False result lets the caller recover or
            # recompute without importing its own producer event.
            logger.warning(
                "Rejecting RETRIEVE for unregistered GPU instance ID %d",
                instance_id,
            )
            return Deferred.completed((b"", False))
        cache_context = entry.cache_context
        model_name = entry.model_name
        chunk_size = entry.chunk_size
        event_backend = entry.event_backend
        if event_backend is None:
            raise RuntimeError("Registered cache context has no event backend")

        num_object_groups = cache_context.kv_layer_groups_manager.num_object_groups
        obj_keys_per_obj_group = self._ctx.resolve_obj_keys(
            key, list(range(num_object_groups)), entry.token_hasher, entry.engine_id
        )
        unfull_obj_keys = (
            self._ctx.resolve_unfull_chunk_obj_keys(
                key, list(range(num_object_groups)), entry.token_hasher, entry.engine_id
            )
            if key.has_unfull_chunk(chunk_size)
            else []
        )
        num_chunks = len(obj_keys_per_obj_group[0])

        blocks_per_chunk = [
            cache_context.calculate_num_blocks(chunk_size, group_idx)
            for group_idx in range(
                cache_context.kv_layer_groups_manager.num_kernel_groups
            )
        ]
        gpu_block_ids, unfull_block_ids = split_unfull_chunk_block_ids(
            gpu_block_ids, blocks_per_chunk, num_chunks, bool(unfull_obj_keys)
        )

        with ExitStack() as scope:
            if not scope.enter_context(entry.running_retrieve()):
                # Closed meanwhile: answer as for an unregistered instance,
                # without touching the cache context.
                logger.warning(
                    "Rejecting RETRIEVE for unregistered GPU instance ID %d",
                    instance_id,
                )
                return Deferred.completed((b"", False))
            # CPU-synchronous sentinel: a GPU retrieve is about to be enqueued.
            # Must be published via publish() (not publish_on_stream) so the
            # drain thread sees it before MP_REQUEST_END can race MP_RETRIEVE_END.
            self._ctx.event_bus.publish(
                Event(
                    event_type=EventType.MP_RETRIEVE_SUBMITTED,
                    session_id=key.request_id,
                    metadata={"device": str(cache_context.device)},
                )
            )

            transfer_key = next_transfer_key(key.request_id)
            self._ctx.event_bus.publish_on_stream(
                cache_context.cupy_stream,
                Event(
                    event_type=EventType.MP_RETRIEVE_START,
                    session_id=key.request_id,
                    metadata={
                        "device": str(cache_context.device),
                        "engine_id": instance_id,
                        "model_name": model_name,
                        "transfer_key": transfer_key,
                    },
                ),
            )
            scope.enter_context(torch_dev.device(cache_context.device))
            scope.enter_context(torch_dev.stream(cache_context.stream))
            dma_contexts = scope.enter_context(retrieve_dma_contexts())
            event = event_backend.create_event(cache_context.device)

            # Fail closed: a short block-id list would drive the transfer
            # kernel to write out-of-bounds GPU memory. Checked on the raw
            # block ids, before cutting drops the per-chunk blocks that
            # sliding-window groups do not need.
            if any(
                len(group_block_ids) < num_chunks * bpc
                for group_block_ids, bpc in zip(
                    gpu_block_ids, blocks_per_chunk, strict=True
                )
            ):
                logger.error(
                    "RETRIEVE block ID underflow for request_id=%s: each group "
                    "needs num_chunks * blocks_per_chunk block IDs for %d "
                    "chunks (per-group blocks_per_chunk=%s); skipping the "
                    "retrieve.",
                    key.request_id,
                    num_chunks,
                    blocks_per_chunk,
                )
                event_backend.record_event(event, cache_context.stream)
                return Deferred.completed(
                    (event_backend.export_event(event, cache_context.device), False)
                )

            # Cut and stage all block_ids to GPU once before the transfer
            block_ids_per_group_gpu = downsample_and_stage_block_ids(
                cache_context, gpu_block_ids
            )
            producer_event = event_backend.import_event(
                event_ipc_handle, cache_context.device
            )
            event_backend.wait_event(producer_event, cache_context.stream)
            import_token = cache_context.hold_imported_event(producer_event)
            submit_callback_to_stream(
                cache_context.cupy_stream,
                "release_imported_event",
                (instance_id, import_token),
            )

            # Per object group, the prefetch only locked the in-window suffix
            # (the last ``num_chunks_in_sw`` chunks; the whole prefix for full
            # attention, where the value is < 0). Read and transfer only those.
            # Aux (connector-private) groups are never served by the
            # std retrieve: the lookup does not lock their keys and their
            # block-id entry is a placeholder -- reading them would be an
            # unlocked read of a plane nobody consumes here.
            attn_desc = cache_context.kv_layer_groups_manager.get_attn_desc()
            skipped_groups = {
                g for g, kind in enumerate(attn_desc.group_kinds) if kind == "aux"
            }
            group_skips = [
                0 if window < 0 else max(0, num_chunks - window)
                for window in attn_desc.num_chunks_in_sw
            ]
            unfull_retained_keys = [
                obj_key
                for group, obj_key in enumerate(unfull_obj_keys)
                if group not in skipped_groups
            ]
            expected_retained = len(unfull_retained_keys) + sum(
                num_chunks - skip
                for g, skip in enumerate(group_skips)
                if g not in skipped_groups
            )

            prefetched_keys: list[ObjectKey] = []
            read_owners = self._ctx.get_read_owners(key.request_id)
            retained_keys = [
                obj_key
                for group, keys in enumerate(obj_keys_per_obj_group)
                if group not in skipped_groups
                for obj_key in keys[group_skips[group] :]
            ] + unfull_retained_keys
            # Release every retained lock, including groups that a later
            # transfer failure may leave unvisited.
            if read_owners is None:
                # A single L1 holds every read lock.
                (only_l1,) = self._l1_memory_tags
                read_completion = dict.fromkeys(retained_keys, only_l1)
            else:
                read_completion = {k: read_owners[k] for k in retained_keys}
            total_bytes = 0
            handler_outcome = DMAFlushResult.OK
            try:
                for obj_group_id in range(num_object_groups):
                    if obj_group_id in skipped_groups:
                        continue
                    skip = group_skips[obj_group_id]
                    in_window_keys = obj_keys_per_obj_group[obj_group_id][skip:]
                    # Only an unfull chunk: no full chunk to read.
                    if unfull_obj_keys and (not in_window_keys):
                        continue
                    found_keys, window_objs = self._ctx.storage_manager.unsafe_read(
                        in_window_keys, l1_owners=read_owners
                    )
                    if not window_objs or found_keys != in_window_keys:
                        logger.error("Some keys not found during retrieve!")
                        handler_outcome = DMAFlushResult.FAILED
                        break

                    total_bytes += sum(mo.get_size() for mo in window_objs)
                    # None-pad the skipped prefix so block-id slicing is unchanged.
                    memory_objs: list[MemoryObj | None] = [None] * skip + window_objs
                    cache_context.transfer_object_group(
                        block_ids_per_group_gpu,
                        memory_objs,
                        object_group_id=obj_group_id,
                        batch_size=cache_context.max_batch_size,
                        skip_first_n_tokens=skip_first_n_tokens,
                        direction=lmcache_native.TransferDirection.H2D,
                        transfer_key=transfer_key,
                        block_ids_host=gpu_block_ids,
                    )
                    prefetched_keys.extend(in_window_keys)
                if handler_outcome is DMAFlushResult.OK and unfull_retained_keys:
                    # A full chunk's later scatter would overwrite a block
                    # the unfull chunk shares with it.
                    if any(
                        not set(full).isdisjoint(unfull)
                        for full, unfull in zip(
                            gpu_block_ids, unfull_block_ids, strict=True
                        )
                    ):
                        dma_contexts.settle()
                    total_bytes += self._retrieve_unfull_chunk_objects(
                        cache_context,
                        key,
                        unfull_retained_keys,
                        [
                            group
                            for group in range(num_object_groups)
                            if group not in skipped_groups
                        ],
                        unfull_block_ids,
                        max(0, skip_first_n_tokens - num_chunks * chunk_size),
                        chunk_size,
                    )
                    prefetched_keys.extend(unfull_retained_keys)
            except UnconfirmedDMAError:
                # The copy may still run: the read locks are kept and the
                # engine gets an error, not the completion event.
                logger.exception("A retrieve's DMA may still be running")
                handler_outcome = DMAFlushResult.UNCONFIRMED
            except Exception:
                logger.exception("Cannot retrieve keys due to exception")
                handler_outcome = DMAFlushResult.FAILED
            finally:
                completion = _RetrieveCompletion(
                    cache_context=cache_context,
                    event_backend=event_backend,
                    event=event,
                    read_completion=read_completion,
                    event_bus=self._ctx.event_bus,
                    end_event=Event(
                        event_type=EventType.MP_RETRIEVE_END,
                        session_id=key.request_id,
                        metadata={
                            "retrieved_count": len(prefetched_keys),
                            "device": str(cache_context.device),
                            "engine_id": instance_id,
                            "model_name": model_name,
                            "cache_salt": key.cache_salt,
                            "total_bytes": total_bytes,
                            "transfer_key": transfer_key,
                        },
                    ),
                    tokens_if_succeeded=(
                        num_chunks * chunk_size
                        + (key.end % chunk_size if unfull_obj_keys else 0)
                        if len(prefetched_keys) == expected_retained
                        else 0
                    ),
                    started_at=st,
                )
                entry.add_pending_retrieve(completion)
                # finish runs once, when the last context reports: now, or
                # after this handler returned.
                try:
                    dma_contexts.flush(handler_outcome, completion.finish)
                except Exception:
                    # A context that raised will not report.
                    logger.exception("Cannot flush the retrieve's DMA contexts")
                    completion.finish(DMAFlushResult.FAILED)
        if not completion.response.query() and dma_contexts.requests_may_overlap():
            completion.response.allow_overlap()
        return completion.response

    def _publish_token_bindings(
        self,
        key: IPCCacheServerKey,
        obj_keys: list[ObjectKey],
        chunk_size: int,
    ) -> None:
        """Publish one ``MP_TOKENS`` event for ``key``'s chunks.

        Pairs each complete chunk in ``[key.start, key.end)`` with its
        ObjectKey chunk hash, token position, and the preceding chunk's hash
        (``None`` for a sequence's first chunk). Must be called at store
        submission, before the write-finished events reach the bus, so the
        cache-event subscribers can stamp them onto the STORE entries. A
        store that later fails leaves only unused cache entries.

        Args:
            key: The IPC key of the store being submitted.
            obj_keys: One ObjectKey per complete chunk, in chunk order.
            chunk_size: Effective logical tokens per registered chunk.
        """
        # Complete chunks in [key.start, key.end) paired with the absolute
        # position of each chunk's first token. Prefix-chained chunk hashes
        # imply a position without revealing it, so it is reported here. A
        # trailing partial chunk has no stored KV to bind to.
        token_ids = unpack_token_ids(key.token_bytes)
        effective_len = min(len(token_ids), key.end)
        num_complete = effective_len - effective_len % chunk_size
        token_offsets = list(range(key.start, num_complete, chunk_size))
        token_chunks = [
            token_ids[offset : offset + chunk_size] for offset in token_offsets
        ]
        if not token_chunks:
            return
        if len(obj_keys) != len(token_chunks):
            logger.warning(
                "Skipping token bindings for request %s: %d resolved keys "
                "vs %d complete chunks in [%d, %d)",
                key.request_id,
                len(obj_keys),
                len(token_chunks),
                key.start,
                key.end,
            )
            return
        # Each chunk's hash chains to the preceding chunk's. The chunk before
        # ``key.start`` was hashed when this store's keys were resolved, so
        # the session still holds it.
        parent_hashes: list[bytes | None] = [None] * len(obj_keys)
        for index in range(1, len(obj_keys)):
            parent_hashes[index] = obj_keys[index - 1].chunk_hash
        if key.start >= chunk_size:
            session = self._ctx.session_manager.get(key.request_id)
            if session is not None:
                previous = session.get_hashes(key.start - chunk_size, key.start)
                if previous:
                    parent_hashes[0] = TokenHasher.hash_to_bytes(previous[0])
        self._ctx.event_bus.publish(
            Event(
                event_type=EventType.MP_TOKENS,
                session_id=key.request_id,
                metadata={
                    "chunk_hashes": [obj_key.chunk_hash for obj_key in obj_keys],
                    "token_chunks": token_chunks,
                    "token_offsets": token_offsets,
                    "parent_hashes": parent_hashes,
                },
            )
        )

    def _store_unfull_chunk_objects(
        self,
        cache_context: BaseCacheContext,
        key: IPCCacheServerKey,
        obj_keys: list[ObjectKey],
        block_ids: list[list[int]],
        l1_owners: dict[ObjectKey, L1ManagerId],
        chunk_size: int,
    ) -> tuple[dict[ObjectKey, MemoryObj], int]:
        """Reserve and copy out one object per object group for an unfull chunk.

        Runs inside a store transaction, on its stream, after the producer
        event was waited on. The objects are temporary when
        ``key.request_configs`` sets ``lmcache.temporary_unfull_chunk``.
        Nothing is stored when the server does not store unfull chunks
        (:attr:`MPCacheServerContext.stores_unfull_chunks`), when an object
        group's blocks are all null (no real state), or when an object is
        larger than the staging buffer.

        Args:
            cache_context: The worker's cache context.
            key: The store key; it addresses the unfull chunk.
            obj_keys: The unfull chunk's object key per object group.
            block_ids: The unfull chunk's block IDs per kernel group.
            l1_owners: Receives the owner of each reserved key, recorded
                before its copy so a failed store can abort it after the
                stream drains.
            chunk_size: Effective logical tokens per registered chunk.

        Returns:
            The reserved objects, keyed by object key, and the bytes copied
            out of the GPU for them (see :func:`transfer_unfull_chunk`).

        Raises:
            ValueError: If a kernel group has no block for the unfull chunk.
        """
        if not self._ctx.stores_unfull_chunks:
            return {}, 0
        manager = cache_context.kv_layer_groups_manager
        skip_blocks, lead_blocks = trim_unfull_chunk_block_ids(
            cache_context, block_ids, key.end % chunk_size
        )
        # Copied to the GPU only if an object takes the staged path.
        fitted_block_ids = DeferredBlockIds(cache_context, block_ids)
        null_groups = all_null_chunk_masks(
            block_ids,
            manager.object_groups,
            [len(group_block_ids) for group_block_ids in block_ids],
            1,
            self._ctx.null_block_id,
        )
        if any(null_mask[0] for null_mask in null_groups):
            return {}, 0
        object_buffers: list[torch.Tensor] = []
        for obj_group_id in range(len(obj_keys)):
            object_buffer = get_unfull_chunk_staging_buffer(cache_context, obj_group_id)
            # A tail missing in one object group is never hit, so store none.
            if object_buffer is None:
                logger.debug(
                    "Unfull chunk of request %s does not fit the staging "
                    "buffer; not storing it",
                    key.request_id,
                )
                return {}, 0
            object_buffers.append(object_buffer)
        is_temporary = bool(
            (key.request_configs or {}).get("lmcache.temporary_unfull_chunk", False)
        )
        reserved: dict[ObjectKey, MemoryObj] = {}
        copied_bytes = 0
        for obj_group_id, (obj_key, object_buffer) in enumerate(
            zip(obj_keys, object_buffers, strict=True)
        ):
            group_reserved, group_owners = self._ctx.storage_manager.reserve_write(
                [obj_key],
                get_unfull_chunk_layout_desc(cache_context, obj_group_id),
                is_temporary=is_temporary,
            )
            reserved.update(group_reserved)
            l1_owners.update(group_owners)
            memory_obj = reserved.get(obj_key)
            # Unreserved: already resident or out of memory.
            if memory_obj is None:
                continue
            copied_bytes += transfer_unfull_chunk(
                cache_context,
                fitted_block_ids,
                skip_blocks,
                lead_blocks,
                memory_obj,
                obj_group_id,
                object_buffer,
                lmcache_native.TransferDirection.D2H,
            )
        return reserved, copied_bytes

    def _retrieve_unfull_chunk_objects(
        self,
        cache_context: BaseCacheContext,
        key: IPCCacheServerKey,
        obj_keys: list[ObjectKey],
        obj_group_ids: list[int],
        block_ids: list[list[int]],
        skip_first_n_tokens: int,
        chunk_size: int,
    ) -> int:
        """Copy an unfull chunk's read-locked objects into the GPU blocks.

        Runs inside a retrieve transaction, on its stream, after the producer
        event was waited on; the transaction releases the read locks.

        Args:
            cache_context: The worker's cache context.
            key: The retrieve key; it addresses the unfull chunk.
            obj_keys: The unfull chunk's object keys, one per entry of
                ``obj_group_ids``.
            obj_group_ids: The object groups to retrieve.
            block_ids: The unfull chunk's block IDs per kernel group.
            skip_first_n_tokens: Leading tokens of the unfull chunk not to
                write: the engine's prefix cache holds them in shared blocks.
            chunk_size: Effective logical tokens per registered chunk.

        Returns:
            The bytes copied into the GPU (see :func:`transfer_unfull_chunk`).

        Raises:
            ValueError: If an object is missing or does not fit the staging
                buffer (a store never keeps one that does not), or a kernel
                group has no block for the unfull chunk.
        """
        skip_blocks, lead_blocks = trim_unfull_chunk_block_ids(
            cache_context,
            block_ids,
            key.end % chunk_size,
            skip_first_n_tokens,
        )
        # Copied to the GPU only if an object takes the staged path.
        fitted_block_ids = DeferredBlockIds(cache_context, block_ids)
        found_keys, memory_objs = self._ctx.storage_manager.unsafe_read(
            obj_keys, l1_owners=self._ctx.get_read_owners(key.request_id)
        )
        object_buffers: list[torch.Tensor] = []
        for obj_group_id in obj_group_ids:
            object_buffer = get_unfull_chunk_staging_buffer(cache_context, obj_group_id)
            if object_buffer is not None:
                object_buffers.append(object_buffer)
        if found_keys != obj_keys or len(object_buffers) != len(obj_group_ids):
            raise ValueError(
                f"unfull chunk of request {key.request_id} not found during retrieve"
            )
        copied_bytes = 0
        for obj_group_id, memory_obj, object_buffer in zip(
            obj_group_ids, memory_objs, object_buffers, strict=True
        ):
            copied_bytes += transfer_unfull_chunk(
                cache_context,
                fitted_block_ids,
                skip_blocks,
                lead_blocks,
                memory_obj,
                obj_group_id,
                object_buffer,
                lmcache_native.TransferDirection.H2D,
            )
        return copied_bytes

    @cached_property
    def _l1_memory_tags(self) -> dict[L1ManagerId, MemoryTags]:
        """The memory tags of each L1 by owner id, read once: they are fixed
        for the storage manager's lifetime."""
        return {
            owner: info.memory_tags
            for owner, info in self._ctx.storage_manager.describe_l1_memory().items()
        }
