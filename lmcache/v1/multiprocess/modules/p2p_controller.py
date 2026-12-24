# SPDX-License-Identifier: Apache-2.0
"""P2PController: peer discovery, adapter lifecycle, lookup and write serving."""

# Standard
from dataclasses import dataclass
from enum import Enum
from functools import cached_property, partial
from typing import TYPE_CHECKING, cast
import threading
import time

# Third Party
import httpx

# First Party
from lmcache.lmcache_native import Bitmap
from lmcache.v1.common.logging import init_logger
from lmcache.v1.common.periodic_thread import (
    PeriodicThread,
    ThreadLevel,
    ThreadRunSummary,
    create_periodic_thread,
)
from lmcache.v1.common.transfer_channel.api import TransferChannelAddress
from lmcache.v1.distributed.api import (
    GroupedObjectKeys,
    MemoryLayoutDesc,
    MemoryResidency,
    MemorySegment,
    MemoryTags,
    ObjectKey,
    PrefetchHandle,
    PrefetchTaskSpec,
)
from lmcache.v1.distributed.config import L1ManagerConfig
from lmcache.v1.distributed.internal_api import (
    L1ManagerId,
    L1MemoryDesc,
    L1MemoryInfo,
)
from lmcache.v1.distributed.l2_adapters.config import (
    L2AdapterConfigBase,
    get_l2_adapter_config_class,
)
from lmcache.v1.distributed.l2_adapters.cxl_peer_l2_adapter import (
    READ_WINDOW_S,
    CxlPeerL2AdapterConfig,
    DevDaxSlab,
)
from lmcache.v1.distributed.transfer_channel import (
    delete_transfer_channel_context,
    initialize_transfer_channel_context,
)
from lmcache.v1.memory_management import MemoryObj
from lmcache.v1.mp_observability.otel_init import register_gauge
from lmcache.v1.multiprocess.config import CoordinatorConfig, P2PConfig
from lmcache.v1.multiprocess.engine_context import MPCacheServerContext
from lmcache.v1.multiprocess.engine_module import (
    DiscoverableModule,
    EngineModule,
    ModuleBuildContext,
)
from lmcache.v1.multiprocess.request_handler import HandlerType, request_handler

if TYPE_CHECKING:
    # First Party
    from lmcache.v1.distributed.l2_adapters.p2p_l2_adapter import P2PL2AdapterConfig
    from lmcache.v1.distributed.storage_manager import StorageManager

logger = init_logger(__name__)

# Sentinel address for keys that were not found (or fell past the L1 prefix).
_INVALID_ADDRESS = TransferChannelAddress(offset=-1, size=0)

# Consecutive missed polls a peer may be absent before its adapter is removed.
_MAX_MISSES = 3

# The L1 registered with the transfer channel: the one peers read and write.
_P2P_L1_TAGS = MemoryTags(segment=MemorySegment.DRAM, residency=MemoryResidency.LOCAL)

# The L1 peers map in load mode cxl.
_CXL_L1_TAGS = MemoryTags(segment=MemorySegment.CXL, residency=MemoryResidency.LOCAL)

# Keeps peer writes apart from this server's own stores. A peer's commit can
# arrive after its reservation expired, and must not act on a local store that
# reserved the key since.
_P2P_WRITER_TAG = "p2p"


def _find_p2p_l1(
    storage_manager: "StorageManager", tags: MemoryTags
) -> tuple[L1ManagerId, L1MemoryInfo]:
    """Find the L1 that peers read and write: the one with the given tags.

    Args:
        storage_manager: The storage manager whose L1s are searched.
        tags: The memory tags to match.

    Returns:
        The owner id and description of that L1.

    Raises:
        ValueError: The storage manager does not have exactly one such L1.
    """
    matches = [
        (owner, info)
        for owner, info in storage_manager.describe_l1_memory().items()
        if info.memory_tags == tags
    ]
    if len(matches) != 1:
        kind = "Device-DAX" if tags == _CXL_L1_TAGS else "local DRAM"
        raise ValueError(f"P2P requires exactly one {kind} L1, found {len(matches)}")
    return matches[0]


def _own_slab(p2p_config: P2PConfig, ctx: MPCacheServerContext) -> DevDaxSlab | None:
    """Return the slab this server lends; None outside load mode cxl.

    Raises:
        ValueError: If there is no single Device-DAX L1 that can lend.
    """
    if p2p_config.load_mode != "cxl":
        return None
    try:
        return DevDaxSlab.lent_by(ctx.devdax_l1_config, p2p_config.cxl_pool_id)
    except ValueError as e:
        raise ValueError(
            "--p2p-load-mode cxl needs one Device-DAX L1 (--l1-devdax-path) "
            f"and --l1-read-ttl-seconds above {READ_WINDOW_S}: {e}"
        ) from e


def _lent(transfer_url: str, slab: DevDaxSlab | None) -> str:
    """Return the key of what a peer lends: its transfer url or slab range."""
    if slab is None:
        return transfer_url
    return f"cxl:{slab.pool_id}@{slab.offset}"


def _group_keys_by_object_group_and_rank(
    keys: list[ObjectKey],
    group_layout_descs: dict[int, MemoryLayoutDesc],
) -> list[GroupedObjectKeys]:
    """Bucket a flat key list into one key row per ``(object group, kv rank)``.

    With ``"full"`` fetching each key is looked up on its own, so rows only
    need equal lengths and one layout each. The requester sends one
    equal-length row per ``(object group, kv rank)``; bucketing on both
    fields rebuilds those rows.

    Args:
        keys: The keys received over RPC, in request order.
        group_layout_descs: Memory layout per object group id.

    Returns:
        One :class:`GroupedObjectKeys` per ``(object group, kv rank)``, in
        first-seen order, each paired with its object group's layout. Empty
        when ``keys`` is empty, when the rows have different numbers of keys,
        or when a key's object group has no entry in ``group_layout_descs``.

    Note:
        Only ``"full"`` fetching.
    """
    by_row: dict[tuple[int, int], list[ObjectKey]] = {}
    for key in keys:
        by_row.setdefault((key.object_group_id, key.kv_rank), []).append(key)
    row_sizes = {row: len(row_keys) for row, row_keys in by_row.items()}
    if len(set(row_sizes.values())) > 1:
        logger.error(
            "P2P lookup: (object group, kv rank) rows received different "
            "numbers of keys (%s); treating all %d keys as misses",
            row_sizes,
            len(keys),
        )
        return []
    rows: list[GroupedObjectKeys] = []
    for (object_group_id, _), row_keys in by_row.items():
        layout_desc = group_layout_descs.get(object_group_id)
        if layout_desc is None:
            logger.error(
                "P2P lookup: no layout for object group %d (have %s); "
                "treating all %d keys as misses",
                object_group_id,
                sorted(group_layout_descs),
                len(keys),
            )
            return []
        rows.append(
            GroupedObjectKeys(
                keys=row_keys,
                object_group_id=object_group_id,
                layout_desc=layout_desc,
            )
        )
    return rows


class _P2PState(Enum):
    """Registration state of this instance as seen by the coordinator."""

    REGISTERED = "registered"
    DISCONNECTED = "disconnected"
    UNREGISTERED = "unregistered"


@dataclass
class _PeerInstance:
    """A peer's P2P-relevant connection info parsed from ``GET /instances``."""

    instance_id: str
    ip: str
    p2p_advertised_url: str
    mq_port: int
    slab: DevDaxSlab | None = None
    registration_time: float = 0.0


def _slab_holders(instances: list[_PeerInstance]) -> dict[str, str]:
    """Return who holds each slab: its latest registration.

    A server that restarts under a new instance id takes its slab over, while
    the coordinator may still list the dead one.

    Args:
        instances: The listed instances; those without a slab are skipped.

    Returns:
        Instance ids by the key _lent gives their slab.
    """
    latest: dict[str, _PeerInstance] = {}
    for inst in instances:
        if inst.slab is None:
            continue
        key = _lent(inst.p2p_advertised_url, inst.slab)
        if key not in latest or (
            inst.registration_time >= latest[key].registration_time
        ):
            latest[key] = inst
    return {key: inst.instance_id for key, inst in latest.items()}


@dataclass
class _PeerAdapter:
    """Bookkeeping for a P2P L2 adapter created for a single peer."""

    adapter_id: int
    ip: str
    p2p_advertised_url: str
    mq_port: int
    slab: DevDaxSlab | None = None
    consecutive_misses: int = 0


@dataclass
class _P2PLookupJob:
    handle: PrefetchHandle
    """ The handle returned by the storage manager """

    keys: list[ObjectKey]
    """ The object keys submitted for this lookup, in request order """

    key_groups: list[GroupedObjectKeys]
    """ The same keys as submitted to the storage manager, one row per
    (object group, kv rank); the status result is one bitmap per row """

    submitted_at: float
    """ ``time.monotonic()`` when the lookup was submitted; a job older than
    the lookup timeout is treated as abandoned by its requester """


class P2PController(DiscoverableModule, EngineModule):
    """Serves peers' lookup and write requests and keeps one L2 adapter per peer.

    P2P is enabled when ``p2p_config`` carries an advertise URL or load mode
    cxl; otherwise the controller only answers the peer RPCs.

    Args:
        ctx: Shared engine context providing the storage manager and friends.
        p2p_config: Peer-to-peer configuration; inert unless enabled.
        coordinator_config: Coordinator connection used for peer discovery.
        instance_id: Stable id of this instance, used to exclude itself from the
            discovered peer set.
    """

    module_name = "p2p_controller"
    rpc_service = "p2p"

    @classmethod
    def create(cls, build_ctx: ModuleBuildContext) -> EngineModule | None:
        """Build the controller; it applies to every configuration."""
        return cls(
            build_ctx.engine_context,
            build_ctx.mp_config.p2p_config,
            build_ctx.coordinator_config,
            build_ctx.mp_config.instance_id,
        )

    def __init__(
        self,
        ctx: MPCacheServerContext,
        p2p_config: P2PConfig,
        coordinator_config: CoordinatorConfig,
        instance_id: str,
    ) -> None:
        self._ctx = ctx
        self._p2p_config = p2p_config
        self._slab = _own_slab(p2p_config, ctx)
        self._l1_tags = _CXL_L1_TAGS if self._slab else _P2P_L1_TAGS
        # Start of the lent slab.
        self._slab_ptr = 0
        if self._slab is not None:
            self._slab_ptr = cast(L1MemoryDesc, self._p2p_l1[1].memory_desc).ptr
        self._instance_id = instance_id
        self._next_task_id = 0
        self._jobs: dict[int, _P2PLookupJob] = {}
        self._job_lock = threading.Lock()
        # Last abandoned-job scan time; unlocked, as a race only adds a scan.
        self._last_drop_time = time.monotonic()

        # Orchestration state (guarded by _orch_lock; written only by the poll
        # thread, read by report_status).
        self._orch_lock = threading.Lock()
        self._state = _P2PState.UNREGISTERED
        self._adapters: dict[str, _PeerAdapter] = {}
        # Adapter id -> (peer id, what the peer lends) of refused removals,
        # retried every cycle.
        self._pending_removals: dict[int, tuple[str, str]] = {}

        self._instances_url = ""
        self._http_client: httpx.Client | None = None
        self._poll_thread: PeriodicThread | None = None

        if p2p_config.enabled:
            self._start_orchestration(coordinator_config)

        self._setup_metrics()

    def _start_transfer_channel(self) -> None:
        """Register the local DRAM L1 with the transfer channel.

        Raises:
            ValueError: There is not exactly one local DRAM L1, it exposes
                no registerable memory buffer, or the L1 read TTL does not
                exceed the load timeout enough.
        """
        # Peers read the L1 registered with the transfer channel: the one
        # local DRAM L1.
        _, l1_info = self._p2p_l1
        l1_memory_desc = l1_info.memory_desc
        if l1_memory_desc is None:
            raise ValueError(
                "P2P requires a registerable L1 buffer; the local DRAM L1 exposes none"
            )
        initialize_transfer_channel_context(
            self._p2p_config.transfer_engine,
            l1_memory_desc,
            listen_url=self._p2p_config.effective_listen_url,
            advertise_url=self._p2p_config.advertise_url,
        )
        try:
            self._peer_config_type().check_timeouts(
                l1_info.read_ttl_seconds, self._p2p_config.load_timeout
            )
        except ValueError:
            delete_transfer_channel_context()
            raise

    def _start_orchestration(self, coordinator_config: CoordinatorConfig) -> None:
        """Start the transfer channel, if peers use one, and the poll thread.

        Args:
            coordinator_config: Coordinator connection used for peer discovery.

        Raises:
            ValueError: The L1 cannot be registered with the transfer channel.
        """
        if self._slab is None:
            self._start_transfer_channel()
        self._instances_url = coordinator_config.url.rstrip("/") + "/instances"
        timeout = max(1.0, coordinator_config.heartbeat_interval)
        self._http_client = httpx.Client(timeout=timeout)
        self._poll_thread = create_periodic_thread(
            name="p2p-controller-thread",
            interval=coordinator_config.heartbeat_interval,
            execute_fn=self._poll_cycle,
            level=ThreadLevel.MEDIUM,
        )
        self._poll_thread.start()

    @property
    def context(self) -> MPCacheServerContext:
        """Return the shared engine context. Exposed for testing only."""
        return self._ctx

    def report_status(self) -> dict[str, object]:
        """Return module-specific status information.

        Returns:
            Dictionary with the active lookup-job count, the P2P registration
            state, and the set of connected peer instance ids.
        """
        with self._orch_lock:
            state = self._state.value
            peers = sorted(self._adapters.keys())
        return {
            "active_p2p_lookup_jobs": self._active_job_count(),
            "p2p_enabled": self._p2p_config.enabled,
            "p2p_state": state,
            "p2p_peer_count": len(peers),
            "p2p_peers": peers,
        }

    def close(self) -> None:
        """Stop the poll thread and release peer adapters.

        The transfer channel stays open: the server deletes it after every
        module and the storage manager closed.
        """
        if self._poll_thread is not None:
            self._poll_thread.stop()
            self._poll_thread = None

        for peer_id in list(self._adapters.keys()):
            self._remove_adapter(peer_id)
        self._retry_pending_removals()

        if self._http_client is not None:
            self._http_client.close()
            self._http_client = None

    # -----------------------------------------------------------------
    # RPC Handlers
    # -----------------------------------------------------------------

    @request_handler(HandlerType.BLOCKING)
    def p2p_lookup_and_lock(
        self,
        keys: list[ObjectKey],
        group_layout_descs: dict[int, MemoryLayoutDesc],
    ) -> int:
        """Submit a lookup and lock.

        Read-locks every L1-resident key (sparse; gaps allowed), not only
        the contiguous prefix.

        Args:
            keys: the list of object keys to look up and lock.
            group_layout_descs: memory layout of the objects, per object
                group.

        Returns:
            A unique task id (int) for querying the lookup status later
        """
        # Scan at most once per lookup timeout; abandoned jobs live <= 2 timeouts.
        now = time.monotonic()
        if now - self._last_drop_time >= self._p2p_config.lookup_timeout:
            self._last_drop_time = now
            self._drop_abandoned_jobs(now)
        with self._job_lock:
            task_id = self._next_task_id
            self._next_task_id += 1

        key_groups = _group_keys_by_object_group_and_rank(keys, group_layout_descs)
        if key_groups:
            # NOTE: only objects already resident in the local DRAM L1 (the L1
            # registered with the transfer channel) are locked, from no other
            # L1 and no L2; "full" keeps every resident key, gaps allowed.
            handle = self._ctx.storage_manager.submit_prefetch_task(
                PrefetchTaskSpec(
                    key_groups=key_groups,
                    fetching_policy="full",
                    allowed_l1_memory_tags=frozenset({self._l1_tags}),
                    allowed_l2_memory_tags=frozenset(),
                ),
                external_request_id=f"p2p-{task_id}",
            )
        else:
            # Nothing to look up: an already-complete empty handle.
            handle = PrefetchHandle(
                prefetch_request_id=-1,
                external_request_id=f"p2p-{task_id}",
                total_requested_keys=0,
                submit_time=time.monotonic(),
            )

        with self._job_lock:
            self._jobs[task_id] = _P2PLookupJob(
                handle=handle,
                keys=keys,
                key_groups=key_groups,
                submitted_at=time.monotonic(),
            )

        logger.debug(
            "P2P lookup submitted: task_id=%d, %d keys, %d requested",
            task_id,
            len(keys),
            handle.total_requested_keys,
        )
        return task_id

    @request_handler(HandlerType.BLOCKING)
    def p2p_query_lookup_results(
        self,
        task_id: int,
    ) -> list[TransferChannelAddress] | None:
        """Query the results of the lookup request specified by the task ID.

        Returning a list of TransferChannelAddress objects indicates when the
        lookup is completed. None indicates the lookup has not completed yet.

        The returned list will always have the same length as the number of
        keys submitted in the corresponding p2p_lookup_and_lock call. For
        objects that is not found, the corresponding TransferChannelAddress
        will have an invalid offset (negative value).

        Args:
            task_id: The unique task ID returned by p2p_lookup_and_lock.

        Returns:
            A list of TransferChannelAddress objects if the lookup is complete,
            or None if the lookup is still in progress or the result has been
            queried. (Exactly once request)
        """
        with self._job_lock:
            job = self._jobs.get(task_id)
        if job is None:
            logger.warning(
                "P2P lookup job %d not found (already consumed or invalid)",
                task_id,
            )
            return None

        result = self._ctx.storage_manager.query_prefetch_status(job.handle)
        if result is None:
            # Still in progress (only possible once L2 prefetch is enabled).
            return None

        addresses = self._build_addresses(job, result.hit_cells)

        with self._job_lock:
            self._jobs.pop(task_id, None)
        return addresses

    @request_handler(HandlerType.BLOCKING)
    def p2p_unlock_objects(
        self,
        keys: list[ObjectKey],
    ) -> None:
        """Unlock the specified object keys.

        Args:
            keys: the list of object keys to unlock.
        """
        if not keys:
            return
        self._ctx.storage_manager.finish_read(
            keys, l1_owners=dict.fromkeys(keys, self._p2p_l1_id)
        )

    @request_handler(HandlerType.BLOCKING)
    def p2p_reserve_write(
        self,
        keys: list[ObjectKey],
        layout_desc: MemoryLayoutDesc,
    ) -> list[TransferChannelAddress]:
        """Reserve a write buffer per key in the L1 that peers transfer into.

        Args:
            keys: Keys the requester wants to write.
            layout_desc: Memory layout of each object.

        Returns:
            Exactly one address per key, in request order. A valid address
            is a buffer of ``layout_desc``'s size reserved for that key. An
            invalid address means nothing was reserved for it: the L1 is out
            of memory, the key is already resident here, or another peer
            write of the key is in progress.
        """
        objects, _ = self._ctx.storage_manager.reserve_write(
            keys,
            layout_desc,
            allowed_l1_memory_tags=frozenset({_P2P_L1_TAGS}),
            writer_tag=_P2P_WRITER_TAG,
        )
        addresses: list[TransferChannelAddress] = []
        for key in keys:
            obj = objects.get(key)
            if obj is None:
                addresses.append(_INVALID_ADDRESS)
                continue
            addresses.append(
                TransferChannelAddress(offset=obj.shm_offset, size=obj.shm_byte_length)
            )
        return addresses

    @request_handler(HandlerType.BLOCKING)
    def p2p_finish_write(
        self,
        keys: list[ObjectKey],
        succeeded: list[bool],
    ) -> list[bool]:
        """Commit or discard reservations made by ``p2p_reserve_write``.

        Args:
            keys: Keys that got a valid address from ``p2p_reserve_write``.
            succeeded: Parallel to ``keys``: whether the requester's write of
                that key completed. ``True`` commits the reservation, so the
                object becomes readable here. ``False`` discards it and frees
                its memory. The object never becomes readable.

        Returns:
            The ``succeeded`` flags, one per key in request order. A key
            whose reservation was already gone (expired with the L1 write
            TTL, or deleted) is not detected: it is still reported ``True``
            although it is not resident here.

        Raises:
            ValueError: If ``keys`` and ``succeeded`` differ in length.
        """
        written: list[ObjectKey] = []
        failed: list[ObjectKey] = []
        for key, ok in zip(keys, succeeded, strict=True):
            (written if ok else failed).append(key)

        # Every reservation of this controller is in the P2P L1.
        storage_manager = self._ctx.storage_manager
        storage_manager.finish_write(
            written,
            l1_owners=dict.fromkeys(written, self._p2p_l1_id),
            writer_tag=_P2P_WRITER_TAG,
        )
        storage_manager.abort_write(
            failed,
            l1_owners=dict.fromkeys(failed, self._p2p_l1_id),
            writer_tag=_P2P_WRITER_TAG,
        )
        return list(succeeded)

    # -----------------------------------------------------------------
    # Internal helpers
    # -----------------------------------------------------------------

    @cached_property
    def _p2p_l1(self) -> tuple[L1ManagerId, L1MemoryInfo]:
        """The L1 peers read and write: the local DRAM L1, or the Device-DAX
        L1 in load mode cxl. Read once: its id and tags are fixed, and a grown
        Device-DAX L1 warns on each read.

        Raises:
            ValueError: There is not exactly one such L1.
        """
        return _find_p2p_l1(self._ctx.storage_manager, self._l1_tags)

    @property
    def _p2p_l1_id(self) -> L1ManagerId:
        """The owner id of the L1 peers read and write."""
        return self._p2p_l1[0]

    def _in_slab(self, obj: MemoryObj) -> bool:
        """Return whether obj is in the lent slab, not a range added later."""
        slab = cast(DevDaxSlab, self._slab)
        return 0 <= obj.data_ptr - self._slab_ptr < slab.size

    def _drop_abandoned_jobs(self, now: float) -> None:
        """Drop finished jobs older than the lookup timeout, draining results.

        Args:
            now: ``time.monotonic()`` at the call; jobs submitted more than
                one lookup timeout before it are abandoned.

        Note:
            Read locks are left to the L1 read TTL; unlocking after expiry
            could release a later reader's lock.
        """
        cutoff = now - self._p2p_config.lookup_timeout
        with self._job_lock:
            stale = [
                task_id
                for task_id, job in self._jobs.items()
                if job.submitted_at < cutoff
            ]
            jobs = [(task_id, self._jobs.pop(task_id)) for task_id in stale]
        unfinished: list[tuple[int, _P2PLookupJob]] = []
        for task_id, job in jobs:
            if self._ctx.storage_manager.query_prefetch_status(job.handle) is None:
                unfinished.append((task_id, job))
        if jobs:
            logger.debug(
                "Dropped %d abandoned P2P lookup jobs (%d still running)",
                len(jobs) - len(unfinished),
                len(unfinished),
            )
        if unfinished:
            with self._job_lock:
                self._jobs.update(unfinished)

    def _build_addresses(
        self,
        job: _P2PLookupJob,
        found_rows: list[Bitmap],
    ) -> list[TransferChannelAddress]:
        """Build the per-key transfer addresses for a completed lookup.

        ``found_rows`` is parallel to ``job.key_groups``; the keys at its set
        bits are the locked L1 hits, whose addresses are read via
        ``unsafe_read``. Every other key gets an invalid address. Addresses
        are returned in ``job.keys`` (request) order.
        """
        addresses = [_INVALID_ADDRESS] * len(job.keys)
        if not job.key_groups:
            return addresses
        found_keys = [
            key
            for row, found in zip(job.key_groups, found_rows, strict=True)
            for key in found.gather(row.keys)
        ]
        if not found_keys:
            return addresses

        good_keys, good_objs = self._ctx.storage_manager.unsafe_read(
            found_keys,
            l1_owners=dict.fromkeys(found_keys, self._p2p_l1_id),
        )
        obj_by_key = dict(zip(good_keys, good_objs, strict=True))

        positions: dict[ObjectKey, list[int]] = {}
        for i, key in enumerate(job.keys):
            positions.setdefault(key, []).append(i)
        unmapped: list[ObjectKey] = []
        for key in found_keys:
            obj = obj_by_key.get(key)
            if obj is None:
                # Locked but unreadable (e.g. evicted under a race); leave it
                # marked invalid so the peer skips it.
                continue
            if self._slab is not None and not self._in_slab(obj):
                unmapped.append(key)
                continue
            address = TransferChannelAddress(
                offset=obj.shm_offset,
                size=obj.shm_byte_length,
            )
            for i in positions.get(key, ()):
                addresses[i] = address
        # The peer skips a miss, so it would never unlock these.
        self.p2p_unlock_objects(unmapped)
        return addresses

    # -----------------------------------------------------------------
    # Orchestration (poll thread)
    # -----------------------------------------------------------------

    def _poll_cycle(self) -> ThreadRunSummary:
        """Run one discovery cycle: poll the coordinator and reconcile adapters.

        Returns:
            A summary of the cycle's resulting state and adapter changes.
        """
        try:
            instances = self._fetch_instances()
        except httpx.TimeoutException:
            return self._apply_state(_P2PState.DISCONNECTED, {})
        except (httpx.HTTPError, ValueError) as e:
            logger.warning("P2P instance discovery failed: %s", e)
            return self._apply_state(_P2PState.UNREGISTERED, {})
        except Exception:
            logger.exception("Unexpected error during P2P instance discovery")
            return self._apply_state(_P2PState.UNREGISTERED, {})

        if not self._is_self_registered(instances):
            return self._apply_state(_P2PState.UNREGISTERED, {})

        # Before this server is left out: a dead entry may hold its own slab.
        holders = _slab_holders(instances)
        upstream = {
            inst.instance_id: inst
            for inst in instances
            if inst.instance_id != self._instance_id
            and self._connects(inst)
            and (
                inst.slab is None
                or holders[_lent(inst.p2p_advertised_url, inst.slab)]
                == inst.instance_id
            )
            and inst.ip
            and inst.mq_port
        }
        return self._apply_state(_P2PState.REGISTERED, upstream)

    def _fetch_instances(self) -> list[_PeerInstance]:
        """Fetch and parse the coordinator's active-instance list.

        Returns:
            The parsed peer instances.

        Raises:
            httpx.HTTPError: If the request fails or returns a non-2xx status.
            ValueError: If the response body is not the expected shape.
        """
        assert self._http_client is not None
        response = self._http_client.get(self._instances_url)
        response.raise_for_status()
        body = response.json()
        if not isinstance(body, dict) or not isinstance(body.get("instances"), list):
            raise ValueError("malformed /instances response")
        instances: list[_PeerInstance] = []
        for raw in body["instances"]:
            instance_id = raw.get("instance_id", "")
            if not instance_id:
                continue
            instances.append(
                _PeerInstance(
                    instance_id=instance_id,
                    ip=raw.get("ip", ""),
                    p2p_advertised_url=raw.get("p2p_advertised_url", ""),
                    mq_port=int(raw.get("mq_port", 0) or 0),
                    slab=DevDaxSlab.from_metadata(raw.get("metadata") or {}),
                    registration_time=float(raw.get("registration_time", 0) or 0),
                )
            )
        return instances

    def _is_self_registered(self, instances: list[_PeerInstance]) -> bool:
        """Return whether this instance appears in ``instances`` with our URL.

        Args:
            instances: The peer instances parsed from the coordinator.

        Returns:
            ``True`` if our instance id is present and advertises our URL.
        """
        return any(
            inst.instance_id == self._instance_id
            and inst.p2p_advertised_url == self._p2p_config.advertise_url
            for inst in instances
        )

    def _apply_state(
        self,
        state: _P2PState,
        upstream: dict[str, _PeerInstance],
    ) -> ThreadRunSummary:
        """Record the new state and reconcile adapters against ``upstream``.

        Args:
            state: The registration state derived from this cycle.
            upstream: Peer instances to maintain adapters for (empty unless
                registered).

        Returns:
            A summary describing the state and adapter changes this cycle.
        """
        with self._orch_lock:
            self._state = state
        added, removed = self._reconcile(upstream)
        return ThreadRunSummary(
            success=True,
            message=(
                f"state={state.value} peers={len(upstream)} "
                f"added={added} removed={removed}"
            ),
        )

    def _reconcile(self, upstream: dict[str, _PeerInstance]) -> tuple[int, int]:
        """Bring the local peer adapters in line with ``upstream``.

        Args:
            upstream: The peers that should each have a live adapter.

        Returns:
            A ``(added, removed)`` count of adapter changes this cycle.
        """
        added = 0
        removed = 0
        self._retry_pending_removals()
        # A slab taken over by another peer may be overwritten: no grace.
        holders = _slab_holders(list(upstream.values()))
        for peer_id, adapter in list(self._adapters.items()):
            if adapter.slab is None:
                continue
            lent = _lent(adapter.p2p_advertised_url, adapter.slab)
            if holders.get(lent, peer_id) != peer_id:
                self._remove_adapter(peer_id)
                removed += 1
        for peer_id, inst in upstream.items():
            current = self._adapters.get(peer_id)
            if current is None:
                if self._add_adapter(inst):
                    added += 1
            elif self._peer_changed(current, inst):
                self._remove_adapter(peer_id)
                removed += 1
                if self._add_adapter(inst):
                    added += 1
            else:
                current.consecutive_misses = 0

        for peer_id in list(self._adapters.keys()):
            if peer_id in upstream:
                continue
            adapter = self._adapters[peer_id]
            adapter.consecutive_misses += 1
            if adapter.consecutive_misses > _MAX_MISSES:
                self._remove_adapter(peer_id)
                removed += 1
        return added, removed

    @staticmethod
    def _peer_changed(adapter: _PeerAdapter, inst: _PeerInstance) -> bool:
        """Return whether a peer's advertised connection info changed.

        Args:
            adapter: The currently tracked adapter for the peer.
            inst: The peer's freshly discovered info.

        Returns:
            ``True`` if any connection field differs.
        """
        return (
            adapter.p2p_advertised_url != inst.p2p_advertised_url
            or adapter.ip != inst.ip
            or adapter.mq_port != inst.mq_port
            or adapter.slab != inst.slab
        )

    def _connects(self, inst: _PeerInstance) -> bool:
        """Return whether this server reads from inst in its load mode."""
        if self._slab is None:
            return bool(inst.p2p_advertised_url)
        return inst.slab is not None and inst.slab.pool_id == self._slab.pool_id

    def _add_adapter(self, inst: _PeerInstance) -> bool:
        """Create and register a peer L2 adapter for ``inst``.

        Args:
            inst: The peer to connect to.

        Returns:
            True if the adapter was created and tracked; False while an
            earlier adapter of the same transfer url or slab waits to be
            removed.
        """
        lent = _lent(inst.p2p_advertised_url, inst.slab)
        if any(other == lent for _, other in self._pending_removals.values()):
            logger.debug(
                "Not adding peer %s: an adapter for %s is still being removed",
                inst.instance_id,
                lent,
            )
            return False
        config = self._peer_config(inst)
        try:
            adapter_id = self._ctx.storage_manager.add_l2_adapter(config)
        except Exception:
            logger.exception("Failed to add P2P adapter for peer %s", inst.instance_id)
            return False
        with self._orch_lock:
            self._adapters[inst.instance_id] = _PeerAdapter(
                adapter_id=adapter_id,
                ip=inst.ip,
                p2p_advertised_url=inst.p2p_advertised_url,
                mq_port=inst.mq_port,
                slab=inst.slab,
            )
        logger.debug(
            "Added P2P adapter %d for peer %s (%s)",
            adapter_id,
            inst.instance_id,
            lent,
        )
        return True

    def _peer_config(self, inst: _PeerInstance) -> L2AdapterConfigBase:
        """Return the L2 adapter config that connects inst."""
        if inst.slab is not None and self._slab is not None:
            own_l1 = cast(L1ManagerConfig, self._ctx.devdax_l1_config)
            return CxlPeerL2AdapterConfig(
                f"grpc://{inst.ip}:{inst.mq_port}",
                cast(str, own_l1.memory_config.devdax_path),
                inst.slab,
                self._p2p_config.lookup_timeout,
            )
        return self._peer_config_type()(
            peer_mq_server_url=f"grpc://{inst.ip}:{inst.mq_port}",
            peer_transfer_channel_server_url=inst.p2p_advertised_url,
            lookup_timeout_s=self._p2p_config.lookup_timeout,
            load_timeout_s=self._p2p_config.load_timeout,
            write_enabled=self._p2p_config.enable_write,
            store_timeout_s=self._p2p_config.store_timeout,
            write_l1_usage_threshold=self._p2p_config.write_l1_usage_threshold,
            # Every node uses the same L1 read TTL, so the local one is the peer's.
            read_ttl_s=self._p2p_l1[1].read_ttl_seconds,
        )

    def _peer_config_type(self) -> "type[P2PL2AdapterConfig]":
        """The adapter config class of the configured load mode."""
        return cast(
            "type[P2PL2AdapterConfig]",
            get_l2_adapter_config_class(
                "p2p_gdr" if self._p2p_config.is_borrowing else "p2p"
            ),
        )

    def _remove_adapter(self, peer_id: str) -> None:
        """Drain and remove the peer L2 adapter for ``peer_id``.

        A removal the storage manager refuses is retried every cycle.

        Args:
            peer_id: Instance id of the peer whose adapter to remove.
        """
        with self._orch_lock:
            adapter = self._adapters.pop(peer_id, None)
        if adapter is None:
            return
        try:
            self._ctx.storage_manager.delete_l2_adapter(adapter.adapter_id)
        except Exception:
            logger.exception("Failed to remove P2P adapter for peer %s", peer_id)
            self._pending_removals[adapter.adapter_id] = (
                peer_id,
                _lent(adapter.p2p_advertised_url, adapter.slab),
            )
            return
        logger.debug("Removed P2P adapter for peer %s", peer_id)

    def _retry_pending_removals(self) -> None:
        """Retry every removal a previous cycle could not complete."""
        for adapter_id, (peer_id, _) in list(self._pending_removals.items()):
            try:
                self._ctx.storage_manager.delete_l2_adapter(adapter_id)
            except Exception as exc:
                logger.debug(
                    "P2P adapter for peer %s still cannot be removed: %s", peer_id, exc
                )
                continue
            del self._pending_removals[adapter_id]
            logger.debug("Removed P2P adapter for peer %s", peer_id)

    def _active_job_count(self) -> int:
        """Return the number of active P2P lookup jobs (thread-safe)."""
        with self._job_lock:
            return len(self._jobs)

    def _setup_metrics(self) -> None:
        """Register OTel observable gauges for P2P controller metrics."""
        _gauge = partial(register_gauge, "lmcache.mp_server")
        _gauge(
            "lmcache_mp.active_p2p_lookup_jobs",
            "Number of active P2P lookup jobs",
            self._active_job_count,
        )
