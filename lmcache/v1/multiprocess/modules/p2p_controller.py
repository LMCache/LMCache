# SPDX-License-Identifier: Apache-2.0
"""P2PController: peer discovery, adapter lifecycle, lookup and write serving."""

# Standard
from dataclasses import dataclass, field
from enum import Enum
from functools import partial
from typing import TYPE_CHECKING
import threading
import time
import uuid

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
    MemoryTags,
    ObjectKey,
    PrefetchHandle,
    PrefetchTaskSpec,
)
from lmcache.v1.distributed.config import (
    StorageManagerConfig,
    l1_exposes_single_memory_region,
)
from lmcache.v1.distributed.error import L1Error
from lmcache.v1.distributed.internal_api import L1ManagerInterface
from lmcache.v1.distributed.l2_adapters.config import L2AdapterConfigBase
from lmcache.v1.distributed.l2_adapters.cxl_peer_l2_adapter import (
    DEVDAX_SLAB_METADATA_KEY,
    CxlPeerL2AdapterConfig,
    DevDaxSlab,
    check_cxl_peer_storage_config,
)
from lmcache.v1.distributed.l2_adapters.p2p_l2_adapter import P2PL2AdapterConfig
from lmcache.v1.distributed.transfer_channel import (
    delete_transfer_channel_context,
    initialize_transfer_channel_context,
)
from lmcache.v1.mp_observability.event import Event, EventType
from lmcache.v1.mp_observability.event_bus import get_event_bus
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
    from lmcache.v1.distributed.storage_manager import StorageManager

logger = init_logger(__name__)

# Sentinel address for keys that were not found (or fell past the L1 prefix).
_INVALID_ADDRESS = TransferChannelAddress(offset=-1, size=0)

# Consecutive missed polls a peer may be absent before its adapter is removed.
_MAX_MISSES = 3

# L1 writer tag of objects a peer writes into this instance.
_P2P_WRITE_TAG = "p2p"

# One per server process, so a restarted CXL owner registers a different slab.
_SESSION_ID = uuid.uuid4().hex

READ_TTL_METADATA_KEY = "lmcache.l1.read_ttl_seconds"
"""Registration metadata key of a CXL server's L1 read TTL. A borrower's
lease assumes the owner's TTL is its own, so peers must register the same."""


def check_p2p_storage_config(
    p2p_config: P2PConfig, storage_config: StorageManagerConfig
) -> None:
    """Check that the L1 configuration can be lent in the P2P load mode.

    Args:
        p2p_config: The server's P2P configuration.
        storage_config: The storage manager configuration, before any shadow
            L1 the load mode adds.

    Raises:
        ValueError: With the options to change, if it cannot.
    """
    if p2p_config.load_mode == "cxl":
        check_cxl_peer_storage_config(storage_config)
    elif not l1_exposes_single_memory_region(storage_config):
        raise ValueError(
            "P2P requires a single L1 memory region the transfer channel "
            "can register; it is incompatible with GDS L1 (--gds-l1-path) "
            "and Device-DAX L1 (--l1-devdax-path)."
        )


def p2p_registration_metadata(
    p2p_config: P2PConfig, storage_manager: "StorageManager"
) -> dict[str, str]:
    """Return what a P2P server registers with the coordinator for peers.

    Args:
        p2p_config: The server's P2P configuration.
        storage_manager: The server's storage manager.

    Returns:
        Discovery metadata; empty for the copying mode.
    """
    if p2p_config.load_mode == "cxl":
        l1_manager = _served_l1(p2p_config, storage_manager)
        return {
            DEVDAX_SLAB_METADATA_KEY: _own_slab(p2p_config, storage_manager).to_json(),
            READ_TTL_METADATA_KEY: str(l1_manager.config.read_ttl_seconds),
        }
    return {}


def _served_l1(
    p2p_config: P2PConfig, storage_manager: "StorageManager"
) -> L1ManagerInterface:
    """The one local L1 peers read in the load mode."""
    return storage_manager.get_l1_manager_by_tags(
        MemoryTags(segment=p2p_config.l1_segment, residency=MemoryResidency.LOCAL)
    )


def _own_slab(p2p_config: P2PConfig, storage_manager: "StorageManager") -> DevDaxSlab:
    """This server's slab of the CXL pool (load mode cxl).

    Args:
        p2p_config: The server's P2P configuration.
        storage_manager: The server's storage manager.

    Raises:
        ValueError: If the server has no Device-DAX L1.
    """
    l1_manager = _served_l1(p2p_config, storage_manager)
    return DevDaxSlab.of_l1(l1_manager, p2p_config.cxl_pool_id, _SESSION_ID)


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
    metadata: dict[str, str] = field(default_factory=dict)


@dataclass
class _PeerAdapter:
    """Bookkeeping for a P2P L2 adapter created for a single peer."""

    adapter_id: int
    ip: str
    p2p_advertised_url: str
    mq_port: int
    metadata: dict[str, str] = field(default_factory=dict)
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


class P2PController(DiscoverableModule):
    """Serves peers' lookup and write requests and keeps one L2 adapter per peer.

    P2P is enabled when ``p2p_config`` carries an advertise URL; otherwise the
    controller only answers the peer RPCs.

    Args:
        ctx: Shared engine context providing the storage manager and friends.
        p2p_config: Peer-to-peer configuration; inert when its advertise URL is
            empty.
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
        # The L1 peers read (and write): the one local L1 of the load mode.
        self._l1_tags = MemoryTags(
            segment=p2p_config.l1_segment, residency=MemoryResidency.LOCAL
        )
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
        # Why each refused peer is not connected, so it is reported once.
        self._refused: dict[str, str] = {}

        self._instances_url = ""
        self._http_client: httpx.Client | None = None
        self._poll_thread: PeriodicThread | None = None

        if p2p_config.enabled:
            self._start_orchestration(coordinator_config)

        self._setup_metrics()

    def _start_orchestration(self, coordinator_config: CoordinatorConfig) -> None:
        """Initialize the transfer channel, if the load mode uses one, and
        start the peer-poll thread.

        Args:
            coordinator_config: Coordinator connection used for peer discovery.

        Raises:
            ValueError: In a mode with a transfer channel, if there is not
                exactly one local DRAM L1 or it exposes no registerable
                memory buffer.
        """
        if self._p2p_config.needs_transfer_endpoint:
            # Peers read the L1 registered with the transfer channel: the one
            # local DRAM L1.
            try:
                l1_manager = self._ctx.storage_manager.get_l1_manager_by_tags(
                    self._l1_tags
                )
            except ValueError as e:
                raise ValueError(f"P2P requires exactly one local DRAM L1: {e}") from e
            l1_memory_desc = l1_manager.get_l1_memory_desc()
            if l1_memory_desc is None:
                raise ValueError(
                    f"P2P requires a registerable L1 buffer; L1 "
                    f"{l1_manager.config.tag!r} exposes none"
                )
            initialize_transfer_channel_context(
                self._p2p_config.transfer_engine,
                l1_memory_desc,
                listen_url=self._p2p_config.effective_listen_url,
                advertise_url=self._p2p_config.advertise_url,
            )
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
        """Stop the poll thread and release peer adapters and the channel."""
        if self._poll_thread is not None:
            self._poll_thread.stop()
            self._poll_thread = None

        for peer_id in list(self._adapters.keys()):
            self._remove_adapter(peer_id)

        if self._http_client is not None:
            self._http_client.close()
            self._http_client = None

        if self._p2p_config.enabled and self._p2p_config.needs_transfer_endpoint:
            delete_transfer_channel_context()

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
            # NOTE: only objects already resident in the load mode's local L1
            # are locked, from no other L1 and no L2; "full" keeps every
            # resident key, gaps allowed.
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
        self._ctx.storage_manager.finish_read_prefetched(keys)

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
        results = self._p2p_write_l1().reserve_write(
            keys,
            is_temporary=[False] * len(keys),
            layout_desc=layout_desc,
            tag=_P2P_WRITE_TAG,
        )
        addresses: list[TransferChannelAddress] = []
        oom_keys: list[ObjectKey] = []
        for key in keys:
            err, obj = results[key]
            if obj is None:
                addresses.append(_INVALID_ADDRESS)
                if err == L1Error.OUT_OF_MEMORY:
                    oom_keys.append(key)
                continue
            addresses.append(
                TransferChannelAddress(offset=obj.shm_offset, size=obj.shm_byte_length)
            )
        if oom_keys:
            get_event_bus().publish(
                Event(
                    event_type=EventType.L1_ALLOCATION_FAILED,
                    metadata={"during": "p2p_store", "keys": oom_keys},
                )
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
                its memory; the object never becomes readable.

        Returns:
            Exactly one flag per key, in request order: ``True`` iff the key
            was committed, so it is resident here when this call returns. It
            is ``False`` for every key passed with ``succeeded=False``, and
            for a key passed with ``succeeded=True`` that has no live
            reservation (never reserved, or expired with the L1 write TTL).

        Raises:
            ValueError: If ``keys`` and ``succeeded`` differ in length.
        """
        written: list[ObjectKey] = []
        failed: list[ObjectKey] = []
        for key, ok in zip(keys, succeeded, strict=True):
            (written if ok else failed).append(key)

        l1_manager = self._p2p_write_l1()
        commit_results = l1_manager.finish_write(written, tag=_P2P_WRITE_TAG)
        l1_manager.finish_write_and_delete(failed, tag=_P2P_WRITE_TAG)
        return [
            ok and commit_results[key] == L1Error.SUCCESS
            for key, ok in zip(keys, succeeded, strict=True)
        ]

    # -----------------------------------------------------------------
    # Internal helpers
    # -----------------------------------------------------------------

    def _p2p_write_l1(self) -> L1ManagerInterface:
        """Return the L1 that peers write into.

        Raises:
            ValueError: There is not exactly one local DRAM L1.
        """
        # TODO(ApostaC): go through StorageManager once it can reserve in an
        # L1 chosen by memory tags, discard a reservation without admitting
        # it, and report per-key commit results.
        return self._ctx.storage_manager.get_l1_manager_by_tags(self._l1_tags)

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

        good_keys, good_objs = self._ctx.storage_manager.unsafe_read(found_keys)
        # Peers that map the L1 (no transfer channel) see only its primary
        # range; an object in an arena added at runtime is outside it.
        mapped = (
            None
            if self._p2p_config.needs_transfer_endpoint
            else _served_l1(
                self._p2p_config, self._ctx.storage_manager
            ).get_l1_memory_desc()
        )
        unaddressable: list[ObjectKey] = []
        obj_by_key = dict(zip(good_keys, good_objs, strict=True))

        positions: dict[ObjectKey, list[int]] = {}
        for i, key in enumerate(job.keys):
            positions.setdefault(key, []).append(i)
        for key in found_keys:
            obj = obj_by_key.get(key)
            if obj is None:
                # Locked but unreadable (e.g. evicted under a race); leave it
                # marked invalid so the peer skips it.
                continue
            if mapped is None:
                address = TransferChannelAddress(
                    offset=obj.shm_offset,
                    size=obj.shm_byte_length,
                )
            else:
                offset = obj.data_ptr - mapped.ptr
                if offset < 0 or offset + obj.get_size() > mapped.size:
                    # The peer skips a miss and never unlocks it.
                    unaddressable.append(key)
                    continue
                address = TransferChannelAddress(offset=offset, size=obj.get_size())
            for i in positions.get(key, ()):
                addresses[i] = address
        if unaddressable:
            self._ctx.storage_manager.finish_read_prefetched(unaddressable)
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

        upstream = {
            inst.instance_id: inst
            for inst in instances
            if inst.instance_id != self._instance_id
            and inst.ip
            and inst.mq_port
            and self._adapter_config(inst) is not None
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
                    metadata=dict(raw.get("metadata") or {}),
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
        for peer_id, inst in upstream.items():
            current = self._adapters.get(peer_id)
            if current is None:
                if self._add_adapter(inst):
                    added += 1
            elif self._peer_changed(current, inst):
                # A refused removal keeps the old adapter; retry next poll
                # rather than connect the peer twice.
                if self._remove_adapter(peer_id):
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
            if adapter.consecutive_misses > _MAX_MISSES and self._remove_adapter(
                peer_id
            ):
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
            or adapter.metadata != inst.metadata
        )

    def _add_adapter(self, inst: _PeerInstance) -> bool:
        """Create and register a peer L2 adapter for ``inst``.

        Args:
            inst: The peer to connect to.

        Returns:
            ``True`` if the adapter was created and tracked.
        """
        config = self._adapter_config(inst)
        if config is None:
            return False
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
                metadata=inst.metadata,
            )
        logger.debug(
            "Added P2P adapter %d for peer %s (%s)",
            adapter_id,
            inst.instance_id,
            inst.p2p_advertised_url,
        )
        return True

    def _adapter_config(self, inst: _PeerInstance) -> L2AdapterConfigBase | None:
        """Return the L2 adapter config that connects inst in the load mode.

        Args:
            inst: A discovered peer.

        Returns:
            The config; None if this server cannot borrow from inst. A CXL
            peer refused for its registration is reported once, at ERROR.
        """
        mq_url = f"grpc://{inst.ip}:{inst.mq_port}"
        if self._p2p_config.load_mode == "cxl":
            l1_manager = _served_l1(self._p2p_config, self._ctx.storage_manager)
            try:
                config = CxlPeerL2AdapterConfig.for_peer(
                    l1_manager,
                    _own_slab(self._p2p_config, self._ctx.storage_manager),
                    mq_url,
                    inst.metadata,
                    self._p2p_config.lookup_timeout,
                )
            except ValueError as e:
                self._refuse(inst, str(e))
                return None
            if config is None:
                return None
            peer_ttl = inst.metadata.get(READ_TTL_METADATA_KEY)
            own_ttl = str(l1_manager.config.read_ttl_seconds)
            if peer_ttl != own_ttl:
                self._refuse(
                    inst,
                    f"it registered a read TTL of {peer_ttl} s, this server uses "
                    f"{own_ttl} s; every server of a pool needs the same "
                    "--l1-read-ttl-seconds",
                )
                return None
            return config
        if not inst.p2p_advertised_url:
            return None
        return P2PL2AdapterConfig(
            peer_mq_server_url=mq_url,
            peer_transfer_channel_server_url=inst.p2p_advertised_url,
            lookup_timeout_s=self._p2p_config.lookup_timeout,
            load_timeout_s=self._p2p_config.load_timeout,
            write_enabled=self._p2p_config.enable_write,
            store_timeout_s=self._p2p_config.store_timeout,
            write_l1_usage_threshold=self._p2p_config.write_l1_usage_threshold,
        )

    def _remove_adapter(self, peer_id: str) -> bool:
        """Drain and remove the peer L2 adapter for ``peer_id``.

        Args:
            peer_id: Instance id of the peer whose adapter to remove.

        Returns:
            Whether no adapter is left for the peer. A refused removal (a
            borrowing adapter under a live lease) keeps the adapter tracked,
            so a later poll retries it.
        """
        with self._orch_lock:
            adapter = self._adapters.pop(peer_id, None)
        if adapter is None:
            return True
        try:
            self._ctx.storage_manager.delete_l2_adapter(adapter.adapter_id)
        except Exception:
            logger.exception("Failed to remove P2P adapter for peer %s", peer_id)
            with self._orch_lock:
                self._adapters[peer_id] = adapter
            return False
        logger.debug("Removed P2P adapter for peer %s", peer_id)
        return True

    def _refuse(self, inst: _PeerInstance, reason: str) -> None:
        """Report once, at ERROR, why a peer is not connected."""
        if self._refused.get(inst.instance_id) == reason:
            return
        self._refused[inst.instance_id] = reason
        logger.error("Not borrowing from peer %s: %s", inst.instance_id, reason)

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
