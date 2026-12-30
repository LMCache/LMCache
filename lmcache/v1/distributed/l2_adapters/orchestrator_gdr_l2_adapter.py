# SPDX-License-Identifier: Apache-2.0
"""Use a memory orchestrator's region as an L2 over the NIC (prototype).

The orchestrator owns the region's keys, extents and leases; a memory node
(``lmcache.v1.memory_orchestrator.memory_node``) registers the region's bytes
with the NIC. This adapter never maps the region:

- store: ``ReserveWrite``, one transfer-channel write from the local L1 into
  the granted extents, ``FinishWrite``.
- lookup: ``ReserveRead``; a grant is a hit and its lease is kept.
- load: the shadow L1's placeholder is bound to the lease and the extent's
  offset. ``NicDmaContext`` later calls :meth:`read_many`, one read from the
  memory node into the GPU staging region.
- last reader done: ``FinishRead``.

The storage manager ties an adapter to one L1, and the shadow L1 has no
buffer to store from. So a server lists the adapter twice, with different
``client_id`` values: role ``store`` on the local DRAM L1 first (it can create
the transfer channel), then role ``borrow`` on the shadow L1.
"""

# Standard
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from dataclasses import dataclass
from typing import Any, Sequence, cast
import functools
import threading
import time

# First Party
from lmcache.lmcache_native import Bitmap
from lmcache.v1.common.logging import init_logger
from lmcache.v1.common.transfer_channel.api import TransferChannelAddress
from lmcache.v1.common.utils import get_size_bytes
from lmcache.v1.distributed.api import (
    MemoryLayoutDesc,
    MemoryResidency,
    MemorySegment,
    MemoryTags,
    ObjectKey,
)
from lmcache.v1.distributed.internal_api import L1MemoryDesc, L2StoreResult
from lmcache.v1.distributed.l2_adapters.base import L2AdapterInterface, L2TaskId
from lmcache.v1.distributed.l2_adapters.config import (
    L2AdapterConfigBase,
    register_l2_adapter_type,
)
from lmcache.v1.distributed.l2_adapters.factory import register_l2_adapter_factory

# TODO(deng451e): move the two read classes to a shared module.
from lmcache.v1.distributed.l2_adapters.gdr_peer_l2_adapter import (
    _FailedRead,
    _TransferChannelRead,
)
from lmcache.v1.distributed.transfer_channel import (
    TransferChannelContext,
    get_transfer_channel_context,
    initialize_transfer_channel_context,
)
from lmcache.v1.memory_management import (
    BorrowedMemoryObj,
    Lease,
    MemoryObj,
    PendingRead,
)
from lmcache.v1.memory_orchestrator.api import (
    ReadRequest,
    ReadStatus,
    TokenStatus,
    WireLayout,
    WriteRequest,
    WriteStatus,
)
from lmcache.v1.memory_orchestrator.client import MemoryOrchestratorClient
from lmcache.v1.platform import create_event_notifier

logger = init_logger(__name__)

ROLE_BORROW = "borrow"
ROLE_STORE = "store"

# Seconds one store's write may take before it is cancelled.
_STORE_TIMEOUT_S = 30.0
# Pause between polls of a store's write, doubling up to the maximum.
_WRITE_POLL_MIN_S = 200e-6
_WRITE_POLL_MAX_S = 5e-3


@dataclass(eq=False)
class _Lease:
    """One read lease at the orchestrator and the extent it pins."""

    offset: int
    size: int
    token: bytes
    ended: bool = False


class OrchestratorGdrL2AdapterConfig(L2AdapterConfigBase):
    """Config of the orchestrator-backed adapter.

    Args:
        orchestrator_url: ``HOST:PORT`` of the region's memory orchestrator.
        region_id: The region the orchestrator serves.
        memory_node_url: ``HOST:PORT`` of the memory node's transfer channel.
        client_id: Identity of this adapter at the orchestrator, stable
            across restarts and different for each role.
        role: ``borrow`` serves lookups and loads through the shadow L1;
            ``store`` writes stores from the local DRAM L1.
        load_timeout_s: Seconds one retrieve-time read may take.
        transfer_listen_url: ``HOST:PORT`` to bind when this adapter has to
            create the transfer channel; empty means the server already has
            one (P2P enabled).
        transfer_advertise_url: ``HOST:PORT`` that channel advertises;
            defaults to ``transfer_listen_url``.

    Raises:
        ValueError: If the role is unknown.
    """

    def __init__(
        self,
        orchestrator_url: str,
        region_id: str,
        memory_node_url: str,
        client_id: str,
        *,
        role: str = ROLE_BORROW,
        load_timeout_s: float = 10.0,
        transfer_listen_url: str = "",
        transfer_advertise_url: str = "",
    ) -> None:
        if role not in (ROLE_BORROW, ROLE_STORE):
            raise ValueError(
                f"role must be {ROLE_BORROW!r} or {ROLE_STORE!r}, got {role!r}"
            )
        self.orchestrator_url = orchestrator_url
        self.region_id = region_id
        self.memory_node_url = memory_node_url
        self.client_id = client_id
        self.role = role
        self.load_timeout_s = load_timeout_s
        self.transfer_listen_url = transfer_listen_url
        self.transfer_advertise_url = transfer_advertise_url or transfer_listen_url

    @classmethod
    def from_dict(cls, d: dict) -> "OrchestratorGdrL2AdapterConfig":
        """Build the config from its fields.

        Raises:
            ValueError: If a required field is missing or a value is invalid.
        """
        optional = (
            "role",
            "load_timeout_s",
            "transfer_listen_url",
            "transfer_advertise_url",
        )
        try:
            return cls(
                d["orchestrator_url"],
                d["region_id"],
                d["memory_node_url"],
                d["client_id"],
                **{name: d[name] for name in optional if name in d},
            )
        except (KeyError, TypeError) as e:
            raise ValueError(f"Invalid orchestrator_gdr config: {e}") from e

    @classmethod
    def help(cls) -> str:
        """Return the fields of the orchestrator-backed adapter."""
        return (
            "Orchestrator GPU-direct adapter config fields:\n"
            "- orchestrator_url (str): memory orchestrator HOST:PORT (required)\n"
            "- region_id (str): the orchestrator's region (required)\n"
            "- memory_node_url (str): memory node transfer HOST:PORT (required)\n"
            "- client_id (str): stable identity, one per role (required)\n"
            "- role (str): borrow (lookup and load) or store (default borrow)\n"
            "- load_timeout_s (float): deadline of one read (default 10)\n"
            "- transfer_listen_url (str): HOST:PORT to bind if no channel exists\n"
            "- transfer_advertise_url (str): HOST:PORT that channel advertises"
        )

    def get_wanted_l1_memory_tags(self) -> tuple[MemoryTags, ...]:
        """Return ``(DRAM, SHADOW)`` for role ``borrow``, whose tags select
        NIC DMA, and ``(DRAM, LOCAL)`` for role ``store``."""
        residency = (
            MemoryResidency.SHADOW
            if self.role == ROLE_BORROW
            else MemoryResidency.LOCAL
        )
        return (MemoryTags(MemorySegment.DRAM, residency),)


class OrchestratorGdrL2Adapter(L2AdapterInterface):
    """Store into a region and borrow from it through its orchestrator.

    Thread model: lookups, loads and ``submit_unlock`` come from the prefetch
    thread, stores from the store thread. Orchestrator RPCs block, so they
    run on worker threads: one for lookups and lease releases, two for
    stores. A lease ends on whichever thread frees its object, under the L1
    manager's lock, so ending it only queues the release.

    Args:
        config: The orchestrator, the memory node and the role.
        l1_memory_desc: The local L1 buffer, registered with the transfer
            channel when this adapter has to create one.

    Raises:
        RuntimeError: If the region needs a reset, or no transfer channel
            exists and none can be created.
        ValueError: If the region's alignment differs from the transfer
            channel's: a channel addresses the remote region in units of the
            local L1 alignment.
        OrchestratorError: If the orchestrator cannot be reached or refuses
            the registration.
    """

    def __init__(
        self,
        config: OrchestratorGdrL2AdapterConfig,
        l1_memory_desc: L1MemoryDesc | None = None,
    ) -> None:
        super().__init__(max_capacity_bytes=0)
        self._config = config
        # One source per region: its objects share a read.
        self._source = f"{config.memory_node_url}/{config.region_id}"

        # Guards every field below up to the transfer channel.
        self._lock = threading.Lock()
        self._closed = False
        self._next_task_id: L2TaskId = 0
        self._lookup_results: dict[L2TaskId, Bitmap] = {}
        self._load_results: dict[L2TaskId, Bitmap] = {}
        self._completed_store_tasks: dict[L2TaskId, L2StoreResult] = {}
        # Leases of lookup hits no load has bound yet, oldest first.
        self._reservations: dict[ObjectKey, deque[_Lease]] = {}
        # Leases bound to a borrowed object and not yet ended.
        self._leases: set[_Lease] = set()
        # Per key, how many bound leases still await the prefetch
        # controller's unlock call.
        self._bound_pending_unlock: dict[ObjectKey, int] = {}
        self._pending_release: list[bytes] = []
        # Reads the transport has not stopped yet.
        self._reads_in_flight = 0

        with ExitStack() as resources:
            self._client = MemoryOrchestratorClient(
                config.orchestrator_url, config.region_id, config.client_id
            )
            resources.callback(self._client.close)
            contract = self._client.describe_region()
            if contract.reset_required:
                raise RuntimeError(
                    f"Region {config.region_id!r} needs an offline reset"
                )
            self._tc_context = self._get_transfer_channel(l1_memory_desc)
            if self._tc_context.align_bytes != contract.alignment_bytes:
                raise ValueError(
                    f"Region alignment {contract.alignment_bytes} differs from the "
                    f"transfer channel's L1 alignment {self._tc_context.align_bytes}"
                )
            # This server reaches the region only through the memory node,
            # which maps all of it, so the contract's own values are echoed.
            self._client.register(
                layout_fingerprint=contract.layout_fingerprint,
                mapped_bytes=contract.capacity_bytes,
                visibility_mode=contract.visibility_mode,
            )
            self._tc_client = self._tc_context.get_transfer_channel_client(
                config.memory_node_url
            )
            resources.callback(
                self._tc_context.remove_transfer_channel_client,
                config.memory_node_url,
            )
            self._store_efd = create_event_notifier()
            resources.callback(self._store_efd.close)
            self._lookup_efd = create_event_notifier()
            resources.callback(self._lookup_efd.close)
            self._load_efd = create_event_notifier()
            resources.callback(self._load_efd.close)
            self._meta_pool = ThreadPoolExecutor(1, thread_name_prefix="orch-l2-meta")
            self._store_pool = ThreadPoolExecutor(2, thread_name_prefix="orch-l2-store")
            self._resources = resources.pop_all()

    def get_store_event_fd(self) -> int:
        return self._store_efd.fileno()

    def get_lookup_and_lock_event_fd(self) -> int:
        return self._lookup_efd.fileno()

    def get_load_event_fd(self) -> int:
        return self._load_efd.fileno()

    def submit_store_task(
        self, keys: list[ObjectKey], objects: list[MemoryObj]
    ) -> L2TaskId:
        """Start writing the objects into the region; never waits.

        Args:
            keys: Keys to store.
            objects: The local L1 objects to store, parallel to ``keys``.

        Returns:
            The store task id. In role ``borrow`` it completes at once as a
            0-byte success; on a closed adapter as a failure.
        """
        with self._lock:
            task_id = self._take_task_id_locked()
            run = not self._closed and self._config.role == ROLE_STORE
            if not run:
                self._completed_store_tasks[task_id] = L2StoreResult(
                    not self._closed, 0
                )
        if run:
            self._store_pool.submit(self._run_store, task_id, keys, objects)
        else:
            self._store_efd.notify()
        return task_id

    def pop_completed_store_tasks(self) -> dict[L2TaskId, L2StoreResult]:
        with self._lock:
            completed, self._completed_store_tasks = self._completed_store_tasks, {}
        return completed

    def submit_lookup_and_lock_task(
        self, keys: list[ObjectKey], group_layout_descs: dict[int, MemoryLayoutDesc]
    ) -> L2TaskId:
        """Ask the orchestrator to lease the keys; never waits.

        Args:
            keys: Object keys to look up, without duplicates.
            group_layout_descs: Unused; a layout mismatch is caught at load
                by the size check.

        Returns:
            The lookup task id. In role ``store`` and on a closed adapter
            every key is a miss at once.

        Raises:
            ValueError: If keys contain duplicates.
        """
        if len(set(keys)) != len(keys):
            raise ValueError("Lookup keys of a borrowing adapter must be unique")
        with self._lock:
            task_id = self._take_task_id_locked()
            run = not self._closed and self._config.role == ROLE_BORROW
            if not run:
                self._lookup_results[task_id] = Bitmap(len(keys))
        if run:
            self._meta_pool.submit(self._run_lookup, task_id, keys)
        else:
            self._lookup_efd.notify()
        return task_id

    def query_lookup_and_lock_result(self, task_id: L2TaskId) -> Bitmap | None:
        with self._lock:
            return self._lookup_results.pop(task_id, None)

    def submit_unlock(self, keys: list[ObjectKey]) -> None:
        """Release one unbound lease per key.

        The unlock that follows a load releases nothing for a key the load
        bound: its lease ends with the borrowed object.

        Args:
            keys: Keys whose lease to release; a key with none is skipped.
        """
        tokens = []
        with self._lock:
            for key in keys:
                pending = self._bound_pending_unlock.pop(key, 0)
                if pending > 1:
                    self._bound_pending_unlock[key] = pending - 1
                if not pending and key in self._reservations:
                    tokens.append(self._pop_reservation_locked(key).token)
        self._release(tokens)

    def submit_load_task(
        self, keys: list[ObjectKey], objects: list[MemoryObj]
    ) -> L2TaskId:
        """Bind each placeholder to one lease of its key.

        Args:
            keys: Planned keys, at most once each.
            objects: The shadow L1's placeholder per key.

        Returns:
            The load task id; its result is ready at once. A key with no
            lease or a size mismatch is a miss and its placeholder stays
            unbound.
        """
        bitmap = Bitmap(len(keys))
        with self._lock:
            for i, (key, obj) in enumerate(zip(keys, objects, strict=True)):
                held = self._reservations.get(key)
                if not held or obj.get_size() != held[0].size:
                    continue
                lease = self._pop_reservation_locked(key)
                handle: Lease = (
                    functools.partial(self._lease_is_valid, lease),
                    functools.partial(self._end_lease, lease),
                )
                cast(BorrowedMemoryObj, obj).bind(
                    handle,
                    read_many=self.read_many,
                    address=lease.offset,
                    source=self._source,
                )
                self._bound_pending_unlock[key] = (
                    self._bound_pending_unlock.get(key, 0) + 1
                )
                self._leases.add(lease)
                bitmap.set(i)
            task_id = self._take_task_id_locked()
            self._load_results[task_id] = bitmap
        self._load_efd.notify()
        return task_id

    def query_load_result(self, task_id: L2TaskId) -> Bitmap | None:
        with self._lock:
            return self._load_results.pop(task_id, None)

    def read_many(
        self,
        region_id: int,
        targets: Sequence[tuple[BorrowedMemoryObj, int]],
    ) -> PendingRead:
        """Read borrowed objects of the region into a registered local region
        with one transfer-channel submit; see
        :meth:`BorrowedMemoryObj.read_many`.

        Args:
            region_id: Local region registered with the transfer channel.
            targets: ``(object, offset)`` pairs of objects this adapter bound.

        Returns:
            The read, cancelled past ``load_timeout_s``; a failed read
            without a submit if any object's lease has ended.
        """
        # Counted before the lease check, so close() cannot drop the client
        # between that check and the submit.
        with self._lock:
            self._reads_in_flight += 1
        task_id: int | None = None
        try:
            if all(obj.is_valid() for obj, _ in targets):
                task_id = self._tc_client.submit_read(
                    [
                        TransferChannelAddress(offset=offset, size=obj.get_size())
                        for obj, offset in targets
                    ],
                    [
                        TransferChannelAddress(
                            offset=obj.meta.address, size=obj.get_size()
                        )
                        for obj, _ in targets
                    ],
                    local_region=region_id,
                )
        finally:
            if task_id is None:
                self._read_finished()
        if task_id is None:
            return _FailedRead()
        return _TransferChannelRead(
            self._tc_client,
            task_id,
            time.monotonic() + self._config.load_timeout_s,
            self._read_finished,
        )

    def get_memory_tags(self) -> MemoryTags:
        """Return ``(DRAM, REMOTE)``: memory another node serves."""
        return MemoryTags(MemorySegment.DRAM, MemoryResidency.REMOTE)

    def close(self) -> None:
        """Release what is held and close the orchestrator client.

        Idempotent after success. Leases still held at the orchestrator are
        released by its ``CloseClient``.

        Raises:
            RuntimeError: If an object is still borrowed or a read is in
                flight; the caller retries once they ended.
        """
        with self._lock:
            if self._closed:
                return
            if self._leases or self._reads_in_flight:
                raise RuntimeError(
                    "Cannot close OrchestratorGdrL2Adapter with live borrowed "
                    "objects or reads in flight"
                )
            self._closed = True
            self._reservations.clear()
        # In-flight lookups and stores finish first.
        self._meta_pool.shutdown(wait=True)
        self._store_pool.shutdown(wait=True)
        self._resources.close()

    def report_status(self) -> dict[str, Any]:
        """Return the endpoints, the role and the outstanding borrow count."""
        with self._lock:
            borrows = len(self._leases)
        return {
            "type": "OrchestratorGdrL2Adapter",
            "orchestrator_url": self._config.orchestrator_url,
            "region_id": self._config.region_id,
            "memory_node_url": self._config.memory_node_url,
            "role": self._config.role,
            "local_borrows": borrows,
        }

    def _get_transfer_channel(
        self, l1_memory_desc: L1MemoryDesc | None
    ) -> TransferChannelContext:
        """Return the server's transfer channel, creating it when P2P did not.

        Raises:
            RuntimeError: If there is none and the config or the L1 does not
                allow creating one.
        """
        try:
            return get_transfer_channel_context()
        except RuntimeError:
            pass
        if not self._config.transfer_listen_url or l1_memory_desc is None:
            raise RuntimeError(
                "orchestrator_gdr needs a transfer channel: enable P2P, or list "
                "a role=store adapter with transfer_listen_url before this one"
            )
        # The MP server deletes the context at shutdown.
        return initialize_transfer_channel_context(
            "nixl",
            l1_memory_desc,
            listen_url=self._config.transfer_listen_url,
            advertise_url=self._config.transfer_advertise_url,
        )

    def _take_task_id_locked(self) -> L2TaskId:
        task_id = self._next_task_id
        self._next_task_id += 1
        return task_id

    def _run_lookup(self, task_id: L2TaskId, keys: list[ObjectKey]) -> None:
        """Lease the keys and keep one lease per hit; worker thread."""
        result = Bitmap(len(keys))
        surplus: list[bytes] = []
        try:
            grants = self._client.reserve_read([ReadRequest(key, 1) for key in keys])
            with self._lock:
                for i, (key, grant) in enumerate(zip(keys, grants, strict=True)):
                    if grant.status is not ReadStatus.READ_GRANTED:
                        continue
                    if self._closed:
                        surplus.extend(grant.leases)
                        continue
                    self._reservations.setdefault(key, deque()).append(
                        _Lease(
                            cast(Any, grant.handle).offset,
                            grant.payload_bytes,
                            grant.leases[0],
                        )
                    )
                    result.set(i)
        except Exception:
            logger.exception("Orchestrator lookup failed; treating as a miss")
        with self._lock:
            self._lookup_results[task_id] = result
        self._lookup_efd.notify()
        self._finish_read(surplus)

    def _pop_reservation_locked(self, key: ObjectKey) -> _Lease:
        """Drop and return the oldest unbound lease of ``key``."""
        held = self._reservations[key]
        lease = held.popleft()
        if not held:
            del self._reservations[key]
        return lease

    def _lease_is_valid(self, lease: _Lease) -> bool:
        return not lease.ended

    def _end_lease(self, lease: _Lease) -> None:
        # Runs under the L1 manager's lock: flag and queue the release, never
        # waiting for the orchestrator. Idempotent.
        with self._lock:
            if lease.ended:
                return
            lease.ended = True
            self._leases.discard(lease)
        self._release([lease.token])

    def _release(self, tokens: list[bytes]) -> None:
        """Queue lease tokens; the worker releases all queued ones together."""
        if not tokens:
            return
        with self._lock:
            self._pending_release.extend(tokens)
        try:
            self._meta_pool.submit(self._drain_releases)
        except RuntimeError:
            # The pool shut down: CloseClient releases the leases.
            pass

    def _drain_releases(self) -> None:
        with self._lock:
            tokens, self._pending_release = self._pending_release, []
        self._finish_read(tokens)

    def _finish_read(self, tokens: list[bytes]) -> None:
        """Release leases at the orchestrator, best effort."""
        if not tokens:
            return
        try:
            self._client.finish_read(tokens)
        except Exception:
            logger.exception(
                "Could not release %d leases; they stay counted until this "
                "client registers again",
                len(tokens),
            )

    def _read_finished(self) -> None:
        with self._lock:
            self._reads_in_flight -= 1

    def _run_store(
        self, task_id: L2TaskId, keys: list[ObjectKey], objects: list[MemoryObj]
    ) -> None:
        """Reserve, write and commit one store task; worker thread."""
        try:
            result = self._store(keys, objects)
        except Exception:
            logger.exception("Orchestrator store failed")
            result = L2StoreResult(False, 0)
        with self._lock:
            self._completed_store_tasks[task_id] = result
        self._store_efd.notify()

    def _store(self, keys: list[ObjectKey], objects: list[MemoryObj]) -> L2StoreResult:
        """Write the objects the orchestrator grants an extent for.

        Returns:
            Success when every key is committed, by this call or already;
            the bytes are those this call wrote.
        """
        sizes = [get_size_bytes(obj.get_shapes(), obj.get_dtypes()) for obj in objects]
        grants = self._client.reserve_write(
            [
                WriteRequest(key, size, _wire_layout(obj))
                for key, obj, size in zip(keys, objects, sizes, strict=True)
            ]
        )
        granted = [
            i
            for i, grant in enumerate(grants)
            if grant.status is WriteStatus.WRITE_GRANTED
        ]
        all_present = all(
            grant.status in (WriteStatus.WRITE_GRANTED, WriteStatus.EXISTS_VALID)
            for grant in grants
        )
        if not granted:
            return L2StoreResult(all_present, 0)
        tokens = [cast(bytes, grants[i].token) for i in granted]
        try:
            written = self._write(
                [(objects[i].shm_offset, sizes[i]) for i in granted],
                [
                    TransferChannelAddress(
                        offset=cast(Any, grants[i].handle).offset, size=sizes[i]
                    )
                    for i in granted
                ],
            )
        except Exception:
            self._client.abort_write(tokens)
            raise
        if not written:
            self._client.abort_write(tokens)
            return L2StoreResult(False, 0)
        stored = [
            i
            for i, status in zip(
                granted, self._client.finish_write(tokens), strict=False
            )
            if status is TokenStatus.OK
        ]
        stored_sizes = [sizes[i] for i in stored]
        if stored:
            self._notify_keys_stored([keys[i] for i in stored], stored_sizes)
        return L2StoreResult(
            all_present and len(stored) == len(granted), sum(stored_sizes)
        )

    def _write(
        self,
        local_extents: list[tuple[int, int]],
        remote_addresses: list[TransferChannelAddress],
    ) -> bool:
        """Write local L1 extents into the region and wait for the transport.

        Returns:
            Whether every extent arrived. False when the write ran past the
            store timeout and was cancelled.
        """
        task_id = self._tc_client.submit_write(
            self._tc_context.get_transfer_channel_address(local_extents),
            remote_addresses,
        )
        deadline = time.monotonic() + _STORE_TIMEOUT_S
        pause = _WRITE_POLL_MIN_S
        while True:
            status = self._tc_client.query_status(task_id)
            if status.is_finished():
                return all(status.succeeded_mask)
            if time.monotonic() > deadline and self._tc_client.cancel(task_id):
                logger.warning("Orchestrator store write %d timed out", task_id)
                return False
            time.sleep(pause)
            pause = min(pause * 2, _WRITE_POLL_MAX_S)


def _wire_layout(obj: MemoryObj) -> WireLayout:
    """Return the object's layout as the orchestrator stores it."""
    return WireLayout(
        shapes=tuple(tuple(shape) for shape in obj.get_shapes()),
        dtypes=tuple(str(dtype).removeprefix("torch.") for dtype in obj.get_dtypes()),
    )


def _create_orchestrator_gdr_adapter(
    config: L2AdapterConfigBase,
    l1_memory_desc: L1MemoryDesc | None = None,
) -> L2AdapterInterface:
    return OrchestratorGdrL2Adapter(
        cast(OrchestratorGdrL2AdapterConfig, config), l1_memory_desc
    )


register_l2_adapter_type("orchestrator_gdr", OrchestratorGdrL2AdapterConfig)
register_l2_adapter_factory("orchestrator_gdr", _create_orchestrator_gdr_adapter)
