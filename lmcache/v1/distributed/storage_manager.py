# SPDX-License-Identifier: Apache-2.0
"""
Distributed multi-tier storage manager for MP mode
"""

# Standard
from collections import Counter, defaultdict
from collections.abc import Mapping
from contextlib import ExitStack, nullcontext
from dataclasses import dataclass
from typing import Optional, cast
import threading
import time

# First Party
from lmcache.lmcache_native import PeriodicEventNotifier
from lmcache.v1.common.errors import LMCacheTimeoutError
from lmcache.v1.common.frozen_interface import deprecated_interface, frozen_interface
from lmcache.v1.common.logging import init_logger
from lmcache.v1.distributed.api import (
    CapacitySnapshot,
    L1BackendType,
    L1ManagerId,
    MemoryLayoutDesc,
    MemoryResidency,
    MemorySegment,
    MemoryTags,
    ModuleMemoryCapacity,
    ObjectKey,
    PrefetchHandle,
    PrefetchLockMode,
    PrefetchResult,
    PrefetchTaskSpec,
    Tier,
)
from lmcache.v1.distributed.config import (
    EvictionConfig,
    StorageManagerConfig,
    requires_single_l1_memory_region,
    unwrap_l2_adapter_config,
)
from lmcache.v1.distributed.error import L1Error, L1ReconfigureError
from lmcache.v1.distributed.internal_api import (
    L1ManagerInterface,
    L1MemoryInfo,
    L1OperationResult,
)
from lmcache.v1.distributed.l1_manager import (
    DevDaxL1Manager,
    ShadowL1Manager,
    create_l1_managers,
)
from lmcache.v1.distributed.l1_manager.base import BaseL1Manager
from lmcache.v1.distributed.l2_adapters import create_l2_adapter
from lmcache.v1.distributed.l2_adapters.base import AdapterUsage, L2AdapterInterface
from lmcache.v1.distributed.l2_adapters.config import L2AdapterConfigBase
from lmcache.v1.distributed.l2_adapters.reconfiguration import (
    L2DeviceOwner,
    L2ReconfigurableAdapter,
    L2ReconfigureError,
)
from lmcache.v1.distributed.l2_adapters.serde_wrapper import SerdeL2AdapterWrapper
from lmcache.v1.distributed.quota_manager import QuotaManager
from lmcache.v1.distributed.serde import create_serde_processor
from lmcache.v1.distributed.storage_controllers import (
    L1EvictionController,
    L2AdapterEvictionState,
    L2EvictionController,
    PrefetchController,
    StoreController,
)
from lmcache.v1.distributed.storage_controllers.prefetch_policy import (
    create_prefetch_policy,
)
from lmcache.v1.distributed.storage_controllers.store_policy import (
    create_store_policy,
)
from lmcache.v1.distributed.storage_controllers.utils import (
    L1ManagerDescriptor,
    L2AdapterDescriptor,
    resolve_l1_affinity,
)
from lmcache.v1.distributed.storage_controllers.write_policy import (
    create_write_policy,
)
from lmcache.v1.memory_management import MemoryObj
from lmcache.v1.mp_observability.event import Event, EventType
from lmcache.v1.mp_observability.event_bus import get_event_bus
from lmcache.v1.mp_observability.otel_init import register_gauge
from lmcache.v1.mp_observability.trace.decorator import enable_tracing
from lmcache.v1.platform import HAS_EVENTFD
from lmcache.v1.server_common.memory.allocators.devdax_memory_allocator import (
    DevDaxArenaState,
    DevDaxArenaStatus,
    DevDaxRemoveMode,
)

logger = init_logger(__name__)

# Writer tag of every write that names none. Sharing one tag makes concurrent
# stores of the same key exclude each other.
_DEFAULT_WRITER_TAG = "storage_manager"

_DEVDAX_L1_TAGS = MemoryTags(segment=MemorySegment.CXL, residency=MemoryResidency.LOCAL)


@dataclass
class _PrefillPin:
    """One pending prefill read-lock pin bound to the L1 object it locked."""

    created: float
    """``time.monotonic()`` taken before admission, so the pin expires no
    later than the read lock it holds."""

    read_locks: int
    """Read locks the store took on admission and the handover releases."""

    request_id: Optional[str]
    """Store request that produced the pin, for diagnostics."""

    token: int
    """Generation token of the L1 object the read locks were taken on."""


def _validate_write_targets(
    keys: list[ObjectKey],
    targets: dict[L1ManagerId, list[ObjectKey]],
    candidates: Mapping[L1ManagerId, L1ManagerInterface],
) -> None:
    """Check a write policy answer before any L1 is touched.

    Raises:
        ValueError: A target is not one of the candidate L1 manager ids the
            policy was offered, or the targets do not contain every key
            exactly once.
    """
    unknown = [owner for owner in targets if owner not in candidates]
    if unknown:
        raise ValueError(
            "The write policy selected L1 managers that are not registered "
            f"or not allowed: {unknown}"
        )
    placed = [key for group in targets.values() for key in group]
    if Counter(placed) != Counter(keys):
        raise ValueError("The write policy must place every key exactly once")


@frozen_interface
class StorageManager:
    def __init__(self, config: StorageManagerConfig) -> None:
        """Create the configured L1 managers and their affinity-bound L2 controllers.

        Args:
            config: L1 managers, L2 adapters, eviction, policy and notifier
                settings.

        Raises:
            ValueError: An L1 configuration is invalid or maps a Device-DAX
                range another L1 owns, no L1 has the memory tags an L2 adapter
                wants, or a policy name is unknown.
        """
        with ExitStack() as cleanup:
            self._event_bus = get_event_bus()

            # L1 Managers:
            self._l1_managers: list[L1ManagerInterface] = create_l1_managers(
                config.l1_manager_configs
            )
            for manager in self._l1_managers:
                cleanup.callback(manager.close)

            self._l1_managers_by_id = {m.l1_manager_id: m for m in self._l1_managers}
            self._l1_by_tag = {m.config.tag: m for m in self._l1_managers}

            self._write_policy = create_write_policy(config.write_policy)

            # L1 Eviction:
            self._eviction_controllers = [
                L1EvictionController(m, m.config.eviction or config.eviction_config)
                for m in self._l1_managers
            ]
            for eviction_controller in self._eviction_controllers:
                eviction_controller.start()
                cleanup.callback(eviction_controller.stop)

            # Locks:
            # Serializes L1/L2 additions and L2 adapter registration/deletion.
            # Held from ownership check through add, before allocator/device locks.
            self._lifecycle_lock = threading.Lock()
            # Keeps capacity snapshots ordered by the point at which they are
            # built. Registration can publish concurrently with runtime changes.
            self._capacity_publish_lock = threading.Lock()
            # Guards _l2_adapters, _adapter_descriptors and _closing_adapters.
            self._adapters_lock = threading.Lock()

            # L2 adapters:
            self._next_adapter_id = 0
            self._l2_adapters: dict[int, L2AdapterInterface] = {}
            self._adapter_descriptors: dict[int, L2AdapterDescriptor] = {}
            # Adapters detached from the controllers whose close() failed:
            # still registered so delete_l2_adapter can retry, but no longer
            # active for reads, touches, status or capacity.
            self._closing_adapters: set[int] = set()

            # Before the adapters, so an unwind closes them first.
            PeriodicEventNotifier.create(
                interval_ms=config.periodic_notifier_interval_ms,
                use_eventfd=HAS_EVENTFD,
            )
            cleanup.callback(PeriodicEventNotifier.shutdown)

            for ac in config.l2_adapter_config.adapters:
                self._check_l2_device_ranges_unowned(ac)
                adapter_id, adapter, descriptor = self._build_l2_adapter(ac)
                cleanup.callback(adapter.close)
                self._l2_adapters[adapter_id] = adapter
                self._adapter_descriptors[adapter_id] = descriptor

            # Per-cache_salt quota registry. Shared across the L2 eviction
            # controller (reads quotas each cycle) and the HTTP quota
            # endpoints (CRUD). Present even when no adapter uses
            # IsolatedLRU so the HTTP layer has a stable ``quota_manager``
            # reference. No explicit cleanup on close — the registry is
            # just a dict protected by a lock and has no OS resources.
            self._quota_manager = QuotaManager()

            # Unified L2 eviction controller for all adapters with eviction
            # config. Aggregate-usage policies (``LRU``, ``noop``) need
            # ``max_capacity_bytes > 0`` to compute a usage fraction;
            # adapters without capacity are skipped for those. Isolated
            # policies (``IsolatedLRU``) operate on per cache_salt byte
            # counts which the base class tracks regardless of capacity,
            # so they are wired up unconditionally.
            l2_eviction_states: list[L2AdapterEvictionState] = []
            for adapter_id, ac in zip(
                self._l2_adapters, config.l2_adapter_config.adapters, strict=True
            ):
                adapter = self._l2_adapters[adapter_id]
                if self._should_enable_l2_eviction(adapter, ac.eviction_config):
                    assert ac.eviction_config is not None  # make linter happy
                    l2_eviction_states.append(
                        L2AdapterEvictionState(
                            adapter_id=adapter_id,
                            adapter=adapter,
                            eviction_config=ac.eviction_config,
                        )
                    )
            self._l2_eviction_controller = L2EvictionController(
                l2_eviction_states, quota_manager=self._quota_manager
            )
            self._l2_eviction_controller.start()
            cleanup.callback(self._l2_eviction_controller.stop)

            # Prefill write pins: (owner, key) -> one entry per read lock the
            # STORE reserved on admission. Each entry is a ``_PrefillPin``
            # bound to the token of the L1 object it locked. A LOOKUP that
            # takes its own read lock on the key hands one matching entry
            # over; expired pins and pins whose object was removed or replaced
            # are dropped without touching L1. Guarded by
            # ``_prefill_pins_lock``, which is never held while calling L1.
            self._prefill_pins_lock = threading.Lock()
            self._prefill_pins: dict[
                tuple[L1ManagerId, ObjectKey], list[_PrefillPin]
            ] = {}

            # Storage controllers:
            # Controllers receive the initial set as ordered lists; they key
            # their own copies by ``descriptor.index`` (== adapter_id) and learn
            # of later changes via add_adapter/request_remove_adapter.
            self._store_controllers: dict[L1ManagerId, StoreController] = {}
            for manager in self._l1_managers:
                descriptors = [
                    d
                    for d in self._adapter_descriptors.values()
                    if resolve_l1_affinity(d.config, self._l1_by_tag)
                    == manager.config.tag
                ]
                controller = StoreController(
                    manager,
                    [self._l2_adapters[d.index] for d in descriptors],
                    descriptors,
                    create_store_policy(config.store_policy, self._l1_managers),
                    eviction_config=manager.config.eviction or config.eviction_config,
                )
                self._store_controllers[manager.l1_manager_id] = controller
                controller.start()
                cleanup.callback(controller.stop)

            self._prefetch_controller = PrefetchController(
                l1_managers=list(self._l1_managers),
                l1_manager_descriptors=[
                    L1ManagerDescriptor(index=m.l1_manager_id, config=m.config)
                    for m in self._l1_managers
                ],
                l2_adapters=list(self._l2_adapters.values()),
                adapter_descriptors=list(self._adapter_descriptors.values()),
                policy=create_prefetch_policy(config.prefetch_policy),
                inflight_watermark=config.prefetch_inflight_watermark,
            )
            self._prefetch_controller._set_on_l1_keys_read_locked(
                self._handover_prefill_pins
            )
            self._prefetch_controller.start()
            cleanup.callback(self._prefetch_controller.stop)

            # L2 usage gauge — one observation per adapter, tagged by
            # ``l2_name``.  Parallel to the L1 ``l1_memory_usage_bytes`` gauge.
            register_gauge(
                "lmcache.l2",
                "lmcache_mp.l2_usage_bytes",
                (
                    "Bytes currently held in each L2 adapter, tagged by "
                    "``l2_name`` (one observation per adapter)."
                ),
                self._get_l2_usages,
            )
            cleanup.pop_all()

    # External APIs for serving engine integration code to call
    @enable_tracing()
    def reserve_write(
        self,
        keys: list[ObjectKey],
        layout_desc: MemoryLayoutDesc,
        is_temporary: bool = False,
        *,
        allowed_l1_memory_tags: frozenset[MemoryTags] | None = None,
        writer_tag: str = _DEFAULT_WRITER_TAG,
    ) -> tuple[dict[ObjectKey, MemoryObj], dict[ObjectKey, L1ManagerId]]:
        """
        Reserve the object for writing into the storage manager.

        Args:
            keys (list[ObjectKey]): List of object keys to reserve for writing.
            layout_desc (MemoryLayoutDesc): Description of the memory layout
                for the objects to be reserved.
            is_temporary: Store the objects as temporary: L1 deletes each one
                when its last read lock is released, and never offloads it
                to L2.
            allowed_l1_memory_tags: Reserve only in L1 managers whose memory tags are
                in this set. ``None`` allows every L1 manager. A key that no
                allowed L1 manager can hold is not reserved.
            writer_tag: Identifies the writer. A key that a writer with the
                same tag is still writing is not reserved. Writers with
                different tags can reserve one key at the same time, each with
                its own memory object. Callers that omit it share one tag.
        Returns:
            A pair of dictionaries with the same keys:

            - The first maps each reserved key to its memory object.
            - The second maps each reserved key to the L1 manager that holds
              the reservation, which is the ``l1_owners`` that
              :meth:`finish_write` and :meth:`abort_write` take for the key.

            Keys that could not be reserved (e.g., out of memory or write
            conflict) are in neither dictionary.

        Raises:
            ValueError: The write policy selected an L1 manager that is not
                registered or not allowed, or did not place every key exactly
                once.
        """
        candidates = [
            m
            for m in self._l1_managers
            if allowed_l1_memory_tags is None
            or m.get_memory_tags() in allowed_l1_memory_tags
        ]
        targets: dict[L1ManagerId, list[ObjectKey]] = {}
        if candidates:
            targets = self._write_policy.select_write_targets(keys, candidates)
            _validate_write_targets(
                keys, targets, {m.l1_manager_id: m for m in candidates}
            )
        # A key with no allowed L1 fails like any other unreservable key.
        reserve_result: dict[ObjectKey, L1OperationResult] = dict.fromkeys(
            keys, (L1Error.KEY_NOT_WRITABLE, None)
        )
        target_of: dict[ObjectKey, L1ManagerId] = {}
        for owner, group in targets.items():
            target_of.update(dict.fromkeys(group, owner))
            reserve_result.update(
                self._l1_managers_by_id[owner].reserve_write(
                    keys=group,
                    is_temporary=[is_temporary] * len(group),
                    layout_desc=layout_desc,
                    tag=writer_tag,
                )
            )

        # Report in request order, whatever grouping the policy chose.
        result = {k: m for k in keys if (m := reserve_result[k][1]) is not None}
        owners = {k: target_of[k] for k in result}
        successful_keys = list(result.keys())
        failed_keys = [k for k in keys if reserve_result[k][1] is None]
        self._event_bus.publish(
            Event(
                event_type=EventType.SM_WRITE_RESERVED,
                metadata={
                    "succeeded_keys": successful_keys,
                    "failed_keys": failed_keys,
                },
            )
        )

        oom_keys = [k for k in keys if reserve_result[k][0] == L1Error.OUT_OF_MEMORY]
        if oom_keys:
            self._event_bus.publish(
                Event(
                    event_type=EventType.L1_ALLOCATION_FAILED,
                    metadata={"during": "l1_store", "keys": oom_keys},
                )
            )

        return result, owners

    @enable_tracing(redact=("l1_owners",))
    def finish_write(
        self,
        keys: list[ObjectKey],
        l1_owners: dict[ObjectKey, L1ManagerId],
        *,
        writer_tag: str = _DEFAULT_WRITER_TAG,
    ) -> None:
        """
        Finish writing the objects into the storage manager.

        Admits the objects reserved by :meth:`reserve_write`: each becomes
        visible to readers unless the key is already resident, in which case
        the reserved copy is dropped.

        Args:
            keys (list[ObjectKey]): List of object keys that have been written.
            l1_owners: The L1 manager each key was reserved in, as returned
                by :meth:`reserve_write`.
            writer_tag: The tag the keys were reserved with. Reservations made
                with another tag are left alone.

        Raises:
            ValueError: ``l1_owners`` omits a key or names an unregistered L1
                manager.
        """
        finish_result: dict[ObjectKey, L1Error] = {}
        for owner, group in self._group_by_owner(keys, l1_owners).items():
            finish_result.update(
                self._l1_managers_by_id[owner].finish_write(group, tag=writer_tag)
            )
        successful_keys = [k for k, e in finish_result.items() if e == L1Error.SUCCESS]
        failed_keys = [k for k, e in finish_result.items() if e != L1Error.SUCCESS]
        self._event_bus.publish(
            Event(
                event_type=EventType.SM_WRITE_FINISHED,
                metadata={
                    "succeeded_keys": successful_keys,
                    "failed_keys": failed_keys,
                },
            )
        )

        # TODO: global key states update

    @enable_tracing(redact=("l1_owners",))
    def finish_write_and_reserve_read(
        self,
        keys: list[ObjectKey],
        l1_owners: dict[ObjectKey, L1ManagerId],
        *,
        writer_tag: str = _DEFAULT_WRITER_TAG,
        read_locks: int = 1,
        request_id: Optional[str] = None,
    ) -> None:
        """Admit written objects and hold read locks on every admitted key.

        Same admission contract as :meth:`finish_write`, except each key that
        L1 admits is atomically made resident and read-locked, then recorded
        as a pending pin for this server. The pin keeps the key from being
        evicted until a LOOKUP on this server takes its own read lock: the
        prefetch handover then drops one pending pin and releases one read
        lock (see :meth:`_handover_prefill_pins`). A pin whose read TTL lapses
        is dropped without releasing any L1 lock.

        Shadow L1 owners fall back to :meth:`finish_write` and are never
        pinned: their borrowed views are owned by the peer. Pins are not
        reported as prefetch-locked bytes.

        Args:
            keys: Keys written since :meth:`reserve_write`.
            l1_owners: The L1 manager each key was reserved in.
            writer_tag: The tag the keys were reserved with.
            read_locks: Read locks to reserve per admitted key.
            request_id: Request that produced the write, for diagnostics.

        Raises:
            ValueError: ``l1_owners`` omits a key or names an unregistered L1
                manager.
        """
        # Taken before L1 admission so a pin never outlives the read lock it
        # protects by more than a fraction of the admission call.
        created = time.monotonic()
        finish_result: dict[ObjectKey, L1Error] = {}
        pins_by_owner: dict[L1ManagerId, list[tuple[ObjectKey, int]]] = defaultdict(
            list
        )
        for owner, group in self._group_by_owner(keys, l1_owners).items():
            manager = self._l1_managers_by_id[owner]
            if isinstance(manager, ShadowL1Manager):
                finish_result.update(manager.finish_write(group, tag=writer_tag))
                continue
            owner_result = cast(
                BaseL1Manager, manager
            )._finish_write_and_reserve_read_with_tokens(
                group, read_locks=read_locks, tag=writer_tag
            )
            for key, (err, _obj, token) in owner_result.items():
                finish_result[key] = err
                if err == L1Error.SUCCESS:
                    assert token is not None
                    pins_by_owner[owner].append((key, token))

        # Register before publishing the event so a reader reacting to the
        # event already finds the pins and can hand them over.
        if pins_by_owner:
            now = time.monotonic()
            with self._prefill_pins_lock:
                for owner, pinned_keys in pins_by_owner.items():
                    ttl = self._l1_managers_by_id[owner].config.read_ttl_seconds
                    for key, token in pinned_keys:
                        pin_key = (owner, key)
                        pins = [
                            pin
                            for pin in self._prefill_pins.get(pin_key, ())
                            if now - pin.created < ttl
                        ]
                        pins.append(
                            _PrefillPin(
                                created=created,
                                read_locks=read_locks,
                                request_id=request_id,
                                token=token,
                            )
                        )
                        self._prefill_pins[pin_key] = pins

        successful_keys = [k for k, e in finish_result.items() if e == L1Error.SUCCESS]
        failed_keys = [k for k, e in finish_result.items() if e != L1Error.SUCCESS]
        self._event_bus.publish(
            Event(
                event_type=EventType.SM_WRITE_FINISHED,
                metadata={
                    "succeeded_keys": successful_keys,
                    "failed_keys": failed_keys,
                },
            )
        )

    def abort_write(
        self,
        keys: list[ObjectKey],
        l1_owners: dict[ObjectKey, L1ManagerId],
        *,
        writer_tag: str = _DEFAULT_WRITER_TAG,
    ) -> None:
        """Discard reserved objects whose store failed, once their copies drained.

        Schedule it on the copies' stream so every device write into the
        buffers has finished. A private L1 frees them before write-TTL expiry;
        a shared Device-DAX L1 aborts its grants, which would otherwise block
        every later writer of the keys.

        Args:
            keys: Keys reserved by :meth:`reserve_write`.
            l1_owners: The L1 manager each key was reserved in, as returned
                by :meth:`reserve_write`.
            writer_tag: The tag the keys were reserved with. Reservations made
                with another tag are left alone.

        Raises:
            ValueError: ``l1_owners`` omits a key or names an unregistered L1
                manager.
        """
        for owner, group in self._group_by_owner(keys, l1_owners).items():
            self._l1_managers_by_id[owner].finish_write_and_delete(
                group, tag=writer_tag
            )

    @enable_tracing(redact=("l1_owners",))
    def finish_read(
        self,
        keys: list[ObjectKey],
        read_locks: int = 1,
        l1_owners: dict[ObjectKey, L1ManagerId] | None = None,
    ) -> None:
        """Release the read locks on objects that have been read.

        This is the single release call of the read path: pass exactly the
        keys that ``unsafe_read`` returned.

        Args:
            keys: Object keys that have been read.
            read_locks: Read locks to release per key (the whole
                reservation when releasing a lookup's locks).
            l1_owners: The prefetch result's owner map, as key to the id
                of the L1 manager that holds it. None when a single L1
                serves every key.
        """
        finish_result = self._finish_read_objects(keys, read_locks, l1_owners)
        successful_keys = [k for k, e in finish_result.items() if e == L1Error.SUCCESS]
        failed_keys = [k for k, e in finish_result.items() if e != L1Error.SUCCESS]
        self._event_bus.publish(
            Event(
                event_type=EventType.SM_READ_FINISHED,
                metadata={
                    "succeeded_keys": successful_keys,
                    "failed_keys": failed_keys,
                },
            )
        )

    @enable_tracing()
    def submit_prefetch_task(
        self,
        spec: PrefetchTaskSpec,
        external_request_id: str = "",
    ) -> PrefetchHandle:
        """Prefetch objects into L1 asynchronously.

        Args:
            spec: The request (see :class:`PrefetchTaskSpec`).
            external_request_id: Caller id for end-to-end log tracing.

        Returns:
            PrefetchHandle to track the task.

        Note:
            A spec that allows no L2 adapter (an empty
            ``allowed_l2_memory_tags``) is served from L1 only, and its result
            is available as soon as this returns.
        """
        prefetch_request_id = self._prefetch_controller.submit_prefetch_request(spec)
        logger.debug(
            "Prefetch request submitted: %d keys in %d groups "
            "(external_request_id=%s, prefetch_request_id=%d, "
            "allowed_l1_memory_tags=%s, allowed_l2_memory_tags=%s)",
            len(spec.key_groups) * spec.group_size,
            len(spec.key_groups),
            external_request_id,
            prefetch_request_id,
            spec.allowed_l1_memory_tags,
            spec.allowed_l2_memory_tags,
        )
        return PrefetchHandle(
            prefetch_request_id=prefetch_request_id,
            external_request_id=external_request_id,
            total_requested_keys=len(spec.key_groups) * spec.group_size,
            submit_time=time.monotonic(),
            sliding_windows=tuple(row.sliding_window_size for row in spec.key_groups),
            # Under NO_LOCK the task keeps no lock to release on abandon.
            _key_groups=(
                tuple(spec.key_groups)
                if spec.lock_mode == PrefetchLockMode.LOCK
                else ()
            ),
        )

    def query_prefetch_status(self, handle: PrefetchHandle) -> PrefetchResult | None:
        """
        Query the status of the prefetch task.

        Args:
            handle (PrefetchHandle): The handle of the prefetch task.

        Returns:
            The task's result once it has finished, None while it is still
            in progress.

        Note:
            Each result is returned once; later calls for the same handle
            return None.
        """
        if handle.prefetch_request_id == -1:
            return PrefetchResult(hit_cells=[], l1_hit_cells=[], l2_hit_cells=[])
        result = self._prefetch_controller.query_prefetch_result(
            handle.prefetch_request_id
        )
        if result is None:
            return None
        total_hits = sum(row.popcount() for row in result.hit_cells)
        if total_hits > 0:
            elapsed_ms = (time.monotonic() - handle.submit_time) * 1000
            logger.info(
                "Prefetch request completed (L1+L2): "
                "%d/%d retained keys (%d L1, %d L2) in %.1f ms "
                "(external_request_id=%s, prefetch_request_id=%d)",
                total_hits,
                handle.total_requested_keys,
                result.l1_hit_count,
                result.l2_hit_count,
                elapsed_ms,
                handle.external_request_id,
                handle.prefetch_request_id,
            )
        return result

    def abandon_prefetch_task(self, handle: PrefetchHandle) -> None:
        """
        Give up a prefetch task whose status nobody will query.

        This function will release and clean up all the pending read/write
        locks of the task.

        Args:
            handle (PrefetchHandle): The handle of the prefetch task.

        Note:
            Read locks of a task older than their L1 manager's read-lock TTL
            are left alone: they have expired, or other readers extended them,
            and releasing them could take a later reader's lock.
        """
        l1_owners = self._prefetch_controller.abandon_prefetch_request(
            handle.prefetch_request_id
        )
        if not l1_owners:
            return
        task_age = time.monotonic() - handle.submit_time
        by_owner_and_locks: dict[tuple[L1ManagerId, int], list[ObjectKey]] = (
            defaultdict(list)
        )
        # The owner map has no lock count, the rows the handle carries do.
        for row in handle._key_groups:  # noqa: SLF001
            for key in row.keys:
                owner = l1_owners.get(key)
                # A key outside the hit holds no lock.
                if owner is None:
                    continue
                if task_age < self._l1_managers_by_id[owner].config.read_ttl_seconds:
                    by_owner_and_locks[(owner, row.num_kv_readers)].append(key)
        for (owner, read_locks), keys in by_owner_and_locks.items():
            self._l1_managers_by_id[owner].finish_read(keys, read_locks=read_locks)

    def touch_cached_keys(self, keys: list[ObjectKey]) -> None:
        """Refresh eviction recency in L1 *and* L2, without I/O.

        A real load refreshes both tiers, so an L1-only touch would leave
        the keys cold to L2.

        Args:
            keys (list[ObjectKey]): List of object keys to touch.
        """
        for manager in self._l1_managers_by_id.values():
            manager.touch_keys(keys)
        for _adapter_id, _desc, adapter in self._snapshot_adapters():
            adapter.submit_touch(keys)

    def delete_keys(
        self,
        keys: list[ObjectKey],
        *,
        l1_memory_tags: frozenset[MemoryTags] | None,
        l2_memory_tags: frozenset[MemoryTags] | None,
        force: bool = False,
    ) -> None:
        """Idempotent call to delete the given keys from the selected L1
        managers and L2 adapters.

        Meant for external controllers (the MP coordinator, the HTTP
        cache-control service). Both tiers must be stated on every call.

        The call is thread-safe and synchronous. The L1 delete happens in the
        call. The L2 delete is only submitted to each selected adapter: the
        storage manager does no I/O itself, does not wait for the adapters and
        does not track their completion. Missing keys are a no-op. An L2
        adapter whose delete raises is logged and skipped, and the other
        selected adapters still get the delete.

        Nothing is returned. What was deleted is reported only through the
        key-deleted notifications the L1 managers and L2 adapters already
        publish (``EventType.L1_KEYS_EVICTED``, ``EventType.L2_KEYS_DELETED``
        and the registered listeners).

        Args:
            keys: Object keys to delete.
            l1_memory_tags: Delete from every L1 manager whose
                ``get_memory_tags()`` is in this set. ``None`` or an empty
                set selects no L1 manager.
            l2_memory_tags: Submit the delete to every L2 adapter whose
                ``get_memory_tags()`` is in this set. ``None`` or an empty
                set selects no L2 adapter.
            force: As on the L1 manager's ``delete``: when True, also delete
                keys that are read-locked or have a live write reservation;
                when False, such keys are kept. Does not apply to L2.
        """
        if l1_memory_tags:
            for manager in self._l1_managers:
                if manager.get_memory_tags() in l1_memory_tags:
                    delete_result = manager.delete(keys, force=force)
                    self._clean_prefill_pins_after_delete(manager, keys, delete_result)
        if l2_memory_tags:
            for _adapter_id, desc, adapter in self._snapshot_adapters():
                if adapter.get_memory_tags() not in l2_memory_tags:
                    continue
                try:
                    adapter.delete(keys)
                except Exception:
                    # One failing backend must not keep the others serving
                    # keys the caller asked to delete.
                    logger.exception(
                        "L2 adapter %s delete() failed; skipping it",
                        desc.type_name,
                    )

    def unsafe_read(
        self,
        keys: list[ObjectKey],
        l1_owners: dict[ObjectKey, L1ManagerId] | None = None,
    ) -> tuple[list[ObjectKey], list[MemoryObj]]:
        """Read already read-locked objects without acquiring new read locks.

        Takes no lock and releases none: the caller must already hold read
        locks on the keys from a prefetch.

        Args:
            keys: Object keys to read.
            l1_owners: The prefetch result's map from key to the id of the
                L1 manager holding it. ``None`` lets the storage manager
                find the L1 manager of each key.

        Returns:
            ``(good_keys, good_objs)``: the readable subset of ``keys`` and
            their objects, both in the order of ``keys``. A key that is
            missing from L1 or not read-locked is left out, never raised
            for.

        Raises:
            ValueError: ``l1_owners`` is given and names no L1 manager of
                this storage manager for one of ``keys``.

        Note:
            A key absent from ``good_keys`` is one the caller holds no
            usable read lock on, and the caller must not release it.

            The caller should later release exactly ``good_keys``, with
            ``finish_read``.

            Every key left out is reported as an ``SM_READ_FAILED`` event
            with reason ``not_found`` (not in L1) or ``write_locked``
            (in L1 but not read-locked).
        """
        read_results = self._read_objects(keys, l1_owners)
        good_keys: list[ObjectKey] = []
        good_objs: list[MemoryObj] = []
        failed_keys: dict[str, list[ObjectKey]] = {}
        for key in keys:
            err, obj = read_results.get(key, (L1Error.KEY_NOT_EXIST, None))
            if err != L1Error.SUCCESS or obj is None:
                # An L1 read fails only with KEY_NOT_EXIST or KEY_NOT_READABLE.
                reason = (
                    "write_locked" if err == L1Error.KEY_NOT_READABLE else "not_found"
                )
                failed_keys.setdefault(reason, []).append(key)
                continue
            good_keys.append(key)
            good_objs.append(obj)
        # The caller holds read locks on every key, so a failure here is a
        # lock or eviction race rather than a cache miss.
        for reason, reason_keys in failed_keys.items():
            self._event_bus.publish(
                Event(
                    event_type=EventType.SM_READ_FAILED,
                    metadata={"reason": reason, "keys": reason_keys},
                )
            )
        return good_keys, good_objs

    @property
    def quota_manager(self) -> QuotaManager:
        """Per-cache_salt quota registry.

        Exposed so the HTTP layer can serve CRUD endpoints without
        reaching into private state. Always non-``None`` — the
        storage manager creates the registry at construction time.
        """
        return self._quota_manager

    def describe_l1_memory(self) -> dict[L1ManagerId, L1MemoryInfo]:
        """Describe every L1 memory this storage manager manages.

        Returns:
            A new dict with one entry per L1, in write-placement order,
            keyed by the L1 owner id that ``reserve_write``,
            ``PrefetchResult.l1_owners`` and ``MemoryObj.get_l1_manager``
            report for objects in that L1.

        Note:
            The ids, memory tags and read TTLs are the same on every call for
            the lifetime of this storage manager. Each ``memory_desc`` is read
            at call time: the ``stable_registration_size`` of an L1 that
            grows lazily can be larger on a later call.
        """
        return {
            m.l1_manager_id: L1MemoryInfo(
                memory_tags=m.get_memory_tags(),
                memory_desc=m.get_l1_memory_desc(),
                read_ttl_seconds=m.config.read_ttl_seconds,
            )
            for m in self._l1_managers
        }

    def _get_l2_usages(
        self,
    ) -> list[tuple[int | float, dict[str, object]]]:
        """Per-adapter L2 usage in OTel-observation shape.

        Backing data for the ``lmcache_mp.l2_usage_bytes`` observable
        gauge.  One entry per configured adapter.

        Returns:
            A list of ``(total_bytes_used, {"l2_name": <type_name>})``
            tuples — empty when no L2 adapters are configured.  Adapters
            whose ``get_usage()`` raises are skipped (the gauge prefers
            silence over a poison observation).
        """
        return [
            (int(usage.total_bytes_used), {"l2_name": type_name})
            for type_name, usages in self.get_l2_usages_by_type().items()
            for usage in usages
        ]

    def get_l2_usages_by_type(self) -> dict[str, list[AdapterUsage]]:
        """Per-adapter usage snapshots grouped by adapter type name.

        Backing data for usage telemetry's per-connector presence and
        occupancy reporting and for the ``lmcache_mp.l2_usage_bytes`` gauge.
        Adapters whose ``get_usage()`` raises are skipped.

        Returns:
            Mapping from adapter type name (e.g. ``"dax"``) to one usage
            snapshot per active adapter of that type; empty when no L2
            adapters are configured.
        """
        out_by_type: dict[str, list[AdapterUsage]] = {}
        for _adapter_id, desc, adapter in self._snapshot_adapters():
            try:
                usage = adapter.get_usage()
            except Exception:
                logger.exception(
                    "L2 adapter %s get_usage() failed; skipping in usage snapshot",
                    desc.type_name,
                )
                continue
            out_by_type.setdefault(desc.type_name, []).append(usage)
        return out_by_type

    def publish_capacity(self) -> None:
        """Announce the current capacity topology on the event bus.

        Called after every coordinator registration, so a restarted
        coordinator relearns this server's capacities even if nothing is
        ever reconfigured. Later changes announce themselves.
        """
        self._publish_capacity_changed()

    def _build_capacities(self) -> list[ModuleMemoryCapacity]:
        """Assemble one capacity entry per memory compartment.

        Returns:
            L1 per backing medium, then one entry per L2 adapter.
        """
        per_backend: dict[L1BackendType, int] = defaultdict(int)
        for manager in self._l1_managers:
            per_backend[manager.backend_type] += manager.get_capacity_bytes()
        capacities = [
            ModuleMemoryCapacity(
                tier=Tier.L1,
                backend=backend.value,
                capacity_bytes=configured,
                shared=False,
            )
            for backend, configured in per_backend.items()
        ]
        for _adapter_id, desc, adapter in self._snapshot_adapters():
            try:
                usage = adapter.get_usage()
            except Exception:
                logger.exception(
                    "L2 adapter %s get_usage() failed; omitting from the "
                    "capacity report",
                    desc.type_name,
                )
                continue
            capacities.append(
                ModuleMemoryCapacity(
                    tier=Tier.L2,
                    backend=desc.type_name,
                    capacity_bytes=int(usage.total_capacity_bytes),
                    shared=bool(desc.config.shared),
                )
            )
        return capacities

    def get_l1_usage(self) -> tuple[int, int]:
        """Current occupancy of the L1 memory pool.

        Backing data for usage telemetry's L1 occupancy reporting.

        Returns:
            Tuple of ``(used_bytes, total_bytes)``.
        """
        usages = [m.get_memory_usage() for m in self._l1_managers]
        return sum(u for u, _ in usages), sum(t for _, t in usages)

    # L1 reconfiguration APIs
    @deprecated_interface()
    def get_l1_devdax_arena_statuses(self) -> list[DevDaxArenaStatus]:
        """Return runtime status for every arena of the Device-DAX L1.

        Returns:
            One status per mapped arena, in pool order.

        Raises:
            L1ReconfigureError: There is not exactly one Device-DAX L1.
        """
        return self._devdax_l1().get_devdax_arena_statuses()

    @deprecated_interface()
    def add_l1_devdax_device(
        self,
        device_path: str,
        size_in_bytes: int,
        offset_in_bytes: int = 0,
    ) -> DevDaxArenaStatus:
        """Add a Device-DAX range to the Device-DAX L1's arena pool.

        A successful addition publishes the current whole capacity topology.

        The addition is refused while an L2 adapter that registers a single L1
        memory region is configured.
        The compatibility checks and addition are protected by ``_lifecycle_lock``.

        Args:
            device_path: Path of the Device-DAX device to map.
            size_in_bytes: Number of bytes to map.
            offset_in_bytes: Byte offset into the device.

        Returns:
            Status of the newly added arena.

        Raises:
            L1ReconfigureError: There is not exactly one Device-DAX L1, a
                single-region L2 adapter is configured (409), the physical
                device is already mapped by L2 (409), or the request cannot be
                applied.
        """
        with self._lifecycle_lock:
            # Report the L1 backing error before adapter compatibility.
            devdax_l1 = self._devdax_l1()
            incompatible = self._single_region_adapter_names()
            if incompatible:
                raise L1ReconfigureError(
                    409,
                    "cannot add a Device-DAX L1 arena: L2 adapters that "
                    "register a single L1 memory region are configured "
                    f"({', '.join(incompatible)}); their transfers cover "
                    "only the primary arena",
                )
            device_owners = self._l2_device_owner_names(
                device_path, offset_in_bytes, size_in_bytes
            )
            if device_owners:
                raise L1ReconfigureError(
                    409,
                    "cannot add a Device-DAX L1 arena: the physical device "
                    "is already mapped by L2 adapter(s) "
                    f"({', '.join(device_owners)})",
                )
            status = devdax_l1.add_devdax_device(
                device_path, size_in_bytes, offset_in_bytes
            )
        self._publish_capacity_changed()
        return status

    @deprecated_interface()
    def remove_l1_devdax_device(
        self,
        device_path: str,
        mode: DevDaxRemoveMode = DevDaxRemoveMode.DRAIN,
        offset_in_bytes: int = 0,
    ) -> DevDaxArenaStatus:
        """Remove a Device-DAX arena from the Device-DAX L1's arena pool.

        Whenever the call changes usable capacity, it publishes the current
        whole topology. This includes a drain transition whose later device
        cleanup raises an exception.

        Args:
            device_path: Path of the mapped Device-DAX device.
            mode: Removal strategy. Only drain mode is currently supported.
            offset_in_bytes: Device offset the arena was added with.

        Returns:
            Status of the arena after the removal request.

        Raises:
            L1ReconfigureError: There is not exactly one Device-DAX L1, or
                the request cannot be applied.
            RuntimeError: If device synchronization or cleanup fails after the
                drain transition.
            OSError: If unmapping or closing the device fails after the drain
                transition.
        """
        devdax_l1 = self._devdax_l1()
        target_was_active = self._l1_devdax_arena_is_active(
            device_path, offset_in_bytes
        )
        try:
            status = devdax_l1.remove_devdax_device(device_path, mode, offset_in_bytes)
        except Exception:
            # Draining begins before an empty arena is synchronized and
            # unmapped. If that cleanup raises, usable capacity has still
            # changed and the coordinator must not retain the old topology.
            try:
                if target_was_active and not self._l1_devdax_arena_is_active(
                    device_path, offset_in_bytes
                ):
                    self._publish_capacity_changed()
            except Exception:
                logger.exception(
                    "Failed to reconcile L1 capacity after a Device-DAX remove error"
                )
            raise
        self._publish_capacity_changed()
        return status

    def _single_region_adapter_names(self) -> list[str]:
        """Return type names of registered L2 adapters needing one L1 region.

        The caller holds ``_lifecycle_lock`` so the answer stays valid while
        it acts on it; ``_adapters_lock`` only guards the dict read.
        """
        with self._adapters_lock:
            descriptors = list(self._adapter_descriptors.values())
        return [
            name
            for descriptor in descriptors
            if (name := requires_single_l1_memory_region(descriptor.config)) is not None
        ]

    def _l1_devdax_arena_is_active(
        self, device_path: str, offset_in_bytes: int
    ) -> bool:
        """Return whether an ACTIVE Device-DAX arena is at ``(device_path, offset)``.

        Both must match the values used when adding the arena. ``False`` when
        there is no Device-DAX L1 or nothing is registered there.
        """
        try:
            status = self._devdax_l1().get_devdax_arena_status(
                device_path, offset_in_bytes
            )
        except L1ReconfigureError:
            return False
        return status.state is DevDaxArenaState.ACTIVE

    def get_usage_bytes_by_cache_salt(self) -> dict[str, int]:
        """Aggregate ``cache_salt`` byte usage across every L2 adapter.

        Used by the HTTP quota endpoints to report ``current_usage_gb``
        alongside the configured limit. Aggregation is a simple sum:
        each adapter tracks the same salt independently so the totals
        are additive.
        """
        totals: dict[str, int] = {}
        for _adapter_id, _desc, adapter in self._snapshot_adapters():
            snap = adapter.get_usage().bytes_by_cache_salt
            for salt, used in snap.items():
                totals[salt] = totals.get(salt, 0) + used
        return totals

    # L2 APIs
    @deprecated_interface()
    def get_l2_adapter_reconfigure_status(self) -> dict:
        """Return status for all runtime-reconfigurable L2 adapters.

        Returns:
            JSON-serializable status. If no reconfigurable adapter is configured,
            ``enabled`` is ``False`` and the adapter list is empty.
        """
        type_names = {
            adapter_id: desc.type_name
            for adapter_id, desc, _ in self._snapshot_adapters()
        }
        adapters = []
        for adapter_index, (
            l2_adapter_index,
            adapter,
        ) in enumerate(self._list_reconfigurable_l2_adapters()):
            status = dict(adapter.reconfigure_status())
            if l2_adapter_index in type_names:
                status["backend"] = type_names[l2_adapter_index]
            status["adapter_index"] = adapter_index
            status["l2_adapter_index"] = l2_adapter_index
            adapters.append(status)

        return {
            "enabled": bool(adapters),
            "num_adapters": len(adapters),
            "adapters": adapters,
        }

    @deprecated_interface()
    def reconfigurable_l2_backends(self) -> set[str]:
        """Return the ``type_name`` of every L2 adapter that supports runtime
        reconfiguration.

        Returns:
            The set of reconfigurable adapter ``type_name`` strings (empty when
            none are reconfigurable). The ``{backend}`` path parameter the
            ``/reconfigure`` routes expect is the adapter's ``type_name``.
        """
        return {
            desc.type_name
            for _adapter_id, desc, adapter in self._snapshot_adapters()
            if self._unwrap_reconfigurable_l2_adapter(adapter) is not None
        }

    def _publish_capacity_changed(self) -> None:
        """Announce the current capacity topology on the event bus.

        Snapshot construction and enqueue are serialized because registration
        can publish concurrently with runtime reconfiguration. The subscriber
        assigns revisions in queue order, so an older snapshot must not be
        enqueued after a newer one. The locks used by ``_build_capacities`` to
        protect its reads are still required; this lock only orders declarations.

        The event carries the whole topology, not a delta, so a later
        publication can repair a dropped declaration.
        """
        with self._capacity_publish_lock:
            snapshot = CapacitySnapshot(modules=tuple(self._build_capacities()))
            self._event_bus.publish(
                Event(
                    event_type=EventType.SM_CAPACITY_CHANGED,
                    metadata={"snapshot": snapshot},
                )
            )

    @deprecated_interface()
    def reconfigure_l2_adapter(
        self,
        adapter_index: int,
        operation: str,
        payload: dict[str, object],
    ) -> dict:
        """Route a runtime reconfiguration request to one L2 adapter.

        Publish capacity after success or a cleanup error, since failed
        unmapping can still make a device unavailable for new allocations.

        Args:
            adapter_index: Zero-based reconfigurable-adapter index.
            operation: Adapter-specific operation name.
            payload: Adapter-specific operation payload.

        Returns:
            JSON-serializable operation result.
        """
        try:
            with (
                self._lifecycle_lock
                if operation in ("add", "resize")
                else nullcontext()
            ):
                adapter = self._get_reconfigurable_l2_adapter(adapter_index)
                result = adapter.reconfigure(
                    operation,
                    payload,
                    device_owners=lambda path, offset, size: self._device_owner_names(
                        path, offset, size, adapter
                    ),
                )
        except (BufferError, OSError):
            try:
                self._publish_capacity_changed()
            except Exception:
                logger.exception("Failed to publish L2 capacity after a cleanup error")
            raise
        result["adapter_index"] = adapter_index
        self._publish_capacity_changed()
        return result

    def add_l2_adapter(self, config: L2AdapterConfigBase) -> int:
        """Blocking function to add a new L2 adapter at runtime. Thread-safe.

        Args:
            config: The adapter configuration.

        Returns:
            The stable id assigned to the new adapter.

        Raises:
            ValueError: If no L1 has the memory tags the adapter wants, the
                adapter registers a single L1 memory region while its L1 spans
                more than one Device-DAX arena, or a DAX device is already
                mapped by L1 or another L2 adapter.
        """
        with self._lifecycle_lock:
            # Mirror of the check in add_l1_devdax_device: a single-region
            # adapter may only be added while L1 is exactly one memory region.
            adapter_name = requires_single_l1_memory_region(config)
            manager = self._l1_by_tag[resolve_l1_affinity(config, self._l1_by_tag)]
            region_count = (
                manager.memory_region_count()
                if isinstance(manager, DevDaxL1Manager)
                else 1
            )
            if adapter_name is not None and region_count > 1:
                raise ValueError(
                    f"{adapter_name} registers a single L1 memory region, but "
                    f"L1 currently spans {region_count} regions (more than one "
                    "Device-DAX arena); remove the additional Device-DAX "
                    "regions before adding it"
                )
            self._check_l2_device_ranges_unowned(config)
            adapter_id, adapter, descriptor = self._build_l2_adapter(config)
            with self._adapters_lock:
                self._l2_adapters[adapter_id] = adapter
                self._adapter_descriptors[adapter_id] = descriptor
            owner = manager.l1_manager_id
            self._store_controllers[owner].add_adapter(adapter_id, adapter, descriptor)
            self._prefetch_controller.add_adapter(adapter_id, adapter, descriptor)
            if self._should_enable_l2_eviction(adapter, config.eviction_config):
                assert config.eviction_config is not None  # make linter happy
                self._l2_eviction_controller.add_adapter_state(
                    L2AdapterEvictionState(
                        adapter_id=adapter_id,
                        adapter=adapter,
                        eviction_config=config.eviction_config,
                    )
                )
            logger.info("Added L2 adapter %d (%s)", adapter_id, descriptor.type_name)
            self._publish_capacity_changed()
            return adapter_id

    def delete_l2_adapter(self, adapter_id: int, timeout: float = 30.0) -> None:
        """Blocking function to drain the L2 adapter gracefully at runtime.
        Thread-safe.

        Stops routing new stores/prefetches to the adapter, waits for its
        in-flight work to finish, removes it from the controllers, and
        closes it.

        Args:
            adapter_id: Stable id of the adapter to remove.
            timeout: Maximum seconds to wait for in-flight work to drain.

        Raises:
            ValueError: If no adapter with ``adapter_id`` is active.
            TimeoutError: If draining did not complete within ``timeout``;
                the adapter is left active (draining) so the caller can
                retry.
            Exception: Whatever the adapter's ``close`` raises. By then the
                controllers and the L2 eviction state have already dropped
                the adapter and it is no longer active (``l2_adapters``,
                status, touches and capacity exclude it); it stays only in
                the registry, so a retry skips the drain and closes it again.
        """
        with self._lifecycle_lock:
            if adapter_id not in self._l2_adapters:
                raise ValueError(f"No L2 adapter with id {adapter_id}")

            adapter = self._l2_adapters[adapter_id]
            if adapter_id not in self._closing_adapters:
                deadline = time.monotonic() + timeout
                affinity = resolve_l1_affinity(
                    self._adapter_descriptors[adapter_id].config, self._l1_by_tag
                )
                owner = self._l1_by_tag[affinity].l1_manager_id
                store_done = self._store_controllers[owner].request_remove_adapter(
                    adapter_id
                )
                prefetch_done = self._prefetch_controller.request_remove_adapter(
                    adapter_id
                )
                if not store_done.wait(timeout=max(0.0, deadline - time.monotonic())):
                    raise LMCacheTimeoutError(
                        f"Timed out draining adapter {adapter_id} from store controller"
                    )
                if not prefetch_done.wait(
                    timeout=max(0.0, deadline - time.monotonic())
                ):
                    raise LMCacheTimeoutError(
                        f"Timed out draining adapter {adapter_id} from prefetch "
                        "controller"
                    )
                self._l2_eviction_controller.remove_adapter_state(adapter_id)
                # From here the adapter is detached: not active, but kept in
                # the registry until its close succeeds.
                with self._adapters_lock:
                    self._closing_adapters.add(adapter_id)
                self._publish_capacity_changed()

            adapter.close()
            with self._adapters_lock:
                del self._l2_adapters[adapter_id]
                self._adapter_descriptors.pop(adapter_id, None)
                self._closing_adapters.discard(adapter_id)
            logger.info("Deleted L2 adapter %d", adapter_id)

    def l2_adapters(self) -> list[tuple[L2AdapterDescriptor, L2AdapterInterface]]:
        """Return all active L2 adapters paired with descriptors, in
        ascending adapter-id order (== configuration order for the initial
        set, then runtime-added adapters). The list is empty when no L2 is
        configured. An adapter whose ``delete_l2_adapter`` failed to close
        is not active and is excluded until the retry succeeds.

        Do not cache the returned pairs — ``reconfigure_l2_adapter``,
        ``add_l2_adapter``, and ``delete_l2_adapter`` may change the set at
        runtime.
        """
        return [
            (desc, adapter) for _adapter_id, desc, adapter in self._snapshot_adapters()
        ]

    # Management APIs
    def clear(self, force: bool = False) -> None:
        """
        Clear data in the storage manager.

        Args:
            force: If True, clear ALL objects including locked ones.
                This may corrupt in-flight store/prefetch operations.
                If False (default), only clear unlocked objects, keeping
                write-locked and read-locked objects intact.
        """
        for manager in self._l1_managers:
            manager.clear(force=force)
        if force:
            self._clean_prefill_pins_after_clear()

    def close(self) -> None:
        """
        Close the storage manager and release all resources.

        Every L2 adapter is closed even if another fails. If any adapter
        fails to close, the L1 managers are left open, since that adapter
        may still access L1 buffers.
        The periodic event notifier shuts down after the adapters close.
        """
        self._prefetch_controller.stop()
        for controller in self._store_controllers.values():
            controller.stop()
        for eviction_controller in self._eviction_controllers:
            eviction_controller.stop()
        self._l2_eviction_controller.stop()
        with self._prefill_pins_lock:
            self._prefill_pins.clear()

        with self._adapters_lock:
            adapters = list(self._l2_adapters.items())
        close_failed = False
        for adapter_id, adapter in adapters:
            try:
                adapter.close()
            except Exception:
                logger.exception("L2 adapter %d failed to close", adapter_id)
                close_failed = True
        # After the adapters: they unregister from the notifier on close.
        PeriodicEventNotifier.shutdown()
        if close_failed:
            # A close-failed adapter may still read or write L1 buffers (for
            # example a serde wrapper whose serializer is still running), so
            # leaking L1 is safer than freeing memory under that I/O.
            logger.error("Leaving L1 open: an L2 adapter failed to close")
            return

        for manager in self._l1_managers:
            manager.close()

    def report_status(self) -> dict:
        """Return per-L1 status and aggregate health; retain single-L1 field names."""
        managers = self._l1_managers
        tags = [m.config.tag for m in managers]
        l1s = {m.config.tag: m.report_status() for m in managers}
        capacities: dict[str, int] = defaultdict(int)
        for m in managers:
            capacities[m.backend_type.value] += m.get_capacity_bytes()
        stores = {
            m.config.tag: self._store_controllers[m.l1_manager_id].report_status()
            for m in managers
        }
        evictions = {
            tag: c.report_status()
            for tag, c in zip(tags, self._eviction_controllers, strict=True)
        }
        prefetch = self._prefetch_controller.report_status()
        l2_eviction = self._l2_eviction_controller.report_status()
        adapters = [a.report_status() for _id, _desc, a in self._snapshot_adapters()]
        result = {
            "is_healthy": all(
                c["is_healthy"]
                for c in [
                    *l1s.values(),
                    *stores.values(),
                    *evictions.values(),
                    prefetch,
                    l2_eviction,
                    *adapters,
                ]
            ),
            "l1_managers": l1s,
            "store_controllers": stores,
            "l1_eviction_controllers": evictions,
            "prefetch_controller": prefetch,
            "l2_eviction_controller": l2_eviction,
            "l2_adapters": adapters,
            "num_l2_adapters": len(adapters),
            "l1_usage": self.get_l1_usage(),
            "l1_capacity_bytes_by_backend": dict(capacities),
        }
        if len(managers) == 1:
            result.update(
                l1_manager=l1s[tags[0]],
                store_controller=stores[tags[0]],
                l1_eviction_controller=evictions[tags[0]],
            )
        return result

    # Functions for debugging and testing
    def memcheck(self) -> bool:
        """
        Check memory consistency in every L1 manager.

        Returns:
            True if memory is consistent, False otherwise.
        """
        checks = [m.memcheck() for m in self._l1_managers]
        return all(checks)

    def _handover_prefill_pins(self, owner: L1ManagerId, keys: list[ObjectKey]) -> None:
        """Release one pending prefill pin per key now that a reader holds it.

        Called by the prefetch controller after ``reserve_read`` succeeded on
        these keys in ``owner``, so the reader's own read lock already prevents
        an eviction gap. Each key hands over at most one live pin. A pin is
        released only while the resident object still carries the pin's token
        (see ``_finish_read_if_object_token``): a pin whose object a forced
        clear/delete removed, or that a later store replaced, is dropped
        without touching any L1 lock and the next live pin for the key is
        tried. Pins older than the owner's read TTL are discarded without
        calling L1 (their lock has already lapsed, so decrementing could
        release another reader's lock). Releasing when no live pin is
        registered is a no-op.
        """
        manager = self._l1_managers_by_id.get(owner)
        if manager is None or not keys:
            return
        now = time.monotonic()
        ttl = manager.config.read_ttl_seconds
        base_manager = cast(BaseL1Manager, manager)
        for key in keys:
            while True:
                pin = self._claim_live_prefill_pin(owner, key, ttl, now)
                if pin is None:
                    break
                err = base_manager._finish_read_if_object_token(
                    key, pin.token, read_locks=pin.read_locks
                )
                if err == L1Error.SUCCESS:
                    break
                if err == L1Error.KEY_NOT_EXIST:
                    logger.debug(
                        "Prefill pin handover dropped stale pin for key %s "
                        "(owner=%s, request_id=%s, token=%s): %s",
                        key,
                        owner,
                        pin.request_id,
                        pin.token,
                        err,
                    )
                    continue
                logger.warning(
                    "Prefill pin handover failed to release %d read lock(s) on "
                    "key %s (owner=%s, request_id=%s): %s",
                    pin.read_locks,
                    key,
                    owner,
                    pin.request_id,
                    err,
                )
                break

    def _claim_live_prefill_pin(
        self,
        owner: L1ManagerId,
        key: ObjectKey,
        ttl: int,
        now: float,
    ) -> Optional[_PrefillPin]:
        """Remove and return the oldest live pin for ``(owner, key)``.

        Expired pins for the key are dropped as well. The caller must not hold
        ``_prefill_pins_lock``.
        """
        pin_key = (owner, key)
        with self._prefill_pins_lock:
            pins = self._prefill_pins.get(pin_key)
            if not pins:
                return None
            live = [pin for pin in pins if now - pin.created < ttl]
            claimed = live.pop(0) if live else None
            if live:
                self._prefill_pins[pin_key] = live
            else:
                self._prefill_pins.pop(pin_key, None)
            return claimed

    def _clean_prefill_pins_after_delete(
        self,
        manager: L1ManagerInterface,
        keys: list[ObjectKey],
        delete_result: dict[ObjectKey, L1Error],
    ) -> None:
        """Drop pins of keys this L1 manager deleted or no longer holds.

        Pins for keys the manager kept (``KEY_IS_LOCKED``) are preserved. A pin
        for a key concurrently re-stored carries the new object's token and is
        kept; older pins whose token differs from the resident object are
        dropped.
        """
        gone_keys = [
            key
            for key in keys
            if delete_result.get(key) in (L1Error.SUCCESS, L1Error.KEY_NOT_EXIST)
        ]
        if not gone_keys:
            return
        owner = manager.l1_manager_id
        snapshot = self._snapshot_prefill_pins(owner, gone_keys)
        if not snapshot:
            return
        base_manager = cast(BaseL1Manager, manager)
        current_tokens: dict[tuple[L1ManagerId, ObjectKey], Optional[int]] = {}
        for key in gone_keys:
            pin_key = (owner, key)
            if pin_key in snapshot:
                current_tokens[pin_key] = base_manager._object_token(key)
        self._drop_prefill_pins_by_identity(snapshot, current_tokens)

    def _clean_prefill_pins_after_clear(self) -> None:
        """Drop pins whose L1 object a forced clear removed.

        Pins registered after the clear for a concurrently re-stored object
        carry that object's token and are kept.
        """
        with self._prefill_pins_lock:
            snapshot = {
                pin_key: list(pins)
                for pin_key, pins in self._prefill_pins.items()
                if pins
            }
        if not snapshot:
            return
        current_tokens: dict[tuple[L1ManagerId, ObjectKey], Optional[int]] = {}
        for pin_key in snapshot:
            owner, key = pin_key
            manager = self._l1_managers_by_id.get(owner)
            if manager is None:
                current_tokens[pin_key] = None
                continue
            current_tokens[pin_key] = cast(BaseL1Manager, manager)._object_token(key)
        self._drop_prefill_pins_by_identity(snapshot, current_tokens)

    def _snapshot_prefill_pins(
        self, owner: L1ManagerId, keys: list[ObjectKey]
    ) -> dict[tuple[L1ManagerId, ObjectKey], list[_PrefillPin]]:
        """Copy the pins currently registered for ``owner`` and ``keys``."""
        with self._prefill_pins_lock:
            snapshot: dict[tuple[L1ManagerId, ObjectKey], list[_PrefillPin]] = {}
            for key in keys:
                pin_key = (owner, key)
                pins = self._prefill_pins.get(pin_key)
                if pins:
                    snapshot[pin_key] = list(pins)
            return snapshot

    def _drop_prefill_pins_by_identity(
        self,
        snapshot: Mapping[tuple[L1ManagerId, ObjectKey], list[_PrefillPin]],
        current_tokens: Mapping[tuple[L1ManagerId, ObjectKey], Optional[int]],
    ) -> None:
        """Remove snapshotted pins that no longer match the resident object.

        Only pins present in ``snapshot`` whose token differs from the current
        object's token are removed; pins added after the snapshot are left
        alone.
        """
        with self._prefill_pins_lock:
            for pin_key, old_pins in snapshot.items():
                current = self._prefill_pins.get(pin_key)
                if not current:
                    continue
                old_ids = {id(pin) for pin in old_pins}
                keep_token = current_tokens.get(pin_key)
                remaining = [
                    pin
                    for pin in current
                    if id(pin) not in old_ids
                    or (keep_token is not None and pin.token == keep_token)
                ]
                if remaining:
                    self._prefill_pins[pin_key] = remaining
                else:
                    self._prefill_pins.pop(pin_key, None)

    def _group_by_owner(
        self, keys: list[ObjectKey], owners: Mapping[ObjectKey, L1ManagerId]
    ) -> dict[L1ManagerId, list[ObjectKey]]:
        """Group ``keys`` by the L1 manager id ``owners`` assigns them.

        Raises:
            ValueError: A key has no owner, or its owner is not registered.
        """
        groups: dict[L1ManagerId, list[ObjectKey]] = defaultdict(list)
        for key in keys:
            owner = owners.get(key)
            if owner is None or owner not in self._l1_managers_by_id:
                raise ValueError(
                    f"Key {key} has no registered L1 owner (owner={owner!r})"
                )
            groups[owner].append(key)
        return groups

    def _warn_fanout(self) -> None:
        """Log that an owner-less read is probing every L1."""
        logger.warning(
            "Read without L1 owners on %d L1 managers: probing every L1 in "
            "placement order. This is correct only while a key is read-locked "
            "in at most one L1; pass l1_owners from the prefetch result.",
            len(self._l1_managers),
        )

    def _read_groups(
        self, keys: list[ObjectKey], owners: dict[ObjectKey, L1ManagerId] | None
    ) -> dict[L1ManagerId, list[ObjectKey]]:
        """Resolve which L1 manager holds each key.

        With ``owners`` the groups are exactly the owners' choice. Without
        them a single L1 gets every key; with several L1s each key goes to
        the first L1, in placement order, that holds it read-locked. Keys
        no L1 holds are absent from the result.
        """
        if owners is not None:
            return self._group_by_owner(keys, owners)
        if len(self._l1_managers) == 1:
            return {self._l1_managers[0].l1_manager_id: list(keys)}
        self._warn_fanout()
        groups: dict[L1ManagerId, list[ObjectKey]] = defaultdict(list)
        pending = list(keys)
        for manager in self._l1_managers:
            if not pending:
                break
            results = manager.unsafe_read(pending)
            held = [k for k in pending if results[k][0] == L1Error.SUCCESS]
            if held:
                groups[manager.l1_manager_id].extend(held)
                held_set = set(held)
                pending = [k for k in pending if k not in held_set]
        return groups

    def _read_objects(
        self, keys: list[ObjectKey], owners: dict[ObjectKey, L1ManagerId] | None
    ) -> dict[ObjectKey, L1OperationResult]:
        """Read already read-locked objects, by owner or by probing the L1s.

        Without owners on several L1s, a key is served by the first L1 in
        placement order that holds it read-locked. A key no L1 serves is
        ``KEY_NOT_READABLE`` if some L1 holds it unlocked, else
        ``KEY_NOT_EXIST``.
        """
        results: dict[ObjectKey, L1OperationResult] = {
            key: (L1Error.KEY_NOT_EXIST, None) for key in keys
        }
        if owners is not None or len(self._l1_managers) == 1:
            for owner, group in self._read_groups(keys, owners).items():
                results.update(self._l1_managers_by_id[owner].unsafe_read(group))
            return results
        self._warn_fanout()
        pending = list(keys)
        for manager in self._l1_managers:
            if not pending:
                break
            probe = manager.unsafe_read(pending)
            still_pending: list[ObjectKey] = []
            for key in pending:
                err, obj = probe[key]
                if err == L1Error.SUCCESS:
                    results[key] = (err, obj)
                    continue
                if err == L1Error.KEY_NOT_READABLE:
                    results[key] = (err, None)
                still_pending.append(key)
            pending = still_pending
        return results

    def _finish_read_objects(
        self,
        keys: list[ObjectKey],
        count: int,
        owners: dict[ObjectKey, L1ManagerId] | None,
    ) -> dict[ObjectKey, L1Error]:
        """Release ``count`` read locks per key on the L1 that holds it."""
        results: dict[ObjectKey, L1Error] = {key: L1Error.KEY_NOT_EXIST for key in keys}
        for owner, group in self._read_groups(keys, owners).items():
            results.update(
                self._l1_managers_by_id[owner].finish_read(group, read_locks=count)
            )
        return results

    def _devdax_l1(self) -> DevDaxL1Manager:
        """Return the one Device-DAX L1 the ``/reconfigure/dax/l1`` routes act on.

        Raises:
            L1ReconfigureError: 409 unless exactly one Device-DAX L1 is
                configured.
        """
        matches = [
            m for m in self._l1_managers if m.get_memory_tags() == _DEVDAX_L1_TAGS
        ]
        if len(matches) != 1:
            raise L1ReconfigureError(
                409,
                "L1 is not Device-DAX backed (--l1-devdax-path not set), or "
                f"more than one Device-DAX L1 is configured: found {len(matches)}",
            )
        # Only DevDaxL1Manager reports CXL tags.
        return cast(DevDaxL1Manager, matches[0])

    def _snapshot_adapters(
        self, include_closing: bool = False
    ) -> list[tuple[int, L2AdapterDescriptor, L2AdapterInterface]]:
        """Snapshot the active adapters under the lock, in ascending
        adapter-id order. Iterate this instead of the live dicts so a
        concurrent add/delete cannot change them mid-iteration.

        Args:
            include_closing: Also return adapters detached by a failed
                ``delete_l2_adapter``. They serve no requests but still hold
                their resources, so resource-ownership checks need them.

        Returns:
            A list of ``(adapter_id, descriptor, adapter)`` tuples.
        """
        with self._adapters_lock:
            return [
                (adapter_id, self._adapter_descriptors[adapter_id], adapter)
                for adapter_id, adapter in sorted(self._l2_adapters.items())
                if include_closing or adapter_id not in self._closing_adapters
            ]

    def _has_l2_adapters(self) -> bool:
        """Return whether any L2 adapter is currently active."""
        with self._adapters_lock:
            return len(self._l2_adapters) > len(self._closing_adapters)

    def _build_l2_adapter(
        self,
        config: L2AdapterConfigBase,
    ) -> tuple[int, L2AdapterInterface, L2AdapterDescriptor]:
        """Create a L2 adapter instance based on the config.

        Args:
            config: The adapter configuration.

        Returns:
            A ``(adapter_id, adapter, descriptor)`` tuple. ``adapter_id`` is
            the freshly allocated stable id, ``adapter`` is the new adapter
            instance, and ``descriptor`` is its descriptor carrying that id.

        Raises:
            ValueError: If no L1 has the memory tags the adapter wants, or it
                cannot borrow into the shadow L1 configured for it.
        """
        manager = self._l1_by_tag[resolve_l1_affinity(config, self._l1_by_tag)]
        borrowed = config.get_borrowed_l1_memory_tags()
        if any(m.get_memory_tags() in borrowed for m in self._l1_by_tag.values()):
            config.validate_l1_borrowing()
        adapter_id = self._next_adapter_id
        self._next_adapter_id += 1
        adapter: L2AdapterInterface = create_l2_adapter(
            config, manager.get_l1_memory_desc()
        )
        if config.serde_config is not None:
            adapter = SerdeL2AdapterWrapper(
                inner=adapter,
                serde=create_serde_processor(config.serde_config),
                l1_manager=manager,
            )
        descriptor = L2AdapterDescriptor(index=adapter_id, config=config)
        # Stamp the registered type name so the adapter's cache events on
        # the observability bus carry their backend identity.
        adapter.set_backend_identity(descriptor.type_name, shared=config.shared)
        logger.info(
            "L2 adapter %d (%s) uses L1 %s",
            adapter_id,
            descriptor.type_name,
            manager.config.tag,
        )
        return adapter_id, adapter, descriptor

    def _should_enable_l2_eviction(
        self,
        adapter: L2AdapterInterface,
        eviction_config: EvictionConfig | None,
    ) -> bool:
        """Whether to wire an adapter into the L2 eviction controller.

        Args:
            adapter: The adapter to evaluate.
            eviction_config: The adapter's eviction config, if any.

        Returns:
            True if an eviction state should be created for this adapter.
        """
        if eviction_config is None:
            return False
        policy_name = eviction_config.eviction_policy
        if policy_name != "IsolatedLRU" and not adapter.supports_global_eviction:
            logger.warning(
                "L2 adapter %s configured with '%s' eviction but does "
                "not support global eviction (max_capacity_bytes=0); "
                "skipping aggregate-usage eviction setup.",
                type(adapter).__name__,
                policy_name,
            )
            return False
        return True

    def _unwrap_reconfigurable_l2_adapter(
        self,
        adapter: L2AdapterInterface,
    ) -> Optional[L2ReconfigurableAdapter]:
        if isinstance(adapter, L2ReconfigurableAdapter):
            return adapter

        inner = getattr(adapter, "inner_adapter", None)
        if inner is not None and isinstance(inner, L2ReconfigurableAdapter):
            return inner

        return None

    def _check_l2_device_ranges_unowned(self, config: L2AdapterConfigBase) -> None:
        """Reject an L2 adapter config whose device range is already mapped.

        Runs before the adapter constructor maps anything. The caller holds
        ``_lifecycle_lock`` or runs single-threaded in ``__init__``.

        Raises:
            ValueError: If L1 or another L2 adapter maps an overlapping range.
        """
        device_config = unwrap_l2_adapter_config(config)
        for device_range in device_config.get_device_ranges():
            owners = self._device_owner_names(
                device_range.device_path,
                device_range.offset_bytes,
                device_range.size_bytes,
            )
            if owners:
                raise ValueError(
                    f"device {device_range.device_path} is already mapped by "
                    f"{', '.join(owners)}"
                )

    def _device_owner_names(
        self,
        device_path: str,
        offset_in_bytes: int,
        size_in_bytes: int,
        exclude: Optional[L2ReconfigurableAdapter] = None,
    ) -> list[str]:
        """Return other L1/L2 owners while the caller holds the lifecycle lock."""
        owners = [
            f"L1[{manager.config.tag}]" if len(self._l1_managers) > 1 else "L1"
            for manager in self._l1_managers
            if isinstance(manager, DevDaxL1Manager)
            and manager.owns_range(device_path, offset_in_bytes, size_in_bytes)
        ]
        return owners + self._l2_device_owner_names(
            device_path, offset_in_bytes, size_in_bytes, exclude
        )

    def _l2_device_owner_names(
        self,
        device_path: str,
        offset_in_bytes: int,
        size_in_bytes: int,
        exclude: Optional[L2ReconfigurableAdapter] = None,
    ) -> list[str]:
        """Return L2 type names whose mappings overlap a device byte range.

        The caller holds ``_lifecycle_lock`` so registered adapters cannot be
        added or deleted between this check and the mapping attempt.

        Args:
            device_path: Candidate Device-DAX path.
            offset_in_bytes: Start of the candidate range on that device.
            size_in_bytes: Length of the candidate range.
            exclude: L2 adapter whose own mappings are ignored.

        Returns:
            Registered adapter type names mapping an overlapping range of the
            same physical device.
        """
        owners: list[str] = []
        # A close-failed adapter may still map its range.
        for _adapter_id, descriptor, adapter in self._snapshot_adapters(
            include_closing=True
        ):
            owner = self._unwrap_reconfigurable_l2_adapter(adapter)
            if (
                owner is not exclude
                and isinstance(owner, L2DeviceOwner)
                and owner.owns_range(device_path, offset_in_bytes, size_in_bytes)
            ):
                owners.append(descriptor.type_name)
        return owners

    def _list_reconfigurable_l2_adapters(
        self,
    ) -> list[tuple[int, L2ReconfigurableAdapter]]:
        items = [
            (adapter_id, adapter)
            for adapter_id, _desc, adapter in self._snapshot_adapters()
        ]
        adapters: list[tuple[int, L2ReconfigurableAdapter]] = []
        for l2_adapter_index, adapter in items:
            reconfigurable_adapter = self._unwrap_reconfigurable_l2_adapter(adapter)
            if reconfigurable_adapter is not None:
                adapters.append((l2_adapter_index, reconfigurable_adapter))
        return adapters

    def _get_reconfigurable_l2_adapter(
        self,
        adapter_index: int,
    ) -> L2ReconfigurableAdapter:
        adapters = self._list_reconfigurable_l2_adapters()
        if adapter_index < 0 or adapter_index >= len(adapters):
            raise L2ReconfigureError(404, "L2 adapter not reconfigurable")
        return adapters[adapter_index][1]
