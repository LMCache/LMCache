# SPDX-License-Identifier: Apache-2.0
"""
Interface for L2 adapters
"""

# Future
from __future__ import annotations

# Standard
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import TYPE_CHECKING, Mapping
import asyncio
import functools
import threading

if TYPE_CHECKING:
    # Standard
    from collections.abc import Callable, Coroutine
    from concurrent.futures import Future

    # First Party
    from lmcache.v1.distributed.api import (
        GroupedObjectKeys,
        KeyListPage,
        MemoryLayoutDesc,
        MemoryTags,
        ObjectKey,
    )
    from lmcache.v1.distributed.internal_api import L2AdapterListener, L2StoreResult
    from lmcache.v1.memory_management import MemoryObj

# First Party
from lmcache.lmcache_native import Bitmap
from lmcache.v1.common.frozen_interface import (
    deprecated_interface,
    frozen_interface,
)
from lmcache.v1.common.logging import init_logger
from lmcache.v1.mp_observability.event import Event, EventType
from lmcache.v1.mp_observability.event_bus import get_event_bus

logger = init_logger(__name__)

L2TaskId = int


_EMPTY_BY_CACHE_SALT: Mapping[str, int] = MappingProxyType({})


@frozen_interface
@dataclass(frozen=True)
class AdapterUsage:
    """Unified usage report for an L2 adapter.

    Replaces the old ``tuple[float, float]`` return shape with a structured
    record that exposes both aggregate and per cache_salt byte counts.
    Buckets are keyed by ``ObjectKey.cache_salt`` directly — the salt may
    represent a user, a vLLM deployment, or any other isolation
    granularity the caller chooses; the adapter stays agnostic.

    Instances are returned as immutable snapshots:
    ``bytes_by_cache_salt`` is a read-only ``Mapping``
    (``MappingProxyType``) so callers cannot mutate the snapshot after
    the fact. Each ``get_usage()`` call returns a fresh snapshot so a
    held reference will never reflect later state.
    """

    total_bytes_used: int
    """Aggregate bytes across all cache_salt buckets."""

    total_capacity_bytes: int
    """Adapter's maximum capacity. ``0`` means unknown / unlimited; the
    adapter does not support aggregate (global) usage-based eviction."""

    bytes_by_cache_salt: Mapping[str, int] = field(
        default_factory=lambda: _EMPTY_BY_CACHE_SALT
    )
    """Bytes used per ``cache_salt``. Only entries with positive usage
    appear; an empty mapping means no traffic has been tracked yet.
    Read-only — wrap with ``dict(...)`` if you need a mutable copy."""

    @property
    def usage_fraction(self) -> float:
        """Aggregate usage as a fraction in [0, 1].

        Returns ``-1.0`` when capacity is unknown (``total_capacity_bytes
        <= 0``) — matches the legacy sentinel from ``get_usage()`` so
        callers can keep using ``< 0`` to mean "no eviction signal".
        """
        if self.total_capacity_bytes <= 0:
            return -1.0
        return self.total_bytes_used / self.total_capacity_bytes


@frozen_interface
class L2AdapterInterface(ABC):
    """
    The abstracted interface for L2 I/O adapters.

    The L2 I/O adapter mainly provides 3 main functionalities with non-blocking
    primitives:
    1. Store: store a batch of memory objects associated with a batch of keys.
    2. Lookup and lock: look up and lock a batch of objects by the given keys.
       will also try to 'lock' the objects to prevent being evicted before
       loading them to L1.
    3. Load: load a batch of objects by the given keys. The load operation is
       not guaranteed to succeed, and the caller should check the return value.
       In most of cases, it should be likely to succeed if the objects are locked.

    Note that the store and the load operation are pre-provided with the data buffer
    (i.e., memory objects), which is managed by the caller (L2 controller). The L2
    adapter is not supposed to manage the lifecycle of the memory objects.

    The non-blocking interface is designed as follows:
    1. Submit task
    2. Query the completed tasks (either pop all the completed tasks or query
       a specific task by its id)
    3. Use event fd to signal the completion of the tasks. The event fd will be
       handled by the caller (L2 controller). Note that the event fd will be
       closed by the `close()` function.


    Error handling:
    1. For store operation, we only provide a coarse-grained error handling, which
       means that we only report the error at the task level. If a store task fails,
       we will report the failure of the whole task, instead of reporting the failure
       of each key-object pair in the task. The caller can choose to retry the failed
       task or not.
    2. For both lookup and load operations, we will return a bitmap indicating the
       success or failure of each key-object pair in the task.

    Thread-safe:
    The L2 adapter is designed to be called by a 2 controller threads (store controller
    and prefetch controller), therefore, it needs to be thread-safe.
    """

    def __init__(self, max_capacity_bytes: int = 0) -> None:
        """
        Args:
            max_capacity_bytes: Adapter's maximum byte capacity. ``0``
                (default) marks the adapter as not supporting global
                (aggregate) eviction — ``supports_global_eviction``
                returns ``False`` and ``get_usage`` returns
                ``usage_fraction == -1.0``. Per-cache_salt eviction
                policies (e.g. quota-based) can still operate on the
                per-bucket byte counts regardless of this value.
        """
        self._listeners: list[L2AdapterListener] = []
        self._backend_name: str = ""
        self._shared: bool = False
        self._event_bus = get_event_bus()

        # Centralized byte accounting. Subclasses pass ``sizes`` to
        # ``_notify_keys_stored`` / ``_notify_keys_deleted`` and the base
        # class maintains both aggregate and per cache_salt totals so
        # every adapter exposes the same shape via ``get_usage()``.
        self._max_capacity_bytes: int = max_capacity_bytes
        self._total_bytes_used: int = 0
        self._bytes_by_cache_salt: dict[str, int] = {}
        self._usage_lock = threading.Lock()

        # Submitted deletions that are still running (``_submit_delete``), and
        # the one that each key belongs to. A key that is stored again belongs
        # to none, so its next deletion counts as a new one.
        self._running_deletes: set[object] = set()
        self._delete_of: dict[ObjectKey, object] = {}
        self._deletes_changed = threading.Condition()

    #####################
    # Event Fd Interface
    #####################

    # IMPORTANT: Each of the three event fd methods below MUST return a
    # distinct file descriptor.  The store controller and prefetch controller
    # build fd-to-adapter lookup maps; if any two methods return the same fd
    # (within one adapter or across adapters), poll-based dispatch will
    # silently misroute events.

    @abstractmethod
    def get_store_event_fd(self) -> int:
        """
        Get the event fd for store operation, which will be signaled on the
        completion of the store tasks.

        Returns:
            int: the event fd for store operation.

        Note:
            Must be distinct from the lookup and load event fds of this
            adapter, and from the event fds of all other adapters.
        """
        pass

    @abstractmethod
    def get_lookup_and_lock_event_fd(self) -> int:
        """
        Get the event fd for lookup and lock operation, which will be signaled
        on the completion of the lookup and lock tasks.

        Returns:
            int: the event fd for lookup and lock operation.

        Note:
            Must be distinct from the store and load event fds of this
            adapter, and from the event fds of all other adapters.
        """
        pass

    @abstractmethod
    def get_load_event_fd(self) -> int:
        """
        Get the event fd for load operation, which will be signaled on the completion
        of the load tasks.

        Returns:
            int: the event fd for load operation.

        Note:
            Must be distinct from the store and lookup event fds of this
            adapter, and from the event fds of all other adapters.
        """
        pass

    #####################
    # Store Interface
    #####################

    @abstractmethod
    def submit_store_task(
        self,
        keys: list[ObjectKey],
        objects: list[MemoryObj],
    ) -> L2TaskId:
        """
        Submit a store task to store a batch of memory objects associated with
        a batch of keys.

        Args:
            keys (list[ObjectKey]): the list of keys to be stored.
            objects (list[MemoryObj]): the list of memory objects to be stored.
                The length of the objects list should be the same as the length of
                the keys list.

        Returns:
            L2TaskId: the task id of the submitted store task.

        Notes:
            Upstream modules may enrich ``ObjectKey.extra_attributes`` before
            dispatch; L2 adapters should not mutate it.
        """
        pass

    @abstractmethod
    def pop_completed_store_tasks(self) -> dict[L2TaskId, L2StoreResult]:
        """Pop all completed store tasks.

        Returns:
            dict[L2TaskId, L2StoreResult]: a dictionary mapping the task
            id to an ``L2StoreResult`` that encodes both the success flag
            and the bytes actually transferred. Use
            ``result.is_successful()`` and ``result.bytes_transferred()``
            to inspect the outcome.
        """
        pass

    #####################
    # Lookup and Lock Interface
    #####################

    @abstractmethod
    @deprecated_interface("submit_lookup_and_lock_2d_task")
    def submit_lookup_and_lock_task(
        self,
        keys: list[ObjectKey],
        group_layout_descs: dict[int, MemoryLayoutDesc],
    ) -> L2TaskId:
        """
        Submit a lookup and lock task to look up and lock a batch of objects
        by the given keys.

        Deprecated in favour of the 2D pair
        (:meth:`submit_lookup_and_lock_2d_task` /
        :meth:`query_lookup_and_lock_2d_result`). The prefetch controller no
        longer calls it. Adapters keep implementing it. It is frozen as is.

        Args:
            keys (list[ObjectKey]): the list of keys to be looked up and locked.
            group_layout_descs (dict[int, MemoryLayoutDesc]): maps
                object_group_id to that group's memory layout. This is an
                advisory hint; most adapters ignore it. The P2P adapter
                forwards it to the peer cache server.

        Returns:
            L2TaskId: the task id of the submitted lookup and lock task.
        """
        pass

    @abstractmethod
    @deprecated_interface("query_lookup_and_lock_2d_result")
    def query_lookup_and_lock_result(self, task_id: L2TaskId) -> Bitmap | None:
        """
        Non-blockingly query the result of a lookup and lock task by its task id.
        The result is a bitmap indicating the success or failure of each key-object
        pair in the task.

        For a single task id, this function will ONLY return a non-None value ONCE.
        (Which means this function is not idempotent)

        Deprecated in favour of the 2D pair
        (:meth:`submit_lookup_and_lock_2d_task` /
        :meth:`query_lookup_and_lock_2d_result`). The prefetch controller no
        longer calls it. Adapters keep implementing it. It is frozen as is.

        Args:
            task_id (L2TaskId): the task id of the lookup and lock task.

        Returns:
            Optional[Bitmap]: a bitmap indicating the success or failure of each
            key-object pair in the task. 1 means successful, and 0 means failed.
            None is returned when the lookup and lock task is not completed.
        """
        pass

    def submit_lookup_and_lock_2d_task(
        self,
        key_groups: list[GroupedObjectKeys],
        skip: list[Bitmap] | None = None,
    ) -> L2TaskId:
        """
        Submit a task that looks up and locks the objects of a request, given
        as the request's rows.

        Non-blocking and thread-safe.

        Args:
            key_groups (list[GroupedObjectKeys]): the rows of the request, as
                they are. Each row carries its own memory layout.
            skip (list[Bitmap] | None): parallel to ``key_groups``, one bitmap
                per row. Bit ``i`` of a row's bitmap refers to that row's
                ``keys[i]``. A set bit means the caller does not need that
                cell. ``None`` means skip nothing. This is a hint: the
                adapter may still look up and lock a skipped cell.

        Returns:
            L2TaskId: the task id, to pass to
            :meth:`query_lookup_and_lock_2d_result`.
        """
        keys = [key for row in key_groups for key in row.keys]
        group_layout_descs = {
            row.object_group_id: row.layout_desc for row in key_groups
        }
        return self.submit_lookup_and_lock_task(keys, group_layout_descs)

    def query_lookup_and_lock_2d_result(
        self,
        task_id: L2TaskId,
        key_groups: list[GroupedObjectKeys] | None = None,
    ) -> list[Bitmap] | None:
        """
        Query the result of a task submitted with
        :meth:`submit_lookup_and_lock_2d_task`.

        Non-blocking and thread-safe. For a single task id, this function
        returns a non-None value only once.

        The result is the truth about locks: a set bit always means this
        adapter holds a lock on that cell, also when the cell was marked in
        ``skip``. The caller must release every set bit it does not load
        from, with :meth:`submit_unlock`.

        Args:
            task_id (L2TaskId): the task id returned by
                :meth:`submit_lookup_and_lock_2d_task`.
            key_groups (list[GroupedObjectKeys] | None): TRANSITIONAL, will be
                removed in the future. Must be the same rows the task was
                submitted with. The prefetch controller always passes it.

        Returns:
            list[Bitmap] | None: one bitmap per submitted row, in row order.
            Bit ``i`` of a row's bitmap refers to that row's ``keys[i]``,
            skipped cells included. 1 means found and locked, 0 means not.
            None is returned when the task is not completed.

        Raises:
            ValueError: if ``key_groups`` is None or does not match the
                submitted rows.
        """
        if key_groups is None:
            raise ValueError(
                "query_lookup_and_lock_2d_result needs the key_groups the "
                "task was submitted with"
            )
        flat_result = self.query_lookup_and_lock_result(task_id)
        if flat_result is None:
            return None
        row_lengths = [len(row.keys) for row in key_groups]
        if len(flat_result) != sum(row_lengths):
            raise ValueError(
                f"Lookup result has {len(flat_result)} bits, but key_groups "
                f"has {sum(row_lengths)} keys"
            )
        rows = [Bitmap(length) for length in row_lengths]
        row_idx = 0
        row_start = 0
        # Set bits come in ascending order, so the row cursor only advances.
        for idx in flat_result.get_indices_list():
            while idx >= row_start + row_lengths[row_idx]:
                row_start += row_lengths[row_idx]
                row_idx += 1
            rows[row_idx].set(idx - row_start)
        return rows

    @abstractmethod
    def submit_unlock(
        self,
        keys: list[ObjectKey],
    ) -> None:
        """
        Submit an unlock task to unlock a batch of objects by the given keys.

        Args:
            keys (list[ObjectKey]): the list of keys to be unlocked.

        Note:
            This function does not return any task id, meaning that the caller
            assumes the unlock operation will be eventually successful, and will
            NEVER retry.
            Therefore, the implementation MUST make sure that the unlock operation
            is successful (i.e., have error handling and retry mechanism if needed).
        """
        pass

    #####################
    # Load Interface
    ######################

    @abstractmethod
    def submit_load_task(
        self,
        keys: list[ObjectKey],
        objects: list[MemoryObj],
    ) -> L2TaskId:
        """
        Submit a load task to load a batch of objects by the given keys. The load
        operation is not guaranteed to succeed, and the caller should check the
        return value.

        Args:
            keys (list[ObjectKey]): the list of keys to be loaded.
            objects (list[MemoryObj]): the list of memory objects as the load buffer.
                The L2 adapter will write the loaded data to the memory buffer provided
                by the caller. The caller is responsible for managing the lifecycle of
                the memory objects, and should make sure that the memory buffer is valid
                until the load task is completed.
                The length of the objects list should be the same as the length of the
                keys list.

        Returns:
            L2TaskId: the task id of the submitted load task.
        """
        pass

    @abstractmethod
    def query_load_result(self, task_id: L2TaskId) -> Bitmap | None:
        """
        Non-blockingly query the result of a load task by its task id. The result
        is a bitmap indicating the success or failure of each key-object pair in
        the task.

        For a single task id, this function will ONLY return a non-None value ONCE.
        (Which means this function is not idempotent)

        Args:
            task_id (L2TaskId): the task id of the load task.

        Returns:
            Optional[Bitmap]: a bitmap indicating the success or failure of each
            key-object pair in the task. 1 means successful, and 0 means failed.
            None is returned when the load task is not completed.
        """
        pass

    #####################
    # Memory Tags Interface
    #####################

    @abstractmethod
    def get_memory_tags(self) -> MemoryTags:
        """
        Return the memory tags of the medium this adapter stores bytes in.

        Returns:
            MemoryTags: the adapter's segment and residency. ``REMOTE`` when
            the bytes live off this host or in a domain shared with other
            hosts.
        """
        pass

    #####################
    # Listener Interface
    #####################

    def register_listener(self, listener: L2AdapterListener) -> None:
        """Register a listener to receive L2 adapter events."""
        self._listeners.append(listener)

    def set_backend_identity(self, name: str, shared: bool = False) -> None:
        """Set the identity used to tag this adapter's cache events.

        Called by the storage manager right after construction (initial
        and runtime-added adapters alike).

        Args:
            name: The registered adapter type name (e.g. ``"fs"``;
                non-empty).
            shared: Whether the adapter mounts a fleet-shared pool (see
                ``L2AdapterConfigBase.shared``).

        Raises:
            ValueError: If ``name`` is empty.
        """
        if not name:
            raise ValueError("backend name must be non-empty")
        self._backend_name = name
        self._shared = shared

    def submit_touch(self, keys: list[ObjectKey]) -> None:
        """Mark ``keys`` accessed for eviction without moving any bytes.

        Args:
            keys: The object keys to mark as accessed.
        """
        self._notify_keys_accessed(keys)

    def _notify_keys_stored(self, keys: list[ObjectKey], sizes: list[int]) -> None:
        """Update byte accounting and notify listeners that ``keys`` were
        stored. ``sizes[i]`` is the byte size of ``keys[i]``.

        Accounting is held under ``_usage_lock``; listener callbacks fire
        outside the lock so a slow listener cannot stall further notifies.
        """
        self._record_stored_bytes(keys, sizes)
        with self._deletes_changed:
            for key in keys:
                self._delete_of.pop(key, None)
        self._publish_keys_stored(keys, sizes)

    def _record_stored_bytes(self, keys: list[ObjectKey], sizes: list[int]) -> None:
        """Charge bytes to total usage and to each cache salt."""
        # Aggregate per-salt deltas before touching
        # ``_bytes_by_cache_salt`` — one dict read/write per unique
        # salt instead of one per key. This matters when the registry is
        # large (10k+ salts) and keys/sizes are bulky.
        delta: dict[str, int] = {}
        total_delta = 0
        for key, size in zip(keys, sizes, strict=True):
            delta[key.cache_salt] = delta.get(key.cache_salt, 0) + size
            total_delta += size

        with self._usage_lock:
            self._total_bytes_used += total_delta
            for salt, d in delta.items():
                self._bytes_by_cache_salt[salt] = (
                    self._bytes_by_cache_salt.get(salt, 0) + d
                )

    def _publish_keys_stored(self, keys: list[ObjectKey], sizes: list[int]) -> None:
        """Publish store notifications after byte accounting has been updated."""
        for listener in self._listeners:
            listener.on_l2_keys_stored(keys, sizes)
        self._event_bus.publish(
            Event(
                event_type=EventType.L2_KEYS_STORED,
                metadata={
                    "keys": keys,
                    "sizes": sizes,
                    "backend": self._backend_name,
                    "shared": self._shared,
                },
            )
        )

    def _notify_keys_accessed(self, keys: list[ObjectKey]) -> None:
        # ``_notify_keys_accessed`` carries no byte impact — only LRU
        # bookkeeping cares about it, so no accounting is needed here.
        for listener in self._listeners:
            listener.on_l2_keys_accessed(keys)
        self._event_bus.publish(
            Event(
                event_type=EventType.L2_KEYS_ACCESSED,
                metadata={
                    "keys": keys,
                    "backend": self._backend_name,
                    "shared": self._shared,
                },
            )
        )

    def _notify_keys_deleted(self, keys: list[ObjectKey], sizes: list[int]) -> None:
        """Update byte accounting and notify listeners that ``keys`` were
        deleted. ``sizes[i]`` is the byte size of ``keys[i]`` (typically
        the same value the adapter passed to ``_notify_keys_stored``).

        Per-cache_salt buckets that drop to zero are removed so the
        ``bytes_by_cache_salt`` snapshot in ``AdapterUsage`` stays compact.

        Counters are clamped at zero — a delete that would drive
        ``_total_bytes_used`` negative indicates an accounting bug in the
        caller (size mismatch, double-delete, etc.). Without the clamp the
        sentinel ``usage_fraction == -1`` would silently disable eviction
        forever; with it we log a warning and recover.
        """
        self._record_deleted_bytes(keys, sizes)
        self._publish_keys_deleted(keys)

    def _record_deleted_bytes(self, keys: list[ObjectKey], sizes: list[int]) -> None:
        """Take bytes off the total usage and off each cache salt."""
        # Same batching rationale as ``_record_stored_bytes`` — aggregate
        # per-salt deltas first so the hot path does one dict read/write
        # per unique salt, not per key.
        delta: dict[str, int] = {}
        total_delta = 0
        for key, size in zip(keys, sizes, strict=True):
            delta[key.cache_salt] = delta.get(key.cache_salt, 0) + size
            total_delta += size

        with self._usage_lock:
            self._total_bytes_used -= total_delta
            if self._total_bytes_used < 0:
                logger.warning(
                    "L2 adapter byte accounting underflow: "
                    "_total_bytes_used dropped to %d after deleting %d "
                    "keys (total size %d). Clamping to 0; this indicates "
                    "an accounting bug (double-delete or size mismatch) "
                    "in the adapter.",
                    self._total_bytes_used,
                    len(keys),
                    total_delta,
                )
                self._total_bytes_used = 0
            for salt, d in delta.items():
                new_total = self._bytes_by_cache_salt.get(salt, 0) - d
                if new_total <= 0:
                    self._bytes_by_cache_salt.pop(salt, None)
                else:
                    self._bytes_by_cache_salt[salt] = new_total

    def _publish_keys_deleted(self, keys: list[ObjectKey]) -> None:
        """Publish delete notifications after byte accounting has been updated."""
        for listener in self._listeners:
            listener.on_l2_keys_deleted(keys)
        self._event_bus.publish(
            Event(
                event_type=EventType.L2_KEYS_DELETED,
                metadata={
                    "keys": keys,
                    "backend": self._backend_name,
                    "shared": self._shared,
                },
            )
        )

    def _submit_delete(
        self,
        execute: Callable[
            [list[ObjectKey]],
            Coroutine[object, object, tuple[list[ObjectKey], list[int]]],
        ],
        keys: list[ObjectKey],
        loop: asyncio.AbstractEventLoop,
    ) -> None:
        """Start ``execute(keys)`` on the adapter's event loop and return.

        Keys whose deletion is still running are left out, unless they have
        been stored again since it was submitted. The eviction policy offers a
        key until it hears that the key is gone, and a late duplicate could
        remove a key that has been stored anew.

        Args:
            execute: The adapter's delete coroutine. It returns the removed
                keys and their sizes.
            keys: The keys to delete.
            loop: The adapter's event loop.
        """
        delete = object()
        with self._deletes_changed:
            keys = [key for key in keys if key not in self._delete_of]
            if not keys:
                return
            self._running_deletes.add(delete)
            self._delete_of.update(dict.fromkeys(keys, delete))

        try:
            fut = asyncio.run_coroutine_threadsafe(execute(keys), loop)
        except Exception as e:
            logger.warning("%s delete failed: %s", type(self).__name__, e)
            self._forget_delete(delete, keys)
            return
        fut.add_done_callback(functools.partial(self._on_delete_done, delete, keys))

    def _on_delete_done(
        self,
        delete: object,
        keys: list[ObjectKey],
        fut: Future[tuple[list[ObjectKey], list[int]]],
    ) -> None:
        """Done callback for a delete submitted to the adapter's event loop.

        Reports the keys the deletion removed, so ``delete()`` can return as
        soon as the deletion is submitted. The bytes of a key that was stored
        again meanwhile are taken off, but the key is not reported as deleted,
        because it is there. The keys can be submitted again after that, also
        when the deletion failed.

        Args:
            delete: The deletion, as registered by ``_submit_delete``.
            keys: The keys that were submitted.
            fut: Future of the adapter's delete coroutine, resolving to the
                removed keys and their sizes.
        """
        try:
            if fut.cancelled():
                return
            try:
                deleted_keys, deleted_sizes = fut.result()
            except Exception as e:
                logger.warning("%s delete failed: %s", type(self).__name__, e)
                return
            with self._deletes_changed:
                gone = [k for k in deleted_keys if self._delete_of.get(k) is delete]
            if deleted_keys:
                self._record_deleted_bytes(deleted_keys, deleted_sizes)
            if gone:
                self._publish_keys_deleted(gone)
        finally:
            self._forget_delete(delete, keys)

    def _forget_delete(self, delete: object, keys: list[ObjectKey]) -> None:
        """Drop a deletion that has ended, and wake ``_wait_for_deletes``."""
        with self._deletes_changed:
            self._running_deletes.discard(delete)
            for key in keys:
                if self._delete_of.get(key) is delete:
                    del self._delete_of[key]
            self._deletes_changed.notify_all()

    def _restore_sizes(
        self, key_sizes: dict[ObjectKey, int], sizes: dict[ObjectKey, int]
    ) -> None:
        """Put back the size entries of keys whose deletion failed.

        An adapter that tells new keys by its size entries takes the entries
        out before it deletes, so that a store that ends meanwhile counts as
        new. If such a key was stored again and its deletion failed, its bytes
        are charged twice, and the old ones come off here.

        Args:
            key_sizes: The adapter's size entries; the caller holds their lock.
            sizes: The entries taken out for keys that were not deleted.
        """
        stored_again = [key for key in sizes if key in key_sizes]
        if stored_again:
            self._record_deleted_bytes(stored_again, [sizes[k] for k in stored_again])
        for key, size in sizes.items():
            key_sizes.setdefault(key, size)

    def _has_running_deletes(self) -> bool:
        """Whether a deletion submitted by ``delete()`` is still running.

        Until it ends, ``get_usage()`` includes the bytes it is about to free.
        """
        with self._deletes_changed:
            return bool(self._running_deletes)

    def _wait_for_deletes(self, timeout: float) -> bool:
        """Wait until the submitted deletions have ended and are reported.

        Args:
            timeout: Maximum seconds to wait.

        Returns:
            ``False`` if one is still running after ``timeout``.
        """
        with self._deletes_changed:
            return self._deletes_changed.wait_for(
                lambda: not self._running_deletes, timeout
            )

    #####################
    # Eviction Interface
    #####################

    @property
    def supports_global_eviction(self) -> bool:
        """Whether this adapter supports **aggregate** (global) usage-driven
        eviction.

        ``True`` when the adapter declared a positive
        ``max_capacity_bytes`` at construction time. Adapters that don't
        track or cap aggregate byte usage (e.g. the FS adapter, which
        assumes unbounded disk) pass ``0`` and return ``False``. The
        storage manager skips creating an ``L2AdapterEvictionState``
        with a global policy for these adapters even if an
        ``eviction_config`` is otherwise present.

        Per-cache_salt eviction policies (e.g. quota-based) are
        orthogonal to this flag — they can operate on the per-bucket
        byte counts regardless of whether aggregate capacity is
        declared.
        """
        return self._max_capacity_bytes > 0

    def delete(self, keys: list[ObjectKey]) -> None:
        """
        Delete a batch of objects from L2 storage.

        Synchronous, non-blocking, submit-only function that submits a
        delete request. Deletion is best-effort and whether the keys are
        deleted is indicated by cache events.

        Args:
            keys (list[ObjectKey]): The keys of the objects to delete.

        Note:
            Implementations should fire on_l2_keys_deleted on registered
            L2AdapterListeners once the deletion completes.

            The default implementation is a no-op. Subclasses that support
            eviction should override this method.
        """
        return None

    def list_l2_keys(
        self,
        model_name: str | None = None,
        page_size: int = 500,
        cursor: str | None = None,
    ) -> KeyListPage:
        """List keys currently resident in this adapter, paginated.

        Args:
            model_name: if set, restrict to keys with this
                ``ObjectKey.model_name``.
            page_size: maximum entries to return in this page.
            cursor: opaque cursor from the previous page; ``None`` on
                the first call.

        Raises:
            NotImplementedError: the adapter does not support listing.
            ValueError: ``page_size`` is non-positive or ``cursor`` is
                malformed.
        """
        raise NotImplementedError(
            f"{type(self).__name__} does not implement list_l2_keys"
        )

    def get_usage(self) -> AdapterUsage:
        """
        Return the current L2 storage utilization as an ``AdapterUsage``.

        The default implementation returns the totals maintained by the
        base class via ``_notify_keys_stored`` / ``_notify_keys_deleted``,
        so adapters that pass their stored sizes through those helpers do
        not need to override this method.

        ``AdapterUsage.usage_fraction`` returns ``-1.0`` when
        ``max_capacity_bytes <= 0`` — the legacy "no eviction signal"
        sentinel — so eviction-controller callers can keep the same
        ``< 0`` short-circuit they had with the old tuple API.
        """
        with self._usage_lock:
            per_salt_snapshot = {
                k: v for k, v in self._bytes_by_cache_salt.items() if v > 0
            }
            return AdapterUsage(
                total_bytes_used=self._total_bytes_used,
                total_capacity_bytes=self._max_capacity_bytes,
                # Wrap in a read-only view so callers can't mutate the
                # snapshot. The underlying dict is a fresh copy so the
                # view is fully detached from the adapter's live state.
                bytes_by_cache_salt=MappingProxyType(per_salt_snapshot),
            )

    #####################
    # Cleanup Interface
    #####################

    @abstractmethod
    def close(self) -> None:
        """
        Close the L2 adapter and release all the resources. After calling this function,
        the L2 adapter should not be used anymore.
        """
        pass

    #####################
    # Status Interface
    #####################

    def report_status(self) -> dict:
        """
        Return a status dict for this adapter.

        Must include at least ``is_healthy: bool``.
        Subclasses should override this with adapter-specific metrics.
        """
        return {
            "is_healthy": True,
            "extra_warning": "report_status is not implemented and runs default impl",
        }
