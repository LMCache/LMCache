# SPDX-License-Identifier: Apache-2.0
"""
SerdeL2AdapterWrapper: wraps an inner L2 adapter with a SerdeProcessor
so controllers see a plain ``L2AdapterInterface`` while data is
transparently serialized on store and deserialized on load.

Threading: the wrapper owns an internal poll thread that reacts to
inner-adapter and serde event notifiers and chains

    store : caller → serialize → inner.store            → signal store_efd
    load  : caller → inner.load → deserialize           → signal load_efd

Lookup / unlock / delete / eviction pass straight through to the inner
adapter (no serde transform involved).

Temp buffer lifecycle: temp byte buffers come from the injected
``L1Manager`` so the extra memory shows up in L1 accounting just like
the non-serde path's temporary KV buffers. For a store, the temp holds
serialized bytes; for a load, the temp catches the bytes L2 reads
before deserialize copies them into the caller-provided KV buffer.

Failure policy: all-or-nothing per submit. A partial temp-alloc
failure fails the whole task (``success=False`` for store, all-zeros
bitmap for load). This preserves the coarse-grained success semantic
of ``L2AdapterInterface`` and means the caller's lock / lifecycle
invariants don't need to change.

Object group kinds: when a kind resolver is configured and the serde opts in
(``SerdeProcessor.requires_object_group_kind``), each task resolves its
keys' object group kinds once, at submission, and pins them until the task
finishes. The serde reads the pinned kinds while it encodes / decodes
asynchronously, so a worker unregistering mid-task cannot flip a recurrent
group to "unknown" between submission and decode. A task whose keys have no
registered kind at submission fails (store) or misses (load). Serdes that do
not opt in never see kinds, so their tasks run even after the model's last
worker unregistered (e.g. writes the store controller had queued).
"""

# Future
from __future__ import annotations

# Standard
from dataclasses import dataclass, field
import enum
import select
import threading

# First Party
from lmcache.lmcache_native import Bitmap
from lmcache.v1.common.attn_window import GroupKind
from lmcache.v1.common.logging import init_logger
from lmcache.v1.distributed.api import (
    GroupedObjectKeys,
    KeyListPage,
    MemoryLayoutDesc,
    MemoryTags,
    ObjectKey,
)
from lmcache.v1.distributed.error import L1Error
from lmcache.v1.distributed.internal_api import (
    L1ManagerInterface,
    L2AdapterListener,
    L2StoreResult,
)
from lmcache.v1.distributed.l2_adapters.base import (
    AdapterUsage,
    L2AdapterInterface,
    L2TaskId,
)
from lmcache.v1.distributed.serde import (
    ObjectGroupKindResolver,
    SerdeProcessor,
    SerdeTaskId,
    make_temp_key,
    serialized_layout_desc,
)
from lmcache.v1.memory_management import MemoryObj
from lmcache.v1.platform import consume_fd, create_event_notifier

logger = init_logger(__name__)

_POLL_TIMEOUT_MS = 500

# L1 write tag for the wrapper's temp buffers. Temp keys are unique per task,
# so no two reservations ever share a key; the tag documents the owner.
_L1_WRITE_TAG = "serde_wrapper"

_ObjectGroup = tuple[str, int, int]
"""``(model_name, kv_rank, object_group_id)``: the key fields an object
group's kind depends on (see ``ObjectGroupKindResolver``)."""


def _object_group_of(key: ObjectKey) -> _ObjectGroup:
    return (key.model_name, key.kv_rank, key.object_group_id)


class _GroupKindPins:
    """Object group kinds captured at task submission, held until the task ends.

    Several in-flight tasks may share a group, so each pin is reference
    counted. Thread-safe: tasks are submitted from controller threads while
    the serde resolves kinds from its own worker threads.

    Args:
        resolver: The live resolver, consulted only when a task pins.
    """

    def __init__(self, resolver: ObjectGroupKindResolver) -> None:
        self._resolver = resolver
        self._lock = threading.Lock()
        self._pins: dict[_ObjectGroup, tuple[GroupKind, int]] = {}

    def pin(self, keys: list[ObjectKey]) -> list[_ObjectGroup] | None:
        """Resolve and pin the kinds of ``keys``' object groups.

        Args:
            keys: Keys of one task.

        Returns:
            The pinned groups, to hand back to :meth:`unpin`; ``None`` (and
            nothing pinned) when a group has no registered kind, or when its
            kind differs from the one an in-flight task pinned (the model was
            re-registered with a different layout mid-flight).
        """
        first_key = {_object_group_of(k): k for k in keys}
        # Resolve outside our lock: the resolver takes the registry's lock.
        kinds = {group: self._resolver(key) for group, key in first_key.items()}
        with self._lock:
            for group, kind in kinds.items():
                pinned = self._pins.get(group)
                if kind is None or (pinned is not None and pinned[0] != kind):
                    return None
            for group, kind in kinds.items():
                assert kind is not None
                count = self._pins[group][1] if group in self._pins else 0
                self._pins[group] = (kind, count + 1)
        return list(kinds)

    def unpin(self, groups: list[_ObjectGroup]) -> None:
        """Release the pins a successful :meth:`pin` returned."""
        with self._lock:
            for group in groups:
                kind, count = self._pins[group]
                if count == 1:
                    del self._pins[group]
                else:
                    self._pins[group] = (kind, count - 1)

    def resolve(self, key: ObjectKey) -> GroupKind | None:
        """Return the pinned kind of ``key``'s group; ``None`` if unpinned."""
        with self._lock:
            pinned = self._pins.get(_object_group_of(key))
        return pinned[0] if pinned is not None else None


class _StorePhase(enum.Enum):
    SERIALIZE = enum.auto()
    INNER_STORE = enum.auto()


@dataclass
class _StoreTaskState:
    wrapped_id: L2TaskId
    keys: list[ObjectKey]
    temp_keys: list[ObjectKey]
    temp_objs: list[MemoryObj]
    phase: _StorePhase
    """SERIALIZE while temps are write-locked; INNER_STORE after the
    serialize→store transition. Only read on shutdown to pick the right
    lock-release path; assignment is done under ``self._lock``."""


@dataclass
class _LoadTaskState:
    wrapped_id: L2TaskId
    keys: list[ObjectKey]
    dst_objs: list[MemoryObj]
    temp_keys: list[ObjectKey]
    temp_objs: list[MemoryObj]
    load_bitmap: Bitmap = field(default_factory=lambda: Bitmap(0))
    """Inner adapter's per-key load bitmap; populated in
    ``_drain_inner_load`` before the task transitions to the deserialize
    stage. ``Bitmap(0)`` means "not populated yet" — by the time
    ``_drain_deserialize`` reads it, this placeholder has been
    overwritten with the real bitmap."""


class SerdeL2AdapterWrapper(L2AdapterInterface):
    """L2 adapter that adds transparent serde on top of an inner adapter.

    Args:
        inner: The wrapped L2 adapter doing the actual storage.
        serde: The SerdeProcessor used to (de)serialize KV data.
        l1_manager: L1 manager used to allocate temp byte buffers.
        object_group_kind_resolver: Maps an object key to its object group's
            kind, so codecs can tell recurrent state from attention KV. Used
            only when ``serde.requires_object_group_kind``; then it is
            consulted once per task at submission (see the module
            docstring). ``None`` treats every object as attention KV.
    """

    def __init__(
        self,
        inner: L2AdapterInterface,
        serde: SerdeProcessor,
        l1_manager: L1ManagerInterface,
        object_group_kind_resolver: ObjectGroupKindResolver | None = None,
    ) -> None:
        super().__init__()
        self._inner = inner
        self._serde = serde
        self._l1_manager = l1_manager
        self._kind_pins: _GroupKindPins | None = None
        if object_group_kind_resolver is not None and serde.requires_object_group_kind:
            self._kind_pins = _GroupKindPins(object_group_kind_resolver)
            serde.set_object_group_kind_resolver(self._kind_pins.resolve)
        # Wrapped task id -> object groups it pinned; store and load ids
        # share one counter, so one map serves both.
        self._task_pins: dict[L2TaskId, list[_ObjectGroup]] = {}

        # Our own notifiers for store/load completion. Lookup passes the
        # inner adapter's fd straight through (no chaining needed there).
        self._store_efd = create_event_notifier()
        self._load_efd = create_event_notifier()

        # Task-id space separate from inner's. Reverse maps let the
        # internal thread pair inner / serde completions back to our
        # wrapped task id.
        self._lock = threading.Lock()
        self._next_task_id: L2TaskId = 0
        self._store_tasks: dict[L2TaskId, _StoreTaskState] = {}
        self._load_tasks: dict[L2TaskId, _LoadTaskState] = {}
        self._serde_to_store: dict[SerdeTaskId, L2TaskId] = {}
        self._inner_to_store: dict[L2TaskId, L2TaskId] = {}
        self._inner_to_load: dict[L2TaskId, L2TaskId] = {}
        self._serde_to_load: dict[SerdeTaskId, L2TaskId] = {}

        # User-visible completion queues (drained by controller polls).
        self._completed_store: dict[L2TaskId, L2StoreResult] = {}
        self._completed_load: dict[L2TaskId, Bitmap] = {}

        self._stop_flag = threading.Event()
        self._thread = threading.Thread(
            target=self._loop,
            name="serde-l2-wrapper",
            daemon=True,
        )
        self._thread.start()

    # ------------------------------------------------------------------
    # Event fds
    # ------------------------------------------------------------------

    def get_store_event_fd(self) -> int:
        return self._store_efd.fileno()

    def get_load_event_fd(self) -> int:
        return self._load_efd.fileno()

    def get_lookup_and_lock_event_fd(self) -> int:
        # Lookup doesn't touch serde; passing through the inner adapter's
        # fd avoids a useless thread-hop per lookup.
        return self._inner.get_lookup_and_lock_event_fd()

    # ------------------------------------------------------------------
    # Store
    # ------------------------------------------------------------------

    def submit_store_task(
        self,
        keys: list[ObjectKey],
        objects: list[MemoryObj],
    ) -> L2TaskId:
        """Submit a wrapped store (serialize → inner.store).

        All-or-nothing: if a key's object group kind is unknown, temp
        sizing raises (e.g. a layout the codec does not support), temp
        alloc fails for any key, or serialize submission raises, the whole
        task is marked failed and the caller's next
        ``pop_completed_store_tasks`` call sees it.
        """
        with self._lock:
            wrapped_id = self._next_task_id
            self._next_task_id += 1

        if not self._pin_group_kinds(wrapped_id, keys):
            logger.warning(
                "Serde wrapper: object group kind unknown for store task %d "
                "(model unregistered or re-registered mid-flight); failing it",
                wrapped_id,
            )
            self._finalize_store(wrapped_id, success=False)
            return wrapped_id

        # From here on the task holds pins: every exit must finalize it.
        try:
            temp_keys, temp_objs = self._alloc_temp_buffers(keys, objects)
        except Exception:
            logger.exception(
                "Serde wrapper: sizing temp buffers raised for store task %d",
                wrapped_id,
            )
            self._finalize_store(wrapped_id, success=False)
            return wrapped_id
        if temp_objs is None:
            logger.warning(
                "Serde wrapper: temp alloc failed for store task %d",
                wrapped_id,
            )
            self._finalize_store(wrapped_id, success=False)
            return wrapped_id

        # Hold the wrapper lock across submit + reverse-map registration
        # so the internal drain thread cannot observe a half-state where
        # the serde already signaled completion but ``_serde_to_store``
        # has no entry — which would leave the wrapped task hanging.
        state = _StoreTaskState(
            wrapped_id=wrapped_id,
            keys=list(keys),
            temp_keys=temp_keys,
            temp_objs=temp_objs,
            phase=_StorePhase.SERIALIZE,
        )
        try:
            with self._lock:
                self._store_tasks[wrapped_id] = state
                serde_task_id = self._serde.submit_serialize(
                    objects, temp_objs, state.keys
                )
                self._serde_to_store[serde_task_id] = wrapped_id
        except Exception:
            logger.exception(
                "Serde wrapper: submit_serialize raised for store task %d",
                wrapped_id,
            )
            with self._lock:
                self._store_tasks.pop(wrapped_id, None)
            self._release_write_temps(temp_keys)
            self._finalize_store(wrapped_id, success=False)
            return wrapped_id
        return wrapped_id

    def pop_completed_store_tasks(self) -> dict[L2TaskId, L2StoreResult]:
        with self._lock:
            result = self._completed_store
            self._completed_store = {}
        return result

    # ------------------------------------------------------------------
    # Lookup / unlock (pure delegation)
    # ------------------------------------------------------------------

    def submit_lookup_and_lock_task(
        self, keys: list[ObjectKey], group_layout_descs: dict[int, MemoryLayoutDesc]
    ) -> L2TaskId:
        return self._inner.submit_lookup_and_lock_task(keys, group_layout_descs)

    def query_lookup_and_lock_result(self, task_id: L2TaskId) -> Bitmap | None:
        return self._inner.query_lookup_and_lock_result(task_id)

    def submit_lookup_and_lock_2d_task(
        self,
        key_groups: list[GroupedObjectKeys],
        skip: list[Bitmap] | None = None,
    ) -> L2TaskId:
        return self._inner.submit_lookup_and_lock_2d_task(key_groups, skip)

    def query_lookup_and_lock_2d_result(
        self,
        task_id: L2TaskId,
        key_groups: list[GroupedObjectKeys] | None = None,
    ) -> list[Bitmap] | None:
        return self._inner.query_lookup_and_lock_2d_result(task_id, key_groups)

    def submit_unlock(self, keys: list[ObjectKey]) -> None:
        self._inner.submit_unlock(keys)

    def submit_touch(self, keys: list[ObjectKey]) -> None:
        self._inner.submit_touch(keys)

    # ------------------------------------------------------------------
    # Load
    # ------------------------------------------------------------------

    def submit_load_task(
        self,
        keys: list[ObjectKey],
        objects: list[MemoryObj],
    ) -> L2TaskId:
        """Submit a wrapped load (inner.load → deserialize).

        All-or-nothing: if a key's object group kind is unknown, temp
        sizing raises, or temp alloc or inner submission fails, the caller
        gets an all-zeros bitmap on next ``query_load_result``.
        """
        with self._lock:
            wrapped_id = self._next_task_id
            self._next_task_id += 1

        if not self._pin_group_kinds(wrapped_id, keys):
            logger.warning(
                "Serde wrapper: object group kind unknown for load task %d "
                "(model unregistered or re-registered mid-flight); reporting a miss",
                wrapped_id,
            )
            self._finalize_load(wrapped_id, Bitmap(len(keys)))
            return wrapped_id

        # From here on the task holds pins: every exit must finalize it.
        try:
            temp_keys, temp_objs = self._alloc_temp_buffers(keys, objects)
        except Exception:
            logger.exception(
                "Serde wrapper: sizing temp buffers raised for load task %d",
                wrapped_id,
            )
            self._finalize_load(wrapped_id, Bitmap(len(keys)))
            return wrapped_id
        if temp_objs is None:
            logger.warning(
                "Serde wrapper: temp alloc failed for load task %d",
                wrapped_id,
            )
            self._finalize_load(wrapped_id, Bitmap(len(keys)))
            return wrapped_id

        # Hold the wrapper lock across submit + reverse-map registration
        # so the internal drain thread cannot observe a half-state where
        # the inner already signaled completion but ``_inner_to_load``
        # has no entry.
        state = _LoadTaskState(
            wrapped_id=wrapped_id,
            keys=list(keys),
            dst_objs=list(objects),
            temp_keys=temp_keys,
            temp_objs=temp_objs,
        )
        try:
            with self._lock:
                self._load_tasks[wrapped_id] = state
                inner_task_id = self._inner.submit_load_task(keys, temp_objs)
                self._inner_to_load[inner_task_id] = wrapped_id
        except Exception:
            logger.exception(
                "Serde wrapper: inner.submit_load_task raised for task %d",
                wrapped_id,
            )
            with self._lock:
                self._load_tasks.pop(wrapped_id, None)
            self._release_write_temps(temp_keys)
            self._finalize_load(wrapped_id, Bitmap(len(keys)))
            return wrapped_id
        return wrapped_id

    def query_load_result(self, task_id: L2TaskId) -> Bitmap | None:
        with self._lock:
            return self._completed_load.pop(task_id, None)

    # ------------------------------------------------------------------
    # Eviction / metadata / listeners (delegate to inner)
    # ------------------------------------------------------------------

    @property
    def inner_adapter(self) -> L2AdapterInterface:
        """Return the wrapped L2 adapter."""
        return self._inner

    @property
    def supports_global_eviction(self) -> bool:
        return self._inner.supports_global_eviction

    def get_usage(self) -> AdapterUsage:
        return self._inner.get_usage()

    def delete(self, keys: list[ObjectKey]) -> None:
        self._inner.delete(keys)

    def list_l2_keys(
        self,
        model_name: str | None = None,
        page_size: int = 500,
        cursor: str | None = None,
    ) -> KeyListPage:
        return self._inner.list_l2_keys(
            model_name=model_name,
            page_size=page_size,
            cursor=cursor,
        )

    def register_listener(self, listener: L2AdapterListener) -> None:
        # Listeners track what's actually stored — which is inner's job.
        self._inner.register_listener(listener)

    def set_backend_identity(self, name: str, shared: bool = False) -> None:
        """Forward the event-tagging identity to the inner adapter (which
        owns the listener-notify funnel that tags cache events)."""
        self._inner.set_backend_identity(name, shared)

    def report_status(self) -> dict:
        inner_status = self._inner.report_status()
        return {**inner_status, "serde_wrapped": True}

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def get_memory_tags(self) -> MemoryTags:
        """Return the inner adapter's memory tags."""
        return self._inner.get_memory_tags()

    def close(self) -> None:
        self._stop_flag.set()
        self._thread.join()

        # Shut down the inner adapter and serde processor BEFORE
        # releasing temp buffers. Both ``close()`` calls block until
        # their in-flight reads / writes against the temp MemoryObjs
        # finish; releasing the temps first would let L1 reclaim memory
        # that the inner adapter or serde thread pool is still touching
        # (use-after-free).
        self._inner.close()
        self._serde.close()

        # Now safe to release leftover temp buffers. Store tasks in
        # SERIALIZE phase hold write locks on their temps; tasks in
        # INNER_STORE phase hold read locks (transitioned after
        # serialize). Load tasks always hold write locks.
        with self._lock:
            write_locked: list[ObjectKey] = []
            read_locked: list[ObjectKey] = []
            for s in self._store_tasks.values():
                if s.phase is _StorePhase.SERIALIZE:
                    write_locked.extend(s.temp_keys)
                else:
                    read_locked.extend(s.temp_keys)
            for load in self._load_tasks.values():
                write_locked.extend(load.temp_keys)
            self._store_tasks.clear()
            self._load_tasks.clear()
            self._serde_to_store.clear()
            self._inner_to_store.clear()
            self._inner_to_load.clear()
            self._serde_to_load.clear()

        if write_locked:
            try:
                self._l1_manager.finish_write_and_delete(
                    write_locked, tag=_L1_WRITE_TAG
                )
            except Exception:
                logger.exception(
                    "Serde wrapper: error releasing write-locked leftover temps"
                )
        if read_locked:
            try:
                self._l1_manager.finish_read(read_locked)
            except Exception:
                logger.exception(
                    "Serde wrapper: error releasing read-locked leftover temps"
                )

        self._store_efd.close()
        self._load_efd.close()

    # ------------------------------------------------------------------
    # Internal loop
    # ------------------------------------------------------------------

    def _loop(self) -> None:
        poller = select.poll()
        inner_store_efd = self._inner.get_store_event_fd()
        inner_load_efd = self._inner.get_load_event_fd()
        serialize_efd = self._serde.get_serialize_event_fd()
        deserialize_efd = self._serde.get_deserialize_event_fd()

        poller.register(inner_store_efd, select.POLLIN)
        poller.register(inner_load_efd, select.POLLIN)
        poller.register(serialize_efd, select.POLLIN)
        poller.register(deserialize_efd, select.POLLIN)

        while not self._stop_flag.is_set():
            ready = poller.poll(_POLL_TIMEOUT_MS)
            for fd, events in ready:
                if not (events & select.POLLIN):
                    continue
                try:
                    consume_fd(fd)
                except OSError:
                    pass
                try:
                    if fd == serialize_efd:
                        self._drain_serialize()
                    elif fd == inner_store_efd:
                        self._drain_inner_store()
                    elif fd == inner_load_efd:
                        self._drain_inner_load()
                    elif fd == deserialize_efd:
                        self._drain_deserialize()
                except Exception:
                    logger.exception("Serde wrapper: internal loop error on fd %d", fd)

    def _drain_serialize(self) -> None:
        """Poll pending serialize tasks; on success submit inner store."""
        with self._lock:
            pending = list(self._serde_to_store.keys())
        for serde_id in pending:
            result = self._serde.query_serialize_result(serde_id)
            if result is None:
                continue
            with self._lock:
                wrapped_id = self._serde_to_store.pop(serde_id, None)
                state = (
                    self._store_tasks.get(wrapped_id)
                    if wrapped_id is not None
                    else None
                )
            if wrapped_id is None or state is None:
                continue

            if not result:
                self._release_write_temps(state.temp_keys)
                self._finalize_store(wrapped_id, success=False)
                continue

            # Serialize succeeded — transition temps write → read so inner
            # can safely read them during the store.
            self._l1_manager.finish_write_and_reserve_read(
                state.temp_keys, tag=_L1_WRITE_TAG
            )
            try:
                inner_id = self._inner.submit_store_task(state.keys, state.temp_objs)
            except Exception:
                logger.exception(
                    "Serde wrapper: inner.submit_store_task raised for task %d",
                    wrapped_id,
                )
                # Temps are now read-locked and temporary — finish_read
                # is enough; the entries auto-delete.
                self._l1_manager.finish_read(state.temp_keys)
                self._finalize_store(wrapped_id, success=False)
                continue

            # Phase flip and reverse-map insert happen under the same
            # lock so ``close()``'s cleanup can't observe a half-way
            # transition.
            with self._lock:
                state.phase = _StorePhase.INNER_STORE
                self._inner_to_store[inner_id] = wrapped_id

    def _drain_inner_store(self) -> None:
        """Drain inner store completions; release temp read locks (auto-
        delete) and finalize the wrapped tasks."""
        completed = self._inner.pop_completed_store_tasks()
        for inner_id, result in completed.items():
            with self._lock:
                wrapped_id = self._inner_to_store.pop(inner_id, None)
                state = (
                    self._store_tasks.get(wrapped_id)
                    if wrapped_id is not None
                    else None
                )
            if wrapped_id is None:
                logger.warning(
                    "Serde wrapper: inner store task %d has no wrapped id",
                    inner_id,
                )
                continue
            if state is not None:
                self._l1_manager.finish_read(state.temp_keys)
            self._finalize_store(
                wrapped_id, result.is_successful(), result.bytes_transferred()
            )

    def _drain_inner_load(self) -> None:
        """Drain inner load completions; on per-key success submit
        deserialize, otherwise fail the keys immediately."""
        with self._lock:
            pending = list(self._inner_to_load.keys())
        for inner_id in pending:
            bitmap = self._inner.query_load_result(inner_id)
            if bitmap is None:
                continue
            with self._lock:
                wrapped_id = self._inner_to_load.pop(inner_id, None)
                state = (
                    self._load_tasks.get(wrapped_id) if wrapped_id is not None else None
                )
            if wrapped_id is None or state is None:
                continue

            src_objs: list[MemoryObj] = []
            dst_objs: list[MemoryObj] = []
            sel_keys: list[ObjectKey] = []
            for i in range(len(state.keys)):
                if bitmap.test(i):
                    src_objs.append(state.temp_objs[i])
                    dst_objs.append(state.dst_objs[i])
                    sel_keys.append(state.keys[i])

            if not src_objs:
                # Inner loaded nothing — skip deserialize, finalize.
                self._release_write_temps(state.temp_keys)
                self._finalize_load(wrapped_id, bitmap)
                continue

            state.load_bitmap = bitmap
            try:
                serde_id = self._serde.submit_deserialize(src_objs, dst_objs, sel_keys)
            except Exception:
                logger.exception(
                    "Serde wrapper: submit_deserialize raised for task %d",
                    wrapped_id,
                )
                self._release_write_temps(state.temp_keys)
                self._finalize_load(wrapped_id, Bitmap(len(state.keys)))
                continue
            with self._lock:
                self._serde_to_load[serde_id] = wrapped_id

    def _drain_deserialize(self) -> None:
        """Drain deserialize completions; report inner's load bitmap on
        success, all-zeros on deserialize failure."""
        with self._lock:
            pending = list(self._serde_to_load.keys())
        for serde_id in pending:
            result = self._serde.query_deserialize_result(serde_id)
            if result is None:
                continue
            with self._lock:
                wrapped_id = self._serde_to_load.pop(serde_id, None)
                state = (
                    self._load_tasks.get(wrapped_id) if wrapped_id is not None else None
                )
            if wrapped_id is None or state is None:
                continue

            if result:
                # ``load_bitmap`` was populated by _drain_inner_load before
                # the task was registered in ``_serde_to_load``.
                final_bitmap = state.load_bitmap
            else:
                logger.warning(
                    "Serde wrapper: deserialize failed for task %d; "
                    "reporting all keys as failed",
                    wrapped_id,
                )
                final_bitmap = Bitmap(len(state.keys))

            self._release_write_temps(state.temp_keys)
            self._finalize_load(wrapped_id, final_bitmap)

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _alloc_temp_buffers(
        self,
        keys: list[ObjectKey],
        objects: list[MemoryObj],
    ) -> tuple[list[ObjectKey], list[MemoryObj] | None]:
        """Reserve one temp byte buffer per input key. All-or-nothing:
        any single failure releases the partial successes and returns
        ``(temp_keys, None)``.

        Args:
            keys: Original logical keys; they derive the temp keys and,
                through their object group kind, the serialized size.
            objects: Source (store) or destination (load) MemoryObjs.
                They may differ in layout -- a prefetch loads every object
                group of a request in one task, and a recurrent-state group
                serializes larger than attention KV -- so each temp buffer
                is sized for its own object and key.

        Raises:
            Exception: Whatever the serde's size estimate raises (e.g. a
                layout the codec does not support), before anything is
                reserved; or whatever ``reserve_write`` raises, after the
                temps already reserved are released.
        """
        temp_keys = [make_temp_key(k) for k in keys]
        # reserve_write takes one layout per call, so reserve per buffer
        # size. Sizes depend only on the object's layout and its group.
        sizes: dict[tuple, MemoryLayoutDesc] = {}
        by_layout: dict[int, tuple[MemoryLayoutDesc, list[ObjectKey]]] = {}
        for key, temp_key, obj in zip(keys, temp_keys, objects, strict=True):
            shapes, dtypes = obj.get_shapes(), obj.get_dtypes()
            size_key = (tuple(shapes), tuple(dtypes), _object_group_of(key))
            layout = sizes.get(size_key)
            if layout is None:
                layout = serialized_layout_desc(
                    MemoryLayoutDesc(shapes=shapes, dtypes=dtypes),
                    self._serde,
                    [key],
                )
                sizes[size_key] = layout
            nbytes = layout.shapes[0].numel()
            by_layout.setdefault(nbytes, (layout, []))[1].append(temp_key)
        results: dict[ObjectKey, tuple[L1Error, MemoryObj | None]] = {}
        try:
            for layout, group_temp_keys in by_layout.values():
                results.update(
                    self._l1_manager.reserve_write(
                        keys=group_temp_keys,
                        is_temporary=[True] * len(group_temp_keys),
                        layout_desc=layout,
                        tag=_L1_WRITE_TAG,
                    )
                )
        except Exception:
            # Release what earlier size groups reserved; the caller fails
            # the task.
            self._release_write_temps(
                [k for k, (err, _) in results.items() if err == L1Error.SUCCESS]
            )
            raise
        # First pass: collect every key whose reserve_write succeeded.
        # We must scan the full list (not bail on the first failure)
        # so a mixed-success result still releases all reserved keys.
        successful_temp_keys: list[ObjectKey] = []
        for temp_key in temp_keys:
            r = results.get(temp_key)
            if r is not None and r[0] == L1Error.SUCCESS:
                successful_temp_keys.append(temp_key)
        if len(successful_temp_keys) != len(temp_keys):
            self._release_write_temps(successful_temp_keys)
            return temp_keys, None
        temp_objs: list[MemoryObj] = []
        for temp_key in temp_keys:
            temp_obj = results[temp_key][1]
            # Every key succeeded above, and a successful reservation carries
            # its object.
            assert temp_obj is not None
            temp_objs.append(temp_obj)
        return temp_keys, temp_objs

    def _release_write_temps(self, temp_keys: list[ObjectKey]) -> None:
        """Atomically release write-locked temps and delete them. No-op on empty."""
        if not temp_keys:
            return
        try:
            self._l1_manager.finish_write_and_delete(temp_keys, tag=_L1_WRITE_TAG)
        except Exception:
            logger.exception("Serde wrapper: failed releasing write-locked temps")

    def _pin_group_kinds(self, wrapped_id: L2TaskId, keys: list[ObjectKey]) -> bool:
        """Pin ``keys``' object group kinds for task ``wrapped_id``.

        Returns:
            ``False`` when a kind is unknown; ``True`` otherwise, including
            when kinds are not required (no resolver, or a serde that does
            not opt in).
        """
        if self._kind_pins is None:
            return True
        groups = self._kind_pins.pin(keys)
        if groups is None:
            return False
        with self._lock:
            self._task_pins[wrapped_id] = groups
        return True

    def _unpin_group_kinds(self, wrapped_id: L2TaskId) -> None:
        with self._lock:
            groups = self._task_pins.pop(wrapped_id, None)
        if groups is not None:
            assert self._kind_pins is not None
            self._kind_pins.unpin(groups)

    def _finalize_store(
        self,
        wrapped_id: L2TaskId,
        success: bool,
        bytes_transferred: int = 0,
    ) -> None:
        self._unpin_group_kinds(wrapped_id)
        with self._lock:
            self._store_tasks.pop(wrapped_id, None)
            self._completed_store[wrapped_id] = L2StoreResult(
                success, bytes_transferred
            )
        try:
            self._store_efd.notify()
        except OSError:
            logger.exception("Serde wrapper: failed to signal store notifier")

    def _finalize_load(self, wrapped_id: L2TaskId, bitmap: Bitmap) -> None:
        self._unpin_group_kinds(wrapped_id)
        with self._lock:
            self._load_tasks.pop(wrapped_id, None)
            self._completed_load[wrapped_id] = bitmap
        try:
            self._load_efd.notify()
        except OSError:
            logger.exception("Serde wrapper: failed to signal load notifier")
