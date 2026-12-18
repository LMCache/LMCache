# SPDX-License-Identifier: Apache-2.0
"""Interprocess event reuse, for the devices that opt in.

Without reuse a producer creates one interprocess event per transfer and the
consumer opens its handle, which can be slow (``hipIpcOpenEventHandle`` can
block for seconds on ROCm). Here an engine records its transfers on a small
pool of long-lived events, and the server opens each of them once.

Reuse needs both processes, so the engine reuses events only for a server
that advertises ``REUSABLE_EVENT_HANDLES``:

- The handle of a pooled event is exported with a trailer: a mark and a tag
  that is unique to the event (a *reusable handle*).
- A consumer keeps the import of a reusable handle, one per process, and
  serves it for every later transfer. Any other handle is opened for one
  transfer, as without reuse.
- A pooled event is recorded again only when every transfer that carried it
  has completed. A wait that a consumer queued for one record follows the
  event's later records until the consumer's stream reaches it, so recording
  earlier could make that consumer wait for a later transfer, or forever.

A device opts in by returning :class:`ReusingEventIPCBackend` from
``DeviceSpec.event_ipc_backend``, and overrides
:meth:`ReusingEventIPCBackend.reuse_supported` and
:meth:`ReusingEventIPCBackend.handle_reusable` when only some of its runtimes
or events qualify. An event qualifies when an import of it follows every later
record. Nothing else is assumed of the runtime: the handle of a live event is
opened once per process while its import is kept, and a destroyed event's
handle bytes may come back for a new event (the tag keeps the two apart, and
the import of the destroyed event is dropped before the new one is opened).
"""

# Future
from __future__ import annotations

# Standard
from collections import OrderedDict, deque
from typing import Any, Callable
import os
import threading
import weakref

# First Party
from lmcache.v1.common.logging import init_logger
from lmcache.v1.platform.base.event_ipc import DefaultEventIPCBackend

logger = init_logger(__name__)

# Trailer of a reusable handle: the mark, then the event's tag.
_MARK = b"\x00LMCEVT\x01"
_TAG_BYTES = 8
_TRAILER_BYTES = len(_MARK) + _TAG_BYTES

# Pooled events checked per ``create_event`` before a new one is created.
_POOL_PROBES = 8
# Pooled events one registration keeps alive; past it, events are per transfer.
MAX_POOLED_EVENTS = 256
# Imports of reusable handles a process keeps (least recently used first out):
# the full pools of 32 registrations. An import that is evicted while its event
# is still pooled is opened again by the event's next transfer.
IMPORTED_EVENT_CACHE_SIZE = 8192


def is_reusable_handle(handle: bytes) -> bool:
    """Return whether ``handle`` was exported for a pooled event."""
    return len(handle) > _TRAILER_BYTES and handle[-_TRAILER_BYTES:-_TAG_BYTES] == _MARK


class ReusingEventIPCBackend(DefaultEventIPCBackend):
    """Event IPC backend whose events can be reused.

    Used directly it behaves like ``DefaultEventIPCBackend``, except that it
    keeps the import of a reusable handle. Events are pooled by the backend
    :meth:`for_peer` returns.
    """

    def __init__(
        self,
        event_module: object | None = None,
        device_type: str | None = None,
    ) -> None:
        super().__init__(event_module=event_module, device_type=device_type)
        self._import_lock = threading.Lock()
        # (reusable handle, device) -> the kept import.
        self._imports: OrderedDict[tuple[bytes, str], object] = OrderedDict()
        # (handle without its trailer, device) -> the reusable handle kept.
        self._kept_handles: dict[tuple[bytes, str], bytes] = {}
        self._reuse_supported: bool | None = None
        self._tag_lock = threading.Lock()
        # Poolable event -> (its device, the trailer of its handle). Weak: an
        # event that no pool holds is dropped with its last reference.
        self._tags: weakref.WeakKeyDictionary[Any, tuple[str, bytes]] = (
            weakref.WeakKeyDictionary()
        )

    def reuse_supported(self, device: object) -> bool:
        """Return whether this runtime's events can be reused.

        Called once, before the first pooled event is created. A device
        overrides it when only some of its runtimes qualify.

        Args:
            device: Device the first pooled event is asked for.
        """
        return True

    def handle_reusable(self, handle: bytes) -> bool:
        """Return whether the event behind ``handle`` can be reused.

        Called with the handle of each pooled event when it is first
        exported. A device overrides it when a runtime that qualifies can
        still create an event that does not.

        Args:
            handle: The handle the runtime exported for the event.
        """
        return True

    def can_reuse_events(self, device: object) -> bool:
        """Return :meth:`reuse_supported`, asked once; False if it raises."""
        supported = self._reuse_supported
        if supported is None:
            try:
                supported = bool(self.reuse_supported(device))
            except Exception:
                logger.warning(
                    "Cannot tell whether interprocess events can be reused",
                    exc_info=True,
                )
                supported = False
            self._reuse_supported = supported
            logger.info(
                "Interprocess event reuse is %s for %s",
                "on" if supported else "off: one event per transfer",
                self.device_type,
            )
        return supported

    def import_event(self, handle: bytes, device: object) -> object:
        """Import ``handle``; a reusable handle is opened once and kept."""
        if not is_reusable_handle(handle):
            return super().import_event(handle, device)
        key = (bytes(handle), str(device))
        raw = (key[0][:-_TRAILER_BYTES], key[1])
        # Held across the open: a second import of a live event can fail.
        with self._import_lock:
            event = self._imports.get(key)
            if event is not None:
                self._imports.move_to_end(key)
                return event
            # The same bytes under another tag: that event was destroyed.
            stale = self._kept_handles.pop(raw, None)
            if stale is not None:
                self._imports.pop((stale, key[1]), None)
            event = super().import_event(raw[0], device)
            self._imports[key] = event
            self._kept_handles[raw] = key[0]
            while len(self._imports) > IMPORTED_EVENT_CACHE_SIZE:
                (old, old_device), _ = self._imports.popitem(last=False)
                self._kept_handles.pop((old[:-_TRAILER_BYTES], old_device), None)
            return event

    def tag_event(self, event: object, device: object) -> bool:
        """Make ``event`` poolable: give it the trailer of a reusable handle.

        Returns:
            False if the event cannot be tracked, and stays a plain event.
        """
        try:
            with self._tag_lock:
                self._tags[event] = (str(device), _MARK + os.urandom(_TAG_BYTES))
        except TypeError:
            return False  # not weakly referable
        return True

    def event_tag(self, event: object) -> tuple[str, bytes] | None:
        """Return (device, trailer) of a poolable event, None for a plain one."""
        try:
            with self._tag_lock:
                return self._tags.get(event)
        except TypeError:
            return None

    def untag_event(self, event: object) -> None:
        """Make ``event`` a plain event again."""
        try:
            with self._tag_lock:
                self._tags.pop(event, None)
        except TypeError:
            pass  # never tagged

    def for_peer(self) -> "PeerEventIPCBackend":
        """Return the backend for one registration with a peer that keeps the
        events it imports through reusable handles."""
        return PeerEventIPCBackend(self)


class _Transfer:
    """Whether one transfer of a pooled event has completed.

    Forgets what it asked once the answer is yes, so that a pooled event does
    not keep the futures of its completed transfers alive.
    """

    __slots__ = ("_done",)

    def __init__(self, done: Callable[[], bool]) -> None:
        self._done: Callable[[], bool] | None = done

    def __call__(self) -> bool:
        done = self._done
        if done is None:
            return True
        if not done():
            return False
        self._done = None
        return True


class PeerEventIPCBackend:
    """The device backend of one registration, with a pool of its events.

    The peer keeps the events it imports through reusable handles. An event
    enters the pool with the first transfer that carries it
    (:meth:`reuse_event_after`) and is handed out again once all of its
    transfers have completed. An event that is exported for no transfer, or
    for a transfer that fails, is never handed out again. Everything else is
    delegated to the device's backend.

    The methods that take part in a transfer (``create_event``,
    ``reuse_event_after``) run on the thread that owns the transfers: what
    tells whether a transfer completed is called from ``create_event``.

    Args:
        backend: The device's event IPC backend.
    """

    def __init__(self, backend: ReusingEventIPCBackend) -> None:
        self._backend = backend
        self._lock = threading.Lock()
        # Events with transfers, by device, oldest first.
        self._pools: dict[str, deque[Any]] = {}
        # Pooled event -> what tells whether each of its transfers completed.
        self._transfers: dict[Any, list[_Transfer]] = {}

    def __getattr__(self, name: str) -> Any:
        return getattr(self._backend, name)

    def _transfers_done(self, event: Any) -> bool | None:
        """Return whether the transfers of ``event`` completed; None if one
        failed, and the event must not be recorded again."""
        try:
            return all(transfer_done() for transfer_done in self._transfers[event])
        except Exception:
            logger.debug("Not reusing the event of a failed transfer", exc_info=True)
            return None

    def create_event(self, device: object) -> object:
        """Return an event that no transfer in flight was recorded on.

        Args:
            device: Device on which the event will be recorded.

        Returns:
            A pooled event whose transfers have all completed, else a new
            event; a plain event where events cannot be reused or the pool is
            full.
        """
        if not self._backend.can_reuse_events(device):
            return self._backend.create_event(device)
        key = str(device)
        with self._lock:
            pool = self._pools.setdefault(key, deque())
            for _ in range(min(len(pool), _POOL_PROBES)):
                event = pool.popleft()
                done = self._transfers_done(event)
                if done is None:
                    del self._transfers[event]
                    self._backend.untag_event(event)
                elif done and self._backend.query_event(event):
                    del self._transfers[event]
                    return event
                else:
                    pool.append(event)
            pooled = len(self._transfers)
        event = self._backend.create_event(device)
        if pooled < MAX_POOLED_EVENTS:
            self._backend.tag_event(event, device)
        return event

    def export_event(self, event: object, device: object) -> bytes:
        """Serialize ``event``; a poolable event gets a reusable handle.

        A poolable event keeps its reusable handle for its lifetime, also
        when the registration that created it has been replaced.
        """
        handle = self._backend.export_event(event, device)
        tag = self._backend.event_tag(event)
        if tag is None:
            return handle
        if not self._backend.handle_reusable(bytes(handle)):
            self._backend.untag_event(event)
            return handle
        return bytes(handle) + tag[1]

    def reuse_event_after(
        self, event: object, transfer_done: Callable[[], bool]
    ) -> None:
        """Let ``event`` be handed out again once a transfer has completed.

        Called for each transfer ``event`` was exported for. The peer's wait
        for the event is consumed when the transfer has completed, so only
        then can the event take a new record. After that the caller must not
        export the event again.

        Args:
            event: An event of this backend that was exported for a transfer.
            transfer_done: Returns whether the transfer has completed; raises
                if it failed, and the event is then not reused.
        """
        tag = self._backend.event_tag(event)
        if tag is None:
            return  # a plain event
        with self._lock:
            transfers = self._transfers.get(event)
            if transfers is None:
                self._transfers[event] = [_Transfer(transfer_done)]
                self._pools.setdefault(tag[0], deque()).append(event)
            else:
                transfers.append(_Transfer(transfer_done))
