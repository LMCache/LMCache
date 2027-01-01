# SPDX-License-Identifier: Apache-2.0
"""Tests for interprocess event reuse (event pool, reusable handles).

The fake runtime is at least as strict as every HIP runtime measured (shared
ROCr signals, HIP 7.14 to 7.17): an import follows the event's later records,
an event can be opened once per process (HIP 7.16 refuses a second open also
after the first import is dropped), and a destroyed event's handle bytes are
issued again for the next event. Stricter than measured: those bytes cannot
be opened while an import of the destroyed event is alive.
"""

# Standard
from typing import Any
import gc
import weakref

# Third Party
import pytest

# First Party
from lmcache.v1.platform.base.event_ipc import (
    DefaultEventIPCBackend,
    peer_event_ipc_backend,
    reuse_event_after,
    reuses_events,
)
from lmcache.v1.platform.base.event_reuse import (
    _POOL_PROBES,
    IMPORTED_EVENT_CACHE_SIZE,
    PeerEventIPCBackend,
    ReusingEventIPCBackend,
    is_reusable_handle,
)
import lmcache.v1.platform.base.event_reuse as event_reuse

_HANDLE_BYTES = 64


class _Runtime:
    """Fake device runtime shared by a producer and a consumer process."""

    def __init__(self) -> None:
        self.created = 0
        self.opened: list[bytes] = []
        self._free_slots: list[int] = []
        self._slots = 0
        # Handle bytes -> the live event they name right now.
        self.live: dict[bytes, weakref.ref[Any]] = {}
        # Events that were opened in the consumer process.
        self.opened_events: weakref.WeakSet[Any] = weakref.WeakSet()
        # Handle bytes -> imports of them that are still alive.
        self.open_imports: dict[bytes, int] = {}

    def issue_handle(self, event: "_Event") -> bytes:
        if self._free_slots:
            slot = self._free_slots.pop()
        else:
            slot, self._slots = self._slots, self._slots + 1
        handle = slot.to_bytes(_HANDLE_BYTES, "little")
        self.live[handle] = weakref.ref(event)
        weakref.finalize(event, self._destroyed, handle, slot)
        return handle

    def _destroyed(self, handle: bytes, slot: int) -> None:
        del self.live[handle]
        self._free_slots.append(slot)

    def closed(self, handle: bytes) -> None:
        """An import was dropped; it never keeps the peer's event alive."""
        self.open_imports[handle] -= 1


class _Event:
    """Fake interprocess event whose completion the test controls."""

    runtime: _Runtime

    def __init__(self, interprocess: bool = False) -> None:
        self.runtime.created += 1
        self.handle = self.runtime.issue_handle(self)
        self.done = True  # never recorded: complete, like a device event
        self.records: list[object] = []

    def record(self, stream: object) -> None:
        self.records.append(stream)
        self.done = False

    def query(self) -> bool:
        return self.done

    def ipc_handle(self) -> bytes:
        return self.handle

    @classmethod
    def from_ipc_handle(cls, device: object, handle: bytes) -> "_Imported":
        if len(handle) != _HANDLE_BYTES:
            raise TypeError(f"handle of {len(handle)} bytes")
        ref = cls.runtime.live.get(handle)
        event = None if ref is None else ref()
        if event is None:
            raise RuntimeError("invalid argument: no such event")
        if event in cls.runtime.opened_events:
            raise RuntimeError("invalid argument: the event was opened before")
        if cls.runtime.open_imports.get(handle):
            raise RuntimeError("invalid argument: the handle is still open")
        cls.runtime.opened.append(handle)
        imported = _Imported(event)
        cls.runtime.opened_events.add(event)
        cls.runtime.open_imports[handle] = 1
        weakref.finalize(imported, cls.runtime.closed, handle)
        return imported


class _Imported:
    """An opened handle: it follows the event it was opened on, and shows a
    destroyed event as complete (a stale import)."""

    def __init__(self, event: _Event) -> None:
        self._event = weakref.ref(event)

    def query(self) -> bool:
        event = self._event()
        return True if event is None else event.done


def _make_backend(runtime: _Runtime) -> ReusingEventIPCBackend:
    event_cls = type("Event", (_Event,), {"runtime": runtime})
    module = type("Module", (), {"Event": event_cls})()
    return ReusingEventIPCBackend(event_module=module, device_type="cuda")


@pytest.fixture
def runtime() -> _Runtime:
    return _Runtime()


@pytest.fixture
def backend(runtime: _Runtime) -> ReusingEventIPCBackend:
    return _make_backend(runtime)


@pytest.fixture
def peer(backend: ReusingEventIPCBackend) -> PeerEventIPCBackend:
    """The engine's backend for a registration with a server that keeps the
    events it imports."""
    return backend.for_peer()


@pytest.fixture
def consumer(runtime: _Runtime) -> ReusingEventIPCBackend:
    """The device backend of the other process."""
    return _make_backend(runtime)


class _Transfer:
    """One transfer of an event; the test completes or fails it."""

    def __init__(self) -> None:
        self.done = False
        self.error: Exception | None = None
        self.asked = 0

    def __call__(self) -> bool:
        self.asked += 1
        if self.error is not None:
            raise self.error
        return self.done


def _record(backend: Any, device: str = "d0") -> Any:
    """Create and record an event, typed as the fake the tests inspect."""
    event = backend.create_event(device)
    backend.record_event(event, "stream")
    return event


def _send(peer: Any, device: str = "d0") -> tuple[Any, bytes, _Transfer]:
    """Create, record and export an event for one transfer, as the engine
    does. The record and the transfer are pending."""
    event = _record(peer, device)
    handle = peer.export_event(event, device)
    transfer = _Transfer()
    peer.reuse_event_after(event, transfer)
    return event, handle, transfer


def _complete(event: Any, *transfers: _Transfer) -> None:
    event.done = True
    for transfer in transfers:
        transfer.done = True


# ---------------------------------------------------------------- event pool


def test_event_is_reused_once_its_transfer_has_completed(
    peer: PeerEventIPCBackend, runtime: _Runtime
) -> None:
    first, _, transfer = _send(peer)
    _complete(first, transfer)
    assert peer.create_event("d0") is first
    assert runtime.created == 1


def test_event_is_not_reused_while_the_peer_may_still_wait_for_it(
    peer: PeerEventIPCBackend,
) -> None:
    """The record has finished, but the server's stream has not reached its
    wait: a new record now would make that wait follow the new record."""
    first, _, transfer = _send(peer)
    first.done = True
    assert peer.create_event("d0") is not first
    transfer.done = True
    assert peer.create_event("d0") is first


def test_event_is_not_reused_while_its_record_is_pending(
    peer: PeerEventIPCBackend,
) -> None:
    """A server that answers without a wait (a rejected request) says nothing
    about the record."""
    first, _, transfer = _send(peer)
    transfer.done = True
    assert peer.create_event("d0") is not first
    first.done = True
    assert peer.create_event("d0") is first


def test_event_of_several_transfers_waits_for_all_of_them(
    peer: PeerEventIPCBackend,
) -> None:
    """One event orders a batch of retrieves."""
    event, _, first = _send(peer)
    second = _Transfer()
    peer.reuse_event_after(event, second)
    _complete(event, first)
    assert peer.create_event("d0") is not event
    second.done = True
    assert peer.create_event("d0") is event


def test_event_of_a_failed_transfer_is_never_reused(
    peer: PeerEventIPCBackend,
) -> None:
    """The server may have queued its wait before it failed."""
    event, _, transfer = _send(peer)
    event.done = True
    transfer.error = RuntimeError("store failed")
    assert peer.create_event("d0") is not event
    transfer.error, transfer.done = None, True
    assert peer.create_event("d0") is not event
    assert not peer._pools["d0"] and not peer._transfers


def test_event_that_no_transfer_carried_is_never_reused(
    peer: PeerEventIPCBackend, runtime: _Runtime
) -> None:
    """Its holder may still export it (a load event bound for a later
    retrieve), and a new record could be on another stream."""
    held = _record(peer)
    held.done = True
    exported = _record(peer)
    peer.export_event(exported, "d0")
    exported.done = True
    for _ in range(3):
        event = _record(peer)
        assert event is not held and event is not exported
        event.done = True
    assert runtime.created == 5


def test_reused_event_is_not_handed_out_again_before_its_next_transfer(
    peer: PeerEventIPCBackend,
) -> None:
    first, _, transfer = _send(peer)
    _complete(first, transfer)
    again = peer.create_event("d0")
    assert again is first
    assert peer.create_event("d0") is not first  # held, not yet sent
    peer.record_event(again, "stream")
    transfer = _Transfer()
    peer.reuse_event_after(again, transfer)
    _complete(again, transfer)
    assert peer.create_event("d0") is first


def test_create_checks_a_bounded_number_of_transfers_in_flight(
    peer: PeerEventIPCBackend,
) -> None:
    transfers = [_send(peer)[2] for _ in range(_POOL_PROBES + 1)]
    for transfer in transfers:
        transfer.asked = 0
    peer.create_event("d0")
    assert sum(transfer.asked for transfer in transfers) == _POOL_PROBES


def test_pools_are_per_device(peer: PeerEventIPCBackend) -> None:
    first, _, transfer = _send(peer, "d0")
    _complete(first, transfer)
    assert peer.create_event("d1") is not first
    assert peer.create_event("d0") is first


def test_pools_are_per_registration(
    backend: ReusingEventIPCBackend, peer: PeerEventIPCBackend
) -> None:
    """After the engine registers again, the events of the old registration
    (whose transfers the old server may never complete) are not handed out."""
    first, _, transfer = _send(peer)
    _complete(first, transfer)
    assert backend.for_peer().create_event("d0") is not first


def test_a_full_pool_falls_back_to_an_event_per_transfer(
    peer: PeerEventIPCBackend, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(event_reuse, "MAX_POOLED_EVENTS", 2)
    pooled = [_send(peer), _send(peer)]  # both in flight
    extra, handle, transfer = _send(peer)
    assert not is_reusable_handle(handle)
    _complete(extra, transfer)
    assert all(peer.create_event("d0") is not extra for _ in range(3))
    _complete(pooled[0][0], pooled[0][2])
    assert peer.create_event("d0") is pooled[0][0]


def test_event_keeps_its_handle_when_the_registration_is_replaced(
    backend: ReusingEventIPCBackend,
    peer: PeerEventIPCBackend,
    consumer: ReusingEventIPCBackend,
    runtime: _Runtime,
) -> None:
    """The engine registers again between create and submit: the server still
    keeps the event's import, so the handle must stay the one it knows."""
    event, handle, transfer = _send(peer)
    kept = consumer.import_event(handle, "d0")
    _complete(event, transfer)
    again = _record(peer)  # created under the old registration
    assert again is event
    replacement = backend.for_peer()
    assert replacement.export_event(again, "d0") == handle
    assert consumer.import_event(handle, "d0") is kept
    transfer = _Transfer()
    replacement.reuse_event_after(again, transfer)  # the new pool adopts it
    _complete(again, transfer)
    assert replacement.create_event("d0") is event
    assert runtime.created == 1 and len(runtime.opened) == 1


def test_completed_transfer_is_forgotten(peer: PeerEventIPCBackend) -> None:
    """A pooled event must not keep the future of a completed transfer (and
    the completion event it imported) alive."""
    event, _, first = _send(peer)
    second = _Transfer()
    peer.reuse_event_after(event, second)
    _complete(event, first)
    assert peer.create_event("d0") is not event  # asks both, the first is done
    forgotten = weakref.ref(first)
    del first
    gc.collect()
    assert forgotten() is None
    second.done = True
    assert peer.create_event("d0") is event


# ------------------------------------------------------ who gets pooled events


def test_backend_used_directly_creates_an_event_per_transfer(
    backend: ReusingEventIPCBackend,
) -> None:
    """The server, qstore, the SDK ring, and an engine whose server does not
    keep imported events: no event is reused and no handle is marked."""
    first = _record(backend)
    handle = backend.export_event(first, "d0")
    reuse_event_after(backend, first, lambda: True)  # ignored
    first.done = True
    assert backend.create_event("d0") is not first
    assert handle == first.handle


@pytest.mark.parametrize("answer", [False, RuntimeError("no device")])
def test_runtime_that_cannot_reuse_events_gets_an_event_per_transfer(
    backend: ReusingEventIPCBackend,
    peer: PeerEventIPCBackend,
    monkeypatch: pytest.MonkeyPatch,
    answer: Any,
) -> None:
    asked = []

    def reuse_supported(device: object) -> bool:
        asked.append(device)
        if isinstance(answer, Exception):
            raise answer
        return answer

    monkeypatch.setattr(backend, "reuse_supported", reuse_supported)
    first, handle, transfer = _send(peer)
    _complete(first, transfer)
    assert peer.create_event("d0") is not first
    assert handle == first.handle
    assert asked == ["d0"]  # the runtime is asked once


def test_event_the_runtime_cannot_share_is_not_reused(
    backend: ReusingEventIPCBackend,
    peer: PeerEventIPCBackend,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The runtime qualifies, but it fell back for one event."""
    fallback = _record(peer)
    monkeypatch.setattr(
        backend, "handle_reusable", lambda handle: handle != fallback.handle
    )
    handle = peer.export_event(fallback, "d0")
    transfer = _Transfer()
    peer.reuse_event_after(fallback, transfer)
    _complete(fallback, transfer)
    assert handle == fallback.handle
    assert peer.create_event("d0") is not fallback
    shared, shared_handle, transfer = _send(peer)
    assert is_reusable_handle(shared_handle)
    _complete(shared, transfer)
    assert peer.create_event("d0") is shared


# ----------------------------------------------------------- reusable handles


def test_pooled_event_is_exported_with_its_own_tag(
    peer: PeerEventIPCBackend,
) -> None:
    (a, handle_a, _), (b, handle_b, _) = _send(peer), _send(peer)
    assert is_reusable_handle(handle_a) and is_reusable_handle(handle_b)
    assert handle_a.startswith(a.handle) and handle_b.startswith(b.handle)
    assert handle_a[len(a.handle) :] != handle_b[len(b.handle) :]
    assert peer.export_event(a, "d0") == handle_a  # the same for every transfer
    assert not is_reusable_handle(a.handle)


def test_reusable_handle_is_opened_once_per_process(
    peer: PeerEventIPCBackend, consumer: ReusingEventIPCBackend, runtime: _Runtime
) -> None:
    """Every caller shares the import: a live event cannot be opened twice."""
    event, handle, _ = _send(peer)
    first = consumer.import_event(handle, "d0")  # lmcache_driven
    assert consumer.import_event(handle, "d0") is first  # qstore
    assert runtime.opened == [event.handle]


def test_plain_handle_is_opened_for_each_transfer(
    backend: ReusingEventIPCBackend,
    consumer: ReusingEventIPCBackend,
    runtime: _Runtime,
) -> None:
    for _ in range(2):
        event = _record(backend)
        imported = consumer.import_event(backend.export_event(event, "d0"), "d0")
        assert consumer.query_event(imported) is False
        del imported
    assert len(runtime.opened) == 2
    assert not consumer._imports


def test_kept_import_follows_every_later_record(
    peer: PeerEventIPCBackend, consumer: ReusingEventIPCBackend, runtime: _Runtime
) -> None:
    for _ in range(40):
        event, handle, transfer = _send(peer)
        imported = consumer.import_event(handle, "d0")
        assert consumer.query_event(imported) is False  # this record is pending
        _complete(event, transfer)
        assert consumer.query_event(imported) is True
    assert runtime.created == 1 and len(runtime.opened) == 1


def test_handle_bytes_of_a_dropped_pooled_event_are_not_served_stale(
    peer: PeerEventIPCBackend, consumer: ReusingEventIPCBackend, runtime: _Runtime
) -> None:
    """A pooled event that is handed out again and never sent is destroyed,
    and the runtime issues its handle bytes again."""
    event, handle, transfer = _send(peer)
    raw = event.handle
    consumer.import_event(handle, "d0")
    _complete(event, transfer)
    dropped = peer.create_event("d0")  # e.g. a load event no load took
    assert dropped is event
    del event, dropped
    peer._exported_events.clear()  # as after 2048 later exports
    gc.collect()
    assert not peer._pools["d0"] and len(peer._tags) == 0

    reborn, new_handle, _ = _send(peer)
    assert reborn.handle == raw  # the same bytes name a new event
    assert new_handle != handle
    # The stale import is dropped first: the runtime would refuse the open.
    fresh = consumer.import_event(new_handle, "d0")
    assert consumer.query_event(fresh) is False  # the new record is pending
    assert [key[0] for key in consumer._imports] == [new_handle]
    assert runtime.opened == [raw, raw]


def test_handle_bytes_of_a_per_transfer_producer_are_not_served_stale(
    backend: ReusingEventIPCBackend,
    consumer: ReusingEventIPCBackend,
    runtime: _Runtime,
) -> None:
    """An older engine destroys its events; their bytes come back."""
    first = _record(backend)
    raw = first.handle
    imported = consumer.import_event(raw, "d0")
    first.done = True
    assert consumer.query_event(imported) is True
    del first, imported
    backend._exported_events.clear()  # as after 2048 later exports
    gc.collect()

    second = _record(backend)
    assert second.handle == raw
    assert consumer.query_event(consumer.import_event(raw, "d0")) is False


def test_kept_imports_are_bounded(
    peer: PeerEventIPCBackend,
    consumer: ReusingEventIPCBackend,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(event_reuse, "IMPORTED_EVENT_CACHE_SIZE", 2)
    handles = [_send(peer)[1] for _ in range(3)]
    first = consumer.import_event(handles[0], "d0")
    consumer.import_event(handles[1], "d0")
    assert consumer.import_event(handles[0], "d0") is first  # used again
    consumer.import_event(handles[2], "d0")  # evicts the least recently used
    assert [key[0] for key in consumer._imports] == [handles[0], handles[2]]
    assert sorted(consumer._kept_handles.values()) == sorted([handles[0], handles[2]])
    # The full pools of 32 registrations fit.
    assert IMPORTED_EVENT_CACHE_SIZE >= 32 * event_reuse.MAX_POOLED_EVENTS


def test_evicted_import_of_a_pooled_event_is_opened_again(
    peer: PeerEventIPCBackend,
    consumer: ReusingEventIPCBackend,
    runtime: _Runtime,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Past the bound a live handle is opened again. A runtime that refuses
    it fails that transfer, and the engine stops reusing the event (see
    test_event_of_a_failed_transfer_is_never_reused)."""
    monkeypatch.setattr(event_reuse, "IMPORTED_EVENT_CACHE_SIZE", 1)
    first, second = _send(peer), _send(peer)
    consumer.import_event(first[1], "d0")
    consumer.import_event(second[1], "d0")  # evicts the first
    gc.collect()
    with pytest.raises(RuntimeError, match="opened before"):
        consumer.import_event(first[1], "d0")
    assert runtime.opened == [first[0].handle, second[0].handle]
    assert [key[0] for key in consumer._imports] == [second[1]]


def test_peer_view_delegates_everything_else(peer: PeerEventIPCBackend) -> None:
    event = _record(peer)
    assert peer.query_event(event) is False
    assert peer.device_type == "cuda"


# -------------------------------------------------------------------- wiring


def test_peer_backend_helper_scopes_only_backends_that_reuse_events(
    backend: ReusingEventIPCBackend,
) -> None:
    plain = DefaultEventIPCBackend(event_module=object(), device_type="fake")
    assert not reuses_events(plain)
    assert peer_event_ipc_backend(plain) is plain
    reuse_event_after(plain, object(), lambda: True)  # ignored
    assert reuses_events(backend)
    scoped = peer_event_ipc_backend(backend)
    assert isinstance(scoped, PeerEventIPCBackend)
    assert peer_event_ipc_backend(backend) is not scoped
    event = _record(scoped)
    transfer = _Transfer()
    reuse_event_after(scoped, event, transfer)
    _complete(event, transfer)
    assert scoped.create_event("d0") is event


def test_default_backend_creates_an_event_per_transfer(runtime: _Runtime) -> None:
    """Reuse is ROCm-only: the backend other devices use is unchanged."""
    event_cls = type("Event", (_Event,), {"runtime": runtime})
    plain = DefaultEventIPCBackend(
        event_module=type("Module", (), {"Event": event_cls})(), device_type="cuda"
    )
    first: Any = plain.create_event("d0")
    plain.record_event(first, "stream")
    first.done = True
    assert plain.create_event("d0") is not first
    assert plain.export_event(first, "d0") == first.handle
