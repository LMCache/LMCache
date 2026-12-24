# SPDX-License-Identifier: Apache-2.0
"""Tests for MP-server-side cache-event emission: the event-bus
subscriber's event mapping, batching/ordering, seq/gap semantics on
publish failure, and the HTTP sink end-to-end against a coordinator
app."""

# Standard
from collections.abc import Callable
from dataclasses import asdict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from unittest.mock import MagicMock
import asyncio
import json
import socket
import threading
import time

# Third Party
import httpx
import numpy as np
import pytest

# First Party
from lmcache.v1.distributed.api import (
    CapacitySnapshot,
    L1BackendType,
    ModuleMemoryCapacity,
    ObjectKey,
    Tier,
)
from lmcache.v1.distributed.internal_api import L1ObjectMeta
from lmcache.v1.mp_coordinator.api import (
    UNKNOWN_TOKEN_OFFSET,
    BlendNamespace,
    CacheEventBatch,
    CacheEventEntry,
    CacheEventType,
)
from lmcache.v1.mp_coordinator.app import create_app
from lmcache.v1.mp_coordinator.cache_events import (
    EVENTS_TRACE_LIFECYCLE,
    CacheEventPublishError,
    CacheEventSink,
    CacheEventSubscriber,
    HttpCacheEventSink,
    MultiCacheEventSink,
    TraceCacheEventSink,
)
from lmcache.v1.mp_coordinator.config import MPCoordinatorConfig
from lmcache.v1.mp_coordinator.views.key_directory import KeyDirectory
from lmcache.v1.mp_observability.event import Event, EventType
from lmcache.v1.mp_observability.event_bus import (
    EventBus,
    EventBusConfig,
    EventCallback,
    EventSubscriber,
)
from lmcache.v1.mp_observability.trace.reader import TraceReader
from lmcache.v1.mp_observability.trace.recorder import EventsTraceRecorder
from lmcache.v1.multiprocess.config import (
    CoordinatorConfig,
    HTTPFrontendConfig,
    MPServerConfig,
)
import lmcache.v1.mp_coordinator.cache_events as cache_events


def _key(hash_byte: int) -> ObjectKey:
    return ObjectKey(chunk_hash=bytes([hash_byte]) * 4, model_name="m", kv_rank=0)


# The namespace ``_key`` stores in; fragment queries must ask from it.
NS = BlendNamespace.from_object_key(_key(0))


def _entry(hash_byte: int, size_bytes: int = 0) -> CacheEventEntry:
    return CacheEventEntry(
        key=_key(hash_byte).to_encoded_object_key(), size_bytes=size_bytes
    )


def _meta(
    size_bytes: int = 0, backend: L1BackendType = L1BackendType.DRAM
) -> L1ObjectMeta:
    return L1ObjectMeta(size_bytes=size_bytes, backend=backend)


class _RecordingSink(CacheEventSink):
    """Sink that records every published list; optionally fails, counting
    the failed list's entries as dropped the way a real sink does."""

    def __init__(self) -> None:
        self.published: list[list[CacheEventBatch]] = []
        self.fail_next = False
        self.closed = False
        self.dropped = 0

    def publish(self, batches: list[CacheEventBatch]) -> None:
        if self.fail_next:
            self.fail_next = False
            self.dropped += sum(len(batch.entries) for batch in batches)
            raise CacheEventPublishError("injected failure")
        self.published.append(batches)

    @property
    def dropped_events(self) -> int:
        return self.dropped

    def close(self) -> None:
        self.closed = True


def _subscriber(
    sink: CacheEventSink,
    incarnation: int = 7,
    flush_interval: float = 3600.0,
) -> CacheEventSubscriber:
    """Build a subscriber whose default interval never auto-flushes in a
    test, so batching assertions drive ``flush()`` explicitly."""
    return CacheEventSubscriber(
        sink=sink,
        instance_id="node-a",
        incarnation=incarnation,
        flush_interval=flush_interval,
    )


def _dispatch(subscriber: CacheEventSubscriber, *events: Event) -> None:
    """Deliver events to the subscriber the way the bus drain thread does."""
    subscriptions = subscriber.get_subscriptions()
    for event in events:
        subscriptions[event.event_type](event)


# -- Subscriber event mapping -------------------------------------------------


def test_l1_store_access_delete_events_map_to_batches():
    sink = _RecordingSink()
    subscriber = _subscriber(sink)

    _dispatch(
        subscriber,
        Event(
            event_type=EventType.L1_WRITE_FINISHED,
            metadata={"keys": [_key(1), _key(2)], "meta": [_meta(100), _meta(200)]},
        ),
        Event(
            event_type=EventType.L1_WRITE_FINISHED_AND_READ_RESERVED,
            metadata={"keys": [_key(3)], "meta": [_meta(300)]},
        ),
        Event(
            event_type=EventType.L1_KEYS_ACCESSED,
            metadata={"keys": [_key(1)]},
        ),
        Event(
            event_type=EventType.L1_KEYS_ACCESSED,
            metadata={"keys": [_key(2)]},
        ),
        Event(
            event_type=EventType.L1_KEYS_EVICTED,
            metadata={"keys": [_key(3)], "meta": [_meta(300)]},
        ),
    )
    subscriber.flush()

    [batches] = sink.published
    # Consecutive same-identity records coalesce across events: the two
    # store events form one batch, the two access events form one batch.
    assert [b.event_type for b in batches] == [
        CacheEventType.STORE,
        CacheEventType.ACCESS,
        CacheEventType.DELETE,
    ]
    store, access, delete = batches
    assert [e.size_bytes for e in store.entries] == [100, 200, 300]
    assert len(access.entries) == 2
    assert all(e.size_bytes == 0 for e in access.entries)  # ACCESS never sizes
    assert access.backend == ""  # ACCESS carries no placement identity
    assert delete.entries[0].key == _key(3).to_encoded_object_key()
    assert delete.entries[0].size_bytes == 0
    assert all(b.tier == Tier.L1 for b in batches)
    assert store.backend == "dram" and delete.backend == "dram"
    assert [b.seq for b in batches] == [1, 2, 3]
    assert all(b.instance_id == "node-a" and b.incarnation == 7 for b in batches)


def test_tokens_stored_events_publish_no_batches():
    """Token-binding events only feed the stamping cache; they produce
    no batches of their own."""
    sink = _RecordingSink()
    subscriber = _subscriber(sink)

    _dispatch(
        subscriber,
        Event(
            event_type=EventType.MP_TOKENS,
            metadata={
                "chunk_hashes": [_key(1).chunk_hash],
                "token_chunks": [[1, 2]],
                "token_offsets": [0],
            },
        ),
    )
    subscriber.flush()

    assert sink.published == []


def test_tokens_event_stamps_store_entries():
    """Bindings arrive before write-finished events (store publishes them
    at submission), so every STORE entry of a known chunk carries the
    chunk's token ids."""
    sink = _RecordingSink()
    subscriber = _subscriber(sink)

    rank1_key = ObjectKey(chunk_hash=_key(1).chunk_hash, model_name="m", kv_rank=1)
    _dispatch(
        subscriber,
        Event(
            event_type=EventType.MP_TOKENS,
            metadata={
                "chunk_hashes": [_key(1).chunk_hash],
                "token_chunks": [[1, 2]],
                "token_offsets": [0],
            },
        ),
        Event(
            event_type=EventType.L1_WRITE_FINISHED,
            metadata={
                "keys": [_key(1), rank1_key, _key(2)],
                "meta": [_meta(100), _meta(100), _meta(200)],
            },
        ),
        Event(
            event_type=EventType.L2_KEYS_STORED,
            metadata={"keys": [_key(1)], "sizes": [100], "backend": "fs"},
        ),
        Event(
            event_type=EventType.L1_KEYS_EVICTED,
            metadata={"keys": [_key(1)], "meta": [_meta(100)]},
        ),
    )
    subscriber.flush()

    [batches] = sink.published
    l1_store, l2_store, delete = batches
    # Every entry of the known chunk is stamped; unknown chunks stay empty.
    assert [e.token_ids for e in l1_store.entries] == [[1, 2], [1, 2], []]
    assert l2_store.entries[0].token_ids == [1, 2]
    # Deletes never carry tokens.
    assert delete.entries[0].token_ids == []
    # The chunk's position rides with its tokens, on every stamped entry.
    # The third key's chunk is unknown to the binding cache, so it carries no
    # position rather than claiming 0.
    assert [e.token_offset for e in l1_store.entries] == [0, 0, UNKNOWN_TOKEN_OFFSET]
    assert l2_store.entries[0].token_offset == 0


def test_tokens_event_stamps_the_chunks_offset():
    """Each chunk carries its own position, so a mid-sequence chunk is
    stamped with its offset rather than the batch's first."""
    sink = _RecordingSink()
    subscriber = _subscriber(sink)

    keys = [_key(1), _key(2)]
    _dispatch(
        subscriber,
        Event(
            event_type=EventType.MP_TOKENS,
            metadata={
                "chunk_hashes": [key.chunk_hash for key in keys],
                "token_chunks": [[1, 2], [3, 4]],
                "token_offsets": [256, 512],
            },
        ),
        Event(
            event_type=EventType.L1_WRITE_FINISHED,
            metadata={"keys": keys, "meta": [_meta(100)] * 2},
        ),
    )
    subscriber.flush()

    [batches] = sink.published
    store = batches[-1]
    assert [e.token_ids for e in store.entries] == [[1, 2], [3, 4]]
    assert [e.token_offset for e in store.entries] == [256, 512]


def test_token_binding_cache_evicts_oldest_down_to_half(monkeypatch):
    """Passing the bound drops the oldest bindings in one batch, down to
    half the bound, so the newest survive to stamp their STOREs."""
    monkeypatch.setattr(cache_events, "_TOKEN_BINDING_CACHE_SIZE", 2)
    sink = _RecordingSink()
    subscriber = CacheEventSubscriber(
        sink=sink,
        instance_id="node-a",
        incarnation=7,
        flush_interval=3600.0,
    )

    keys = [_key(1), _key(2), _key(3)]
    _dispatch(
        subscriber,
        Event(
            event_type=EventType.MP_TOKENS,
            metadata={
                "chunk_hashes": [key.chunk_hash for key in keys],
                "token_chunks": [[1, 2], [3, 4], [5, 6]],
                "token_offsets": [0, 256, 512],
            },
        ),
        Event(
            event_type=EventType.L1_WRITE_FINISHED,
            metadata={"keys": keys, "meta": [_meta(100)] * 3},
        ),
    )
    subscriber.flush()

    [batches] = sink.published
    store = batches[-1]
    # Bound 2 -> evict to 1: only the newest binding is left.
    assert [e.token_ids for e in store.entries] == [[], [], [5, 6]]


def test_token_binding_eviction_warns(monkeypatch):
    """Dropping bindings means later STOREs lose their token ids, so the
    subscriber says so."""
    monkeypatch.setattr(cache_events, "_TOKEN_BINDING_CACHE_SIZE", 2)
    warnings: list[str] = []
    # The module logger does not propagate (see ``lmcache.v1.common.logging``), so
    # record the call instead of relying on root-handler capture.
    monkeypatch.setattr(
        cache_events.logger,
        "warning",
        lambda msg, *args: warnings.append(msg % args),
    )
    subscriber = CacheEventSubscriber(
        sink=_RecordingSink(),
        instance_id="node-a",
        incarnation=7,
        flush_interval=3600.0,
    )
    _dispatch(
        subscriber,
        Event(
            event_type=EventType.MP_TOKENS,
            metadata={
                "chunk_hashes": [_key(i).chunk_hash for i in (1, 2, 3)],
                "token_chunks": [[1, 2], [3, 4], [5, 6]],
                "token_offsets": [0, 256, 512],
            },
        ),
    )
    assert warnings == [
        "Token binding cache hit its 2-entry bound: evicted the 2 oldest "
        "bindings; STORE events for those chunks carry no token ids "
        "(stores completing far behind their submission)"
    ]


def test_mismatched_token_chunks_raise():
    subscriber = _subscriber(_RecordingSink())
    with pytest.raises(ValueError):
        _dispatch(
            subscriber,
            Event(
                event_type=EventType.MP_TOKENS,
                metadata={
                    "chunk_hashes": [_key(1).chunk_hash, _key(2).chunk_hash],
                    "token_chunks": [[1, 2]],
                    "token_offsets": [0, 256],
                },
            ),
        )


def test_mismatched_token_offsets_raise():
    """Offsets are parallel to the chunks by construction, so a length
    mismatch is a publisher bug, not a degraded binding."""
    subscriber = _subscriber(_RecordingSink())
    with pytest.raises(ValueError):
        _dispatch(
            subscriber,
            Event(
                event_type=EventType.MP_TOKENS,
                metadata={
                    "chunk_hashes": [_key(1).chunk_hash, _key(2).chunk_hash],
                    "token_chunks": [[1, 2], [3, 4]],
                    "token_offsets": [0],
                },
            ),
        )


def test_l1_events_split_batches_by_medium():
    """A hybrid DRAM+DAX store emits one batch per medium, and deletes
    target the same per-medium identity the stores reported."""
    sink = _RecordingSink()
    subscriber = _subscriber(sink)

    _dispatch(
        subscriber,
        Event(
            event_type=EventType.L1_WRITE_FINISHED,
            metadata={
                "keys": [_key(1), _key(2), _key(3)],
                "meta": [
                    _meta(100, L1BackendType.DRAM),
                    _meta(200, L1BackendType.DEVDAX),
                    _meta(300, L1BackendType.DRAM),
                ],
            },
        ),
        Event(
            event_type=EventType.L1_KEYS_EVICTED,
            metadata={"keys": [_key(2)], "meta": [_meta(200, L1BackendType.DEVDAX)]},
        ),
    )
    subscriber.flush()

    [batches] = sink.published
    assert [(b.event_type, b.backend) for b in batches] == [
        (CacheEventType.STORE, "dram"),
        (CacheEventType.STORE, "devdax"),
        (CacheEventType.DELETE, "devdax"),
    ]
    dram_store, devdax_store, devdax_delete = batches
    assert [e.size_bytes for e in dram_store.entries] == [100, 300]
    assert [e.size_bytes for e in devdax_store.entries] == [200]
    assert devdax_delete.entries[0].key == _key(2).to_encoded_object_key()


def test_l1_access_batches_have_empty_backend():
    """ACCESS refreshes key-level recency only, so its batches carry no
    placement identity: the backend is empty by contract."""
    sink = _RecordingSink()
    subscriber = _subscriber(sink)
    _dispatch(
        subscriber,
        Event(
            event_type=EventType.L1_KEYS_ACCESSED,
            metadata={"keys": [_key(1), _key(2)]},
        ),
    )
    subscriber.flush()
    [[batch]] = sink.published
    assert batch.event_type == CacheEventType.ACCESS
    assert batch.tier == Tier.L1
    assert batch.backend == ""
    assert all(e.size_bytes == 0 for e in batch.entries)


def test_read_finished_is_not_consumed():
    """L1_READ_FINISHED is covered by the request-end unified touch
    (L1_KEYS_ACCESSED); consuming both would duplicate ACCESS events."""
    subscriber = _subscriber(_RecordingSink())
    assert EventType.L1_READ_FINISHED not in subscriber.get_subscriptions()


def test_l2_events_map_with_backend_and_sizes():
    sink = _RecordingSink()
    subscriber = _subscriber(sink)

    _dispatch(
        subscriber,
        Event(
            event_type=EventType.L2_KEYS_STORED,
            metadata={"keys": [_key(1), _key(2)], "sizes": [100, 200], "backend": "fs"},
        ),
        Event(
            event_type=EventType.L2_KEYS_ACCESSED,
            metadata={"keys": [_key(1)], "backend": "fs"},
        ),
        Event(
            event_type=EventType.L2_KEYS_DELETED,
            metadata={"keys": [_key(2)], "backend": "fs"},
        ),
    )
    subscriber.flush()

    [batches] = sink.published
    assert [b.event_type for b in batches] == [
        CacheEventType.STORE,
        CacheEventType.ACCESS,
        CacheEventType.DELETE,
    ]
    store, access, delete = batches
    assert [e.size_bytes for e in store.entries] == [100, 200]
    assert access.entries[0].key == _key(1).to_encoded_object_key()
    assert delete.entries[0].key == _key(2).to_encoded_object_key()
    assert all(b.tier == Tier.L2 and b.backend == "fs" for b in batches)


def test_l2_shared_flag_rides_the_batch():
    """An adapter mounting a shared pool tags its events; the subscriber
    keeps shared and private runs in distinct batches."""
    sink = _RecordingSink()
    subscriber = _subscriber(sink)
    _dispatch(
        subscriber,
        Event(
            event_type=EventType.L2_KEYS_STORED,
            metadata={
                "keys": [_key(1)],
                "sizes": [100],
                "backend": "fs",
                "shared": True,
            },
        ),
        Event(
            event_type=EventType.L2_KEYS_STORED,
            metadata={"keys": [_key(2)], "sizes": [200], "backend": "fs"},
        ),
    )
    subscriber.flush()
    [batches] = sink.published
    assert [(b.backend, b.shared) for b in batches] == [
        ("fs", True),
        ("fs", False),
    ]


def test_interleaved_events_preserve_total_order():
    # store k1, delete k1, re-store k1: the re-store must not be
    # reordered before the delete, or the directory ends up empty.
    sink = _RecordingSink()
    subscriber = _subscriber(sink)

    _dispatch(
        subscriber,
        Event(
            event_type=EventType.L2_KEYS_STORED,
            metadata={"keys": [_key(1)], "sizes": [100], "backend": "fs"},
        ),
        Event(
            event_type=EventType.L2_KEYS_DELETED,
            metadata={"keys": [_key(1)], "backend": "fs"},
        ),
        Event(
            event_type=EventType.L2_KEYS_STORED,
            metadata={"keys": [_key(1)], "sizes": [150], "backend": "fs"},
        ),
    )
    subscriber.flush()

    [batches] = sink.published
    assert [b.event_type for b in batches] == [
        CacheEventType.STORE,
        CacheEventType.DELETE,
        CacheEventType.STORE,
    ]
    assert [b.seq for b in batches] == [1, 2, 3]


def test_mismatched_l1_meta_raises():
    subscriber = _subscriber(_RecordingSink())
    with pytest.raises(ValueError):
        _dispatch(
            subscriber,
            Event(
                event_type=EventType.L1_WRITE_FINISHED,
                metadata={"keys": [_key(1), _key(2)], "meta": [_meta(100)]},
            ),
        )


# -- Emitter flush / seq semantics --------------------------------------------


def test_flush_with_empty_buffer_publishes_nothing():
    sink = _RecordingSink()
    _subscriber(sink).flush()
    assert sink.published == []


def test_publish_failure_drops_batches_and_leaves_a_seq_gap():
    # Failed flushes consume their seq numbers so the ingest gate sees a
    # gap and can flag the instance for replay.
    sink = _RecordingSink()
    subscriber = _subscriber(sink)

    _dispatch(
        subscriber,
        Event(
            event_type=EventType.L2_KEYS_STORED,
            metadata={"keys": [_key(1)], "sizes": [100], "backend": "fs"},
        ),
    )
    sink.fail_next = True
    subscriber.flush()
    assert sink.published == []

    _dispatch(
        subscriber,
        Event(
            event_type=EventType.L2_KEYS_STORED,
            metadata={"keys": [_key(2)], "sizes": [200], "backend": "fs"},
        ),
    )
    subscriber.flush()
    [[batch]] = sink.published
    assert batch.seq == 2


def test_batches_built_after_a_loss_carry_the_dropped_total():
    sink = _RecordingSink()
    subscriber = _subscriber(sink)
    _dispatch(
        subscriber,
        Event(
            event_type=EventType.L2_KEYS_STORED,
            metadata={"keys": [_key(1), _key(2)], "sizes": [100, 100], "backend": "fs"},
        ),
    )
    sink.fail_next = True
    subscriber.flush()

    _dispatch(
        subscriber,
        Event(
            event_type=EventType.L2_KEYS_STORED,
            metadata={"keys": [_key(3)], "sizes": [100], "backend": "fs"},
        ),
    )
    subscriber.flush()

    [[batch]] = sink.published
    assert batch.dropped_events == 2


def test_batches_before_any_loss_carry_no_dropped_events():
    sink = _RecordingSink()
    subscriber = _subscriber(sink)
    _dispatch(
        subscriber,
        Event(
            event_type=EventType.L2_KEYS_STORED,
            metadata={"keys": [_key(1)], "sizes": [100], "backend": "fs"},
        ),
    )
    subscriber.flush()

    [[batch]] = sink.published
    assert batch.dropped_events == 0


def test_negative_flush_interval_rejected():
    with pytest.raises(ValueError):
        _subscriber(_RecordingSink(), flush_interval=-1.0)


def test_events_self_pace_flushing():
    """With interval 0 every event flushes; a long interval holds events
    back until an explicit flush."""
    store_event = Event(
        event_type=EventType.L2_KEYS_STORED,
        metadata={"keys": [_key(1)], "sizes": [100], "backend": "fs"},
    )
    eager_sink = _RecordingSink()
    _dispatch(_subscriber(eager_sink, flush_interval=0.0), store_event, store_event)
    assert len(eager_sink.published) == 2

    lazy_sink = _RecordingSink()
    _dispatch(_subscriber(lazy_sink), store_event)
    assert lazy_sink.published == []


def test_eviction_tick_flushes_buffered_tail():
    """A buffered tail (burst-ending events) is flushed by the eviction
    loop's tick once the flush interval elapses, without new cache
    events."""
    # Standard
    import time as _time

    sink = _RecordingSink()
    subscriber = _subscriber(sink, flush_interval=0.05)
    _dispatch(
        subscriber,
        Event(
            event_type=EventType.L2_KEYS_STORED,
            metadata={"keys": [_key(1)], "sizes": [100], "backend": "fs"},
        ),
    )
    assert sink.published == []  # interval not yet elapsed: tail buffered
    _time.sleep(0.06)
    _dispatch(
        subscriber,
        Event(event_type=EventType.L1_EVICTION_LOOP_TICK, metadata={"usage": 0.0}),
    )
    assert len(sink.published) == 1


def test_shutdown_flushes_and_closes_sink():
    sink = _RecordingSink()
    subscriber = _subscriber(sink)
    _dispatch(
        subscriber,
        Event(
            event_type=EventType.L2_KEYS_STORED,
            metadata={"keys": [_key(1)], "sizes": [100], "backend": "fs"},
        ),
    )
    subscriber.shutdown()
    assert len(sink.published) == 1
    assert sink.closed is True


# -- Bus integration -----------------------------------------------------------


def test_subscriber_on_a_real_bus_flushes_on_events():
    """End-to-end through a real EventBus: published events reach the
    sink via the drain thread's event callbacks, with no dedicated
    emission thread."""
    sink = _RecordingSink()
    bus = EventBus(EventBusConfig(enabled=True))
    bus.register_subscriber(_subscriber(sink, flush_interval=0.0))
    bus.start()
    try:
        bus.publish(
            Event(
                event_type=EventType.L1_WRITE_FINISHED,
                metadata={"keys": [_key(1)], "meta": [_meta(100)]},
            )
        )
        waiter = threading.Event()
        for _ in range(100):
            if sink.published:
                break
            waiter.wait(0.05)
        assert sink.published, "event-driven flush never delivered the batch"
        [[batch]] = sink.published
        assert batch.event_type == CacheEventType.STORE
        assert batch.entries[0].size_bytes == 100
    finally:
        bus.stop()
    # Shutdown closed the sink via the subscriber hook.
    assert sink.closed is True


def test_bus_stop_flushes_buffered_events():
    """Events recorded but not yet flushed are delivered by the
    subscriber's shutdown hook during ``EventBus.stop()``."""
    sink = _RecordingSink()
    bus = EventBus(EventBusConfig(enabled=True))
    bus.register_subscriber(_subscriber(sink))
    bus.start()
    bus.publish(
        Event(
            event_type=EventType.L2_KEYS_STORED,
            metadata={"keys": [_key(1)], "sizes": [64], "backend": "fs"},
        )
    )
    bus.stop()
    assert len(sink.published) == 1
    assert sink.closed is True


# -- HTTP sink end-to-end -------------------------------------------------------


class _SyncASGITransport(httpx.BaseTransport):
    """Bridge httpx's sync client onto an in-process ASGI app."""

    def __init__(self, asgi: httpx.ASGITransport) -> None:
        self._asgi = asgi

    def handle_request(self, request: httpx.Request) -> httpx.Response:
        async def _roundtrip() -> tuple[int, httpx.Headers, bytes]:
            response = await self._asgi.handle_async_request(request)
            content = await response.aread()
            return response.status_code, response.headers, content

        status_code, headers, content = asyncio.run(_roundtrip())
        return httpx.Response(status_code=status_code, headers=headers, content=content)


def test_http_sink_feeds_the_directory_end_to_end():
    """Subscriber events -> emitter -> HTTP sink -> coordinator app ->
    directory lookup."""
    config = MPCoordinatorConfig(health_check_interval=0.0, eviction_check_interval=0.0)
    asgi = httpx.ASGITransport(app=create_app(config))

    sink = HttpCacheEventSink("http://coordinator")
    # Point the sink's client at the in-process app (same public API).
    sink._client = httpx.Client(  # noqa: SLF001 — test-only transport swap
        transport=_SyncASGITransport(asgi), base_url="http://coordinator"
    )
    subscriber = _subscriber(sink, incarnation=3)
    _dispatch(
        subscriber,
        Event(
            event_type=EventType.L2_KEYS_STORED,
            metadata={"keys": [_key(1), _key(2)], "sizes": [100, 200], "backend": "fs"},
        ),
        Event(
            event_type=EventType.L2_KEYS_DELETED,
            metadata={"keys": [_key(2)], "backend": "fs"},
        ),
    )
    subscriber.shutdown()

    async def _verify() -> None:
        async with httpx.AsyncClient(
            transport=asgi, base_url="http://coordinator"
        ) as client:
            resp = await client.post(
                "/directory/lookup",
                json={
                    "keys": [
                        asdict(_key(1).to_encoded_object_key()),
                        asdict(_key(2).to_encoded_object_key()),
                    ]
                },
            )
            resp.raise_for_status()
            results = resp.json()["results"]
            [placement] = results[0]["placements"]
            assert placement["instance_id"] == "node-a"
            assert placement["incarnation"] == 3
            assert placement["tier"] == "l2"
            assert placement["backend"] == "fs"
            assert placement["size_bytes"] == 100
            assert results[1]["placements"] == []

            stats = (await client.get("/directory/stats")).json()
            assert stats["num_keys"] == 1
            assert stats["num_placements"] == 1

    asyncio.run(_verify())


def test_token_bindings_feed_the_key_directory_end_to_end():
    """Token-binding event + store events -> emitter -> HTTP sink ->
    coordinator app -> key directory bindings."""
    config = MPCoordinatorConfig(
        health_check_interval=0.0,
        eviction_check_interval=0.0,
        enable_blend_lookup=True,
        chunk_size=2,
    )
    app = create_app(config)
    asgi = httpx.ASGITransport(app=app)

    sink = HttpCacheEventSink("http://coordinator")
    sink._client = httpx.Client(  # noqa: SLF001 — test-only transport swap
        transport=_SyncASGITransport(asgi), base_url="http://coordinator"
    )
    subscriber = _subscriber(sink)
    _dispatch(
        subscriber,
        Event(
            event_type=EventType.MP_TOKENS,
            metadata={
                "chunk_hashes": [_key(1).chunk_hash, _key(2).chunk_hash],
                "token_chunks": [[1, 2], [3, 4]],
                "token_offsets": [0, 256],
            },
        ),
        Event(
            event_type=EventType.L2_KEYS_STORED,
            metadata={"keys": [_key(1), _key(2)], "sizes": [100, 200], "backend": "fs"},
        ),
    )
    subscriber.shutdown()

    key_directory = app.state.ctx.views.get(KeyDirectory)
    assert key_directory.get_token_ids([_key(1).chunk_hash, _key(2).chunk_hash]) == [
        (1, 2),
        (3, 4),
    ]
    # The offsets survive the emitter -> HTTP -> directory round trip, and
    # reach a match as the re-RoPE source position.
    (first,) = key_directory.blend_match(np.asarray([1, 2], dtype=np.uint64), NS)
    (second,) = key_directory.blend_match(np.asarray([3, 4], dtype=np.uint64), NS)
    assert (first.old_st, second.old_st) == (0, 256)


def test_http_sink_drops_and_counts_on_http_failure():
    sink = HttpCacheEventSink("http://127.0.0.1:1")  # nothing listens here
    batch = CacheEventBatch(
        instance_id="node-a",
        incarnation=1,
        seq=1,
        event_type=CacheEventType.STORE,
        tier=Tier.L2,
        backend="fs",
        entries=[_entry(1, 100)],
    )
    # Delivery runs on the sender thread so publish returns without blocking.
    sink.publish([batch])
    sink.close()
    assert sink.dropped_events == 1


def test_http_sink_counts_every_entry_of_a_failed_request_as_dropped():
    sink = HttpCacheEventSink("http://127.0.0.1:1")  # nothing listens here
    batches = [
        CacheEventBatch(
            instance_id="node-a",
            incarnation=1,
            seq=seq,
            event_type=CacheEventType.STORE,
            tier=Tier.L2,
            backend="fs",
            entries=entries,
        )
        for seq, entries in ((1, [_entry(1, 100)]), (2, [_entry(2, 1), _entry(3, 1)]))
    ]
    assert sink.dropped_events == 0

    sink.publish(batches)
    sink.close()

    assert sink.dropped_events == 3


def test_multi_sink_reports_the_drops_of_every_sink():
    first, second = _RecordingSink(), _RecordingSink()
    first.dropped, second.dropped = 2, 5

    assert MultiCacheEventSink([first, second]).dropped_events == 7


class _CountingSubscriber(EventSubscriber):
    """Subscriber that counts received ``L2_KEYS_STORED`` events."""

    def __init__(self, target: int) -> None:
        self._target = target
        self.count = 0
        self.done = threading.Event()

    def get_subscriptions(self) -> dict[EventType, EventCallback]:
        return {EventType.L2_KEYS_STORED: self._on_store}

    def _on_store(self, event: Event) -> None:
        self.count += 1
        if self.count >= self._target:
            self.done.set()


class _Coordinator(ThreadingHTTPServer):
    """Local ``POST /events`` endpoint that records what it is sent.

    Args:
        respond: Maps the first ``seq`` of a request to the HTTP status to
            answer with; ``0`` drops the connection without answering.
    """

    daemon_threads = True

    def __init__(self, respond: Callable[[int], int] = lambda seq: 200) -> None:
        super().__init__(("127.0.0.1", 0), _CoordinatorHandler)
        self.respond = respond
        self.url = f"http://127.0.0.1:{self.server_address[1]}"
        self.received: list[tuple[int, list[dict]]] = []
        self.entered = threading.Event()

    def __enter__(self) -> "_Coordinator":
        threading.Thread(target=self.serve_forever, daemon=True).start()
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.shutdown()
        self.server_close()

    def delivered_seqs(self) -> list[int]:
        """Return the seqs of the accepted requests, in arrival order."""
        return [
            batch["seq"]
            for status, batches in self.received
            if status == 200
            for batch in batches
        ]


class _CoordinatorHandler(BaseHTTPRequestHandler):
    server: _Coordinator

    def do_POST(self) -> None:
        body = self.rfile.read(int(self.headers["Content-Length"]))
        batches = json.loads(body)["batches"]
        self.server.entered.set()
        status = self.server.respond(batches[0]["seq"])
        self.server.received.append((status, batches))
        if status == 0:
            self.close_connection = True
            return
        self.send_response(status)
        self.send_header("Content-Length", "2")
        self.end_headers()
        self.wfile.write(b"{}")

    def log_message(self, format: str, *args: object) -> None:
        pass


def _wait_until(condition: Callable[[], bool], timeout: float = 5.0) -> bool:
    """Poll ``condition`` until it holds or ``timeout`` seconds pass."""
    deadline = time.monotonic() + timeout
    while not condition() and time.monotonic() < deadline:
        time.sleep(0.01)
    return condition()


def _store_batch(seq: int, backend: str = "fs") -> CacheEventBatch:
    """One L2 store batch carrying two entries."""
    return CacheEventBatch(
        instance_id="node-a",
        incarnation=1,
        seq=seq,
        event_type=CacheEventType.STORE,
        tier=Tier.L2,
        backend=backend,
        entries=[_entry(1, 100), _entry(2, 200)],
    )


def test_unresponsive_coordinator_does_not_stall_event_bus():
    """A coordinator that accepts TCP connections without answering must
    not stall unrelated subscribers on the EventBus drain thread."""
    listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    listener.bind(("127.0.0.1", 0))
    listener.listen(64)
    port = listener.getsockname()[1]
    stop_accept = threading.Event()
    accepted_event = threading.Event()
    accepted_lock = threading.Lock()
    accepted: list[socket.socket] = []

    def _accept_loop() -> None:
        listener.settimeout(0.05)
        while not stop_accept.is_set():
            try:
                conn, _ = listener.accept()
            except socket.timeout:
                continue
            except OSError:
                break
            with accepted_lock:
                accepted.append(conn)
            accepted_event.set()

    accept_thread = threading.Thread(target=_accept_loop, daemon=True)
    accept_thread.start()

    total_events = 2000
    sink = HttpCacheEventSink(f"http://127.0.0.1:{port}", timeout=2.0)
    counter = _CountingSubscriber(total_events)
    bus = EventBus(EventBusConfig(enabled=True))
    bus.register_subscriber(_subscriber(sink, flush_interval=0.0))
    bus.register_subscriber(counter)
    bus.start()
    try:
        store_event = Event(
            event_type=EventType.L2_KEYS_STORED,
            metadata={"keys": [_key(1)], "sizes": [100], "backend": "fs"},
        )
        bus.publish(store_event)
        assert accepted_event.wait(timeout=2.0), "sink never connected to coordinator"
        for _ in range(total_events - 1):
            bus.publish(store_event)
        assert counter.done.wait(timeout=5.0), (
            f"other subscriber only saw {counter.count}/{total_events} events"
        )
        assert bus.dropped_events_count() == 0
    finally:
        stop_accept.set()
        accept_thread.join(timeout=2.0)
        with accepted_lock:
            to_close = list(accepted)
            accepted.clear()
        for conn in to_close:
            conn.close()
        listener.close()
        close_start = time.monotonic()
        bus.stop()
        close_elapsed = time.monotonic() - close_start

    assert close_elapsed < 5.0
    assert sink.dropped_events > 0


def test_slow_sync_flush_does_not_immediately_reflush_next_event(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """After a flush that takes longer than ``flush_interval``, the very
    next event must wait another full interval before flushing again."""
    now = 100.0
    monkeypatch.setattr(cache_events.time, "monotonic", lambda: now)

    class _ClockAdvancingSink(_RecordingSink):
        def publish(self, batches: list[CacheEventBatch]) -> None:
            nonlocal now
            now += 0.08
            super().publish(batches)

    sink = _ClockAdvancingSink()
    subscriber = _subscriber(sink, flush_interval=0.05)
    store_event = Event(
        event_type=EventType.L2_KEYS_STORED,
        metadata={"keys": [_key(1)], "sizes": [100], "backend": "fs"},
    )
    now += 0.06
    _dispatch(subscriber, store_event)
    assert len(sink.published) == 1

    # Zero simulated time has passed since flush #1 finished.
    _dispatch(subscriber, store_event)
    assert len(sink.published) == 1

    now += 0.06
    _dispatch(subscriber, store_event)
    assert len(sink.published) == 2


def test_http_sink_raises_and_drops_when_queue_is_full(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Once the bounded queue is full, ``publish`` drops the new flush,
    increments ``dropped_events``, and raises ``CacheEventPublishError``."""
    monkeypatch.setattr(cache_events, "_HTTP_MAX_QUEUED_ENTRIES", 10)
    release = threading.Event()

    def _block(seq: int) -> int:
        release.wait(timeout=5.0)
        return 200

    with _Coordinator(_block) as coordinator:
        sink = HttpCacheEventSink(coordinator.url)
        sink.publish([_store_batch(1)])
        assert coordinator.entered.wait(timeout=2.0)
        with pytest.raises(CacheEventPublishError):
            for seq in range(2, 102):
                sink.publish([_store_batch(seq)])
        assert sink.dropped_events == 2
        release.set()
        sink.close()

    # Everything accepted before the drop still goes out.
    assert coordinator.delivered_seqs() == list(range(1, seq))
    assert sink.dropped_events == 2


def test_http_sink_queues_many_small_flushes_during_a_stall():
    """The queue is bounded by entries, so a short flush interval does not
    shorten the stall it absorbs."""
    release = threading.Event()

    def _block(seq: int) -> int:
        release.wait(timeout=5.0)
        return 200

    with _Coordinator(_block) as coordinator:
        sink = HttpCacheEventSink(coordinator.url)
        for seq in range(1, 101):
            sink.publish([_store_batch(seq)])
        release.set()
        sink.close()

    assert coordinator.delivered_seqs() == list(range(1, 101))
    assert sink.dropped_events == 0


def test_http_sink_raises_and_drops_after_close():
    """Publishing after ``close`` drops the entries and raises
    ``CacheEventPublishError``."""
    sink = HttpCacheEventSink("http://127.0.0.1:1")
    sink.close()
    with pytest.raises(CacheEventPublishError):
        sink.publish([_store_batch(1)])
    assert sink.dropped_events == 2


@pytest.mark.parametrize("failure", [503, 0], ids=["5xx", "connection-lost"])
def test_http_sink_retries_a_transient_failure_in_order(
    failure: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A flush that fails transiently is re-sent before any later flush."""
    monkeypatch.setattr(cache_events, "_HTTP_RETRY_INTERVAL", 0.02)
    failures = [failure, failure]

    def _fail_twice(seq: int) -> int:
        return failures.pop() if failures else 200

    with _Coordinator(_fail_twice) as coordinator:
        sink = HttpCacheEventSink(coordinator.url)
        for seq in (1, 2, 3):
            sink.publish([_store_batch(seq)])
        assert _wait_until(lambda: coordinator.delivered_seqs() == [1, 2, 3])
        sink.close()

    assert not failures
    assert sink.dropped_events == 0


def test_http_sink_does_not_retry_a_rejected_flush():
    """A 4xx answer is final: only that flush is dropped."""
    with _Coordinator(lambda seq: 422 if seq == 1 else 200) as coordinator:
        sink = HttpCacheEventSink(coordinator.url)
        sink.publish([_store_batch(1)])
        sink.publish([_store_batch(2)])
        assert _wait_until(lambda: coordinator.delivered_seqs() == [2])
        sink.close()

    assert [status for status, _ in coordinator.received] == [422, 200]
    assert sink.dropped_events == 2


def test_http_sink_gives_up_on_a_flush_that_keeps_failing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A flush the coordinator never accepts must not block later ones."""
    monkeypatch.setattr(cache_events, "_HTTP_RETRY_INTERVAL", 0.02)
    monkeypatch.setattr(cache_events, "_HTTP_RETRY_WINDOW", 0.1)
    with _Coordinator(lambda seq: 500 if seq == 1 else 200) as coordinator:
        sink = HttpCacheEventSink(coordinator.url)
        sink.publish([_store_batch(1)])
        sink.publish([_store_batch(2)])
        assert _wait_until(lambda: coordinator.delivered_seqs() == [2])
        sink.close()

    assert sink.dropped_events == 2


def test_http_sink_close_drops_queued_flushes_past_deadline():
    """``close`` returns in bounded time and counts what it left behind."""
    release = threading.Event()
    attempted: list[int] = []

    def _block(seq: int) -> int:
        attempted.append(seq)
        release.wait(timeout=5.0)
        return 200

    with _Coordinator(_block) as coordinator:
        sink = HttpCacheEventSink(coordinator.url, timeout=0.1)
        for seq in range(1, 11):
            sink.publish([_store_batch(seq)])
        assert coordinator.entered.wait(timeout=2.0)
        started = time.monotonic()
        sink.close()
        assert time.monotonic() - started < 1.2
        release.set()

    assert len(attempted) < 10
    assert sink.dropped_events == 20


def test_http_sink_close_does_not_wait_out_the_retry_interval(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``close`` wakes a sender that is waiting to retry."""
    monkeypatch.setattr(cache_events, "_HTTP_RETRY_INTERVAL", 30.0)
    with _Coordinator(lambda seq: 503) as coordinator:
        sink = HttpCacheEventSink(coordinator.url)
        sink.publish([_store_batch(1)])
        assert _wait_until(lambda: len(coordinator.received) == 1)
        started = time.monotonic()
        sink.close()
        assert time.monotonic() - started < 2.0

    assert sink.dropped_events == 2


def test_http_sink_survives_a_flush_it_cannot_encode():
    """An unexpected error drops only that flush; later ones still go out."""
    with _Coordinator() as coordinator:
        sink = HttpCacheEventSink(coordinator.url)
        sink.publish([_store_batch(1, backend="\ud800")])
        sink.publish([_store_batch(2)])
        assert _wait_until(lambda: coordinator.delivered_seqs() == [2])
        sink.close()

    assert sink.dropped_events == 2


# -- Capacity declarations ----------------------------------------------------


def _snapshot(*modules: ModuleMemoryCapacity) -> CapacitySnapshot:
    """A capacity snapshot as StorageManager publishes it."""
    return CapacitySnapshot(modules=tuple(modules))


def _capacity_event(snapshot: CapacitySnapshot) -> Event:
    """The bus event StorageManager emits on a topology change."""
    return Event(
        event_type=EventType.SM_CAPACITY_CHANGED,
        metadata={"snapshot": snapshot},
    )


def test_a_declaration_becomes_one_config_batch_per_compartment():
    sink = _RecordingSink()
    subscriber = _subscriber(sink)

    _dispatch(
        subscriber,
        _capacity_event(
            _snapshot(
                ModuleMemoryCapacity(Tier.L1, "dram", 40 * (1 << 30), False),
                ModuleMemoryCapacity(Tier.L2, "s3", 0, True),
            )
        ),
    )
    subscriber.flush()

    batches = sink.published[0]
    assert [b.event_type for b in batches] == [CacheEventType.CONFIG] * 2
    assert [(b.tier, b.backend, b.capacity_bytes, b.shared) for b in batches] == [
        (Tier.L1, "dram", 40 * (1 << 30), False),
        (Tier.L2, "s3", 0, True),
    ]
    # One declaration, so one revision -- that is what lets the coordinator
    # tell a fresh declaration from a continuation.
    assert {b.capacity_revision for b in batches} == {1}
    # A declaration carries no placements.
    assert all(b.entries == [] for b in batches)


def test_config_batches_share_the_seq_space_with_placements():
    # They ride the same stream, so a reused seq would be dropped as a
    # duplicate by the gate.
    sink = _RecordingSink()
    subscriber = _subscriber(sink)

    _dispatch(
        subscriber,
        _capacity_event(
            _snapshot(ModuleMemoryCapacity(Tier.L1, "dram", 8 * (1 << 30), False))
        ),
        Event(
            event_type=EventType.L1_WRITE_FINISHED,
            metadata={"keys": [_key(1)], "meta": [_meta(100)]},
        ),
    )
    subscriber.flush()

    batches = sink.published[0]
    assert [b.seq for b in batches] == [1, 2]
    # Declaration first, so the denominator lands before the bytes.
    assert batches[0].event_type == CacheEventType.CONFIG
    assert batches[1].event_type == CacheEventType.STORE


def test_a_newer_declaration_supersedes_an_unflushed_one():
    sink = _RecordingSink()
    subscriber = _subscriber(sink)

    _dispatch(
        subscriber,
        _capacity_event(
            _snapshot(ModuleMemoryCapacity(Tier.L1, "dram", 8 * (1 << 30), False))
        ),
        _capacity_event(
            _snapshot(ModuleMemoryCapacity(Tier.L1, "dram", 16 * (1 << 30), False))
        ),
    )
    subscriber.flush()

    batches = sink.published[0]
    assert [b.capacity_bytes for b in batches] == [16 * (1 << 30)]
    # Coalesced into one declaration, so one revision -- not two burnt.
    assert batches[0].capacity_revision == 1


def test_a_declaration_survives_a_publish_failure():
    # The whole topology, so resending repairs it; a byte delta could not.
    sink = _RecordingSink()
    subscriber = _subscriber(sink)

    _dispatch(
        subscriber,
        _capacity_event(
            _snapshot(ModuleMemoryCapacity(Tier.L1, "dram", 8 * (1 << 30), False))
        ),
    )
    sink.fail_next = True
    subscriber.flush()
    assert sink.published == []

    # Re-emitted at a fresh revision; the coordinator takes the newer one.
    subscriber.flush()
    assert [b.capacity_revision for b in sink.published[0]] == [2]


def test_a_declaration_survives_a_transient_coordinator_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Delivery fails after publish() returned, so the subscriber cannot
    # restore the declaration; the sink has to get it through.
    monkeypatch.setattr(cache_events, "_HTTP_RETRY_INTERVAL", 0.02)
    failures = [503]

    def _fail_once(seq: int) -> int:
        return failures.pop() if failures else 200

    with _Coordinator(_fail_once) as coordinator:
        subscriber = _subscriber(HttpCacheEventSink(coordinator.url))
        _dispatch(
            subscriber,
            _capacity_event(
                _snapshot(ModuleMemoryCapacity(Tier.L1, "dram", 8 * (1 << 30), False))
            ),
        )
        subscriber.flush()
        assert _wait_until(lambda: coordinator.delivered_seqs() == [1])
        subscriber.shutdown()

    status, batches = coordinator.received[-1]
    assert (status, batches[0]["event_type"]) == (200, CacheEventType.CONFIG.value)


@pytest.mark.parametrize("failure", [503, 422], ids=["outage", "rejected"])
def test_a_declaration_outlives_the_flush_that_carried_it(
    failure: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Nothing else repeats the declaration: the server re-registers only if
    # the coordinator timed it out.
    monkeypatch.setattr(cache_events, "_HTTP_RETRY_INTERVAL", 0.02)
    monkeypatch.setattr(cache_events, "_HTTP_RETRY_WINDOW", 0.1)
    recovered = threading.Event()

    with _Coordinator(lambda seq: 200 if recovered.is_set() else failure) as server:
        sink = HttpCacheEventSink(server.url)
        subscriber = _subscriber(sink)
        _dispatch(
            subscriber,
            _capacity_event(
                _snapshot(ModuleMemoryCapacity(Tier.L1, "dram", 8 * (1 << 30), False))
            ),
            Event(
                event_type=EventType.L1_WRITE_FINISHED,
                metadata={"keys": [_key(1)], "meta": [_meta(100)]},
            ),
        )
        subscriber.flush()
        assert _wait_until(lambda: sink.dropped_events == 1)
        recovered.set()
        # Only the declaration is left; the store was dropped with the flush.
        assert _wait_until(lambda: server.delivered_seqs() == [1])
        subscriber.shutdown()

    assert sink.dropped_events == 1


# -- maybe_create_cache_event_subscriber ---------------------------------------------


def _capture_subscriber(monkeypatch: pytest.MonkeyPatch) -> MagicMock:
    """Replace the subscriber class so the test can read what it was built with."""
    factory = MagicMock(return_value=MagicMock())
    monkeypatch.setattr(cache_events, "CacheEventSubscriber", factory)
    return factory


def test_no_destination_builds_no_subscriber(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        cache_events, "get_active_trace_recorder", MagicMock(return_value=None)
    )
    assert (
        cache_events.maybe_create_cache_event_subscriber(
            MPServerConfig(),
            HTTPFrontendConfig(),
            CoordinatorConfig(),
            mq_port=0,
        )
        is None
    )


def test_events_trace_alone_builds_a_subscriber_with_a_trace_sink(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    """No coordinator URL at all: the trace is the only sink, and the file
    opens with a start mark carrying the server's identity."""
    recorder = EventsTraceRecorder(str(tmp_path / "e.lct"), level_meta={})
    monkeypatch.setattr(
        cache_events,
        "get_active_trace_recorder",
        MagicMock(return_value=recorder),
    )
    factory = _capture_subscriber(monkeypatch)
    mp_config = MPServerConfig(instance_id="node-a")

    subscriber = cache_events.maybe_create_cache_event_subscriber(
        mp_config,
        HTTPFrontendConfig(http_port=8123),
        CoordinatorConfig(),
        mq_port=19001,
    )
    recorder.close()

    assert subscriber is factory.return_value
    kwargs = factory.call_args.kwargs
    assert isinstance(kwargs["sink"], TraceCacheEventSink)
    assert kwargs["instance_id"] == "node-a"
    with TraceReader(str(tmp_path / "e.lct")) as reader:
        records = list(reader.records())
    assert [r.qualname for r in records] == [EVENTS_TRACE_LIFECYCLE]
    assert records[0].args["phase"] == "start"
    assert records[0].args["instance_id"] == "node-a"
    assert records[0].args["http_port"] == 8123
    assert records[0].args["mq_port"] == 19001
    assert records[0].args["incarnation"] == kwargs["incarnation"]


def test_coordinator_and_trace_together_fan_out(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    recorder = EventsTraceRecorder(str(tmp_path / "e.lct"), level_meta={})
    monkeypatch.setattr(
        cache_events,
        "get_active_trace_recorder",
        MagicMock(return_value=recorder),
    )
    coordinator_sink = MagicMock(spec=CacheEventSink)
    monkeypatch.setattr(
        cache_events,
        "create_cache_event_sink",
        MagicMock(return_value=coordinator_sink),
    )
    factory = _capture_subscriber(monkeypatch)

    cache_events.maybe_create_cache_event_subscriber(
        MPServerConfig(),
        HTTPFrontendConfig(),
        CoordinatorConfig(url="http://coordinator:9300", event_reporting=True),
        mq_port=0,
    )
    recorder.close()

    assert isinstance(factory.call_args.kwargs["sink"], MultiCacheEventSink)


def test_reporting_without_http_frontend_records_only_the_trace(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    """Without the HTTP frontend there is nothing to register with the
    coordinator, so its sink is not built even when reporting is on."""
    recorder = EventsTraceRecorder(str(tmp_path / "e.lct"), level_meta={})
    monkeypatch.setattr(
        cache_events,
        "get_active_trace_recorder",
        MagicMock(return_value=recorder),
    )
    create_sink = MagicMock()
    monkeypatch.setattr(cache_events, "create_cache_event_sink", create_sink)
    factory = _capture_subscriber(monkeypatch)

    cache_events.maybe_create_cache_event_subscriber(
        MPServerConfig(),
        None,
        CoordinatorConfig(url="http://coordinator:9300", event_reporting=True),
        mq_port=0,
    )
    recorder.close()

    create_sink.assert_not_called()
    assert isinstance(factory.call_args.kwargs["sink"], TraceCacheEventSink)
