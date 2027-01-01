# SPDX-License-Identifier: Apache-2.0
"""Native STORE metadata is retained independently of the legacy event records."""

# Standard
from dataclasses import replace
from typing import Any

# Third Party
import pytest

# First Party
from lmcache.v1.common.custom_types import (
    EventBinding,
    IPCCacheServerKey,
    KVEventProfile,
)
from lmcache.v1.mp_observability.event import Event, EventType
from lmcache.v1.mp_observability.event_bus import EventBus, EventBusConfig
from lmcache.v1.transport.errors import InvalidRequestError
from lmcache.v1.transport.grpc.method_registry import get_method_codec_registry
from tests.v1.multiprocess.test_worker_liveness import (
    _bind_kv,
    _event_key,
    _event_module,
    _publish_kv,
)

PROFILE = KVEventProfile("native-v1", 2)


@pytest.mark.parametrize("hashes", [(b"a", b"b"), (-4, -1), (2**64 - 2, 2**64 - 1)])
def test_store_binding_wire_preserves_native_hashes(hashes: tuple[Any, Any]) -> None:
    key = IPCCacheServerKey.from_token_ids(
        "model", 1, 0, (1, 2, 3, 4), start=0, end=4, request_id="id"
    )
    bound = replace(key, event_bindings=(EventBinding(PROFILE, hashes, hashes[0]),))
    assert bound == key
    assert not bound.no_worker_id_version().event_bindings
    codec = get_method_codec_registry().by_full_name[
        "lmcache.mp.LMCacheDrivenService.Store"
    ]
    for original in (key, bound):
        wire = codec.request_encoder((original, 3, [[7]], b"event"), {})
        restored, *_ = codec.request_decoder(wire)
        assert restored.event_bindings == original.event_bindings
        assert restored.token_bytes == original.token_bytes


@pytest.mark.parametrize(("first", "last"), [("a", "b"), ("b", "a")])
def test_binding_lifetime_follows_transfers_and_l1_owners(
    first: str, last: str
) -> None:
    module, bus = _event_module()
    obj = _event_key(1)
    binding = EventBinding(PROFILE, (3, 5), None)
    key = IPCCacheServerKey.from_token_ids(
        "model", 1, 0, (10, 11, 12, 13), start=0, end=4, request_id="id"
    )
    key = replace(key, event_bindings=(binding,))
    _bind_kv(bus, [obj])
    module.bind_store(key, [obj], PROFILE, 4, "a")
    module.bind_store(key, [obj], PROFILE, 4, "b")
    _publish_kv(bus, EventType.MP_STORE_BINDINGS_RELEASED, transfer_key=first)
    _publish_kv(bus, EventType.MP_STORE_BINDINGS_RELEASED, transfer_key=first)
    assert module.get_store_binding(obj) == (binding, key.token_bytes)
    _publish_kv(bus, EventType.L1_WRITE_FINISHED, keys=[obj], l1_tag="one")
    _publish_kv(bus, EventType.L1_WRITE_FINISHED, keys=[obj], l1_tag="two")
    _publish_kv(bus, EventType.MP_STORE_BINDINGS_RELEASED, transfer_key=last)
    _publish_kv(bus, EventType.L1_KEYS_EVICTED, keys=[obj], l1_tag="one")
    assert module.get_store_binding(obj) == (binding, key.token_bytes)
    _publish_kv(bus, EventType.L1_KEYS_EVICTED, keys=[obj], l1_tag="two")
    assert module.get_store_binding(obj) is None
    events = module.read_kv_events("model", 0, 8).events
    assert [(e.kind, e.block_hashes) for e in events] == [
        ("stored", [obj.chunk_hash]),
        ("removed", [obj.chunk_hash]),
    ]


def test_conflict_rejects_an_entire_store_before_binding() -> None:
    module, bus = _event_module()
    first, second = _event_key(1), _event_key(2)
    key = IPCCacheServerKey.from_token_ids(
        "model", 1, 0, (1, 2, 3, 4), start=0, end=4, request_id="first"
    )
    a = EventBinding(PROFILE, (10, 11), None)
    b = EventBinding(PROFILE, (22, 23), 11)
    module.bind_store(replace(key, event_bindings=(a,)), [second], PROFILE, 4, "first")
    both = IPCCacheServerKey.from_token_ids(
        "model", 1, 0, tuple(range(8)), start=0, end=8, request_id="next"
    )
    with pytest.raises(InvalidRequestError, match="conflict"):
        module.bind_store(
            replace(both, event_bindings=(a, b)), [first, second], PROFILE, 4, "next"
        )
    assert module.get_store_binding(first) is None
    assert module.get_store_binding(second) == (a, key.token_bytes)
    _publish_kv(bus, EventType.MP_STORE_BINDINGS_RELEASED, transfer_key="first")
    assert module.get_store_binding(second) is None


def test_binding_slices_only_complete_chunks_and_checks_registered_profile() -> None:
    module, _ = _event_module()
    obj = _event_key(1)
    b = EventBinding(PROFILE, (12, 13), 11)
    key = IPCCacheServerKey.from_token_ids(
        "model", 1, 0, tuple(range(10)), start=4, end=10, request_id="slice"
    )
    bound = replace(key, event_bindings=(b,))
    for profile in (None, KVEventProfile("other", 2), KVEventProfile("native-v1", 4)):
        with pytest.raises(InvalidRequestError, match="profile"):
            module.bind_store(bound, [obj], profile, 4, "bad")
    with pytest.raises(InvalidRequestError, match="parent"):
        module.bind_store(
            replace(bound, event_bindings=(replace(b, parent_block_hash=None),)),
            [obj],
            PROFILE,
            4,
            "bad",
        )
    with pytest.raises(InvalidRequestError, match="unsalted"):
        module.bind_store(replace(bound, cache_salt="other"), [obj], PROFILE, 4, "bad")
    assert module.get_store_binding(obj) is None
    module.bind_store(bound, [obj], PROFILE, 4, "good")
    assert module.get_store_binding(obj) == (b, key.token_bytes[16:32])


def test_event_loss_discards_native_binding_even_with_pending_store() -> None:
    module, bus = _event_module(bus=EventBus(EventBusConfig(max_queue_size=0)))
    obj = _event_key(1)
    b = EventBinding(PROFILE, (1, 2), None)
    key = IPCCacheServerKey.from_token_ids(
        "model", 1, 0, (1, 2, 3, 4), start=0, end=4, request_id="lost"
    )
    module.bind_store(replace(key, event_bindings=(b,)), [obj], PROFILE, 4, "old")
    bus.publish(
        Event(EventType.MP_STORE_BINDINGS_RELEASED, metadata={"transfer_key": "old"})
    )
    with pytest.raises(InvalidRequestError, match="loss recovery"):
        module.bind_store(replace(key, event_bindings=(b,)), [obj], PROFILE, 4, "new")
    bus.stop()
    assert module.read_kv_events("model", 0, 8).lost
    assert module.get_store_binding(obj) is None


@pytest.mark.parametrize(
    "refill",
    [
        pytest.param(EventType.L1_WRITE_FINISHED, id="kv-refill"),
        pytest.param(EventType.L1_EVICTION_LOOP_TICK, id="non-kv-refill"),
    ],
)
def test_loss_recovery_readmits_a_bound_store_once_the_bus_drains(
    refill: EventType,
) -> None:
    """A drained bus readmits bound STOREs, whatever refilled it during loss.

    A producer can publish while the loss callback runs, so the queue is
    non-empty when the callback samples it.  Recovery must not depend on the
    refilled event being one the KV channel subscribes to: a bound STORE is
    rejected before it can emit any event of its own, so a rejection that
    outlives the drain locks the channel out for good.
    """
    bus = EventBus(EventBusConfig(max_queue_size=1))
    refilled = False

    def refill_during_loss() -> None:
        nonlocal refilled
        if not refilled:
            refilled = True
            bus.publish(Event(refill, metadata={"keys": [], "l1_tag": "_default"}))

    bus.subscribe_drops(refill_during_loss)
    module, _ = _event_module(bus=bus)
    obj = _event_key(1)
    binding = EventBinding(PROFILE, (1, 2), None)
    key = replace(
        IPCCacheServerKey.from_token_ids(
            "model", 1, 0, (1, 2, 3, 4), start=0, end=4, request_id="id"
        ),
        event_bindings=(binding,),
    )

    for i in range(3):  # Overflow, so the drop callback runs and refills the queue.
        bus.publish(Event(EventType.MP_LOOKUP, metadata={"l1_tag": str(i)}))
    bus.stop()  # Drains, then notifies the drop callback.
    bus.stop()  # Drains what the callback published.

    assert bus.queue_depth() == 0
    module.bind_store(key, [obj], PROFILE, 4, "after-drain")
    assert module.get_store_binding(obj) == (binding, key.token_bytes)


def test_handled_loss_notification_still_delivers_a_new_bound_store_release() -> None:
    """A repeat notification for a handled overflow must not discard events.

    The bus dispatches its queue before notifying drop callbacks, so recovery
    can end inside that drain and readmit a bound STORE.  The notification
    that follows belongs to the overflow already recorded: re-entering
    recovery there would discard the new STORE's release without clearing
    what it pinned, keeping the binding for the module's whole lifetime.
    """
    bus = EventBus(EventBusConfig(max_queue_size=1))
    transfer = "after-recovery"
    admitted = False

    def admit_once_recovery_ends() -> None:
        nonlocal admitted
        if admitted:
            return
        admitted = True
        module.bind_store(key, [obj], PROFILE, 4, transfer)
        bus.publish(
            Event(
                EventType.MP_STORE_BINDINGS_RELEASED,
                metadata={"transfer_key": transfer},
            )
        )

    bus.subscribe_drops(admit_once_recovery_ends)  # Runs before the module's.
    module, _ = _event_module(bus=bus)
    obj = _event_key(1)
    key = replace(
        IPCCacheServerKey.from_token_ids(
            "model", 1, 0, (1, 2, 3, 4), start=0, end=4, request_id="id"
        ),
        event_bindings=(EventBinding(PROFILE, (1, 2), None),),
    )

    bus.publish(
        Event(EventType.L1_WRITE_FINISHED, metadata={"keys": [], "l1_tag": "t"})
    )
    bus.publish(Event(EventType.MP_LOOKUP, metadata={"l1_tag": "t"}))  # Overflows.
    bus.stop()  # Recovers inside the drain, then notifies the drop callbacks.
    bus.stop()  # Drains the release the readmitted STORE published.

    assert admitted
    assert module.get_store_binding(obj) is None


_FIRST = EventBinding(PROFILE, (10, 11), None)
_SECOND = EventBinding(PROFILE, (12, 13), 11)


@pytest.mark.parametrize(
    ("start", "num_objects", "bindings", "match"),
    [
        pytest.param(
            0,
            2,
            (_FIRST, replace(_SECOND, parent_block_hash=99)),
            "parent",
            id="broken-chain",
        ),
        pytest.param(
            0,
            2,
            (_FIRST, replace(_SECOND, block_hashes=(12, 13, 14))),
            "geometry",
            id="wrong-hash-count",
        ),
        pytest.param(0, 2, (_FIRST,), "chunk range", id="missing-binding"),
        pytest.param(2, 1, (_SECOND,), "chunk range", id="unaligned-start"),
    ],
)
def test_malformed_bindings_reject_the_store_without_binding(
    start: int, num_objects: int, bindings: tuple[EventBinding, ...], match: str
) -> None:
    module, _ = _event_module()
    objects = [_event_key(i + 1) for i in range(num_objects)]
    end = start + 4 * num_objects
    key = IPCCacheServerKey.from_token_ids(
        "model", 1, 0, tuple(range(8)), start=start, end=end, request_id="bad"
    )
    with pytest.raises(InvalidRequestError, match=match):
        module.bind_store(
            replace(key, event_bindings=bindings), objects, PROFILE, 4, "bad"
        )
    assert all(module.get_store_binding(obj) is None for obj in objects)


@pytest.mark.parametrize(
    "build",
    [
        pytest.param(lambda: EventBinding(PROFILE, (), None), id="empty"),
        pytest.param(
            lambda: EventBinding(PROFILE, [1, 2], None),  # type: ignore[arg-type]
            id="mutable-hashes",
        ),
        pytest.param(lambda: EventBinding(PROFILE, (1, b"x"), None), id="mixed"),
        pytest.param(lambda: EventBinding(PROFILE, (1, 2), b"p"), id="mixed-parent"),
        pytest.param(lambda: EventBinding(PROFILE, (2**64, 1), None), id="above-u64"),
        pytest.param(
            lambda: EventBinding(PROFILE, (-(2**63) - 1, 1), None), id="below-i64"
        ),
        pytest.param(
            lambda: replace(
                IPCCacheServerKey.from_token_ids(
                    "model", 1, 0, (1, 2), start=0, end=2, request_id="id"
                ),
                event_bindings=[_FIRST],  # type: ignore[arg-type]
            ),
            id="mutable-bindings",
        ),
    ],
)
def test_invalid_binding_values_fail_at_construction(build: Any) -> None:
    with pytest.raises(ValueError):
        build()


def test_child_binding_survives_parent_eviction() -> None:
    module, bus = _event_module()
    first, child = _event_key(1), _event_key(2)
    a = EventBinding(PROFILE, (10, 11), None)
    b = EventBinding(PROFILE, (22, 23), 11)
    key = IPCCacheServerKey.from_token_ids(
        "model", 1, 0, tuple(range(8)), start=0, end=8, request_id="pair"
    )
    key = replace(key, event_bindings=(a, b))
    _bind_kv(bus, [first, child])
    module.bind_store(key, [first, child], PROFILE, 4, "pair")
    _publish_kv(bus, EventType.L1_WRITE_FINISHED, keys=[first, child])
    _publish_kv(bus, EventType.MP_STORE_BINDINGS_RELEASED, transfer_key="pair")
    assert module.get_store_binding(first) == (a, key.token_bytes[:16])
    assert module.get_store_binding(child) == (b, key.token_bytes[16:])

    _publish_kv(bus, EventType.L1_KEYS_EVICTED, keys=[first])
    assert module.get_store_binding(first) is None
    assert module.get_store_binding(child) == (b, key.token_bytes[16:])
    _publish_kv(bus, EventType.L1_KEYS_EVICTED, keys=[child])
    assert module.get_store_binding(child) is None
