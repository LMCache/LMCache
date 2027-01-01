# SPDX-License-Identifier: Apache-2.0
"""Tests for the coordinator's cache-event ingest gate: seq dedup, gap
detection, incarnation fencing, and what each of those hands to the
registered consumers."""

# Standard
from collections.abc import Callable
import threading
import time

# Third Party
import pytest

# First Party
from lmcache.v1.common.errors import LMCacheTimeoutError
from lmcache.v1.distributed.api import ObjectKey, Tier
from lmcache.v1.mp_coordinator.api import (
    CacheEventBatch,
    CacheEventEntry,
    CacheEventType,
)
from lmcache.v1.mp_coordinator.ingest.event_broadcaster import CacheEventBroadcaster
from lmcache.v1.mp_coordinator.ingest.event_gate import (
    EventGate,
    IngestResult,
)
from lmcache.v1.mp_coordinator.persistence.quiesce import QuiesceLock
from lmcache.v1.mp_coordinator.views.key_directory import KeyDirectory


class _RecordingConsumer:
    """Consumer that records the calls the gate makes on it."""

    def __init__(self) -> None:
        self.batches: list[CacheEventBatch] = []
        self.fenced: list[str] = []

    def consume(self, batch: CacheEventBatch) -> None:
        self.batches.append(batch)

    def fence_instance(self, instance_id: str) -> None:
        self.fenced.append(instance_id)


class _SlowFenceConsumer(_RecordingConsumer):
    """Consumer whose fence lasts until the test ends it, as the removal
    of a large instance's placements lasts."""

    def __init__(self) -> None:
        super().__init__()
        self.fence_started = threading.Event()
        self.end_fence = threading.Event()
        self.fences_running = 0
        self.most_fences_at_once = 0
        self.calls: list[str] = []

    def consume(self, batch: CacheEventBatch) -> None:
        super().consume(batch)
        self.calls.append(f"batch {batch.instance_id}/{batch.incarnation}")

    def fence_instance(self, instance_id: str) -> None:
        self.fences_running += 1
        self.most_fences_at_once = max(self.most_fences_at_once, self.fences_running)
        self.fence_started.set()
        assert self.end_fence.wait(timeout=10), "the test never ended the fence"
        self.fences_running -= 1
        super().fence_instance(instance_id)
        self.calls.append(f"fence {instance_id}")


def _start(action: Callable[[], object]) -> threading.Thread:
    """Run ``action`` on its own thread, as a source or a worker would."""
    thread = threading.Thread(target=action, daemon=True)
    thread.start()
    return thread


def _finish(thread: threading.Thread) -> None:
    """Wait for ``thread``; fail instead of hanging if it never ends."""
    thread.join(timeout=5)
    assert not thread.is_alive(), "blocked on the gate"


def _key(hash_byte: int) -> ObjectKey:
    return ObjectKey(chunk_hash=bytes([hash_byte]) * 4, model_name="m", kv_rank=0)


def _batch(
    instance_id: str = "node-a",
    incarnation: int = 1,
    seq: int = 1,
    event_type: CacheEventType = CacheEventType.STORE,
    tier: Tier = Tier.L1,
    backend: str = "dram",
    keys: list[ObjectKey] | None = None,
    size_bytes: int = 1024,
    shared: bool = False,
    dropped_events: int = 0,
    ts: float = 0.0,
) -> CacheEventBatch:
    return CacheEventBatch(
        instance_id=instance_id,
        incarnation=incarnation,
        seq=seq,
        event_type=event_type,
        tier=tier,
        backend=backend,
        entries=[
            CacheEventEntry(key=k.to_encoded_object_key(), size_bytes=size_bytes)
            for k in (keys or [_key(0xAA)])
        ],
        shared=shared,
        dropped_events=dropped_events,
        ts=ts,
    )


def _gate(*consumers: _RecordingConsumer | KeyDirectory) -> EventGate:
    broadcaster = CacheEventBroadcaster()
    for consumer in consumers:
        broadcaster.register_consumer(consumer)
    return EventGate(broadcaster, QuiesceLock())


def _loss(gate: EventGate, instance_id: str = "node-a") -> tuple[int, int, bool]:
    stream = gate.stats().streams[instance_id]
    return stream.missing_batches, stream.events_dropped, stream.gap_detected


# -- Admission ---------------------------------------------------------------


def test_admitted_batch_reaches_every_consumer():
    first, second = _RecordingConsumer(), _RecordingConsumer()
    gate = _gate(first, second)
    batch = _batch(keys=[_key(1)])

    assert gate.ingest(batch) == IngestResult.ADMITTED

    assert first.batches == [batch]
    assert second.batches == [batch]


def test_gate_with_no_consumers_admits():
    assert _gate().ingest(_batch()) == IngestResult.ADMITTED


def test_ingest_batches_forwards_in_source_order():
    consumer = _RecordingConsumer()
    gate = _gate(consumer)
    first = _batch(incarnation=1, seq=1)
    second = _batch(incarnation=1, seq=2)

    summary = gate.ingest_batches([first, second])

    assert summary.applied == 2
    assert summary.duplicates == 0
    assert summary.stale == 0
    assert consumer.batches == [first, second]


def test_ingest_batches_aggregates_outcomes():
    consumer = _RecordingConsumer()
    gate = _gate(consumer)
    current = _batch(incarnation=2, seq=1)
    fresh = _batch(incarnation=2, seq=2)

    summary = gate.ingest_batches(
        [
            current,
            _batch(incarnation=2, seq=1),
            _batch(incarnation=1, seq=9),
            fresh,
        ]
    )

    assert summary.applied == 2
    assert summary.duplicates == 1
    assert summary.stale == 1
    assert consumer.batches == [current, fresh]


def test_ingest_batches_preserves_incarnation_fencing():
    consumer = _RecordingConsumer()
    gate = _gate(consumer)

    summary = gate.ingest_batches(
        [
            _batch(incarnation=1, seq=1),
            _batch(incarnation=2, seq=1),
        ]
    )

    assert summary.applied == 2
    assert consumer.fenced == ["node-a"]


# -- Seq handling ------------------------------------------------------------


def test_duplicate_seq_is_dropped_before_the_consumers():
    consumer = _RecordingConsumer()
    gate = _gate(consumer)
    gate.ingest(_batch(seq=1, size_bytes=100))

    assert gate.ingest(_batch(seq=1, size_bytes=999)) == IngestResult.DUPLICATE
    assert len(consumer.batches) == 1


def test_replayed_older_seq_is_dropped():
    consumer = _RecordingConsumer()
    gate = _gate(consumer)
    gate.ingest(_batch(seq=1))
    gate.ingest(_batch(seq=2, event_type=CacheEventType.DELETE))

    assert gate.ingest(_batch(seq=1)) == IngestResult.DUPLICATE
    assert len(consumer.batches) == 2


def test_seq_gap_sets_the_gap_flag_but_admits():
    consumer = _RecordingConsumer()
    gate = _gate(consumer)
    gate.ingest(_batch(seq=1))

    assert gate.ingest(_batch(seq=5)) == IngestResult.ADMITTED

    stream = gate.stats().streams["node-a"]
    assert stream.gap_detected is True
    assert stream.last_seq == 5
    assert len(consumer.batches) == 2


def test_contiguous_seqs_do_not_flag_gap():
    gate = _gate()
    gate.ingest(_batch(seq=1))
    gate.ingest(_batch(seq=2))

    assert gate.stats().streams["node-a"].gap_detected is False


def test_each_instance_has_its_own_cursor():
    gate = _gate()
    gate.ingest(_batch(instance_id="node-a", seq=1))

    assert gate.ingest(_batch(instance_id="node-b", seq=1)) == IngestResult.ADMITTED
    assert set(gate.stats().streams) == {"node-a", "node-b"}


# -- Incarnation fencing -----------------------------------------------------


def test_new_incarnation_fences_consumers_before_admitting():
    consumer = _RecordingConsumer()
    gate = _gate(consumer)
    gate.ingest(_batch(incarnation=1, seq=1))

    assert gate.ingest(_batch(incarnation=2, seq=1)) == IngestResult.ADMITTED

    assert consumer.fenced == ["node-a"]
    stream = gate.stats().streams["node-a"]
    assert stream.incarnation == 2
    assert stream.last_seq == 1


def test_new_incarnation_drops_the_directory_l1_placements():
    directory = KeyDirectory()
    gate = _gate(directory)
    gate.ingest(_batch(incarnation=1, seq=1, keys=[_key(1), _key(2)]))

    gate.ingest(_batch(incarnation=2, seq=1, keys=[_key(3)]))

    assert directory.lookup([_key(1)]) == [[]]
    assert directory.lookup([_key(2)]) == [[]]
    [placements] = directory.lookup([_key(3)])
    assert placements[0].incarnation == 2


def test_fence_spares_other_instances_placements():
    directory = KeyDirectory()
    gate = _gate(directory)
    gate.ingest(_batch(instance_id="node-a", keys=[_key(1)]))
    gate.ingest(_batch(instance_id="node-b", keys=[_key(1)]))

    gate.ingest(_batch(instance_id="node-a", incarnation=2, keys=[_key(9)]))

    [placements] = directory.lookup([_key(1)])
    assert [p.instance_id for p in placements] == ["node-b"]


def test_stale_incarnation_batch_is_dropped():
    consumer = _RecordingConsumer()
    gate = _gate(consumer)
    gate.ingest(_batch(incarnation=2, seq=1))

    outcome = gate.ingest(_batch(incarnation=1, seq=99))

    assert outcome == IngestResult.STALE_INCARNATION
    assert len(consumer.batches) == 1
    assert consumer.fenced == []


def test_same_incarnation_never_fences():
    consumer = _RecordingConsumer()
    gate = _gate(consumer)
    gate.ingest(_batch(incarnation=3, seq=1))
    gate.ingest(_batch(incarnation=3, seq=2))

    assert consumer.fenced == []


# -- drop_instance -----------------------------------------------------------


def test_drop_instance_fences_consumers_and_forgets_the_cursor():
    consumer = _RecordingConsumer()
    gate = _gate(consumer)
    gate.ingest(_batch(incarnation=5, seq=9))

    gate.drop_instance("node-a")

    assert consumer.fenced == ["node-a"]
    assert gate.stats().streams == {}
    # A reconnect starts fresh with any incarnation.
    gate.readmit_instance("node-a")
    assert gate.ingest(_batch(incarnation=1, seq=1)) == IngestResult.ADMITTED


def test_late_l1_batch_from_a_dropped_incarnation_is_stale():
    consumer = _RecordingConsumer()
    gate = _gate(consumer)
    gate.ingest(_batch(incarnation=5, seq=1))

    gate.drop_instance("node-a")

    assert gate.ingest(_batch(incarnation=5, seq=2)) == IngestResult.STALE_INCARNATION
    assert len(consumer.batches) == 1


def test_late_l2_batch_from_a_dropped_incarnation_is_admitted():
    gate = _gate()
    gate.ingest(_batch(incarnation=5, seq=1))

    gate.drop_instance("node-a")

    late = _batch(incarnation=5, seq=2, tier=Tier.L2, backend="fs")
    assert gate.ingest(late) == IngestResult.ADMITTED


def test_restart_after_drop_is_admitted():
    gate = _gate()
    gate.ingest(_batch(incarnation=5, seq=1))

    gate.drop_instance("node-a")

    assert gate.ingest(_batch(incarnation=6, seq=1)) == IngestResult.ADMITTED


def test_drop_unknown_instance_is_noop_for_the_cursor():
    gate = _gate()
    gate.drop_instance("ghost")

    assert gate.stats().streams == {}


# -- A fence in progress -----------------------------------------------------
#
# A fence of a large instance lasts seconds. The gate does not hold its
# lock for that time: it holds back the batches of the fenced instance
# only.


def test_a_batch_of_an_instance_waits_for_the_fence_of_that_instance():
    """An instance that comes back while its old placements are removed:
    its new batch is applied after the removal, so the removal cannot take
    the new placements with it."""
    directory, slow = KeyDirectory(), _SlowFenceConsumer()
    gate = _gate(directory, slow)
    gate.ingest(_batch(incarnation=1, seq=1, keys=[_key(1), _key(2)]))
    dropping = _start(lambda: gate.drop_instance("node-a"))
    assert slow.fence_started.wait(timeout=5)

    returning = _start(
        lambda: gate.ingest(_batch(incarnation=2, seq=1, keys=[_key(1), _key(3)]))
    )
    returning.join(timeout=0.2)
    assert returning.is_alive(), "a batch was applied during its instance's fence"
    assert directory.lookup([_key(1), _key(3)]) == [[], []]

    slow.end_fence.set()
    _finish(dropping)
    _finish(returning)

    assert slow.calls == ["batch node-a/1", "fence node-a", "batch node-a/2"]
    kept, removed, new = directory.lookup([_key(1), _key(2), _key(3)])
    assert [p.incarnation for p in kept] == [2]
    assert removed == []
    assert [p.incarnation for p in new] == [2]
    assert directory.stats().l1_keys_by_instance == {"node-a": 2}
    assert gate.stats().streams["node-a"].incarnation == 2


def test_a_batch_waits_for_the_fence_its_own_new_incarnation_started():
    """The fence a restart causes runs inside ``ingest``, and that batch
    reaches the consumers only after it."""
    slow = _SlowFenceConsumer()
    gate = _gate(slow)
    gate.ingest(_batch(incarnation=1, seq=1))

    restarting = _start(lambda: gate.ingest(_batch(incarnation=2, seq=1)))
    assert slow.fence_started.wait(timeout=5)
    assert slow.calls == ["batch node-a/1"]
    slow.end_fence.set()
    _finish(restarting)

    assert slow.calls == ["batch node-a/1", "fence node-a", "batch node-a/2"]


def test_a_fence_does_not_hold_back_other_instances_or_readers_of_the_gate():
    """During the fence of one instance the gate admits the batches of the
    others, and answers ``stats`` and ``readmit_instance``: those run on
    the event loop, which must not wait for a fence."""
    slow = _SlowFenceConsumer()
    gate = _gate(slow)
    gate.ingest(_batch(instance_id="node-a", seq=1))
    dropping = _start(lambda: gate.drop_instance("node-a"))
    assert slow.fence_started.wait(timeout=5)
    outcomes: list[IngestResult] = []

    def use_the_gate() -> None:
        outcomes.append(gate.ingest(_batch(instance_id="node-b", seq=1)))
        gate.readmit_instance("node-c")
        assert set(gate.stats().streams) == {"node-b"}

    _finish(_start(use_the_gate))
    slow.end_fence.set()
    _finish(dropping)

    assert outcomes == [IngestResult.ADMITTED]
    assert slow.calls == ["batch node-a/1", "batch node-b/1", "fence node-a"]


def test_two_fences_of_one_instance_run_one_after_the_other():
    slow = _SlowFenceConsumer()
    gate = _gate(slow)
    gate.ingest(_batch(seq=1))
    first = _start(lambda: gate.drop_instance("node-a"))
    assert slow.fence_started.wait(timeout=5)

    second = _start(lambda: gate.drop_instance("node-a"))
    second.join(timeout=0.2)
    assert second.is_alive()
    slow.end_fence.set()
    _finish(first)
    _finish(second)

    assert slow.fenced == ["node-a", "node-a"]
    assert slow.most_fences_at_once == 1


def test_fences_of_two_instances_do_not_wait_for_each_other():
    slow = _SlowFenceConsumer()
    gate = _gate(slow)
    gate.ingest(_batch(instance_id="node-a", seq=1))
    gate.ingest(_batch(instance_id="node-b", seq=1))
    first = _start(lambda: gate.drop_instance("node-a"))
    assert slow.fence_started.wait(timeout=5)
    slow.fence_started.clear()

    second = _start(lambda: gate.drop_instance("node-b"))
    assert slow.fence_started.wait(timeout=5), "the second fence waited"
    slow.end_fence.set()
    _finish(first)
    _finish(second)

    assert sorted(slow.fenced) == ["node-a", "node-b"]
    assert gate.stats().streams == {}


def test_a_fence_in_progress_holds_back_a_quiesce():
    """A checkpoint waits for the whole fence, so it never copies a
    directory with half of an instance's placements removed."""
    slow = _SlowFenceConsumer()
    quiesce = QuiesceLock()
    broadcaster = CacheEventBroadcaster()
    broadcaster.register_consumer(slow)
    gate = EventGate(broadcaster, quiesce)
    gate.ingest(_batch(seq=1))
    dropping = _start(lambda: gate.drop_instance("node-a"))
    assert slow.fence_started.wait(timeout=5)

    with pytest.raises(LMCacheTimeoutError):
        with quiesce.quiesced(timeout=0.2):
            pass

    slow.end_fence.set()
    _finish(dropping)
    with quiesce.quiesced(timeout=5):
        assert slow.fenced == ["node-a"]


# -- Stats -------------------------------------------------------------------


def test_stats_are_empty_before_any_event():
    assert _gate().stats().streams == {}


# -- Loss accounting ---------------------------------------------------------


def test_every_skipped_seq_counts_while_the_flag_stays_set():
    """The flag says the slice is incomplete; the count says how much."""
    gate = _gate()
    gate.ingest(_batch(seq=1))
    gate.ingest(_batch(seq=4))  # 2..3 missing
    gate.ingest(_batch(seq=5))
    gate.ingest(_batch(seq=7))  # 6 missing

    assert _loss(gate) == (3, 0, True)


def test_first_batch_of_an_untracked_stream_counts_no_missing_batches():
    """Earlier batches were sent before the gate was listening: the slice
    is incomplete, but nothing was lost in transit."""
    gate = _gate()
    gate.ingest(_batch(seq=50))

    assert _loss(gate) == (0, 0, True)


def test_a_restarted_emitter_that_skips_its_first_seqs_counts_them():
    gate = _gate()
    gate.ingest(_batch(incarnation=1, seq=1))
    gate.ingest(_batch(incarnation=2, seq=3))  # 1..2 of the new run missing

    assert _loss(gate) == (2, 0, True)


def test_dropped_events_count_the_increases_of_the_reported_total():
    gate = _gate()
    gate.ingest(_batch(seq=1))
    gate.ingest(_batch(seq=2, dropped_events=3))
    gate.ingest(_batch(seq=3, dropped_events=3))
    gate.ingest(_batch(seq=4, dropped_events=10))

    assert _loss(gate) == (0, 10, True)


def test_a_stream_joined_midway_only_remembers_its_first_drop_count():
    gate = _gate()
    gate.ingest(_batch(seq=7, dropped_events=40))
    gate.ingest(_batch(seq=8, dropped_events=45))

    assert gate.stats().streams["node-a"].events_dropped == 5


def test_a_stream_seen_from_its_first_batch_counts_its_first_report():
    gate = _gate()
    gate.ingest(_batch(seq=1, dropped_events=4))

    assert _loss(gate) == (0, 4, True)


def test_a_restart_counts_the_new_run_s_drops_from_zero():
    gate = _gate()
    gate.ingest(_batch(incarnation=1, seq=1, dropped_events=9))
    gate.ingest(_batch(incarnation=2, seq=1, dropped_events=2))

    assert gate.stats().streams["node-a"].events_dropped == 2


def test_rejected_batches_do_not_change_the_last_drop_count():
    gate = _gate()
    gate.ingest(_batch(incarnation=2, seq=1))
    gate.ingest(_batch(incarnation=2, seq=1, dropped_events=50))  # duplicate
    gate.ingest(_batch(incarnation=1, seq=9, dropped_events=70))  # stale
    gate.ingest(_batch(incarnation=2, seq=2, dropped_events=5))

    assert gate.stats().streams["node-a"].events_dropped == 5


def test_loss_counts_start_over_when_the_emitter_leaves():
    gate = _gate()
    gate.ingest(_batch(seq=1))
    gate.ingest(_batch(seq=3, dropped_events=2))
    gate.drop_instance("node-a")
    gate.readmit_instance("node-a")
    gate.ingest(_batch(seq=4))

    assert _loss(gate) == (0, 0, True)


def test_totals_cover_the_whole_fleet_and_outlive_departures():
    gate = _gate()
    gate.ingest(_batch(instance_id="node-a", seq=1))
    gate.ingest(_batch(instance_id="node-a", seq=3, dropped_events=4))
    gate.ingest(_batch(instance_id="node-a", seq=3))  # duplicate
    gate.ingest(_batch(instance_id="node-b", incarnation=2, seq=1))
    gate.ingest(_batch(instance_id="node-b", incarnation=1, seq=2))  # stale
    gate.ingest(_batch(instance_id="node-b", incarnation=2, seq=4))
    gate.drop_instance("node-a")

    stats = gate.stats()
    assert (
        stats.batches_applied,
        stats.batches_duplicate,
        stats.batches_stale,
        stats.batches_missing,
        stats.events_dropped,
    ) == (4, 1, 1, 3, 4)


def test_restored_gate_measures_drops_against_the_checkpointed_last_count():
    live = _gate()
    live.ingest(_batch(seq=1, dropped_events=6))
    restored = _gate()
    restored.restore(live.capture())

    restored.ingest(_batch(seq=2, dropped_events=8))

    assert _loss(restored) == (0, 2, True)


def test_a_cursor_checkpointed_without_a_last_drop_count_restores_unknown():
    restored = _gate()
    restored.restore({"cursors": {"node-a": (1, 4, False)}})

    restored.ingest(_batch(seq=5, dropped_events=30))
    restored.ingest(_batch(seq=6, dropped_events=31))

    assert _loss(restored) == (0, 1, True)


# -- Freshness ---------------------------------------------------------------


def test_seconds_since_last_event_restarts_at_each_admitted_batch():
    gate = _gate()
    gate.ingest(_batch(seq=1))
    time.sleep(0.05)
    waited = gate.stats().streams["node-a"].seconds_since_last_event

    gate.ingest(_batch(seq=2))

    assert waited >= 0.05
    assert gate.stats().streams["node-a"].seconds_since_last_event < waited


def test_a_rejected_batch_does_not_count_as_an_event():
    gate = _gate()
    gate.ingest(_batch(seq=1))
    time.sleep(0.05)
    gate.ingest(_batch(seq=1))  # duplicate

    assert gate.stats().streams["node-a"].seconds_since_last_event >= 0.05


def test_delivery_delay_is_the_last_batch_s_send_to_admit_time():
    gate = _gate()
    gate.ingest(_batch(seq=1, ts=time.time() - 5.0))

    delay = gate.stats().streams["node-a"].event_delivery_delay_seconds
    assert delay is not None and 5.0 <= delay < 10.0


def test_delivery_delay_is_unknown_until_a_batch_carries_its_send_time():
    gate = _gate()
    gate.ingest(_batch(seq=1, ts=0.0))

    assert gate.stats().streams["node-a"].event_delivery_delay_seconds is None
