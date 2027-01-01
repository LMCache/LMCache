# SPDX-License-Identifier: Apache-2.0
"""Tests for the coordinator's Kafka cache-event source."""

# Standard
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import replace
from types import SimpleNamespace
import asyncio
import threading
import time

# Third Party
from fastapi.testclient import TestClient
import pytest

# First Party
from lmcache.v1.distributed.api import ObjectKey, Tier
from lmcache.v1.mp_coordinator.api import (
    CacheEventBatch,
    CacheEventEntry,
    CacheEventType,
)
from lmcache.v1.mp_coordinator.app import create_app
from lmcache.v1.mp_coordinator.config import (
    HttpCacheEventSourceConfig,
    KafkaCacheEventSourceConfig,
    MPCoordinatorConfig,
)
from lmcache.v1.mp_coordinator.ingest.event_broadcaster import CacheEventBroadcaster
from lmcache.v1.mp_coordinator.ingest.event_gate import EventGate
from lmcache.v1.mp_coordinator.ingest.event_source import EventReplayCapability
from lmcache.v1.mp_coordinator.ingest.kafka_event_source import (
    KafkaCacheEventSource,
)
from lmcache.v1.mp_coordinator.ingest.stream_position import StreamPosition
from lmcache.v1.mp_coordinator.persistence.quiesce import QuiesceLock
from lmcache.v1.mp_coordinator.schemas import CacheEventsRequest
import lmcache.v1.mp_coordinator.app as coordinator_app
import lmcache.v1.mp_coordinator.ingest.kafka_event_source as kafka_event_source

# Local
from .fake_kafka import (
    FakeKafkaBroker,
    FakeKafkaConsumer,
    FakeKafkaError,
    FakeKafkaMessage,
    FakeKafkaRecord,
    FakeTopicPartition,
    install_fake_confluent_kafka,
    uninstall_confluent_kafka,
)

_TOPIC = "cache-events"
_BOOTSTRAP_SERVERS = "broker-a:9092,broker-b:9092"
_GROUP_ID = "coordinator-tests"


class _RecordingConsumer:
    """Cache-event consumer that records admitted batches."""

    def __init__(self) -> None:
        self.batches: list[CacheEventBatch] = []

    def consume(self, batch: CacheEventBatch) -> None:
        """Record an admitted batch."""
        self.batches.append(batch)

    def fence_instance(self, instance_id: str) -> None:
        """Accept an instance fence without storing state."""


class _FailingOnceConsumer(_RecordingConsumer):
    """Consumer that raises on the first batch it sees, then records."""

    def __init__(self) -> None:
        super().__init__()
        self._failed = False

    def consume(self, batch: CacheEventBatch) -> None:
        """Raise once, then record like the base class."""
        if not self._failed:
            self._failed = True
            raise RuntimeError("consumer exploded")
        super().consume(batch)


def _batch(seq: int) -> CacheEventBatch:
    """Build one L1 store batch from instance ``node-a``.

    Args:
        seq: Emitter sequence number; also seeds the chunk hash.

    Returns:
        One valid cache-event batch.
    """
    key = ObjectKey(chunk_hash=seq.to_bytes(4, "big"), model_name="model", kv_rank=0)
    return CacheEventBatch(
        instance_id="node-a",
        incarnation=1,
        seq=seq,
        event_type=CacheEventType.STORE,
        tier=Tier.L1,
        backend="dram",
        entries=[CacheEventEntry(key=key.to_encoded_object_key(), size_bytes=1024)],
    )


def _record(broker: FakeKafkaBroker, *batches: CacheEventBatch) -> None:
    """Retain one envelope carrying ``batches`` on the topic, as the sink would.

    Args:
        broker: Fake broker to append to.
        batches: Batches the envelope carries, in order.
    """
    broker.append(
        _TOPIC,
        key=b"node-a",
        value=CacheEventsRequest(batches=list(batches)).model_dump_json().encode(),
    )


def _config() -> KafkaCacheEventSourceConfig:
    """Kafka source settings pointing at the fake broker and ``_TOPIC``."""
    return KafkaCacheEventSourceConfig(
        bootstrap_servers=_BOOTSTRAP_SERVERS, topic=_TOPIC, group_id=_GROUP_ID
    )


def _wait_until(condition: Callable[[], bool], timeout: float = 5.0) -> bool:
    """Poll ``condition`` until it holds or ``timeout`` seconds pass.

    Args:
        condition: Predicate evaluated on the calling thread.
        timeout: Seconds to keep polling.

    Returns:
        The final value of ``condition``.
    """
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if condition():
            return True
        time.sleep(0.005)
    return condition()


def _source(
    monkeypatch: pytest.MonkeyPatch,
    broker: FakeKafkaBroker,
    recording: _RecordingConsumer | None = None,
    position: StreamPosition | None = None,
    committed_offsets: dict[str, int] | None = None,
) -> tuple[KafkaCacheEventSource, FakeKafkaConsumer, _RecordingConsumer]:
    """Build a Kafka source over the fake consumer, feeding one recorder.

    Args:
        monkeypatch: Fixture scoping the ``confluent_kafka`` module swap.
        broker: Broker the fake consumer reads.
        recording: Cache-event consumer to register; a fresh recorder when
            ``None``.
        position: Checkpoint position to seek from; a fresh (empty) one
            when ``None`` -- pass one in to inspect or pre-populate it.
        committed_offsets: Per-topic offset the consumer group already
            committed on the broker; ``None`` for a group with none.

    Returns:
        The source, its fake Kafka consumer, and the cache-event consumer.
    """
    kafka_consumer: FakeKafkaConsumer | None = None

    def _consumer_factory(config: dict[str, str | int | bool]) -> FakeKafkaConsumer:
        nonlocal kafka_consumer
        kafka_consumer = FakeKafkaConsumer(broker, config, committed_offsets)
        return kafka_consumer

    install_fake_confluent_kafka(monkeypatch, consumer_factory=_consumer_factory)
    recording = recording if recording is not None else _RecordingConsumer()
    position = position if position is not None else StreamPosition()
    broadcaster = CacheEventBroadcaster()
    broadcaster.register_consumer(recording)
    source = KafkaCacheEventSource(
        EventGate(broadcaster, QuiesceLock()), _config(), position
    )
    if kafka_consumer is None:
        raise RuntimeError("Kafka consumer factory was not called")
    return source, kafka_consumer, recording


async def _run_until(source: KafkaCacheEventSource, done: Callable[[], bool]) -> bool:
    """Start ``source``, wait for ``done`` (bounded), then stop it.

    Args:
        source: Source under test.
        done: Predicate the poll thread should eventually satisfy.

    Returns:
        Whether ``done`` held before the wait timed out.
    """
    await source.start()
    try:
        return await asyncio.to_thread(_wait_until, done)
    finally:
        await source.stop()


def test_kafka_source_ingests_records_in_partition_order(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    broker = FakeKafkaBroker()
    _record(broker, _batch(1))
    _record(broker, _batch(2), _batch(3))
    position = StreamPosition()
    source, kafka_consumer, recording = _source(monkeypatch, broker, position=position)

    assert asyncio.run(_run_until(source, lambda: len(recording.batches) == 3))

    assert [batch.seq for batch in recording.batches] == [1, 2, 3]
    assert kafka_consumer.subscribed == (_TOPIC,)
    assert position.next_offset(_TOPIC, 0) == 2
    assert kafka_consumer.closed is True


def test_kafka_source_consumes_records_produced_after_start(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    broker = FakeKafkaBroker()
    source, _, recording = _source(monkeypatch, broker)

    async def _produce_while_running() -> bool:
        await source.start()
        try:
            _record(broker, _batch(1))
            return await asyncio.to_thread(
                _wait_until, lambda: len(recording.batches) == 1
            )
        finally:
            await source.stop()

    assert asyncio.run(_produce_while_running())


def test_a_seeked_position_skips_what_it_already_recorded(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A position that already reached record 1 makes a fresh source
    resume at record 2 -- not at the start of the topic."""
    broker = FakeKafkaBroker()
    _record(broker, _batch(1))
    _record(broker, _batch(2))
    position = StreamPosition()
    position.record(_TOPIC, 0, 0)  # record 1 landed at offset 0
    source, _, recording = _source(monkeypatch, broker, position=position)

    assert asyncio.run(_run_until(source, lambda: len(recording.batches) == 1))

    assert [batch.seq for batch in recording.batches] == [2]


def test_restart_from_a_stale_checkpoint_replays_the_gap(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The bug this exists to close: the checkpoint that gets restored is
    older than what was actually consumed before a crash, because the two
    save on independent timers -- a checkpoint taken after record 1 is
    already stale once records 2 and 3 are applied afterward, with no
    second checkpoint before the crash. Resuming from Kafka's own
    tracking (this fake's own ``_positions``, a fresh instance's the
    moment a new process attaches) would skip the gap for good; resuming
    from the checkpoint's own position replays it instead.
    """
    broker = FakeKafkaBroker()
    _record(broker, _batch(1))
    position = StreamPosition()
    first_source, _, first_recording = _source(monkeypatch, broker, position=position)

    async def _run_first() -> Mapping[str, object]:
        await first_source.start()
        try:
            await asyncio.to_thread(
                _wait_until, lambda: len(first_recording.batches) == 1
            )
            checkpoint = position.capture()  # stale the moment more arrives
            _record(broker, _batch(2))
            _record(broker, _batch(3))
            await asyncio.to_thread(
                _wait_until, lambda: len(first_recording.batches) == 3
            )
            return checkpoint
        finally:
            await first_source.stop()

    stale_checkpoint = asyncio.run(_run_first())

    # A fresh process: a new consumer (this fake never persists a group's
    # committed offset across instances), and a position restored from
    # the stale checkpoint rather than the live one above.
    restored_position = StreamPosition()
    restored_position.restore(stale_checkpoint)
    second_source, _, second_recording = _source(
        monkeypatch, broker, position=restored_position
    )

    assert asyncio.run(
        _run_until(second_source, lambda: len(second_recording.batches) == 2)
    )
    assert [batch.seq for batch in second_recording.batches] == [2, 3]


def test_a_position_less_partition_ignores_a_stale_group_offset(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A checkpoint with no position for a partition -- one written before
    the position was checkpointed, or with its section cleared to replay
    -- must replay the partition from the beginning. The consumer group
    may still hold an offset committed by an older coordinator; trusting
    it would skip whatever the restored state does not contain.
    """
    broker = FakeKafkaBroker()
    _record(broker, _batch(1))
    _record(broker, _batch(2))
    _record(broker, _batch(3))
    source, _, recording = _source(monkeypatch, broker, committed_offsets={_TOPIC: 2})

    assert asyncio.run(_run_until(source, lambda: len(recording.batches) == 3))

    assert [batch.seq for batch in recording.batches] == [1, 2, 3]


def test_kafka_source_skips_undecodable_record(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    broker = FakeKafkaBroker()
    broker.append(_TOPIC, key=None, value=b"not json")
    _record(broker, _batch(1))
    position = StreamPosition()
    source, _, recording = _source(monkeypatch, broker, position=position)
    warnings: list[str] = []
    monkeypatch.setattr(
        kafka_event_source.logger,
        "warning",
        lambda msg, *args: warnings.append(msg % args),
    )

    assert asyncio.run(_run_until(source, lambda: len(recording.batches) == 1))

    # The bad record's offset is recorded too, so the partition keeps moving.
    assert position.next_offset(_TOPIC, 0) == 2
    [warning] = warnings
    assert warning.startswith(f"Dropping undecodable cache-event record {_TOPIC}[0]@0")


def test_kafka_source_logs_consumer_errors_and_keeps_polling(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    broker = FakeKafkaBroker()
    _record(broker, _batch(1))
    position = StreamPosition()
    source, kafka_consumer, recording = _source(monkeypatch, broker, position=position)
    kafka_consumer.inject_error("broker transport failure")
    warnings: list[str] = []
    monkeypatch.setattr(
        kafka_event_source.logger,
        "warning",
        lambda msg, *args: warnings.append(msg % args),
    )

    assert asyncio.run(_run_until(source, lambda: len(recording.batches) == 1))

    assert warnings == [
        f"Kafka cache-event consumer error on topic {_TOPIC}: broker transport failure"
    ]
    assert position.next_offset(_TOPIC, 0) == 1


def test_kafka_source_moves_past_a_record_that_makes_a_consumer_raise(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    broker = FakeKafkaBroker()
    _record(broker, _batch(1))
    _record(broker, _batch(2))
    position = StreamPosition()
    source, _, recording = _source(
        monkeypatch, broker, _FailingOnceConsumer(), position=position
    )

    assert asyncio.run(_run_until(source, lambda: len(recording.batches) == 1))

    assert [batch.seq for batch in recording.batches] == [2]
    assert position.next_offset(_TOPIC, 0) == 2


def test_kafka_source_counts_records_by_outcome(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    broker = FakeKafkaBroker()
    broker.append(_TOPIC, key=None, value=b"not json")
    _record(broker, _batch(1))
    _record(broker, _batch(2))
    source, _, recording = _source(monkeypatch, broker)
    monkeypatch.setattr(kafka_event_source.logger, "warning", lambda *args: None)

    assert asyncio.run(_run_until(source, lambda: len(recording.batches) == 2))

    stats = source.stats()
    assert (
        stats.records_applied,
        stats.records_undecodable,
        stats.records_failed,
    ) == (2, 1, 0)
    assert stats.partitions_assigned == 1


def test_kafka_source_reports_no_unread_records_once_caught_up(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    broker = FakeKafkaBroker()
    for seq in (1, 2, 3):
        _record(broker, _batch(seq))
    source, _, _ = _source(monkeypatch, broker)

    assert asyncio.run(
        _run_until(source, lambda: source.stats().unread_records == {0: 0})
    )


def test_kafka_source_status_reports_the_next_offset_to_read(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    broker = FakeKafkaBroker()
    for seq in (1, 2, 3):
        _record(broker, _batch(seq))
    source, _, _ = _source(monkeypatch, broker)

    assert asyncio.run(
        _run_until(source, lambda: source.status().reads.next_offsets == {0: 3})
    )


def test_ingest_never_depends_on_the_watermark_lookup(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The lag metric reads watermarks only when stats() is asked for, so a
    consumer that cannot report them still has every record ingested."""
    broker = FakeKafkaBroker()
    for seq in (1, 2, 3):
        _record(broker, _batch(seq))
    source, kafka_consumer, recording = _source(monkeypatch, broker)

    def _no_watermarks(*args: object, **kwargs: object) -> tuple[int, int]:
        raise AttributeError("get_watermark_offsets")

    monkeypatch.setattr(kafka_consumer, "get_watermark_offsets", _no_watermarks)

    assert asyncio.run(_run_until(source, lambda: len(recording.batches) == 3))


def test_kafka_source_reports_seekable_status(monkeypatch: pytest.MonkeyPatch) -> None:
    source, _, _ = _source(monkeypatch, FakeKafkaBroker())

    status = source.status()

    assert status.source_name == "kafka"
    assert status.replay_capability == EventReplayCapability.SEEKABLE


def test_kafka_source_configures_resumable_consumer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _, kafka_consumer, _ = _source(monkeypatch, FakeKafkaBroker())

    assert kafka_consumer.config == {
        "bootstrap.servers": _BOOTSTRAP_SERVERS,
        "group.id": _GROUP_ID,
        "client.id": "lmcache-coordinator",
        "enable.partition.eof": True,
        "auto.offset.reset": "earliest",
        "enable.auto.commit": False,
        "enable.auto.offset.store": False,
    }


def test_kafka_source_stop_without_start_closes_consumer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source, kafka_consumer, _ = _source(monkeypatch, FakeKafkaBroker())

    asyncio.run(source.stop())

    assert kafka_consumer.closed is True


def test_kafka_source_requires_the_kafka_extra(monkeypatch: pytest.MonkeyPatch) -> None:
    uninstall_confluent_kafka(monkeypatch)
    gate = EventGate(CacheEventBroadcaster(), QuiesceLock())

    with pytest.raises(ImportError, match=r"pip install 'lmcache\[kafka\]'"):
        KafkaCacheEventSource(gate, _config(), StreamPosition())


# -- App wiring -------------------------------------------------------------------


def _app_config(
    event_source_config: HttpCacheEventSourceConfig | KafkaCacheEventSourceConfig,
) -> MPCoordinatorConfig:
    """Coordinator config with the background loops off.

    Args:
        event_source_config: The one cache-event source the app runs.

    Returns:
        The config.
    """
    return MPCoordinatorConfig(
        health_check_interval=0.0,
        eviction_check_interval=0.0,
        event_source_config=event_source_config,
    )


def test_app_consumes_kafka_topic_into_the_directory_and_closes_http_door(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    broker = FakeKafkaBroker()
    kafka_consumers: list[FakeKafkaConsumer] = []

    def _consumer_factory(config: dict[str, str | int | bool]) -> FakeKafkaConsumer:
        kafka_consumers.append(FakeKafkaConsumer(broker, config))
        return kafka_consumers[-1]

    install_fake_confluent_kafka(monkeypatch, consumer_factory=_consumer_factory)
    app = create_app(_app_config(_config()))

    with TestClient(app) as client:
        _record(broker, _batch(1))

        def _listed() -> bool:
            return client.get("/directory/keys").json()["total"] == 1

        assert _wait_until(_listed)
        [listed] = client.get("/directory/keys").json()["keys"]
        assert [p["instance_id"] for p in listed["placements"]] == ["node-a"]
        # Exactly one door: the HTTP push endpoint is closed under Kafka.
        pushed = client.post(
            "/events",
            json=CacheEventsRequest(batches=[_batch(2)]).model_dump(mode="json"),
        )
        assert pushed.status_code == 404
        assert "--event-transport kafka" in pushed.json()["detail"]
        assert client.get("/directory/keys").json()["total"] == 1

    [kafka_consumer] = kafka_consumers
    assert kafka_consumer.subscribed == (_TOPIC,)
    assert kafka_consumer.closed is True


def test_app_drains_a_backlog_that_predates_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A backlog already on the topic before the app exists is read from
    the start of the partition, not from whenever the app joined."""
    broker = FakeKafkaBroker()
    _record(broker, _batch(1))
    _record(broker, _batch(2))
    install_fake_confluent_kafka(
        monkeypatch,
        consumer_factory=lambda config: FakeKafkaConsumer(broker, config),
    )

    with TestClient(create_app(_app_config(_config()))) as client:
        assert _wait_until(lambda: client.get("/directory/keys").json()["total"] == 2)


def test_app_reaps_unregistered_l1_replayed_from_kafka(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    broker = FakeKafkaBroker()
    l1 = _batch(1)
    l2 = replace(_batch(2), tier=Tier.L2, backend="fs")
    _record(broker, l1, l2)
    install_fake_confluent_kafka(
        monkeypatch,
        consumer_factory=lambda config: FakeKafkaConsumer(broker, config),
    )
    config = replace(
        _app_config(_config()), health_check_interval=0.05, instance_timeout=1.0
    )

    def usage(client: TestClient, tier: str) -> float:
        return client.get("/quota", params={"tier": tier}).json()["total_gb"]

    with TestClient(create_app(config)) as client:
        assert _wait_until(lambda: usage(client, "l1") > 0 and usage(client, "l2") > 0)
        assert _wait_until(lambda: usage(client, "l1") == 0)
        previous_l2 = usage(client, "l2")
        assert previous_l2 > 0
        _record(broker, replace(_batch(3), tier=Tier.L2, backend="fs"))
        assert _wait_until(lambda: usage(client, "l2") > previous_l2)


def test_replay_caught_up_handles_retention_past_sampled_end(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source, kafka_consumer, _ = _source(monkeypatch, FakeKafkaBroker())
    asyncio.run(source.start())
    watermarks = iter([(0, 2), (1, 2), (2, 2)])
    calls: list[tuple[int, int]] = []

    def _watermarks(
        partition: FakeTopicPartition,
        timeout: float | None = None,
        cached: bool = False,
    ) -> tuple[int, int]:
        assert cached is False
        bounds = next(watermarks)
        calls.append(bounds)
        return bounds

    monkeypatch.setattr(kafka_consumer, "get_watermark_offsets", _watermarks)
    try:
        assert source.initial_replay_caught_up() is False
        assert source.initial_replay_caught_up() is False
        assert source.initial_replay_caught_up() is True
    finally:
        asyncio.run(source.stop())

    assert calls == [(0, 2), (1, 2), (2, 2)]


def test_app_reaps_replayed_l1_when_compaction_hides_the_boundary(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    broker = FakeKafkaBroker()
    _record(broker, _batch(1))

    class _CompactedTailConsumer(FakeKafkaConsumer):
        def __init__(
            self, broker: FakeKafkaBroker, config: dict[str, str | int | bool]
        ) -> None:
            super().__init__(broker, config)
            self._eof_sent = False

        def get_watermark_offsets(
            self,
            partition: FakeTopicPartition,
            timeout: float | None = None,
            cached: bool = False,
        ) -> tuple[int, int]:
            # Offsets 1 and 2 were removed by compaction; low stays at zero.
            return 0, 3

        def poll(self, timeout: float | None = None) -> FakeKafkaMessage | None:
            message = super().poll(timeout)
            if message is not None:
                return message
            if self._eof_sent:
                return None
            self._eof_sent = True
            record = FakeKafkaRecord(topic=_TOPIC, key=None, value=None, offset=3)
            return FakeKafkaMessage(
                record, error=FakeKafkaError(FakeKafkaError._PARTITION_EOF)
            )

    install_fake_confluent_kafka(
        monkeypatch,
        consumer_factory=lambda config: _CompactedTailConsumer(broker, config),
    )
    config = replace(
        _app_config(_config()), health_check_interval=0.05, instance_timeout=0.3
    )

    def l1_usage(client: TestClient) -> float:
        return client.get("/quota", params={"tier": "l1"}).json()["total_gb"]

    with TestClient(create_app(config)) as client:
        assert _wait_until(lambda: l1_usage(client) > 0)
        # No new record arrives after the compacted tail; the partition EOF
        # still lets the replay grace period start and the stale L1 be reaped.
        assert _wait_until(lambda: l1_usage(client) == 0)


def test_app_rearms_replay_cleanup_after_assignment_epoch_changes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    broker = FakeKafkaBroker()
    consumers: list[FakeKafkaConsumer] = []

    class _RebalancingConsumer(FakeKafkaConsumer):
        def subscribe(
            self,
            topics: list[str],
            on_assign: Callable[[object, list[FakeTopicPartition]], None] | None = None,
        ) -> None:
            self._on_assign = on_assign
            self._topics = list(topics)
            self.rebalance()

        def rebalance(self) -> None:
            if self._on_assign is None:
                return
            self._on_assign(self, [FakeTopicPartition(topic) for topic in self._topics])

    def _factory(config: dict[str, str | int | bool]) -> FakeKafkaConsumer:
        consumer = _RebalancingConsumer(broker, config)
        consumers.append(consumer)
        return consumer

    install_fake_confluent_kafka(monkeypatch, consumer_factory=_factory)
    config = replace(
        _app_config(_config()), health_check_interval=0.05, instance_timeout=0.3
    )

    def placements(client: TestClient) -> set[str]:
        items = client.get("/directory/keys").json()["keys"]
        return {p["instance_id"] for key in items for p in key["placements"]}

    with TestClient(create_app(config)) as client:
        # Let the first, empty assignment finish its grace period.
        time.sleep(config.instance_timeout + config.health_check_interval * 4)
        _record(broker, replace(_batch(1), instance_id="node-b"))
        consumers[0].rebalance()
        assert _wait_until(lambda: placements(client) == {"node-b"})
        assert client.get("/quota", params={"tier": "l1"}).json()["total_gb"] > 0
        assert _wait_until(
            lambda: client.get("/quota", params={"tier": "l1"}).json()["total_gb"] == 0
        )


def test_app_defers_replay_cleanup_until_the_new_assignment_catches_up(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    broker = FakeKafkaBroker()
    _record(broker, _batch(1), replace(_batch(1), instance_id="stale-node"))
    permits = threading.Semaphore(0)
    assign: Callable[[], None]

    class _PausedRebalancingConsumer(FakeKafkaConsumer):
        def subscribe(
            self,
            topics: list[str],
            on_assign: Callable[[object, list[FakeTopicPartition]], None] | None = None,
        ) -> None:
            nonlocal assign
            assert on_assign is not None
            super().subscribe(topics, on_assign)

            def reassign() -> None:
                on_assign(self, [FakeTopicPartition(_TOPIC)])

            assign = reassign

        def poll(self, timeout: float | None = None) -> FakeKafkaMessage | None:
            if not permits.acquire(timeout=0.005):
                return None
            return super().poll(timeout)

    install_fake_confluent_kafka(
        monkeypatch,
        consumer_factory=lambda config: _PausedRebalancingConsumer(broker, config),
    )
    clock = SimpleNamespace(now=1000.0)
    monkeypatch.setattr(
        coordinator_app, "time", SimpleNamespace(monotonic=lambda: clock.now)
    )

    health_pass: Callable[[], Awaitable[object]]
    start_loop = coordinator_app.BackgroundLoops.start

    def capture_health_pass(loops, name, interval, run_pass):
        nonlocal health_pass
        assert name == "health"
        health_pass = run_pass
        return start_loop(loops, name, interval, run_pass)

    monkeypatch.setattr(coordinator_app.BackgroundLoops, "start", capture_health_pass)
    config = replace(
        _app_config(_config()), health_check_interval=3600.0, instance_timeout=30.0
    )

    def next_offset(client: TestClient) -> int | None:
        source = client.get("/status").json()["event_source"]
        return source["reads"]["next_offsets"].get("0")

    def placements(client: TestClient) -> list[str]:
        return sorted(
            placement["instance_id"]
            for key in client.get("/directory/keys").json()["keys"]
            for placement in key["placements"]
        )

    with TestClient(create_app(config)) as client:
        assert client.portal is not None
        permits.release()
        assert _wait_until(lambda: next_offset(client) == 1)
        client.portal.call(health_pass)
        assert placements(client) == ["node-a", "stale-node"]

        # The new assignment sees two more records for the same incarnation.
        # Deliver only one so the old deadline passes during the new replay.
        _record(broker, _batch(2))
        _record(broker, _batch(3))
        assign()
        permits.release()
        assert _wait_until(lambda: next_offset(client) == 2)
        clock.now = 1030.0
        client.portal.call(health_pass)
        assert placements(client) == ["node-a", "node-a", "stale-node"]

        permits.release()
        assert _wait_until(lambda: next_offset(client) == 3)
        client.portal.call(health_pass)
        clock.now = 1059.0
        client.portal.call(health_pass)
        assert placements(client) == ["node-a", "node-a", "node-a", "stale-node"]

        response = client.post(
            "/instances",
            json={"instance_id": "node-a", "ip": "127.0.0.1", "http_port": 8080},
        )
        assert response.status_code == 200
        clock.now = 1060.0
        client.portal.call(health_pass)
        assert placements(client) == ["node-a", "node-a", "node-a"]


def test_replay_check_does_not_drop_an_instance_that_re_registers_mid_pass(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    broker = FakeKafkaBroker()
    _record(broker, _batch(1))
    consumers: list[FakeKafkaConsumer] = []

    class _BlockingConsumer(FakeKafkaConsumer):
        def __init__(
            self, broker: FakeKafkaBroker, config: dict[str, str | int | bool]
        ) -> None:
            super().__init__(broker, config)
            self.entered = threading.Event()
            self.release = threading.Event()
            self.blocked = False

        def get_watermark_offsets(
            self,
            partition: FakeTopicPartition,
            timeout: float | None = None,
            cached: bool = False,
        ) -> tuple[int, int]:
            if not self.blocked:
                self.blocked = True
                self.entered.set()
                assert self.release.wait(5.0)
            return super().get_watermark_offsets(partition, timeout, cached)

    def _factory(config: dict[str, str | int | bool]) -> FakeKafkaConsumer:
        consumer = _BlockingConsumer(broker, config)
        consumers.append(consumer)
        return consumer

    install_fake_confluent_kafka(monkeypatch, consumer_factory=_factory)
    config = replace(
        _app_config(_config()), health_check_interval=1.5, instance_timeout=0.2
    )
    body = {"instance_id": "node-a", "ip": "127.0.0.1", "http_port": 8080}

    with TestClient(create_app(config)) as client:
        consumer = consumers[0]
        assert _wait_until(lambda: client.get("/directory/keys").json()["total"] == 1)
        assert client.post("/instances", json=body).status_code == 200
        try:
            assert consumer.entered.wait(5.0)
            # Re-register while the health pass waits on the replay check.
            assert client.post("/instances", json=body).status_code == 200
            assert client.put("/instances/node-a/heartbeat").status_code == 200
        finally:
            consumer.release.set()

        _record(broker, _batch(2))
        assert _wait_until(lambda: client.get("/directory/keys").json()["total"] == 2)


def test_app_waits_for_slow_kafka_replay_and_keeps_returning_instances(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    broker = FakeKafkaBroker()
    _record(broker, _batch(1), replace(_batch(2), instance_id="node-b", seq=1))
    resume = threading.Event()

    class _PausedConsumer(FakeKafkaConsumer):
        def get_watermark_offsets(self, partition, timeout=None, cached=False):
            if cached:
                # The cached high offset may still predate the retained records.
                return (0, 0)
            return super().get_watermark_offsets(partition, timeout, cached)

        def poll(self, timeout: float | None = None):
            if not resume.wait(timeout=0.005):
                return None
            return super().poll(timeout)

    install_fake_confluent_kafka(
        monkeypatch,
        consumer_factory=lambda config: _PausedConsumer(broker, config),
    )
    config = replace(
        _app_config(_config()), health_check_interval=0.05, instance_timeout=0.5
    )

    def placements(client: TestClient) -> set[str]:
        items = client.get("/directory/keys").json()["keys"]
        return {p["instance_id"] for key in items for p in key["placements"]}

    with TestClient(create_app(config)) as client:
        # The startup timeout elapses before Kafka delivers the backlog.
        time.sleep(config.instance_timeout + config.health_check_interval)
        resume.set()
        assert _wait_until(lambda: placements(client) == {"node-a", "node-b"})
        response = client.post(
            "/instances",
            json={"instance_id": "node-b", "ip": "127.0.0.1", "http_port": 8080},
        )
        assert response.status_code == 200

        def _only_live() -> bool:
            assert client.put("/instances/node-b/heartbeat").status_code == 200
            return placements(client) == {"node-b"}

        assert _wait_until(_only_live)
        assert placements(client) == {"node-b"}


def test_app_status_page_reports_what_the_kafka_source_read(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    broker = FakeKafkaBroker()
    for seq in (1, 2, 3):
        _record(broker, _batch(seq))
    install_fake_confluent_kafka(
        monkeypatch,
        consumer_factory=lambda config: FakeKafkaConsumer(broker, config),
    )

    with TestClient(create_app(_app_config(_config()))) as client:

        def _read_all() -> bool:
            reads = client.get("/status").json()["event_source"].get("reads", {})
            return reads.get("next_offsets") == {"0": 3}

        assert _wait_until(_read_all)
        source = client.get("/status").json()["event_source"]

    assert (source["source_name"], source["replay_capability"]) == (
        "kafka",
        "seekable",
    )
    assert source["reads"]["records_applied"] == 3
    assert source["reads"]["partitions_assigned"] == 1


def test_app_defaults_to_http_source_and_builds_no_consumer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def _unexpected(config: dict[str, str | int | bool]) -> FakeKafkaConsumer:
        raise AssertionError(f"no Kafka consumer expected, got config {config}")

    install_fake_confluent_kafka(monkeypatch, consumer_factory=_unexpected)

    with TestClient(create_app(_app_config(HttpCacheEventSourceConfig()))) as client:
        pushed = client.post(
            "/events",
            json=CacheEventsRequest(batches=[_batch(1)]).model_dump(mode="json"),
        )
        assert pushed.status_code == 200
        assert client.get("/directory/keys").json()["total"] == 1
