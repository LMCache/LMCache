# SPDX-License-Identifier: Apache-2.0
"""Tests for the cache event log subscriber and its CLI flag."""

# Standard
from pathlib import Path
import argparse
import json

# Third Party
import pytest

# First Party
from lmcache.v1.distributed.api import L1BackendType, ObjectKey
from lmcache.v1.distributed.internal_api import L1ObjectMeta
from lmcache.v1.mp_observability.config import (
    add_observability_args,
    init_observability,
    parse_args_to_observability_config,
)
from lmcache.v1.mp_observability.event import Event, EventType
from lmcache.v1.mp_observability.event_bus import (
    EventBus,
    EventBusConfig,
    init_event_bus,
)
from lmcache.v1.mp_observability.subscribers.logging.cache_event_log import (
    CacheEventLogSubscriber,
)


def _key(chunk_id: int, salt: str = "") -> ObjectKey:
    return ObjectKey(
        chunk_hash=chunk_id.to_bytes(4, "big"),
        model_name="m",
        kv_rank=1,
        cache_salt=salt,
    )


def _log(path: Path, events: list[Event], max_queue_size: int = 100) -> list[dict]:
    """Publish ``events`` to a bus with the log, stop it, return the lines."""
    bus = EventBus(EventBusConfig(enabled=True, max_queue_size=max_queue_size))
    bus.register_subscriber(CacheEventLogSubscriber(str(path)))
    for event in events:
        bus.publish(event)
    bus.stop()  # drains the queue, then closes the file
    return [json.loads(line) for line in path.read_text().splitlines()]


def test_logs_key_events_as_json_lines(tmp_path):
    lines = _log(
        tmp_path / "events.jsonl",
        [
            Event(
                event_type=EventType.L1_WRITE_FINISHED,
                metadata={
                    "keys": [_key(1), _key(2, salt="u7")],
                    "meta": [L1ObjectMeta(size_bytes=4096, backend=L1BackendType.DRAM)],
                },
            ),
            Event(
                event_type=EventType.MP_LOOKUP,
                session_id="req-1",
                metadata={"chunk_hashes": [b"\x0a"], "token_ids": [1, 2, 3]},
            ),
            Event(event_type=EventType.MP_STORE_START, session_id="req-1"),
        ],
    )

    assert all(isinstance(line.pop("ts"), float) for line in lines)
    assert lines == [
        {
            "ev": "l1.write.finished",
            "data": {
                "keys": ["0x00000001/1/0", "0x00000002/1/0/u7"],
                "meta": [{"size_bytes": 4096, "backend": "dram"}],
            },
        },
        {"ev": "mp.lookup", "req": "req-1", "data": {"chunk_hashes": ["0x0a"]}},
    ]


def test_appends_across_restarts(tmp_path):
    for _ in range(2):
        lines = _log(tmp_path / "events.jsonl", [Event(EventType.L2_KEYS_EVICTED)])
    assert len(lines) == 2


def test_events_the_bus_drops_leave_a_marker(tmp_path):
    # The bus is not started: the first event fills the queue, two drop.
    lines = _log(
        tmp_path / "events.jsonl",
        [Event(EventType.L2_KEYS_EVICTED) for _ in range(3)],
        max_queue_size=1,
    )
    assert [(line["ev"], line["data"]) for line in lines] == [
        ("l2.keys.evicted", {}),
        ("event_bus.dropped", {"total": 2}),
    ]


def test_cli_flag_registers_the_log(tmp_path):
    path = tmp_path / "events.jsonl"
    flag = f"--cache-event-log-path={path}"
    parser = add_observability_args(argparse.ArgumentParser())
    with pytest.raises(ValueError, match="cache-event-log-path"):
        parse_args_to_observability_config(
            parser.parse_args([flag, "--disable-observability"])
        )
    config = parse_args_to_observability_config(
        parser.parse_args([flag, "--disable-metrics", "--disable-logging"])
    )

    bus = init_observability(config, start_prometheus_http_server=False)
    try:
        bus.publish(Event(EventType.L2_KEYS_EVICTED))
        bus.stop()
    finally:
        init_event_bus(EventBusConfig(enabled=False))
    assert len(path.read_text().splitlines()) == 1
