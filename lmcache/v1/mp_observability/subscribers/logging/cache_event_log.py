# SPDX-License-Identifier: Apache-2.0

"""Cache event log: key-level cache events appended to a JSONL file.

For offline analysis of cache behaviour such as chunk lifetimes, reuse and
L2 write volume. File I/O runs on the EventBus drain thread, off the request
path.
"""

# Future
from __future__ import annotations

# Standard
from dataclasses import fields, is_dataclass
import json
import time

# First Party
from lmcache.v1.common.logging import init_logger
from lmcache.v1.distributed.api import ObjectKey
from lmcache.v1.mp_observability.event import Event, EventType
from lmcache.v1.mp_observability.event_bus import (
    EventBus,
    EventCallback,
    EventSubscriber,
)

logger = init_logger(__name__)

LOGGED_EVENTS = (
    EventType.MP_LOOKUP,
    EventType.MP_LOOKUP_PREFETCH_END,
    EventType.L1_WRITE_FINISHED,
    EventType.L1_WRITE_FINISHED_AND_READ_RESERVED,
    EventType.L1_KEYS_ACCESSED,
    EventType.L1_KEYS_EVICTED,
    EventType.L2_KEYS_STORED,
    EventType.L2_KEYS_ACCESSED,
    EventType.L2_KEYS_DELETED,
    EventType.L2_KEYS_EVICTED,
)
"""Lookups (request -> chunk hashes), and L1 and L2 puts, hits and removals."""


def _encode(value: object) -> object:
    """``json.dumps`` fallback for metadata values JSON has no type for."""
    if isinstance(value, ObjectKey):
        # The 0x<chunk_hash> prefix matches the lookup hash log's encoding.
        key = f"0x{value.chunk_hash.hex()}/{value.kv_rank}/{value.object_group_id}"
        return f"{key}/{value.cache_salt}" if value.cache_salt else key
    if isinstance(value, bytes):
        return "0x" + value.hex()
    if is_dataclass(value):
        return {f.name: getattr(value, f.name) for f in fields(value)}
    return str(value)


class CacheEventLogSubscriber(EventSubscriber):
    """Appends :data:`LOGGED_EVENTS` to a JSONL file, one line per event:
    ``{"ts": <publish time, s>, "ev": <event type>, "req": <request id, if
    any>, "data": <metadata>}``. A lookup's token ids are left out.

    When the EventBus drops events (queue full), a line with ``"ev":
    "event_bus.dropped"`` and the bus's cumulative drop count follows, so a
    gap in the log is visible.

    Args:
        path: The JSONL file, appended to across restarts.
    """

    def __init__(self, path: str) -> None:
        # Line-buffered: a crash loses no complete line.
        self._file = open(path, "a", encoding="utf-8", buffering=1)
        logger.info("Cache event log: %s", path)

    def get_subscriptions(self) -> dict[EventType, EventCallback]:
        return dict.fromkeys(LOGGED_EVENTS, self._on_event)

    def register(self, bus: EventBus) -> None:
        super().register(bus)
        bus.subscribe_drops(
            lambda: self._write(
                {
                    "ts": time.time(),
                    "ev": "event_bus.dropped",
                    "data": {"total": bus.dropped_events_count()},
                }
            )
        )

    def shutdown(self) -> None:
        self._file.close()

    def _on_event(self, event: Event) -> None:
        record: dict[str, object] = {
            "ts": event.timestamp,
            "ev": event.event_type.value,
        }
        if event.session_id:
            record["req"] = event.session_id
        record["data"] = {k: v for k, v in event.metadata.items() if k != "token_ids"}
        self._write(record)

    def _write(self, record: dict[str, object]) -> None:
        line = json.dumps(record, default=_encode, separators=(",", ":"))
        self._file.write(line + "\n")
