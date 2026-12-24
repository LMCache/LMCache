# SPDX-License-Identifier: Apache-2.0

"""StorageManager logging subscriber — debug logs for SM events.

Logs are emitted via Python's standard logging module.  When OpenTelemetry
is installed, ``init_logger`` automatically attaches an OTel
``LoggingHandler`` so records are forwarded to OTel when a
``LoggerProvider`` is configured at startup.
"""

# Future
from __future__ import annotations

# First Party
from lmcache.v1.common.logging import init_logger
from lmcache.v1.mp_observability.event import Event, EventType
from lmcache.v1.mp_observability.event_bus import EventCallback, EventSubscriber

logger = init_logger(__name__)


class SMLoggingSubscriber(EventSubscriber):
    """Logs StorageManager events: read failures as warnings, the rest at
    debug level."""

    def get_subscriptions(self) -> dict[EventType, EventCallback]:
        return {
            EventType.SM_READ_FINISHED: self._on_read_finished,
            EventType.SM_READ_FAILED: self._on_read_failed,
            EventType.SM_WRITE_RESERVED: self._on_write_reserved,
            EventType.SM_WRITE_FINISHED: self._on_write_finished,
        }

    def _on_read_finished(self, event: Event) -> None:
        logger.debug(
            "SM read finished: %d succeeded, %d failed",
            len(event.metadata["succeeded_keys"]),
            len(event.metadata["failed_keys"]),
        )

    def _on_read_failed(self, event: Event) -> None:
        # A warning, not debug: the reader held read locks on these keys,
        # so losing them is an anomaly worth seeing without debug logs.
        logger.warning(
            "SM read failed (%s) for %d prefetched key(s): %s",
            event.metadata["reason"],
            len(event.metadata["keys"]),
            event.metadata["keys"],
        )

    def _on_write_reserved(self, event: Event) -> None:
        logger.debug(
            "SM write reserved: %d succeeded, %d failed",
            len(event.metadata["succeeded_keys"]),
            len(event.metadata["failed_keys"]),
        )

    def _on_write_finished(self, event: Event) -> None:
        logger.debug(
            "SM write finished: %d succeeded, %d failed",
            len(event.metadata["succeeded_keys"]),
            len(event.metadata["failed_keys"]),
        )
