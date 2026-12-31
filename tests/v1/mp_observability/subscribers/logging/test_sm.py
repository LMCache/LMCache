# SPDX-License-Identifier: Apache-2.0

"""Tests for SMLoggingSubscriber."""

# Standard
from unittest.mock import patch

# First Party
from lmcache.v1.mp_observability.event import Event, EventType
from lmcache.v1.mp_observability.subscribers.logging import sm as sm_logging


def test_read_failure_is_logged_as_a_warning_with_its_keys():
    """A failed StorageManager read is an anomaly: it is logged above debug
    level with its reason and every key, so it shows without debug logs."""
    callback = sm_logging.SMLoggingSubscriber().get_subscriptions()[
        EventType.SM_READ_FAILED
    ]
    with patch.object(sm_logging, "logger") as logger:
        callback(
            Event(
                event_type=EventType.SM_READ_FAILED,
                metadata={"reason": "not_found", "keys": ["k1", "k2"]},
            )
        )

    logger.warning.assert_called_once()
    message = logger.warning.call_args.args[0] % logger.warning.call_args.args[1:]
    assert "not_found" in message
    assert "k1" in message and "k2" in message
