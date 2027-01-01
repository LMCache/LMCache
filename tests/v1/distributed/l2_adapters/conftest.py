# SPDX-License-Identifier: Apache-2.0
"""Fixtures for L2 adapter lifecycle tests."""

# Standard
from collections.abc import Iterator
from typing import Any
import asyncio
import threading

# Third Party
import pytest


@pytest.fixture
def delayed_loop_start(monkeypatch: pytest.MonkeyPatch) -> Iterator[threading.Event]:
    """Hold the loop before its first poll until close schedules shutdown."""
    loop = asyncio.new_event_loop()
    queued = threading.Event()
    run = loop.run_forever
    schedule = loop.call_soon_threadsafe

    def delayed_run() -> None:
        if not queued.wait(timeout=2):
            loop.stop()  # Let a broken close return instead of hanging pytest.
        run()

    def notify(*args: Any, **kwargs: Any) -> asyncio.Handle:
        result = schedule(*args, **kwargs)
        queued.set()
        return result

    monkeypatch.setattr(loop, "run_forever", delayed_run)
    monkeypatch.setattr(loop, "call_soon_threadsafe", notify)
    monkeypatch.setattr(asyncio, "new_event_loop", lambda: loop)
    yield queued
    assert loop.is_closed()
