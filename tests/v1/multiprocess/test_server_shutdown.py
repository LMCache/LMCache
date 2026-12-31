# SPDX-License-Identifier: Apache-2.0
"""Shutdown ordering for the multiprocess cache server."""

# Standard
from unittest.mock import MagicMock

# Third Party
import pytest

# First Party
from lmcache.v1.mp_observability.event import Event, EventType
from lmcache.v1.mp_observability.event_bus import EventBus, EventBusConfig
from lmcache.v1.multiprocess import server as server_module
from lmcache.v1.multiprocess.server import close_cache_server, run_cache_server


def test_run_cache_server_keyboard_interrupt_stops_bus_last(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Engine teardown events must be delivered before the bus stops."""
    calls: list[str] = []
    bus = EventBus(EventBusConfig(enabled=True))
    bus.subscribe(EventType.MP_STORE_END, lambda _event: calls.append("event"))
    bus.start()

    server = MagicMock()
    server.close.side_effect = lambda: calls.append("server")
    engine = MagicMock()

    def _engine_close() -> None:
        calls.append("engine")
        bus.publish(Event(EventType.MP_STORE_END))

    engine.close.side_effect = _engine_close

    def _raise_keyboard_interrupt(_seconds: float) -> None:
        raise KeyboardInterrupt

    monkeypatch.setattr(
        server_module,
        "_start_cache_server",
        MagicMock(return_value=(server, engine, bus)),
    )
    monkeypatch.setattr(server_module.time, "sleep", _raise_keyboard_interrupt)
    monkeypatch.setattr(server_module, "shutdown_gc_monitor", MagicMock())
    monkeypatch.setattr(server_module, "shutdown_grpc_otel_metrics", MagicMock())

    run_cache_server(MagicMock(), MagicMock(), MagicMock())

    assert calls == ["server", "engine", "event"]
    assert bus.queue_depth() == 0


def test_close_cache_server_stops_bus_last() -> None:
    """The event bus must outlive the server and engine teardown."""
    calls: list[str] = []
    server = MagicMock()
    server.close.side_effect = lambda: calls.append("server")
    engine = MagicMock()
    engine.close.side_effect = lambda: calls.append("engine")
    bus = MagicMock()
    bus.stop.side_effect = lambda: calls.append("bus")

    close_cache_server(server, engine, bus)  # type: ignore[arg-type]

    assert calls == ["server", "engine", "bus"]


def test_close_cache_server_delivers_engine_teardown_events() -> None:
    """An event published during engine teardown must reach subscribers."""
    received: list[Event] = []
    bus = EventBus(EventBusConfig(enabled=True))
    bus.subscribe(EventType.MP_STORE_END, received.append)
    bus.start()

    server = MagicMock()
    engine = MagicMock()
    engine.close.side_effect = lambda: bus.publish(Event(EventType.MP_STORE_END))

    close_cache_server(server, engine, bus)  # type: ignore[arg-type]

    assert len(received) == 1
    assert received[0].event_type == EventType.MP_STORE_END


def test_close_cache_server_stops_bus_when_engine_close_raises() -> None:
    """The bus must still stop when engine teardown fails."""
    calls: list[str] = []
    server = MagicMock()
    server.close.side_effect = lambda: calls.append("server")
    engine = MagicMock()
    bus = MagicMock()
    bus.stop.side_effect = lambda: calls.append("bus")

    def _raise() -> None:
        calls.append("engine")
        raise RuntimeError("engine close failed")

    engine.close.side_effect = _raise

    with pytest.raises(RuntimeError, match="engine close failed"):
        close_cache_server(server, engine, bus)  # type: ignore[arg-type]

    assert calls == ["server", "engine", "bus"]


def test_close_cache_server_closes_engine_when_server_close_raises() -> None:
    """Engine teardown and bus stop must still run when server close fails."""
    calls: list[str] = []
    server = MagicMock()
    engine = MagicMock()
    engine.close.side_effect = lambda: calls.append("engine")
    bus = MagicMock()
    bus.stop.side_effect = lambda: calls.append("bus")

    def _raise() -> None:
        calls.append("server")
        raise RuntimeError("server close failed")

    server.close.side_effect = _raise

    with pytest.raises(RuntimeError, match="server close failed"):
        close_cache_server(server, engine, bus)  # type: ignore[arg-type]

    assert calls == ["server", "engine", "bus"]
