# SPDX-License-Identifier: Apache-2.0
"""Unit tests for the mp-side coordinator registration helpers.

Driven with an httpx MockTransport (no real I/O): register, the keep_registered
loop (heartbeat, re-register on 404, deregister on cancel), and resilience when
the coordinator is unreachable.
"""

# Standard
import asyncio
import contextlib
import json

# Third Party
import httpx

# First Party
from lmcache.v1.mp_coordinator.registrar import keep_registered, register
from lmcache.v1.mp_coordinator.schemas import INCARNATION_METADATA_KEY

_BASE = "http://coord:9300"


def _client(handler) -> httpx.AsyncClient:
    return httpx.AsyncClient(transport=httpx.MockTransport(handler))


def test_register_returns_assigned_id():
    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "POST":
            assert request.url.path == "/instances"
            return httpx.Response(
                200, json={"instance_id": "mp-xyz", "re_registered": False}
            )
        return httpx.Response(204)

    async def run():
        async with _client(handler) as client:
            assigned = await register(
                client, _BASE, http_port=8080, advertise_ip="127.0.0.1"
            )
            assert assigned == "mp-xyz"

    asyncio.run(run())


def test_register_forwards_p2p_mq_and_chunk_size_fields():
    captured: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        # Standard
        import json

        captured.update(json.loads(request.content))
        return httpx.Response(200, json={"instance_id": "i1", "re_registered": False})

    async def run():
        async with _client(handler) as client:
            await register(
                client,
                _BASE,
                http_port=8080,
                advertise_ip="10.0.0.1",
                instance_id="i1",
                p2p_advertised_url="10.0.0.1:7600",
                mq_port=5555,
                chunk_size=640,
            )

    asyncio.run(run())
    # The request server is reachable at the same advertised ip, so no separate
    # mq_ip is sent -- only the port.
    assert captured["ip"] == "10.0.0.1"
    assert captured["p2p_advertised_url"] == "10.0.0.1:7600"
    assert captured["mq_port"] == 5555
    assert captured["chunk_size"] == 640


def test_register_omits_mq_port_when_p2p_disabled():
    captured: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        # Standard
        import json

        captured.update(json.loads(request.content))
        return httpx.Response(200, json={"instance_id": "i1", "re_registered": False})

    async def run():
        async with _client(handler) as client:
            await register(client, _BASE, http_port=8080, advertise_ip="10.0.0.1")

    asyncio.run(run())
    assert captured["mq_port"] == 0


async def _run_loop_briefly(client: httpx.AsyncClient, **kwargs) -> None:
    """Run keep_registered for a few ticks, then cancel it.

    Supplies a no-op ``on_registered`` unless the case under test overrides
    it; the parameter is required, so only tests need the no-op.
    """
    kwargs.setdefault("on_registered", lambda: None)
    task = asyncio.create_task(
        keep_registered(
            client,
            _BASE,
            http_port=8080,
            advertise_ip="127.0.0.1",
            heartbeat_interval=0.03,
            **kwargs,
        )
    )
    await asyncio.sleep(0.12)
    task.cancel()
    with contextlib.suppress(asyncio.CancelledError):
        await task


def test_keep_registered_heartbeats_then_deregisters():
    seen = {"heartbeats": 0, "delete_path": None}

    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "POST":
            return httpx.Response(
                200, json={"instance_id": "i1", "re_registered": False}
            )
        if request.method == "PUT":
            seen["heartbeats"] += 1
            return httpx.Response(200, json={"instance_id": "i1"})
        seen["delete_path"] = request.url.path  # DELETE on cancel
        return httpx.Response(204)

    async def run():
        async with _client(handler) as client:
            await _run_loop_briefly(client, instance_id="i1")

    asyncio.run(run())
    assert seen["heartbeats"] >= 1
    assert seen["delete_path"] == "/instances/i1"


def test_keep_registered_reregisters_on_404():
    calls = {"register": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "POST":
            calls["register"] += 1
            return httpx.Response(
                200, json={"instance_id": "i1", "re_registered": False}
            )
        if request.method == "PUT":
            return httpx.Response(404, json={"error": "unknown"})
        return httpx.Response(204)

    async def run():
        async with _client(handler) as client:
            await _run_loop_briefly(client, instance_id="i1")

    asyncio.run(run())
    assert calls["register"] >= 2  # initial + at least one re-register after 404


def test_keep_registered_sends_one_incarnation_per_call():
    """Re-registrations of one server repeat its incarnation; a new call
    (a restarted server) draws a different one."""
    tokens: list[str] = []
    registered_twice = asyncio.Event()

    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "POST":
            metadata = json.loads(request.content)["metadata"]
            tokens.append(metadata[INCARNATION_METADATA_KEY])
            if len(tokens) == 2:
                registered_twice.set()
            return httpx.Response(
                200, json={"instance_id": "i1", "re_registered": False}
            )
        if request.method == "PUT":
            return httpx.Response(404, json={"error": "unknown"})
        return httpx.Response(204)

    async def run_until_registered_twice(client: httpx.AsyncClient) -> list[str]:
        tokens.clear()
        registered_twice.clear()
        task = asyncio.create_task(
            keep_registered(
                client,
                _BASE,
                http_port=8080,
                advertise_ip="127.0.0.1",
                instance_id="i1",
                heartbeat_interval=0.01,
                on_registered=lambda: None,
            )
        )
        await asyncio.wait_for(registered_twice.wait(), timeout=10)
        task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await task
        return tokens[:2]

    async def run() -> tuple[list[str], list[str]]:
        async with _client(handler) as client:
            return (
                await run_until_registered_twice(client),
                await run_until_registered_twice(client),
            )

    first, second = asyncio.run(run())
    assert first[0] and first[0] == first[1]
    assert second[0] and second[0] == second[1]
    assert first[0] != second[0]


def test_keep_registered_keeps_id_on_transient_heartbeat_failure():
    seen = {"register": 0, "delete_path": None}

    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "POST":
            seen["register"] += 1
            return httpx.Response(
                200, json={"instance_id": "i1", "re_registered": False}
            )
        if request.method == "PUT":
            return httpx.Response(500, json={"error": "transient"})
        seen["delete_path"] = request.url.path
        return httpx.Response(204)

    async def run():
        async with _client(handler) as client:
            await _run_loop_briefly(client, instance_id="i1")

    asyncio.run(run())
    # Transient 5xx must NOT spawn a duplicate registration, and the id is
    # kept so shutdown can still deregister.
    assert seen["register"] == 1
    assert seen["delete_path"] == "/instances/i1"


def test_keep_registered_survives_malformed_response():
    def handler(request: httpx.Request) -> httpx.Response:
        # 200 with a schema-mismatched body -> RegisterResponse validation fails.
        return httpx.Response(200, json={"unexpected": "field"})

    async def run():
        async with _client(handler) as client:
            task = asyncio.create_task(
                keep_registered(
                    client,
                    _BASE,
                    http_port=8080,
                    advertise_ip="127.0.0.1",
                    heartbeat_interval=0.03,
                    on_registered=lambda: None,
                )
            )
            await asyncio.sleep(0.1)
            assert not task.done()  # validation error did not kill the task
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await task

    asyncio.run(run())


def test_keep_registered_survives_unreachable_coordinator():
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("coordinator down")

    async def run():
        async with _client(handler) as client:
            task = asyncio.create_task(
                keep_registered(
                    client,
                    _BASE,
                    http_port=8080,
                    advertise_ip="127.0.0.1",
                    heartbeat_interval=0.03,
                    on_registered=lambda: None,
                )
            )
            await asyncio.sleep(0.1)
            assert not task.done()  # kept retrying, did not crash
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await task

    asyncio.run(run())


def test_on_registered_fires_for_every_registration():
    """The hook must fire on re-registration, not just the first one.

    A restarted coordinator keeps declarations in memory only, so without
    this the fleet view loses every capacity denominator until some
    unrelated topology change happens to resend one.
    """
    calls = {"register": 0, "hook": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "POST":
            calls["register"] += 1
            return httpx.Response(
                200, json={"instance_id": "i1", "re_registered": False}
            )
        if request.method == "PUT":
            # Coordinator forgot us: forces a re-registration next tick.
            return httpx.Response(404, json={"error": "unknown"})
        return httpx.Response(204)

    def hook() -> None:
        calls["hook"] += 1

    async def run():
        async with _client(handler) as client:
            await _run_loop_briefly(client, instance_id="i1", on_registered=hook)

    asyncio.run(run())
    assert calls["register"] >= 2, "expected a re-registration after the 404"
    assert calls["hook"] == calls["register"]


def test_on_registered_is_required():
    """No default hook: a caller that republishes nothing says so."""
    # Standard
    import inspect

    parameter = inspect.signature(keep_registered).parameters["on_registered"]
    assert parameter.default is inspect.Parameter.empty
    assert parameter.kind is inspect.Parameter.KEYWORD_ONLY
