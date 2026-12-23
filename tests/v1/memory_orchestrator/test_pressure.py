# SPDX-License-Identifier: Apache-2.0
"""Exercise the private L1 pressure policy through its provider and HTTP calls."""

# Standard
from collections.abc import Iterator
from contextlib import ExitStack
from dataclasses import replace
from unittest.mock import Mock

# Third Party
import httpx
import pytest

# First Party
from lmcache.v1.memory_orchestrator._pressure import _L1PressurePolicy
from lmcache.v1.memory_orchestrator.pooling import MemoryPoolProvider
from tests.v1.memory_orchestrator.test_pooling import ALLOCATION, arena, reply

_Workers = tuple[dict[str, httpx.Client], Mock, list[str], dict[str, int]]


@pytest.fixture
def workers() -> Iterator[_Workers]:
    """Two full primary arenas and one extra range supplied on demand."""
    calls: list[str] = []
    pool = Mock(spec=MemoryPoolProvider)
    pool.acquire.side_effect = [ALLOCATION, replace(ALLOCATION, allocation_id="next")]
    used = {"a": 4096, "b": 4096}
    attached: set[str] = set()

    def handle(request: httpx.Request) -> httpx.Response:
        name = request.url.host
        operation = request.url.path.rsplit("/", 1)[-1]
        if operation == "status":
            primary = min(used[name], 4096)
            arenas = [dict(size_in_bytes=4096, used_bytes=primary, state="active")]
            if name in attached:
                arenas.append(dict(arena(), used_bytes=used[name] - primary))
            return reply({"arenas": arenas}, instance=name)
        assert request.headers["X-LMCache-Expected-Instance"] == name
        calls.append(f"{name}/{operation}")
        if operation == "add":
            assert not attached
            attached.add(name)
            return reply({"added": arena()}, instance=name)
        assert operation == "remove"
        if name in attached:
            attached.remove(name)
            return reply({"removed": {"arenas": [arena("draining")]}}, instance=name)
        return reply({}, 404, instance=name)

    with ExitStack() as stack:
        clients = {
            name: stack.enter_context(
                httpx.Client(
                    base_url=f"http://{name}", transport=httpx.MockTransport(handle)
                )
            )
            for name in ("a", "b")
        }
        yield clients, pool, calls, used


def test_pressure_handoff(workers: _Workers) -> None:
    """Require confirmed release and fresh pressure before switching workers."""
    clients, pool, calls, used = workers
    poll = _L1PressurePolicy(pool, clients, 4096)
    used["a"] = 2048
    for a in (3, 4, 5):
        poll({"a": a, "b": 0})
    used["a"] = 4096
    poll({"a": 6, "b": 1})
    assert not calls
    poll({"a": 9, "b": 2})
    assert calls == ["a/add"]
    # The provider rounded 4 KiB up to 8 KiB. The extra 4 KiB in use
    # still exceeds the primary even if there are no more failures.
    used["a"] = 8192
    for _ in range(3):
        poll({"a": 9, "b": 2})
    used["a"] = 4096
    for count in (3, 4):
        poll({"a": 9, "b": count})
    assert calls == ["a/add"]
    poll({"a": 9, "b": 5})
    assert calls == ["a/add", "a/remove"]
    pool.release.assert_not_called()
    poll({"a": 9, "b": 6})
    pool.release.assert_called_once_with(ALLOCATION.allocation_id)
    assert calls == ["a/add", "a/remove", "a/remove"]
    poll({"a": 9, "b": 7})
    assert pool.acquire.call_count == 1
    poll({"a": 9, "b": 8})
    assert calls[-1] == "b/add"
    assert [a.args[0] for a in pool.acquire.call_args_list] == ["a", "b"]


def test_pressure_needs_fresh_failures(workers: _Workers) -> None:
    """Counter resets, gaps and unchanged totals cannot accumulate pressure."""
    clients, pool, calls, _ = workers
    poll = _L1PressurePolicy(pool, clients, 8192)
    for count in (10, 11, 0, 1, 1, 2):
        poll({"a": count, "b": 0})
    with pytest.raises(ValueError):
        poll({"a": 3})
    poll({"a": 4, "b": 0})
    poll({"a": 5, "b": 0})
    assert not calls
    poll({"a": 6, "b": 0})
    assert calls == ["a/add"]
    for count in (6, 6, 7, 7, 7):
        poll({"a": count, "b": 0})
    assert calls == ["a/add"]


def test_uncertain_acquire_retries_the_same_grant(workers: _Workers) -> None:
    """A provider timeout cannot redirect an outstanding request to a peer."""
    clients, pool, calls, _ = workers
    pool.acquire.side_effect = [TimeoutError, ALLOCATION]
    poll = _L1PressurePolicy(pool, clients, 8192)
    poll({"a": 0, "b": 0})
    poll({"a": 1, "b": 0})
    with pytest.raises(TimeoutError):
        poll({"a": 2, "b": 0})
    poll({"a": 3, "b": 10})
    assert pool.acquire.call_args_list == [pool.acquire.call_args] * 2
    assert calls == ["a/add"]


def test_lost_remove_confirmation_blocks_peer(workers: _Workers) -> None:
    """Keep an uncertain lease fenced even if the peer remains full."""
    clients, pool, calls, _ = workers
    poll = _L1PressurePolicy(pool, clients, 8192)
    for step in (0, 1, 2, 2, 2, 2):
        poll({"a": step, "b": 0})

    def lose_reply(response: httpx.Response) -> None:
        if response.status_code == 404:
            raise httpx.ReadTimeout("lost removal reply")

    clients["a"].event_hooks["response"].append(lose_reply)
    with pytest.raises(httpx.ReadTimeout):
        poll({"a": 2, "b": 1})
    with pytest.raises(RuntimeError, match="uncertain"):
        poll({"a": 2, "b": 2})
    pool.release.assert_not_called()
    assert pool.acquire.call_count == 1
    assert calls == ["a/add", "a/remove", "a/remove"]
