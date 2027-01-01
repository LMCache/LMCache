# SPDX-License-Identifier: Apache-2.0
"""Exercise the native client against a RESP peer that controls reply timing."""

# Future
from __future__ import annotations

# Standard
from collections.abc import Iterator
from contextlib import closing, contextmanager
from typing import TYPE_CHECKING
import select
import socket

# Third Party
import pytest

if TYPE_CHECKING:
    # First Party
    from lmcache.lmcache_redis import LMCacheRedisClient
else:
    pytest.importorskip("torch")
    LMCacheRedisClient = pytest.importorskip("lmcache.lmcache_redis").LMCacheRedisClient

_TIMEOUT = 5
_EXISTS = b"*2\r\n$6\r\nEXISTS\r\n"
_A = _EXISTS + b"$1\r\na\r\n"
_B = _EXISTS + b"$4\r\nb\r\n\x00\r\n"


@pytest.fixture
def server() -> Iterator[socket.socket]:
    """Listen on an ephemeral port with a bounded wait for connections."""
    with socket.create_server(("127.0.0.1", 0)) as listener:
        listener.settimeout(_TIMEOUT)
        yield listener


@contextmanager
def _expect_commands(
    server: socket.socket, commands: bytes, *, auth: bytes = b""
) -> Iterator[socket.socket]:
    """Accept one worker and withhold all replies until its commands arrive."""
    peer, _ = server.accept()
    with peer, peer.makefile("rb") as stream:
        peer.settimeout(_TIMEOUT)
        if auth:
            assert stream.read(len(auth)) == auth
            peer.sendall(b"+OK\r\n")
        assert stream.read(len(commands)) == commands
        yield peer


def _completion(client: LMCacheRedisClient) -> tuple[int, bool, str, list[bool] | None]:
    """Wait for the native event and require exactly one batch completion."""
    poller = select.poll()
    poller.register(client.event_fd(), select.POLLIN)
    assert poller.poll(_TIMEOUT * 1000), "missing batch completion"
    (result,) = client.drain_completions()
    return result


def test_empty_batch_rejected(server: socket.socket) -> None:
    """An empty request still fails synchronously before queuing any work."""
    with closing(LMCacheRedisClient(*server.getsockname(), 1)) as client:
        with pytest.raises(RuntimeError, match="keys list is empty"):
            client.submit_batch_exists([])


@pytest.mark.parametrize(
    ("keys", "commands", "reply", "expected"),
    [
        (["a", "a"], _A * 2, b":1\r\n" * 2, [True, True]),
        (["a"] * 1025, _A * 1025, b":0\r\n" * 1025, [False] * 1025),
        (
            ["a", "b\r\n\x00", "a"],
            _A + _B + _A,
            b":1\r\n:0\r\n:1\r\n",
            [True, False, True],
        ),
    ],
    ids=["hits", "large-miss", "mixed-binary-duplicate"],
)
def test_exists_pipeline(
    server: socket.socket,
    keys: list[str],
    commands: bytes,
    reply: bytes,
    expected: list[bool],
) -> None:
    """Every command must be outstanding before the first reply is sent."""
    with closing(LMCacheRedisClient(*server.getsockname(), 1)) as client:
        future = client.submit_batch_exists(keys)
        with _expect_commands(server, commands) as peer:
            peer.sendall(reply[:3])
            peer.sendall(reply[3:])
            assert _completion(client) == (future, True, "", expected)


@pytest.mark.parametrize(
    "reply",
    [b":1\r\n:0\r", b":1\r\n:2\r\n:1\r\n", b":1\r\n-ERR denied\r\n:1\r\n"],
    ids=["truncated", "invalid-integer", "redis-error"],
)
def test_failed_pipeline_does_not_poison_next_lookup(
    server: socket.socket, reply: bytes
) -> None:
    """Fail the batch once and keep stale replies out of the next result."""
    with closing(LMCacheRedisClient(*server.getsockname(), 1)) as client:
        future = client.submit_batch_exists(["a"] * 3)
        with _expect_commands(server, _A * 3) as peer:
            peer.sendall(reply)
            if reply.endswith(b"\r"):
                peer.shutdown(socket.SHUT_WR)
            done, ok, error, results = _completion(client)
            assert done == future and not ok and error
            assert results == [True, False, False]

        next_id = client.submit_batch_exists(["a"])
        with _expect_commands(server, _A) as fresh:
            fresh.sendall(b":0\r\n")
            assert _completion(client) == (next_id, True, "", [False])


def test_reauthenticate_before_store_after_failed_lookup(server: socket.socket) -> None:
    """The next operation can be a write on the same authenticated worker."""
    auth = b"*2\r\n$4\r\nAUTH\r\n$4\r\ntest\r\n"
    with closing(
        LMCacheRedisClient(*server.getsockname(), 1, password="test")
    ) as client:
        lookup = client.submit_batch_exists(["a", "a"])
        with _expect_commands(server, _A * 2, auth=auth) as peer:
            peer.sendall(b"-ERR denied\r\n:1\r\n")
            done, ok, error, _ = _completion(client)
            assert done == lookup and not ok and error

        value = memoryview(b"x")
        store = client.submit_batch_set(["a"], [value])
        command = b"*3\r\n$3\r\nSET\r\n$1\r\na\r\n$1\r\nx\r\n"
        with _expect_commands(server, command, auth=auth) as fresh:
            fresh.sendall(b"+OK\r\n")
            assert _completion(client) == (store, True, "", None)


def test_connection_refused_does_not_strand_lookup() -> None:
    """A worker must complete a failed lookup and survive until Redis starts."""
    with socket.socket() as server:
        # Reserve the port without listening so connect() gets ECONNREFUSED.
        server.bind(("127.0.0.1", 0))
        server.settimeout(_TIMEOUT)
        with closing(LMCacheRedisClient(*server.getsockname(), 1)) as client:
            first = client.submit_batch_exists(["a", "a"])
            done, ok, error, results = _completion(client)
            assert done == first and not ok and error
            assert results == [False, False]

            server.listen()
            second = client.submit_batch_exists(["a", "a"])
            with _expect_commands(server, _A * 2) as peer:
                peer.sendall(b":1\r\n:1\r\n")
                assert _completion(client) == (second, True, "", [True, True])
