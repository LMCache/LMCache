# SPDX-License-Identifier: Apache-2.0
"""Exercise reply framing on one loopback socket with scripted RESP2 replies."""

# Standard
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing, contextmanager
from typing import BinaryIO
import select
import socket

# Third Party
import pytest

# First Party
from lmcache.v1.distributed.api import MemoryResidency, MemorySegment, MemoryTags
from lmcache.v1.distributed.l2_adapters.native_connector_l2_adapter import (
    NativeConnectorL2Adapter,
)

# Local
from .utils import assert_store_and_load, assert_store_fails


def _read_command(stream: BinaryIO) -> list[bytes]:
    """Read a RESP2 array of bulk strings from the worker."""
    count = int(stream.readline().removeprefix(b"*"))
    args = []
    for _ in range(count):
        size = int(stream.readline().removeprefix(b"$"))
        args.append(stream.read(size))
        assert stream.read(2) == b"\r\n"
    return args


def _serve_replies(server: socket.socket, first_command: bytes, reply: bytes) -> None:
    """Send the scripted reply, then serve a SET and GET on the same socket."""
    conn, _ = server.accept()
    conn.settimeout(10)
    with conn, conn.makefile("rb") as stream:
        assert _read_command(stream)[0] == first_command
        conn.sendall(reply)

        command, key, value = _read_command(stream)
        assert command == b"SET"
        conn.sendall(b"+OK\r\n")

        assert _read_command(stream) == [b"GET", key]
        conn.sendall(b"$%d\r\n" % len(value) + value + b"\r\n")


@contextmanager
def _scripted_server(command: bytes, reply: bytes) -> Iterator[tuple[str, int]]:
    """Listen for a single worker and verify its command sequence."""
    with (
        socket.create_server(("127.0.0.1", 0)) as server,
        ThreadPoolExecutor(max_workers=1) as executor,
    ):
        server.settimeout(10)
        served = executor.submit(_serve_replies, server, command, reply)
        yield server.getsockname()
        served.result()


@pytest.mark.parametrize(
    "error",
    [b"-OOM command not allowed when used memory > 'maxmemory'.\r\n", b"-ERR\r\n"],
    ids=["long-oom", "six-byte-err"],
)
def test_set_error_recovery(error: bytes) -> None:
    """A SET error leaves the same socket ready for a successful SET and GET."""
    redis = pytest.importorskip("lmcache.lmcache_redis")
    tags = MemoryTags(MemorySegment.STORAGE, MemoryResidency.REMOTE)
    with _scripted_server(b"SET", error) as (host, port):
        client = redis.LMCacheRedisClient(host, port, num_workers=1)
        with closing(
            NativeConnectorL2Adapter(client, tags, max_capacity_gb=1)
        ) as adapter:
            assert_store_fails(adapter)
            assert_store_and_load(adapter)


@pytest.mark.parametrize("command", [b"DEL", b"EXISTS"])
@pytest.mark.parametrize(
    "reply, expected",
    [
        (b":1\r\n", True),
        (b":0\r\n", False),
        (b"-READONLY You can't write against a read only replica.\r\n", None),
        (b":10\r\n", None),
        (b"\r\n", None),
    ],
    ids=["one", "zero", "readonly", "unexpected-integer", "empty-line"],
)
def test_single_key_integer_reply(
    command: bytes,
    reply: bytes,
    expected: bool | None,
    capfd: pytest.CaptureFixture[str],
) -> None:
    """A single-key result or error leaves the worker ready for SET and GET."""
    redis = pytest.importorskip("lmcache.lmcache_redis")
    with (
        _scripted_server(command, reply) as (host, port),
        closing(redis.LMCacheRedisClient(host, port, num_workers=1)) as client,
    ):

        def complete(task_id: int) -> tuple[bool, str, list[bool] | None]:
            assert select.select([client.event_fd()], [], [], 10)[0]
            [(completed_id, ok, error, results)] = client.drain_completions()
            assert completed_id == task_id
            return ok, error, results

        submit = (
            client.submit_batch_delete
            if command == b"DEL"
            else client.submit_batch_exists
        )
        ok, error, results = complete(submit(["key"]))
        assert results == [expected is True]
        # DEL reports errors per key, while EXISTS fails the batch.
        assert ok == (command == b"DEL" or expected is not None)

        value = b"next value"
        assert complete(client.submit_batch_set(["next"], [memoryview(value)])) == (
            True,
            "",
            None,
        )

        dest = bytearray(len(value))
        assert complete(client.submit_batch_get(["next"], [memoryview(dest)])) == (
            True,
            "",
            [True],
        )
        assert dest == value
        if expected is None:
            diagnostic = capfd.readouterr().err if command == b"DEL" else error
            assert f"{command.decode()} failed: {reply.decode().rstrip()}" in diagnostic
