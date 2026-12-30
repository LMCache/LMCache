# SPDX-License-Identifier: Apache-2.0
"""Exercise SET recovery on one loopback socket with scripted RESP2 replies."""

# Standard
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from typing import BinaryIO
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


def _serve_replies(conn: socket.socket, error: bytes) -> None:
    """Reject the first SET, accept the second and serve its value on GET."""
    with conn, conn.makefile("rb") as stream:
        assert _read_command(stream)[0] == b"SET"
        conn.sendall(error)

        command, key, value = _read_command(stream)
        assert command == b"SET"
        conn.sendall(b"+OK\r\n")

        assert _read_command(stream) == [b"GET", key]
        conn.sendall(b"$%d\r\n" % len(value) + value + b"\r\n")


@pytest.mark.parametrize(
    "error",
    [b"-OOM command not allowed when used memory > 'maxmemory'.\r\n", b"-ERR\r\n"],
    ids=["long-oom", "six-byte-err"],
)
def test_set_error_recovery(error: bytes) -> None:
    """A SET error leaves the same socket ready for a successful SET and GET."""
    redis = pytest.importorskip("lmcache.lmcache_redis")
    tags = MemoryTags(MemorySegment.STORAGE, MemoryResidency.REMOTE)
    with (
        socket.create_server(("127.0.0.1", 0)) as server,
        ThreadPoolExecutor(max_workers=1) as executor,
    ):
        server.settimeout(10)
        host, port = server.getsockname()
        client = redis.LMCacheRedisClient(host, port, num_workers=1)
        with closing(
            NativeConnectorL2Adapter(client, tags, max_capacity_gb=1)
        ) as adapter:
            conn, _ = server.accept()
            conn.settimeout(10)
            served = executor.submit(_serve_replies, conn, error)
            assert_store_fails(adapter)
            assert_store_and_load(adapter)
            served.result()
