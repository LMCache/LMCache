# SPDX-License-Identifier: Apache-2.0
"""Regression tests for issue #4342.

When a native connector's worker threads die during connection setup (e.g.
Redis auth never completes), every submitted task must still receive a failed
completion instead of hanging forever:
- queued tiles are drained with failure completions
- later submissions fail synchronously on the submit path (not queued)
"""

# Standard
from typing import Any
import select
import socket
import time

# Third Party
import pytest
import torch

try:
    # First Party
    from lmcache.lmcache_redis import LMCacheRedisClient

    _EXTENSION_AVAILABLE = True
except ImportError:
    _EXTENSION_AVAILABLE = False

if _EXTENSION_AVAILABLE:
    # First Party
    from lmcache.v1.distributed.api import (
        MemoryResidency,
        MemorySegment,
        MemoryTags,
        ObjectKey,
    )
    from lmcache.v1.distributed.l2_adapters.native_connector_l2_adapter import (
        NativeConnectorL2Adapter,
    )
    from lmcache.v1.memory_management import (
        MemoryFormat,
        MemoryObjMetadata,
        TensorMemoryObj,
    )

    _MEMORY_TAGS = MemoryTags(MemorySegment.STORAGE, MemoryResidency.REMOTE)

_COMPLETION_TIMEOUT = 10.0

pytestmark = pytest.mark.skipif(
    not _EXTENSION_AVAILABLE, reason="C++ extension not available"
)


class _BlockingAuthServer:
    """TCP server that accepts worker connections and never answers AUTH.

    Workers park inside ``create_connection()`` while waiting for the AUTH
    reply, which makes queue draining deterministic: submissions queue up,
    then disconnecting the sockets kills every worker at once.
    """

    def __init__(self) -> None:
        self._listener = socket.socket()
        self._listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self._listener.bind(("127.0.0.1", 0))
        self._listener.listen()
        self._listener.settimeout(5.0)
        self.port: int = self._listener.getsockname()[1]
        self._accepted: list[socket.socket] = []

    def accept_workers(self, count: int) -> None:
        for _ in range(count):
            conn, _ = self._listener.accept()
            self._accepted.append(conn)

    def disconnect(self) -> None:
        for conn in self._accepted:
            try:
                conn.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
            conn.close()
        self._accepted.clear()

    def close(self) -> None:
        self.disconnect()
        self._listener.close()


def _make_dead_socket() -> socket.socket:
    """Bind to a free port but do not listen — connect(2) gets ECONNREFUSED
    and the port stays claimed so nothing else can grab it."""
    s = socket.socket()
    s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    s.bind(("127.0.0.1", 0))
    return s


def _make_key(chunk_id: int) -> "ObjectKey":
    return ObjectKey(
        chunk_hash=ObjectKey.IntHash2Bytes(chunk_id),
        model_name="test_4342",
        kv_rank=0,
    )


def _make_obj(size: int = 64) -> "TensorMemoryObj":
    raw_data = torch.zeros(size, dtype=torch.float32)
    metadata = MemoryObjMetadata(
        shape=torch.Size([size]),
        dtype=torch.float32,
        address=0,
        phy_size=size * 4,
        fmt=MemoryFormat.KV_2LTD,
        ref_count=1,
    )
    return TensorMemoryObj(raw_data, metadata, parent_allocator=None)


def _wait_for_completions(
    client: Any, count: int, timeout: float = _COMPLETION_TIMEOUT
) -> list[tuple[int, bool, str, list[bool] | None]]:
    poller = select.poll()
    poller.register(client.event_fd(), select.POLLIN)
    completions: list[tuple[int, bool, str, list[bool] | None]] = []
    deadline = time.monotonic() + timeout
    while len(completions) < count:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            break
        if not poller.poll(remaining * 1000):
            break
        completions.extend(client.drain_completions())
    return completions


def _wait_for_task_failure(adapter: Any, task_id: int) -> None:
    """Assert a submitted store task completes with a failure.

    Polls the completed map — do not poll the native connector's eventfd
    (the adapter's demux thread owns it) and do not call drain_completions()
    (it would race the demux thread); completions surface through the
    adapter's completed map.
    """
    deadline = time.monotonic() + _COMPLETION_TIMEOUT
    completed: dict[Any, Any] = {}
    while time.monotonic() < deadline:
        completed = adapter.pop_completed_store_tasks()
        if task_id in completed:
            break
        time.sleep(0.01)

    assert task_id in completed, (
        f"task {task_id} got no completion within {_COMPLETION_TIMEOUT}s; "
        "workers died without reporting failure"
    )
    assert not completed[task_id].is_successful(), (
        f"task {task_id} unexpectedly succeeded against a dead endpoint"
    )


def test_worker_death_drains_queued_request() -> None:
    """Workers stuck in AUTH die when the server disconnects; the request
    submitted while they were blocked completes with the worker's error, and
    the next submission is rejected by the drained queue."""
    server = _BlockingAuthServer()
    try:
        client = LMCacheRedisClient("127.0.0.1", server.port, 2, password="secret")
        try:
            server.accept_workers(2)
            queued = client.submit_batch_set(["k"], [memoryview(bytearray(64))])
            server.disconnect()

            completions = _wait_for_completions(client, 1)
            assert len(completions) == 1
            future_id, ok, error, _ = completions[0]
            assert future_id == queued
            assert not ok
            assert "socket recv failed" in error

            rejected = client.submit_batch_set(["k"], [memoryview(bytearray(64))])
            fast_fail = _wait_for_completions(client, 1)
            assert len(fast_fail) == 1
            assert fast_fail[0][0] == rejected
            assert not fast_fail[0][1]
            assert "no live worker" in fast_fail[0][2]
        finally:
            client.close()
    finally:
        server.close()


def test_adapter_reports_failure_and_clears_pending_maps() -> None:
    """The L2 adapter surfaces the drained failure and pops its pending
    maps once completions arrive."""
    server = _BlockingAuthServer()
    try:
        client = LMCacheRedisClient("127.0.0.1", server.port, 2, password="secret")
        adapter = NativeConnectorL2Adapter(client, _MEMORY_TAGS)
        try:
            server.accept_workers(2)
            keys = [_make_key(0), _make_key(1)]
            objs = [_make_obj(), _make_obj()]
            task_id = adapter.submit_store_task(keys, objs)
            server.disconnect()
            _wait_for_task_failure(adapter, task_id)
            fast_fail_id = adapter.submit_store_task(keys, objs)
            _wait_for_task_failure(adapter, fast_fail_id)
        finally:
            adapter.close()
    finally:
        server.close()


def test_dead_endpoint_reports_failure() -> None:
    """A connector that cannot reach its endpoint reports a failed store
    instead of letting the task hang forever."""
    dead = _make_dead_socket()
    try:
        port = dead.getsockname()[1]
        client = LMCacheRedisClient("127.0.0.1", port, 4)
        adapter = NativeConnectorL2Adapter(client, _MEMORY_TAGS)
        try:
            keys = [_make_key(0)] * 3
            objs = [_make_obj() for _ in range(3)]
            task_id = adapter.submit_store_task(keys, objs)
            _wait_for_task_failure(adapter, task_id)
        finally:
            adapter.close()
    finally:
        dead.close()


def test_submit_after_close_raises() -> None:
    """Calling submit after close() raises instead of queueing work nobody
    will complete."""
    dead = _make_dead_socket()
    try:
        port = dead.getsockname()[1]
        client = LMCacheRedisClient("127.0.0.1", port, 1)
        client.close()
        with pytest.raises(RuntimeError, match="connector is closed"):
            client.submit_batch_set(["k"], [memoryview(bytearray(64))])
    finally:
        dead.close()
