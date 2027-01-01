# SPDX-License-Identifier: Apache-2.0
"""
Integration test for the RESP L2 adapter in MP mode.

Requires a running Redis server. Skipped if Redis or the C++ extension
is unavailable.
"""

# Standard
import os
import select
import socket
import subprocess
import threading
import time

# Third Party
import pytest
import torch

# First Party
from lmcache.v1.distributed.api import (
    MemoryLayoutDesc,
    MemoryResidency,
    MemorySegment,
    MemoryTags,
    ObjectKey,
)
from lmcache.v1.memory_management import (
    MemoryFormat,
    MemoryObjMetadata,
    TensorMemoryObj,
)
from lmcache.v1.platform import consume_fd

_MEMORY_TAGS = MemoryTags(MemorySegment.STORAGE, MemoryResidency.REMOTE)

_EMPTY_LAYOUT = MemoryLayoutDesc(shapes=[], dtypes=[])

REDIS_HOST = os.environ.get("REDIS_HOST", "localhost")
REDIS_PORT = int(os.environ.get("REDIS_PORT", "6399"))


def _redis_available() -> bool:
    """Check if Redis is reachable."""
    try:
        result = subprocess.run(
            ["redis-cli", "-h", REDIS_HOST, "-p", str(REDIS_PORT), "ping"],
            capture_output=True,
            text=True,
            timeout=3,
        )
        return result.stdout.strip() == "PONG"
    except Exception:
        return False


def _native_client_available() -> bool:
    """Check if the C++ Redis extension can be imported."""
    try:
        # First Party
        from lmcache.lmcache_redis import LMCacheRedisClient  # noqa: F401

        return True
    except ImportError:
        return False


requires_redis = pytest.mark.skipif(
    not _redis_available(),
    reason=f"Redis not available at {REDIS_HOST}:{REDIS_PORT}",
)
requires_native = pytest.mark.skipif(
    not _native_client_available(),
    reason="C++ Redis extension (lmcache_redis) not available",
)


def create_object_key(chunk_id: int, model_name: str = "test_model") -> ObjectKey:
    return ObjectKey(
        chunk_hash=ObjectKey.IntHash2Bytes(chunk_id),
        model_name=model_name,
        kv_rank=0,
    )


def create_memory_obj(size: int = 256, fill_value: float = 1.0) -> TensorMemoryObj:
    raw_data = torch.empty(size, dtype=torch.float32)
    raw_data.fill_(fill_value)
    metadata = MemoryObjMetadata(
        shape=torch.Size([size]),
        dtype=torch.float32,
        address=0,
        phy_size=size * 4,
        fmt=MemoryFormat.KV_2LTD,
        ref_count=1,
    )
    return TensorMemoryObj(raw_data, metadata, parent_allocator=None)


def wait_for_event_fd(event_fd: int, timeout: float = 10.0) -> bool:
    poll = select.poll()
    poll.register(event_fd, select.POLLIN)
    events = poll.poll(timeout * 1000)
    if events:
        try:
            consume_fd(event_fd)
        except BlockingIOError:
            pass
        return True
    return False


def flush_redis():
    """Flush the test Redis database."""
    subprocess.run(
        ["redis-cli", "-h", REDIS_HOST, "-p", str(REDIS_PORT), "FLUSHDB"],
        capture_output=True,
        timeout=3,
    )


@requires_redis
@requires_native
class TestRESPL2AdapterIntegration:
    """Integration tests using real Redis + real C++ RESP connector."""

    @pytest.fixture(autouse=True)
    def setup_adapter(self):
        flush_redis()

        # First Party
        from lmcache.lmcache_redis import LMCacheRedisClient
        from lmcache.v1.distributed.l2_adapters.native_connector_l2_adapter import (
            NativeConnectorL2Adapter,
        )

        native_client = LMCacheRedisClient(REDIS_HOST, REDIS_PORT, 4)
        self.adapter = NativeConnectorL2Adapter(native_client, _MEMORY_TAGS)
        yield
        self.adapter.close()
        flush_redis()

    def test_event_fds_are_distinct(self):
        fds = {
            self.adapter.get_store_event_fd(),
            self.adapter.get_lookup_and_lock_event_fd(),
            self.adapter.get_load_event_fd(),
        }
        assert len(fds) == 3

    def test_store_and_lookup(self):
        """Store objects to Redis, then verify lookup finds them."""
        keys = [create_object_key(i) for i in range(5)]
        objs = [create_memory_obj(size=64, fill_value=float(i)) for i in range(5)]

        store_fd = self.adapter.get_store_event_fd()
        lookup_fd = self.adapter.get_lookup_and_lock_event_fd()

        # Store
        store_tid = self.adapter.submit_store_task(keys, objs)
        assert wait_for_event_fd(store_fd)
        completed = self.adapter.pop_completed_store_tasks()
        assert completed[store_tid].is_successful()

        # Lookup all — should find everything
        lookup_tid = self.adapter.submit_lookup_and_lock_task(keys, {0: _EMPTY_LAYOUT})
        assert wait_for_event_fd(lookup_fd)
        bitmap = self.adapter.query_lookup_and_lock_result(lookup_tid)
        assert bitmap is not None
        for i in range(5):
            assert bitmap.test(i) is True, f"Key {i} not found in lookup"

        # Unlock
        self.adapter.submit_unlock(keys)

    def test_lookup_nonexistent_keys(self):
        """Lookup for keys not in Redis should return all zeros."""
        keys = [create_object_key(i + 1000) for i in range(3)]
        lookup_fd = self.adapter.get_lookup_and_lock_event_fd()

        lookup_tid = self.adapter.submit_lookup_and_lock_task(keys, {0: _EMPTY_LAYOUT})
        assert wait_for_event_fd(lookup_fd)
        bitmap = self.adapter.query_lookup_and_lock_result(lookup_tid)
        assert bitmap is not None
        for i in range(3):
            assert bitmap.test(i) is False

    def test_full_store_lookup_load_workflow(self):
        """End-to-end: store → lookup → load, verify data integrity."""
        key = create_object_key(42)
        store_obj = create_memory_obj(size=512, fill_value=3.14)
        load_obj = create_memory_obj(size=512, fill_value=0.0)

        store_fd = self.adapter.get_store_event_fd()
        lookup_fd = self.adapter.get_lookup_and_lock_event_fd()
        load_fd = self.adapter.get_load_event_fd()

        # Store
        store_tid = self.adapter.submit_store_task([key], [store_obj])
        assert wait_for_event_fd(store_fd)
        assert self.adapter.pop_completed_store_tasks()[store_tid].is_successful()

        # Lookup
        lookup_tid = self.adapter.submit_lookup_and_lock_task([key], {0: _EMPTY_LAYOUT})
        assert wait_for_event_fd(lookup_fd)
        bitmap = self.adapter.query_lookup_and_lock_result(lookup_tid)
        assert bitmap.test(0) is True

        # Load
        load_tid = self.adapter.submit_load_task([key], [load_obj])
        assert wait_for_event_fd(load_fd)
        bitmap = self.adapter.query_load_result(load_tid)
        assert bitmap.test(0) is True

        # Verify data integrity
        assert torch.allclose(load_obj.tensor, store_obj.tensor), (
            "Loaded data does not match stored data"
        )

        # Unlock
        self.adapter.submit_unlock([key])

    def test_batch_store_lookup_load(self):
        """Batch workflow with multiple objects."""
        n = 10
        keys = [create_object_key(i) for i in range(n)]
        store_objs = [
            create_memory_obj(size=128, fill_value=float(i * 7)) for i in range(n)
        ]
        load_objs = [create_memory_obj(size=128, fill_value=0.0) for _ in range(n)]

        store_fd = self.adapter.get_store_event_fd()
        lookup_fd = self.adapter.get_lookup_and_lock_event_fd()
        load_fd = self.adapter.get_load_event_fd()

        # Store all
        store_tid = self.adapter.submit_store_task(keys, store_objs)
        assert wait_for_event_fd(store_fd)
        assert self.adapter.pop_completed_store_tasks()[store_tid].is_successful()

        # Lookup all
        lookup_tid = self.adapter.submit_lookup_and_lock_task(keys, {0: _EMPTY_LAYOUT})
        assert wait_for_event_fd(lookup_fd)
        bitmap = self.adapter.query_lookup_and_lock_result(lookup_tid)
        for i in range(n):
            assert bitmap.test(i) is True

        # Load all
        load_tid = self.adapter.submit_load_task(keys, load_objs)
        assert wait_for_event_fd(load_fd)
        bitmap = self.adapter.query_load_result(load_tid)
        for i in range(n):
            assert bitmap.test(i) is True
            assert torch.allclose(load_objs[i].tensor, store_objs[i].tensor), (
                f"Data mismatch for key {i}"
            )

        self.adapter.submit_unlock(keys)

    def test_mixed_lookup_existing_and_missing(self):
        """Lookup a mix of stored and non-stored keys."""
        stored_keys = [create_object_key(i) for i in range(3)]
        stored_objs = [create_memory_obj(fill_value=float(i)) for i in range(3)]

        store_fd = self.adapter.get_store_event_fd()
        lookup_fd = self.adapter.get_lookup_and_lock_event_fd()

        # Store first 3
        self.adapter.submit_store_task(stored_keys, stored_objs)
        assert wait_for_event_fd(store_fd)
        self.adapter.pop_completed_store_tasks()

        # Lookup 5 keys (3 stored + 2 missing)
        all_keys = stored_keys + [create_object_key(100), create_object_key(101)]
        lookup_tid = self.adapter.submit_lookup_and_lock_task(
            all_keys, {0: _EMPTY_LAYOUT}
        )
        assert wait_for_event_fd(lookup_fd)
        bitmap = self.adapter.query_lookup_and_lock_result(lookup_tid)

        for i in range(3):
            assert bitmap.test(i) is True, f"Stored key {i} should be found"
        assert bitmap.test(3) is False, "Missing key should not be found"
        assert bitmap.test(4) is False, "Missing key should not be found"

        self.adapter.submit_unlock(stored_keys)

    def test_factory_creates_adapter(self):
        """Verify the factory can create a RESP L2 adapter from config."""
        # First Party
        from lmcache.v1.distributed.l2_adapters import create_l2_adapter
        from lmcache.v1.distributed.l2_adapters.resp_l2_adapter import (
            RESPL2AdapterConfig,
        )

        config = RESPL2AdapterConfig(host=REDIS_HOST, port=REDIS_PORT, num_workers=2)
        adapter = create_l2_adapter(config)
        try:
            # Should have valid event fds
            assert adapter.get_store_event_fd() >= 0
            assert adapter.get_lookup_and_lock_event_fd() >= 0
            assert adapter.get_load_event_fd() >= 0
        finally:
            adapter.close()


def _recv_exact(sock: socket.socket, n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        chunk = sock.recv(n - len(buf))
        if not chunk:
            raise ConnectionError("EOF")
        buf.extend(chunk)
    return bytes(buf)


def _recv_line(sock: socket.socket) -> bytes:
    buf = bytearray()
    while True:
        chunk = sock.recv(1)
        if not chunk:
            raise ConnectionError("EOF")
        buf.extend(chunk)
        if buf.endswith(b"\r\n"):
            return bytes(buf[:-2])


def _read_resp_array(sock: socket.socket) -> list[bytes]:
    header = _recv_line(sock)
    if not header.startswith(b"*"):
        raise ValueError(f"Unexpected RESP header: {header!r}")
    count = int(header[1:])
    args: list[bytes] = []
    for _ in range(count):
        size_line = _recv_line(sock)
        if not size_line.startswith(b"$"):
            raise ValueError(f"Unexpected RESP bulk header: {size_line!r}")
        length = int(size_line[1:])
        data = _recv_exact(sock, length)
        if _recv_exact(sock, 2) != b"\r\n":
            raise ValueError("Missing RESP bulk trailer")
        args.append(data)
    return args


class _MiniRESPServer:
    """Minimal TCP RESP2 server supporting forced client disconnects."""

    def __init__(self, password: str = "") -> None:
        self.password = password
        self.auth_count = 0
        self._lock = threading.Lock()
        self._kv: dict[bytes, bytes] = {}
        self._clients: list[socket.socket] = []
        self._threads: list[threading.Thread] = []
        self._stopping = False
        self._sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self._sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self._sock.bind(("127.0.0.1", 0))
        self._sock.listen(16)
        self.port = int(self._sock.getsockname()[1])
        self._accept_thread = threading.Thread(target=self._accept_loop, daemon=True)
        self._accept_thread.start()

    def _accept_loop(self) -> None:
        while not self._stopping:
            try:
                client, _ = self._sock.accept()
            except OSError:
                break
            with self._lock:
                self._clients.append(client)
                t = threading.Thread(
                    target=self._client_loop, args=(client,), daemon=True
                )
                self._threads.append(t)
                t.start()

    def _client_loop(self, client: socket.socket) -> None:
        authed = not self.password
        try:
            while not self._stopping:
                args = _read_resp_array(client)
                cmd = args[0].upper()
                if cmd == b"AUTH":
                    provided = args[1] if len(args) == 2 else args[2]
                    if provided == self.password.encode("utf-8"):
                        authed = True
                        with self._lock:
                            self.auth_count += 1
                        client.sendall(b"+OK\r\n")
                    else:
                        client.sendall(b"-ERR invalid password\r\n")
                elif not authed:
                    client.sendall(b"-NOAUTH Authentication required.\r\n")
                elif cmd == b"SET" and len(args) == 3:
                    with self._lock:
                        self._kv[args[1]] = args[2]
                    client.sendall(b"+OK\r\n")
                elif cmd == b"EXISTS" and len(args) == 2:
                    with self._lock:
                        exists = args[1] in self._kv
                    client.sendall(b":1\r\n" if exists else b":0\r\n")
                elif cmd == b"GET" and len(args) == 2:
                    with self._lock:
                        val = self._kv.get(args[1])
                    if val is None:
                        client.sendall(b"$-1\r\n")
                    else:
                        header = f"${len(val)}\r\n".encode("ascii")
                        client.sendall(header + val + b"\r\n")
                elif cmd == b"DEL" and len(args) == 2:
                    with self._lock:
                        existed = self._kv.pop(args[1], None) is not None
                    client.sendall(b":1\r\n" if existed else b":0\r\n")
                else:
                    client.sendall(b"-ERR unknown command\r\n")
        except (ConnectionError, OSError, ValueError):
            pass
        finally:
            with self._lock:
                if client in self._clients:
                    self._clients.remove(client)
            client.close()

    def disconnect_all(self) -> None:
        with self._lock:
            clients = list(self._clients)
        for client in clients:
            try:
                client.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            with self._lock:
                if not self._clients:
                    return
            time.sleep(0.01)
        raise AssertionError("Timed out waiting for client sockets to close")

    def close(self) -> None:
        self._stopping = True
        try:
            self._sock.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass
        try:
            self._sock.close()
        except OSError:
            pass
        self.disconnect_all()
        self._accept_thread.join(timeout=2.0)
        with self._lock:
            threads = list(self._threads)
        for t in threads:
            t.join(timeout=2.0)


@requires_native
class TestRESPL2AdapterReconnect:
    """Regression tests for reconnecting native RESP workers after disconnect."""

    def test_reconnect_and_reauth_after_server_disconnect(self):
        # First Party
        from lmcache.lmcache_redis import LMCacheRedisClient
        from lmcache.v1.distributed.l2_adapters.native_connector_l2_adapter import (
            NativeConnectorL2Adapter,
        )

        password = "test-resp-password"
        num_workers = 2
        server = _MiniRESPServer(password=password)
        native_client = LMCacheRedisClient(
            "127.0.0.1", server.port, num_workers, "", password
        )
        adapter = NativeConnectorL2Adapter(native_client, _MEMORY_TAGS)
        try:
            keys = [create_object_key(i) for i in range(5)]
            store_objs = [
                create_memory_obj(size=16384, fill_value=float(i + 1))
                for i in range(5)
            ]
            store_fd = adapter.get_store_event_fd()
            lookup_fd = adapter.get_lookup_and_lock_event_fd()
            load_fd = adapter.get_load_event_fd()

            store_tid = adapter.submit_store_task(keys, store_objs)
            assert wait_for_event_fd(store_fd)
            assert adapter.pop_completed_store_tasks()[store_tid].is_successful()

            lookup_tid = adapter.submit_lookup_and_lock_task(
                keys, {0: _EMPTY_LAYOUT}
            )
            assert wait_for_event_fd(lookup_fd)
            bitmap = adapter.query_lookup_and_lock_result(lookup_tid)
            assert bitmap is not None
            assert all(bitmap.test(i) for i in range(5))
            auths_before = server.auth_count

            server.disconnect_all()

            dropped_objs = [
                create_memory_obj(size=16384, fill_value=0.0) for _ in range(5)
            ]
            drop_tid = adapter.submit_load_task(keys, dropped_objs)
            assert wait_for_event_fd(load_fd)
            drop_bitmap = adapter.query_load_result(drop_tid)
            assert drop_bitmap is not None
            assert not any(drop_bitmap.test(i) for i in range(5))
            adapter.submit_unlock(keys)

            # Retry through the same adapter must reconnect, re-authenticate,
            # and return all five stored objects intact.
            retry_lookup_tid = adapter.submit_lookup_and_lock_task(
                keys, {0: _EMPTY_LAYOUT}
            )
            assert wait_for_event_fd(lookup_fd)
            retry_bitmap = adapter.query_lookup_and_lock_result(retry_lookup_tid)
            assert retry_bitmap is not None
            assert all(retry_bitmap.test(i) for i in range(5))

            retry_objs = [
                create_memory_obj(size=16384, fill_value=0.0) for _ in range(5)
            ]
            retry_load_tid = adapter.submit_load_task(keys, retry_objs)
            assert wait_for_event_fd(load_fd)
            retry_load_bitmap = adapter.query_load_result(retry_load_tid)
            assert retry_load_bitmap is not None
            for i in range(5):
                assert retry_load_bitmap.test(i) is True
                assert torch.equal(retry_objs[i].tensor, store_objs[i].tensor)
            assert server.auth_count >= auths_before + num_workers

            adapter.submit_unlock(keys)
        finally:
            adapter.close()
            server.close()
