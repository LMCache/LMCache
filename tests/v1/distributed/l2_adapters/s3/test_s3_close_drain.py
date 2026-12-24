# SPDX-License-Identifier: Apache-2.0
"""Regression tests verifying S3L2Adapter.close() drains native S3Requests."""

# Standard
from concurrent.futures import Future as ConcurrentFuture
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
import threading
import time

# Third Party
import pytest
import torch

# First Party
from lmcache.v1.distributed.api import MemoryLayoutDesc, ObjectKey
from lmcache.v1.distributed.config import L1MemoryManagerConfig
from lmcache.v1.distributed.l2_adapters import s3_l2_adapter as s3mod
from lmcache.v1.distributed.l2_adapters.s3_l2_adapter import (
    S3L2Adapter,
    S3L2AdapterConfig,
)
from lmcache.v1.distributed.memory_manager import L1MemoryManager


def _create_key(chunk_id: int) -> ObjectKey:
    return ObjectKey(
        chunk_hash=ObjectKey.IntHash2Bytes(chunk_id),
        model_name="close_drain_test",
        kv_rank=0,
    )


def _layout(size_bytes: int) -> MemoryLayoutDesc:
    return MemoryLayoutDesc(shapes=[torch.Size([size_bytes])], dtypes=[torch.uint8])


def _fill_bytes(buf: bytes | bytearray | memoryview, value: int) -> None:
    mv = memoryview(buf).cast("B")
    mv[:] = bytes([value]) * len(mv)


def test_close_drains_inflight_awscrt_get_before_returning() -> None:
    """After close() returns, an aborted S3 GET cannot overwrite freed L1 memory."""
    payload_size = 16 * 1024
    first_chunk_size = 4 * 1024
    payload = bytes([0xA5]) * payload_size

    first_chunk_sent = threading.Event()
    release_rest = threading.Event()

    class _SlowRangeHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def do_GET(self) -> None:  # noqa: N802
            self.send_response(206, "Partial Content")
            self.send_header("Content-Length", str(payload_size))
            self.send_header(
                "Content-Range", f"bytes 0-{payload_size - 1}/{payload_size}"
            )
            self.send_header("ETag", '"test-etag"')
            self.end_headers()
            try:
                self.wfile.write(payload[:first_chunk_size])
                self.wfile.flush()
                first_chunk_sent.set()
                release_rest.wait(timeout=2.0)
                self.wfile.write(payload[first_chunk_size:])
                self.wfile.flush()
            except OSError:
                # Expected when CRT cancels the request and drops the socket.
                pass

        def log_message(self, format: str, *args: object) -> None:
            return

    server = ThreadingHTTPServer(("127.0.0.1", 0), _SlowRangeHandler)
    server_thread = threading.Thread(target=server.serve_forever, daemon=True)
    server_thread.start()

    l1_mgr = L1MemoryManager(
        L1MemoryManagerConfig(size_in_bytes=1 << 20, use_lazy=False, align_bytes=4096)
    )
    adapter = S3L2Adapter(
        S3L2AdapterConfig(
            s3_endpoint=f"127.0.0.1:{server.server_address[1]}",
            s3_region="us-east-1",
            s3_num_io_threads=2,
            s3_prefer_http2=False,
            disable_tls=True,
            aws_access_key_id="test-key",
            aws_secret_access_key="test-secret",
        )
    )
    try:
        key = _create_key(1)
        status, objs = l1_mgr.allocate(_layout(payload_size), count=1)
        assert len(objs) == 1, status
        mem_obj = objs[0]
        old_ptr = mem_obj.data_ptr
        _fill_bytes(mem_obj.byte_array, 0x11)

        adapter.submit_load_task([key], [mem_obj])
        assert first_chunk_sent.wait(timeout=5.0)

        adapter.close()
        l1_mgr.free([mem_obj])

        status2, new_objs = l1_mgr.allocate(_layout(payload_size), count=1)
        assert len(new_objs) == 1, status2
        new_obj = new_objs[0]
        assert new_obj.data_ptr == old_ptr
        _fill_bytes(new_obj.byte_array, 0x22)

        # Release the rest of the HTTP body after L1 buffer reuse.
        release_rest.set()
        time.sleep(0.2)

        assert bytes(new_obj.byte_array) == bytes([0x22]) * payload_size
        l1_mgr.free([new_obj])
    finally:
        release_rest.set()
        adapter.close()
        l1_mgr.close()
        server.shutdown()
        server.server_close()


def test_close_raises_when_inflight_request_does_not_drain(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """If a native S3Request fails to settle by close timeout, close() must raise."""
    monkeypatch.setattr(s3mod, "_CLOSE_DRAIN_TIMEOUT_S", 0.05)

    started = threading.Event()
    captured_cb: dict[str, object] = {}

    class _HungS3Request:
        def __init__(self, *, on_done=None, **kwargs):
            self._finished_future: ConcurrentFuture = ConcurrentFuture()
            captured_cb["on_done"] = on_done
            captured_cb["future"] = self._finished_future

        @property
        def finished_future(self) -> ConcurrentFuture:
            started.set()
            return self._finished_future

        def cancel(self) -> None:
            # Simulate a stalled CRT request that ignores cancel until later.
            return

    monkeypatch.setattr(s3mod.s3, "S3Request", _HungS3Request)
    monkeypatch.setattr(
        s3mod,
        "_make_credentials_provider",
        lambda _config: s3mod.auth.AwsCredentialsProvider.new_static("k", "s"),
    )

    l1_mgr = L1MemoryManager(
        L1MemoryManagerConfig(size_in_bytes=1 << 20, use_lazy=False, align_bytes=4096)
    )
    adapter = S3L2Adapter(
        S3L2AdapterConfig(
            s3_endpoint="127.0.0.1:1",
            s3_region="us-east-1",
            s3_num_io_threads=1,
            s3_prefer_http2=False,
            disable_tls=True,
        )
    )
    objs: list[Any] = []
    try:
        _, objs = l1_mgr.allocate(_layout(4096), count=1)
        adapter.submit_load_task([_create_key(2)], [objs[0]])
        assert started.wait(timeout=2.0)

        with pytest.raises(RuntimeError, match="drain"):
            adapter.close()
    finally:
        monkeypatch.setattr(s3mod, "_CLOSE_DRAIN_TIMEOUT_S", 5.0)
        fut = captured_cb.get("future")
        if isinstance(fut, ConcurrentFuture) and not fut.done():
            fut.set_result(None)
        on_done = captured_cb.get("on_done")
        if callable(on_done):
            on_done(error=None, status_code=206)
        adapter.close()
        if objs:
            l1_mgr.free(objs)
        l1_mgr.close()


def test_close_retry_drains_after_timeout(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A retry of close() after a drain timeout must drain again and finish teardown."""
    monkeypatch.setattr(s3mod, "_CLOSE_DRAIN_TIMEOUT_S", 0.05)

    started = threading.Event()
    captured_cb: dict[str, object] = {}
    state = {"created": 0, "cancel_calls": 0, "done_called": False}

    class _StalledThenFinishS3Request:
        def __init__(self, *, on_done=None, **kwargs):
            state["created"] += 1
            self._finished_future: ConcurrentFuture = ConcurrentFuture()
            captured_cb["on_done"] = on_done
            captured_cb["future"] = self._finished_future

        @property
        def finished_future(self) -> ConcurrentFuture:
            started.set()
            return self._finished_future

        def cancel(self) -> None:
            state["cancel_calls"] += 1

    monkeypatch.setattr(s3mod.s3, "S3Request", _StalledThenFinishS3Request)
    monkeypatch.setattr(
        s3mod,
        "_make_credentials_provider",
        lambda _config: s3mod.auth.AwsCredentialsProvider.new_static("k", "s"),
    )

    l1_mgr = L1MemoryManager(
        L1MemoryManagerConfig(size_in_bytes=1 << 20, use_lazy=False, align_bytes=4096)
    )
    adapter = S3L2Adapter(
        S3L2AdapterConfig(
            s3_endpoint="127.0.0.1:1",
            s3_region="us-east-1",
            s3_num_io_threads=1,
            s3_prefer_http2=False,
            disable_tls=True,
        )
    )
    objs: list[Any] = []
    try:
        _, objs = l1_mgr.allocate(_layout(4096), count=1)
        adapter.submit_load_task([_create_key(3)], [objs[0]])
        assert started.wait(timeout=2.0)

        with pytest.raises(RuntimeError, match="drain"):
            adapter.close()
        assert state["cancel_calls"] == 1

        # New submissions stay rejected even though drain has not completed yet.
        adapter.submit_load_task([_create_key(4)], [objs[0]])
        assert state["created"] == 1

        # While still stuck, a retry must attempt the drain again and raise.
        with pytest.raises(RuntimeError, match="drain"):
            adapter.close()
        assert state["cancel_calls"] == 2

        # Once the in-flight request completes, retrying close() succeeds and
        # finishes teardown.
        monkeypatch.setattr(s3mod, "_CLOSE_DRAIN_TIMEOUT_S", 5.0)
        fut = captured_cb["future"]
        assert isinstance(fut, ConcurrentFuture)
        fut.set_result(None)
        on_done = captured_cb["on_done"]
        assert callable(on_done)
        state["done_called"] = True
        on_done(error=None, status_code=206)

        adapter.close()
        assert not adapter.report_status()["is_healthy"]

        # Subsequent close() after completed teardown is a no-op.
        adapter.close()
    finally:
        monkeypatch.setattr(s3mod, "_CLOSE_DRAIN_TIMEOUT_S", 5.0)
        fut = captured_cb.get("future")
        if isinstance(fut, ConcurrentFuture) and not fut.done():
            fut.set_result(None)
        on_done = captured_cb.get("on_done")
        if not state["done_called"] and callable(on_done):
            state["done_called"] = True
            on_done(error=None, status_code=206)
        adapter.close()
        if objs:
            l1_mgr.free(objs)
        l1_mgr.close()
