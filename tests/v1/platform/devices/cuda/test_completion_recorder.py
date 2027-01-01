# SPDX-License-Identifier: Apache-2.0

"""Tests for the C++ CompletionRecorder and DeviceHostFuncDispatcher."""

# Standard
import threading
import time

# Third Party
import msgspec
import pytest

# First Party
from lmcache import torch_dev, torch_device_type
from lmcache.v1.distributed.api import ObjectKey
from lmcache.v1.multiprocess.native_completion import (
    DeviceHostFuncDispatcher,
    submit_callback_to_stream,
)

pytestmark = pytest.mark.cuda


if not (torch_dev.is_available() and torch_device_type == "cuda"):
    pytest.skip(
        "requires available CUDA runtime",
        allow_module_level=True,
    )

try:
    # First Party
    import lmcache.cuda_ops as cuda_ops
except ImportError:
    pytest.skip(
        "requires lmcache.cuda_ops",
        allow_module_level=True,
    )

if not hasattr(cuda_ops, "record_completion_on_stream"):
    pytest.skip(
        "requires native record_completion_on_stream",
        allow_module_level=True,
    )

cupy = pytest.importorskip("cupy", reason="requires cupy")


@pytest.fixture()
def stream():
    s = cupy.cuda.Stream()
    yield s
    s.synchronize()


@pytest.fixture()
def dispatcher():
    d = DeviceHostFuncDispatcher(drain_interval_seconds=0.001)
    d.start()
    yield d
    d.stop()


class TestRecordAndDrain:
    """Low-level tests on cuda_ops.record_completion_on_stream / drain."""

    def test_drain_empty(self):
        completions = cuda_ops.drain_recorded_completions()
        assert completions == []

    def test_single_completion_payload_is_bytes(self, stream):
        # drain must hand back py::bytes, not utf-8-decoded str — msgpack
        # output is arbitrary bytes including invalid utf-8.
        encoded = msgspec.msgpack.encode([b"key-1", b"key-2"])
        cuda_ops.record_completion_on_stream(stream.ptr, "finish_write", encoded)
        stream.synchronize()

        completions = cuda_ops.drain_recorded_completions()
        assert len(completions) == 1
        kind, payload = completions[0]
        assert kind == "finish_write"
        assert isinstance(payload, bytes)
        assert msgspec.msgpack.decode(payload, type=list[bytes]) == [
            b"key-1",
            b"key-2",
        ]

    def test_many_completions_in_order(self, stream):
        for i in range(50):
            cuda_ops.record_completion_on_stream(
                stream.ptr, "finish_write", msgspec.msgpack.encode(i)
            )
        stream.synchronize()

        completions = cuda_ops.drain_recorded_completions()
        assert len(completions) == 50
        for idx, (kind, payload) in enumerate(completions):
            assert kind == "finish_write"
            assert msgspec.msgpack.decode(payload, type=int) == idx


class TestDispatcher:
    """Integration tests for DeviceHostFuncDispatcher (drain + dispatch)."""

    def test_dispatch_to_registered_handler(self, dispatcher, stream):
        seen: list[list[bytes]] = []
        dispatcher.register("finish_write", seen.append, payload_type=list[bytes])

        submit_callback_to_stream(stream, "finish_write", [b"k0", b"k1", b"k2"])
        stream.synchronize()

        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline and not seen:
            time.sleep(0.01)
        assert seen == [[b"k0", b"k1", b"k2"]]

    def test_unknown_kind_drops_payload(self, dispatcher, stream):
        submit_callback_to_stream(stream, "finish_unknown", [b"x"])
        stream.synchronize()
        time.sleep(0.1)
        assert dispatcher.dispatched_count() == 0

    def test_handler_exception_does_not_kill_thread(self, dispatcher, stream):
        calls: list[list[bytes]] = []

        def handler(payload):
            calls.append(payload)
            if len(calls) == 1:
                raise RuntimeError("boom")

        dispatcher.register("finish_write", handler, payload_type=list[bytes])
        submit_callback_to_stream(stream, "finish_write", [b"a"])
        submit_callback_to_stream(stream, "finish_write", [b"b"])
        stream.synchronize()

        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline and len(calls) < 2:
            time.sleep(0.01)
        assert calls == [[b"a"], [b"b"]]
        assert dispatcher.handler_exception_counts().get("finish_write", 0) == 1

    def test_tuple_payload_for_multiple_arguments(self, dispatcher, stream):
        # Multi-arg handlers: wrap args in a tuple, register tuple decode type.
        seen: list[tuple[int, str]] = []
        dispatcher.register("finish_multi", seen.append, payload_type=tuple[int, str])

        submit_callback_to_stream(stream, "finish_multi", (42, "hello"))
        stream.synchronize()

        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline and not seen:
            time.sleep(0.01)
        assert seen == [(42, "hello")]


class TestDeadlockRegression:
    """Regression for the GIL deadlock: the legacy
    ``stream.launch_host_func(python_fn, ...)`` path stalls; the C++
    callback runs without the GIL and must finish within the timeout."""

    def test_many_concurrent_records_no_deadlock(self, dispatcher, stream):
        received: list[int] = []
        ready = threading.Event()

        def handler(payload):
            received.append(payload)
            if len(received) >= 200:
                ready.set()

        dispatcher.register("finish_write", handler, payload_type=int)

        for i in range(200):
            submit_callback_to_stream(stream, "finish_write", i)
        stream.synchronize()

        assert ready.wait(timeout=10.0), (
            f"deadlock or drop: only {len(received)} of 200 dispatched"
        )
        assert len(received) == 200


class TestTokenRecorder:
    """Real-CUDA tests for the zero-serde uint64 token + CV wakeup path."""

    def test_token_fifo_and_cv_wakeup(self, stream):
        cuda_ops.wait_recorded_completion_tokens(0)
        expected = list(range(101, 151))
        for tok in expected:
            cuda_ops.record_completion_token_on_stream(stream.ptr, tok)
        stream.synchronize()
        assert cuda_ops.wait_recorded_completion_tokens(0) == expected

        # Warm up stream callback path, then verify instant CV wakeup and wake().
        cuda_ops.record_completion_token_on_stream(stream.ptr, 1)
        stream.synchronize()
        assert cuda_ops.wait_recorded_completion_tokens(0) == [1]

        out: list[int] = []
        done = threading.Event()
        t = threading.Thread(
            target=lambda: (
                out.extend(cuda_ops.wait_recorded_completion_tokens(50_000)),
                done.set(),
            ),
            daemon=True,
        )
        t.start()
        time.sleep(0.005)
        t0 = time.perf_counter()
        cuda_ops.record_completion_token_on_stream(stream.ptr, 2)
        assert done.wait(timeout=1.0) and (time.perf_counter() - t0) < 0.05
        t.join(timeout=1.0)
        assert out == [2]

        out.clear()
        done.clear()
        t = threading.Thread(
            target=lambda: (
                out.extend(cuda_ops.wait_recorded_completion_tokens(2_000_000)),
                done.set(),
            ),
            daemon=True,
        )
        t.start()
        time.sleep(0.01)
        t0 = time.perf_counter()
        cuda_ops.wake_recorded_completions()
        assert done.wait(timeout=1.0) and (time.perf_counter() - t0) < 0.05
        t.join(timeout=1.0)
        assert out == []

    def test_zero_serde_end_to_end_on_stream(self, dispatcher, stream):
        key = ObjectKey(b"chunk-identity", "model", 0, 0)
        cached_hash = hash(key)
        payload = {key: 3}
        seen: list[dict[ObjectKey, int]] = []
        ready = threading.Event()

        def handler(item: dict[ObjectKey, int]) -> None:
            seen.append(item)
            ready.set()

        dispatcher.register("finish_write", handler, payload_type=dict[ObjectKey, int])
        submit_callback_to_stream(stream, "finish_write", payload)
        stream.synchronize()

        assert ready.wait(timeout=2.0)
        assert seen[0] is payload
        received_key = next(iter(seen[0]))
        assert received_key is key
        assert received_key.__dict__["_hash_value"] == cached_hash
