# SPDX-License-Identifier: Apache-2.0
# Standard
import gc
import multiprocessing as mp
import threading
import time
import weakref

# Third Party
import pytest

# First Party
from lmcache import torch_dev, torch_device_type
from lmcache.v1.transport import futures as futures_module
from lmcache.v1.transport.futures import CUDAMessagingFuture, MessagingFuture


def _event_ipc_supported_for_active_device() -> bool:
    """Return True when the active device runtime supports event IPC."""
    # First Party
    from lmcache.v1.platform.base.event_ipc import get_event_ipc_backend

    try:
        backend = get_event_ipc_backend(torch_device_type)
        backend.check_event_support(0)
        return True
    except Exception:
        return False


REQUIRES_EVENT_IPC = pytest.mark.skipif(
    not _event_ipc_supported_for_active_device(),
    reason=(
        "Event IPC is not supported for the active runtime device; "
        "skip IPC-dependent CUDAMessagingFuture tests."
    ),
)

# ==============================================================================
# Helper Functions for CUDAMessagingFuture Tests
# ==============================================================================


def _create_device_event_in_process(event_queue: mp.Queue, release) -> None:
    """Helper process: create and record an event through the process's
    resolved event backend, export its IPC handle, and stay alive until
    released -- exported handles are only importable while the exporting
    process (and its backing device resources) is alive.
    """
    # First Party
    from lmcache.v1.platform.base.event_ipc import get_event_ipc_backend

    torch_dev.init()
    backend = get_event_ipc_backend(0)
    event = backend.create_event(0)
    backend.record_event(event, None)
    event_queue.put(backend.export_event(event, 0))
    release.wait(timeout=120)


@pytest.fixture
def remote_event_bytes():
    """A recorded event handle exported by a live helper process.

    The producer stays alive for the duration of the test and is released
    on teardown.
    """
    ctx = mp.get_context("spawn")
    event_queue = ctx.Queue()
    release = ctx.Event()
    process = ctx.Process(
        target=_create_device_event_in_process, args=(event_queue, release)
    )
    process.start()
    try:
        yield event_queue.get(timeout=30)
    finally:
        release.set()
        process.join(timeout=10)
        if process.is_alive():
            process.kill()
            process.join()


def test_messaging_future_basic_usage():
    """Test basic usage of MessagingFuture: set result and retrieve it."""
    future = MessagingFuture[int]()

    # Initially, future should not be done
    assert not future.query(), "Future should not be done initially"

    # Set result
    future.set_result(42)

    # Future should now be done
    assert future.query(), "Future should be done after setting result"

    # Get result (should be immediate)
    result = future.result(timeout=1)
    assert result == 42, f"Expected result 42, got {result}"


def test_messaging_future_wait_on_stream_returns_result() -> None:
    """A plain future ignores the stream and waits for its host result."""
    future = MessagingFuture[int]()
    future.set_result(42)

    assert future.wait_on_stream(object(), timeout=1) == 42


def test_messaging_future_propagates_request_exception():
    """A transport failure is raised when the future result is consumed."""
    future = MessagingFuture[int]()
    error = RuntimeError("request failed")

    future.set_exception(error)

    assert future.query()
    with pytest.raises(RuntimeError, match="request failed"):
        future.result()


def test_messaging_future_with_thread():
    """Test MessagingFuture with result set from another thread."""
    future = MessagingFuture[str]()

    def set_future_result():
        time.sleep(0.5)
        future.set_result("Hello from thread")

    # Start thread that will set the result
    thread = threading.Thread(target=set_future_result)
    thread.start()

    # Initially should not be done
    assert not future.query(), "Future should not be done before thread sets result"

    # Wait for result
    result = future.result(timeout=2)
    assert result == "Hello from thread", f"Expected 'Hello from thread', got {result}"

    # Should be done now
    assert future.query(), "Future should be done after getting result"

    thread.join()


def test_messaging_future_wait_success():
    """Test wait method when result becomes available."""
    future = MessagingFuture[int]()

    def set_future_result():
        time.sleep(0.3)
        future.set_result(100)

    thread = threading.Thread(target=set_future_result)
    thread.start()

    # Wait should return True when result is set
    success = future.wait(timeout=1)
    assert success, "Wait should return True when result is available"
    assert future.query(), "Future should be done after wait returns True"

    thread.join()


def test_messaging_future_wait_timeout():
    """Test wait method when timeout is reached."""
    future = MessagingFuture[int]()

    # Wait with short timeout (result never set)
    start_time = time.time()
    success = future.wait(timeout=0.2)
    elapsed = time.time() - start_time

    assert not success, "Wait should return False on timeout"
    assert not future.query(), "Future should not be done after timeout"
    assert 0.15 < elapsed < 0.3, f"Wait should respect timeout, elapsed: {elapsed}"


def test_messaging_future_result_timeout():
    """Test result method raises TimeoutError when timeout is reached."""
    future = MessagingFuture[int]()

    # Try to get result with timeout (result never set)
    with pytest.raises(
        TimeoutError, match="Future result not available within timeout"
    ):
        future.result(timeout=0.2)

    assert not future.query(), "Future should not be done after timeout"


def test_messaging_future_wait_no_timeout():
    """Test wait method without timeout (waits indefinitely until result is set)."""
    future = MessagingFuture[float]()

    def set_future_result():
        time.sleep(0.3)
        future.set_result(3.14)

    thread = threading.Thread(target=set_future_result)
    thread.start()

    # Wait without timeout should wait until result is available
    success = future.wait()  # No timeout parameter
    assert success, "Wait should return True when result is set"
    assert future.result() == 3.14, "Result should be accessible after wait"

    thread.join()


def test_messaging_future_multiple_result_calls():
    """Test that result can be retrieved multiple times after being set."""
    future = MessagingFuture[str]()
    future.set_result("persistent value")

    # Get result multiple times
    result1 = future.result(timeout=0.1)
    result2 = future.result(timeout=0.1)
    result3 = future.result(timeout=0.1)

    assert result1 == result2 == result3 == "persistent value", (
        "Result should be retrievable multiple times"
    )


def test_messaging_future_complex_type():
    """Test MessagingFuture with complex types like lists and dicts."""
    future = MessagingFuture[dict]()

    complex_data = {"key1": [1, 2, 3], "key2": {"nested": "value"}, "key3": 42}

    def set_future_result():
        time.sleep(0.2)
        future.set_result(complex_data)

    thread = threading.Thread(target=set_future_result)
    thread.start()

    result = future.result(timeout=1)
    assert result == complex_data, "Complex types should be preserved"

    thread.join()


def test_messaging_future_retains_reference_for_its_lifetime() -> None:
    """A retained resource stays alive until its future is released."""

    class Resource:
        pass

    resource = Resource()
    resource_ref = weakref.ref(resource)
    future = MessagingFuture[bool]()

    future.retain_reference(resource)
    del resource
    gc.collect()
    assert resource_ref() is not None

    del future
    gc.collect()
    assert resource_ref() is None


@pytest.mark.parametrize("fail", [False, True])
def test_done_callback_runs_once_on_completion(fail: bool) -> None:
    """A pending callback runs once, with the future, when it completes."""
    future = MessagingFuture[int]()
    seen: list[MessagingFuture[int]] = []
    future.add_done_callback(seen.append)
    assert not seen

    if fail:
        future.set_exception(RuntimeError("boom"))
    else:
        future.set_result(1)
    assert seen == [future]
    assert future.query()


def test_done_callback_runs_inline_when_already_done() -> None:
    """A callback added after completion runs before add_done_callback returns."""
    future = MessagingFuture[int]()
    future.set_result(1)
    seen: list[int] = []
    future.add_done_callback(lambda f: seen.append(f.result(timeout=0)))
    assert seen == [1]


def test_done_callback_runs_on_completing_thread() -> None:
    """A pending callback runs in the thread that completes the future."""
    future = MessagingFuture[int]()
    threads: list[threading.Thread] = []
    future.add_done_callback(lambda _f: threads.append(threading.current_thread()))
    completer = threading.Thread(target=future.set_result, args=(1,))
    completer.start()
    completer.join(timeout=5)
    assert threads == [completer]


def test_raising_done_callback_is_logged_and_isolated(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A raising callback is logged and later callbacks and the result survive."""
    logged: list[str] = []
    # The module logger does not propagate (see ``lmcache.v1.common.logging``), so
    # record the call instead of relying on root-handler capture.
    monkeypatch.setattr(futures_module.logger, "exception", logged.append)

    def explode(_future: MessagingFuture[int]) -> None:
        raise ValueError("callback failed")

    future = MessagingFuture[int]()
    seen: list[int] = []
    future.add_done_callback(explode)
    future.add_done_callback(lambda f: seen.append(f.result(timeout=0)))
    future.set_result(7)
    future.add_done_callback(explode)

    assert seen == [7]
    assert future.result(timeout=0) == 7
    assert len(logged) == 2


def test_device_future_rejects_done_callbacks() -> None:
    """Device futures complete by polling, so they refuse done callbacks."""
    raw: MessagingFuture[tuple[bytes, int]] = MessagingFuture()
    device_future = raw.to_device_future(device="cpu")
    with pytest.raises(NotImplementedError):
        device_future.add_done_callback(lambda _f: None)


# ==============================================================================
# CUDAMessagingFuture Tests
# ==============================================================================


@pytest.mark.cuda
@pytest.mark.skipif(
    not torch_dev.is_available(),
    reason=f"requires available {torch_device_type} runtime",
)
@REQUIRES_EVENT_IPC
def test_cuda_messaging_future_basic_usage(remote_event_bytes):
    """Test basic usage of CUDAMessagingFuture: create, wait, and get result."""
    torch_dev.init()

    event_bytes = remote_event_bytes

    # Create the raw future that will return (event_bytes, result_value)
    raw_future = MessagingFuture[tuple[bytes, int]]()

    # Create CUDAMessagingFuture from raw future
    cuda_future = CUDAMessagingFuture.FromMessagingFuture(raw_future)

    # Initially, future should not be done
    assert not cuda_future.query(), "CUDAMessagingFuture should not be done initially"

    # Set result in raw future
    raw_future.set_result((event_bytes, 42))

    # Wait for CUDA future to complete
    success = cuda_future.wait()
    assert success, "Wait should return True when result is available"

    # Get result
    result = cuda_future.result()
    assert result == 42, f"Expected result 42, got {result}"

    # Query should return True after completion
    assert cuda_future.query(), "CUDAMessagingFuture should be done after wait"


@pytest.mark.cuda
@pytest.mark.skipif(
    not torch_dev.is_available(),
    reason=f"requires available {torch_device_type} runtime",
)
@REQUIRES_EVENT_IPC
def test_cuda_messaging_future_with_thread(remote_event_bytes):
    """Test CUDAMessagingFuture with result set from another thread."""
    torch_dev.init()

    event_bytes = remote_event_bytes

    raw_future = MessagingFuture[tuple[bytes, str]]()
    cuda_future = CUDAMessagingFuture.FromMessagingFuture(raw_future)

    def set_future_result():
        time.sleep(0.5)
        raw_future.set_result((event_bytes, "Hello CUDA"))

    # Start thread that will set the result
    thread = threading.Thread(target=set_future_result)
    thread.start()

    # Initially should not be done
    assert not cuda_future.query(), (
        "Future should not be done before thread sets result"
    )

    # Wait for result
    result = cuda_future.result()
    assert result == "Hello CUDA", f"Expected 'Hello CUDA', got {result}"

    # Should be done now
    assert cuda_future.query(), "Future should be done after getting result"

    thread.join()


@pytest.mark.cuda
@pytest.mark.skipif(
    not torch_dev.is_available(),
    reason=f"requires available {torch_device_type} runtime",
)
@REQUIRES_EVENT_IPC
def test_cuda_messaging_future_wait_no_timeout(remote_event_bytes):
    """Test wait method without timeout (waits indefinitely
    until result is set).
    """
    torch_dev.init()

    event_bytes = remote_event_bytes

    raw_future = MessagingFuture[tuple[bytes, float]]()
    cuda_future = CUDAMessagingFuture.FromMessagingFuture(raw_future)

    def set_future_result():
        time.sleep(0.3)
        raw_future.set_result((event_bytes, 3.14))

    thread = threading.Thread(target=set_future_result)
    thread.start()

    # Wait without timeout should wait until result is available
    success = cuda_future.wait()  # No timeout parameter
    assert success, "Wait should return True when result is set"
    assert cuda_future.result() == 3.14, "Result should be accessible after wait"

    thread.join()


@pytest.mark.cuda
@pytest.mark.skipif(
    not torch_dev.is_available(),
    reason=f"requires available {torch_device_type} runtime",
)
@REQUIRES_EVENT_IPC
def test_cuda_messaging_future_wait_with_timeout_success(remote_event_bytes):
    """Test that wait method works correctly with timeout when result is available."""
    torch_dev.init()

    event_bytes = remote_event_bytes

    raw_future = MessagingFuture[tuple[bytes, int]]()
    cuda_future = CUDAMessagingFuture.FromMessagingFuture(raw_future)

    def set_future_result():
        time.sleep(0.3)
        raw_future.set_result((event_bytes, 123))

    thread = threading.Thread(target=set_future_result)
    thread.start()

    # Wait with timeout should return True when result is available
    success = cuda_future.wait(timeout=2.0)
    assert success, "Wait with timeout should return True when result is available"
    assert cuda_future.result() == 123, "Result should be accessible after wait"

    thread.join()


@pytest.mark.cuda
@pytest.mark.skipif(
    not torch_dev.is_available(),
    reason=f"requires available {torch_device_type} runtime",
)
@REQUIRES_EVENT_IPC
def test_cuda_messaging_future_wait_timeout_reached():
    """Test that wait method returns False when timeout is reached."""
    torch_dev.init()

    raw_future = MessagingFuture[tuple[bytes, int]]()
    cuda_future = CUDAMessagingFuture.FromMessagingFuture(raw_future)

    # Wait with short timeout (result never set)
    start_time = time.time()
    success = cuda_future.wait(timeout=0.2)
    elapsed = time.time() - start_time

    assert not success, "Wait should return False on timeout"
    assert not cuda_future.query(), "Future should not be done after timeout"
    assert 0.15 < elapsed < 0.4, f"Wait should respect timeout, elapsed: {elapsed}"


@pytest.mark.cuda
@pytest.mark.skipif(
    not torch_dev.is_available(),
    reason=f"requires available {torch_device_type} runtime",
)
@REQUIRES_EVENT_IPC
def test_cuda_messaging_future_result_with_timeout_success(remote_event_bytes):
    """Test that result method works correctly with timeout when result is available."""
    torch_dev.init()

    event_bytes = remote_event_bytes

    raw_future = MessagingFuture[tuple[bytes, int]]()
    cuda_future = CUDAMessagingFuture.FromMessagingFuture(raw_future)

    def set_future_result():
        time.sleep(0.3)
        raw_future.set_result((event_bytes, 456))

    thread = threading.Thread(target=set_future_result)
    thread.start()

    # Get result with timeout should succeed when result is available
    result = cuda_future.result(timeout=2.0)
    assert result == 456, f"Expected result 456, got {result}"

    thread.join()


@pytest.mark.cuda
@pytest.mark.skipif(
    not torch_dev.is_available(),
    reason=f"requires available {torch_device_type} runtime",
)
@REQUIRES_EVENT_IPC
def test_cuda_messaging_future_result_timeout_reached():
    """Test that result method raises TimeoutError when timeout is reached."""
    torch_dev.init()

    raw_future = MessagingFuture[tuple[bytes, int]]()
    cuda_future = CUDAMessagingFuture.FromMessagingFuture(raw_future)

    # Try to get result with timeout (result never set)
    with pytest.raises(
        TimeoutError, match="DeviceMessagingFuture result not available within timeout"
    ):
        cuda_future.result(timeout=0.2)


@pytest.mark.cuda
@pytest.mark.skipif(
    not torch_dev.is_available(),
    reason=f"requires available {torch_device_type} runtime",
)
@REQUIRES_EVENT_IPC
def test_cuda_messaging_future_multiple_result_calls(remote_event_bytes):
    """Test that result can be retrieved multiple times after being set."""
    torch_dev.init()

    event_bytes = remote_event_bytes

    raw_future = MessagingFuture[tuple[bytes, str]]()
    cuda_future = CUDAMessagingFuture.FromMessagingFuture(raw_future)

    raw_future.set_result((event_bytes, "persistent cuda value"))

    # Get result multiple times
    result1 = cuda_future.result()
    result2 = cuda_future.result()
    result3 = cuda_future.result()

    assert result1 == result2 == result3 == "persistent cuda value", (
        "Result should be retrievable multiple times"
    )


@pytest.mark.cuda
@pytest.mark.skipif(
    not torch_dev.is_available(),
    reason=f"requires available {torch_device_type} runtime",
)
@REQUIRES_EVENT_IPC
def test_cuda_messaging_future_query_before_and_after(remote_event_bytes):
    """Test query method returns False before completion and True after."""
    torch_dev.init()

    event_bytes = remote_event_bytes

    raw_future = MessagingFuture[tuple[bytes, int]]()
    cuda_future = CUDAMessagingFuture.FromMessagingFuture(raw_future)

    # Query before setting result
    assert not cuda_future.query(), "Query should return False before result is set"

    # Set result
    raw_future.set_result((event_bytes, 100))

    # Wait for completion
    cuda_future.wait()

    # Query after setting result
    assert cuda_future.query(), (
        "Query should return True after result is set and waited"
    )


@pytest.mark.cuda
@pytest.mark.skipif(
    not torch_dev.is_available(),
    reason=f"requires available {torch_device_type} runtime",
)
@REQUIRES_EVENT_IPC
def test_cuda_messaging_future_complex_type(remote_event_bytes):
    """Test CUDAMessagingFuture with complex types like lists and dicts."""
    torch_dev.init()

    event_bytes = remote_event_bytes

    complex_data = {"key1": [1, 2, 3], "key2": {"nested": "value"}, "key3": 42}

    raw_future = MessagingFuture[tuple[bytes, dict]]()
    cuda_future = CUDAMessagingFuture.FromMessagingFuture(raw_future)

    def set_future_result():
        time.sleep(0.2)
        raw_future.set_result((event_bytes, complex_data))

    thread = threading.Thread(target=set_future_result)
    thread.start()

    result = cuda_future.result()
    assert result == complex_data, "Complex types should be preserved"

    thread.join()


@pytest.mark.cuda
@pytest.mark.skipif(
    not torch_dev.is_available(),
    reason=f"requires available {torch_device_type} runtime",
)
@REQUIRES_EVENT_IPC
def test_messaging_future_to_device_future(remote_event_bytes):
    """Test converting MessagingFuture to DeviceMessagingFuture
    using to_device_future method.
    """
    torch_dev.init()

    event_bytes = remote_event_bytes

    raw_future = MessagingFuture[tuple[bytes, int]]()

    # Convert to device future
    device_future = raw_future.to_device_future()

    # Verify it's a CUDAMessagingFuture instance
    assert isinstance(device_future, CUDAMessagingFuture), (
        "to_device_future should return DeviceMessagingFuture instance"
    )

    # Set result and verify it works
    raw_future.set_result((event_bytes, 999))

    result = device_future.result()
    assert result == 999, f"Expected result 999, got {result}"


@pytest.mark.cuda
@pytest.mark.skipif(
    not torch_dev.is_available(),
    reason=f"requires available {torch_device_type} runtime",
)
@REQUIRES_EVENT_IPC
def test_cuda_messaging_future_with_explicit_device(remote_event_bytes):
    """Test CUDAMessagingFuture with explicit device parameter."""
    torch_dev.init()

    event_bytes = remote_event_bytes

    device = torch_dev.current_device()
    raw_future = MessagingFuture[tuple[bytes, str]]()

    # Create CUDA future with explicit device
    cuda_future = CUDAMessagingFuture.FromMessagingFuture(raw_future, device=device)

    # Set result
    raw_future.set_result((event_bytes, "explicit device"))

    # Get result
    result = cuda_future.result()
    assert result == "explicit device", f"Expected 'explicit device', got {result}"


@pytest.mark.cuda
@pytest.mark.skipif(
    not torch_dev.is_available(),
    reason=f"requires available {torch_device_type} runtime",
)
@REQUIRES_EVENT_IPC
def test_device_future_empty_handle_is_terminal_without_event_import():
    """An event-free response completes on a real device event backend."""
    torch_dev.init()

    raw_future = MessagingFuture[tuple[bytes, bool]]()
    device_future = raw_future.to_device_future()
    raw_future.set_result((b"", False))

    assert device_future.query() is True
    assert device_future.wait(timeout=1.0) is True
    assert device_future.result(timeout=1.0) is False


# ==============================================================================
# Device-neutral future wiring (no CUDA required)
# ==============================================================================


def test_cuda_future_is_alias_of_device_future():
    # First Party
    from lmcache.v1.transport.futures import (
        CUDAMessagingFuture,
        DeviceMessagingFuture,
    )

    assert CUDAMessagingFuture is DeviceMessagingFuture


def test_to_cuda_future_returns_device_future_instance():
    # First Party
    from lmcache.v1.transport.futures import DeviceMessagingFuture

    raw = MessagingFuture()
    with pytest.warns(DeprecationWarning, match="to_device_future"):
        fut = raw.to_cuda_future(device="cpu")
    assert isinstance(fut, DeviceMessagingFuture)


def test_device_future_stub_end_to_end():
    # First Party
    from lmcache.v1.transport.futures import DeviceMessagingFuture

    raw = MessagingFuture[tuple[bytes, int]]()
    fut = DeviceMessagingFuture.FromMessagingFuture(raw, device="cpu")
    assert not fut.query()
    raw.set_result((b"stub_ipc_handle", 7))
    assert fut.wait() is True
    assert fut.result() == 7
    assert fut.query() is True


def test_device_future_delegates_to_backend(monkeypatch):
    # First Party
    from lmcache.v1.transport.futures import DeviceMessagingFuture

    calls = []

    class _FakeBackend:
        device_type = "fake"

        def check_event_support(self, device):
            calls.append(("check", device))

        def import_event(self, handle, device):
            calls.append(("import", handle, device))
            return "EVT"

        def synchronize_event(self, event, device):
            calls.append(("sync", event, device))

        def query_event(self, event):
            calls.append(("query", event))
            return True

    monkeypatch.setattr(
        "lmcache.v1.transport.futures.get_event_ipc_backend",
        lambda device=None: _FakeBackend(),
    )

    raw = MessagingFuture[tuple[bytes, int]]()
    fut = DeviceMessagingFuture.FromMessagingFuture(raw, device="dev")
    raw.set_result((b"h", 99))
    assert fut.wait() is True
    assert fut.result() == 99
    assert ("check", "dev") in calls
    assert ("import", b"h", "dev") in calls
    assert any(c[0] == "sync" for c in calls)


def test_device_future_wait_on_stream_does_not_synchronize(monkeypatch):
    """Stream ordering imports the event without blocking the host."""
    # First Party
    from lmcache.v1.transport.futures import DeviceMessagingFuture

    calls = []

    class _FakeBackend:
        device_type = "fake"

        def check_event_support(self, device):
            calls.append(("check", device))

        def import_event(self, handle, device):
            calls.append(("import", handle, device))
            return "EVT"

        def wait_event(self, event, stream):
            calls.append(("wait", event, stream))

        def synchronize_event(self, event, device):
            calls.append(("sync", event, device))

        def query_event(self, event):
            return False

    monkeypatch.setattr(
        "lmcache.v1.transport.futures.get_event_ipc_backend",
        lambda device=None: _FakeBackend(),
    )

    raw = MessagingFuture[tuple[bytes, bool]]()
    fut = DeviceMessagingFuture.FromMessagingFuture(raw, device="dev")
    raw.set_result((b"completion-event", True))

    assert fut.wait_on_stream("forward", timeout=0) is True
    assert ("import", b"completion-event", "dev") in calls
    assert ("wait", "EVT", "forward") in calls
    assert not any(call[0] == "sync" for call in calls)
    assert fut.query() is False


def test_device_future_empty_handle_is_terminal(monkeypatch):
    """An empty handle completes without importing a device event."""
    # First Party
    from lmcache.v1.transport.futures import DeviceMessagingFuture

    calls = []

    class _FakeBackend:
        device_type = "fake"

        def check_event_support(self, device):
            calls.append(("check", device))

        def import_event(self, handle, device):
            calls.append(("import", handle, device))
            raise AssertionError("an empty event handle must not be imported")

        def synchronize_event(self, event, device):
            calls.append(("sync", event, device))

        def query_event(self, event):
            calls.append(("query", event))
            return True

    monkeypatch.setattr(
        "lmcache.v1.transport.futures.get_event_ipc_backend",
        lambda device=None: _FakeBackend(),
    )

    raw = MessagingFuture[tuple[bytes, bool]]()
    fut = DeviceMessagingFuture.FromMessagingFuture(raw, device="dev")
    raw.set_result((b"", False))

    assert fut.query() is True
    assert fut.wait() is True
    assert fut.result() is False
    assert calls == [("check", "dev")]


def test_device_future_false_with_event_still_waits(monkeypatch):
    """A False result with a nonempty handle still waits for device work."""
    # First Party
    from lmcache.v1.transport.futures import DeviceMessagingFuture

    calls = []

    class _FakeBackend:
        device_type = "fake"

        def check_event_support(self, device):
            calls.append(("check", device))

        def import_event(self, handle, device):
            calls.append(("import", handle, device))
            return "EVT"

        def synchronize_event(self, event, device):
            calls.append(("sync", event, device))

        def query_event(self, event):
            calls.append(("query", event))
            return True

    monkeypatch.setattr(
        "lmcache.v1.transport.futures.get_event_ipc_backend",
        lambda device=None: _FakeBackend(),
    )

    raw = MessagingFuture[tuple[bytes, bool]]()
    fut = DeviceMessagingFuture.FromMessagingFuture(raw, device="dev")
    raw.set_result((b"completion-event", False))

    assert fut.result() is False
    assert ("import", b"completion-event", "dev") in calls
    assert ("sync", "EVT", "dev") in calls


def test_device_future_checks_backend_support_during_initialization(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Unsupported event IPC fails before the future enters the wait path."""
    # First Party
    from lmcache.v1.transport.futures import DeviceMessagingFuture

    class _UnsupportedBackend:
        device_type = "fake"

        def check_event_support(self, device: object) -> None:
            raise RuntimeError("event IPC unavailable")

    monkeypatch.setattr(
        "lmcache.v1.transport.futures.get_event_ipc_backend",
        lambda device=None: _UnsupportedBackend(),
    )

    with pytest.raises(RuntimeError, match="event IPC unavailable"):
        DeviceMessagingFuture.FromMessagingFuture(
            MessagingFuture[tuple[bytes, int]](), device="dev"
        )


def test_device_future_reuses_prevalidated_backend(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Hot-path future construction reuses the caller's registered backend."""
    # First Party
    from lmcache.v1.transport.futures import DeviceMessagingFuture

    class _CachedBackend:
        device_type = "fake"

        def check_event_support(self, device: object) -> None:
            raise AssertionError("cached backend must not be checked per request")

        def import_event(self, handle: bytes, device: object) -> object:
            return (handle, device)

        def synchronize_event(self, event: object, device: object) -> None:
            return None

        def query_event(self, event: object) -> bool:
            return True

    monkeypatch.setattr(
        "lmcache.v1.transport.futures.get_event_ipc_backend",
        lambda device=None: (_ for _ in ()).throw(
            AssertionError("cached backend must not be resolved per request")
        ),
    )

    raw = MessagingFuture[tuple[bytes, int]]()
    future = DeviceMessagingFuture.FromMessagingFuture(
        raw,
        device="dev",
        event_backend=_CachedBackend(),  # type: ignore[arg-type]
    )
    raw.set_result((b"event", 7))

    assert future.result() == 7


@pytest.mark.parametrize(
    "payload",
    [None, 0, False, "", [], ()],
    ids=["none", "zero", "false", "empty_str", "empty_list", "empty_tuple"],
)
@pytest.mark.parametrize("handle", [b"", b"ipc-handle"], ids=["no_event", "with_event"])
def test_device_future_returns_falsy_results(payload: object, handle: bytes) -> None:
    """Falsy payloads including None must not fail completion assertions."""
    # First Party
    from lmcache.v1.transport.futures import DeviceMessagingFuture

    class _FakeBackend:
        device_type = "fake"

        def import_event(self, raw_handle: bytes, device: object) -> object:
            return ("EVT", raw_handle, device)

        def wait_event(self, event: object, stream: object) -> None:
            return None

        def synchronize_event(self, event: object, device: object) -> None:
            return None

        def query_event(self, event: object) -> bool:
            return True

    raw = MessagingFuture[tuple[bytes, object]]()
    fut = DeviceMessagingFuture.FromMessagingFuture(
        raw,
        device="dev",
        event_backend=_FakeBackend(),  # type: ignore[arg-type]
    )
    raw.set_result((handle, payload))

    assert fut.query() is True
    assert fut.wait(timeout=1.0) is True
    assert fut.result(timeout=1.0) == payload
    assert fut.wait_on_stream("stream-0", timeout=1.0) == payload


def test_device_future_concurrent_completion_imports_event_once() -> None:
    """Concurrent wait/query/wait_on_stream/result must import the IPC event
    exactly once so device event handles are never leaked."""
    # First Party
    from lmcache.v1.transport.futures import DeviceMessagingFuture

    import_count = 0
    import_lock = threading.Lock()
    barrier = threading.Barrier(8)

    class _SlowImportBackend:
        device_type = "fake"

        def import_event(self, handle: bytes, device: object) -> object:
            nonlocal import_count
            time.sleep(0.05)
            with import_lock:
                import_count += 1
                return ("EVT", import_count, handle, device)

        def wait_event(self, event: object, stream: object) -> None:
            return None

        def synchronize_event(self, event: object, device: object) -> None:
            return None

        def query_event(self, event: object) -> bool:
            return True

    raw = MessagingFuture[tuple[bytes, int]]()
    fut = DeviceMessagingFuture.FromMessagingFuture(
        raw,
        device="dev",
        event_backend=_SlowImportBackend(),  # type: ignore[arg-type]
    )
    raw.set_result((b"ipc-handle", 42))

    errors: list[BaseException] = []
    results: list[object] = []

    def _call(mode: int) -> None:
        try:
            barrier.wait(timeout=5.0)
            if mode % 4 == 0:
                assert fut.wait(timeout=5.0) is True
            elif mode % 4 == 1:
                assert fut.query() is True
            elif mode % 4 == 2:
                results.append(fut.wait_on_stream("s0", timeout=5.0))
            else:
                results.append(fut.result(timeout=5.0))
        except BaseException as exc:
            errors.append(exc)

    threads = [threading.Thread(target=_call, args=(i,)) for i in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=10.0)

    assert not errors, f"Concurrent DeviceMessagingFuture calls failed: {errors}"
    assert results == [42] * 4
    assert import_count == 1
