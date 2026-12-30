# SPDX-License-Identifier: Apache-2.0
"""A failed stream wait must never publish a writable-cache completion."""

# Standard
from collections.abc import Iterator
from types import SimpleNamespace
from unittest.mock import Mock

# Third Party
import pytest
import torch

# First Party
from lmcache.v1.platform.torch_ops import completion_recorder


@pytest.fixture(autouse=True)
def empty_completion_queue(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    completion_recorder.drain_recorded_completions()
    monkeypatch.setattr(
        completion_recorder, "get_torch_device", lambda: (torch.cuda, "cuda")
    )
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: True)
    yield
    completion_recorder.drain_recorded_completions()


@pytest.mark.parametrize("symbol", ["cudaStreamSynchronize", "hipStreamSynchronize"])
def test_stream_failure_does_not_publish_finish_write(
    monkeypatch: pytest.MonkeyPatch, symbol: str
) -> None:
    wait = Mock(return_value=719)
    device_wait = Mock()
    monkeypatch.setattr(
        completion_recorder, "_get_copy_lib", lambda: SimpleNamespace(**{symbol: wait})
    )
    monkeypatch.setattr(torch.cuda, "synchronize", device_wait)

    with pytest.raises(RuntimeError, match="719"):
        completion_recorder.record_completion_on_stream(7, "finish_write", b"kv")

    assert completion_recorder.drain_recorded_completions() == []
    device_wait.assert_not_called()


@pytest.mark.parametrize("symbol", ["cudaStreamSynchronize", "hipStreamSynchronize"])
def test_successful_stream_wait_publishes_completion(
    monkeypatch: pytest.MonkeyPatch, symbol: str
) -> None:
    monkeypatch.setattr(
        completion_recorder,
        "_get_copy_lib",
        lambda: SimpleNamespace(**{symbol: Mock(return_value=0)}),
    )
    device_wait = Mock()
    monkeypatch.setattr(torch.cuda, "synchronize", device_wait)
    completion_recorder.record_completion_on_stream(7, "finish_write", b"kv")
    assert completion_recorder.drain_recorded_completions() == [("finish_write", b"kv")]
    device_wait.assert_not_called()


@pytest.mark.parametrize(
    "stream,runtime", [(0, SimpleNamespace()), (7, None), (7, SimpleNamespace())]
)
def test_unavailable_stream_wait_keeps_device_fallback(
    monkeypatch: pytest.MonkeyPatch, stream: int, runtime: object
) -> None:
    monkeypatch.setattr(completion_recorder, "_get_copy_lib", lambda: runtime)
    device_wait = Mock()
    monkeypatch.setattr(torch.cuda, "synchronize", device_wait)
    completion_recorder.record_completion_on_stream(stream, "finish_write", b"kv")
    assert completion_recorder.drain_recorded_completions() == [("finish_write", b"kv")]
    device_wait.assert_called_once_with()


def test_failed_device_fallback_does_not_publish_completion(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        torch.cuda, "synchronize", Mock(side_effect=RuntimeError("device wait failed"))
    )
    with pytest.raises(RuntimeError, match="device wait failed"):
        completion_recorder.record_completion_on_stream(0, "finish_write", b"kv")
    assert completion_recorder.drain_recorded_completions() == []


def test_the_resolved_device_is_synchronized(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The fallback waits on whatever device the platform resolved, not CUDA."""
    device = SimpleNamespace(
        is_available=lambda: True,
        is_initialized=lambda: True,
        synchronize=Mock(),
    )
    monkeypatch.setattr(
        completion_recorder, "get_torch_device", lambda: (device, "xpu")
    )

    completion_recorder.record_completion_on_stream(0, "finish_write", b"kv")

    device.synchronize.assert_called_once_with()


def test_cpu_completion_does_not_wait_on_cuda(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    device_wait = Mock()
    monkeypatch.setattr(torch.cuda, "synchronize", device_wait)
    completion_recorder.record_completion_on_stream(0, "finish_write", b"cpu")
    assert completion_recorder.drain_recorded_completions() == [
        ("finish_write", b"cpu")
    ]
    device_wait.assert_not_called()
