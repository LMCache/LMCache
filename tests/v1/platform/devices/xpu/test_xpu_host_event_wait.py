# SPDX-License-Identifier: Apache-2.0
"""The device host event wait on real XPU events.

``tests/v1/platform/base/test_host_event_wait.py`` covers the wrapper with
a fake backend. These tests run it over the XPU event IPC backend, where a
host wait must not return while the event's queue is still running.
"""

# Standard
from collections.abc import Iterator

# Third Party
import pytest
import torch

# First Party
from lmcache.v1.platform.base.event_ipc import (
    DefaultEventIPCBackend,
    get_event_ipc_backend,
)
from lmcache.v1.platform.base.host_event_wait import (
    HostWaitEventIPCBackend,
    host_event_wait_operation,
    set_host_event_wait_mode,
)
from lmcache.v1.platform.ipc_policy import set_isolated_ipc
import lmcache.v1.platform.base.host_event_wait as host_event_wait

if not (hasattr(torch, "xpu") and torch.xpu.is_available()):
    pytest.skip("requires an XPU device", allow_module_level=True)

# Enough 4096^2 bf16 matmuls that the producer queue is still busy when
# the consumer waits for its event.
_BUSY_MATMULS = 40


@pytest.fixture(autouse=True)
def _restore_mode(restore_isolated_ipc) -> Iterator[None]:
    previous = host_event_wait._mode
    set_isolated_ipc(False)
    yield
    set_host_event_wait_mode(previous)
    host_event_wait._wrappers.clear()
    host_event_wait._warned_isolated_ipc = False


def _busy_event(backend, producer: torch.xpu.Stream, out: torch.Tensor):
    """Record an event after busy work that ends by filling ``out``."""
    a = torch.randn(4096, 4096, device="xpu", dtype=torch.bfloat16)
    producer.wait_stream(torch.xpu.current_stream())
    with torch.xpu.stream(producer):
        for _ in range(_BUSY_MATMULS):
            a = a @ a
        out.fill_(1.0)
    event = backend.create_event("xpu")
    backend.record_event(event, producer)
    # If the device outruns the workload, both wait paths pass vacuously.
    assert not backend.query_event(event), "workload finished too early"
    return event


def _read_after_wait(backend, operation: str) -> tuple[bool, torch.Tensor]:
    """Wait for a busy producer's event from a consumer stream.

    Returns whether the event had completed when ``wait_event`` returned,
    and what the consumer read from the producer's output.
    """
    producer, consumer = torch.xpu.Stream(), torch.xpu.Stream()
    out = torch.zeros(1024, device="xpu")
    event = _busy_event(backend, producer, out)
    with host_event_wait_operation(operation):
        backend.wait_event(event, consumer)
    done_on_return = backend.query_event(event)
    with torch.xpu.stream(consumer):
        seen = out.clone()
    consumer.synchronize()
    producer.synchronize()
    return done_on_return, seen.cpu()


def test_xpu_backend_is_wrapped_when_the_mode_is_on() -> None:
    plain = get_event_ipc_backend("xpu")
    assert isinstance(plain, DefaultEventIPCBackend)

    set_host_event_wait_mode("store")
    wrapped = get_event_ipc_backend("xpu")

    assert isinstance(wrapped, HostWaitEventIPCBackend)
    assert wrapped._inner is plain


def test_host_wait_returns_only_after_the_xpu_event_completed() -> None:
    set_host_event_wait_mode("store")
    backend = get_event_ipc_backend("xpu")

    done_on_return, seen = _read_after_wait(backend, "store")

    assert done_on_return
    assert torch.all(seen == 1.0)


def test_other_operations_keep_the_xpu_stream_wait() -> None:
    set_host_event_wait_mode("store")
    backend = get_event_ipc_backend("xpu")

    done_on_return, seen = _read_after_wait(backend, "retrieve")

    # A stream wait returns while the producer still runs, and the
    # consumer's read is still ordered after the event.
    assert not done_on_return
    assert torch.all(seen == 1.0)
