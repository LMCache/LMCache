# SPDX-License-Identifier: Apache-2.0
"""Hardware-gated cross-process ordering test for the XPU host event wait.

The producer process queues about two seconds of device work, then a write,
then records an interprocess event, and ships the handle while the write is
still in flight. The consumer waits for the imported event with
``XpuHostWaitEventIPCBackend`` and then reads the buffer.

``wait_event`` queues nothing on the consumer's stream, so the read is ordered
behind the write only if the host poll follows the producer's real progress. A
runtime whose ``query`` reported an imported event complete too early would
let the consumer read unwritten memory without any error.
"""

# Third Party
import pytest
import torch
import torch.multiprocessing as mp

# First Party
from lmcache.v1.platform.base.event_ipc import get_event_ipc_backend
from lmcache.v1.platform.devices.xpu import XpuDeviceSpec
from lmcache.v1.platform.devices.xpu.event_ipc import XpuHostWaitEventIPCBackend

MAGIC = 7.0
NUMEL = 1 << 22
# XPU has no ``_sleep`` kernel, so the delay is a chain of matrix products:
# ~2 s on an Arc Pro B60, against a sub-millisecond handle round trip.
MATMUL_DIM = 4096
MATMUL_COUNT = 800
HANDLE_TIMEOUT_S = 180.0

pytestmark = pytest.mark.skipif(
    not XpuDeviceSpec().is_available(),
    reason="requires an XPU device",
)


def _producer(buf: torch.Tensor, handle_q: "mp.Queue") -> None:
    """Queue a slow write, record an event behind it, ship only the handle.

    Args:
        buf: Device buffer shared with the parent process, filled with
            ``MAGIC`` once the queued delay has elapsed.
        handle_q: Queue used to send the exported event handle to the parent.
    """
    device = buf.device
    torch.xpu.set_device(device)
    backend = get_event_ipc_backend(device)
    stream = torch.xpu.Stream(device=device)
    a = torch.randn(MATMUL_DIM, MATMUL_DIM, device=device, dtype=torch.bfloat16)
    out = torch.empty_like(a)

    # The first fill and product in a new process load their kernels; do them
    # before the delay so that the export below is not held up behind it.
    buf.fill_(0.0)
    torch.matmul(a, a, out=out)
    torch.xpu.synchronize()

    event = backend.create_event(device)
    with torch.xpu.stream(stream):
        for _ in range(MATMUL_COUNT):
            torch.matmul(a, a, out=out)
        buf.fill_(MAGIC)
        backend.record_event(event, stream)
    # No synchronize: the real producer also ships the handle while its work
    # is still in flight.
    handle_q.put(bytes(backend.export_event(event, device)))
    stream.synchronize()


def test_host_wait_orders_the_consumer_behind_the_producer() -> None:
    """``wait_event`` returns once the producer's write is visible."""
    device = torch.device("xpu:0")
    backend = XpuHostWaitEventIPCBackend(event_module=torch.xpu, device_type="xpu")

    buf = torch.zeros(NUMEL, device=device)

    ctx = mp.get_context("spawn")
    handle_q: "mp.Queue" = ctx.Queue()
    producer = ctx.Process(target=_producer, args=(buf, handle_q))
    producer.start()
    try:
        handle = handle_q.get(timeout=HANDLE_TIMEOUT_S)
        imported = backend.import_event(handle, device)

        consumer_stream = torch.xpu.Stream(device=device)
        backend.wait_event(imported, consumer_stream)
        completed = backend.query_event(imported)
        with torch.xpu.stream(consumer_stream):
            observed = buf.clone()
        consumer_stream.synchronize()

        # A stream wait would return with the event still pending.
        assert completed
        unwritten = int((observed != MAGIC).sum().item())
        assert unwritten == 0, (
            f"consumer read {unwritten}/{NUMEL} elements before the producer "
            "finished writing them"
        )
    finally:
        producer.join(timeout=60)
        if producer.is_alive():
            producer.terminate()
            producer.join(timeout=10)
