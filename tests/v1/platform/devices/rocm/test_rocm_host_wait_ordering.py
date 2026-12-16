# SPDX-License-Identifier: Apache-2.0
"""Hardware-gated cross-process ordering test for the ROCm host event wait.

The producer process queues about two seconds of device work, then a write,
then records an interprocess event, and ships the handle while the write is
still in flight. The consumer waits for the imported event with
``RocmHostWaitEventIPCBackend`` and then reads the buffer.

``wait_event`` queues nothing on the consumer's stream, so the read is ordered
behind the write only if the host poll follows the producer's real progress. A
runtime whose ``query`` reported an imported event complete too early would
let the consumer read unwritten memory without any error.
"""

# Standard
import time

# Third Party
import pytest
import torch
import torch.multiprocessing as mp

# First Party
from lmcache.v1.platform.base.event_ipc import get_event_ipc_backend
from lmcache.v1.platform.devices.rocm import RocmDeviceSpec
from lmcache.v1.platform.devices.rocm.event_ipc import RocmHostWaitEventIPCBackend

MAGIC = 7.0
NUMEL = 1 << 22
# Device busy-wait ahead of the producer's write: long against a
# sub-millisecond handle round trip, short against the host wait's fallback.
DELAY_S = 2.0
# Clock ticks of the probe that measures how fast ``torch.cuda._sleep`` runs.
PROBE_CYCLES = 10_000_000
HANDLE_TIMEOUT_S = 180.0

pytestmark = pytest.mark.skipif(
    not RocmDeviceSpec().is_available(),
    reason="requires a ROCm device",
)


def _sleep_cycles(seconds: float) -> int:
    """Return the ``torch.cuda._sleep`` cycle count that lasts ``seconds``.

    ``_sleep`` spins until a device clock has advanced by that many ticks, and
    the clock's rate depends on the GPU: on gfx1201 it is 100 MHz, where a
    count sized for two seconds elsewhere lasted 40. So the rate is measured,
    as torch's own tests do.

    Args:
        seconds: Wanted duration of the busy-wait.

    Returns:
        The cycle count to pass to ``torch.cuda._sleep``.
    """
    # The first launch loads the kernel; time the second.
    torch.cuda._sleep(PROBE_CYCLES)
    torch.cuda.synchronize()
    start = time.perf_counter()
    torch.cuda._sleep(PROBE_CYCLES)
    torch.cuda.synchronize()
    return int(PROBE_CYCLES * seconds / (time.perf_counter() - start))


def _producer(buf: torch.Tensor, handle_q: "mp.Queue") -> None:
    """Queue a slow write, record an event behind it, ship only the handle.

    Args:
        buf: Device buffer shared with the parent process, filled with
            ``MAGIC`` once the queued delay has elapsed.
        handle_q: Queue used to send the exported event handle to the parent.
    """
    device = buf.device
    torch.cuda.set_device(device)
    backend = get_event_ipc_backend(device)
    stream = torch.cuda.Stream(device=device)

    # The first fill in a new process loads its kernel; do it before the delay
    # so that the export below is not held up behind the delay.
    buf.fill_(0.0)
    torch.cuda.synchronize()
    delay_cycles = _sleep_cycles(DELAY_S)

    event = backend.create_event(device)
    with torch.cuda.stream(stream):
        torch.cuda._sleep(delay_cycles)
        buf.fill_(MAGIC)
        backend.record_event(event, stream)
    # No synchronize: the real producer also ships the handle while its work
    # is still in flight.
    handle_q.put(bytes(backend.export_event(event, device)))
    stream.synchronize()


def test_host_wait_orders_the_consumer_behind_the_producer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``wait_event`` returns once the producer's write is visible."""
    # A synchronous launch mode would drain the producer's delay before it
    # exports the handle and leave nothing to wait for.
    monkeypatch.delenv("CUDA_LAUNCH_BLOCKING", raising=False)

    device = torch.device("cuda:0")
    backend = RocmHostWaitEventIPCBackend(event_module=torch.cuda, device_type="cuda")

    buf = torch.zeros(NUMEL, device=device)
    buf.share_memory_()

    ctx = mp.get_context("spawn")
    handle_q: "mp.Queue" = ctx.Queue()
    producer = ctx.Process(target=_producer, args=(buf, handle_q))
    producer.start()
    try:
        handle = handle_q.get(timeout=HANDLE_TIMEOUT_S)
        imported = backend.import_event(handle, device)

        consumer_stream = torch.cuda.Stream(device=device)
        backend.wait_event(imported, consumer_stream)
        completed = backend.query_event(imported)
        with torch.cuda.stream(consumer_stream):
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
