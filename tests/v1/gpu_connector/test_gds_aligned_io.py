# SPDX-License-Identifier: Apache-2.0
"""Aligned GDS I/O on streams of their own: the slot streams the NVMe DMA
context overlaps transfers on. No GPU storage library is needed: the backend
and the streams are fakes, and a fake slab file holds the bytes."""

# Standard
from collections.abc import Iterator
from types import SimpleNamespace

# Third Party
import pytest
import torch

# First Party
from lmcache.v1.distributed.config import GdsL1Config
from lmcache.v1.gpu_connector import gds_context
from lmcache.v1.gpu_connector.gds_backends.base import GDSBackend
from lmcache.v1.gpu_connector.gds_context import (
    GDSContext,
    GdsIOError,
    SlabDirection,
)
from tests.v1.gpu_connector.gds_fakes import FakeBackend, Streams, use_fake_streams

PAGE = 4096


@pytest.fixture
def streams(monkeypatch: pytest.MonkeyPatch) -> Streams:
    fake = Streams()
    use_fake_streams(monkeypatch, fake)
    return fake


def _context(backend: GDSBackend, io_concurrency: int = 4, direct_io=True):
    context = GDSContext(backend)
    context.initialize(
        GdsL1Config(
            "fake://slab",
            1 << 26,
            use_direct_io=direct_io,
            io_concurrency=io_concurrency,
        )
    )
    return context


@pytest.fixture
def backend() -> FakeBackend:
    return FakeBackend()


@pytest.fixture
def context(backend: FakeBackend, streams: Streams) -> Iterator[GDSContext]:
    context = _context(backend)
    yield context
    context.close()


def _aligned_buffer(nbytes: int) -> torch.Tensor:
    storage = torch.zeros(nbytes + PAGE, dtype=torch.uint8)
    first = -storage.data_ptr() % PAGE
    return storage[first : first + nbytes]


def _object(offset: int, size: int, physical: int = 0):
    return SimpleNamespace(
        slab_offset=offset,
        get_size=lambda: size,
        get_physical_size=lambda: physical or -(-size // PAGE) * PAGE,
    )


def _on_stream(streams: Streams, handle: int) -> SimpleNamespace:
    streams.current = SimpleNamespace(handle=handle)
    return streams.current


@pytest.mark.parametrize(
    "aligned, direct_io, expected",
    [(True, True, 4), (False, True, 0), (True, False, 0)],
)
def test_io_concurrency_needs_aligned_streams_and_direct_io(
    streams, aligned, direct_io, expected
):
    context = _context(FakeBackend(aligned), direct_io=direct_io)
    assert context.io_concurrency == expected
    context.close()


def test_io_concurrency_is_off_by_default(streams, backend):
    context = GDSContext(backend)
    context.initialize(GdsL1Config("fake://slab", 1 << 26))
    assert context.io_concurrency == 0
    context.close()


@pytest.mark.parametrize("value", [-1, 5, True, 1.0])
def test_io_concurrency_is_zero_to_four(value):
    with pytest.raises(ValueError, match="io_concurrency"):
        GdsL1Config("fake://slab", 1 << 26, io_concurrency=value)


def test_an_aligned_stream_belongs_to_the_one_that_registered_it(
    context, backend, streams
):
    """Two owners of one handle would check each other's transfers."""
    stream = SimpleNamespace(handle=21)
    context.register_aligned_stream("cpu", stream)
    context.register_aligned_stream("cpu", stream)
    assert backend.calls == [("aligned_stream", 21)]
    with pytest.raises(ValueError, match="another owner"):
        context.register_aligned_stream("cpu", SimpleNamespace(handle=21))
    context.deregister_aligned_stream("cpu", stream)
    assert backend.calls[-1] == ("deregister_stream", 21)
    assert streams.synced == [21]


def test_a_stream_is_either_aligned_or_ordinary(context, streams):
    """A stream cuFile knows with one set of flags cannot get the other."""
    _on_stream(streams, 5)
    context.register_gpu_buffer(_aligned_buffer(PAGE))
    with pytest.raises(ValueError, match="aligned"):
        context.register_aligned_stream("cpu", SimpleNamespace(handle=5))
    context.register_aligned_stream("cpu", SimpleNamespace(handle=6))
    _on_stream(streams, 6)
    with pytest.raises(ValueError, match="aligned"):
        context.register_gpu_buffer(_aligned_buffer(PAGE))


def test_an_aligned_transfer_moves_whole_pages_and_round_trips(
    context, backend, streams
):
    buffer = _aligned_buffer(4 * PAGE)
    context.register_gpu_buffer(buffer)
    stream = SimpleNamespace(handle=9)
    context.register_aligned_stream("cpu", stream)
    _on_stream(streams, 9)
    size = PAGE + 100
    region = buffer[PAGE : 3 * PAGE]
    region[:size] = 7
    region[size:] = 1
    context.transfer_aligned_async(_object(8 * PAGE, size), region, SlabDirection.WRITE)
    # The padding is written as zeros, never as stale staging bytes.
    assert region[size:].eq(0).all()
    assert backend.slab.submitted[-1][2:4] == (2 * PAGE, 8 * PAGE)
    region.zero_()
    context.transfer_aligned_async(_object(8 * PAGE, size), region, SlabDirection.READ)
    context.synchronize_and_check("cpu", stream)
    assert region[:size].eq(7).all()


def test_an_aligned_transfer_splits_at_registered_regions(context, backend, streams):
    buffer = _aligned_buffer(32 << 20)
    context.register_gpu_buffer(buffer)
    context.register_aligned_stream("cpu", SimpleNamespace(handle=9))
    _on_stream(streams, 9)
    size = 4 << 20
    region = buffer[(14 << 20) : (18 << 20)]
    context.transfer_aligned_async(_object(0, size), region, SlabDirection.READ)
    sizes = [(entry[2], entry[4]) for entry in backend.slab.submitted]
    assert sizes == [(2 << 20, 14 << 20), (2 << 20, 0)]


@pytest.mark.parametrize(
    "case",
    ["unaligned buffer", "unaligned slab offset", "small reservation", "wrong size"],
)
def test_an_aligned_transfer_rejects_what_it_cannot_move_whole(context, streams, case):
    buffer = _aligned_buffer(4 * PAGE)
    context.register_gpu_buffer(buffer)
    context.register_aligned_stream("cpu", SimpleNamespace(handle=9))
    _on_stream(streams, 9)
    region, obj = buffer[: 2 * PAGE], _object(0, PAGE + 1)
    if case == "unaligned buffer":
        region = buffer[512 : 512 + 2 * PAGE]
    elif case == "unaligned slab offset":
        obj = _object(512, PAGE + 1)
    elif case == "small reservation":
        obj = _object(0, PAGE + 1, physical=PAGE + 1)
    else:
        region = buffer[: 3 * PAGE]
    slab_side = case in ("unaligned slab offset", "small reservation")
    assert context.supports_aligned_transfer(obj) is not slab_side
    with pytest.raises(ValueError):
        context.transfer_aligned_async(obj, region, SlabDirection.READ)


def test_an_aligned_transfer_needs_an_aligned_stream(context, streams):
    buffer = _aligned_buffer(2 * PAGE)
    context.register_gpu_buffer(buffer)
    with pytest.raises(ValueError, match="aligned stream"):
        context.transfer_aligned_async(
            _object(0, PAGE), buffer[:PAGE], SlabDirection.READ
        )


def test_a_short_transfer_is_reported_after_the_stream_drains(
    context, backend, streams
):
    buffer = _aligned_buffer(2 * PAGE)
    context.register_gpu_buffer(buffer)
    stream = SimpleNamespace(handle=9)
    context.register_aligned_stream("cpu", stream)
    _on_stream(streams, 9)
    backend.slab.short_by = 512
    context.transfer_aligned_async(_object(0, PAGE), buffer[:PAGE], SlabDirection.READ)
    with pytest.raises(GdsIOError, match="3584 of 4096"):
        context.synchronize_and_check("cpu", stream)
    # Checked once: the next drain of the stream finds nothing left.
    context.synchronize_and_check("cpu", stream)


def test_an_unconfirmed_drain_keeps_the_transfers_to_check_later(
    context, backend, streams
):
    """Nothing is dropped while the DMA may still run."""
    buffer = _aligned_buffer(2 * PAGE)
    context.register_gpu_buffer(buffer)
    stream = SimpleNamespace(handle=9)
    context.register_aligned_stream("cpu", stream)
    _on_stream(streams, 9)
    backend.slab.short_by = 1
    context.transfer_aligned_async(_object(0, PAGE), buffer[:PAGE], SlabDirection.READ)
    streams.failing.add(9)
    with pytest.raises(RuntimeError, match="synchronize failed"):
        context.synchronize_and_check("cpu", stream)
    streams.failing.clear()
    with pytest.raises(GdsIOError):
        context.synchronize_and_check("cpu", stream)


def test_a_failed_drain_keeps_the_aligned_stream_registered(context, backend, streams):
    stream = SimpleNamespace(handle=9)
    context.register_aligned_stream("cpu", stream)
    streams.failing.add(9)
    with pytest.raises(RuntimeError, match="synchronize failed"):
        context.deregister_aligned_stream("cpu", stream)
    assert ("deregister_stream", 9) not in backend.calls
    streams.failing.clear()
    context.deregister_aligned_stream("cpu", stream)
    assert backend.calls[-1] == ("deregister_stream", 9)


def test_close_releases_aligned_streams(backend, streams):
    context = _context(backend)
    context.register_aligned_stream("cpu", SimpleNamespace(handle=9))
    context.close()
    assert ("deregister_stream", 9) in backend.calls


def test_live_contexts_are_the_initialized_ones(monkeypatch, backend, streams):
    monkeypatch.setattr(gds_context, "create_backend", lambda name: backend)
    assert gds_context.live_gds_contexts() == []
    owner = 4242
    gds_context.initialize_l1_gds_context(
        owner, GdsL1Config("fake://slab", 1 << 26, io_concurrency=2)
    )
    try:
        (live,) = gds_context.live_gds_contexts()
        assert live is gds_context.get_l1_gds_context(owner)
        assert live.io_concurrency == 2
    finally:
        gds_context.close_l1_gds_context(owner)
    assert gds_context.live_gds_contexts() == []
