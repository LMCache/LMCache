# SPDX-License-Identifier: Apache-2.0
"""Building one DMAContext per engine with an enabled L1: what each owns and
registers, and how its own stream is ordered. GDS and events are faked."""

# Standard
from collections.abc import Iterator
from contextlib import contextmanager, nullcontext
from typing import cast

# Third Party
import pytest
import torch

# First Party
from lmcache.v1.multiprocess.object_group_transfer import dma_context as dma_module
from lmcache.v1.multiprocess.object_group_transfer import (
    get_unfull_chunk_staging_buffer,
    nvme_dma,
)
from lmcache.v1.multiprocess.object_group_transfer.engines import (
    TransferEngine,
    build_dma_contexts,
    get_dma_context,
)
from lmcache.v1.multiprocess.object_group_transfer.gpu_dma import (
    GpuDmaContext,
    GpuDmaEngine,
)
from lmcache.v1.multiprocess.object_group_transfer.transfer_step import TransferStep
from lmcache.v1.platform.base.ipc_wrapper import KVCache
from lmcache.v1.platform.devices.cpu.cache_context import CPUCacheContext
from lmcache.v1.platform.devices.cpu.shm import migrate_to_shm_and_wrap
from lmcache.v1.platform.posix_shm import shm_unlink
import lmcache.lmcache_native as lmcache_native

GPU = TransferEngine.GPU_DMA
NVME = TransferEngine.NVME_DMA


@pytest.fixture
def allocated(monkeypatch: pytest.MonkeyPatch) -> list[tuple]:
    """What the cache context allocated, as (spec, streams, staging, buffers)."""
    log: list[tuple] = []
    allocate = CPUCacheContext.allocate_dma_resources

    def record(self: CPUCacheContext, spec: object) -> tuple:
        resources = allocate(self, spec)  # type: ignore[arg-type]
        log.append((spec, *resources))
        return resources

    monkeypatch.setattr(CPUCacheContext, "allocate_dma_resources", record)
    return log


@pytest.fixture
def cache_context(
    monkeypatch: pytest.MonkeyPatch, allocated: list[tuple]
) -> Iterator[CPUCacheContext]:
    """A CPU cache context, closed before the test's patches are undone."""
    tensors = [torch.zeros((2, 4, 16, 2, 8), dtype=torch.float16) for _ in range(2)]
    wrappers = [migrate_to_shm_and_wrap(tensor) for tensor in tensors]
    context = CPUCacheContext(cast(KVCache, wrappers), lmcache_tokens_per_chunk=16)
    try:
        yield context
    finally:
        context.close()
        for wrapper in wrappers:
            shm_unlink(wrapper.shm_name)


@pytest.fixture
def gds(monkeypatch: pytest.MonkeyPatch) -> list[tuple[str, int]]:
    """An enabled GDS L1 on a registering device; returns the registration log."""
    log: list[tuple[str, int]] = []
    monkeypatch.setattr(CPUCacheContext, "registers_dma_slots", True)
    monkeypatch.setattr(nvme_dma, "gds_l1_enabled", lambda: True)
    monkeypatch.setattr(nvme_dma.torch_dev, "stream", lambda stream: nullcontext())
    monkeypatch.setattr(
        nvme_dma,
        "register_gds_gpu_buffer",
        lambda buffer: log.append(("register", buffer.data_ptr())),
    )
    monkeypatch.setattr(
        nvme_dma,
        "deregister_gds_gpu_buffer",
        lambda buffer: log.append(("deregister", buffer.data_ptr())),
    )
    return log


def test_an_engine_without_an_enabled_l1_gets_no_context_and_no_memory(
    cache_context, allocated, monkeypatch
):
    """No GDS L1: no NVMe context; the others share the cache context's."""
    monkeypatch.setattr(nvme_dma, "gds_l1_enabled", lambda: False)
    build_dma_contexts(cache_context)
    with pytest.raises(LookupError):
        get_dma_context(cache_context, NVME)
    get_dma_context(cache_context, GPU)
    assert allocated
    for spec, streams, staging, buffers in allocated:
        assert (spec.streams, spec.slots) == (0, 0)
        assert streams == (cache_context.stream,)
        assert staging is cache_context and buffers == ()


def test_the_nvme_dma_owns_a_stream_and_registered_slots(cache_context, allocated, gds):
    build_dma_contexts(cache_context)
    ((_, (stream,), staging, (buffer,)),) = [
        entry for entry in allocated if entry[0].slots
    ]
    assert stream is not cache_context.stream
    assert staging is not cache_context
    slots = cache_context.max_batch_size
    staging.get_temp_object_group_buffer(slots - 1, 0)
    with pytest.raises(ValueError):
        staging.get_temp_object_group_buffer(slots, 0)
    assert gds == [("register", buffer.data_ptr())]

    cache_context.close()
    assert gds[1:] == [("deregister", buffer.data_ptr())]


def test_a_failed_registration_leaves_no_context_attached(
    cache_context, gds, monkeypatch
):
    def fail(buffer: torch.Tensor) -> None:
        raise RuntimeError("cuFile says no")

    closed: list[object] = []
    monkeypatch.setattr(nvme_dma, "register_gds_gpu_buffer", fail)
    monkeypatch.setattr(GpuDmaContext, "close", lambda self: closed.append(self))
    with pytest.raises(RuntimeError):
        build_dma_contexts(cache_context)
    with pytest.raises(LookupError):
        get_dma_context(cache_context, GPU)
    # The context built before the failure is closed, not dropped.
    assert len(closed) == 1


def test_building_twice_keeps_the_first_contexts(cache_context, gds):
    build_dma_contexts(cache_context)
    first = get_dma_context(cache_context, NVME)
    with pytest.raises(RuntimeError):
        build_dma_contexts(cache_context)
    assert get_dma_context(cache_context, NVME) is first
    # The second NVMe context registered its slots, then released them.
    assert [action for action, _ in gds] == ["register", "register", "deregister"]


def test_an_unfull_chunk_is_staged_in_the_engines_own_slots(
    cache_context, allocated, gds
):
    build_dma_contexts(cache_context)
    ((_, _, staging, (buffer,)),) = [entry for entry in allocated if entry[0].slots]
    own = get_unfull_chunk_staging_buffer(cache_context, 0, staging)
    shared = get_unfull_chunk_staging_buffer(cache_context, 0)
    assert own is not None and shared is not None
    assert own.numel() == shared.numel()
    start = buffer.data_ptr()
    assert start <= own.data_ptr() < start + buffer.numel()


@pytest.fixture
def stream_log(monkeypatch: pytest.MonkeyPatch) -> list[tuple]:
    """Log of event records and waits, and of the stream work is issued on."""
    log: list[tuple] = []

    class _Event:
        def wait_on(self, stream: object) -> None:
            log.append(("wait", stream))

    def record(device: object, stream: object) -> _Event:
        log.append(("record", stream))
        return _Event()

    @contextmanager
    def on_stream(stream: object) -> Iterator[None]:
        log.append(("enter", stream))
        try:
            yield
        finally:
            log.append(("exit", stream))

    monkeypatch.setattr(dma_module.platform_stream, "record_completion_event", record)
    monkeypatch.setattr(dma_module.torch_dev, "stream", on_stream)
    return log


def _step(log: list[tuple], direction: object) -> TransferStep:
    return TransferStep(
        ["object"],  # type: ignore[list-item]
        [],
        lambda staging: ["region"],  # type: ignore[list-item]
        lambda staging, block_ids: log.append(("launch",)),
        direction,  # type: ignore[arg-type]
    )


def test_work_on_an_engines_own_stream_is_ordered_by_events(
    cache_context, allocated, gds, stream_log, monkeypatch
):
    """Each stream waits for the other: before and after the step."""
    build_dma_contexts(cache_context)
    stream_log.clear()
    monkeypatch.setattr(
        nvme_dma.NvmeDmaEngine,
        "stage",
        lambda self, objs, buffers, direction: stream_log.append(("stage",)),
    )
    primary = cache_context.stream
    ((own,),) = [entry[1] for entry in allocated if entry[0].slots]
    get_dma_context(cache_context, NVME).run_step(
        _step(stream_log, lmcache_native.TransferDirection.H2D)
    )
    assert stream_log == [
        ("record", primary),
        ("wait", own),
        ("enter", own),
        ("stage",),
        ("launch",),
        ("exit", own),
        ("record", own),
        ("wait", primary),
    ]


def test_a_failed_step_still_makes_the_cache_contexts_stream_wait(
    cache_context, allocated, gds, stream_log, monkeypatch
):
    """Kernels are queued, then staging out fails: the wait still happens."""
    build_dma_contexts(cache_context)
    stream_log.clear()

    def fail(self, objs, buffers, direction) -> None:
        raise RuntimeError("slab write failed")

    monkeypatch.setattr(nvme_dma.NvmeDmaEngine, "stage", fail)
    primary = cache_context.stream
    ((own,),) = [entry[1] for entry in allocated if entry[0].slots]
    with pytest.raises(RuntimeError):
        get_dma_context(cache_context, NVME).run_step(
            _step(stream_log, lmcache_native.TransferDirection.D2H)
        )
    assert stream_log[-4:] == [
        ("launch",),
        ("exit", own),
        ("record", own),
        ("wait", primary),
    ]


def test_work_on_the_cache_contexts_stream_needs_no_event(
    cache_context, gds, stream_log, monkeypatch
):
    build_dma_contexts(cache_context)
    stream_log.clear()
    monkeypatch.setattr(
        GpuDmaEngine,
        "stage",
        lambda self, objs, buffers, direction: stream_log.append(("stage",)),
    )
    get_dma_context(cache_context, GPU).run_step(
        _step(stream_log, lmcache_native.TransferDirection.H2D)
    )
    assert stream_log == [("stage",), ("launch",)]
