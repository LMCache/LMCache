# SPDX-License-Identifier: Apache-2.0
"""Building one DMAContext per engine with an enabled L1: what each owns and
registers. GDS is faked."""

# Standard
from collections.abc import Iterator
from contextlib import nullcontext
from typing import cast

# Third Party
import pytest
import torch

# First Party
from lmcache.v1.multiprocess.object_group_transfer import (
    get_unfull_chunk_staging_buffer,
    nvme_dma,
)
from lmcache.v1.multiprocess.object_group_transfer.engines import (
    TransferEngine,
    build_dma_contexts,
    get_dma_context,
)
from lmcache.v1.multiprocess.object_group_transfer.gpu_dma import GpuDmaContext
from lmcache.v1.platform.base.ipc_wrapper import KVCache
from lmcache.v1.platform.devices.cpu.cache_context import CPUCacheContext
from lmcache.v1.platform.devices.cpu.shm import migrate_to_shm_and_wrap
from lmcache.v1.platform.posix_shm import shm_unlink

GPU = TransferEngine.GPU_DMA
NVME = TransferEngine.NVME_DMA


@pytest.fixture
def allocated(monkeypatch: pytest.MonkeyPatch) -> list[tuple]:
    """What the cache context allocated, as (spec, staging, buffers)."""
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
    """No GDS L1: no NVMe context; the others share the cache context's slots."""
    monkeypatch.setattr(nvme_dma, "gds_l1_enabled", lambda: False)
    build_dma_contexts(cache_context)
    with pytest.raises(LookupError):
        get_dma_context(cache_context, NVME)
    get_dma_context(cache_context, GPU)
    assert allocated
    for spec, staging, buffers in allocated:
        assert spec.slots == 0
        assert staging is cache_context and buffers == ()


def test_the_nvme_dma_owns_registered_slots(cache_context, allocated, gds):
    build_dma_contexts(cache_context)
    ((_, staging, (buffer,)),) = [entry for entry in allocated if entry[0].slots]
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
    ((_, staging, (buffer,)),) = [entry for entry in allocated if entry[0].slots]
    own = get_unfull_chunk_staging_buffer(cache_context, 0, staging)
    shared = get_unfull_chunk_staging_buffer(cache_context, 0)
    assert own is not None and shared is not None
    assert own.numel() == shared.numel()
    start = buffer.data_ptr()
    assert start <= own.data_ptr() < start + buffer.numel()
