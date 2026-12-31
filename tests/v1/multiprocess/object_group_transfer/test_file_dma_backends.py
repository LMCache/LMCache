# SPDX-License-Identifier: Apache-2.0
"""File DMA backend selection and stream-ordered reads on CPU staging."""

# Standard
from contextlib import closing, nullcontext
from queue import SimpleQueue
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import MagicMock, Mock, patch
from weakref import WeakSet
import argparse
import gc
import threading

# Third Party
import pytest
import torch

# First Party
from lmcache import torch_dev
from lmcache.v1.common.custom_types import EngineType
from lmcache.v1.distributed.api import MemoryResidency, MemorySegment, MemoryTags
from lmcache.v1.gpu_connector.gds_backends import nds, phx
from lmcache.v1.gpu_connector.gds_backends._file import FileGDSBackend
from lmcache.v1.gpu_connector.gds_backends.base import GDSBackend, GDSHandle, Submission
from lmcache.v1.multiprocess import config
from lmcache.v1.multiprocess.engine_module import ModuleBuildContext
from lmcache.v1.multiprocess.modules import lmcache_driven_transfer as transfer
from lmcache.v1.multiprocess.object_group_transfer import file_dma, nic_dma
from lmcache.v1.multiprocess.object_group_transfer.dma_context import (
    DMAContext,
    DMAFlushResult,
    retrieve_dma_contexts,
)
from lmcache.v1.multiprocess.object_group_transfer.engines import (
    TransferEngine,
    build_dma_contexts,
    get_dma_context,
)
from lmcache.v1.platform import stream as platform_stream
from lmcache.v1.platform.base.cache_context import BaseCacheContext
from tests.v1.multiprocess.object_group_transfer import nic_dma_test_utils as fake

PAGE = file_dma.PAGE_BYTES
_FILE_TAGS = {fake.SHADOW_L1: MemoryTags(MemorySegment.STORAGE, MemoryResidency.SHADOW)}


def test_server_selects_phx_at_kv_registration(monkeypatch: pytest.MonkeyPatch) -> None:
    """The backend named on the command line is checked at KV registration."""
    parser = config.add_mp_server_args(argparse.ArgumentParser())
    args = parser.parse_args(["--file-dma-backend", "phx"])
    server = config.parse_args_to_mp_server_config(args)
    ctx = MagicMock(default_chunk_size=256)
    ctx.storage_manager.describe_l1_memory.return_value = {
        owner: SimpleNamespace(memory_tags=tags) for owner, tags in _FILE_TAGS.items()
    }
    monkeypatch.setattr(transfer, "fd_channel_path", lambda port: "")
    monkeypatch.setattr(transfer, "DeviceHostFuncDispatcher", MagicMock())
    cache = fake.FakeCacheContext()
    monkeypatch.setattr(transfer, "create_cache_context", Mock(return_value=cache))
    create = Mock(side_effect=ValueError("phx unavailable"))
    monkeypatch.setattr(file_dma, "create_backend", create)
    module = transfer.LMCacheDrivenTransferModule.create(
        ModuleBuildContext(ctx, server, config.CoordinatorConfig())
    )
    assert isinstance(module, transfer.LMCacheDrivenTransferModule)
    with closing(module), pytest.raises(ValueError, match="phx unavailable"):
        module.register_kv_cache(7, [], "model", 1, EngineType.VLLM, {}, [], None)
    create.assert_called_once_with("phx")


def test_only_storage_shadows_need_files(monkeypatch: pytest.MonkeyPatch) -> None:
    backend = Mock(spec=GDSBackend)
    backend.name = "non_file"
    create = Mock(return_value=backend)
    monkeypatch.setattr(file_dma, "create_backend", create)
    cache = cast(BaseCacheContext, fake.FakeCacheContext())
    build_dma_contexts(cache, {}, file_dma_backend=backend.name)
    cache.close()
    create.assert_not_called()
    with pytest.raises(ValueError, match="regular file"):
        build_dma_contexts(cache, _FILE_TAGS, file_dma_backend=backend.name)


@pytest.fixture
def backend(monkeypatch: pytest.MonkeyPatch) -> Mock:
    """Use CPU staging and mock only the GDS file and device operations."""
    backend = Mock(spec=FileGDSBackend)
    backend.buffer_alignment = PAGE
    backend.name = "fake"
    handle = MagicMock(spec=GDSHandle)
    handle.__enter__.return_value = handle
    backend.open_handle.return_value = handle
    monkeypatch.setattr(file_dma, "create_backend", lambda name: backend)
    # No real descriptor is needed. The mock handle owns this synthetic fd.
    monkeypatch.setattr(file_dma, "os", MagicMock())
    monkeypatch.setattr(
        fake.FakeCacheContext, "create_dma_stream", object, raising=False
    )
    monkeypatch.setattr(nic_dma, "NIC_STAGING_BYTES", 4 * fake.CHUNK_BYTES)
    event = SimpleNamespace(is_complete=lambda: True)
    monkeypatch.setattr(nic_dma, "record_completion_event", lambda *args: event)
    monkeypatch.setattr(torch_dev, "device", lambda device: nullcontext())
    monkeypatch.setattr(torch_dev, "stream", lambda stream: nullcontext())
    monkeypatch.setattr(torch_dev, "set_device", lambda device: None)
    monkeypatch.setattr(platform_stream, "stream_handle", lambda _, s: id(s))
    return backend


def _file_dma(cache: fake.FakeCacheContext) -> DMAContext:
    context = cast(BaseCacheContext, cache)
    build_dma_contexts(context, _FILE_TAGS, file_dma_backend="fake")
    return get_dma_context(context, TransferEngine.FILE_DMA)


@pytest.mark.parametrize(
    ("backend_type", "alignment", "residue"),
    [
        (phx.Backend, 64 * 1024, PAGE),
        (phx.Backend, 64 * 1024, 8 * PAGE),
        (nds.Backend, 2 * 1024 * 1024, PAGE),
    ],
)
def test_backend_buffer_alignment(
    backend: Mock,
    monkeypatch: pytest.MonkeyPatch,
    backend_type: type[FileGDSBackend],
    alignment: int,
    residue: int,
) -> None:
    """Align each registration to the device page while keeping slots at 4 KiB."""
    backend.buffer_alignment = backend_type.buffer_alignment
    empty = torch.empty

    def split_storage(size: int, **kwargs: Any) -> torch.Tensor:
        raw = empty(size + alignment, **kwargs)
        start = (residue - raw.data_ptr()) % alignment
        return raw[start : start + size]

    monkeypatch.setattr(file_dma, "_REGISTRATION_BYTES", alignment)
    with closing(
        fake.FakeCacheContext(max_batch_size=alignment // (2 * PAGE) + 1)
    ) as cache:
        monkeypatch.setattr(torch, "empty", split_storage)
        _file_dma(cache)
        parts = [call.args[0] for call in backend.register_buffer.call_args_list]
        assert len(parts) == 2
        assert all(
            p.data_ptr() % alignment == 0 and p.nbytes == alignment for p in parts
        )
        second = cache.allocated[0].get_temp_object_group_buffer(1, 0)
        assert second.data_ptr() == parts[0].data_ptr() + PAGE


@pytest.mark.parametrize(
    "outcome", ["ok", "short", "error", "submit_error", "split", "second_error"]
)
def test_read_completion_controls_scatter(
    backend: Mock, monkeypatch: pytest.MonkeyPatch, outcome: str
) -> None:
    """Drain submitted reads before closing, including after a partial submission."""
    split = outcome in ("split", "second_error")
    if split:
        monkeypatch.setattr(file_dma, "_REGISTRATION_BYTES", PAGE)
    payload = b"a" * PAGE + b"tail" if split else bytes(range(fake.CHUNK_BYTES))
    log: list[Any] = []
    obj = fake.FakeTransport(log).borrowed(source="file:///kv", size=len(payload))
    handle = backend.open_handle.return_value
    entered, release = threading.Event(), threading.Event()
    results: list[DMAFlushResult] = []
    pending: list[Submission] = []
    current = threading.local()
    submitted_on: list[int] = []

    def submit(base: int, size: int, pos: int, offset: int, raw: int) -> Submission:
        part = backend.register_buffer.call_args_list[len(pending)].args[0]
        assert base == part.data_ptr()
        assert (size, pos, offset) == (PAGE, len(pending) * PAGE, 0)
        assert raw != id(cache.stream)
        submitted_on.append(id(getattr(current, "stream", None)))
        if outcome == "submit_error" or (pos and outcome == "second_error"):
            raise OSError("submit failed")
        pending.append(Submission(size, pos, offset))
        return pending[-1]

    def complete(device: object, stream: object) -> None:
        assert not entered.is_set()
        for call in handle.read_async.call_args_list:
            assert call.args[-1] == id(stream)
        entered.set()
        assert release.wait(5)
        for sub in pending:
            pos = sub.file_offset.value
            data = bytearray(payload[pos : pos + PAGE])
            buf[pos : pos + len(data)] = torch.frombuffer(data, dtype=torch.uint8)
            n = len(data)
            sub.result.value = {"short": n - 1, "error": -5}.get(outcome, n)

    handle.read_async.side_effect = submit
    monkeypatch.setattr(
        torch_dev, "stream", lambda s: patch.object(current, "stream", s, create=True)
    )
    monkeypatch.setattr(platform_stream, "synchronize_stream", complete)
    cache = fake.FakeCacheContext()
    dma = _file_dma(cache)
    buf = cache.allocated[0].buffer
    try:
        with retrieve_dma_contexts():
            step = (
                fake.spanning_step(obj, log) if split else fake.chunk_step([obj], log)
            )
            dma.run_step(step)
            dma.flush(results.append)
        if outcome != "submit_error":
            assert entered.wait(5)
            assert not results and not fake.kernels(log)
            assert handle.read_async.call_count == (2 if split else 1)
            handle.__exit__.assert_not_called()
            release.set()
        fake.wait_until(lambda: bool(results))
    finally:
        release.set()
        cache.close()
    assert handle.read_async.call_count == (2 if split else 1)
    assert submitted_on == [call.args[-1] for call in handle.read_async.call_args_list]
    handle.__exit__.assert_called_once()
    assert backend.deregister_buffer.call_count == backend.register_buffer.call_count
    success = outcome in ("ok", "split")
    assert results == [DMAFlushResult.OK if success else DMAFlushResult.FAILED]
    assert [row[2] for row in fake.kernels(log)] == ([[payload]] if success else [])


@pytest.mark.parametrize("reject", [False, True])
def test_registration_releases_resources(
    backend: Mock, monkeypatch: pytest.MonkeyPatch, reject: bool
) -> None:
    """Release registered buffers and streams on both close and rollback."""
    streams: WeakSet[threading.Event] = WeakSet()

    def new_stream() -> threading.Event:
        stream = threading.Event()
        streams.add(stream)
        return stream

    with closing(fake.FakeCacheContext()) as cache:
        monkeypatch.setattr(cache, "create_dma_stream", new_stream)
        if reject:
            monkeypatch.setattr(file_dma, "_REGISTRATION_BYTES", PAGE)
            error = RuntimeError("buffer rejected")
            backend.register_buffer.side_effect = [None, error]
            with pytest.raises(RuntimeError, match="buffer rejected"):
                _file_dma(cache)
        else:
            dma = _file_dma(cache)
            assert streams
            dma.close()
            assert not streams
    backend.deregister_buffer.assert_called_once()
    registered = backend.register_stream.call_count
    assert registered == backend.deregister_stream.call_count > 0
    backend.close_driver.assert_called_once()


@pytest.mark.parametrize("failure", [RuntimeError, ValueError])
def test_unconfirmed_dma_keeps_its_resources(
    backend: Mock, monkeypatch: pytest.MonkeyPatch, failure: type[Exception]
) -> None:
    """A failed fence must prevent reuse and keep the DMA destination alive."""
    monkeypatch.setattr(file_dma, "_abandoned_reads", SimpleQueue())
    fail = Mock(side_effect=failure("device lost"))
    monkeypatch.setattr(platform_stream, "synchronize_stream", fail)
    handle = backend.open_handle.return_value
    handle.read_async.return_value = Submission(PAGE, 0, 0)
    log: list[Any] = []
    obj = fake.FakeTransport(log).borrowed(source="file:///kv")
    with closing(fake.FakeCacheContext()) as cache:
        dma = _file_dma(cache)
        for _ in range(2):
            with retrieve_dma_contexts(), pytest.raises(RuntimeError):
                dma.run_step(fake.chunk_step([obj], log))
                dma.settle()
    assert not fake.kernels(log)
    handle.read_async.assert_called_once()
    handle.__exit__.assert_not_called()
    backend.deregister_buffer.assert_not_called()
    backend.deregister_stream.assert_not_called()
    backend.close_driver.assert_not_called()


def test_retired_wave_keeps_unconfirmed_file_read(
    backend: Mock, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A failed kernel event must not drop another wave's unfenced DMA arguments."""
    monkeypatch.setattr(file_dma, "_abandoned_reads", SimpleQueue())
    monkeypatch.setattr(nic_dma, "_UNRELEASED_STAGING", [])
    # Captured tracebacks would keep the reader alive independently of close.
    monkeypatch.setattr(nic_dma.logger, "exception", lambda *args: None)
    monkeypatch.setattr(file_dma.logger, "exception", lambda *args: None)
    pending: WeakSet[Submission] = WeakSet()
    log: list[Any] = []

    def submit(base: int, size: int, pos: int, offset: int, raw: int) -> Submission:
        sub = Submission(size, pos, offset)
        sub.result.value = size
        if fake.kernels(log):
            pending.add(sub)
        return sub

    def synchronize(device: object, stream: object) -> None:
        if fake.kernels(log):
            raise RuntimeError("I/O stream lost")

    def no_event(device: object, stream: object) -> None:
        raise RuntimeError("cannot record kernel completion")

    backend.open_handle.return_value.read_async.side_effect = submit
    monkeypatch.setattr(platform_stream, "synchronize_stream", synchronize)
    monkeypatch.setattr(nic_dma, "record_completion_event", no_event)
    obj = fake.FakeTransport(log).borrowed(source="file:///kv")
    with closing(fake.FakeCacheContext()) as cache:
        dma = _file_dma(cache)
        for _ in range(2):
            with (
                retrieve_dma_contexts(),
                pytest.raises(RuntimeError, match="Cannot read"),
            ):
                dma.run_step(fake.chunk_step([obj], log))
                dma.settle()
        assert len(fake.kernels(log)) == 1
        assert pending
    del dma, cache
    gc.collect()
    assert pending
    backend.deregister_buffer.assert_not_called()
    backend.deregister_stream.assert_not_called()
    backend.close_driver.assert_not_called()
