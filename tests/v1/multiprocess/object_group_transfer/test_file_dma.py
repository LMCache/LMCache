# SPDX-License-Identifier: Apache-2.0
"""FILE_DMA backend selection, staging, read completion and resource lifetimes."""

# Standard
from collections.abc import Iterator
from contextlib import closing, nullcontext
from pathlib import Path
from queue import SimpleQueue
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import MagicMock, Mock, patch
from weakref import WeakSet
import argparse
import ctypes
import gc
import os
import sys
import tempfile
import threading

# Third Party
import pytest
import torch

# First Party
from lmcache import torch_dev, torch_device_type
from lmcache.v1.common.custom_types import EngineType
from lmcache.v1.distributed.api import MemoryResidency, MemorySegment, MemoryTags
from lmcache.v1.gpu_connector.gds_backends import cufile, nds, phx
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
from tests.v1.multiprocess.object_group_transfer.nic_dma_test_utils import (
    CHUNK_BYTES,
    SHADOW_L1,
    FakeCacheContext,
    FakeTransport,
    chunk_step,
    kernels,
    spanning_step,
    wait_until,
)

PAGE = file_dma.PAGE_BYTES
MIB = 1 << 20
_FILE_TAGS = {SHADOW_L1: MemoryTags(MemorySegment.STORAGE, MemoryResidency.SHADOW)}


def _file_dma(cache: FakeCacheContext, backend: str = "fake") -> DMAContext:
    context = cast(BaseCacheContext, cache)
    build_dma_contexts(context, _FILE_TAGS, file_dma_backend=backend)
    return get_dma_context(context, TransferEngine.FILE_DMA)


@pytest.fixture
def cpu_staging(monkeypatch: pytest.MonkeyPatch) -> None:
    """Run DMA waves with small CPU buffers and immediately completed events."""
    monkeypatch.setattr(nic_dma, "NIC_STAGING_BYTES", 4 * CHUNK_BYTES)
    event = SimpleNamespace(is_complete=lambda: True)
    monkeypatch.setattr(nic_dma, "record_completion_event", lambda *args: event)
    monkeypatch.setattr(torch_dev, "device", lambda device: nullcontext())
    monkeypatch.setattr(torch_dev, "stream", lambda stream: nullcontext())


@pytest.fixture(params=["fake", "gpu"])
def cufile_buffer(
    request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> Iterator[torch.Tensor]:
    """48 MiB that read_file can fill: host memory behind a fake cuFile, or
    registered GPU memory. Files go to the current directory."""
    fake = request.param == "fake"
    folder = tmp_path if fake else os.environ.get("LMCACHE_GDS_TEST_DIR")
    if folder is None or (not fake and torch_device_type != "cuda"):
        pytest.skip("needs a GPU and LMCACHE_GDS_TEST_DIR")
    device = "cpu" if fake else torch_dev.current_device()
    raw = torch.zeros(48 * MIB + PAGE, dtype=torch.uint8, device=device)
    buffer = raw[-raw.data_ptr() % PAGE :][: 48 * MIB]
    parts = buffer.split(16 * MIB)
    if fake:
        bases = [part.data_ptr() for part in parts]

        def read(
            fd: int, base: ctypes.c_void_p, size: int, pos: int, start: int
        ) -> int:
            assert base.value is not None and base.value in bases
            assert start + size <= 16 * MIB
            assert size % PAGE == pos % PAGE == start % PAGE == 0
            data = os.pread(fd, size, pos)
            ctypes.memmove(base.value + start, data, len(data))
            # Past the end it fails: -1, which the binding returns unsigned.
            return len(data) or 2**64 - 1

        bindings = SimpleNamespace(cuFileRead=read)
        monkeypatch.setitem(sys.modules, "cufile", SimpleNamespace(bindings=bindings))
        monkeypatch.setitem(sys.modules, "cufile.bindings", bindings)
        monkeypatch.setattr(os, "O_DIRECT", 0, raising=False)
        monkeypatch.setattr(torch_dev, "set_device", lambda device: None)
        driver = MagicMock(register_handle=lambda fd: fd)
        monkeypatch.setattr(file_dma, "_cufile", lambda: driver)
    else:
        driver = cast(MagicMock, cufile.Backend())
    for part in parts:
        driver.register_buffer(part)
    with tempfile.TemporaryDirectory(dir=folder) as temp:
        monkeypatch.chdir(temp)
        yield buffer
        monkeypatch.undo()
    for part in parts:
        driver.deregister_buffer(part)


def test_files_land_at_their_offsets_and_bad_files_fail(
    cufile_buffer: torch.Tensor,
) -> None:
    """Check cuFile reads across registrations and reject short or missing files."""
    path = Path("kv")
    for size, offset in [(100, PAGE), (5 * PAGE + 7, 0), (33 * MIB + 5, 3 * PAGE)]:
        data = os.urandom(size)
        path.write_bytes(data)
        file_dma.read_file(str(path), size, cufile_buffer, offset)
        assert cufile_buffer[offset : offset + size].cpu().numpy().tobytes() == data
    # The first file ends inside a read, the second between two.
    for size in (100, 16 * MIB):
        path.write_bytes(bytes(size))
        with pytest.raises(OSError):
            file_dma.read_file(str(path), size + 1, cufile_buffer, 0)
    with pytest.raises(OSError):
        file_dma.read_file("missing", PAGE, cufile_buffer, 0)


@pytest.mark.usefixtures("cpu_staging")
@pytest.mark.parametrize("missing", [False, True])
def test_kernels_run_only_after_every_file_was_read(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, missing: bool
) -> None:
    """Scatter the cuFile batch only when every file was read successfully."""

    def read_file(path: str, size: int, buffer: torch.Tensor, offset: int) -> None:
        content = bytearray(Path(path).read_bytes())
        buffer[offset : offset + size] = torch.frombuffer(content, dtype=torch.uint8)

    # The fake cache context's staging is host memory, which cuFile refuses.
    monkeypatch.setattr(file_dma, "read_file", read_file)
    monkeypatch.setattr(file_dma, "_cufile", MagicMock())
    data = [bytes([i]) * CHUNK_BYTES for i in (1, 2)]
    paths = [tmp_path / "1", tmp_path / "2"]
    for path, content in zip(paths, data, strict=True):
        path.write_bytes(content)
    if missing:
        paths[1].unlink()
    log: list[Any] = []
    objs = [FakeTransport(log).borrowed(source=f"file://{path}") for path in paths]
    with closing(FakeCacheContext()) as cache, retrieve_dma_contexts():
        dma = _file_dma(cache, backend="cufile")
        dma.run_step(chunk_step(objs, log))
        with pytest.raises(RuntimeError) if missing else nullcontext():
            dma.settle()
    assert [chunks for _, _, chunks, _ in kernels(log)] == ([] if missing else [data])


@pytest.fixture
def backend(cpu_staging: None, monkeypatch: pytest.MonkeyPatch) -> Mock:
    """Provide a stream-based file backend without opening files or devices."""
    backend = Mock(spec=FileGDSBackend)
    backend.buffer_alignment = PAGE
    backend.name = "fake"
    handle = MagicMock(spec=GDSHandle)
    handle.__enter__.return_value = handle
    backend.open_handle.return_value = handle
    monkeypatch.setattr(file_dma, "create_backend", lambda name: backend)
    # No real descriptor is needed. The mock handle owns this synthetic fd.
    monkeypatch.setattr(file_dma, "os", MagicMock())
    monkeypatch.setattr(FakeCacheContext, "create_dma_stream", object, raising=False)
    monkeypatch.setattr(torch_dev, "set_device", lambda device: None)
    monkeypatch.setattr(platform_stream, "stream_handle", lambda _, s: id(s))
    return backend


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
    cache = FakeCacheContext()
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


def test_storage_shadow_rejects_non_file_backend(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A backend that only handles slabs cannot read a borrowed file."""
    backend = Mock(spec=GDSBackend)
    backend.name = "fake"
    monkeypatch.setattr(file_dma, "create_backend", lambda name: backend)
    with (
        closing(FakeCacheContext()) as cache,
        pytest.raises(ValueError, match="regular file"),
    ):
        _file_dma(cache)


@pytest.mark.parametrize(
    ("backend_type", "alignment"),
    [
        pytest.param(phx.Backend, 64 * 1024, id="phx"),
        pytest.param(nds.Backend, 2 * MIB, id="nds"),
    ],
)
def test_backend_buffer_alignment(
    backend: Mock,
    monkeypatch: pytest.MonkeyPatch,
    backend_type: type[FileGDSBackend],
    alignment: int,
) -> None:
    """Align each registration to the backend page while keeping 4 KiB slots."""
    backend.buffer_alignment = backend_type.buffer_alignment
    empty = torch.empty

    def misaligned_storage(size: int, **kwargs: Any) -> torch.Tensor:
        raw = empty(size + alignment, **kwargs)
        start = (PAGE - raw.data_ptr()) % alignment
        return raw[start : start + size]

    monkeypatch.setattr(file_dma, "_REGISTRATION_BYTES", alignment)
    with closing(FakeCacheContext(max_batch_size=alignment // (2 * PAGE) + 1)) as cache:
        monkeypatch.setattr(torch, "empty", misaligned_storage)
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
    payload = b"a" * PAGE + b"tail" if split else bytes(range(CHUNK_BYTES))
    log: list[Any] = []
    obj = FakeTransport(log).borrowed(source="file:///kv", size=len(payload))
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
    cache = FakeCacheContext()
    dma = _file_dma(cache)
    buf = cache.allocated[0].buffer
    try:
        with retrieve_dma_contexts():
            step = spanning_step(obj, log) if split else chunk_step([obj], log)
            dma.run_step(step)
            dma.flush(results.append)
        if outcome != "submit_error":
            assert entered.wait(5)
            assert not results and not kernels(log)
            assert handle.read_async.call_count == (2 if split else 1)
            handle.__exit__.assert_not_called()
            release.set()
        wait_until(lambda: bool(results))
    finally:
        release.set()
        cache.close()
    assert handle.read_async.call_count == (2 if split else 1)
    assert submitted_on == [call.args[-1] for call in handle.read_async.call_args_list]
    handle.__exit__.assert_called_once()
    assert backend.deregister_buffer.call_count == backend.register_buffer.call_count
    success = outcome in ("ok", "split")
    assert results == [DMAFlushResult.OK if success else DMAFlushResult.FAILED]
    assert [row[2] for row in kernels(log)] == ([[payload]] if success else [])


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

    with closing(FakeCacheContext()) as cache:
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
    obj = FakeTransport(log).borrowed(source="file:///kv")
    with closing(FakeCacheContext()) as cache:
        dma = _file_dma(cache)
        for _ in range(2):
            with retrieve_dma_contexts(), pytest.raises(RuntimeError):
                dma.run_step(chunk_step([obj], log))
                dma.settle()
    assert not kernels(log)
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
        if kernels(log):
            pending.add(sub)
        return sub

    def synchronize(device: object, stream: object) -> None:
        if kernels(log):
            raise RuntimeError("I/O stream lost")

    def no_event(device: object, stream: object) -> None:
        raise RuntimeError("cannot record kernel completion")

    backend.open_handle.return_value.read_async.side_effect = submit
    monkeypatch.setattr(platform_stream, "synchronize_stream", synchronize)
    monkeypatch.setattr(nic_dma, "record_completion_event", no_event)
    obj = FakeTransport(log).borrowed(source="file:///kv")
    with closing(FakeCacheContext()) as cache:
        dma = _file_dma(cache)
        for _ in range(2):
            with (
                retrieve_dma_contexts(),
                pytest.raises(RuntimeError, match="Cannot read"),
            ):
                dma.run_step(chunk_step([obj], log))
                dma.settle()
        assert len(kernels(log)) == 1
        assert pending
    del dma, cache
    gc.collect()
    assert pending
    backend.deregister_buffer.assert_not_called()
    backend.deregister_stream.assert_not_called()
    backend.close_driver.assert_not_called()
