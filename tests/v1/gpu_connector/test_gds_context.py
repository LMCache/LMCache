# SPDX-License-Identifier: Apache-2.0
"""Unit tests for the GDS L1 context (``GDSContext``).

Most tests are pure (no GPU storage library): they exercise the public interface
(singleton/no-op semantics, the <=16 MiB region split through the backend object,
and the registered-region mapping driven through
:meth:`GDSContext.transfer_async`). Round-trip tests cover cuFile on NVIDIA,
hipFile on AMD ROCm, or an explicitly configured uGDS device, and are skipped
unless the corresponding stack is available.
"""

# Standard
from collections.abc import Iterator
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock
import os
import tempfile

# Third Party
import pytest
import torch

# First Party
from lmcache import torch_dev, torch_device_type
from lmcache.v1.distributed.api import MemoryLayoutDesc
from lmcache.v1.distributed.config import GdsL1Config
from lmcache.v1.distributed.error import L1Error
from lmcache.v1.distributed.memory_manager import GDSL1MemoryManager
from lmcache.v1.gpu_connector import gds_context
from lmcache.v1.gpu_connector._gds_backends import create_backend
from lmcache.v1.gpu_connector.gds_backends.base import GDSBackend, Submission
from lmcache.v1.gpu_connector.gds_context import (
    GDSContext,
    SlabDirection,
    get_gds_context,
    initialize_gds_context,
)
from lmcache.v1.memory_management import GDSMemoryObject, MemoryObjMetadata

requires_native_cuda = pytest.mark.skipif(
    torch_device_type != "cuda"
    or not torch_dev.is_available()
    or torch.version.hip is not None,
    reason="requires CUDA",
)


def _fake_stream(handle: int):
    """A stand-in for a platform stream (no accelerator needed)."""
    return SimpleNamespace(raw_handle=handle, synchronize=lambda: None)


def _use_fake_stream(monkeypatch: pytest.MonkeyPatch, handle: int) -> None:
    """Route GDSContext's platform stream operations to a fake stream."""
    monkeypatch.setattr(
        gds_context.platform_stream,
        "current_stream",
        lambda device: _fake_stream(handle),
    )
    monkeypatch.setattr(
        gds_context.platform_stream,
        "stream_handle",
        lambda device, stream: stream.raw_handle,
    )


def _gds_available() -> bool:
    """Whether a real GPUDirect Storage stack is present for the roundtrip tests.

    NVIDIA: CUDA plus the nvidia-fs kernel module (``/proc/driver/nvidia-fs``).
    AMD ROCm: a loadable ``libhipfile.so`` (the hipFile GPU IO library). When
    the GDS-capable driver/filesystem is absent hipFile still round-trips
    correctly via its host-bounce fallback, so library loadability is a
    sufficient gate for the correctness checks below.
    """
    if torch_device_type != "cuda" or not torch_dev.is_available():
        return False
    if torch.version.hip is not None:
        # Standard
        import ctypes

        try:
            ctypes.CDLL("libhipfile.so")
        except OSError:
            return False
        return True
    return os.path.exists("/proc/driver/nvidia-fs/stats")


def _ugds_device() -> str:
    """Return the opt-in uGDS test device, or an empty string when unset.

    These tests write to the raw device, destroying whatever occupies the slab
    range. They are therefore opt-in via ``UGDS_TEST_DEVICE`` rather than
    probing for any ``/dev/ugds_drv*``: on a host with several bound devices,
    probing could overwrite one the caller did not intend to sacrifice.
    """
    device = os.environ.get("UGDS_TEST_DEVICE", "")
    if not device or not os.path.exists(device):
        return ""
    if torch_device_type != "cuda" or not torch_dev.is_available():
        return ""
    # Standard
    import ctypes

    try:
        ctypes.CDLL("libugds.so")
    except OSError:
        return ""
    return device


requires_gds = pytest.mark.skipif(
    not _gds_available(),
    reason="needs CUDA + nvidia-fs or ROCm + libhipfile.so (real GPUDirect Storage)",
)
requires_ugds = pytest.mark.skipif(
    not _ugds_device(),
    reason=(
        "set UGDS_TEST_DEVICE to a scratch uGDS device (e.g. /dev/ugds_drv0); "
        "also needs CUDA or ROCm and a matching libugds.so. These tests "
        "overwrite the device."
    ),
)


def _skip_unless_gds_registrable(directory: Path) -> None:
    """Skip the calling test when ``directory`` cannot back a GDS slab file.

    Creates a small preallocated file in ``directory``, opens it with
    ``O_DIRECT``, and registers it with the GDS driver, mirroring how
    ``GDSContext`` opens its slab. Registration fails on filesystems the
    driver does not support; on NVIDIA, nvidia-fs rejects files on
    device-mapper volumes (LVM) with cuFile error 5008 whenever cuFile compat
    mode is disabled.

    Args:
        directory: The directory in which the roundtrip test would place the
            GDS slab file.
    """
    try:
        with tempfile.TemporaryDirectory(
            dir=directory, prefix=".gds_registration_probe_"
        ) as probe_dir:
            backend = create_backend("auto")
            try:
                with backend.open_slab(probe_dir, 4096, direct_io=True):
                    pass
            finally:
                backend.close_driver()
    except (OSError, RuntimeError) as exc:
        # OSError: open/fallocate; RuntimeError: cufile/hipfile registration.
        pytest.skip(
            f"GDS driver cannot register files under {directory} ({exc}); "
            "point LMCACHE_GDS_TEST_DIR at a GDS-capable filesystem"
        )


@pytest.fixture
def gds_slab_dir(tmp_path: Path) -> Iterator[Path]:
    """Directory holding the GDS slab file for the real-DMA roundtrip tests.

    On NVIDIA the directory must be named explicitly via the
    ``LMCACHE_GDS_TEST_DIR`` environment variable, pointing at a GDS-capable
    filesystem (e.g. ext4 on a directly attached NVMe device); otherwise the
    roundtrip tests are skipped. pytest's ``tmp_path`` is deliberately not
    used as a fallback: it lives on the OS disk rather than a data disk set
    up for GDS, and OS disks commonly use LVM/device-mapper volumes that
    nvidia-fs cannot register, where cuFile either fails with error 5008 or,
    with compat mode enabled, silently falls back to POSIX IO, so a passing
    test would not have exercised the DMA path it claims to.

    On AMD ROCm ``tmp_path`` is used when the variable is unset: per
    :func:`_gds_available`, library loadability is a sufficient gate for
    these correctness checks because the hipFile host-bounce fallback still
    round-trips correctly, so no GDS-capable filesystem is required.

    The resolved directory is probed with a small registration first and the
    test is skipped, rather than failed, when the driver rejects it.
    """
    override = os.environ.get("LMCACHE_GDS_TEST_DIR", "")
    if not override:
        if torch.version.hip is None:
            pytest.skip(
                "set LMCACHE_GDS_TEST_DIR to a directory on a GDS-capable "
                "filesystem to run the real-DMA roundtrip tests (pytest's "
                "tmp_path may silently use the POSIX compat fallback)"
            )
        _skip_unless_gds_registrable(tmp_path)
        yield tmp_path
        return
    with tempfile.TemporaryDirectory(dir=override, prefix="lmcache_gds_test_") as d:
        slab_dir = Path(d)
        _skip_unless_gds_registrable(slab_dir)
        yield slab_dir


@pytest.fixture(autouse=True)
def _reset_singleton():
    """Drop the process-global GDSContext between tests."""
    get_gds_context.cache_clear()
    yield
    get_gds_context.cache_clear()


class TestSingleton:
    def test_singleton_identity(self):
        assert get_gds_context() is get_gds_context()

    def test_fresh_context_is_off(self):
        assert GDSContext().initialized is False

    def test_initialize_with_none_is_noop(self):
        ctx = initialize_gds_context(None)
        assert ctx is get_gds_context()
        assert ctx.initialized is False


@pytest.fixture
def backend() -> Mock:
    return Mock(spec=GDSBackend)


class TestRegisterGpuBuffer:
    def test_noop_when_uninitialized(self, monkeypatch, backend):
        ctx = GDSContext(backend)
        registered = []
        monkeypatch.setattr(backend, "register_buffer", registered.append)
        # GDS off -> registers nothing, makes no cuFile calls.
        ctx.register_gpu_buffer(torch.empty(4096, dtype=torch.uint8))
        assert registered == []

    def test_splits_buffer_into_regions(self, monkeypatch, backend):
        ctx = GDSContext(backend)
        ctx.initialized = True
        # Record each cuFile registration's byte size through the backend.
        sizes = []
        monkeypatch.setattr(
            backend,
            "register_buffer",
            lambda buf: sizes.append(buf.numel() * buf.element_size()),
        )
        monkeypatch.setattr(backend, "register_stream", lambda raw: None)
        _use_fake_stream(monkeypatch, 0)

        # The whole buffer is registered in <=16 MiB regions, irrespective of
        # any chunk/slot layout. A 40 MiB buffer -> 16 + 16 + 8 MiB.
        # A CPU tensor is fine: the cuFile calls are mocked.
        buf = torch.empty(40 << 20, dtype=torch.uint8)
        ctx.register_gpu_buffer(buf)

        assert sizes == [16 << 20, 16 << 20, 8 << 20]

    def test_rolls_back_regions_when_registration_fails(self, monkeypatch):
        backend = Mock(spec=GDSBackend)
        ctx = GDSContext(backend)
        ctx.initialized = True
        registered_sizes: list[int] = []
        deregistered_sizes: list[int] = []
        stream_registrations: list[int] = []
        stream_deregistrations: list[int] = []

        def register_buffer(region):
            registered_sizes.append(region.numel() * region.element_size())
            if len(registered_sizes) == 2:
                raise RuntimeError("registration failed")

        monkeypatch.setattr(backend, "register_buffer", register_buffer)
        monkeypatch.setattr(
            backend,
            "deregister_buffer",
            lambda region: deregistered_sizes.append(
                region.numel() * region.element_size()
            ),
        )
        monkeypatch.setattr(backend, "register_stream", stream_registrations.append)
        monkeypatch.setattr(backend, "deregister_stream", stream_deregistrations.append)
        _use_fake_stream(monkeypatch, 7)

        with pytest.raises(RuntimeError, match="registration failed"):
            ctx.register_gpu_buffer(torch.empty(40 << 20, dtype=torch.uint8))

        assert registered_sizes == [16 << 20, 16 << 20]
        assert deregistered_sizes == [16 << 20]
        assert stream_registrations == [7]
        assert stream_deregistrations == [7]
        assert ctx._base_ptrs == []


class TestResolveBuffer:
    """Region mapping: a buffer slice resolves to ``(region base, offset)``,
    exercised through the public ``transfer_async`` path."""

    def _registered_ctx(self, monkeypatch, buf: torch.Tensor, backend):
        """Register ``buf``; capture the ``(base, offset)`` that
        ``transfer_async`` resolves a slice to before handing it to the slab."""
        ctx = GDSContext(backend)
        ctx.initialized = True
        monkeypatch.setattr(backend, "register_buffer", lambda b: None)
        monkeypatch.setattr(backend, "register_stream", lambda raw: None)
        _use_fake_stream(monkeypatch, 0)
        ctx.register_gpu_buffer(buf)
        resolved: list[tuple[int, int]] = []

        def record_resolved(
            slab_offset: int,
            size: int,
            dev_offset: int,
            buf_base: int,
            stream_handle: int,
        ) -> object:
            resolved.append((buf_base, dev_offset))
            return object()

        monkeypatch.setattr(
            ctx,
            "_slab_write",
            record_resolved,
        )
        return ctx, resolved

    def test_maps_slice_to_base_and_offset(self, monkeypatch, backend):
        buf = torch.empty(8192, dtype=torch.uint8)
        ctx, resolved = self._registered_ctx(monkeypatch, buf, backend)
        mem_obj = SimpleNamespace(get_size=lambda: 4096, slab_offset=0)
        # A slice 4 KiB into the region must map to (region base, offset 4096).
        ctx.transfer_async(mem_obj, buf[4096:], SlabDirection.WRITE)
        assert resolved == [(buf.data_ptr(), 4096)]


class TestPerStreamRegistration:
    """Each distinct stream is cuFile-registered once and deregistered once its
    last region is gone -- observed at the backend interface (no private state)."""

    def test_register_and_deregister_per_stream(self, monkeypatch, backend):
        ctx = GDSContext(backend)
        ctx.initialized = True
        reg_str: list[int] = []
        dereg_str: list[int] = []
        dereg_buf: list[int] = []
        monkeypatch.setattr(backend, "register_buffer", lambda b: None)
        monkeypatch.setattr(
            backend, "deregister_buffer", lambda b: dereg_buf.append(b.data_ptr())
        )
        monkeypatch.setattr(backend, "register_stream", reg_str.append)
        monkeypatch.setattr(backend, "deregister_stream", dereg_str.append)

        def use_stream(handle: int):
            _use_fake_stream(monkeypatch, handle)

        buf_a = torch.empty(24 << 20, dtype=torch.uint8)  # 2 regions on stream 11
        buf_b = torch.empty(4096, dtype=torch.uint8)  # 1 region on stream 22
        use_stream(11)
        ctx.register_gpu_buffer(buf_a)
        use_stream(22)
        ctx.register_gpu_buffer(buf_b)
        # Each distinct stream registered exactly once.
        assert reg_str == [11, 22]

        # Deregistering buf_b frees stream 22's only region -> stream 22 dropped.
        use_stream(22)
        ctx.deregister_gpu_buffer(buf_b)
        assert dereg_str == [22]
        # Stream 11 still has 2 regions (24 MiB -> 16 + 8), so not yet dropped.
        use_stream(11)
        ctx.deregister_gpu_buffer(buf_a)
        assert dereg_str == [22, 11]
        assert len(dereg_buf) == 3  # all three slots deregistered


@requires_ugds
def test_ugds_context_roundtrip():
    """Round-trip a multi-region chunk through the LMCache uGDS L1 path."""
    cfg = GdsL1Config(
        file_location=_ugds_device(),
        size_in_bytes=64 << 20,
        backend="ugds",
    )
    chunk_bytes = 24 << 20
    ctx = GDSContext()
    ctx.initialize(cfg)
    try:
        buffer = torch.empty(chunk_bytes, dtype=torch.uint8, device="cuda")
        ctx.register_gpu_buffer(buffer)
        manager = GDSL1MemoryManager(cfg)
        error, objects = manager.allocate(
            MemoryLayoutDesc(
                shapes=[torch.Size([chunk_bytes])],
                dtypes=[torch.uint8],
            ),
            1,
        )
        assert error == L1Error.SUCCESS

        expected = (torch.arange(chunk_bytes, dtype=torch.int64) % 251).to(torch.uint8)
        buffer.copy_(expected.cuda())
        torch_dev.synchronize()
        ctx.transfer_async(objects[0], buffer, SlabDirection.WRITE)
        torch_dev.synchronize()

        buffer.zero_()
        torch_dev.synchronize()
        ctx.transfer_async(objects[0], buffer, SlabDirection.READ)
        torch_dev.synchronize()

        assert torch.equal(buffer.cpu(), expected)
        ctx.deregister_gpu_buffer(buffer)
    finally:
        ctx.close()


@requires_gds
def test_gds_two_stream_write_read(gds_slab_dir: Path):
    """Verify independent chunk writes and reads on two GPU streams."""
    cfg = GdsL1Config(file_location=str(gds_slab_dir), size_in_bytes=64 << 20)
    chunk_bytes = 8 << 20
    ctx = GDSContext()
    ctx.initialize(cfg)
    mgr = GDSL1MemoryManager(cfg)

    def register_and_write(stream, pattern):
        """Register a buffer on ``stream`` and write ``pattern`` to a chunk."""
        with torch_dev.stream(stream):
            buf = torch.empty(chunk_bytes, dtype=torch.uint8, device=torch_device_type)
            ctx.register_gpu_buffer(buf)
            err, objs = mgr.allocate(
                MemoryLayoutDesc(
                    shapes=[torch.Size([chunk_bytes])], dtypes=[torch.uint8]
                ),
                1,
            )
            assert err == L1Error.SUCCESS
            buf.fill_(pattern)
            torch_dev.synchronize()
            ctx.transfer_async(objs[0], buf, SlabDirection.WRITE)
            torch_dev.synchronize()
        return buf, objs[0]

    stream_a = torch_dev.Stream()
    stream_b = torch_dev.Stream()
    try:
        buf_a, mem_a = register_and_write(stream_a, 0xA1)
        buf_b, mem_b = register_and_write(stream_b, 0xB2)

        # Read each chunk back on its own stream; each must see its own pattern,
        # confirming the two streams' buffers/regions don't clobber each other.
        for stream, buf, mem, pattern in (
            (stream_a, buf_a, mem_a, 0xA1),
            (stream_b, buf_b, mem_b, 0xB2),
        ):
            with torch_dev.stream(stream):
                buf.zero_()
                torch_dev.synchronize()
                ctx.transfer_async(mem, buf, SlabDirection.READ)
                torch_dev.synchronize()
                expected = torch.full((chunk_bytes,), pattern, dtype=torch.uint8)
                assert torch.equal(buf.cpu(), expected)

        # Deregister each buffer on its own stream.
        for stream, buf in ((stream_a, buf_a), (stream_b, buf_b)):
            with torch_dev.stream(stream):
                ctx.deregister_gpu_buffer(buf)
    finally:
        ctx.close()


@requires_gds
def test_gds_write_read_roundtrip(gds_slab_dir: Path):
    """Cold write then read of a chunk through the real cuFile DMA path."""
    cfg = GdsL1Config(file_location=str(gds_slab_dir), size_in_bytes=64 << 20)
    ctx = GDSContext()
    ctx.initialize(cfg)
    try:
        chunk_bytes = 8 << 20
        buf = torch.empty(chunk_bytes, dtype=torch.uint8, device=torch_device_type)
        ctx.register_gpu_buffer(buf)

        mgr = GDSL1MemoryManager(cfg)
        err, objs = mgr.allocate(
            MemoryLayoutDesc(shapes=[torch.Size([chunk_bytes])], dtypes=[torch.uint8]),
            1,
        )
        assert err == L1Error.SUCCESS
        mem_obj = objs[0]
        assert isinstance(mem_obj, GDSMemoryObject)

        buf.fill_(0xAB)
        torch_dev.synchronize()
        ctx.transfer_async(mem_obj, buf, SlabDirection.WRITE)

        buf.zero_()
        torch_dev.synchronize()
        ctx.transfer_async(mem_obj, buf, SlabDirection.READ)
        torch_dev.synchronize()

        expected = torch.full((chunk_bytes,), 0xAB, dtype=torch.uint8)
        assert torch.equal(buf.cpu(), expected)
    finally:
        ctx.close()


@requires_gds
def test_gds_chunk_larger_than_region_roundtrip(gds_slab_dir: Path):
    """A chunk larger than the 16 MiB cuFile region cap round-trips correctly.

    Exercises the multi-region registration and the split (per-segment) DMA
    path: a 24 MiB chunk is registered/transferred as a 16 MiB + 8 MiB pair.
    """
    cfg = GdsL1Config(file_location=str(gds_slab_dir), size_in_bytes=64 << 20)
    ctx = GDSContext()
    ctx.initialize(cfg)
    try:
        chunk_bytes = 24 << 20  # > 16 MiB -> two registered regions / two DMAs
        buf = torch.empty(chunk_bytes, dtype=torch.uint8, device=torch_device_type)
        ctx.register_gpu_buffer(buf)

        mgr = GDSL1MemoryManager(cfg)
        err, objs = mgr.allocate(
            MemoryLayoutDesc(shapes=[torch.Size([chunk_bytes])], dtypes=[torch.uint8]),
            1,
        )
        assert err == L1Error.SUCCESS
        mem_obj = objs[0]
        assert isinstance(mem_obj, GDSMemoryObject)

        # Position-dependent pattern: a mis-offset or swapped segment (e.g. the
        # second segment using the wrong slab offset) would corrupt the bytes
        # around the 16 MiB boundary, which a uniform fill would not catch.
        pattern = (torch.arange(chunk_bytes, dtype=torch.int64) % 251).to(torch.uint8)
        buf.copy_(pattern.to(torch_device_type))
        torch_dev.synchronize()
        ctx.transfer_async(mem_obj, buf, SlabDirection.WRITE)

        buf.zero_()
        torch_dev.synchronize()
        ctx.transfer_async(mem_obj, buf, SlabDirection.READ)
        torch_dev.synchronize()

        assert torch.equal(buf.cpu(), pattern)
    finally:
        ctx.close()


def test_l1_context_routes_by_owner_and_limits_process_slabs(monkeypatch, backend):
    """Owner routing must reject a second slab before native registration."""
    monkeypatch.setattr(gds_context, "create_backend", lambda name: backend)
    backend.name = "test"
    backend.open_slab.return_value.path = "/test/slab"
    config = GdsL1Config("/test", 4096)
    owner = 9001
    gds_context.initialize_l1_gds_context(owner, config)
    try:
        context = gds_context.get_l1_gds_context(owner)
        register = Mock()
        deregister = Mock()
        monkeypatch.setattr(context, "register_gpu_buffer", register)
        monkeypatch.setattr(context, "deregister_gpu_buffer", deregister)
        tensor = torch.empty(4096, dtype=torch.uint8)
        registration = gds_context.GDSBufferRegistration()
        registration.register(tensor)
        registration.deregister(tensor)
        register.assert_called_once_with(tensor, object_sizes=(), stream_owner=None)
        deregister.assert_called_once_with(tensor)
        with pytest.raises(ValueError, match="one GDS"):
            gds_context.initialize_l1_gds_context(owner + 1, config)
        with pytest.raises(ValueError, match="one GDS"):
            initialize_gds_context(config)
        with pytest.raises(ValueError, match="Unknown GDS L1 owner"):
            gds_context.get_l1_gds_context(owner + 1)
    finally:
        gds_context.close_l1_gds_context(owner)
    backend.close_driver.assert_called_once()
    with pytest.raises(ValueError, match="Unknown GDS L1 owner"):
        gds_context.get_l1_gds_context(owner)
    gds_context.initialize_l1_gds_context(owner + 1, config)
    gds_context.close_l1_gds_context(owner + 1)


def test_aligned_slot_preserves_payload_and_owns_the_tail(
    backend: Mock,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Store an unaligned object without exposing the following group's bytes."""
    backend.name = "cufile"
    handle = backend.open_slab.return_value
    handle.path = "/test"
    _use_fake_stream(monkeypatch, 1)
    monkeypatch.setattr(
        gds_context.platform_stream, "synchronize_device", lambda *_: None
    )
    ctx = GDSContext(backend)
    ctx.initialize(GdsL1Config("/test", 1 << 20, io_concurrency=4))
    raw = torch.full((3 * 65536,), 91, dtype=torch.uint8)
    offset = -raw.data_ptr() % 65536
    buf = raw.narrow(0, offset, 2 * 65536)
    logical = buf[:4097]
    obj = GDSMemoryObject(
        MemoryObjMetadata(torch.Size([4097]), torch.uint8, 4096, 8192, 0)
    )
    try:
        ctx.register_gpu_buffer(buf, object_sizes=(4097, 123))
        ctx.register_stream(buf.device, _fake_stream(2))
        backend.register_aligned_stream.assert_called_once_with(2)
        _use_fake_stream(monkeypatch, 2)
        short = Submission(8192, 4096, 0)
        short.result.value = 8191
        handle.write_async.return_value = short
        ctx.transfer_async(obj, logical, SlabDirection.WRITE)
        with pytest.raises(RuntimeError, match="expected 8192 bytes, completed 8191"):
            ctx.synchronize_and_check(buf.device, _fake_stream(2))
        assert handle.write_async.call_args.args == (buf.data_ptr(), 8192, 4096, 0, 2)
        assert torch.all(logical == 91)
        assert torch.all(buf[4097:8192] == 0)
        assert torch.all(buf[8192:] == 91)
        with pytest.raises(ValueError, match="reservation"):
            ctx.transfer_async(
                GDSMemoryObject(
                    MemoryObjMetadata(torch.Size([4097]), torch.uint8, 4096, 4097, 0)
                ),
                logical,
                SlabDirection.READ,
            )
        assert not handle.read_async.called
        _use_fake_stream(monkeypatch, 1)
        ctx.transfer_async(obj, logical, SlabDirection.READ)
        assert handle.read_async.call_args.args[1] == 4097
    finally:
        ctx.close()


@pytest.mark.parametrize("size", [32 << 20, (32 << 20) + 4096, 40 << 20, 64 << 20])
def test_large_direct_cufile_groups_keep_four_aligned_slots(size, backend, monkeypatch):
    # First Party
    from lmcache.v1.platform.devices.cuda.cache_context import _TempGPUBuffer

    backend.name = "cufile"
    ctx = GDSContext(backend)
    ctx.initialize(GdsL1Config("/test", 1 << 30, io_concurrency=4))
    monkeypatch.setattr(gds_context, "get_gds_context", lambda: ctx)
    group = SimpleNamespace(
        shape_desc=SimpleNamespace(kv_size=1),
        num_layers=1,
        hidden_dim_size=size // 256,
        dtype=torch.uint8,
    )
    layout = SimpleNamespace(
        kernel_groups=[group],
        num_kernel_groups=1,
        num_object_groups=1,
        object_groups=[SimpleNamespace(kernel_group_indices=[0])],
        get_slots_per_chunk_in_sw=lambda _: 256,
    )
    alignment = gds_context.GDSBufferRegistration().slot_alignment("cuda")
    buf = _TempGPUBuffer(layout, 256, torch.device("cpu"), staging_alignment=alignment)
    assert buf.aligned_object_sizes == (size,)
    for i in range(4):
        view = buf.get_temp_object_group_buffer(i, 0)
        assert view.nbytes == size and view.data_ptr() % 65536 == 0


def test_slot_registration_rejects_main_stream_alias_in_both_orders(
    monkeypatch, backend
):
    ctx = GDSContext(backend)
    ctx.initialized = True
    buf = torch.empty(4096, dtype=torch.uint8)
    slot = _fake_stream(17)
    _use_fake_stream(monkeypatch, 17)
    ctx.register_gpu_buffer(buf)
    with pytest.raises(ValueError, match="main stream"):
        ctx.register_stream(buf.device, slot)
    ctx.deregister_gpu_buffer(buf)
    ctx.register_stream(buf.device, slot)
    ctx.register_stream(buf.device, slot)
    backend.register_aligned_stream.assert_called_once_with(17)
    with pytest.raises(ValueError, match="another owner"):
        ctx.register_stream(buf.device, _fake_stream(17))
    with pytest.raises(ValueError, match="aligned slot"):
        ctx.register_gpu_buffer(buf)


@requires_native_cuda
def test_live_owned_cuda_streams_have_distinct_handles():
    # First Party
    from lmcache.v1.platform.devices.cuda.cache_context import _OwnedCUDAStream

    streams = [_OwnedCUDAStream.create(torch.device("cuda", 0)) for _ in range(40)]
    assert len({s.cuda_stream for s in streams}) == len(streams)
    assert all(s.cuda_stream == s.cupy_stream.ptr for s in streams)


@requires_native_cuda
def test_factory_registers_and_releases_aligned_slots(monkeypatch, backend):
    # First Party
    from lmcache.v1.platform.cache_context import create_cache_context

    backend.name = "cufile"
    slab = GDSContext(backend)
    slab.initialize(GdsL1Config("/test", 1 << 30, io_concurrency=4))
    monkeypatch.setattr(gds_context, "get_gds_context", lambda: slab)
    kv = torch.empty(2, 4, 16, 2, 8, device="cuda")
    wrapper = SimpleNamespace(to_tensor=lambda: kv, close=Mock())
    try:
        ctx = create_cache_context(
            [wrapper], buffer_registration=gds_context.GDSBufferRegistration()
        )
        try:
            for slot in range(ctx.max_batch_size):
                assert slab.has_aligned_slot(ctx.get_temp_object_group_buffer(slot, 0))
            stream = ctx.get_gds_transfer_stream(0)
            slab.register_stream(ctx.device, stream)
            main = ctx.stream.cuda_stream
            assert main != stream.cuda_stream
        finally:
            ctx.close()
        handles = [call.args[0] for call in backend.deregister_stream.call_args_list]
        assert handles == [stream.cuda_stream, main]
        wrapper.close.assert_called_once()
    finally:
        slab.close()


def test_driver_close_failure_retires_owner_and_keeps_unreleased_stream(
    backend, monkeypatch
):
    # Standard
    import weakref

    class Stream:
        raw_handle = 17

    monkeypatch.setattr(gds_context, "_owner_contexts", {})
    monkeypatch.setattr(gds_context, "create_backend", lambda _: backend)
    _use_fake_stream(monkeypatch, 17)
    backend.name = "cufile"
    cfg = GdsL1Config("/test", 1 << 20, io_concurrency=4)
    owner = 9002
    gds_context.initialize_l1_gds_context(owner, cfg)
    ctx = gds_context.get_l1_gds_context(owner)
    stream = Stream()
    ref = weakref.ref(stream)
    ctx.register_stream(torch.device("cpu"), stream)
    del stream
    backend.deregister_stream.side_effect = RuntimeError("deregister failed")
    backend.close_driver.side_effect = RuntimeError("driver close failed")
    gds_context.close_l1_gds_context(owner)
    assert not ctx.initialized and ctx.io_concurrency == 0
    with pytest.raises(RuntimeError, match="closed"), ctx.io_scope():
        pytest.fail("closed slab admitted a transfer")
    with pytest.raises(ValueError, match="Unknown"):
        gds_context.get_l1_gds_context(owner)
    del ctx
    assert ref() is not None
    backend.close_driver.side_effect = None
    gds_context.initialize_l1_gds_context(owner, cfg)
    gds_context.close_l1_gds_context(owner)


def test_close_device_sync_failure_preserves_owner_for_retry(backend, monkeypatch):
    backend.name = "cufile"
    monkeypatch.setattr(gds_context, "_owner_contexts", {})
    monkeypatch.setattr(gds_context, "create_backend", lambda _: backend)
    _use_fake_stream(monkeypatch, 9)
    owner = 9003
    gds_context.initialize_l1_gds_context(owner, GdsL1Config("/test", 1 << 20))
    ctx = gds_context.get_l1_gds_context(owner)
    ctx.register_gpu_buffer(torch.empty(4096, dtype=torch.uint8))
    sync = Mock(side_effect=RuntimeError("device sync failed"))
    monkeypatch.setattr(gds_context.platform_stream, "synchronize_device", sync)
    with pytest.raises(RuntimeError, match="device sync failed"):
        gds_context.close_l1_gds_context(owner)
    assert gds_context.get_l1_gds_context(owner) is ctx and ctx.initialized
    backend.deregister_buffer.assert_not_called()
    sync.side_effect = None
    gds_context.close_l1_gds_context(owner)
    backend.deregister_buffer.assert_called_once()


def test_deregister_unknown_view_preserves_aligned_slots(backend, monkeypatch):
    ctx = GDSContext(backend)
    backend.name = "cufile"
    ctx.initialize(GdsL1Config("/test", 1 << 20, io_concurrency=4))
    _use_fake_stream(monkeypatch, 1)
    raw = torch.empty(4 * 65536, dtype=torch.uint8)
    start = -raw.data_ptr() % 65536 + 65536
    buf = raw[start : start + 65536]
    ctx.register_gpu_buffer(buf, object_sizes=(4096,))
    sync = Mock()
    monkeypatch.setattr(gds_context.platform_stream, "synchronize_stream", sync)
    for unknown in (raw[start - 4096 : start + 4096], buf[:4096]):
        ctx.deregister_gpu_buffer(unknown)
        assert ctx.has_aligned_slot(buf)
    sync.assert_not_called()
    backend.deregister_buffer.assert_not_called()
    backend.deregister_stream.assert_not_called()
    ctx.deregister_gpu_buffer(buf)
    backend.deregister_buffer.assert_called_once()
    assert not ctx.has_aligned_slot(buf)


def test_slot_deregistration_visits_all_slab_contexts(monkeypatch):
    first, second = Mock(), Mock()
    first.deregister_stream.side_effect = RuntimeError("slot failed")
    monkeypatch.setattr(gds_context, "get_gds_context", lambda: first)
    monkeypatch.setattr(gds_context, "_owner_contexts", {1: second})
    device, stream = torch.device("cpu"), _fake_stream(2)
    gds_context.GDSBufferRegistration().deregister_stream(device, stream)
    second.deregister_stream.assert_called_once_with(device, stream)
