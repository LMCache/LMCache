# SPDX-License-Identifier: Apache-2.0

"""Unit tests for the SPDK raw-block I/O engine and its header buffer pool.

These tests cover:
- :class:`HeaderBufferPool` DMA buffer management
- :class:`SpdkBlockIO` buffer-registration tracking via ``is_buffer_registered``
- :class:`SpdkBlockIO` batched write/read and ``read_batch_keys`` paths
- :class:`RawBlockCore` slot-header recovery dispatch to the SPDK batched path

The tests inject an in-memory fake :class:`SpdkIoEngineFFI` so they exercise the
real :class:`SpdkBlockIO` code paths without loading the native SPDK library or
hardware.
"""

# Standard
from pathlib import Path
from unittest.mock import MagicMock, patch
import ctypes
import importlib.util
import random
import threading

# Third Party
import pytest

# First Party
from lmcache.v1.distributed.l2_adapters.raw_block.core import RawBlockCore
from lmcache.v1.distributed.l2_adapters.raw_block.spdk_ffi import (
    IO_READ,
    IO_WRITE,
)
from lmcache.v1.distributed.l2_adapters.raw_block.spdk_io_engine import (
    _DEFAULT_SPDK_READ_BATCH_KEYS,
    _MAX_SPDK_READ_BATCH_KEYS_CAP,
    _SPDK_IO_CONCURRENCY_FACTOR,
    HeaderBufferPool,
    SpdkBlockIO,
    spdk_max_chunk_bytes,
)
from tests.v1.distributed.l2_adapters.raw_block.test_utils import (
    RAW_BLOCK_CI_BLOCK_ALIGN,
    RAW_BLOCK_CI_CAPACITY_BYTES,
    RAW_BLOCK_CI_HEADER_BYTES,
    make_raw_block_core_config,
    make_raw_block_file,
)
import lmcache.v1.distributed.l2_adapters.raw_block.spdk_io_engine as spdk_io_engine

requires_rust_raw_block_io = pytest.mark.skipif(
    importlib.util.find_spec("lmcache_rust_raw_block_io") is None,
    reason="lmcache_rust_raw_block_io is not installed",
)


def _make_posix_config(
    tmp_path: Path, capacity_bytes: int = RAW_BLOCK_CI_CAPACITY_BYTES
):
    """Build a POSIX raw block config for tests that swap in an SPDK engine."""
    return make_raw_block_core_config(make_raw_block_file(tmp_path, capacity_bytes))


class _FakeSpdkIoEngine:
    """In-memory stand-in for ``SpdkIoEngineFFI`` used to exercise the SPDK

    read/write buffer paths without loading the native library.

    It backs the NVMe device and every DMA-allocated buffer with Python
    bytearrays, and resolves the integer buffer pointers the FFI API passes to
    the buffers that back them. ``batch_io_submit`` copies between the device
    store and the resolved buffers so zero-copy round-trips behave like the
    real engine.

    Args:
        submit_rc: Return code ``batch_io_submit`` reports on success.
        wait_status: Return code ``wait_batch`` reports.
        header_bytes: Header size the fake writes per region.
        device_size: Value returned by ``get_device_size``.
        max_io_depth: Reported I/O submission queue depth.
        max_transfer_size: Reported namespace max transfer size (MDTS) in bytes.
    """

    def __init__(
        self,
        submit_rc: int = 0,
        wait_status: int = 0,
        header_bytes: int = RAW_BLOCK_CI_HEADER_BYTES,
        device_size: int = RAW_BLOCK_CI_CAPACITY_BYTES,
        max_io_depth: int = 0,
        max_transfer_size: int = 0,
    ) -> None:
        self.submit_rc = submit_rc
        self.wait_status = wait_status
        self.header_bytes = header_bytes
        self.device_size = device_size
        self.max_io_depth = max_io_depth
        self.max_transfer_size = max_transfer_size
        self.batch_io_submit_calls: list[tuple] = []
        self.wait_batch_calls: list[int] = []
        self.registered: list[tuple[int, int]] = []
        self._retained: list[bytearray] = []

    def allocate_spdk_memory(
        self, size: int, align: int = 4096, numa_id: int = -1
    ) -> int:
        """Allocate SPDK-style DMA memory backed by a retained Python buffer."""
        buf = bytearray(size)
        self._retained.append(buf)
        return ctypes.addressof((ctypes.c_ubyte * size).from_buffer(buf))

    def free_spdk_memory(self, ptr: int) -> None:
        """No-op: the backing buffer is retained until the fake is dropped."""
        pass

    def register_external_memory(self, ptr: int, size: int) -> int:
        """Record a registered region and report success."""
        self.registered.append((int(ptr), int(size)))
        return 0

    def get_device_size(self) -> int:
        """Return the configured device size."""
        return self.device_size

    def get_max_io_depth(self) -> int:
        """Return the configured queue depth (0 means unknown)."""
        return self.max_io_depth

    def get_max_transfer_size(self) -> int:
        """Return the configured max transfer size (0 means unknown)."""
        return self.max_transfer_size

    def deinit(self) -> None:
        """No-op deinit for test cleanup."""
        pass

    def batch_io_submit(
        self, offsets, total_lens, buf_ptrs, count, op
    ) -> tuple[int, int]:
        self.batch_io_submit_calls.append(
            (list(offsets), list(total_lens), list(buf_ptrs), count, op)
        )
        # Populate each header so the core/engine can decode (slot_identity,
        # payload_len).
        hdr = int(total_lens[0]) if total_lens else self.header_bytes
        for i in range(count):
            view = ctypes.cast(buf_ptrs[i], ctypes.POINTER(ctypes.c_ubyte * hdr))
            view.contents[0:8] = list(b"LMCBLK01")
            view.contents[8:16] = list(i.to_bytes(8, "little"))
            view.contents[16:24] = list(int(total_lens[i]).to_bytes(8, "little"))
        return self.submit_rc, 0xABCDEF

    def wait_batch(self, batch_id: int) -> int:
        self.wait_batch_calls.append(batch_id)
        return self.wait_status


def _make_spdk_engine(
    tmp_path: Path,
    fake: _FakeSpdkIoEngine,
    header_pool_size: int = 4,
) -> SpdkBlockIO:
    """Build a SpdkBlockIO backed by the injected fake FFI."""
    return SpdkBlockIO(
        transport_type="tcp",
        target_ip="127.0.0.1",
        target_port="4420",
        target_nqn="nqn.2016-06.io.spdk:cnode1",
        block_align=RAW_BLOCK_CI_BLOCK_ALIGN,
        header_bytes=RAW_BLOCK_CI_HEADER_BYTES,
        header_pool_size=header_pool_size,
        spdk_ffi=fake,  # type: ignore[arg-type]  # test double mimics SpdkIoEngineFFI
    )


class TestSPDKBufferPools:
    """Tests for SPDK DMA header buffer pools."""

    def test_header_pool_allocation_and_stats(self, tmp_path):
        """Test HeaderBufferPool allocation and statistics tracking."""
        mock_spdk = MagicMock()
        allocated = []

        def mock_allocate(size, align, numa_id=-1):
            ptr = 0x100000000 + len(allocated) * size
            allocated.append(ptr)
            return ptr

        mock_spdk.allocate_spdk_memory.side_effect = mock_allocate
        mock_spdk.free_spdk_memory.return_value = None

        pool = HeaderBufferPool(
            header_size=4096,
            pool_size=4,
            spdk_engine=mock_spdk,
        )

        assert mock_spdk.allocate_spdk_memory.call_count == 4
        stats = pool.stats()
        assert stats["available"] == 4
        assert stats["in_use"] == 0
        assert stats["total"] == 4

        buf = pool.acquire()
        assert pool.stats()["available"] == 3
        assert pool.stats()["in_use"] == 1
        pool.release(buf)
        assert pool.stats()["available"] == 4

    def test_acquire_grows_pool_on_exhaustion(self, tmp_path):
        """Test acquire allocates new buffers as the pool is exhausted and
        release returns them for reuse."""
        mock_spdk = MagicMock()
        allocated = []

        def mock_allocate(size, align, numa_id=-1):
            ptr = 0x100000000 + len(allocated) * size
            allocated.append(ptr)
            return ptr

        mock_spdk.allocate_spdk_memory.side_effect = mock_allocate
        mock_spdk.free_spdk_memory.return_value = None

        pool = HeaderBufferPool(
            header_size=4096,
            pool_size=2,
            spdk_engine=mock_spdk,
        )

        assert mock_spdk.allocate_spdk_memory.call_count == 2

        bufs = [pool.acquire() for _ in range(5)]
        assert len(bufs) == 5
        assert mock_spdk.allocate_spdk_memory.call_count == 5
        stats = pool.stats()
        assert stats["available"] == 0
        assert stats["in_use"] == 5
        assert stats["total"] == 5

        for buf in bufs:
            pool.release(buf)
        stats = pool.stats()
        assert stats["available"] == 5
        assert stats["in_use"] == 0
        assert stats["total"] == 5

        # Releasing returns buffers for reuse without new allocations.
        bufs = [pool.acquire() for _ in range(3)]
        assert len(bufs) == 3
        assert mock_spdk.allocate_spdk_memory.call_count == 5

    def test_release_rejects_foreign_buffer(self, tmp_path):
        """Test release raises when given a buffer not from this pool."""
        mock_spdk = MagicMock()
        mock_spdk.allocate_spdk_memory.side_effect = lambda size, align, numa_id=-1: (
            0x100000000
        )
        mock_spdk.free_spdk_memory.return_value = None

        pool = HeaderBufferPool(
            header_size=4096,
            pool_size=1,
            spdk_engine=mock_spdk,
        )

        with pytest.raises(ValueError, match="Buffer not from this HeaderBufferPool"):
            pool.release(object())

    def test_pool_cleanup_frees_memory(self, tmp_path):
        """Test that cleanup properly frees all SPDK-allocated memory."""
        mock_spdk = MagicMock()
        freed_ptrs = []

        def mock_allocate(size, align, numa_id=-1):
            return 0x100000000 + len(freed_ptrs) * size

        def mock_free(ptr):
            freed_ptrs.append(ptr)

        mock_spdk.allocate_spdk_memory.side_effect = mock_allocate
        mock_spdk.free_spdk_memory.side_effect = mock_free

        pool = HeaderBufferPool(
            header_size=4096,
            pool_size=3,
            spdk_engine=mock_spdk,
        )

        pool.acquire()
        pool.cleanup()

        assert len(freed_ptrs) == 3
        assert pool.stats()["available"] == 0


class TestSpdkBlockIOBufferRegistration:
    """Tests for SpdkBlockIO buffer-registration tracking."""

    def test_registers_external_and_header_pool_regions(self, tmp_path):
        """A buffer counts as registered when its address lies within an
        external hugepage region or one of the header pool's DMA buffers."""
        fake = _FakeSpdkIoEngine()
        engine = _make_spdk_engine(tmp_path, fake)
        try:
            # External region: [0x100000000, 0x101000000), size=16 MiB.
            engine.register_io_buffers([0x100000000], [0x1000000])
            assert engine.is_buffer_registered(0x100000000) is True
            assert engine.is_buffer_registered(0x100800000) is True
            assert engine.is_buffer_registered(0x100FFFFFF) is True
            assert engine.is_buffer_registered(0x101000000) is False

            # Header pool region: acquire a pooled buffer and check its address.
            buf = engine._acquire_buffer(RAW_BLOCK_CI_HEADER_BYTES)
            ptr = SpdkBlockIO._buffer_ptr(buf)
            assert engine.is_buffer_registered(ptr) is True
            assert engine.is_buffer_registered(0x500000000) is False

            # Fresh DMA region: a buffer larger than the pooled header size is
            # freshly DMA-allocated and must count as registered until released.
            size = engine._header_buffer_size + RAW_BLOCK_CI_BLOCK_ALIGN
            buf = engine._acquire_buffer(size)
            fresh_ptr = SpdkBlockIO._buffer_ptr(buf)
            assert engine.is_buffer_registered(fresh_ptr) is True
            assert engine.is_buffer_registered(fresh_ptr + 1) is True

            engine._release_buffer(buf)
            assert engine.is_buffer_registered(fresh_ptr) is False
        finally:
            engine.close()

    def test_capacity_bytes_reports_device_size(self, tmp_path):
        """capacity_bytes returns the NVMe device size reported by SPDK."""
        fake = _FakeSpdkIoEngine(device_size=0x40000000)
        engine = _make_spdk_engine(tmp_path, fake)
        try:
            assert engine.supports_buffer_registration() is True
            assert engine.capacity_bytes() == 0x40000000
        finally:
            engine.close()


class TestSpdkBlockIOReadWritePath:
    """Tests for the SpdkBlockIO batched write/read buffer paths."""

    @staticmethod
    def _register_buffer(engine: SpdkBlockIO, buf: bytearray) -> int:
        """Register ``buf``'s address so the zero-copy registration check passes."""
        ptr = ctypes.addressof((ctypes.c_ubyte * len(buf)).from_buffer(buf))
        engine.register_io_buffers([ptr], [len(buf)])
        return ptr

    def test_write_buffers_submits_registered_buffers(self, tmp_path):
        """A successful write submits offsets/total_lens and waits for the batch."""
        fake = _FakeSpdkIoEngine(submit_rc=0, wait_status=0)
        engine = _make_spdk_engine(tmp_path, fake)
        try:
            buf = bytearray(bytes([1]) * 4096)
            ptr = ctypes.addressof((ctypes.c_ubyte * len(buf)).from_buffer(buf))
            engine.register_io_buffers([ptr], [len(buf)])

            engine.write_buffers([0x1000], [buf], [4096], [4096])

            assert len(fake.batch_io_submit_calls) == 1
            offsets, total_lens, buf_ptrs, count, op = fake.batch_io_submit_calls[0]
            assert offsets == [0x1000]
            assert total_lens == [4096]
            assert buf_ptrs == [
                ctypes.addressof((ctypes.c_ubyte * 4096).from_buffer(buf))
            ]
            assert count == 1
            assert op == IO_WRITE
            assert fake.wait_batch_calls == [0xABCDEF]
        finally:
            engine.close()

    def test_write_buffers_rejects_unregistered_buffer(self, tmp_path):
        """A buffer that is not registered with SPDK is rejected."""
        fake = _FakeSpdkIoEngine()
        engine = _make_spdk_engine(tmp_path, fake)
        try:
            unregistered = bytearray(bytes([2]) * 4096)
            with pytest.raises(RuntimeError, match="not registered with SPDK"):
                engine.write_buffers([0x1000], [unregistered], [4096], [4096])
        finally:
            engine.close()

    def test_write_buffers_submission_failure(self, tmp_path):
        """A non-zero submit return code is surfaced as an error."""
        fake = _FakeSpdkIoEngine(submit_rc=1, wait_status=0)
        engine = _make_spdk_engine(tmp_path, fake)
        try:
            buf = bytearray(bytes([1]) * 4096)
            self._register_buffer(engine, buf)
            with pytest.raises(
                RuntimeError, match="SPDK batched write submission failed"
            ):
                engine.write_buffers([0x1000], [buf], [4096], [4096])
            assert fake.wait_batch_calls == []
        finally:
            engine.close()

    def test_write_buffers_wait_failure(self, tmp_path):
        """A non-zero wait status is surfaced as an error."""
        fake = _FakeSpdkIoEngine(submit_rc=0, wait_status=-1)
        engine = _make_spdk_engine(tmp_path, fake)
        try:
            buf = bytearray(bytes([1]) * 4096)
            self._register_buffer(engine, buf)
            with pytest.raises(
                RuntimeError, match="SPDK write failed for batch_id=11259375"
            ):
                engine.write_buffers([0x1000], [buf], [4096], [4096])
        finally:
            engine.close()

    def test_read_buffers_submits_registered_buffers(self, tmp_path):
        """A successful read submits offsets/total_lens and waits for the batch."""
        fake = _FakeSpdkIoEngine(submit_rc=0, wait_status=0)
        engine = _make_spdk_engine(tmp_path, fake)
        try:
            buf = bytearray(bytes([0]) * 4096)
            self._register_buffer(engine, buf)

            result = engine.read_buffers([0x1000], [buf], [4096], [4096])

            assert result == [True]
            assert len(fake.batch_io_submit_calls) == 1
            offsets, total_lens, buf_ptrs, count, op = fake.batch_io_submit_calls[0]
            assert offsets == [0x1000]
            assert total_lens == [4096]
            assert count == 1
            assert op == IO_READ
            assert fake.wait_batch_calls == [0xABCDEF]
        finally:
            engine.close()

    def test_read_buffers_rejects_short_buffer(self, tmp_path):
        """An output buffer shorter than the payload is rejected."""
        fake = _FakeSpdkIoEngine()
        engine = _make_spdk_engine(tmp_path, fake)
        try:
            buf = bytearray(bytes([0]) * 1024)
            self._register_buffer(engine, buf)
            with pytest.raises(
                ValueError, match="output buffer shorter than payload_len"
            ):
                engine.read_buffers([0x1000], [buf], [4096], [4096])
            assert fake.batch_io_submit_calls == []
        finally:
            engine.close()

    def test_read_buffers_accepts_unrecovered_reads_kwarg(self, tmp_path):
        """read_buffers exposes the unrecovered_reads output channel like the
        io_uring engines so the core's quarantine plumbing can call it."""
        fake = _FakeSpdkIoEngine(submit_rc=0, wait_status=0)
        engine = _make_spdk_engine(tmp_path, fake)
        try:
            buf = bytearray(bytes([0]) * 4096)
            self._register_buffer(engine, buf)

            unrecovered: dict[int, str] = {}
            result = engine.read_buffers(
                [0x1000], [buf], [4096], [4096], unrecovered_reads=unrecovered
            )

            assert result == [True]
            assert unrecovered == {}
        finally:
            engine.close()

    def test_read_buffers_batch_failure_leaves_unrecovered_reads_empty(self, tmp_path):
        """A batch-level failure maps the whole batch to failures and leaves
        unrecovered_reads empty: SPDK reports completion per batch, so no single
        index can be quarantined (parity with the io_uring general-failure path)."""
        fake = _FakeSpdkIoEngine(submit_rc=0, wait_status=-1)
        engine = _make_spdk_engine(tmp_path, fake)
        try:
            buf = bytearray(bytes([0]) * 4096)
            self._register_buffer(engine, buf)

            unrecovered: dict[int, str] = {}
            with pytest.raises(RuntimeError):
                engine.read_buffers(
                    [0x1000], [buf], [4096], [4096], unrecovered_reads=unrecovered
                )

            assert unrecovered == {}
        finally:
            engine.close()

    def test_write_buffers_partial_sector_is_bounced(self, tmp_path):
        """An unaligned write is forwarded verbatim and bounced in the native
        layer.

        Python hands the exact ``total_lens`` (4097 here, not the aligned 8192)
        to the FFI without rounding. The native layer splits it into an aligned
        4096-byte head served straight from the caller's buffer and a 1-byte
        tail that is pre-filled into an owned, sector-sized bounce and
        zero-padded, so the device only ever sees whole-sector, caller-owned
        data. Python therefore submits the unaligned count unchanged and the
        write succeeds.
        """
        fake = _FakeSpdkIoEngine(submit_rc=0, wait_status=0)
        engine = _make_spdk_engine(tmp_path, fake)
        try:
            buf = bytearray(bytes([1]) * 4097)
            ptr = self._register_buffer(engine, buf)

            engine.write_buffers([0x1000], [buf], [4097], [4097])

            assert len(fake.batch_io_submit_calls) == 1
            offsets, total_lens, buf_ptrs, count, op = fake.batch_io_submit_calls[0]
            assert offsets == [0x1000]
            assert total_lens == [4097]
            assert buf_ptrs == [ptr]
            assert count == 1
            assert op == IO_WRITE
            assert len(fake.wait_batch_calls) == 1
        finally:
            engine.close()

    def test_read_buffers_partial_sector_preserves_adjacent_guard_byte(self, tmp_path):
        """A partial-sector read never touches bytes past the requested region.

        Python hands the exact 4097-byte count to the FFI. The native engine
        splits it into an aligned 4096-byte head read (DMA straight into the
        caller buffer) and a bounced 1-byte tail read (whole-sector DMA into an
        owned bounce, copying back only the requested tail bytes). The guard
        byte at index 4097 is therefore never overwritten.
        """
        fake = _FakeSpdkIoEngine(submit_rc=0, wait_status=0)
        engine = _make_spdk_engine(tmp_path, fake)
        try:
            payload_bytes = 4097
            # Buffer spans the requested region plus one adjacent guard byte.
            buf = bytearray(bytes([0xCC]) * (payload_bytes + 1))
            self._register_buffer(engine, buf)

            result = engine.read_buffers(
                [0x1000], [buf], [payload_bytes], [payload_bytes]
            )

            assert result == [True]
            assert len(fake.batch_io_submit_calls) == 1
            offsets, total_lens, buf_ptrs, count, op = fake.batch_io_submit_calls[0]
            assert offsets == [0x1000]
            assert total_lens == [payload_bytes]
            assert count == 1
            assert op == IO_READ
            # The adjacent guard byte past the 4097-byte region is never
            # overwritten by the partial-sector read.
            assert bytes(buf[payload_bytes:]) == bytes([0xCC])
        finally:
            engine.close()


class TestSpdkBlockIOWorkerError:
    """Tests for SpdkBlockIO.worker_error terminal-failure propagation.

    ``worker_error`` reports a *submission-path* failure, mirroring the io_uring
    backend: a nonzero ``batch_io_submit`` return (``submit_rc != 0``) means the
    controller is failed or the device is unreachable (the engine has no reset
    path), so the engine becomes terminal. A nonzero ``wait_batch`` return is a
    *completion*-phase outcome (typically a per-command NVMe error on a
    still-usable controller) and must NOT mark the engine terminal.
    """

    @staticmethod
    def _register_buffer(engine: SpdkBlockIO, buf: bytearray) -> None:
        """Register ``buf``'s address so the zero-copy registration check passes."""
        ptr = ctypes.addressof((ctypes.c_ubyte * len(buf)).from_buffer(buf))
        engine.register_io_buffers([ptr], [len(buf)])

    def test_worker_error_none_when_healthy(self, tmp_path):
        """A healthy engine reports no worker error and passes raise_if_failed."""
        fake = _FakeSpdkIoEngine(submit_rc=0, wait_status=0)
        engine = _make_spdk_engine(tmp_path, fake)
        try:
            assert engine.worker_error() is None
            engine.raise_if_failed()  # must not raise
            # A successful write leaves the engine healthy.
            buf = bytearray(bytes([1]) * 4096)
            self._register_buffer(engine, buf)
            engine.write_buffers([0x1000], [buf], [4096], [4096])
            assert engine.worker_error() is None
        finally:
            engine.close()

    def test_submit_failure_is_terminal(self, tmp_path):
        """A failed batch_io_submit (submit_rc != 0) marks the engine terminal."""
        fake = _FakeSpdkIoEngine(submit_rc=1, wait_status=0)
        engine = _make_spdk_engine(tmp_path, fake)
        try:
            buf = bytearray(bytes([1]) * 4096)
            self._register_buffer(engine, buf)
            with pytest.raises(
                RuntimeError, match="SPDK batched write submission failed"
            ):
                engine.write_buffers([0x1000], [buf], [4096], [4096])
            assert engine.worker_error() is not None
            assert "write submission failed" in engine.worker_error()
            with pytest.raises(RuntimeError, match="submission failed"):
                engine.raise_if_failed()
        finally:
            engine.close()

    def test_read_submit_failure_is_terminal(self, tmp_path):
        """A failed read submission (submit_rc != 0) also marks the engine terminal."""
        fake = _FakeSpdkIoEngine(submit_rc=1, wait_status=0)
        engine = _make_spdk_engine(tmp_path, fake)
        try:
            buf = bytearray(bytes([0]) * 4096)
            self._register_buffer(engine, buf)
            with pytest.raises(
                RuntimeError, match="SPDK batched read submission failed"
            ):
                engine.read_buffers([0x1000], [buf], [4096], [4096])
            assert "read submission failed" in engine.worker_error()
        finally:
            engine.close()

    def test_wait_failure_is_not_terminal(self, tmp_path):
        """A per-command completion error does not mark the engine terminal.

        ``wait_batch`` returning -1 on a successful submit is a completion-phase
        outcome (controller still usable), so worker_error stays None.
        """
        fake = _FakeSpdkIoEngine(submit_rc=0, wait_status=-1)
        engine = _make_spdk_engine(tmp_path, fake)
        try:
            buf = bytearray(bytes([1]) * 4096)
            self._register_buffer(engine, buf)
            with pytest.raises(RuntimeError, match="SPDK write failed"):
                engine.write_buffers([0x1000], [buf], [4096], [4096])
            assert engine.worker_error() is None
            engine.raise_if_failed()  # engine still considered usable
        finally:
            engine.close()

    def test_reader_wait_failure_is_not_terminal(self, tmp_path):
        """A failed read batch on a healthy controller keeps the engine healthy."""
        fake = _FakeSpdkIoEngine(submit_rc=0, wait_status=-1)
        engine = _make_spdk_engine(tmp_path, fake)
        try:
            buf = bytearray(bytes([0]) * 4096)
            self._register_buffer(engine, buf)
            with pytest.raises(RuntimeError, match="SPDK read failed"):
                engine.read_buffers([0x1000], [buf], [4096], [4096])
            assert engine.worker_error() is None
        finally:
            engine.close()

    def test_worker_error_none_before_and_after_close(self, tmp_path):
        """A cleanly closed healthy engine reports no worker error."""
        fake = _FakeSpdkIoEngine(submit_rc=0, wait_status=0)
        engine = _make_spdk_engine(tmp_path, fake)
        assert engine.worker_error() is None
        engine.close()
        assert engine.worker_error() is None


class TestSpdkBlockIOReadBatchKeys:
    """Tests for SpdkBlockIO.read_batch_keys."""

    def test_read_batch_keys_uses_default_when_depth_unknown(self, tmp_path):
        """With no reported max I/O depth, batching uses the default size."""
        fake = _FakeSpdkIoEngine()
        engine = _make_spdk_engine(tmp_path, fake)
        try:
            assert engine.read_batch_keys() == _DEFAULT_SPDK_READ_BATCH_KEYS
            assert _DEFAULT_SPDK_READ_BATCH_KEYS <= _MAX_SPDK_READ_BATCH_KEYS_CAP
        finally:
            engine.close()


@requires_rust_raw_block_io
class TestRecoveryHeaderDispatch:
    """Tests for slot-header recovery dispatch to the batched read path.

    These verify that ``RawBlockCore._read_slot_headers`` routes SPDK reads to
    the shared batched path, submits one read per header through the engine and
    decodes them, falling back to serial reads on failure so no header is lost.
    """

    def _make_spdk_core(self, tmp_path):
        """Build a core configured for SPDK with an injected fake engine.

        The core is configured with ``io_engine='spdk'`` so recovery dispatch
        routes through the shared batched read path, and the real engine is
        replaced by an injected fake-FFI-backed :class:`SpdkBlockIO`.
        """
        config = _make_posix_config(tmp_path)
        core = RawBlockCore(config)
        core.io_engine = "spdk"
        fake = _FakeSpdkIoEngine(submit_rc=0, wait_status=0)
        engine = _make_spdk_engine(tmp_path, fake)
        core._io_engine = engine
        return core, engine, fake

    def test_batched_reads_decode_headers(self, tmp_path):
        """The batched spdk path submits one read per header and decodes them."""
        core, _engine, fake = self._make_spdk_core(tmp_path)
        try:
            offsets = [0x1000, 0x2000, 0x3000]
            headers = core._read_slot_headers(offsets)
            assert len(fake.batch_io_submit_calls) == 1
            offs, lens, _ptrs, count, op = fake.batch_io_submit_calls[0]
            assert offs == offsets
            assert lens == [RAW_BLOCK_CI_HEADER_BYTES] * 3
            assert count == 3
            assert op == IO_READ
            assert len(headers) == 3
            assert [identity for identity, _ in headers] == [0, 1, 2]
        finally:
            core.close()

    def test_batched_falls_back_to_serial_on_failure(self, tmp_path):
        """A failed batch falls back to serial per-slot reads (no data loss)."""
        core, _engine, _fake = self._make_spdk_core(tmp_path)
        fake_fail = _FakeSpdkIoEngine(submit_rc=0, wait_status=-1)
        core._io_engine = _make_spdk_engine(tmp_path, fake_fail)
        try:
            serial = MagicMock(return_value=(7, 7))
            with patch.object(core, "_read_slot_header", serial):
                headers = core._read_slot_headers([0x1000, 0x2000])
            called_offsets = {c.args[0] for c in serial.call_args_list}
            assert called_offsets == {0x1000, 0x2000}
            assert all(header == (7, 7) for header in headers)
        finally:
            core.close()

    def test_single_offset_still_decodes(self, tmp_path):
        """A single offset is read and decoded through the serial dispatch path."""
        core, _engine, _fake = self._make_spdk_core(tmp_path)
        try:
            headers = core._read_slot_headers([0x1000])
            assert headers == [(0, RAW_BLOCK_CI_HEADER_BYTES)]
        finally:
            core.close()


class TestSpdkSubmitChunking:
    """Verify SPDK writes are chunked so no single command exceeds the device
    child-command limit (SPDK ENOMEM -> EINVAL)."""

    @staticmethod
    def _chunk_bytes(
        *, max_io_depth=1024, max_transfer_size=131072, concurrency_factor=2
    ):
        """Resolve the per-call submit bound via the pure helper."""
        return spdk_max_chunk_bytes(max_io_depth, max_transfer_size, concurrency_factor)

    def test_chunk_bytes_bound_matches_reported_device(self):
        """The reported device bound (mdts=128 KiB, depth=1024, factor=2) is 64 MiB."""
        assert self._chunk_bytes() == 64 * 1024 * 1024

    def test_factor_one_uses_full_queue_depth(self):
        """A factor of 1 sizes each call to the full queue depth."""
        assert self._chunk_bytes(concurrency_factor=1) == 128 * 1024 * 1024

    def test_large_write_is_chunked_per_device_bound(self, tmp_path):
        """A write larger than the bound splits into same-buffer sub-writes."""
        fake = _FakeSpdkIoEngine(max_io_depth=8, max_transfer_size=65536)
        engine = _make_spdk_engine(tmp_path, fake)
        try:
            # Bound = 8/2 * 64 KiB = 256 KiB; a 1 MiB payload -> 4 equal chunks.
            total = 4 * 256 * 1024
            buf = bytearray(total)
            ptr = ctypes.addressof((ctypes.c_ubyte * len(buf)).from_buffer(buf))
            engine.register_io_buffers([ptr], [len(buf)])

            engine.write_buffers([0], [buf], [total], [total])

            assert len(fake.batch_io_submit_calls) == 1
            offsets, total_lens, buf_ptrs, count, op = fake.batch_io_submit_calls[0]
            assert op == IO_WRITE
            assert count == 4
            assert total_lens == [256 * 1024] * 4
            assert sum(total_lens) == total
            assert offsets == [i * 256 * 1024 for i in range(4)]
            assert buf_ptrs == [ptr + i * 256 * 1024 for i in range(4)]
        finally:
            engine.close()

    def test_small_write_is_not_chunked(self, tmp_path):
        """A write below the bound is submitted as a single command."""
        fake = _FakeSpdkIoEngine(max_io_depth=8, max_transfer_size=65536)
        engine = _make_spdk_engine(tmp_path, fake)
        try:
            buf = bytearray(bytes([1]) * 4096)
            ptr = ctypes.addressof((ctypes.c_ubyte * len(buf)).from_buffer(buf))
            engine.register_io_buffers([ptr], [len(buf)])

            engine.write_buffers([0x1000], [buf], [4096], [4096])

            assert len(fake.batch_io_submit_calls) == 1
            _, _, _, count, op = fake.batch_io_submit_calls[0]
            assert count == 1
            assert op == IO_WRITE
        finally:
            engine.close()

    def test_concurrency_factor_scales_the_bound(self, tmp_path, monkeypatch):
        """The concurrency factor scales the per-call bound."""
        monkeypatch.setattr(spdk_io_engine, "_SPDK_IO_CONCURRENCY_FACTOR", 1)
        engine = _make_spdk_engine(
            tmp_path, _FakeSpdkIoEngine(max_io_depth=8, max_transfer_size=65536)
        )
        try:
            # factor=1 doubles the bound from 256 KiB to 512 KiB (8 * 64 KiB).
            assert engine.max_data_transfer_size == 512 * 1024
        finally:
            engine.close()
        monkeypatch.setattr(
            spdk_io_engine, "_SPDK_IO_CONCURRENCY_FACTOR", _SPDK_IO_CONCURRENCY_FACTOR
        )


class TestSpdkRegionLookupAndBufferPtr:
    """Tests for indexed DMA region membership, pool concurrency, and
    ``_buffer_ptr`` across buffer types."""

    def test_header_pool_contains_ptr_boundaries_growth_and_cleanup(self):
        """contains_ptr matches exact base, interior, and boundary addresses
        across initial allocation, dynamic growth, and cleanup."""
        mock_spdk = MagicMock()
        allocated: list[int] = []

        def mock_allocate(size, align, numa_id=-1):
            ptr = 0x200000000 + len(allocated) * size
            allocated.append(ptr)
            return ptr

        mock_spdk.allocate_spdk_memory.side_effect = mock_allocate
        mock_spdk.free_spdk_memory.return_value = None

        pool = HeaderBufferPool(header_size=4096, pool_size=3, spdk_engine=mock_spdk)
        try:
            assert pool.contains_ptr(allocated[0] - 1) is False
            assert pool.contains_ptr(allocated[-1] + 4096) is False
            for ptr in allocated:
                assert pool.contains_ptr(ptr) is True
                assert pool.contains_ptr(ptr + 2048) is True
                assert pool.contains_ptr(ptr + 4095) is True

            # Grow past initial pool_size and verify newly allocated region.
            acquired = [pool.acquire() for _ in range(5)]
            new_ptr = allocated[-1]
            assert pool.contains_ptr(new_ptr) is True
            assert pool.contains_ptr(new_ptr + 100) is True
            assert pool.contains_ptr(new_ptr + 4096) is False
            for buf in acquired:
                pool.release(buf)
        finally:
            pool.cleanup()

        for ptr in allocated:
            assert pool.contains_ptr(ptr) is False

    def test_header_pool_concurrent_acquire_release_and_contains(self):
        """Concurrent acquire, release, and contains_ptr preserve pool stats."""
        mock_spdk = MagicMock()
        lock = threading.Lock()
        allocated: list[int] = []

        def mock_allocate(size, align, numa_id=-1):
            with lock:
                ptr = 0x300000000 + len(allocated) * size
                allocated.append(ptr)
                return ptr

        mock_spdk.allocate_spdk_memory.side_effect = mock_allocate
        mock_spdk.free_spdk_memory.return_value = None

        pool = HeaderBufferPool(header_size=4096, pool_size=8, spdk_engine=mock_spdk)
        errors: list[BaseException] = []

        def worker() -> None:
            try:
                for _ in range(40):
                    bufs = [pool.acquire() for _ in range(4)]
                    for buf in bufs:
                        ptr = SpdkBlockIO._buffer_ptr(buf)
                        assert pool.contains_ptr(ptr)
                        assert pool.contains_ptr(ptr + 1)
                    for buf in bufs:
                        pool.release(buf)
            except BaseException as exc:
                errors.append(exc)

        try:
            threads = [threading.Thread(target=worker) for _ in range(4)]
            for t in threads:
                t.start()
            for t in threads:
                t.join()
            assert not errors
            stats = pool.stats()
            assert stats["in_use"] == 0
            assert stats["available"] == stats["total"]
            assert stats["total"] == len(allocated)
        finally:
            pool.cleanup()

    def test_is_buffer_registered_overlapping_and_fresh_dma_fuzz(self, tmp_path):
        """Indexed membership matches linear scan across overlapping external
        regions, pooled buffers, and out-of-order fresh DMA lifecycles."""
        mock_spdk = MagicMock()
        allocated_ptrs: list[int] = []

        def mock_allocate(size, align, numa_id=-1):
            ptr = 0x400000000 + len(allocated_ptrs) * 0x100000
            allocated_ptrs.append(ptr)
            return ptr

        mock_spdk.allocate_spdk_memory.side_effect = mock_allocate
        mock_spdk.free_spdk_memory.return_value = None
        mock_spdk.register_external_memory.return_value = 0
        mock_spdk.get_device_size.return_value = 0x40000000
        mock_spdk.get_max_io_depth.return_value = 0
        mock_spdk.get_max_transfer_size.return_value = 0

        engine = SpdkBlockIO(
            transport_type="tcp",
            target_ip="127.0.0.1",
            target_port="4420",
            target_nqn="nqn.2016-06.io.spdk:cnode1",
            block_align=RAW_BLOCK_CI_BLOCK_ALIGN,
            header_bytes=RAW_BLOCK_CI_HEADER_BYTES,
            header_pool_size=4,
            spdk_ffi=mock_spdk,
        )
        pooled_size = engine._header_buffer_size
        pooled_ptrs = list(allocated_ptrs)
        try:
            # Deliberately overlapping external regions to exercise fallback path.
            regions = [
                (0x100000000, 0x10000),
                (0x100004000, 0x2000),  # nested inside first
                (0x100008000, 0x10000),  # overlaps first, extends further
                (0x200000000, 0x4000),
            ]
            engine.register_io_buffers(
                [start for start, _ in regions], [size for _, size in regions]
            )

            pooled = engine._acquire_buffer(RAW_BLOCK_CI_HEADER_BYTES)
            pooled_ptr = SpdkBlockIO._buffer_ptr(pooled)
            fresh_size = pooled_size + 4096
            fresh_bufs = [engine._acquire_buffer(fresh_size) for _ in range(8)]
            fresh_ptrs = [SpdkBlockIO._buffer_ptr(b) for b in fresh_bufs]

            rng = random.Random(12345)
            probes = [
                0x0FFF_FFFF,
                0x100000000,
                0x10000FFFF,
                0x100010000,
                0x100010001,
                0x200000000,
                0x200003FFF,
                0x200004000,
                pooled_ptr,
                pooled_ptr + pooled_size - 1,
                pooled_ptr + pooled_size,
            ]
            bases = [0x100000000, 0x200000000, fresh_ptrs[0], 0x900000000]
            for _ in range(200):
                base = rng.choice(bases)
                probes.append(base + rng.randint(-8192, 0x20000))

            def _expected(ptr: int) -> bool:
                if any(s <= ptr < s + sz for s, sz in regions):
                    return True
                if any(pp <= ptr < pp + pooled_size for pp in pooled_ptrs):
                    return True
                if any(fp <= ptr < fp + fresh_size for fp in fresh_ptrs):
                    return True
                return False

            for p in probes:
                assert engine.is_buffer_registered(p) is _expected(p)

            # Release out of order (middle, first, last) and re-verify.
            for idx in (4, 0, 7, 2, 5, 1, 6, 3):
                engine._release_buffer(fresh_bufs[idx])
            for fp in fresh_ptrs:
                assert engine.is_buffer_registered(fp) is False
                assert engine.is_buffer_registered(fp + fresh_size - 1) is False

            engine._release_buffer(pooled)
            # Pooled buffers remain registered with the pool until close.
            assert engine.is_buffer_registered(pooled_ptr) is True
        finally:
            engine.close()

    def test_buffer_ptr_buffer_types(self):
        """_buffer_ptr returns exact base address for ctypes, bytearray, and
        memoryview buffers (including empty and sliced views) and 0 otherwise."""
        c_arr = (ctypes.c_ubyte * 64)()
        assert SpdkBlockIO._buffer_ptr(c_arr) == ctypes.addressof(c_arr)

        empty_ba = bytearray(0)
        assert SpdkBlockIO._buffer_ptr(empty_ba) == ctypes.addressof(
            (ctypes.c_ubyte * 0).from_buffer(empty_ba)
        )

        ba = bytearray(128)
        expected_ba = ctypes.addressof((ctypes.c_ubyte * 128).from_buffer(ba))
        assert SpdkBlockIO._buffer_ptr(ba) == expected_ba

        mv = memoryview(ba)[32:96]
        expected_mv = ctypes.addressof((ctypes.c_ubyte * 64).from_buffer(mv))
        assert SpdkBlockIO._buffer_ptr(mv) == expected_mv

        assert SpdkBlockIO._buffer_ptr(b"immutable") == 0
        assert SpdkBlockIO._buffer_ptr(object()) == 0
