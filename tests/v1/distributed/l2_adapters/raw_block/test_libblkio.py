# SPDX-License-Identifier: Apache-2.0
"""
Tests for the raw-block ``io_engine='libblkio'`` path.

Coverage levels:

0. **Config plumbing** -- ``blkio_driver`` flows from the MP adapter config
   through ``RawBlockCore`` into ``RawBlockDevice``. Uses a fake device, so it
   always runs.

1. **Device smoke tests** -- ``RawBlockDevice(io_engine='libblkio')`` open,
   pwrite/pread roundtrip, close, error handling, and concurrent access on a
   sparse temp file.

2. **RawBlockCore integration** -- put/load roundtrip and checkpoint recovery
   through ``RawBlockCore`` with ``io_engine='libblkio'``.

3. **O_DIRECT on a block device** -- alignment-sensitive paths. Requires root
   (loopback) or a device via ``LMCACHE_BLKIO_TEST_DEVICE``.

4. **Throughput benchmarks** (pytest-benchmark).

Levels 1-4 are skipped when the Rust extension was built without the
``blkio`` cargo feature (``io_engine='libblkio'`` not accepted).
"""

# Future
from __future__ import annotations

# Standard
from dataclasses import replace
from pathlib import Path
from typing import Any, Callable
import os
import subprocess
import sys
import tempfile
import threading
import types

# Third Party
import pytest

# First Party
from lmcache.v1.distributed.l2_adapters.raw_block import (
    DEFAULT_BLKIO_DRIVER,
    LibblkioBlockIOConfig,
    RawBlockCore,
    encode_object_key,
)
from lmcache.v1.distributed.l2_adapters.raw_block.io_engine import (
    LibblkioBlockIO,
    PosixBlockIOConfig,
    make_raw_block_io,
    normalize_raw_block_io_engine,
)
from lmcache.v1.distributed.l2_adapters.raw_block_l2_adapter import (
    RawBlockL2AdapterConfig,
)
from tests.v1.distributed.l2_adapters.raw_block.test_utils import (
    make_empty_memory_obj,
    make_memory_obj,
    make_object_key,
    make_raw_block_core_config,
    memory_obj_bytes,
)

# ---------------------------------------------------------------------------
# Availability checks
# ---------------------------------------------------------------------------


def _has_blkio_feature() -> bool:
    """Check if the Rust extension was built with the ``blkio`` feature.

    Creates a tiny temp file and attempts to open it with
    ``io_engine='libblkio'``.  Returns ``True`` when the engine is
    accepted, ``False`` if the extension rejects the engine name or is
    not installed.
    """
    try:
        # Third Party
        from lmcache_rust_raw_block_io import RawBlockDevice  # noqa: F401

        with tempfile.NamedTemporaryFile(suffix=".blkio_probe") as f:
            f.truncate(4096)
            f.flush()
            dev = RawBlockDevice(f.name, writable=False, io_engine="libblkio")
            dev.close()
        return True
    except (ImportError, ValueError, RuntimeError, OSError):
        return False


requires_blkio = pytest.mark.skipif(
    not _has_blkio_feature(),
    reason="Rust blkio feature not enabled (io_engine='libblkio' not accepted)",
)

_BLOCK_SIZE = 4096
_DEVICE_SIZE_BYTES = 64 * 1024 * 1024  # 64 MB


# ---------------------------------------------------------------------------
# Device provisioning helpers
# ---------------------------------------------------------------------------


class _LoopDevice:
    """RAII wrapper around a losetup-backed loopback device."""

    def __init__(self, size_bytes: int):
        self._tmp = tempfile.NamedTemporaryFile(
            suffix=".blkio_blkdev_test", delete=False
        )
        self._tmp.truncate(size_bytes)
        self._tmp.close()
        self._loop_path: str | None = None

        try:
            result = subprocess.run(
                ["losetup", "-f", "--show", self._tmp.name],
                capture_output=True,
                text=True,
                timeout=5,
            )
            if result.returncode == 0:
                self._loop_path = result.stdout.strip()
        except Exception:
            pass

    @property
    def path(self) -> str | None:
        return self._loop_path

    def close(self) -> None:
        if self._loop_path:
            try:
                subprocess.run(
                    ["losetup", "-d", self._loop_path],
                    capture_output=True,
                    timeout=5,
                )
            except Exception:
                pass
            self._loop_path = None
        try:
            os.unlink(self._tmp.name)
        except FileNotFoundError:
            pass


def _resolve_odirect_device() -> tuple[str, Callable[[], None]] | None:
    """Try to get a device that supports O_DIRECT.

    Returns:
        ``(device_path, cleanup_callable)`` or ``None`` if unavailable.
    """
    # 1. Explicit env var
    env_dev = os.environ.get("LMCACHE_BLKIO_TEST_DEVICE")
    if env_dev:
        return env_dev, lambda: None

    # 2. Loopback (requires root)
    if os.geteuid() == 0:
        loop = _LoopDevice(_DEVICE_SIZE_BYTES)
        if loop.path:
            return loop.path, loop.close

    return None


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def temp_device_file():
    """Provide a sparse temp file usable as a device path (no O_DIRECT)."""
    with tempfile.TemporaryDirectory() as td:
        dev_path = os.path.join(td, "dev.bin")
        with open(dev_path, "wb") as f:
            f.truncate(_DEVICE_SIZE_BYTES)
        yield dev_path


@pytest.fixture
def odirect_device():
    """Provide a block device that supports O_DIRECT, or skip the test."""
    result = _resolve_odirect_device()
    if result is None:
        pytest.skip(
            "No O_DIRECT-capable device available "
            "(set LMCACHE_BLKIO_TEST_DEVICE or run as root for loopback)"
        )
    path, cleanup = result
    try:
        yield path
    finally:
        cleanup()


# ---------------------------------------------------------------------------
# Level 0: blkio_driver config plumbing (fake device, always runs)
# ---------------------------------------------------------------------------


class _FakeRawBlockDevice:
    """Minimal stand-in for ``RawBlockDevice`` that records constructor kwargs."""

    def __init__(self, calls: list[dict[str, Any]], path: str, **kwargs: Any):
        calls.append({"path": path, **kwargs})

    def size_bytes(self) -> int:
        return 4 * 1024 * 1024

    def close(self) -> None:
        return None


def _install_fake_device(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    """Replace the Rust extension with a recorder; return the recorded calls."""
    calls: list[dict[str, Any]] = []
    monkeypatch.setitem(
        sys.modules,
        "lmcache_rust_raw_block_io",
        types.SimpleNamespace(
            RawBlockDevice=lambda path, **kw: _FakeRawBlockDevice(calls, path, **kw)
        ),
    )
    return calls


def test_normalize_accepts_libblkio() -> None:
    assert normalize_raw_block_io_engine("libblkio") == "libblkio"
    assert normalize_raw_block_io_engine("LIBBLKIO") == "libblkio"


def test_libblkio_config_defaults_driver() -> None:
    cfg = LibblkioBlockIOConfig(
        device_path="/dev/fake", block_align=4096, io_engine="libblkio"
    )
    assert cfg.blkio_driver == DEFAULT_BLKIO_DRIVER


def test_libblkio_config_rejects_empty_driver() -> None:
    with pytest.raises(ValueError, match="blkio_driver"):
        LibblkioBlockIOConfig(
            device_path="/dev/fake",
            block_align=4096,
            io_engine="libblkio",
            blkio_driver="",
        )


def test_libblkio_config_rejects_other_engine() -> None:
    with pytest.raises(ValueError, match="libblkio"):
        LibblkioBlockIOConfig(
            device_path="/dev/fake", block_align=4096, io_engine="posix"
        )


def test_make_raw_block_io_passes_blkio_driver(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = _install_fake_device(monkeypatch)
    engine = make_raw_block_io(
        LibblkioBlockIOConfig(
            device_path="/dev/fake",
            block_align=4096,
            io_engine="libblkio",
            use_odirect=True,
            blkio_driver="virtio-blk-vhost-user",
        )
    )
    try:
        assert isinstance(engine, LibblkioBlockIO)
        assert engine.max_batch_size == 1
        assert engine.supports_buffer_registration() is False
        assert engine.capacity_bytes() == 4 * 1024 * 1024
        assert len(calls) == 1
        assert calls[0]["io_engine"] == "libblkio"
        assert calls[0]["blkio_driver"] == "virtio-blk-vhost-user"
        assert calls[0]["use_odirect"] is True
        assert calls[0]["use_uring_cmd"] is False
    finally:
        engine.close()


def test_posix_engine_does_not_pass_blkio_driver(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Non-libblkio engines stay compatible with wheels lacking blkio_driver."""
    calls = _install_fake_device(monkeypatch)
    engine = make_raw_block_io(
        PosixBlockIOConfig(device_path="/dev/fake", block_align=4096, io_engine="posix")
    )
    try:
        engine.capacity_bytes()
        assert "blkio_driver" not in calls[0]
    finally:
        engine.close()


def test_adapter_config_blkio_driver_default_and_override() -> None:
    base = {"device_path": "/dev/fake", "slot_bytes": 64 * 1024, "use_odirect": False}

    default_cfg = RawBlockL2AdapterConfig.from_dict({**base, "io_engine": "libblkio"})
    assert default_cfg.io_engine == "libblkio"
    assert default_cfg.to_core_config().blkio_driver == DEFAULT_BLKIO_DRIVER

    cfg = RawBlockL2AdapterConfig.from_dict(
        {**base, "io_engine": "libblkio", "blkio_driver": "virtio-blk-vhost-vdpa"}
    )
    core_cfg = cfg.to_core_config()
    assert core_cfg.io_engine == "libblkio"
    assert core_cfg.blkio_driver == "virtio-blk-vhost-vdpa"


def test_raw_block_core_opens_libblkio_device(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    calls = _install_fake_device(monkeypatch)
    cfg = make_raw_block_core_config(tmp_path / "dev.bin", capacity_bytes=0)
    core = RawBlockCore(
        replace(
            cfg,
            io_engine="libblkio",
            blkio_driver="virtio-blk-vfio-pci",
            load_checkpoint_on_init=False,
        )
    )
    try:
        assert calls and calls[0]["io_engine"] == "libblkio"
        assert calls[0]["blkio_driver"] == "virtio-blk-vfio-pci"
    finally:
        core.close()


# ---------------------------------------------------------------------------
# Level 1: RawBlockDevice(io_engine='libblkio') unit / smoke tests
# ---------------------------------------------------------------------------


@requires_blkio
class TestBlkioBlockDeviceSmoke:
    """Direct tests against ``RawBlockDevice`` with ``io_engine='libblkio'``."""

    def test_open_size_close(self, temp_device_file: str) -> None:
        """Device can be opened, reports correct size, and closes cleanly."""
        # Third Party
        from lmcache_rust_raw_block_io import RawBlockDevice

        dev = RawBlockDevice(
            temp_device_file,
            writable=True,
            use_odirect=False,
            alignment=4096,
            io_engine="libblkio",
        )
        assert dev.size_bytes() == _DEVICE_SIZE_BYTES
        dev.close()

    def test_write_read_roundtrip(self, temp_device_file: str) -> None:
        """Write data, read it back, verify contents match."""
        # Third Party
        from lmcache_rust_raw_block_io import RawBlockDevice

        dev = RawBlockDevice(
            temp_device_file,
            writable=True,
            use_odirect=False,
            alignment=4096,
            io_engine="libblkio",
        )
        try:
            data = bytearray(b"\xab" * _BLOCK_SIZE)
            dev.pwrite_from_buffer(
                0, data, payload_len=_BLOCK_SIZE, total_len=_BLOCK_SIZE
            )

            out = bytearray(_BLOCK_SIZE)
            dev.pread_into(0, out, payload_len=_BLOCK_SIZE, total_len=_BLOCK_SIZE)
            assert out == data
        finally:
            dev.close()

    def test_write_read_with_padding(self, temp_device_file: str) -> None:
        """Write with payload < total_len (zero-padded), read back payload portion."""
        # Third Party
        from lmcache_rust_raw_block_io import RawBlockDevice

        dev = RawBlockDevice(
            temp_device_file,
            writable=True,
            use_odirect=False,
            alignment=4096,
            io_engine="libblkio",
        )
        try:
            payload = b"hello world"
            payload_len = len(payload)
            total_len = _BLOCK_SIZE
            data = bytearray(payload + b"\x00" * (total_len - payload_len))

            dev.pwrite_from_buffer(
                0, data, payload_len=payload_len, total_len=total_len
            )

            out = bytearray(total_len)
            dev.pread_into(0, out, payload_len=payload_len, total_len=total_len)
            assert out[:payload_len] == bytearray(payload)
        finally:
            dev.close()

    def test_distinct_offsets(self, temp_device_file: str) -> None:
        """Writes at different offsets don't interfere."""
        # Third Party
        from lmcache_rust_raw_block_io import RawBlockDevice

        dev = RawBlockDevice(
            temp_device_file,
            writable=True,
            use_odirect=False,
            alignment=4096,
            io_engine="libblkio",
        )
        try:
            pattern_a = bytearray(b"\xaa" * _BLOCK_SIZE)
            pattern_b = bytearray(b"\xbb" * _BLOCK_SIZE)

            dev.pwrite_from_buffer(
                0, pattern_a, payload_len=_BLOCK_SIZE, total_len=_BLOCK_SIZE
            )
            dev.pwrite_from_buffer(
                _BLOCK_SIZE, pattern_b, payload_len=_BLOCK_SIZE, total_len=_BLOCK_SIZE
            )

            out_a = bytearray(_BLOCK_SIZE)
            out_b = bytearray(_BLOCK_SIZE)
            dev.pread_into(0, out_a, payload_len=_BLOCK_SIZE, total_len=_BLOCK_SIZE)
            dev.pread_into(
                _BLOCK_SIZE, out_b, payload_len=_BLOCK_SIZE, total_len=_BLOCK_SIZE
            )

            assert out_a == pattern_a
            assert out_b == pattern_b
        finally:
            dev.close()

    def test_close_is_idempotent(self, temp_device_file: str) -> None:
        """Calling close() twice should not raise."""
        # Third Party
        from lmcache_rust_raw_block_io import RawBlockDevice

        dev = RawBlockDevice(
            temp_device_file,
            writable=True,
            use_odirect=False,
            alignment=4096,
            io_engine="libblkio",
        )
        dev.close()
        dev.close()  # Should not raise

    def test_operations_after_close_raise(self, temp_device_file: str) -> None:
        """I/O after close() should raise RuntimeError."""
        # Third Party
        from lmcache_rust_raw_block_io import RawBlockDevice

        dev = RawBlockDevice(
            temp_device_file,
            writable=True,
            use_odirect=False,
            alignment=4096,
            io_engine="libblkio",
        )
        dev.close()

        with pytest.raises(RuntimeError):
            dev.size_bytes()

        with pytest.raises(RuntimeError):
            dev.pwrite_from_buffer(0, bytearray(4096))

        with pytest.raises(RuntimeError):
            dev.pread_into(0, bytearray(4096), payload_len=4096)

    def test_empty_path_raises(self) -> None:
        """Empty path should raise ValueError."""
        # Third Party
        from lmcache_rust_raw_block_io import RawBlockDevice

        with pytest.raises((ValueError, RuntimeError)):
            RawBlockDevice("", writable=True, io_engine="libblkio")

    def test_invalid_alignment_raises(self, temp_device_file: str) -> None:
        """Non-power-of-two alignment should raise ValueError."""
        # Third Party
        from lmcache_rust_raw_block_io import RawBlockDevice

        with pytest.raises((ValueError, RuntimeError)):
            RawBlockDevice(
                temp_device_file,
                writable=True,
                use_odirect=False,
                alignment=3000,
                io_engine="libblkio",
            )

    def test_large_roundtrip(self, temp_device_file: str) -> None:
        """Write and read back a larger buffer (multiple blocks)."""
        # Third Party
        from lmcache_rust_raw_block_io import RawBlockDevice

        dev = RawBlockDevice(
            temp_device_file,
            writable=True,
            use_odirect=False,
            alignment=4096,
            io_engine="libblkio",
        )
        try:
            size = 16 * _BLOCK_SIZE  # 64 KB
            data = bytearray(os.urandom(size))
            dev.pwrite_from_buffer(0, data, payload_len=size, total_len=size)

            out = bytearray(size)
            dev.pread_into(0, out, payload_len=size, total_len=size)
            assert out == data
        finally:
            dev.close()

    def test_concurrent_threads_roundtrip(self, temp_device_file: str) -> None:
        """Concurrent reads/writes from many threads on one device stay correct.

        ``pwrite_from_buffer`` / ``pread_into`` release the GIL, so threads
        really do overlap inside the libblkio engine.  Each thread owns a
        distinct slot and repeatedly writes then reads back its own pattern.
        """
        # Third Party
        from lmcache_rust_raw_block_io import RawBlockDevice

        num_threads = 8
        iterations = 50
        slot = 4 * _BLOCK_SIZE
        dev = RawBlockDevice(
            temp_device_file,
            writable=True,
            use_odirect=False,
            alignment=4096,
            io_engine="libblkio",
        )
        errors: list[BaseException] = []
        barrier = threading.Barrier(num_threads)

        def worker(idx: int) -> None:
            try:
                offset = idx * slot
                barrier.wait()
                for it in range(iterations):
                    data = bytearray([(idx * 31 + it) & 0xFF]) * slot
                    dev.pwrite_from_buffer(
                        offset, data, payload_len=slot, total_len=slot
                    )
                    out = bytearray(slot)
                    dev.pread_into(offset, out, payload_len=slot, total_len=slot)
                    assert out == data, f"thread {idx} iteration {it} mismatch"
            except BaseException as e:  # noqa: BLE001
                errors.append(e)

        threads = [
            threading.Thread(target=worker, args=(i,)) for i in range(num_threads)
        ]
        try:
            for t in threads:
                t.start()
            for t in threads:
                t.join()
            assert not errors, errors[0]
        finally:
            dev.close()


# ---------------------------------------------------------------------------
# Level 2: RawBlockCore integration with io_engine='libblkio'
# ---------------------------------------------------------------------------


def _make_libblkio_core(
    device_path: str,
    *,
    use_odirect: bool = False,
    capacity_bytes: int = 0,
) -> RawBlockCore:
    """Build a ``RawBlockCore`` backed by the libblkio engine."""
    cfg = make_raw_block_core_config(Path(device_path), capacity_bytes=capacity_bytes)
    return RawBlockCore(replace(cfg, io_engine="libblkio", use_odirect=use_odirect))


def _core_roundtrip(core: RawBlockCore, base_id: int) -> None:
    """Put three payloads of different sizes and load them back."""
    keys = [make_object_key(base_id + i) for i in range(3)]
    specs = [encode_object_key(key) for key in keys]
    payloads = [bytes([i + 1]) * size for i, size in enumerate((1024, 4096, 9000))]

    put = core.put_many(specs, [make_memory_obj(p) for p in payloads])
    assert put.results == [True, True, True]
    encoded = [spec.encoded for spec in specs]
    assert core.exists_many(encoded) == [True, True, True]

    loaded = [make_empty_memory_obj(len(p)) for p in payloads]
    assert core.load_many_into(encoded, loaded) == [True, True, True]
    assert [memory_obj_bytes(obj) for obj in loaded] == payloads


@requires_blkio
class TestBlkioRawBlockCore:
    """``RawBlockCore`` end-to-end with ``io_engine='libblkio'``."""

    def test_put_load_roundtrip(self, temp_device_file: str) -> None:
        core = _make_libblkio_core(temp_device_file)
        try:
            _core_roundtrip(core, base_id=100)
        finally:
            core.close()

    def test_missing_key_not_found(self, temp_device_file: str) -> None:
        core = _make_libblkio_core(temp_device_file)
        try:
            missing = encode_object_key(make_object_key(999)).encoded
            assert core.exists_many([missing]) == [False]
        finally:
            core.close()

    def test_checkpoint_recovery(self, temp_device_file: str) -> None:
        """Data written before close is found after reopening the device."""
        spec = encode_object_key(make_object_key(7777))
        payload = bytes([77]) * 5000

        core = _make_libblkio_core(temp_device_file)
        try:
            assert core.put_many([spec], [make_memory_obj(payload)]).results == [True]
        finally:
            core.close()

        core = _make_libblkio_core(temp_device_file)
        try:
            assert core.exists_many([spec.encoded]) == [True]
            out = make_empty_memory_obj(len(payload))
            assert core.load_many_into([spec.encoded], [out]) == [True]
            assert memory_obj_bytes(out) == payload
        finally:
            core.close()


# ---------------------------------------------------------------------------
# Level 3: O_DIRECT on a real block device / loopback
# ---------------------------------------------------------------------------


@requires_blkio
class TestBlkioBlockDeviceODirect:
    """O_DIRECT tests requiring a real block device or loopback."""

    def test_odirect_write_read_roundtrip(self, odirect_device: str) -> None:
        """O_DIRECT write/read roundtrip on a block device."""
        # Third Party
        from lmcache_rust_raw_block_io import RawBlockDevice

        dev = RawBlockDevice(
            odirect_device,
            writable=True,
            use_odirect=True,
            alignment=4096,
            io_engine="libblkio",
        )
        try:
            data = bytearray(b"\xcd" * _BLOCK_SIZE)
            dev.pwrite_from_buffer(
                0, data, payload_len=_BLOCK_SIZE, total_len=_BLOCK_SIZE
            )

            out = bytearray(_BLOCK_SIZE)
            dev.pread_into(0, out, payload_len=_BLOCK_SIZE, total_len=_BLOCK_SIZE)
            assert out == data
        finally:
            dev.close()

    def test_odirect_large_roundtrip(self, odirect_device: str) -> None:
        """O_DIRECT with a multi-block buffer."""
        # Third Party
        from lmcache_rust_raw_block_io import RawBlockDevice

        dev = RawBlockDevice(
            odirect_device,
            writable=True,
            use_odirect=True,
            alignment=4096,
            io_engine="libblkio",
        )
        try:
            size = 64 * _BLOCK_SIZE  # 256 KB
            data = bytearray(os.urandom(size))
            dev.pwrite_from_buffer(0, data, payload_len=size, total_len=size)

            out = bytearray(size)
            dev.pread_into(0, out, payload_len=size, total_len=size)
            assert out == data
        finally:
            dev.close()

    def test_odirect_with_padding(self, odirect_device: str) -> None:
        """O_DIRECT write with payload + zero-padding, read back payload."""
        # Third Party
        from lmcache_rust_raw_block_io import RawBlockDevice

        dev = RawBlockDevice(
            odirect_device,
            writable=True,
            use_odirect=True,
            alignment=4096,
            io_engine="libblkio",
        )
        try:
            payload = os.urandom(2000)
            payload_len = len(payload)
            total_len = _BLOCK_SIZE  # aligned
            data = bytearray(payload + b"\x00" * (total_len - payload_len))

            dev.pwrite_from_buffer(
                0, data, payload_len=payload_len, total_len=total_len
            )

            out = bytearray(total_len)
            dev.pread_into(0, out, payload_len=payload_len, total_len=total_len)
            assert out[:payload_len] == bytearray(payload)
        finally:
            dev.close()

    def test_odirect_multiple_offsets(self, odirect_device: str) -> None:
        """O_DIRECT writes at aligned offsets are independent."""
        # Third Party
        from lmcache_rust_raw_block_io import RawBlockDevice

        dev = RawBlockDevice(
            odirect_device,
            writable=True,
            use_odirect=True,
            alignment=4096,
            io_engine="libblkio",
        )
        try:
            n = 8
            patterns = [bytearray(bytes([i & 0xFF]) * _BLOCK_SIZE) for i in range(n)]

            for i, pat in enumerate(patterns):
                dev.pwrite_from_buffer(
                    i * _BLOCK_SIZE,
                    pat,
                    payload_len=_BLOCK_SIZE,
                    total_len=_BLOCK_SIZE,
                )

            for i, pat in enumerate(patterns):
                out = bytearray(_BLOCK_SIZE)
                dev.pread_into(
                    i * _BLOCK_SIZE,
                    out,
                    payload_len=_BLOCK_SIZE,
                    total_len=_BLOCK_SIZE,
                )
                assert out == pat, f"Mismatch at offset {i * _BLOCK_SIZE}"
        finally:
            dev.close()


@requires_blkio
class TestBlkioRawBlockCoreODirect:
    """``RawBlockCore`` with O_DIRECT on a real block device."""

    def test_odirect_put_load_roundtrip(self, odirect_device: str) -> None:
        core = _make_libblkio_core(
            odirect_device, use_odirect=True, capacity_bytes=_DEVICE_SIZE_BYTES
        )
        try:
            _core_roundtrip(core, base_id=9000)
        finally:
            core.close()


# ---------------------------------------------------------------------------
# Level 4: Throughput benchmarks (pytest-benchmark)
# ---------------------------------------------------------------------------

_BENCH_SIZES_MB = [1, 4, 16]


def _record_throughput(benchmark: Any, nbytes: int) -> None:
    """Attach mean/peak GB/s to the benchmark's ``extra_info``.

    Args:
        benchmark: The pytest-benchmark fixture after ``benchmark()`` has run.
        nbytes: Number of bytes transferred per iteration.
    """
    gb = nbytes / (1024 * 1024 * 1024)
    mean_s = benchmark.stats["mean"]
    min_s = benchmark.stats["min"]
    benchmark.extra_info["mean_gbps"] = gb / mean_s if mean_s > 0 else 0.0
    benchmark.extra_info["max_gbps"] = gb / min_s if min_s > 0 else 0.0


@requires_blkio
class TestBlkioBenchmarkFile:
    """Throughput benchmarks on a temp file (no O_DIRECT)."""

    @pytest.mark.benchmark(group="blkio_write_file")
    @pytest.mark.parametrize("size_mb", _BENCH_SIZES_MB)
    def test_write_throughput(
        self, benchmark, temp_device_file: str, size_mb: int
    ) -> None:
        """Measure blkio write throughput to a temp file."""
        # Third Party
        from lmcache_rust_raw_block_io import RawBlockDevice

        dev = RawBlockDevice(
            temp_device_file,
            writable=True,
            use_odirect=False,
            alignment=4096,
            io_engine="libblkio",
        )
        nbytes = size_mb * 1024 * 1024
        data = bytearray(os.urandom(nbytes))

        def do_write():
            dev.pwrite_from_buffer(0, data, payload_len=nbytes, total_len=nbytes)

        benchmark.extra_info["size_mb"] = size_mb
        benchmark(do_write)
        _record_throughput(benchmark, nbytes)
        dev.close()

    @pytest.mark.benchmark(group="blkio_read_file")
    @pytest.mark.parametrize("size_mb", _BENCH_SIZES_MB)
    def test_read_throughput(
        self, benchmark, temp_device_file: str, size_mb: int
    ) -> None:
        """Measure blkio read throughput from a temp file."""
        # Third Party
        from lmcache_rust_raw_block_io import RawBlockDevice

        dev = RawBlockDevice(
            temp_device_file,
            writable=True,
            use_odirect=False,
            alignment=4096,
            io_engine="libblkio",
        )
        nbytes = size_mb * 1024 * 1024
        data = bytearray(os.urandom(nbytes))
        dev.pwrite_from_buffer(0, data, payload_len=nbytes, total_len=nbytes)
        out = bytearray(nbytes)

        def do_read():
            dev.pread_into(0, out, payload_len=nbytes, total_len=nbytes)

        benchmark.extra_info["size_mb"] = size_mb
        benchmark(do_read)
        _record_throughput(benchmark, nbytes)
        dev.close()


@requires_blkio
class TestBlkioBenchmarkODirect:
    """Throughput benchmarks with O_DIRECT on a block device."""

    @pytest.mark.benchmark(group="blkio_write_odirect")
    @pytest.mark.parametrize("size_mb", _BENCH_SIZES_MB)
    def test_write_throughput(
        self, benchmark, odirect_device: str, size_mb: int
    ) -> None:
        """Measure blkio O_DIRECT write throughput."""
        # Third Party
        from lmcache_rust_raw_block_io import RawBlockDevice

        dev = RawBlockDevice(
            odirect_device,
            writable=True,
            use_odirect=True,
            alignment=4096,
            io_engine="libblkio",
        )
        nbytes = size_mb * 1024 * 1024
        data = bytearray(os.urandom(nbytes))

        def do_write():
            dev.pwrite_from_buffer(0, data, payload_len=nbytes, total_len=nbytes)

        benchmark.extra_info["size_mb"] = size_mb
        benchmark(do_write)
        _record_throughput(benchmark, nbytes)
        dev.close()

    @pytest.mark.benchmark(group="blkio_read_odirect")
    @pytest.mark.parametrize("size_mb", _BENCH_SIZES_MB)
    def test_read_throughput(
        self, benchmark, odirect_device: str, size_mb: int
    ) -> None:
        """Measure blkio O_DIRECT read throughput."""
        # Third Party
        from lmcache_rust_raw_block_io import RawBlockDevice

        dev = RawBlockDevice(
            odirect_device,
            writable=True,
            use_odirect=True,
            alignment=4096,
            io_engine="libblkio",
        )
        nbytes = size_mb * 1024 * 1024
        data = bytearray(os.urandom(nbytes))
        dev.pwrite_from_buffer(0, data, payload_len=nbytes, total_len=nbytes)
        out = bytearray(nbytes)

        def do_read():
            dev.pread_into(0, out, payload_len=nbytes, total_len=nbytes)

        benchmark.extra_info["size_mb"] = size_mb
        benchmark(do_read)
        _record_throughput(benchmark, nbytes)
        dev.close()
