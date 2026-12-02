# SPDX-License-Identifier: Apache-2.0
"""Phase 0 contract for the raw-block Python extension.

These tests pin the surface Phase 1's move-only split must preserve: constructor
names/defaults, public methods, return shapes and exception classes/messages.
They run against a pre-sized file on CPU and need no raw device.
"""

# Future
from __future__ import annotations

# Standard
from pathlib import Path
import inspect

# Third Party
import pytest

# First Party
from tests.v1.distributed.l2_adapters.raw_block.test_utils import (
    RAW_BLOCK_CI_CAPACITY_BYTES,
    make_raw_block_file,
)

lmcache_rust_raw_block_io = pytest.importorskip("lmcache_rust_raw_block_io")
RawBlockDevice = lmcache_rust_raw_block_io.RawBlockDevice


PUBLIC_METHODS = {
    "batched_read",
    "batched_write",
    "close",
    "fetch_fdp_status",
    "fixed_buffer_status",
    "nvme_lba_shift",
    "nvme_lba_size",
    "nvme_nsid",
    "pread_into",
    "pwrite_from_buffer",
    "read_uring",
    "register_fixed_buffers",
    "size_bytes",
    "wait_iouring",
    "wait_iouring_exceptions",
    "worker_error",
    "write_uring",
}


def _device(path: Path, **overrides):
    kwargs = {
        "writable": True,
        "use_odirect": False,
        "alignment": 4096,
        "io_engine": "posix",
        "iouring_queue_depth": 8,
    }
    kwargs.update(overrides)
    return RawBlockDevice(str(path), **kwargs)


class TestConstructorContract:
    def test_parameter_names_and_defaults(self):
        signature = inspect.signature(RawBlockDevice)
        params = signature.parameters

        assert list(params)[:8] == [
            "path",
            "writable",
            "use_odirect",
            "use_iouring",
            "use_uring_cmd",
            "alignment",
            "io_engine",
            "iouring_queue_depth",
        ]
        assert params["use_odirect"].default is False
        assert params["use_iouring"].default is False
        assert params["use_uring_cmd"].default is False
        assert params["alignment"].default == 4096
        assert params["io_engine"].default is None

    def test_public_methods_are_stable(self):
        methods = {n for n in dir(RawBlockDevice) if not n.startswith("_")}
        assert methods == PUBLIC_METHODS

    def test_missing_path_raises_file_not_found(self, tmp_path):
        with pytest.raises(FileNotFoundError, match="open failed"):
            RawBlockDevice(str(tmp_path / "absent.bin"), writable=True)

    def test_nul_path_is_rejected(self, tmp_path):
        with pytest.raises(ValueError, match="path contains NUL"):
            RawBlockDevice(str(tmp_path / "a\x00b"), writable=True)

    def test_uring_cmd_requires_iouring(self, tmp_path):
        with pytest.raises(ValueError, match="use_uring_cmd requires use_iouring"):
            RawBlockDevice(
                str(make_raw_block_file(tmp_path)),
                writable=True,
                use_uring_cmd=True,
            )

    def test_unknown_io_engine_is_rejected(self, tmp_path):
        with pytest.raises(ValueError, match="io_engine"):
            _device(make_raw_block_file(tmp_path), io_engine="bogus")


class TestDeviceContract:
    def test_size_and_optional_nvme_fields(self, tmp_path):
        dev = _device(make_raw_block_file(tmp_path))
        try:
            assert dev.size_bytes() == RAW_BLOCK_CI_CAPACITY_BYTES
            assert dev.worker_error() is None
            for getter, field in (
                (dev.nvme_nsid, "namespace ID"),
                (dev.nvme_lba_shift, "LBA shift"),
                (dev.nvme_lba_size, "LBA size"),
            ):
                with pytest.raises(RuntimeError, match=field):
                    getter()
        finally:
            dev.close()

    def test_posix_roundtrip_and_exception(self, tmp_path):
        dev = _device(make_raw_block_file(tmp_path))
        try:
            payload = bytearray(b"phase-0-contract")
            out = bytearray(len(payload))
            dev.pwrite_from_buffer(4096, payload, len(payload))
            dev.pread_into(4096, out, len(out))
            assert out == payload

            with pytest.raises(RuntimeError, match="unexpected EOF"):
                dev.pread_into(RAW_BLOCK_CI_CAPACITY_BYTES, bytearray(1), 1)
        finally:
            dev.close()

    def test_close_is_idempotent(self, tmp_path):
        dev = _device(make_raw_block_file(tmp_path))
        dev.close()
        dev.close()

    def test_nvme_error_class_is_exported(self):
        assert issubclass(lmcache_rust_raw_block_io.NvmeUnrecoveredReadError, OSError)
