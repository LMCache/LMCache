# SPDX-License-Identifier: Apache-2.0
"""Python-visible contract for the raw-block extension.

These tests pin the surface a move-only split of ``lib.rs`` must preserve:
constructor names/defaults, public methods, return shapes and exception
classes/messages. They run against a pre-sized file on CPU and need no raw
device.
"""

# Future
from __future__ import annotations

# Standard
from pathlib import Path
from typing import Any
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


PUBLIC_METHOD_SIGNATURES = {
    "batched_read": "(self, /, offsets, buffers, total_lens)",
    "batched_write": (
        "(self, /, offsets, buffers, total_lens, placement_ids=None, payload_lens=None)"
    ),
    "close": "(self, /)",
    "fetch_fdp_status": "(self, /)",
    "fixed_buffer_status": "(self, /)",
    "nvme_lba_shift": "(self, /)",
    "nvme_lba_size": "(self, /)",
    "nvme_nsid": "(self, /)",
    "pread_into": "(self, /, offset, out, payload_len, total_len=None)",
    "pwrite_from_buffer": ("(self, /, offset, data, payload_len=None, total_len=None)"),
    "read_uring": "(self, /, offset, data, payload_len, total_len=None)",
    "register_fixed_buffers": "(self, /, buffer_ptrs, buffer_sizes)",
    "size_bytes": "(self, /)",
    "wait_iouring": "(self, /, batch_id)",
    "wait_iouring_exceptions": "(self, /, batch_id)",
    "worker_error": "(self, /)",
    "write_uring": (
        "(self, /, offset, data, payload_len, total_len=None, placement_id=None)"
    ),
}


def _device(path: Path, **overrides: Any) -> Any:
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
    def test_parameter_names_and_defaults(self) -> None:
        params = inspect.signature(RawBlockDevice).parameters

        assert list(params) == [
            "path",
            "writable",
            "use_odirect",
            "use_iouring",
            "use_uring_cmd",
            "alignment",
            "io_engine",
            "iouring_queue_depth",
            "blkio_driver",
        ]
        assert params["path"].default is inspect.Parameter.empty
        assert params["writable"].default is inspect.Parameter.empty
        assert params["use_odirect"].default is False
        assert params["use_iouring"].default is False
        assert params["use_uring_cmd"].default is False
        assert params["alignment"].default == 4096
        assert params["io_engine"].default is None
        assert params["blkio_driver"].default is None

    def test_public_methods_are_stable(self) -> None:
        methods = {n for n in dir(RawBlockDevice) if not n.startswith("_")}
        assert methods == PUBLIC_METHODS

    def test_public_method_signatures_are_stable(self) -> None:
        for name, expected in PUBLIC_METHOD_SIGNATURES.items():
            assert str(inspect.signature(getattr(RawBlockDevice, name))) == expected

    def test_missing_path_raises_file_not_found(self, tmp_path: Path) -> None:
        with pytest.raises(FileNotFoundError, match="open failed"):
            RawBlockDevice(str(tmp_path / "absent.bin"), writable=True)

    def test_nul_path_is_rejected(self, tmp_path: Path) -> None:
        with pytest.raises(ValueError, match="path contains NUL"):
            RawBlockDevice(str(tmp_path / "a\x00b"), writable=True)

    def test_uring_cmd_requires_iouring(self, tmp_path: Path) -> None:
        with pytest.raises(ValueError, match="use_uring_cmd requires use_iouring"):
            RawBlockDevice(
                str(make_raw_block_file(tmp_path)),
                writable=True,
                use_uring_cmd=True,
            )

    def test_unknown_io_engine_is_rejected(self, tmp_path: Path) -> None:
        with pytest.raises(
            ValueError,
            # ``libblkio`` is listed only when built with ``--features blkio``.
            match=r"io_engine must be one of posix, io_uring(, libblkio)?; got bogus",
        ):
            _device(make_raw_block_file(tmp_path), io_engine="bogus")

    def test_io_engine_overrides_the_legacy_flag(self, tmp_path: Path) -> None:
        for overrides in (
            {"use_iouring": True, "io_engine": "posix"},
            {"io_engine": ""},
        ):
            dev = _device(make_raw_block_file(tmp_path), **overrides)
            try:
                with pytest.raises(RuntimeError, match="io_uring not enabled"):
                    dev.batched_write([4096], [bytearray(4)], [4])
            finally:
                dev.close()


class TestDeviceContract:
    def test_size_and_optional_nvme_fields(self, tmp_path: Path) -> None:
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

    def test_close_releases_the_device(self, tmp_path: Path) -> None:
        dev = _device(make_raw_block_file(tmp_path))
        dev.close()
        with pytest.raises(RuntimeError, match="device is closed"):
            dev.pwrite_from_buffer(4096, bytearray(4), 4)
        dev.close()

    def test_nvme_error_class_is_exported(self) -> None:
        assert issubclass(lmcache_rust_raw_block_io.NvmeUnrecoveredReadError, OSError)
