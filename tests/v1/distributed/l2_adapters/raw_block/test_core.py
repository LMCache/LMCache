# SPDX-License-Identifier: Apache-2.0

# Future
from __future__ import annotations

# Standard
from collections.abc import Mapping
from dataclasses import replace
from pathlib import Path
from typing import Any
from unittest.mock import Mock, call, patch
import ctypes
import dataclasses
import importlib.util
import stat
import sys
import threading
import time
import types

# Third Party
import pytest
import torch

# First Party
from lmcache.v1.distributed.l2_adapters.raw_block import (
    RawBlockCore,
    RawBlockCoreConfig,
    RawBlockPutManyResult,
    encode_object_key,
    normalize_raw_block_placement_ids,
)
from lmcache.v1.distributed.l2_adapters.raw_block.io_engine import (
    IoUringBlockIO,
    PosixBlockIO,
    PosixBlockIOConfig,
)
from lmcache.v1.memory_management import MemoryObj, TensorMemoryObj
from tests.v1.distributed.l2_adapters.raw_block.test_utils import (
    RAW_BLOCK_CI_BLOCK_ALIGN,
    RAW_BLOCK_CI_CAPACITY_BYTES,
    RAW_BLOCK_CI_HEADER_BYTES,
    RAW_BLOCK_CI_META_TOTAL_BYTES,
    _RecordingRawDevice,
    is_skip_safe_io_error,
    make_aligned_memory_obj,
    make_empty_memory_obj,
    make_memory_obj,
    make_object_key,
    make_raw_block_core_config,
    make_raw_block_file,
    memory_obj_bytes,
)
import lmcache.v1.distributed.l2_adapters.raw_block.core as raw_block_core
import lmcache.v1.distributed.l2_adapters.raw_block.io_engine as raw_block_io_engine

requires_rust_raw_block_io = pytest.mark.skipif(
    importlib.util.find_spec("lmcache_rust_raw_block_io") is None,
    reason="lmcache_rust_raw_block_io is not installed",
)


def _allocated(core: RawBlockCore, encoded_keys) -> list[int]:
    """Device bytes each key holds, 0 when it is not indexed."""
    held = dict(core.snapshot_indexed_allocations())
    return [held.get(k, 0) for k in encoded_keys]


def test_normalize_raw_block_placement_ids_rejects_out_of_range() -> None:
    assert normalize_raw_block_placement_ids([65535], 1) == [65535]

    with pytest.raises(ValueError, match="range 1..=65535"):
        normalize_raw_block_placement_ids([65536], 1)


class _RecordingUringCmdRawDevice:
    def __init__(self) -> None:
        self.offsets: list[int] = []
        self.buffers: list[memoryview] = []
        self.lengths: list[int] = []
        self.read_buffers: list[memoryview] = []
        self.read_data = b""
        self.read_cursor = 0
        self.waited_batch_id: int | None = None
        self._batch_results: dict[int, list[bool]] = {}

    def batched_write(
        self,
        offsets: list[int],
        buffers: list[memoryview],
        lengths: list[int],
        placement_ids: list[int | None] | None = None,
    ) -> int:
        del placement_ids
        self.offsets = offsets
        self.buffers = buffers
        self.lengths = lengths
        self._batch_results[17] = [True] * len(offsets)
        return 17

    def batched_read(
        self,
        offsets: list[int],
        buffers: list[memoryview],
        lengths: list[int],
    ) -> int:
        for target, total_len in zip(buffers, lengths, strict=True):
            self.read_buffers.append(target)
            end = self.read_cursor + total_len
            target[:total_len] = self.read_data[self.read_cursor : end]
            self.read_cursor = end
        self._batch_results[17] = [True] * len(offsets)
        return 17

    def wait_iouring(self, batch_id: int) -> tuple[list[bool], list[tuple[int, str]]]:
        self.waited_batch_id = batch_id
        return self._batch_results.pop(batch_id), []


class _RecordingNativeRawDevice:
    """Record read batches while forwarding every I/O to the real Rust device."""

    def __init__(self, device: Any) -> None:
        self.device = device
        self.read_batches: list[tuple[list[int], list[int]]] = []

    def batched_read(
        self,
        offsets: list[int],
        buffers: list[Any],
        total_lens: list[int],
    ) -> int:
        """Record and submit a batch through the wrapped Rust implementation.

        Args:
            offsets: Device byte offsets for the reads.
            buffers: Original destination buffers passed to Rust unchanged.
            total_lens: Physical read lengths, including alignment padding.

        Returns:
            The batch ID returned by the real Rust device.

        Raises:
            Exception: Propagates native submission errors.
        """
        self.read_batches.append((list(offsets), list(total_lens)))
        return self.device.batched_read(offsets, buffers, total_lens)

    def __getattr__(self, name: str) -> Any:
        return getattr(self.device, name)


def _buffer_address(buf: memoryview) -> int:
    return ctypes.addressof((ctypes.c_byte * 1).from_buffer(buf))


def test_raw_block_core_uring_cmd_write_padding_uses_aligned_chunks():
    core = RawBlockCore.__new__(RawBlockCore)
    core.block_align = 4096
    core.max_data_transfer_size = 4096
    raw_dev = _RecordingUringCmdRawDevice()

    payload = bytes([3]) * 5000

    with patch.object(IoUringBlockIO, "validate_uring_cmd_device"):
        engine = IoUringBlockIO(
            "/tmp/raw-block-uring-cmd-test",
            use_odirect=False,
            use_uring_cmd=True,
            io_engine="io_uring",
            iouring_queue_depth=256,
            block_align=core.block_align,
            max_data_transfer_size=core.max_data_transfer_size,
        )
    engine._raw = raw_dev

    engine._write_uring_cmd_buffers(
        offsets=[4096],
        buffers=[bytearray(payload)],
        payload_lens=[len(payload)],
        total_lens=[8192],
    )

    assert raw_dev.offsets == [4096, 8192]
    assert raw_dev.lengths == [4096, 4096]
    assert raw_dev.waited_batch_id == 17
    assert all(_buffer_address(buf) % core.block_align == 0 for buf in raw_dev.buffers)
    assert b"".join(bytes(buf) for buf in raw_dev.buffers) == payload + bytes(3192)


def test_raw_block_core_uring_cmd_read_copyback_uses_aligned_chunks():
    core = RawBlockCore.__new__(RawBlockCore)
    core.block_align = 4096
    core.max_data_transfer_size = 4096
    raw_dev = _RecordingUringCmdRawDevice()

    payload = bytes([5]) * 5000
    raw_dev.read_data = payload + bytes(3192)
    dst = bytearray(len(payload))

    with patch.object(IoUringBlockIO, "validate_uring_cmd_device"):
        engine = IoUringBlockIO(
            "/tmp/raw-block-uring-cmd-test",
            use_odirect=False,
            use_uring_cmd=True,
            io_engine="io_uring",
            iouring_queue_depth=256,
            block_align=core.block_align,
            max_data_transfer_size=core.max_data_transfer_size,
        )
    engine._raw = raw_dev

    engine._read_uring_cmd_buffers(
        offsets=[4096],
        buffers=[dst],
        payload_lens=[len(payload)],
        total_lens=[8192],
    )

    assert dst == payload
    assert all(
        _buffer_address(buf) % core.block_align == 0 for buf in raw_dev.read_buffers
    )


@requires_rust_raw_block_io
def test_raw_block_core_store_load_and_exists(tmp_path):
    path = make_raw_block_file(tmp_path)
    config = make_raw_block_core_config(path)
    core = RawBlockCore(config)

    try:
        keys = [make_object_key(i) for i in range(3)]
        specs = [encode_object_key(key) for key in keys]
        payloads = [
            bytes([1]) * 1024,
            bytes([2]) * 2048,
            bytes([3]) * 3072,
        ]
        objects = [make_memory_obj(payload) for payload in payloads]

        put_result = core.put_many(specs, objects)

        assert put_result.results == [True, True, True]
        assert put_result.stored_keys == [spec.encoded for spec in specs]
        assert core.exists_many([spec.encoded for spec in specs]) == [
            True,
            True,
            True,
        ]

        loaded = [make_empty_memory_obj(len(payload)) for payload in payloads]
        load_result = core.load_many_into([spec.encoded for spec in specs], loaded)

        assert load_result == [True, True, True]
        assert [memory_obj_bytes(obj) for obj in loaded] == payloads
    finally:
        core.close()


@requires_rust_raw_block_io
@pytest.mark.skipif(sys.platform != "linux", reason="io_uring is Linux only")
@pytest.mark.parametrize(
    "middle_payload_len,middle_address_offset",
    [
        pytest.param(4096, 0, id="aligned"),
        pytest.param(4096, 1, id="mixed-alignment"),
        pytest.param(4095, 0, id="padded-payload"),
        pytest.param(4095, 1, id="mixed-alignment-and-padding"),
    ],
)
def test_raw_block_core_iouring_load_batch_roundtrip(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    middle_payload_len: int,
    middle_address_offset: int,
) -> None:
    """Batch real O_DIRECT reads and preserve payload bytes and buffer guards.

    Args:
        tmp_path: Directory for the temporary backing file.
        monkeypatch: Fixture used to install a recorder around the native device.
        middle_payload_len: Logical byte length of the middle object.
        middle_address_offset: Offset from alignment for its destination pointer.

    Notes:
        All reads, writes, and completion waits execute in the real Rust
        extension. Only unsupported device initialization causes a skip;
        store/load failures and incorrect data fail the test.
    """
    raw_block_io = pytest.importorskip("lmcache_rust_raw_block_io")
    device_type = raw_block_io.RawBlockDevice

    def create_recording_device(path: str, **kwargs: Any) -> _RecordingNativeRawDevice:
        return _RecordingNativeRawDevice(device_type(path, **kwargs))

    monkeypatch.setattr(raw_block_io, "RawBlockDevice", create_recording_device)
    config = dataclasses.replace(
        make_raw_block_core_config(make_raw_block_file(tmp_path)),
        io_engine="io_uring",
        use_odirect=True,
        enable_zero_copy=True,
        load_checkpoint_on_init=False,
    )
    try:
        core = RawBlockCore(config)
    except Exception as exc:
        if is_skip_safe_io_error(exc):
            pytest.skip(f"io_uring/O_DIRECT is unavailable on this runner: {exc}")
        raise

    try:
        payload_sizes = [core.block_align, middle_payload_len, core.block_align]
        payloads = [bytes([i + 1]) * size for i, size in enumerate(payload_sizes)]
        specs = [encode_object_key(make_object_key(i)) for i in range(len(payloads))]
        sources = [make_memory_obj(payload) for payload in payloads]
        assert core.put_many(specs, sources).results == [True] * len(specs)

        destinations: list[TensorMemoryObj] = []
        guarded_buffers: list[tuple[TensorMemoryObj, int, int]] = []
        sentinel = b"\xa5"
        for i, source in enumerate(sources):
            size = source.get_size()
            backing = make_memory_obj(sentinel * (size + 2 * core.block_align))
            start = core.block_align - backing.data_ptr % core.block_align
            start += middle_address_offset if i == 1 else 0
            end = start + size
            destinations.append(
                TensorMemoryObj(
                    backing.raw_data[start:end],
                    dataclasses.replace(source.metadata),
                    parent_allocator=None,
                )
            )
            guarded_buffers.append((backing, start, end))

        assert [obj.data_ptr % core.block_align for obj in destinations] == [
            0,
            middle_address_offset,
            0,
        ]
        assert core._io_engine is not None
        native_device = core._io_engine._raw_device()  # type: ignore[attr-defined]
        assert isinstance(native_device, _RecordingNativeRawDevice)
        native_device.read_batches.clear()

        results = core.load_many_into([spec.encoded for spec in specs], destinations)

        assert results == [True] * len(specs)
        assert [memory_obj_bytes(obj) for obj in destinations] == payloads
        assert len(native_device.read_batches) == 1
        read_offsets, read_lengths = native_device.read_batches[0]
        assert len(read_offsets) == len(specs)
        assert read_lengths == [core.block_align] * len(specs)
        for backing, start, end in guarded_buffers:
            data = memory_obj_bytes(backing)
            assert data[:start] == sentinel * start
            assert data[end:] == sentinel * (len(data) - end)
    finally:
        core.close()


@requires_rust_raw_block_io
def test_raw_block_core_duplicate_put_keeps_original_payload(tmp_path):
    path = make_raw_block_file(tmp_path)
    config = make_raw_block_core_config(path)
    core = RawBlockCore(config)

    try:
        spec = encode_object_key(make_object_key(11))
        original = b"original"
        duplicate = b"mutated!"

        first_result = core.put_many([spec], [make_memory_obj(original)])
        duplicate_result = core.put_many([spec], [make_memory_obj(duplicate)])

        assert first_result.results == [True]
        assert first_result.stored_keys == [spec.encoded]
        assert duplicate_result.results == [True]
        assert duplicate_result.stored_keys == []

        loaded = make_empty_memory_obj(len(original))
        assert core.load_many_into([spec.encoded], [loaded]) == [True]
        assert memory_obj_bytes(loaded) == original
    finally:
        core.close()


@requires_rust_raw_block_io
def test_raw_block_core_delete_and_missing_load(tmp_path):
    path = make_raw_block_file(tmp_path)
    config = make_raw_block_core_config(path)
    core = RawBlockCore(config)

    try:
        existing = encode_object_key(make_object_key(21))
        missing = encode_object_key(make_object_key(22))

        put_result = core.put_many([existing], [make_memory_obj(b"delete-me")])
        assert put_result.results == [True]
        assert core.contains_key(existing.encoded) is True

        assert core.delete_many([existing.encoded, missing.encoded]) == [True, False]
        assert core.exists_many([existing.encoded, missing.encoded]) == [False, False]

        loaded = make_empty_memory_obj(len(b"delete-me"))
        assert core.load_many_into([existing.encoded], [loaded]) == [False]
    finally:
        core.close()


@requires_rust_raw_block_io
@pytest.mark.parametrize(
    ("field_name", "mismatched_value"),
    [
        ("block_align", 8192),
        ("header_bytes", 8192),
    ],
)
def test_raw_block_core_rejects_checkpoint_layout_mismatch(
    tmp_path,
    field_name,
    mismatched_value,
):
    path = make_raw_block_file(tmp_path)
    config = make_raw_block_core_config(path)
    core = RawBlockCore(config)

    try:
        state = {
            "version": 2,
            "device_path": str(path),
            "capacity_bytes": core.capacity_bytes,
            "block_align": core.block_align,
            "header_bytes": core.header_bytes,
            "meta_total_bytes": core.meta_total_bytes,
            "meta_magic": core.meta_magic_text,
            "meta_version": core.meta_version,
            "data_base_offset": core.data_base_offset(),
            "entries": {},
        }
        state[field_name] = mismatched_value

        assert core.apply_loaded_state(state) is False
    finally:
        core.close()


def _make_core_with_fake(
    path: Path,
    fake: _RecordingRawDevice,
    io_engine: str,
    capacity_bytes: int | None = None,
    use_odirect: bool = False,
    enable_zero_copy: bool = False,
    **config_overrides: Any,
) -> RawBlockCore:
    """Build a RawBlockCore wired to a fake raw device for a given engine.

    When ``capacity_bytes`` is given it overrides the config capacity so a
    test can constrain the number of allocatable slots. When ``use_odirect``
    is set, writes are padded to ``block_align`` so payload_len < total_len.
    ``enable_zero_copy`` lets aligned memory objects be handed to the device
    directly, as the MP adapter does by default. Any ``config_overrides``
    are applied to the core config last, after those conveniences.

    The fake device is injected into the io_engine as it is constructed so
    ``RawBlockCore``'s capacity/layout pass never opens a real Rust raw-device
    binding (which would fail for an uncreated backing path).
    """
    config = replace(
        make_raw_block_core_config(path),
        io_engine=io_engine,
        load_checkpoint_on_init=False,
        use_odirect=use_odirect,
        enable_zero_copy=enable_zero_copy,
    )
    if capacity_bytes is not None:
        config = replace(config, capacity_bytes=capacity_bytes)
    if config_overrides:
        config = replace(config, **config_overrides)

    def _seed_engine(engine_cls: type) -> Any:
        """Return a factory that builds ``engine_cls`` from a config and injects the
        fake recording device.

        The factory wraps the real engine's ``from_config`` so ``isinstance``
        checks and every engine method still resolve to the production
        implementation, while the recording device is installed before
        construction finishes.
        """

        def _factory(cfg: Any) -> Any:
            engine = engine_cls.from_config(cfg)  # type: ignore[attr-defined]
            # Install the recording device on the engine's private handle so the
            # production engine runs against it without leaking a device accessor.
            engine._raw = fake
            return engine

        return _factory

    def _make_engine(cfg: Any) -> Any:
        """Dispatch to the configured engine, injecting the fake raw device.

        Mirrors ``make_raw_block_io``'s posix/io_uring selection based on the
        engine config type so the same production engine implementation runs
        against the recording device.
        """
        engine_cls: type
        if isinstance(cfg, PosixBlockIOConfig):
            engine_cls = PosixBlockIO
        else:
            engine_cls = IoUringBlockIO
        return _seed_engine(engine_cls)(cfg)

    with patch.object(raw_block_core, "make_raw_block_io", _make_engine):
        core = RawBlockCore(config)
    # Count only the test's own I/O, not startup's header reads and marker.
    fake.reset_counts()
    return core


# Device bytes of an object with at most one block of payload.
_OBJECT_BYTES = RAW_BLOCK_CI_HEADER_BYTES + RAW_BLOCK_CI_BLOCK_ALIGN
# First object offset: the data region starts with one format-marker block.
_DATA_START = RAW_BLOCK_CI_META_TOTAL_BYTES + RAW_BLOCK_CI_BLOCK_ALIGN


def _free_bytes(status: Mapping[str, int]) -> int:
    """Return bytes still allocatable."""
    return status["free_bytes"]


def test_raw_block_core_rejects_work_after_terminal_worker_failure(
    tmp_path: Path,
) -> None:
    fake = _RecordingRawDevice(size=RAW_BLOCK_CI_CAPACITY_BYTES)
    core = _make_core_with_fake(tmp_path / "raw-block", fake, "io_uring")
    key = encode_object_key(make_object_key(700))
    memory_obj = make_memory_obj(b"worker-failure")
    try:
        assert core.report_status()["is_healthy"] is True
        assert core.report_status()["worker_error"] is None
        assert core.put_many([key], [memory_obj]).results == [True]
        before = core.report_status()
        writes_before = len(fake.batched_write_calls)
        fake.terminal_error = "io_uring worker submission failed: test error"

        status = core.report_status()
        assert status["is_healthy"] is False
        assert status["worker_error"] == fake.terminal_error
        assert core.exists_many([key.encoded], lock=True) == [False]
        assert core.contains_key(key.encoded) is False
        with pytest.raises(RuntimeError, match="worker submission failed"):
            core.put_many([key], [memory_obj])
        # A latched worker reports misses instead of raising so the serving
        # engine recomputes.
        assert core.load_many_into([key.encoded], [make_empty_memory_obj(14)]) == [
            False
        ]
        assert core.get_metadata_prefix([key.encoded], lock=True) == []
        with pytest.raises(RuntimeError, match="worker submission failed"):
            assert core._io_engine is not None
            core._io_engine._raw_device()  # type: ignore[attr-defined]

        status = core.report_status()
        assert len(fake.batched_write_calls) == writes_before
        assert _free_bytes(status) == _free_bytes(before)
        assert status["locked_key_count"] == 0
        assert status["inflight_key_count"] == 0
        assert status["inflight_io_count"] == 0
    finally:
        core.close()
    assert core.report_status()["is_healthy"] is False


@requires_rust_raw_block_io
def test_raw_block_core_uecc_quarantines_only_the_failed_payload_slot(
    tmp_path: Path,
) -> None:
    fake = _RecordingRawDevice(size=RAW_BLOCK_CI_CAPACITY_BYTES)
    # Room for a (20 KiB), b (8 KiB) and a second copy of a, nothing more.
    a_bytes, b_bytes = 20 * 1024, 8 * 1024
    capacity = _DATA_START + 2 * a_bytes + b_bytes
    with patch.object(IoUringBlockIO, "validate_uring_cmd_device"):
        core = _make_core_with_fake(
            tmp_path / "raw-block",
            fake,
            "io_uring",
            capacity_bytes=capacity,
            use_uring_cmd=True,
            max_data_transfer_size=4096,
        )
    a, b, c = [encode_object_key(make_object_key(i)) for i in (710, 711, 712)]
    payloads = [b"a" * 16384, b"b" * 4096]
    targets = [make_empty_memory_obj(len(data)) for data in payloads]
    try:
        assert core.put_many(
            [a, b], [make_memory_obj(p) for p in payloads]
        ).results == [True, True]
        old_offset = core.entry_offset(a.encoded)
        assert old_offset is not None
        assert core.exists_many([a.encoded, b.encoded], lock=True) == [True, True]
        fake.uecc_on_next_wait_batch = True
        assert core.load_many_into([a.encoded, b.encoded], targets) == [False, True]
        assert memory_obj_bytes(targets[1]) == payloads[1]
        assert core.exists_many([a.encoded, b.encoded]) == [False, True]
        assert core.get_metadata_prefix([a.encoded, b.encoded]) == []
        assert len(core.get_metadata_prefix([b.encoded, a.encoded])) == 1
        assert core.lock_refcount(a.encoded) == core.lock_refcount(b.encoded) == 1
        core.unlock_many([a.encoded, b.encoded])
        assert core.lock_refcount(a.encoded) == core.lock_refcount(b.encoded) == 0
        assert core.load_many_into([b.encoded], targets[1:]) == [True]
        status = core.report_status()
        assert status["is_healthy"] and status["worker_error"] is None
        assert status["quarantined_range_count"] == 1
        assert status["quarantined_bytes"] == a_bytes
        assert status["usable_capacity_bytes"] == a_bytes + b_bytes
        assert (
            f"offset={old_offset + core.header_bytes + 8192} len=4096 status=0x0281"
            in status["last_payload_uecc"]
        )
        assert core.put_many([a], [make_memory_obj(payloads[0])]).results == [True]
        assert core.entry_offset(a.encoded) not in (None, old_offset)
        assert core.load_many_into([a.encoded], targets[:1]) == [True]
        assert core.put_many([c], [make_memory_obj(b"c")]).results == [False]
        assert core.delete_many([a.encoded, b.encoded]) == [True, True]
        assert core.put_many([c], [make_memory_obj(b"c")]).results == [True]
        assert core.entry_offset(c.encoded) not in (None, old_offset)
        assert core._checkpoint_once(force=False)
        assert core.inflight_io_count() == 0
    finally:
        core.close()


@requires_rust_raw_block_io
@pytest.mark.parametrize(
    "typed", [False, True], ids=["message-only-wheel", "typed-wheel"]
)
def test_uecc_text_alone_does_not_quarantine(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, typed: bool
) -> None:
    fake = _RecordingRawDevice(size=RAW_BLOCK_CI_CAPACITY_BYTES)
    with patch.object(IoUringBlockIO, "validate_uring_cmd_device"):
        core = _make_core_with_fake(
            tmp_path / "raw-block",
            fake,
            "io_uring",
            use_uring_cmd=True,
            max_data_transfer_size=4096,
        )
    key = encode_object_key(make_object_key(715))
    target = make_empty_memory_obj(4096)
    wait = fake.wait_iouring_exceptions
    message = "NvmeUnrecoveredReadError: offset=4096 len=4096 status=0x0281"

    def fail_read(
        batch_id: int,
    ) -> tuple[list[bool], list[tuple[int, BaseException | str]]]:
        hits, _ = wait(batch_id)
        hits[0] = False
        return hits, [(0, RuntimeError(message) if typed else message)]

    try:
        assert core.put_many([key], [make_memory_obj(b"x" * 4096)]).results == [True]
        with monkeypatch.context() as m:
            m.setattr(fake, "wait_iouring_exceptions", fail_read if typed else None)
            if not typed:
                m.setattr(fake, "wait_iouring", fail_read)
            assert core.load_many_into([key.encoded], [target]) == [False]
        assert not fake.batch_results
        assert core.report_status()["quarantined_range_count"] == 0
        assert core.load_many_into([key.encoded], [target]) == [True]
    finally:
        core.close()


@requires_rust_raw_block_io
def test_uecc_after_slot_reuse_removes_current_owner(tmp_path: Path) -> None:
    fake = _RecordingRawDevice(size=RAW_BLOCK_CI_CAPACITY_BYTES)
    with patch.object(IoUringBlockIO, "validate_uring_cmd_device"):
        core = _make_core_with_fake(
            tmp_path / "raw-block",
            fake,
            "io_uring",
            use_uring_cmd=True,
            max_data_transfer_size=4096,
        )
    old_key, new_key = [encode_object_key(make_object_key(i)) for i in (713, 714)]
    obj = make_memory_obj(b"x" * 4096)
    # The new owner is larger than the failed object, so it also holds space
    # past the failed range.
    larger = make_memory_obj(b"y" * 8192)
    wait = fake.wait_iouring_exceptions
    new_bytes: list[int] = []

    def finish_after_reuse(
        batch_id: int,
    ) -> tuple[list[bool], list[tuple[int, BaseException]]]:
        result = wait(batch_id)
        if result[1]:
            assert core.delete_many([old_key.encoded]) == [True]
            assert core.put_many([new_key, old_key], [larger, obj]).results == [
                True,
                True,
            ]
            assert core.entry_offset(new_key.encoded) == failed_offset
            new_bytes.extend(_allocated(core, [new_key.encoded]))
        return result

    try:
        assert core.put_many([old_key], [obj]).results == [True]
        failed_offset = core.entry_offset(old_key.encoded)
        fake.uecc_on_next_wait_batch = True
        with patch.object(
            fake, "wait_iouring_exceptions", side_effect=finish_after_reuse
        ):
            assert core.load_many_into(
                [old_key.encoded], [make_empty_memory_obj(4096)]
            ) == [False]
        assert core.exists_many([old_key.encoded, new_key.encoded]) == [True, False]
        status = core.report_status()
        assert status["quarantined_range_count"] == 1
        # The whole new owner is retired: its header was never invalidated, so
        # none of its space may be reused.
        assert status["quarantined_bytes"] == new_bytes[0]
        assert status["allocated_bytes"] == sum(
            _allocated(core, core.snapshot_indexed_keys())
        )
        assert core.load_many_into(
            [old_key.encoded], [make_empty_memory_obj(4096)]
        ) == [True]
    finally:
        core.close()

    with patch.object(IoUringBlockIO, "validate_uring_cmd_device"):
        reopened = _make_core_with_fake(
            tmp_path / "raw-block",
            fake,
            "io_uring",
            use_uring_cmd=True,
            max_data_transfer_size=4096,
            load_checkpoint_on_init=True,
        )
    try:
        assert reopened.report_status()["quarantined_range_count"] == 0
        assert reopened.exists_many([old_key.encoded, new_key.encoded]) == [True, False]
        assert reopened.put_many([new_key], [obj]).results == [True]
        assert reopened.entry_offset(new_key.encoded) == failed_offset
    finally:
        reopened.close()


def test_raw_block_core_request_error_does_not_mark_worker_failed(
    tmp_path: Path,
) -> None:
    fake = _RecordingRawDevice(size=RAW_BLOCK_CI_CAPACITY_BYTES)
    core = _make_core_with_fake(tmp_path / "raw-block", fake, "io_uring")
    fake.fail_completion_entries.add(0)
    try:
        key = encode_object_key(make_object_key(701))
        assert core.put_many([key], [make_memory_obj(b"failed-io")]).results == [False]
        core.raise_if_failed()
        status = core.report_status()
        assert status["is_healthy"] is True
        assert status["worker_error"] is None
        fake.fail_completion_entries.clear()
        assert core.put_many([key], [make_memory_obj(b"recovered-io")]).results == [
            True
        ]
    finally:
        core.close()


def test_raw_block_core_io_uring_put_many_single_submit(tmp_path: Path) -> None:
    path = make_raw_block_file(tmp_path)
    fake = _RecordingRawDevice(size=128 * 1024 * 1024)
    core = _make_core_with_fake(path, fake, io_engine="io_uring")

    try:
        specs = [encode_object_key(make_object_key(i)) for i in range(10)]
        objects = [make_memory_obj(bytes([i + 1]) * 1024) for i in range(10)]

        put_result = core.put_many(specs, objects)

        assert put_result.results == [True] * 10
        assert put_result.stored_keys == [spec.encoded for spec in specs]

        assert len(fake.batched_write_calls) == 1
        call = fake.batched_write_calls[0]
        assert len(call.offsets) == 20
        assert len(call.buffer_byte_lens) == 20
        assert len(call.total_lens) == 20
        assert fake.wait_iouring_count == 1
    finally:
        core.close()


def test_raw_block_core_io_uring_put_many_chunks_large_batches(
    tmp_path: Path,
) -> None:
    path = make_raw_block_file(tmp_path)
    fake = _RecordingRawDevice(size=128 * 1024 * 1024)
    core = _make_core_with_fake(path, fake, io_engine="io_uring")

    try:
        specs = [encode_object_key(make_object_key(i)) for i in range(70)]
        keys = specs[:65] + [specs[0]] + specs[65:]
        payloads = [bytes([i + 1]) * 1024 for i in range(len(keys))]
        objects = [make_memory_obj(payload) for payload in payloads]

        put_result = core.put_many(keys, objects)

        assert put_result.results == [True] * len(keys)
        assert put_result.stored_keys == [spec.encoded for spec in specs]
        assert [len(call.offsets) for call in fake.batched_write_calls] == [128, 12]
        assert fake.wait_iouring_count == 2

        loaded = make_empty_memory_obj(len(payloads[0]))
        assert core.load_many_into([specs[0].encoded], [loaded]) == [True]
        assert memory_obj_bytes(loaded) == payloads[0]
    finally:
        core.close()


def test_raw_block_core_io_uring_header_buffer_length_guard(tmp_path: Path) -> None:
    path = make_raw_block_file(tmp_path)
    fake = _RecordingRawDevice(size=128 * 1024 * 1024)
    core = _make_core_with_fake(path, fake, io_engine="io_uring")

    try:
        specs = [encode_object_key(make_object_key(i)) for i in range(4)]
        objects = [make_memory_obj(bytes([i + 1]) * 2048) for i in range(4)]

        core.put_many(specs, objects)

        call = fake.batched_write_calls[0]
        for buf_len, total_len in zip(
            call.buffer_byte_lens, call.total_lens, strict=True
        ):
            assert buf_len >= total_len
    finally:
        core.close()


def test_raw_block_core_io_uring_put_many_round_trip(tmp_path: Path) -> None:
    path = make_raw_block_file(tmp_path)
    fake = _RecordingRawDevice(size=128 * 1024 * 1024)
    core = _make_core_with_fake(path, fake, io_engine="io_uring")

    try:
        specs = [encode_object_key(make_object_key(i)) for i in range(10)]
        payloads = [bytes([i + 1]) * (1024 + i * 16) for i in range(10)]
        objects = [make_memory_obj(payload) for payload in payloads]

        assert core.put_many(specs, objects).results == [True] * 10

        loaded = [make_empty_memory_obj(len(payload)) for payload in payloads]
        load_result = core.load_many_into([spec.encoded for spec in specs], loaded)

        assert load_result == [True] * 10
        assert [memory_obj_bytes(obj) for obj in loaded] == payloads
    finally:
        core.close()


def test_raw_block_core_load_many_rejects_undersized_destination(
    tmp_path: Path,
) -> None:
    path = make_raw_block_file(tmp_path)
    fake = _RecordingRawDevice(size=128 * 1024 * 1024)
    core = _make_core_with_fake(path, fake, io_engine="io_uring")

    try:
        specs = [encode_object_key(make_object_key(i)) for i in range(2)]
        payloads = [b"a" * 1024, b"b" * 1024]
        assert core.put_many(
            specs, [make_memory_obj(payload) for payload in payloads]
        ).results == [True, True]

        valid = make_empty_memory_obj(len(payloads[0]))
        sentinel = b"\xa5" * (len(payloads[1]) - 1)
        undersized = make_memory_obj(sentinel)

        result = core.load_many_into(
            [spec.encoded for spec in specs], [valid, undersized]
        )

        assert result == [True, False]
        assert memory_obj_bytes(valid) == payloads[0]
        assert memory_obj_bytes(undersized) == sentinel
    finally:
        core.close()


def test_raw_block_core_io_uring_padded_odirect_uses_batched_write(
    tmp_path: Path,
) -> None:
    path = make_raw_block_file(tmp_path)
    fake = _RecordingRawDevice(size=128 * 1024 * 1024)
    core = _make_core_with_fake(path, fake, io_engine="io_uring", use_odirect=True)

    try:
        specs = [encode_object_key(make_object_key(i)) for i in range(4)]
        # Non-block-aligned payloads force O_DIRECT padding: payload_len < total_len.
        payloads = [bytes([i + 1]) * (1000 + i * 37) for i in range(4)]
        objects = [make_memory_obj(payload) for payload in payloads]

        assert core.put_many(specs, objects).results == [True] * 4

        # Padded O_DIRECT writes go through batched_write, not the per-entry
        # write_uring fallback.
        assert len(fake.batched_write_calls) == 1
        assert fake.write_uring_count == 0
        call = fake.batched_write_calls[0]
        # payload_lens are forwarded and at least one payload entry is padded.
        assert call.payload_lens != call.total_lens
        for payload_len, total_len in zip(
            call.payload_lens, call.total_lens, strict=True
        ):
            assert payload_len <= total_len

        loaded = [make_empty_memory_obj(len(payload)) for payload in payloads]
        load_result = core.load_many_into([spec.encoded for spec in specs], loaded)
        assert load_result == [True] * 4
        assert [memory_obj_bytes(obj) for obj in loaded] == payloads
    finally:
        core.close()


def _allocation_tail_bytes(obj: TensorMemoryObj, payload_len: int) -> bytes:
    """Return the allocation bytes between the payload end and the next block."""
    end = raw_block_core.round_up(payload_len, RAW_BLOCK_CI_BLOCK_ALIGN)
    return bytes(obj.raw_data[payload_len:end].tolist())


def test_raw_block_core_padded_odirect_write_uses_physical_allocation(
    tmp_path: Path,
) -> None:
    path = make_raw_block_file(tmp_path)
    fake = _RecordingRawDevice(size=128 * 1024 * 1024)
    core = _make_core_with_fake(
        path, fake, io_engine="io_uring", use_odirect=True, enable_zero_copy=True
    )

    try:
        specs = [encode_object_key(make_object_key(i)) for i in range(4)]
        payloads = [bytes([i + 1]) * (1000 + i * 37) for i in range(4)]
        objects = [make_aligned_memory_obj(payload) for payload in payloads]

        assert core.put_many(specs, objects).results == [True] * 4

        # Padded payload views cover the full transfer, so no bounce is needed.
        call = fake.batched_write_calls[0]
        padded = [
            (buf_len, total_len)
            for buf_len, payload_len, total_len in zip(
                call.buffer_byte_lens, call.payload_lens, call.total_lens, strict=True
            )
            if payload_len < total_len
        ]
        assert len(padded) == 4
        assert all(buf_len == total_len for buf_len, total_len in padded)

        # Padding is zero-filled in the allocation; the payload is untouched.
        for obj, payload in zip(objects, payloads, strict=True):
            assert memory_obj_bytes(obj) == payload
            assert _allocation_tail_bytes(obj, len(payload)) == bytes(
                RAW_BLOCK_CI_BLOCK_ALIGN - len(payload)
            )

        loaded = [make_empty_memory_obj(len(payload)) for payload in payloads]
        load_result = core.load_many_into([spec.encoded for spec in specs], loaded)
        assert load_result == [True] * 4
        assert [memory_obj_bytes(obj) for obj in loaded] == payloads
    finally:
        core.close()


def test_raw_block_core_padded_odirect_load_reads_into_physical_allocation(
    tmp_path: Path,
) -> None:
    path = make_raw_block_file(tmp_path)
    fake = _RecordingRawDevice(size=128 * 1024 * 1024)
    core = _make_core_with_fake(
        path, fake, io_engine="io_uring", use_odirect=True, enable_zero_copy=True
    )

    try:
        specs = [encode_object_key(make_object_key(i)) for i in range(4)]
        payloads = [bytes([i + 1]) * (1000 + i * 37) for i in range(4)]
        sources = [make_aligned_memory_obj(payload) for payload in payloads]
        assert core.put_many(specs, sources).results == [True] * 4

        loaded = [make_aligned_memory_obj(bytes(len(payload))) for payload in payloads]
        load_result = core.load_many_into([spec.encoded for spec in specs], loaded)

        assert load_result == [True] * 4
        assert [memory_obj_bytes(obj) for obj in loaded] == payloads
        # Read views extend past the logical destination to the full transfer.
        assert fake.batched_read_buffer_lens[-1] == [RAW_BLOCK_CI_BLOCK_ALIGN] * 4
    finally:
        core.close()


@pytest.mark.parametrize("span,physical", [(1000, 4096), (4096, 1000), (2000, 4096)])
def test_raw_block_core_direct_view_stays_within_tensor_span(
    tmp_path: Path, span: int, physical: int
) -> None:
    """The view never exceeds the object's tensor or its physical size."""
    path = make_raw_block_file(tmp_path)
    fake = _RecordingRawDevice(size=128 * 1024 * 1024)
    core = _make_core_with_fake(
        path, fake, io_engine="io_uring", use_odirect=True, enable_zero_copy=True
    )

    try:
        spec = encode_object_key(make_object_key(0))
        payload = b"x" * 1000
        obj = make_aligned_memory_obj(payload, span_bytes=span, physical_size=physical)

        assert core.put_many([spec], [obj]).results == [True]

        call = fake.batched_write_calls[0]
        padded = [
            buf_len
            for buf_len, payload_len, total_len in zip(
                call.buffer_byte_lens, call.payload_lens, call.total_lens, strict=True
            )
            if payload_len < total_len
        ]
        # Without a full transfer span, the logical payload view is submitted.
        assert padded == [len(payload)]
        assert ctypes.string_at(
            obj.data_ptr + len(payload), RAW_BLOCK_CI_BLOCK_ALIGN - len(payload)
        ) == b"\xa5" * (RAW_BLOCK_CI_BLOCK_ALIGN - len(payload))

        loaded = make_empty_memory_obj(len(payload))
        assert core.load_many_into([spec.encoded], [loaded]) == [True]
        assert memory_obj_bytes(loaded) == payload
    finally:
        core.close()


def test_raw_block_core_posix_padding_does_not_modify_source(tmp_path: Path) -> None:
    """POSIX pads in its own tail buffer and leaves the source allocation alone."""
    fake = _RecordingRawDevice(size=128 * 1024 * 1024)
    core = _make_core_with_fake(
        make_raw_block_file(tmp_path),
        fake,
        io_engine="posix",
        use_odirect=True,
        enable_zero_copy=True,
    )
    payload = b"p" * 1000
    source = make_aligned_memory_obj(payload)
    spec = encode_object_key(make_object_key(900))
    try:
        assert core.put_many([spec], [source]).results == [True]
        assert _allocation_tail_bytes(source, len(payload)) == b"\xa5" * 3096

        loaded = make_empty_memory_obj(len(payload))
        assert core.load_many_into([spec.encoded], [loaded]) == [True]
        assert memory_obj_bytes(loaded) == payload
    finally:
        core.close()


def test_raw_block_core_io_uring_put_many_skips_already_indexed(
    tmp_path: Path,
) -> None:
    path = make_raw_block_file(tmp_path)
    fake = _RecordingRawDevice(size=128 * 1024 * 1024)
    core = _make_core_with_fake(path, fake, io_engine="io_uring")

    try:
        first_specs = [encode_object_key(make_object_key(i)) for i in range(5)]
        first_objs = [make_memory_obj(bytes([i + 1]) * 1024) for i in range(5)]
        assert core.put_many(first_specs, first_objs).results == [True] * 5

        new_specs = [encode_object_key(make_object_key(i)) for i in range(5, 10)]
        new_objs = [make_memory_obj(bytes([i + 1]) * 1024) for i in range(5, 10)]
        combined_specs = first_specs + new_specs
        combined_objs = first_objs + new_objs

        result = core.put_many(combined_specs, combined_objs)

        assert result.results == [True] * 10
        assert result.stored_keys == [spec.encoded for spec in new_specs]
    finally:
        core.close()


def test_raw_block_core_io_uring_put_many_all_or_nothing_rollback(
    tmp_path: Path,
) -> None:
    path = make_raw_block_file(tmp_path)
    fake = _RecordingRawDevice(size=128 * 1024 * 1024)
    core = _make_core_with_fake(path, fake, io_engine="io_uring")

    try:
        before = _free_bytes(core.report_status())

        specs = [encode_object_key(make_object_key(i)) for i in range(5)]
        objects = [make_memory_obj(bytes([i + 1]) * 1024) for i in range(5)]

        fake.fail_batched_write = True
        result = core.put_many(specs, objects)

        assert result.results == [False] * 5
        assert result.stored_keys == []

        status = core.report_status()
        assert status["inflight_key_count"] == 0
        assert status["indexed_key_count"] == 0
        assert _free_bytes(status) == before
    finally:
        core.close()


def test_raw_block_core_io_uring_put_many_partial_slot_exhaustion(
    tmp_path: Path,
) -> None:
    path = make_raw_block_file(tmp_path)
    fake = _RecordingRawDevice(size=128 * 1024 * 1024)
    # Capacity leaves room for exactly 3 objects after the metadata region,
    # so the last keys of a 5-key batch find no free space.
    capacity = _DATA_START + 3 * _OBJECT_BYTES
    core = _make_core_with_fake(
        path, fake, io_engine="io_uring", capacity_bytes=capacity
    )

    try:
        assert core.report_status()["usable_capacity_bytes"] == 3 * _OBJECT_BYTES

        specs = [encode_object_key(make_object_key(i)) for i in range(5)]
        objects = [make_memory_obj(bytes([i + 1]) * 1024) for i in range(5)]

        result = core.put_many(specs, objects)

        # First three keys allocate space and commit; the space-starved tail
        # fails individually while the batch for the rest still succeeds.
        assert result.results == [True, True, True, False, False]
        assert result.stored_keys == [spec.encoded for spec in specs[:3]]

        # Only the committed keys were written: one batched_write of 2*3 entries.
        assert len(fake.batched_write_calls) == 1
        assert len(fake.batched_write_calls[0].offsets) == 6

        status = core.report_status()
        assert status["indexed_key_count"] == 3
        assert status["inflight_key_count"] == 0
        assert _free_bytes(status) == 0

        loaded = [make_empty_memory_obj(1024) for _ in range(3)]
        load_result = core.load_many_into([spec.encoded for spec in specs[:3]], loaded)
        assert load_result == [True] * 3
    finally:
        core.close()


def test_raw_block_core_io_uring_put_many_duplicate_keys_in_batch(
    tmp_path: Path,
) -> None:
    path = make_raw_block_file(tmp_path)
    fake = _RecordingRawDevice(size=128 * 1024 * 1024)
    core = _make_core_with_fake(path, fake, io_engine="io_uring")

    try:
        spec = encode_object_key(make_object_key(51))
        original = b"original-batch-payload"
        duplicate = b"duplicate-must-not-overwrite"

        result = core.put_many(
            [spec, spec],
            [make_memory_obj(original), make_memory_obj(duplicate)],
        )

        assert result.results == [True, True]
        assert result.stored_keys == [spec.encoded]
        assert len(fake.batched_write_calls) == 1
        assert len(fake.batched_write_calls[0].offsets) == 2

        loaded = make_empty_memory_obj(len(original))
        assert core.load_many_into([spec.encoded], [loaded]) == [True]
        assert memory_obj_bytes(loaded) == original
    finally:
        core.close()


def test_raw_block_core_io_uring_put_many_key_larger_than_free_space_isolated(
    tmp_path: Path,
) -> None:
    path = make_raw_block_file(tmp_path)
    fake = _RecordingRawDevice(size=128 * 1024 * 1024)
    # The four small objects fit; the third key needs more than all the space.
    capacity = _DATA_START + 8 * _OBJECT_BYTES
    core = _make_core_with_fake(
        path, fake, io_engine="io_uring", capacity_bytes=capacity
    )

    try:
        before = _free_bytes(core.report_status())
        specs = [encode_object_key(make_object_key(i)) for i in range(60, 65)]
        payloads = [
            b"a" * 1024,
            b"b" * 2048,
            b"c" * (8 * _OBJECT_BYTES),
            b"d" * 3072,
            b"e" * 4096,
        ]
        objects = [make_memory_obj(payload) for payload in payloads]

        result = core.put_many(specs, objects)

        assert result.results == [True, True, False, True, True]
        expected_stored = [spec.encoded for i, spec in enumerate(specs) if i != 2]
        assert result.stored_keys == expected_stored
        assert len(fake.batched_write_calls) == 1
        assert len(fake.batched_write_calls[0].offsets) == 8

        status = core.report_status()
        assert status["inflight_key_count"] == 0
        assert status["indexed_key_count"] == 4
        assert _free_bytes(status) == before - 4 * _OBJECT_BYTES

        loaded_payloads = [payload for i, payload in enumerate(payloads) if i != 2]
        loaded = [make_empty_memory_obj(len(payload)) for payload in loaded_payloads]
        assert core.load_many_into(expected_stored, loaded) == [True] * 4
        assert [memory_obj_bytes(obj) for obj in loaded] == loaded_payloads
    finally:
        core.close()


def test_raw_block_core_io_uring_put_many_prep_failure_leaves_no_orphan(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A buffer-preparation failure must queue nothing for the failed key.

    The failed key's space is freed, so leaving its header in the shared
    submission would write into space the allocator considers free.
    """
    path = make_raw_block_file(tmp_path)
    fake = _RecordingRawDevice(size=128 * 1024 * 1024)
    core = _make_core_with_fake(path, fake, io_engine="io_uring")

    real_prepare = RawBlockCore._prepare_write_payload
    prepare_calls: list[int] = []

    def failing_prepare(
        self: RawBlockCore, memory_obj: MemoryObj
    ) -> tuple[object, int, int]:
        prepare_calls.append(len(memory_obj.byte_array))
        if len(prepare_calls) == 2:
            raise RuntimeError("injected preparation failure")
        return real_prepare(self, memory_obj)

    monkeypatch.setattr(RawBlockCore, "_prepare_write_payload", failing_prepare)

    try:
        before = _free_bytes(core.report_status())
        specs = [encode_object_key(make_object_key(i)) for i in range(80, 83)]
        objects = [make_memory_obj(bytes([i + 1]) * 1024) for i in range(3)]

        result = core.put_many(specs, objects)

        assert result.results == [True, False, True]
        assert result.stored_keys == [specs[0].encoded, specs[2].encoded]

        # Only the two surviving keys may reach the device, each contributing a
        # header and a payload entry.
        assert len(fake.batched_write_calls) == 1
        submitted = fake.batched_write_calls[0].offsets
        assert len(submitted) == 4

        # Nothing may be written into the failed key's reclaimed space.
        failed_slot_offset = _DATA_START + _OBJECT_BYTES
        failed_slot_end = failed_slot_offset + _OBJECT_BYTES
        assert not [
            offset
            for offset in submitted
            if failed_slot_offset <= offset < failed_slot_end
        ]

        status = core.report_status()
        assert status["inflight_key_count"] == 0
        assert status["indexed_key_count"] == 2
        assert _free_bytes(status) == before - 2 * _OBJECT_BYTES

        # The reclaimed space stays usable for a later key.
        reuse_spec = encode_object_key(make_object_key(90))
        assert core.put_many([reuse_spec], [make_memory_obj(b"z" * 1024)]).results == [
            True
        ]
        assert fake.batched_write_calls[1].offsets[0] == failed_slot_offset
    finally:
        core.close()


def test_raw_block_core_io_uring_put_many_partial_submission_rolls_back(
    tmp_path: Path,
) -> None:
    path = make_raw_block_file(tmp_path)
    fake = _RecordingRawDevice(size=128 * 1024 * 1024, fail_after_write_entries=3)
    core = _make_core_with_fake(path, fake, io_engine="io_uring")

    try:
        before = _free_bytes(core.report_status())
        specs = [encode_object_key(make_object_key(i)) for i in range(70, 74)]
        objects = [make_memory_obj(bytes([i]) * 1024) for i in range(4)]

        result = core.put_many(specs, objects)

        assert result.results == [False] * 4
        assert result.stored_keys == []
        assert len(fake.batched_write_calls) == 1
        # and the format marker and the two voided checkpoint headers
        assert len(fake.store) == 3 + 3

        status = core.report_status()
        assert status["inflight_key_count"] == 0
        assert status["indexed_key_count"] == 0
        assert _free_bytes(status) == before
        assert core.exists_many([spec.encoded for spec in specs]) == [False] * 4
    finally:
        core.close()


def test_raw_block_core_io_uring_put_many_completion_failure_rolls_back(
    tmp_path: Path,
) -> None:
    # Unlike the sibling test above, the submission is accepted and every entry
    # reaches the device; only the completion bitmap reports a failed I/O. The
    # batch still has to roll back as a unit.
    path = make_raw_block_file(tmp_path)
    fake = _RecordingRawDevice(
        size=128 * 1024 * 1024,
        fail_completion_entries={5},
    )
    core = _make_core_with_fake(path, fake, io_engine="io_uring")

    try:
        before = _free_bytes(core.report_status())
        specs = [encode_object_key(make_object_key(i)) for i in range(74, 78)]
        objects = [make_memory_obj(bytes([i]) * 1024) for i in range(4)]

        result = core.put_many(specs, objects)

        assert result.results == [False] * 4
        assert result.stored_keys == []
        # One submission, awaited once, with every header/payload entry written.
        assert len(fake.batched_write_calls) == 1
        assert len(fake.batched_write_calls[0].offsets) == 8
        assert fake.wait_iouring_count == 1
        # and the format marker and the two voided checkpoint headers
        assert len(fake.store) == 8 + 3

        status = core.report_status()
        assert status["inflight_key_count"] == 0
        assert status["indexed_key_count"] == 0
        assert _free_bytes(status) == before
        assert core.exists_many([spec.encoded for spec in specs]) == [False] * 4
    finally:
        core.close()


def test_raw_block_core_posix_put_many_uses_sequential_pwrite(tmp_path: Path) -> None:
    path = make_raw_block_file(tmp_path)
    fake = _RecordingRawDevice(size=128 * 1024 * 1024)
    core = _make_core_with_fake(path, fake, io_engine="posix")

    try:
        specs = [encode_object_key(make_object_key(i)) for i in range(3)]
        payloads = [bytes([i + 1]) * 1024 for i in range(3)]
        objects = [make_memory_obj(payload) for payload in payloads]

        put_result = core.put_many(specs, objects)

        assert put_result.results == [True] * 3
        assert fake.batched_write_calls == []
        assert fake.pwrite_count == 6

        loaded = [make_empty_memory_obj(len(payload)) for payload in payloads]
        load_result = core.load_many_into([spec.encoded for spec in specs], loaded)
        assert load_result == [True] * 3
        assert [memory_obj_bytes(obj) for obj in loaded] == payloads
    finally:
        core.close()


def test_raw_block_core_put_many_dispatches_by_capability_not_engine_name() -> None:
    core = object.__new__(RawBlockCore)
    core.io_engine = "posix"
    core._io_engine = Mock(max_batch_size=4, worker_error=Mock(return_value=None))
    batch_result = RawBlockPutManyResult(
        results=[True, True], stored_keys=["a", "b"], stored_bytes=[8192, 8192]
    )
    batch_io = Mock(return_value=batch_result)
    keys = [Mock(), Mock()]
    objs = [Mock(), Mock()]

    # A posix-named engine that reports batching capability must still batch.
    with patch.object(core, "_put_many_batch_io", batch_io):
        assert core.put_many(keys, objs) is batch_result

    batch_io.assert_called_once_with(keys, objs, [None, None])


@requires_rust_raw_block_io
def test_raw_block_core_recovers_checkpoint_from_temp_file(tmp_path):
    path = make_raw_block_file(tmp_path)
    config = make_raw_block_core_config(path)
    spec = encode_object_key(
        make_object_key(31, model_name="model-模型", cache_salt="résumé")
    )
    payload = bytes(range(48))
    obj = make_memory_obj(payload)
    obj.metadata.shape = torch.Size([2, 3, 8])
    obj.metadata.cached_positions = torch.tensor([1, 7, 11])

    core = RawBlockCore(config)
    try:
        put_result = core.put_many([spec], [obj])
        assert put_result.results == [True]
        core.checkpoint_now()
    finally:
        core.close()

    recovered = RawBlockCore(config)
    try:
        assert recovered.contains_key(spec.encoded) is True
        (meta,) = recovered.get_metadata_many([spec.encoded])
        assert meta is not None
        assert meta.shape == obj.metadata.shape
        assert meta.dtype == obj.metadata.dtype
        assert meta.fmt == obj.metadata.fmt
        assert meta.cached_positions is not None
        assert torch.equal(meta.cached_positions, obj.metadata.cached_positions)
        loaded = make_empty_memory_obj(len(payload))
        assert recovered.load_many_into([spec.encoded], [loaded]) == [True]
        assert memory_obj_bytes(loaded) == payload
    finally:
        recovered.close()


@requires_rust_raw_block_io
def test_raw_block_core_checkpoint_after_skipped_load_supersedes_older_runs(
    tmp_path,
):
    """A run that does not load the on-device checkpoint must still write
    checkpoints that a later restart prefers over the older run's copies."""
    path = make_raw_block_file(tmp_path)
    config = make_raw_block_core_config(path)
    old_specs = [encode_object_key(make_object_key(i)) for i in range(3)]
    new_spec = encode_object_key(make_object_key(100))
    payload = b"raw-block-payload"

    core = RawBlockCore(config)
    try:
        # Several checkpoints, so the older run's sequence numbers are high.
        for spec in old_specs:
            assert core.put_many([spec], [make_memory_obj(payload)]).results == [True]
            core.checkpoint_now()
    finally:
        core.close()

    core = RawBlockCore(replace(config, load_checkpoint_on_init=False))
    try:
        assert core.put_many([new_spec], [make_memory_obj(payload)]).results == [True]
        core.checkpoint_now()
    finally:
        core.close()

    recovered = RawBlockCore(config)
    try:
        assert recovered.snapshot_indexed_keys() == [new_spec.encoded]
    finally:
        recovered.close()


@requires_rust_raw_block_io
def test_raw_block_core_periodic_checkpoint_runs_without_idle_gap(tmp_path):
    path = make_raw_block_file(tmp_path)
    # The device is never quiet for this long, as under steady traffic.
    config = replace(
        make_raw_block_core_config(path),
        meta_checkpoint_interval_sec=1,
        meta_idle_quiet_ms=3_600_000,
        meta_enable_periodic=True,
    )
    spec = encode_object_key(make_object_key(37))
    payload = b"checkpointed-under-load"

    core = RawBlockCore(config)
    try:
        assert core.put_many([spec], [make_memory_obj(payload)]).results == [True]
        deadline = time.monotonic() + 10
        while core.report_status()["metadata_persisted"] == 0:
            assert time.monotonic() < deadline, "periodic checkpoint never ran"
            time.sleep(0.1)

        # A second core sees the key without the first one closing.
        recovered = RawBlockCore(replace(config, meta_enable_periodic=False))
        try:
            loaded = make_empty_memory_obj(len(payload))
            assert recovered.load_many_into([spec.encoded], [loaded]) == [True]
            assert memory_obj_bytes(loaded) == payload
        finally:
            recovered.close()
    finally:
        core.close()


@requires_rust_raw_block_io
def test_raw_block_core_busy_checkpoint_waits_one_interval(tmp_path):
    path = make_raw_block_file(tmp_path)
    config = replace(
        make_raw_block_core_config(path),
        meta_checkpoint_interval_sec=30,
        meta_idle_quiet_ms=3_600_000,
    )
    spec = encode_object_key(make_object_key(38))

    core = RawBlockCore(config)
    try:
        assert core.put_many([spec], [make_memory_obj(b"busy")]).results == [True]
        # Busy and only just dirty: wait for the device to go quiet.
        assert core._checkpoint_once(force=False) is False
        assert core.report_status()["metadata_persisted"] == 0

        # Dirty for a full interval: write even though it is still busy.
        core._meta_dirty_since -= 30
        assert core._checkpoint_once(force=False) is True
        assert core.report_status()["metadata_persisted"] > 0

        # The next change is due one interval after that checkpoint.
        spec2 = encode_object_key(make_object_key(39))
        assert core.put_many([spec2], [make_memory_obj(b"next")]).results == [True]
        assert core._checkpoint_once(force=False) is False
        core._meta_dirty_since -= 30
        assert core._checkpoint_once(force=False) is True
    finally:
        core.close()


@requires_rust_raw_block_io
def test_raw_block_core_drops_checkpoint_entry_with_stale_slot_header(tmp_path):
    path = make_raw_block_file(tmp_path)
    config = make_raw_block_core_config(path)
    spec = encode_object_key(make_object_key(41))
    payload = b"stale-slot-header-payload"

    core = RawBlockCore(config)
    try:
        put_result = core.put_many([spec], [make_memory_obj(payload)])
        assert put_result.results == [True]
        offset = core.entry_offset(spec.encoded)
        assert offset is not None
        core.checkpoint_now()
    finally:
        core.close()

    with path.open("r+b") as f:
        f.seek(offset)
        f.write(b"STALEHDR")

    recovered = RawBlockCore(config)
    try:
        assert recovered.contains_key(spec.encoded) is False
        loaded = make_empty_memory_obj(len(payload))
        assert recovered.load_many_into([spec.encoded], [loaded]) == [False]
    finally:
        recovered.close()


def test_raw_block_core_uses_bounded_posix_recovery_read_tasks(monkeypatch):
    specs = [encode_object_key(make_object_key(i)) for i in range(50, 60)]
    core = object.__new__(RawBlockCore)
    core._lock = threading.Lock()
    core._index = {
        spec.encoded: type(
            "Entry", (), {"offset": 4096 * (i + 1), "size": 7, "generation": 0}
        )()
        for i, spec in enumerate(specs)
    }
    core._lock_refcnt = {}
    core._meta_dirty_total = 0
    # ``io_engine`` is deliberately unset: dispatch must use the engine's batch
    # capability, not its name.
    core._io_engine = Mock(max_batch_size=1)
    core._recovery_read_threads = 3
    core._read_slot_header = lambda offset: (
        specs[(offset // 4096) - 1].slot_identity,
        7,
        0,
    )

    max_worker_calls: list[int] = []
    mapped_item_counts: list[int] = []

    class RecordingThreadPoolExecutor:
        def __init__(self, *, max_workers, thread_name_prefix):
            max_worker_calls.append(max_workers)
            self._max_workers = max_workers
            self._thread_name_prefix = thread_name_prefix

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb):
            return False

        def map(self, fn, items):
            mapped_items = list(items)
            mapped_item_counts.append(len(mapped_items))
            return map(fn, mapped_items)

    monkeypatch.setattr(
        "lmcache.v1.distributed.l2_adapters.raw_block.core.ThreadPoolExecutor",
        RecordingThreadPoolExecutor,
    )

    core._validate_loaded_entries()

    # 10 entries with 3 workers → 3 work ranges dispatched
    assert max_worker_calls == [3]
    assert mapped_item_counts == [3]
    assert list(core._index) == [spec.encoded for spec in specs]


def test_raw_block_core_iouring_recovery_does_not_use_posix_threads(monkeypatch):
    specs = [encode_object_key(make_object_key(i)) for i in range(51, 61)]
    core = object.__new__(RawBlockCore)
    core._lock = threading.Lock()
    core._index = {
        spec.encoded: type(
            "Entry", (), {"offset": 4096 * (i + 1), "size": 7, "generation": 0}
        )()
        for i, spec in enumerate(specs)
    }
    core._lock_refcnt = {}
    core._meta_dirty_total = 0
    # ``io_engine`` is deliberately unset: dispatch must use the engine's batch
    # capability, not its name.
    core._io_engine = Mock(max_batch_size=4)
    core.use_uring_cmd = False
    core._recovery_read_threads = 8
    core._read_slot_header = lambda offset: (
        specs[(offset // 4096) - 1].slot_identity,
        7,
        0,
    )
    # io_uring dispatch reads headers via the batched path; stub it to the
    # single-read helper so this test exercises dispatch without real io_uring.
    core._read_slot_headers_batched = lambda offsets: [
        core._read_slot_header(off) for off in offsets
    ]

    def fail_thread_pool_executor(*args, **kwargs):
        raise AssertionError("io_uring recovery must not use POSIX read threads")

    monkeypatch.setattr(
        "lmcache.v1.distributed.l2_adapters.raw_block.core.ThreadPoolExecutor",
        fail_thread_pool_executor,
    )

    core._validate_loaded_entries()

    assert list(core._index) == [spec.encoded for spec in specs]


def test_read_slot_headers_dispatches_by_max_batch_size_not_engine_name(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    specs = [encode_object_key(make_object_key(i)) for i in range(61, 64)]
    expected = [(spec.slot_identity, 64) for spec in specs]
    offsets = [4096, 8192, 12288]

    # A posix-named engine that reports batching capability still batches.
    batching = _make_recovery_core(specs, io_engine="posix", max_batch_size=4)
    batched = Mock(return_value=expected)
    threaded = Mock(return_value=expected)
    monkeypatch.setattr(batching, "_read_slot_headers_batched", batched)
    monkeypatch.setattr(batching, "_read_slot_headers_parallel", threaded)

    assert batching._read_slot_headers(offsets) == expected
    batched.assert_called_once_with(offsets)
    threaded.assert_not_called()

    # An io_uring-named engine that reports no batching capability threads.
    blocking = _make_recovery_core(specs, io_engine="io_uring", max_batch_size=1)
    batched = Mock(return_value=expected)
    threaded = Mock(return_value=expected)
    monkeypatch.setattr(blocking, "_read_slot_headers_batched", batched)
    monkeypatch.setattr(blocking, "_read_slot_headers_parallel", threaded)

    assert blocking._read_slot_headers(offsets) == expected
    threaded.assert_called_once_with(offsets)
    batched.assert_not_called()


@requires_rust_raw_block_io
def test_raw_block_core_rebuilds_free_space_from_checkpoint_entries(tmp_path):
    path = make_raw_block_file(tmp_path)
    # The entries are never written, so skip header verification.
    config = replace(make_raw_block_core_config(path), meta_verify_on_load=False)
    low, high, recovered = [encode_object_key(make_object_key(i)) for i in (41, 43, 42)]
    payload = b"already-committed"

    core = RawBlockCore(config)
    try:
        # Objects start after the format marker block.
        base = core.data_base_offset() + RAW_BLOCK_CI_BLOCK_ALIGN

        def entry(offset: int) -> dict[str, Any]:
            return {
                "offset": offset,
                "size": len(payload),
                "shape": [len(payload)],
                "dtype": "uint8",
                "fmt": "BINARY",
                "cached_positions": None,
            }

        # A checkpoint taken while the object between these two was still in
        # flight: its space is listed nowhere, so it must come back as free.
        applied = core.apply_loaded_state(
            {
                "version": 2,
                "device_path": str(path),
                "capacity_bytes": core.capacity_bytes,
                "block_align": core.block_align,
                "header_bytes": core.header_bytes,
                "meta_total_bytes": core.meta_total_bytes,
                "meta_magic": core.meta_magic_text,
                "meta_version": core.meta_version,
                "data_base_offset": base,
                "entries": {
                    low.encoded: entry(base),
                    high.encoded: entry(base + 2 * _OBJECT_BYTES),
                },
            }
        )

        assert applied is True
        status = core.report_status()
        assert status["indexed_key_count"] == 2
        assert (
            status["free_bytes"] == status["usable_capacity_bytes"] - 2 * _OBJECT_BYTES
        )

        assert core.put_many([recovered], [make_memory_obj(b"hole")]).results == [True]
        assert core.entry_offset(recovered.encoded) == base + _OBJECT_BYTES
    finally:
        core.close()


class _FakeRawDevice:
    def __init__(self, size_bytes: int = RAW_BLOCK_CI_CAPACITY_BYTES) -> None:
        self._size_bytes = int(size_bytes)
        self.batched_write_calls: list[
            tuple[list[int], list[int], list[int | None] | None]
        ] = []
        self.fixed_buffer_calls: list[tuple[list[int], list[int]]] = []
        self.registered_bytes = 0
        self.registration_error: Exception | None = None
        self.write_uring_calls: list[tuple[int, int, int, int | None]] = []
        self.batched_write_buffers: list[list[Any]] = []
        self._batch_results: dict[int, list[bool]] = {}

    def size_bytes(self) -> int:
        return self._size_bytes

    def pread_into(self, offset, out, payload_len, total_len=None):
        del offset, total_len
        out[:payload_len] = b"\x00" * payload_len

    def batched_read(self, offsets, buffers, total_lens) -> int:
        """Read zeros, as a never-written device does."""
        for buffer, total in zip(buffers, total_lens, strict=True):
            memoryview(buffer).cast("B")[:total] = b"\x00" * total
        self._batch_results[124] = [True] * len(offsets)
        return 124

    def pwrite_from_buffer(self, offset, data, payload_len=None, total_len=None):
        del offset, data, payload_len, total_len

    def batched_write(
        self,
        offsets: list[int],
        buffers: list[bytearray],
        total_lens: list[int],
        placement_ids: list[int | None] | None = None,
        payload_lens: list[int] | None = None,
    ) -> int:
        del payload_lens
        self.batched_write_calls.append((offsets, total_lens, placement_ids))
        self.batched_write_buffers.append(list(buffers))
        self._batch_results[123] = [True] * len(offsets)
        return 123

    def wait_iouring(self, batch_id: int) -> tuple[list[bool], list[tuple[int, str]]]:
        assert batch_id in (123, 124)  # a write or a read batch
        return self._batch_results.pop(batch_id), []

    def register_fixed_buffers(
        self,
        buffer_ptrs: list[int],
        buffer_sizes: list[int],
    ) -> None:
        self.fixed_buffer_calls.append((list(buffer_ptrs), list(buffer_sizes)))
        if self.registration_error is not None:
            raise self.registration_error
        self.registered_bytes = sum(buffer_sizes)

    def fixed_buffer_status(self) -> tuple[bool, int]:
        """Return successful registration state and bytes."""
        return self.registered_bytes > 0, self.registered_bytes

    def write_uring(
        self,
        offset: int,
        data: bytearray,
        payload_len: int,
        total_len: int,
        placement_id: int | None = None,
    ) -> None:
        del data
        self.write_uring_calls.append((offset, payload_len, total_len, placement_id))

    def close(self) -> None:
        self.registered_bytes = 0


def _make_fake_io_uring_core(
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    use_uring_cmd: bool = False,
    max_data_transfer_size: int = 0,
    meta_checkpoint_placement_id: int | None = None,
    fdp_slot_affinity_enabled: bool = False,
    enable_zero_copy: bool = False,
) -> tuple[RawBlockCore, _FakeRawDevice]:
    raw_devices: list[_FakeRawDevice] = []
    device_path = tmp_path / "ng0n1"

    def create_fake_device(path: str, **kwargs):
        del path, kwargs
        raw_device = _FakeRawDevice()
        raw_devices.append(raw_device)
        return raw_device

    monkeypatch.setitem(
        sys.modules,
        "lmcache_rust_raw_block_io",
        types.SimpleNamespace(RawBlockDevice=create_fake_device),
    )
    if use_uring_cmd:
        real_stat = raw_block_io_engine.os.stat

        def fake_stat(path: Any, *args: Any, **kwargs: Any) -> Any:
            if str(path) == str(device_path):
                return types.SimpleNamespace(st_mode=stat.S_IFCHR)
            return real_stat(path, *args, **kwargs)

        monkeypatch.setattr(
            raw_block_io_engine.os,
            "stat",
            fake_stat,
        )

    core = RawBlockCore(
        RawBlockCoreConfig(
            device_path=str(device_path),
            capacity_bytes=RAW_BLOCK_CI_CAPACITY_BYTES,
            block_align=RAW_BLOCK_CI_BLOCK_ALIGN,
            header_bytes=RAW_BLOCK_CI_HEADER_BYTES,
            use_odirect=False,
            enable_zero_copy=enable_zero_copy,
            meta_total_bytes=RAW_BLOCK_CI_META_TOTAL_BYTES,
            meta_magic=b"LMCIDX01",
            meta_version=1,
            meta_checkpoint_interval_sec=60,
            meta_idle_quiet_ms=0,
            meta_enable_periodic=False,
            load_checkpoint_on_init=True,
            meta_verify_on_load=True,
            io_engine="io_uring",
            iouring_queue_depth=8,
            use_uring_cmd=use_uring_cmd,
            max_data_transfer_size=max_data_transfer_size,
            meta_checkpoint_placement_id=meta_checkpoint_placement_id,
            fdp_slot_affinity_enabled=fdp_slot_affinity_enabled,
        )
    )
    raw_device = raw_devices[0]
    # Count only the test's own writes, not startup's format marker.
    raw_device.batched_write_calls.clear()
    raw_device.batched_write_buffers.clear()
    raw_device.write_uring_calls.clear()
    return core, raw_device


def test_raw_block_core_register_io_range_splits_at_one_gib(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    core, raw_device = _make_fake_io_uring_core(tmp_path, monkeypatch)
    base_ptr = 0x4000
    one_gib = 1 << 30

    try:
        assert core.report_status()["fixed_buffers_registered"] is False
        assert core.report_status()["fixed_buffer_registered_bytes"] == 0
        core.register_io_buffer_range(base_ptr, 2 * one_gib + 4096)

        assert raw_device.fixed_buffer_calls == [
            (
                [base_ptr, base_ptr + one_gib, base_ptr + 2 * one_gib],
                [one_gib, one_gib, 4096],
            )
        ]
        status = core.report_status()
        assert status["fixed_buffers_registered"] is True
        assert status["fixed_buffer_registered_bytes"] == 2 * one_gib + 4096
    finally:
        core.close()

    status = core.report_status()
    assert status["fixed_buffers_registered"] is False
    assert status["fixed_buffer_registered_bytes"] == 0


def test_raw_block_core_reports_failed_registration(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    core, raw_device = _make_fake_io_uring_core(tmp_path, monkeypatch)
    raw_device.registration_error = RuntimeError("memlock exhausted")
    try:
        with pytest.raises(RuntimeError, match="memlock exhausted"):
            core.register_io_buffer_range(0x4000, 4096)

        status = core.report_status()
        assert status["is_healthy"] is True
        assert status["fixed_buffers_registered"] is False
        assert status["fixed_buffer_registered_bytes"] == 0
    finally:
        core.close()


def test_raw_block_core_checkpoint_uses_metadata_placement_id(tmp_path, monkeypatch):
    core, raw_device = _make_fake_io_uring_core(
        tmp_path,
        monkeypatch,
        use_uring_cmd=True,
        max_data_transfer_size=RAW_BLOCK_CI_BLOCK_ALIGN,
        meta_checkpoint_placement_id=7,
    )
    spec = encode_object_key(make_object_key(505))

    try:
        assert core.put_many([spec], [make_memory_obj(b"checkpoint")]).results == [True]
        core.checkpoint_now()

        checkpoint_calls = raw_device.batched_write_calls[1:]
        assert checkpoint_calls
        assert checkpoint_calls[-1][2] == [7, 7]
    finally:
        core.close()


def test_raw_block_core_checkpoint_batches_padded_metadata_write(tmp_path, monkeypatch):
    core, raw_device = _make_fake_io_uring_core(tmp_path, monkeypatch)
    spec = encode_object_key(make_object_key(506))

    assert core.put_many([spec], [make_memory_obj(b"data")]).results == [True]
    put_call_count = len(raw_device.batched_write_calls)
    core.close()

    # The metadata checkpoint payload is padded up to block_align, so it is the
    # write where payload_len < total_len. It must be submitted through
    # batched_write rather than the per-entry write_uring fallback.
    assert len(raw_device.batched_write_calls) > put_call_count
    assert raw_device.write_uring_calls == []


def test_raw_block_core_checkpoint_placement_requires_uring_cmd(tmp_path, monkeypatch):
    with pytest.raises(ValueError, match="meta_checkpoint_placement_id requires"):
        _make_fake_io_uring_core(
            tmp_path,
            monkeypatch,
            meta_checkpoint_placement_id=7,
        )


def test_raw_block_core_checkpoint_rejects_zero_metadata_placement_id(
    tmp_path, monkeypatch
):
    with pytest.raises(ValueError, match="placement identifier 0"):
        _make_fake_io_uring_core(
            tmp_path,
            monkeypatch,
            meta_checkpoint_placement_id=0,
        )


def test_raw_block_core_put_many_preserves_none_and_positive_placement(
    tmp_path, monkeypatch
):
    core, raw_device = _make_fake_io_uring_core(tmp_path, monkeypatch)
    try:
        specs = [encode_object_key(make_object_key(500 + i)) for i in range(2)]
        put_result = core.put_many(
            specs,
            [make_memory_obj(b"a"), make_memory_obj(b"b")],
            placement_ids=[None, 1],
        )

        assert put_result.results == [True, True]
        # The io_uring path submits the whole batch at once, so both keys share
        # one submission and each key's header/payload entries carry that key's
        # placement identifier.
        assert [call[2] for call in raw_device.batched_write_calls] == [
            [None, None, 1, 1],
        ]
    finally:
        core.close()


def test_raw_block_core_put_many_rejects_zero_placement_before_io(
    tmp_path, monkeypatch
):
    core, raw_device = _make_fake_io_uring_core(tmp_path, monkeypatch)
    spec = encode_object_key(make_object_key(502))

    try:
        with pytest.raises(ValueError, match="placement identifier 0"):
            core.put_many([spec], [make_memory_obj(b"data")], placement_ids=[0])

        assert raw_device.batched_write_calls == []
    finally:
        core.close()


def test_raw_block_core_put_many_sets_same_placement_for_header_and_payload(
    tmp_path, monkeypatch
):
    core, raw_device = _make_fake_io_uring_core(tmp_path, monkeypatch)
    spec = encode_object_key(make_object_key(503))

    try:
        assert core.put_many(
            [spec], [make_memory_obj(b"data")], placement_ids=[1]
        ).results == [True]
        assert [call[2] for call in raw_device.batched_write_calls] == [[1, 1]]
    finally:
        core.close()


def test_raw_block_core_put_many_chunks_uring_cmd_with_placement_ids(
    tmp_path, monkeypatch
):
    core, raw_device = _make_fake_io_uring_core(
        tmp_path,
        monkeypatch,
        use_uring_cmd=True,
        max_data_transfer_size=RAW_BLOCK_CI_BLOCK_ALIGN,
    )
    spec = encode_object_key(make_object_key(504))

    try:
        assert core.put_many(
            [spec],
            [make_memory_obj(b"x" * (RAW_BLOCK_CI_BLOCK_ALIGN * 2))],
            placement_ids=[7],
        ).results == [True]

        assert len(raw_device.batched_write_calls) == 1
        _, total_lens, placement_ids = raw_device.batched_write_calls[0]
        assert total_lens == [
            RAW_BLOCK_CI_BLOCK_ALIGN,
            RAW_BLOCK_CI_BLOCK_ALIGN,
            RAW_BLOCK_CI_BLOCK_ALIGN,
        ]
        assert placement_ids == [7, 7, 7]
    finally:
        core.close()


def test_raw_block_core_put_many_batches_uring_cmd_keys_into_one_submission(
    tmp_path, monkeypatch
):
    # The io_uring_cmd path splits every write by max_data_transfer_size, so a
    # multi-key batch has to expand each key into a variable number of chunks
    # and still carry that key's placement id on each of them.
    core, raw_device = _make_fake_io_uring_core(
        tmp_path,
        monkeypatch,
        use_uring_cmd=True,
        max_data_transfer_size=RAW_BLOCK_CI_BLOCK_ALIGN,
    )
    specs = [encode_object_key(make_object_key(i)) for i in range(510, 513)]
    payloads = [
        b"a" * (RAW_BLOCK_CI_BLOCK_ALIGN * 2),  # aligned -> 2 payload chunks
        b"b" * (RAW_BLOCK_CI_BLOCK_ALIGN + 904),  # unaligned -> padded to 2
        b"c" * RAW_BLOCK_CI_BLOCK_ALIGN,  # aligned -> 1 payload chunk
    ]

    try:
        result = core.put_many(
            specs,
            [make_memory_obj(payload) for payload in payloads],
            placement_ids=[7, 8, 9],
        )

        assert result.results == [True] * 3
        assert result.stored_keys == [spec.encoded for spec in specs]

        # All three keys share a single submission.
        assert len(raw_device.batched_write_calls) == 1
        offsets, total_lens, placement_ids = raw_device.batched_write_calls[0]

        # Per key: one header chunk plus ceil(padded_payload / mdts) chunks.
        assert total_lens == [RAW_BLOCK_CI_BLOCK_ALIGN] * 8
        assert placement_ids == [7, 7, 7, 8, 8, 8, 9, 9]

        # Passthrough rejects unaligned chunks, and no two entries may target
        # the same device offset.
        assert all(offset % RAW_BLOCK_CI_BLOCK_ALIGN == 0 for offset in offsets)
        assert len(set(offsets)) == 8
    finally:
        core.close()


def test_raw_block_core_uring_cmd_padded_write_uses_physical_allocation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Padded passthrough writes submit the object's memory, not a copy."""
    core, raw_device = _make_fake_io_uring_core(
        tmp_path,
        monkeypatch,
        use_uring_cmd=True,
        max_data_transfer_size=RAW_BLOCK_CI_BLOCK_ALIGN,
        enable_zero_copy=True,
    )
    spec = encode_object_key(make_object_key(520))
    payload = b"b" * (RAW_BLOCK_CI_BLOCK_ALIGN + 904)
    obj = make_aligned_memory_obj(payload)

    try:
        assert core.put_many([spec], [obj]).results == [True]

        start = obj.data_ptr
        end = start + 2 * RAW_BLOCK_CI_BLOCK_ALIGN
        # Header chunks may be read-only; only writable payload views matter.
        addresses = [
            _buffer_address(buf)
            for buf in raw_device.batched_write_buffers[0]
            if not memoryview(buf).readonly
        ]
        assert sorted(addr for addr in addresses if start <= addr < end) == [
            start,
            start + RAW_BLOCK_CI_BLOCK_ALIGN,
        ]
        assert memory_obj_bytes(obj) == payload
        assert _allocation_tail_bytes(obj, len(payload)) == bytes(
            2 * RAW_BLOCK_CI_BLOCK_ALIGN - len(payload)
        )
    finally:
        core.close()


@pytest.mark.parametrize("span", [1000, 2000, 4096])
def test_raw_block_core_uring_cmd_read_uses_physical_allocation_when_it_fits(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, span: int
) -> None:
    """Read directly only when the allocation covers the complete transfer."""
    core, device = _make_fake_io_uring_core(
        tmp_path,
        monkeypatch,
        use_uring_cmd=True,
        max_data_transfer_size=RAW_BLOCK_CI_BLOCK_ALIGN,
        enable_zero_copy=True,
    )
    spec = encode_object_key(make_object_key(901))
    payload = b"r" * 1000
    destination = make_aligned_memory_obj(b"\xa5" * 1000, span_bytes=span)
    try:
        assert core.put_many([spec], [make_aligned_memory_obj(payload)]).results == [
            True
        ]
        recorder = _RecordingUringCmdRawDevice()
        recorder.read_data = payload + bytes(3096)
        with (
            patch.object(device, "batched_read", recorder.batched_read, create=True),
            patch.object(device, "wait_iouring", recorder.wait_iouring),
        ):
            assert core.load_many_into([spec.encoded], [destination]) == [True]
        assert memory_obj_bytes(destination) == payload
        direct = _buffer_address(recorder.read_buffers[0]) == destination.data_ptr
        assert direct == (span == 4096)
        expected_tail = bytes(3096) if direct else b"\xa5" * 3096
        assert ctypes.string_at(destination.data_ptr + 1000, 3096) == expected_tail
        assert ctypes.string_at(destination.data_ptr + 4096, 16) == b"\xa5" * 16
    finally:
        core.close()


def test_raw_block_core_uring_cmd_aligned_write_keeps_source(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An aligned payload is submitted from its own memory, unchanged."""
    core, device = _make_fake_io_uring_core(
        tmp_path,
        monkeypatch,
        use_uring_cmd=True,
        max_data_transfer_size=RAW_BLOCK_CI_BLOCK_ALIGN,
        enable_zero_copy=True,
    )
    source = make_aligned_memory_obj(b"a" * 4096)
    try:
        spec = encode_object_key(make_object_key(902))
        assert core.put_many([spec], [source]).results == [True]
        payload_view = device.batched_write_buffers[0][-1]
        assert _buffer_address(payload_view) == source.data_ptr
        assert bytes(payload_view) == b"a" * 4096
        assert ctypes.string_at(source.data_ptr + 4096, 16) == b"\xa5" * 16
    finally:
        core.close()


def _put_separated(
    core: RawBlockCore, keys: list[Any], placement_ids: list[int | None]
) -> list[int]:
    """Store one-block objects with a live separator after each, so freeing
    them leaves separate equal-length holes instead of one coalesced extent."""
    offsets = []
    for n, (key, placement_id) in enumerate(zip(keys, placement_ids, strict=True)):
        separator = encode_object_key(
            make_object_key(9000 + key.slot_identity % 997 + n)
        )
        assert core.put_many(
            [key, separator],
            [make_memory_obj(b"a"), make_memory_obj(b"s")],
            placement_ids=[placement_id, None],
        ).results == [True, True]
        offset = core.entry_offset(key.encoded)
        assert offset is not None
        offsets.append(offset)
    return offsets


def test_raw_block_core_reuses_free_slot_with_matching_placement_id(
    tmp_path, monkeypatch
):
    core, _ = _make_fake_io_uring_core(
        tmp_path,
        monkeypatch,
        fdp_slot_affinity_enabled=True,
    )
    first, second, replacement = [
        encode_object_key(make_object_key(600 + i)) for i in range(3)
    ]

    try:
        _, second_offset = _put_separated(core, [first, second], [1, 7])
        assert core.delete_many([first.encoded, second.encoded]) == [True, True]
        # Both holes fit; the one last written with placement 7 wins.
        assert core.put_many(
            [replacement],
            [make_memory_obj(b"c")],
            placement_ids=[7],
        ).results == [True]

        assert core.entry_offset(replacement.encoded) == second_offset
        status = core.report_status()
        assert status["fdp_slot_affinity_hit_count"] == 1
        assert status["fdp_slot_affinity_fallback_count"] == 0
    finally:
        core.close()


def test_raw_block_core_falls_back_and_rebinds_slot_placement_id(tmp_path, monkeypatch):
    core, _ = _make_fake_io_uring_core(
        tmp_path,
        monkeypatch,
        fdp_slot_affinity_enabled=True,
    )
    first, second, fallback, replacement = [
        encode_object_key(make_object_key(610 + i)) for i in range(4)
    ]

    try:
        _put_separated(core, [first, second], [1, 7])
        assert core.delete_many([first.encoded, second.encoded]) == [True, True]
        assert core.put_many(
            [fallback],
            [make_memory_obj(b"c")],
            placement_ids=[9],
        ).results == [True]
        fallback_offset = core.entry_offset(fallback.encoded)

        # The reused hole now carries placement 9.
        assert core.delete_many([fallback.encoded]) == [True]
        assert core.put_many(
            [replacement],
            [make_memory_obj(b"d")],
            placement_ids=[9],
        ).results == [True]
        assert core.entry_offset(replacement.encoded) == fallback_offset

        status = core.report_status()
        assert status["fdp_slot_affinity_hit_count"] == 1
        assert status["fdp_slot_affinity_fallback_count"] == 1
    finally:
        core.close()


def test_raw_block_core_slot_affinity_off_ignores_placement_ids(tmp_path, monkeypatch):
    core, _ = _make_fake_io_uring_core(tmp_path, monkeypatch)
    first, second, replacement = [
        encode_object_key(make_object_key(620 + i)) for i in range(3)
    ]

    try:
        _, second_offset = _put_separated(core, [first, second], [7, 1])
        assert core.delete_many([first.encoded, second.encoded]) == [True, True]
        assert core.put_many(
            [replacement],
            [make_memory_obj(b"c")],
            placement_ids=[7],
        ).results == [True]

        # Equal holes: the last freed is taken, whatever its placement.
        assert core.entry_offset(replacement.encoded) == second_offset
        status = core.report_status()
        assert status["fdp_slot_affinity_enabled"] is False
        assert status["fdp_slot_affinity_hit_count"] == 0
        assert status["fdp_slot_affinity_fallback_count"] == 0
    finally:
        core.close()


def test_raw_block_core_omitted_placement_clears_previous_affinity(
    tmp_path, monkeypatch
):
    core, _ = _make_fake_io_uring_core(
        tmp_path,
        monkeypatch,
        fdp_slot_affinity_enabled=True,
    )
    first, unplaced, replacement = [
        encode_object_key(make_object_key(630 + i)) for i in range(3)
    ]

    try:
        (first_offset,) = _put_separated(core, [first], [1])
        assert core.delete_many([first.encoded]) == [True]
        assert core.put_many([unplaced], [make_memory_obj(b"c")]).results == [True]
        assert core.entry_offset(unplaced.encoded) == first_offset
        assert core.delete_many([unplaced.encoded]) == [True]

        assert core.put_many(
            [replacement],
            [make_memory_obj(b"d")],
            placement_ids=[1],
        ).results == [True]
        assert core.entry_offset(replacement.encoded) == first_offset

        status = core.report_status()
        assert status["fdp_slot_affinity_hit_count"] == 0
        assert status["fdp_slot_affinity_fallback_count"] == 1
    finally:
        core.close()


@requires_rust_raw_block_io
def test_raw_block_core_does_not_restore_slot_affinity_from_checkpoint(tmp_path):
    path = make_raw_block_file(tmp_path)
    config = dataclasses.replace(
        make_raw_block_core_config(path),
        fdp_slot_affinity_enabled=True,
    )
    original = encode_object_key(make_object_key(640))
    replacement = encode_object_key(make_object_key(641))

    core = RawBlockCore(config)
    try:
        assert core.put_many(
            [original],
            [make_memory_obj(b"before-restart")],
            placement_ids=[7],
        ).results == [True]
        original_offset = core.entry_offset(original.encoded)
        assert original_offset is not None
        core.checkpoint_now()
    finally:
        core.close()

    recovered = RawBlockCore(config)
    try:
        assert recovered.delete_many([original.encoded]) == [True]
        assert recovered.put_many(
            [replacement],
            [make_memory_obj(b"after-restart")],
            placement_ids=[7],
        ).results == [True]
        assert recovered.entry_offset(replacement.encoded) == original_offset

        status = recovered.report_status()
        assert status["fdp_slot_affinity_hit_count"] == 0
        assert status["fdp_slot_affinity_fallback_count"] == 1
    finally:
        recovered.close()


def _make_recovery_core(
    specs: list[Any],
    *,
    io_engine: str = "io_uring",
    use_uring_cmd: bool = False,
    max_batch_size: int | None = None,
) -> RawBlockCore:
    """Build a minimal RawBlockCore for recovery dispatch tests.

    Args:
        specs: Key specs whose entries populate the in-memory index.
        io_engine: Engine name recorded on the core. Dispatch ignores it, so
            tests can pair a name with a different batching capability.
        use_uring_cmd: Whether the core reports NVMe passthrough mode.
        max_batch_size: Engine batching capability. Derived from ``io_engine``
            when omitted.
    """
    core = object.__new__(RawBlockCore)
    core._lock = threading.Lock()
    core._index = {
        spec.encoded: type(
            "Entry", (), {"offset": 4096 * (i + 1), "size": 64, "generation": 0}
        )()
        for i, spec in enumerate(specs)
    }
    core._lock_refcnt = {}
    core._meta_dirty_total = 0
    core.io_engine = io_engine
    if max_batch_size is None:
        max_batch_size = 1 if io_engine == "posix" else 4
    core._io_engine = Mock(max_batch_size=max_batch_size)
    core.use_uring_cmd = use_uring_cmd
    core._recovery_read_threads = 1
    return core


def _make_iouring_header_core(queue_depth: int = 256) -> RawBlockCore:
    """Build a minimal RawBlockCore for batched slot-header reads."""
    core = object.__new__(RawBlockCore)
    core._lock = threading.Lock()
    core._inflight_io_count = 0
    core._last_io_ts = 0.0
    core.block_align = 4096
    core.header_bytes = 4096
    core._io_engine = raw_block_io_engine.IoUringBlockIO(
        "/dev/fake",
        use_odirect=False,
        use_uring_cmd=False,
        io_engine="io_uring",
        iouring_queue_depth=queue_depth,
        block_align=core.block_align,
    )
    return core


def _slot_header(
    core: RawBlockCore, identity: int, payload_len: int, generation: int = 0
) -> bytes:
    header = bytearray(core.header_bytes)
    header[0:8] = b"LMCBLK01"
    header[8:16] = int(identity).to_bytes(8, "little")
    header[16:24] = int(payload_len).to_bytes(8, "little")
    header[24:32] = int(generation).to_bytes(8, "little")
    return bytes(header)


def test_read_slot_headers_batched_reads_and_decodes_one_batch() -> None:
    # White-box: single-batch decode and the batch_id -> wait_iouring wiring have
    # no public projection, so this asserts the io_uring read path directly.
    core = _make_iouring_header_core()
    offsets = [4096, 8192]
    expected = [(0xCAFE, 128, 0), (0xBEEF, 256, 0)]
    raw_dev = Mock()

    def batched_read(
        batch_offsets: list[int],
        buffers: list[memoryview],
        total_lens: list[int],
    ) -> int:
        assert batch_offsets == offsets
        assert total_lens == [core.header_bytes, core.header_bytes]
        for buffer, header in zip(
            buffers,
            [_slot_header(core, identity, size) for identity, size, _ in expected],
            strict=True,
        ):
            buffer[:] = header
        return 77

    raw_dev.batched_read.side_effect = batched_read
    raw_dev.wait_iouring.return_value = ([True, True], [])
    raw_dev.worker_error.return_value = None
    core._io_engine._raw = raw_dev  # type: ignore[union-attr]

    assert core._read_slot_headers_batched(offsets) == expected
    raw_dev.wait_iouring.assert_called_once_with(77)


def test_read_slot_headers_batched_splits_by_iouring_queue_depth() -> None:
    # White-box: queue_depth batching has no public projection; the only
    # observable is the batched_read call pattern, so assert it directly.
    core = _make_iouring_header_core(queue_depth=2)
    offsets = [4096, 8192, 12288, 16384, 20480]
    seen_batches: list[list[int]] = []
    raw_dev = Mock()

    def batched_read(
        batch_offsets: list[int],
        buffers: list[memoryview],
        total_lens: list[int],
    ) -> int:
        seen_batches.append(list(batch_offsets))
        for offset, buffer in zip(batch_offsets, buffers, strict=True):
            buffer[:] = _slot_header(core, offset, 64)
        return len(seen_batches)

    raw_dev.batched_read.side_effect = batched_read
    raw_dev.wait_iouring.side_effect = [
        ([True, True], []),
        ([True, True], []),
        ([True], []),
    ]
    raw_dev.worker_error.return_value = None
    core._io_engine._raw = raw_dev  # type: ignore[union-attr]

    assert core._read_slot_headers_batched(offsets) == [
        (4096, 64, 0),
        (8192, 64, 0),
        (12288, 64, 0),
        (16384, 64, 0),
        (20480, 64, 0),
    ]
    assert seen_batches == [[4096, 8192], [12288, 16384], [20480]]
    assert raw_dev.wait_iouring.call_count == 3


@pytest.mark.parametrize("failure_kind", ["submission", "count"])
def test_read_slot_headers_batched_falls_back_per_slot_on_batch_error(
    monkeypatch: pytest.MonkeyPatch,
    failure_kind: str,
) -> None:
    # White-box: per-slot fallback isolation has no public projection; the only
    # observable is the per-slot re-read pattern, so assert it directly.
    core = _make_iouring_header_core()
    raw_dev = Mock()
    raw_dev.batched_read.return_value = 77
    if failure_kind == "submission":
        raw_dev.batched_read.side_effect = RuntimeError("read failed")
    else:
        raw_dev.wait_iouring.return_value = ([True], [])
    core._io_engine._raw = raw_dev  # type: ignore[union-attr]
    read_mock = Mock(side_effect=[(1, 64, 0), None, (3, 64, 0)])
    monkeypatch.setattr(core, "_read_slot_header", read_mock)

    assert core._read_slot_headers_batched([4096, 8192, 12288]) == [
        (1, 64, 0),
        None,
        (3, 64, 0),
    ]
    assert read_mock.call_args_list == [
        call(4096),
        call(8192),
        call(12288),
    ]


@pytest.mark.parametrize("retry_header", [(2, 64, 0), None])
def test_read_slot_headers_batched_retries_only_failed_completion(
    monkeypatch: pytest.MonkeyPatch,
    retry_header: tuple[int, int, int] | None,
) -> None:
    """Retry a failed slot without rereading a successfully completed header."""
    core = _make_iouring_header_core()
    raw_dev = Mock()

    def batched_read(
        offsets: list[int],
        buffers: list[memoryview],
        total_lens: list[int],
    ) -> int:
        assert offsets == [4096, 8192]
        assert total_lens == [core.header_bytes] * 2
        buffers[0][:] = _slot_header(core, 1, 64)
        # The failed read leaves its newly allocated buffer untouched.
        assert bytes(buffers[1]) == bytes(core.header_bytes)
        return 77

    raw_dev.batched_read.side_effect = batched_read
    raw_dev.wait_iouring.return_value = ([True, False], [(1, "transient read error")])
    raw_dev.worker_error.return_value = None
    core._io_engine._raw = raw_dev  # type: ignore[union-attr]
    read_mock = Mock(return_value=retry_header)
    monkeypatch.setattr(core, "_read_slot_header", read_mock)

    assert core._read_slot_headers_batched([4096, 8192]) == [
        (1, 64, 0),
        retry_header,
    ]
    read_mock.assert_called_once_with(8192)
    raw_dev.wait_iouring.assert_called_once_with(77)


def test_validate_loaded_entries_iouring_multi_entry_uses_batched_reader(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    specs = [encode_object_key(make_object_key(i)) for i in range(3)]
    core = _make_recovery_core(specs)
    expected_offsets = [4096, 8192, 12288]
    batched_mock = Mock(return_value=[(spec.slot_identity, 64, 0) for spec in specs])
    monkeypatch.setattr(core, "_read_slot_headers_batched", batched_mock)
    read_mock = Mock()
    monkeypatch.setattr(core, "_read_slot_header", read_mock)

    core._validate_loaded_entries()

    batched_mock.assert_called_once_with(expected_offsets)
    read_mock.assert_not_called()
    assert list(core._index) == [spec.encoded for spec in specs]


def test_validate_loaded_entries_uring_cmd_uses_batched_reader(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    specs = [encode_object_key(make_object_key(i)) for i in range(3)]
    core = _make_recovery_core(specs, use_uring_cmd=True)
    expected_offsets = [4096, 8192, 12288]
    batched_mock = Mock(return_value=[(spec.slot_identity, 64, 0) for spec in specs])
    monkeypatch.setattr(core, "_read_slot_headers_batched", batched_mock)
    read_mock = Mock()
    monkeypatch.setattr(core, "_read_slot_header", read_mock)

    core._validate_loaded_entries()

    batched_mock.assert_called_once_with(expected_offsets)
    read_mock.assert_not_called()
    assert list(core._index) == [spec.encoded for spec in specs]


def _fragmented_uring_cmd_core(tmp_path: Path, fake: _RecordingRawDevice):
    """io_uring_cmd core whose free space is four separate 8 KiB holes."""
    hole = RAW_BLOCK_CI_HEADER_BYTES + 4096
    with patch.object(IoUringBlockIO, "validate_uring_cmd_device"):
        core = _make_core_with_fake(
            tmp_path / "raw-block",
            fake,
            "io_uring",
            capacity_bytes=_DATA_START + 8 * hole,
            use_uring_cmd=True,
            max_data_transfer_size=4096,
        )
    fillers = [encode_object_key(make_object_key(800 + i)) for i in range(8)]
    assert (
        core.put_many(
            fillers, [make_memory_obj(bytes([i]) * 4096) for i in range(8)]
        ).results
        == [True] * 8
    )
    assert core.delete_many([k.encoded for k in fillers[::2]]) == [True] * 4
    return core, fillers[1::2]


@pytest.mark.no_shared_allocator
@requires_rust_raw_block_io
def test_uecc_after_delete_retires_the_freed_space(tmp_path: Path) -> None:
    """A late UECC on space already freed by an unlocked delete still retires
    it, so later stores do not land on the unreadable range."""
    fake = _RecordingRawDevice(size=RAW_BLOCK_CI_CAPACITY_BYTES)
    with patch.object(IoUringBlockIO, "validate_uring_cmd_device"):
        core = _make_core_with_fake(
            tmp_path / "raw-block",
            fake,
            "io_uring",
            use_uring_cmd=True,
            max_data_transfer_size=4096,
        )
    old_key, new_key = [encode_object_key(make_object_key(i)) for i in (850, 851)]
    obj = make_memory_obj(b"x" * 4096)
    wait = fake.wait_iouring_exceptions

    def delete_before_completion(
        batch_id: int,
    ) -> tuple[list[bool], list[tuple[int, BaseException]]]:
        result = wait(batch_id)
        if result[1]:
            assert core.delete_many([old_key.encoded]) == [True]
        return result

    try:
        assert core.put_many([old_key], [obj]).results == [True]
        failed_offset = core.entry_offset(old_key.encoded)
        assert failed_offset is not None
        failed = [(failed_offset, _allocated(core, [old_key.encoded])[0])]
        fake.uecc_on_next_wait_batch = True
        with patch.object(
            fake, "wait_iouring_exceptions", side_effect=delete_before_completion
        ):
            assert core.load_many_into(
                [old_key.encoded], [make_empty_memory_obj(4096)]
            ) == [False]
        assert core.report_status()["quarantined_bytes"] == sum(n for _, n in failed)
        assert core.put_many([new_key], [obj]).results == [True]
        offset = core.entry_offset(new_key.encoded)
        assert offset is not None
        assert all(not (o <= offset < o + n) for o, n in failed)
    finally:
        core.close()


def _uring_cmd_core(tmp_path: Path, fake: _RecordingRawDevice, **overrides: Any):
    with patch.object(IoUringBlockIO, "validate_uring_cmd_device"):
        return _make_core_with_fake(
            tmp_path / "raw-block",
            fake,
            "io_uring",
            use_uring_cmd=True,
            max_data_transfer_size=4096,
            **overrides,
        )


@pytest.mark.no_shared_allocator
@requires_rust_raw_block_io
def test_uecc_cancels_a_write_in_flight_over_the_failed_space(tmp_path: Path) -> None:
    """A store that reused the failed space and is still being written must not
    commit once that space is retired."""
    fake = _RecordingRawDevice(size=RAW_BLOCK_CI_CAPACITY_BYTES)
    core = _uring_cmd_core(tmp_path, fake)
    old_key, new_key = [encode_object_key(make_object_key(i)) for i in (880, 881)]
    obj = make_memory_obj(b"x" * 4096)
    wait = fake.wait_iouring_exceptions
    real_write = fake.batched_write
    write_started, release_write = threading.Event(), threading.Event()
    results: list[list[bool]] = []

    def blocking_write(*args: Any, **kwargs: Any) -> int:
        # The new key's header and payload over the failed space (the delete's
        # one-entry header invalidation goes through).
        if failed_offset in args[0] and len(args[0]) > 1:
            write_started.set()
            assert release_write.wait(10)
        return real_write(*args, **kwargs)

    def finish_while_reused(
        batch_id: int,
    ) -> tuple[list[bool], list[tuple[int, BaseException]]]:
        result = wait(batch_id)
        if result[1]:
            assert core.delete_many([old_key.encoded]) == [True]
            store = threading.Thread(
                target=lambda: results.append(core.put_many([new_key], [obj]).results)
            )
            store.start()
            threads.append(store)
            assert write_started.wait(10)
        return result

    threads: list[threading.Thread] = []
    try:
        assert core.put_many([old_key], [obj]).results == [True]
        failed_offset = core.entry_offset(old_key.encoded)
        fake.uecc_on_next_wait_batch = True
        with (
            patch.object(fake, "batched_write", side_effect=blocking_write),
            patch.object(
                fake, "wait_iouring_exceptions", side_effect=finish_while_reused
            ),
        ):
            assert core.load_many_into(
                [old_key.encoded], [make_empty_memory_obj(4096)]
            ) == [False]
            release_write.set()
            threads[0].join(10)
        assert results == [[False]]
        assert core.exists_many([new_key.encoded]) == [False]
        status = core.report_status()
        assert status["quarantined_bytes"] > 0
        # The cancelled write's space stays retired, not free.
        assert status["allocated_bytes"] == sum(
            _allocated(core, core.snapshot_indexed_keys())
        )
    finally:
        release_write.set()
        core.close()


@pytest.mark.no_shared_allocator
@requires_rust_raw_block_io
def test_multi_extent_uring_cmd_writes_split_at_extent_boundaries(
    tmp_path: Path,
) -> None:
    fake = _RecordingRawDevice(size=RAW_BLOCK_CI_CAPACITY_BYTES)
    core, _ = _fragmented_uring_cmd_core(tmp_path, fake)
    key = encode_object_key(make_object_key(820))
    payload = bytes(range(256)) * 48  # 12 KiB: needs two holes
    try:
        assert core.put_many([key], [make_memory_obj(payload)]).results == [True]
        extents = core.entry_extents(key.encoded)
        assert extents is not None and len(extents) == 2
        (first, first_len), (second, second_len) = extents
        assert first_len == second_len == RAW_BLOCK_CI_HEADER_BYTES + 4096
        call = fake.batched_write_calls[-1]
        # Header, then the payload continues after it and into the second
        # extent, every request aligned and at most the transfer size.
        assert call.offsets == [
            first,
            first + RAW_BLOCK_CI_HEADER_BYTES,
            second,
            second + 4096,
        ]
        assert call.total_lens == [4096] * 4
        loaded = make_empty_memory_obj(len(payload))
        assert core.load_many_into([key.encoded], [loaded]) == [True]
        assert memory_obj_bytes(loaded) == payload
        assert fake.last_read_offsets == call.offsets[1:]
    finally:
        core.close()


@pytest.mark.no_shared_allocator
@requires_rust_raw_block_io
def test_uecc_in_a_later_extent_quarantines_the_whole_object(
    tmp_path: Path,
) -> None:
    fake = _RecordingRawDevice(size=RAW_BLOCK_CI_CAPACITY_BYTES)
    core, kept = _fragmented_uring_cmd_core(tmp_path, fake)
    big = encode_object_key(make_object_key(830))
    payload = b"q" * (12 * 1024)
    try:
        assert core.put_many([big], [make_memory_obj(payload)]).results == [True]
        extents = core.entry_extents(big.encoded)
        assert extents is not None and len(extents) == 2
        # Reads: three chunks of the big object then one of the kept one; the
        # fake fails the middle one, inside the big object's second extent.
        assert core.exists_many([big.encoded, kept[0].encoded], lock=True) == [
            True,
            True,
        ]
        fake.uecc_on_next_wait_batch = True
        targets = [make_empty_memory_obj(len(payload)), make_empty_memory_obj(4096)]
        assert core.load_many_into([big.encoded, kept[0].encoded], targets) == [
            False,
            True,
        ]
        assert extents[1][0] <= fake.last_read_offsets[2] < sum(extents[1])
        core.unlock_many([big.encoded, kept[0].encoded])
        status = core.report_status()
        assert status["quarantined_range_count"] == 2
        assert status["quarantined_bytes"] == sum(n for _, n in extents)
        assert core.exists_many([big.encoded]) == [False]
        # The two remaining holes are reusable; the retired ones are not.
        for i in range(2):
            spec = encode_object_key(make_object_key(840 + i))
            assert core.put_many([spec], [make_memory_obj(b"n" * 4096)]).results == [
                True
            ]
            offset = core.entry_offset(spec.encoded)
            assert all(not (o <= offset < o + n) for o, n in extents)
        spec = encode_object_key(make_object_key(842))
        assert core.put_many([spec], [make_memory_obj(b"n")]).results == [False]
    finally:
        core.close()


@pytest.mark.no_shared_allocator
@pytest.mark.parametrize("use_uring_cmd", [False, True], ids=["uring", "uring-cmd"])
def test_multi_extent_segments_stay_inside_the_source_allocation(
    tmp_path: Path, use_uring_cmd: bool
) -> None:
    """io_uring fixed buffers apply to a request only when its whole range lies
    in one registered region. Every payload segment of a multi-extent object
    must therefore be a slice of the object's own L1 allocation, in order."""
    fake = _RecordingRawDevice(size=RAW_BLOCK_CI_CAPACITY_BYTES)
    hole = RAW_BLOCK_CI_HEADER_BYTES + 4096
    with patch.object(IoUringBlockIO, "validate_uring_cmd_device"):
        core = _make_core_with_fake(
            tmp_path / "raw-block",
            fake,
            "io_uring",
            capacity_bytes=_DATA_START + 4 * hole,
            use_odirect=True,
            enable_zero_copy=True,
            use_uring_cmd=use_uring_cmd,
            max_data_transfer_size=4096 if use_uring_cmd else 0,
        )
    fillers = [encode_object_key(make_object_key(860 + i)) for i in range(4)]
    try:
        assert (
            core.put_many(
                fillers, [make_memory_obj(b"f" * 4096) for _ in range(4)]
            ).results
            == [True] * 4
        )
        assert core.delete_many([fillers[0].encoded, fillers[2].encoded]) == [True] * 2
        key = encode_object_key(make_object_key(870))
        payload = (bytes(range(256)) * 48)[:-100]  # 12 KiB minus padding
        source = make_aligned_memory_obj(payload)
        assert core.put_many([key], [source]).results == [True]
        assert len(core.entry_extents(key.encoded) or []) == 2

        call = fake.batched_write_calls[-1]
        span = (len(payload) + 4095) // 4096 * 4096
        payload_addrs = call.buffer_addresses[1:]  # [0] is the header
        assert payload_addrs[0] == source.data_ptr
        for addr, length in zip(payload_addrs, call.total_lens[1:], strict=True):
            assert source.data_ptr <= addr and addr + length <= source.data_ptr + span
        assert sum(call.total_lens[1:]) == span

        dest = make_aligned_memory_obj(b"\0" * len(payload))
        assert core.load_many_into([key.encoded], [dest]) == [True]
        assert memory_obj_bytes(dest) == payload
    finally:
        core.close()


@pytest.mark.no_shared_allocator
@requires_rust_raw_block_io
@pytest.mark.parametrize("failed_request", [0, 1, 2], ids=["first", "middle", "last"])
def test_a_failed_segment_makes_the_whole_object_a_miss(
    tmp_path: Path, failed_request: int
) -> None:
    """An ordinary read error (not an unrecovered media error) in any segment
    of a split object must fail that key; other keys stay hits."""
    fake = _RecordingRawDevice(size=RAW_BLOCK_CI_CAPACITY_BYTES)
    core, kept = _fragmented_uring_cmd_core(tmp_path, fake)
    big = encode_object_key(make_object_key(880))
    payload = b"m" * (12 * 1024)
    try:
        assert core.put_many([big], [make_memory_obj(payload)]).results == [True]
        assert len(core.entry_extents(big.encoded) or []) == 2
        # Reads: three 4 KiB requests of the big object, then the kept key's.
        fake.fail_completion_entries = {failed_request}
        targets = [make_empty_memory_obj(len(payload)), make_empty_memory_obj(4096)]
        assert core.load_many_into([big.encoded, kept[0].encoded], targets) == [
            False,
            True,
        ]
        assert core.report_status()["quarantined_bytes"] == 0
        fake.fail_completion_entries = set()
        assert core.load_many_into([big.encoded], targets[:1]) == [True]
        assert memory_obj_bytes(targets[0]) == payload
    finally:
        core.close()


@pytest.mark.no_shared_allocator
def test_multi_extent_zero_copy_reads_land_inside_the_destination(
    tmp_path: Path,
) -> None:
    """Each payload segment of a split object is read straight into its slice
    of the aligned destination, padding included, with no bounce buffer."""
    fake = _RecordingRawDevice(size=RAW_BLOCK_CI_CAPACITY_BYTES)
    hole = RAW_BLOCK_CI_HEADER_BYTES + 4096
    with patch.object(IoUringBlockIO, "validate_uring_cmd_device"):
        core = _make_core_with_fake(
            tmp_path / "raw-block",
            fake,
            "io_uring",
            capacity_bytes=_DATA_START + 4 * hole,
            use_odirect=True,
            enable_zero_copy=True,
        )
    fillers = [encode_object_key(make_object_key(890 + i)) for i in range(4)]
    try:
        assert (
            core.put_many(
                fillers, [make_memory_obj(b"f" * 4096) for _ in range(4)]
            ).results
            == [True] * 4
        )
        assert core.delete_many([fillers[0].encoded, fillers[2].encoded]) == [True] * 2
        key = encode_object_key(make_object_key(899))
        payload = (bytes(range(256)) * 48)[:-100]  # 12 KiB minus padding
        assert core.put_many([key], [make_aligned_memory_obj(payload)]).results == [
            True
        ]
        assert len(core.entry_extents(key.encoded) or []) == 2
        dest = make_aligned_memory_obj(b"\0" * len(payload))
        assert core.load_many_into([key.encoded], [dest]) == [True]
        assert memory_obj_bytes(dest) == payload
        span = (len(payload) + 4095) // 4096 * 4096
        assert sum(fake.last_read_lens) == span
        assert fake.last_read_addresses[0] == dest.data_ptr
        for addr, length in zip(
            fake.last_read_addresses, fake.last_read_lens, strict=True
        ):
            assert dest.data_ptr <= addr and addr + length <= dest.data_ptr + span
    finally:
        core.close()


@pytest.mark.no_shared_allocator
@requires_rust_raw_block_io
def test_header_invalidation_keeps_the_objects_placement_id(tmp_path: Path) -> None:
    """The delete's header write lands on the object's FDP placement, like the
    object did, so reuse affinity is not undone by the invalidation."""
    fake = _RecordingRawDevice(size=RAW_BLOCK_CI_CAPACITY_BYTES)
    core = _uring_cmd_core(tmp_path, fake)
    keys = [encode_object_key(make_object_key(i)) for i in (960, 961)]
    try:
        assert core.put_many(
            keys,
            [make_memory_obj(b"p" * 4096) for _ in keys],
            placement_ids=[5, None],
        ).results == [True, True]
        headers = [core.entry_offset(k.encoded) for k in keys]
        assert core.delete_many([k.encoded for k in keys]) == [True, True]
        call = fake.batched_write_calls[-1]
        assert call.offsets == headers
        assert call.placement_ids == [5, None]
    finally:
        core.close()
