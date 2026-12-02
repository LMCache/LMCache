# SPDX-License-Identifier: Apache-2.0
"""Tests for raw-block slot size classes (``slot_size_classes_enabled``).

Most tests run a real file-backed device through the Rust POSIX binding, with
an engine subclass that can fail or block writes and reads, so restart tests
see the bytes a crash would leave behind.
"""

# Future
from __future__ import annotations

# Standard
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, cast
from unittest.mock import patch
import errno
import importlib.util
import json
import math
import os
import random
import struct
import subprocess
import sys
import threading
import time
import zlib

# Third Party
import msgspec
import pytest
import torch

# First Party
from lmcache.v1.distributed.l2_adapters.raw_block import (
    RawBlockCore,
    RawBlockKeySpec,
    RawBlockSizeClassPutResult,
    SizeClassRawBlockCore,
    encode_object_key,
)
from lmcache.v1.distributed.l2_adapters.raw_block.io_engine import (
    IoUringBlockIO,
    PlacementId,
    PosixBlockIO,
    RawBlockIOConfig,
)
from lmcache.v1.distributed.utils import TORCH_DTYPE_TO_STR_DTYPE
from tests.import_utils import lmcache_subprocess_env
from tests.v1.distributed.l2_adapters.raw_block.test_utils import (
    RAW_BLOCK_CI_META_TOTAL_BYTES,
    RAW_BLOCK_CI_SLOT_BYTES,
    _RecordingRawDevice,
    make_empty_memory_obj,
    make_memory_obj,
    make_object_key,
    make_raw_block_core_config,
    make_raw_block_file,
    memory_obj_bytes,
)
import lmcache.v1.distributed.l2_adapters.raw_block.core as raw_block_core

pytestmark = pytest.mark.skipif(
    importlib.util.find_spec("lmcache_rust_raw_block_io") is None,
    reason="lmcache_rust_raw_block_io is not installed",
)

SLOT = RAW_BLOCK_CI_SLOT_BYTES
META = RAW_BLOCK_CI_META_TOTAL_BYTES
CONTAINER = META // 2
# Payload sizes and their sub-slot counts in a 64 KiB slot with 4 KiB headers.
SMALL = 4096  # stride 8 KiB, k = 8
MID = 20000  # stride 24 KiB, k = 2
BIG = 40000  # stride 44 KiB, whole-slot class
FULL = 61440  # stride 64 KiB, whole-slot class
SMALL_STRIDE = 8192
MID_STRIDE = 24576
# Optional checkout of the upstream dev commit, for the dev-writer tests.
DEV_REF_ENV = "LMCACHE_RAW_BLOCK_DEV_REF"


@dataclass
class _Faults:
    """I/O behaviour injected into one core's engine."""

    # Returns None (normal), "fail" (nothing lands) or "land" (the bytes land,
    # then the write reports failure). May block to hold a write in flight.
    write: Callable[[list[int]], str | None] = lambda offsets: None
    read_fails: Callable[[list[int]], bool] = lambda offsets: False
    read_offsets: list[int] = field(default_factory=list)
    batch: bool = False
    # Returns an exception to raise from a buffer lease, or None.
    lease_error: Callable[[], Exception | None] = lambda: None
    closed: bool = False
    writes: list[tuple[int, int]] = field(default_factory=list)


class _FaultyPosixIO(PosixBlockIO):
    """POSIX engine whose writes and reads follow a ``_Faults`` script."""

    faults: _Faults

    @property
    def max_batch_size(self) -> int:
        return 64 if self.faults.batch else 1

    def close(self) -> None:
        self.faults.closed = True
        super().close()

    def lease_buffer(self, size: int) -> Any:
        error = self.faults.lease_error()
        if error is not None:
            raise error
        return super().lease_buffer(size)

    def write_buffers(
        self,
        offsets: Sequence[int],
        buffers: Sequence[Any],
        payload_lens: Sequence[int],
        total_lens: Sequence[int],
        placement_ids: Sequence[PlacementId] | None = None,
    ) -> None:
        self.faults.writes.extend(zip(offsets, total_lens, strict=True))
        outcome = self.faults.write(list(offsets))
        if outcome != "fail":
            super().write_buffers(
                offsets, buffers, payload_lens, total_lens, placement_ids
            )
        if outcome is not None:
            raise RuntimeError("injected write failure")

    def read_buffers(
        self,
        offsets: Sequence[int],
        buffers: Sequence[Any],
        payload_lens: Sequence[int],
        total_lens: Sequence[int],
        *,
        unrecovered_reads: dict[int, str] | None = None,
    ) -> list[bool]:
        self.faults.read_offsets.extend(offsets)
        if self.faults.read_fails(list(offsets)):
            raise OSError(errno.EIO, "injected read failure")
        return super().read_buffers(
            offsets,
            buffers,
            payload_lens,
            total_lens,
            unrecovered_reads=unrecovered_reads,
        )


def _device(tmp_path: Path, slots: int) -> Path:
    return make_raw_block_file(tmp_path, META + slots * SLOT)


def _open(
    path: Path,
    faults: _Faults | None = None,
    *,
    slots: int,
    **overrides: Any,
) -> RawBlockCore:
    """Open a size-class core (unless overridden) on a file of ``slots`` slots."""
    config = replace(
        make_raw_block_core_config(path, capacity_bytes=META + slots * SLOT),
        slot_size_classes_enabled=True,
    )
    config = replace(config, **overrides)
    engine_faults = faults or _Faults()

    def make_engine(cfg: RawBlockIOConfig) -> _FaultyPosixIO:
        engine = _FaultyPosixIO.from_config(cfg)
        assert isinstance(engine, _FaultyPosixIO)
        engine.faults = engine_faults
        return engine

    core_type = (
        SizeClassRawBlockCore if config.slot_size_classes_enabled else RawBlockCore
    )
    with patch.object(raw_block_core, "make_raw_block_io", make_engine):
        return core_type(config)


def _key(chunk: int, salt: str = "") -> RawBlockKeySpec:
    return encode_object_key(make_object_key(chunk, cache_salt=salt))


def _payload(chunk: int, size: int) -> bytes:
    return (chunk.to_bytes(4, "little") * (size // 4 + 1))[:size]


def _put(
    core: RawBlockCore,
    chunk: int,
    size: int,
    salt: str = "",
    placement_id: int | None = None,
) -> bool:
    return core.put_many(
        [_key(chunk, salt)],
        [make_memory_obj(_payload(chunk, size))],
        placement_ids=None if placement_id is None else [placement_id],
    ).results[0]


def _rel(core: RawBlockCore, chunk: int, salt: str = "") -> int | None:
    """Return a key's offset relative to the first data slot."""
    offset = core.entry_offset(_key(chunk, salt).encoded)
    return None if offset is None else offset - core.data_base_offset()


def _read(core: RawBlockCore, chunk: int, size: int, salt: str = "") -> bytes | None:
    obj = make_empty_memory_obj(size)
    if not core.load_many_into([_key(chunk, salt).encoded], [obj])[0]:
        return None
    return memory_obj_bytes(obj)


def _status(core: RawBlockCore, name: str) -> Any:
    return core.report_status()[name]


def _copy_header(path: Path, idx: int) -> tuple[bytes, int, int, int]:
    """Return ``(magic, seq, payload_len, crc)`` of a metadata copy on disk."""
    with open(path, "rb") as f:
        f.seek(idx * CONTAINER)
        magic, _, seq, payload_len, crc = struct.unpack("<8sIQQI", f.read(32))
    return magic, seq, payload_len, crc


def _copy_payload(path: Path, idx: int) -> bytes:
    _, _, payload_len, _ = _copy_header(path, idx)
    with open(path, "rb") as f:
        f.seek(idx * CONTAINER + 4096)
        return f.read(payload_len)


def _write_copy(path: Path, idx: int, seq: int, payload: bytes) -> None:
    """Write a valid metadata copy with ``payload`` into container ``idx``."""
    header = struct.pack(
        "<8sIQQI",
        b"LMCIDX01",
        1,
        seq,
        len(payload),
        zlib.crc32(payload) & 0xFFFFFFFF,
    )
    with open(path, "r+b") as f:
        f.seek(idx * CONTAINER)
        f.write(header.ljust(4096, b"\0") + payload)


def _wait_until(predicate: Callable[[], bool], timeout: float = 10.0) -> None:
    deadline = time.monotonic() + timeout
    while not predicate():
        assert time.monotonic() < deadline, "condition not reached"
        time.sleep(0.05)


class _HeldWrite:
    """Hold the next data (or metadata) write until released."""

    def __init__(
        self,
        outcome: str | None = None,
        *,
        metadata: bool = False,
        data_base: int = META,
    ) -> None:
        self.outcome = outcome
        self.metadata = metadata
        self.data_base = data_base
        self.started = threading.Event()
        self.release = threading.Event()
        self.armed = True

    def __call__(self, offsets: list[int]) -> str | None:
        if not self.armed or (offsets[0] < self.data_base) != self.metadata:
            return None
        self.armed = False
        self.started.set()
        assert self.release.wait(10)
        return self.outcome


def _put_in_thread(core: RawBlockCore, chunk: int, size: int) -> threading.Thread:
    thread = threading.Thread(target=_put, args=(core, chunk, size))
    thread.start()
    return thread


# A script that runs raw-block operations with the flag-off core of a given
# checkout, so a device can be written by upstream dev's own code.
_WRITER_SCRIPT = r"""
import json
import sys

import torch

from lmcache.v1.distributed.api import ObjectKey
from lmcache.v1.distributed.l2_adapters.raw_block.core import (
    RawBlockCore,
    RawBlockCoreConfig,
)
from lmcache.v1.distributed.l2_adapters.raw_block.key_codec import encode_object_key
from lmcache.v1.memory_management import (
    MemoryFormat,
    MemoryObjMetadata,
    TensorMemoryObj,
)

path, capacity, ops = sys.argv[1], int(sys.argv[2]), json.loads(sys.argv[3])
core = RawBlockCore(
    RawBlockCoreConfig(
        device_path=path,
        capacity_bytes=capacity,
        block_align=4096,
        header_bytes=4096,
        slot_bytes=65536,
        use_odirect=False,
        enable_zero_copy=False,
        meta_total_bytes=1024 * 1024,
        meta_magic=b"LMCIDX01",
        meta_version=1,
        meta_checkpoint_interval_sec=60,
        meta_idle_quiet_ms=0,
        meta_enable_periodic=False,
        meta_verify_on_load=True,
        io_engine="posix",
        iouring_queue_depth=8,
    )
)
offsets = []
for op, chunk, size in ops:
    key = encode_object_key(
        ObjectKey(
            chunk_hash=ObjectKey.IntHash2Bytes(chunk),
            model_name="raw_block_ci",
            kv_rank=0,
            cache_salt="",
        )
    )
    if op == "put":
        data = bytearray((chunk.to_bytes(4, "little") * (size // 4 + 1))[:size])
        obj = TensorMemoryObj(
            torch.frombuffer(data, dtype=torch.uint8),
            MemoryObjMetadata(
                shape=torch.Size([size]),
                dtype=torch.uint8,
                address=0,
                phy_size=size,
                fmt=MemoryFormat.BINARY,
                ref_count=1,
            ),
            parent_allocator=None,
        )
        assert core.put_many([key], [obj]).results == [True]
        offsets.append(core.entry_offset(key.encoded))
    elif op == "delete":
        assert core.delete_many([key.encoded]) == [True]
    else:
        core.checkpoint_now()
core.close()
print(json.dumps(offsets))
"""

_WRITERS = [
    pytest.param(None, id="flag-off"),
    pytest.param(
        os.environ.get(DEV_REF_ENV),
        id="dev-checkout",
        marks=pytest.mark.skipif(
            not os.environ.get(DEV_REF_ENV),
            reason=f"set {DEV_REF_ENV} to an upstream dev checkout",
        ),
    ),
]


def _run_writer(
    dev_checkout: str | None, path: Path, slots: int, ops: list
) -> list[int]:
    """Run ``ops`` with a flag-off core in a subprocess.

    Args:
        dev_checkout: None for the package under test, or the root of an
            upstream dev checkout whose own core should write the device.
    """
    env = lmcache_subprocess_env()
    if dev_checkout is not None:
        # test-import: allow -- the dev-writer tests compare against another checkout
        env["PYTHONPATH"] = os.pathsep.join([dev_checkout, env["PYTHONPATH"]])
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            _WRITER_SCRIPT,
            str(path),
            str(META + slots * SLOT),
            json.dumps(ops),
        ],
        cwd=str(path.parent),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr[-2000:]
    return json.loads(result.stdout.strip().splitlines()[-1])


# --- Flag off --------------------------------------------------------------


def test_flag_off_matches_dev_offsets_checkpoint_and_metadata_reads(
    tmp_path: Path,
) -> None:
    """Off is dev: slot-base offsets, LIFO reuse, dev's checkpoint bytes."""
    path = _device(tmp_path, 4)
    faults = _Faults()
    core = _open(
        path,
        faults,
        slots=4,
        slot_size_classes_enabled=False,
        load_checkpoint_on_init=False,
    )
    try:
        for chunk, size in ((1, SMALL), (2, MID), (3, BIG)):
            assert _put(core, chunk, size)
        assert core.delete_many([_key(2).encoded]) == [True]
        assert _put(core, 4, SMALL)
        assert [_rel(core, c) for c in (1, 3, 4)] == [0, 2 * SLOT, SLOT]
        assert "parked_segment_count" not in core.report_status()
        core.checkpoint_now()
        # Load off reads no metadata, as dev.
        assert [o for o in faults.read_offsets if o < META] == []
    finally:
        core.close()

    dtype = TORCH_DTYPE_TO_STR_DTYPE[torch.uint8]
    expected = {
        "version": 1,
        "device_path": str(path),
        "capacity_bytes": META + 4 * SLOT,
        "block_align": 4096,
        "header_bytes": 4096,
        "slot_bytes": SLOT,
        "meta_total_bytes": META,
        "meta_magic": "LMCIDX01",
        "meta_version": 1,
        "data_base_offset": META,
        "next_slot": 3,
        "entries": {
            _key(chunk).encoded: {
                "offset": META + slot * SLOT,
                "size": size,
                "shape": [size],
                "dtype": dtype,
                "fmt": "BINARY",
                "cached_positions": None,
            }
            for chunk, slot, size in ((1, 0, SMALL), (3, 2, BIG), (4, 1, SMALL))
        },
    }
    assert _copy_payload(path, 0) == msgspec.json.encode(expected)

    # Load on reads each container header, then the valid copy's payload.
    faults = _Faults()
    core = _open(path, faults, slots=4, slot_size_classes_enabled=False)
    try:
        assert [o for o in faults.read_offsets if o < META] == [0, 4096, CONTAINER]
        assert core.indexed_key_count() == 3
    finally:
        core.close()


@pytest.mark.skipif(
    not os.environ.get(DEV_REF_ENV),
    reason=f"set {DEV_REF_ENV} to an upstream dev checkout",
)
def test_flag_off_writes_the_same_device_bytes_as_dev(tmp_path: Path) -> None:
    ops = [
        ["put", 1, SMALL],
        ["put", 2, MID],
        ["checkpoint", 0, 0],
        ["delete", 2, 0],
        ["put", 3, BIG],
        ["put", 4, FULL],
        ["checkpoint", 0, 0],
    ]
    path = _device(tmp_path, 4)
    dev_offsets = _run_writer(os.environ[DEV_REF_ENV], path, 4, ops)
    dev_bytes = path.read_bytes()
    path.unlink()
    path = _device(tmp_path, 4)
    assert _run_writer(None, path, 4, ops) == dev_offsets
    assert path.read_bytes() == dev_bytes


# --- Classes, k and reuse ---------------------------------------------------


def test_objects_share_slots_by_exact_size_class(tmp_path: Path) -> None:
    core = _open(_device(tmp_path, 8), slots=8)
    try:
        for chunk in range(8):
            assert _put(core, chunk, SMALL)
        assert _put(core, 10, MID) and _put(core, 11, MID)
        assert _put(core, 12, BIG)
        assert [_rel(core, c) for c in range(8)] == [j * SMALL_STRIDE for j in range(8)]
        assert [_rel(core, c) for c in (10, 11, 12)] == [
            SLOT,
            SLOT + MID_STRIDE,
            2 * SLOT,
        ]
        for chunk, size in [(c, SMALL) for c in range(8)] + [
            (10, MID),
            (11, MID),
            (12, BIG),
        ]:
            assert _read(core, chunk, size) == _payload(chunk, size)

        # An oversized payload fails before any reservation.
        assert not _put(core, 20, SLOT - 4096 + 1)
        assert _status(core, "next_slot") == 3
        assert _status(core, "inflight_key_count") == 0
    finally:
        core.close()


def test_live_segment_free_space_remains_exclusive_to_its_class(
    tmp_path: Path,
) -> None:
    """A survivor pins the free sub-slots to its class, even after checkpointing."""
    core = _open(_device(tmp_path, 1), slots=1)
    try:
        assert _put(core, 1, SMALL)
        core.checkpoint_now()
        assert not _put(core, 2, MID)
        assert _put(core, 3, SMALL)
        assert _read(core, 1, SMALL) == _payload(1, SMALL)
    finally:
        core.close()


def test_class_change_rewrites_two_coalesced_checkpoint_snapshots(
    tmp_path: Path,
) -> None:
    """Two emptied segments can share the same two metadata-only snapshots."""
    path = _device(tmp_path, 3)
    faults = _Faults()
    core = _open(path, faults, slots=3)
    try:
        assert all(_put(core, chunk, SMALL) for chunk in range(16))
        assert _put(core, 16, BIG)
        core.checkpoint_now()
        faults.writes.clear()

        assert (
            core.delete_many([_key(chunk).encoded for chunk in range(16)])
            == [True] * 16
        )
        assert faults.writes == []
        core.checkpoint_now()
        assert _status(core, "parked_segment_count") == 2
        core.checkpoint_now()
        assert _status(core, "parked_segment_count") == 0
        core.checkpoint_now()

        block_align = core.block_align
        payload_lengths = [_copy_header(path, i)[2] for i in range(2)]
        assert all(0 < size <= block_align for size in payload_lengths)
        assert sorted(faults.writes) == [
            (0, block_align),
            (block_align, block_align),
            (CONTAINER, block_align),
            (CONTAINER + block_align, block_align),
        ]
        assert _put(core, 20, MID) and _put(core, 21, MID) and _put(core, 22, MID)
        assert _read(core, 16, BIG) == _payload(16, BIG)
    finally:
        core.close()


def test_whole_slot_strides_reuse_each_other_at_once(tmp_path: Path) -> None:
    """Every stride with k = 1 is one class, so slot reuse is dev's."""
    core = _open(_device(tmp_path, 1), slots=1)
    try:
        assert _put(core, 1, FULL)
        assert core.delete_many([_key(1).encoded]) == [True]
        assert _put(core, 2, BIG)
        assert _rel(core, 2) == 0
        # Also while a checkpoint names the slot: the parked whole-slot segment
        # takes the other k = 1 stride at once.
        core.checkpoint_now()
        assert core.delete_many([_key(2).encoded]) == [True]
        assert _status(core, "parked_segment_count") == 1
        assert _put(core, 3, FULL)
        assert _rel(core, 3) == 0
        assert _read(core, 3, FULL) == _payload(3, FULL)
    finally:
        core.close()


def test_fdp_affinity_prefers_matching_segment(tmp_path: Path) -> None:
    core = _open(_device(tmp_path, 4), slots=4, fdp_slot_affinity_enabled=True)
    try:
        # k > 1: slot 0 last written with id 1, slot 1 with id 2.
        for chunk in range(8):
            assert _put(core, chunk, SMALL, placement_id=1)
        assert _put(core, 8, SMALL, placement_id=2)
        assert core.delete_many([_key(0).encoded]) == [True]
        hits = _status(core, "fdp_slot_affinity_hit_count")
        # Slot 0 is the most recently used open segment; id 2 still picks slot 1.
        assert _put(core, 9, SMALL, placement_id=2)
        assert _rel(core, 9) == SLOT + SMALL_STRIDE
        assert _status(core, "fdp_slot_affinity_hit_count") == hits + 1

        # k = 1, parked whole-slot segments: id 1 picks slot 2.
        assert _put(core, 20, FULL, placement_id=1)
        assert _put(core, 21, FULL, placement_id=3)
        core.checkpoint_now()
        assert core.delete_many([_key(20).encoded, _key(21).encoded]) == [True, True]
        assert _status(core, "parked_segment_count") == 2
        assert _put(core, 22, FULL, placement_id=1)
        assert _rel(core, 22) == 2 * SLOT
        assert _status(core, "fdp_slot_affinity_hit_count") == hits + 2
    finally:
        core.close()


# --- Reservation lifecycle --------------------------------------------------


def test_delete_last_committed_sibling_keeps_slot_for_inflight_one(
    tmp_path: Path,
) -> None:
    held = _HeldWrite()
    core = _open(_device(tmp_path, 4), _Faults(write=held), slots=4)
    try:
        held.armed = False
        assert _put(core, 1, SMALL)
        held.armed = True
        thread = _put_in_thread(core, 2, SMALL)
        assert held.started.wait(10)
        assert core.delete_many([_key(1).encoded]) == [True]
        # The in-flight sibling still owns the slot, so another class carves
        # a new slot.
        assert _put(core, 3, MID)
        assert _rel(core, 3) == SLOT
        held.release.set()
        thread.join(10)
        assert _rel(core, 2) == SMALL_STRIDE
        assert _read(core, 2, SMALL) == _payload(2, SMALL)
        assert _status(core, "parked_segment_count") == 0
    finally:
        core.close()


def test_single_put_failure_releases_only_its_sub_slot(tmp_path: Path) -> None:
    held = _HeldWrite(outcome="fail")
    held.release.set()
    held.armed = False
    core = _open(_device(tmp_path, 4), _Faults(write=held), slots=4)
    try:
        assert _put(core, 1, SMALL)
        held.armed = True
        assert not _put(core, 2, SMALL)
        assert _put(core, 3, SMALL)
        assert _rel(core, 3) == SMALL_STRIDE
        assert _read(core, 1, SMALL) == _payload(1, SMALL)
        assert _status(core, "inflight_key_count") == 0
    finally:
        core.close()


def test_batch_prep_and_commit_failures_keep_live_siblings(tmp_path: Path) -> None:
    faults = _Faults(batch=True)
    core = _open(_device(tmp_path, 4), faults, slots=4)
    try:
        assert _put(core, 1, SMALL)

        leases: list[int] = []

        def second_lease_fails() -> Exception | None:
            leases.append(1)
            if len(leases) == 2:
                return RuntimeError("injected buffer lease failure")
            return None

        faults.lease_error = second_lease_fails
        result = core.put_many(
            [_key(c) for c in (2, 3, 4)],
            [make_memory_obj(_payload(c, SMALL)) for c in (2, 3, 4)],
        )
        faults.lease_error = lambda: None
        assert result.results == [True, False, True]
        assert [_rel(core, c) for c in (2, 4)] == [SMALL_STRIDE, 3 * SMALL_STRIDE]

        faults.write = lambda offsets: "fail" if offsets[0] >= META else None
        result = core.put_many(
            [_key(c) for c in (5, 6)],
            [make_memory_obj(_payload(c, SMALL)) for c in (5, 6)],
        )
        assert result.results == [False, False]
        faults.write = lambda offsets: None

        # Every released sub-slot is reused within the class at once.
        for chunk in (7, 8, 9, 10, 11):
            assert _put(core, chunk, SMALL)
        assert sorted(_rel(core, c) or 0 for c in (1, 2, 4, 7, 8, 9, 10, 11)) == [
            j * SMALL_STRIDE for j in range(8)
        ]
        for chunk in (1, 2, 4, 7, 11):
            assert _read(core, chunk, SMALL) == _payload(chunk, SMALL)
        assert _status(core, "next_slot") == 1
    finally:
        core.close()


def test_cancelled_inflight_store_releases_its_sub_slot(tmp_path: Path) -> None:
    held = _HeldWrite()
    held.armed = False
    core = _open(_device(tmp_path, 4), _Faults(write=held), slots=4)
    try:
        assert _put(core, 1, SMALL)
        held.armed = True
        thread = _put_in_thread(core, 2, SMALL)
        assert held.started.wait(10)
        assert core.delete_many([_key(2).encoded]) == [True]
        held.release.set()
        thread.join(10)
        assert _rel(core, 2) is None
        assert _put(core, 3, SMALL)
        assert _rel(core, 3) == SMALL_STRIDE
        assert _read(core, 1, SMALL) == _payload(1, SMALL)
    finally:
        core.close()


def test_verification_drop_frees_only_that_sub_slot(tmp_path: Path) -> None:
    path = _device(tmp_path, 4)
    core = _open(path, slots=4)
    assert _put(core, 1, SMALL) and _put(core, 2, SMALL)
    core.close()
    with open(path, "r+b") as f:
        f.seek(META + SMALL_STRIDE)
        f.write(b"\0" * 4096)

    core = _open(path, slots=4)
    try:
        assert _rel(core, 2) is None
        assert _read(core, 1, SMALL) == _payload(1, SMALL)
        assert _put(core, 3, SMALL)
        assert _rel(core, 3) == SMALL_STRIDE
    finally:
        core.close()


# --- The gate ---------------------------------------------------------------


def test_emptied_segment_waits_for_two_checkpoints_after_emptying(
    tmp_path: Path,
) -> None:
    """With a write in flight at emptying, release takes three completions."""
    held = _HeldWrite(metadata=True)
    core = _open(_device(tmp_path, 2), _Faults(write=held), slots=2)
    try:
        assert _put(core, 1, SMALL)
        writer = threading.Thread(target=core.checkpoint_now)
        writer.start()
        assert held.started.wait(10)
        # Emptied after the in-flight snapshot was taken.
        assert core.delete_many([_key(1).encoded]) == [True]
        held.release.set()
        writer.join(10)

        parked: list[int] = [_status(core, "parked_segment_count")]
        for _ in range(2):
            core.checkpoint_now()
            parked.append(_status(core, "parked_segment_count"))
        assert parked == [1, 1, 0]
        assert _status(core, "metadata_seq") == 3
        assert _put(core, 2, MID)
        assert _rel(core, 2) == 0
    finally:
        core.close()


def test_failed_checkpoint_that_landed_keeps_its_slots_gated(tmp_path: Path) -> None:
    path = _device(tmp_path, 2)
    faults = _Faults()
    core = _open(path, faults, slots=2)
    assert _put(core, 1, SMALL)
    faults.write = lambda offsets: "land" if offsets[0] < META else None
    with pytest.raises(RuntimeError, match="injected"):
        core.checkpoint_now()
    faults.write = lambda offsets: "fail" if offsets[0] < META else None
    assert core.delete_many([_key(1).encoded]) == [True]
    assert _status(core, "parked_segment_count") == 1
    assert _status(core, "free_slot_count") == 0
    crash_point = path.read_bytes()
    core.close()

    path.write_bytes(crash_point)
    core = _open(path, slots=2)
    try:
        assert _read(core, 1, SMALL) == _payload(1, SMALL)
    finally:
        core.close()


def test_parked_segment_keeps_periodic_checkpoints_running(tmp_path: Path) -> None:
    core = _open(
        _device(tmp_path, 2),
        slots=2,
        meta_enable_periodic=True,
        meta_checkpoint_interval_sec=1,
    )
    try:
        assert _put(core, 1, SMALL)
        core.checkpoint_now()
        assert core.delete_many([_key(1).encoded]) == [True]
        core.checkpoint_now()
        # Nothing else changes; the parked segment alone keeps the periodic
        # thread writing until both copies drop the slot.
        _wait_until(lambda: _status(core, "parked_segment_count") == 0)
    finally:
        core.close()


def test_stale_checkpoint_never_returns_other_bytes(tmp_path: Path) -> None:
    """Crash after another class wrote inside a slot a checkpoint still names.

    A MID object A is checkpointed at slot 0, then deleted. SMALL stores follow:
    the first is held in flight and then fails without landing, the second
    completes. Without the gate they carve slot 0 and the second writes inside
    A's payload while A's header stays intact, so recovery from the stale
    checkpoint would serve wrong bytes for A.
    """
    path = _device(tmp_path, 4)
    held = _HeldWrite(outcome="fail")
    held.armed = False
    core = _open(path, _Faults(write=held), slots=4)
    assert _put(core, 1, MID)
    core.checkpoint_now()
    assert core.delete_many([_key(1).encoded]) == [True]
    held.armed = True
    thread = _put_in_thread(core, 2, SMALL)
    assert held.started.wait(10)
    assert _put(core, 3, SMALL)
    crash_point = path.read_bytes()
    held.release.set()
    thread.join(10)
    core.close()

    path.write_bytes(crash_point)
    core = _open(path, slots=4)
    try:
        assert _read(core, 1, MID) == _payload(1, MID)
    finally:
        core.close()


@pytest.mark.parametrize("run2_closes", [True, False], ids=["close", "crash"])
def test_three_runs_with_load_off_in_between(tmp_path: Path, run2_closes: bool) -> None:
    path = _device(tmp_path, 4)
    core = _open(path, slots=4)
    assert _put(core, 1, SMALL) and _put(core, 2, SMALL) and _put(core, 3, MID)
    core.close()

    core = _open(path, slots=4, load_checkpoint_on_init=False)
    assert _status(core, "parked_segment_count") == 2
    assert _put(core, 4, SMALL) and _put(core, 5, MID) and _put(core, 6, BIG)
    # Unloaded copies keep their slots' classes: stores reuse them in place.
    assert [_rel(core, c) for c in (4, 5, 6)] == [0, SLOT, 2 * SLOT]
    crash_point = path.read_bytes()
    core.close()
    if not run2_closes:
        path.write_bytes(crash_point)

    core = _open(path, slots=4)
    try:
        sizes = {1: SMALL, 2: SMALL, 3: MID, 4: SMALL, 5: MID, 6: BIG}
        served = {c: _read(core, c, size) for c, size in sizes.items()}
        assert all(
            data is None or data == _payload(c, sizes[c]) for c, data in served.items()
        )
        expected = [4, 5, 6] if run2_closes else [2]
        assert [c for c, data in served.items() if data is not None] == expected
    finally:
        core.close()


@pytest.mark.parametrize("unloaded", ["load-off", "path-alias"])
def test_run_that_loads_nothing_never_overwrites_the_copies(
    tmp_path: Path, unloaded: str
) -> None:
    """With nothing loaded, even a blocked store writes no checkpoint."""
    path = _device(tmp_path, 2)
    core = _open(path, slots=2)
    assert _put(core, 1, SMALL)
    core.checkpoint_now()
    assert _put(core, 2, BIG)
    core.checkpoint_now()
    core.close()
    before = path.read_bytes()[:META]

    if unloaded == "load-off":
        core = _open(path, slots=2, load_checkpoint_on_init=False)
    else:
        alias = tmp_path / "alias.bin"
        alias.symlink_to(path)
        core = _open(alias, slots=2)
    assert core.indexed_key_count() == 0
    # The full device blocks another class, but the unloaded copies' slots
    # stay pinned, so no forced checkpoint replaces those copies.
    assert not _put(core, 3, MID)
    time.sleep(1.5)
    core.close()
    assert path.read_bytes()[:META] == before

    core = _open(path, slots=2)
    try:
        assert _read(core, 1, SMALL) == _payload(1, SMALL)
        assert _read(core, 2, BIG) == _payload(2, BIG)
    finally:
        core.close()


def test_older_unloaded_copy_keeps_gating_its_slots(tmp_path: Path) -> None:
    """The older copy is selected again if the newer one becomes unreadable."""
    path = _device(tmp_path, 4)
    core = _open(path, slots=4)
    assert _put(core, 1, MID)
    core.checkpoint_now()
    assert core.delete_many([_key(1).encoded]) == [True]
    assert _put(core, 2, BIG)
    core.checkpoint_now()
    crash_point = path.read_bytes()
    core.close()

    path.write_bytes(crash_point)
    faults = _Faults(write=lambda offsets: "fail" if offsets[0] >= META else None)
    core = _open(path, faults, slots=4)
    assert _status(core, "parked_segment_count") == 1
    # A failed store of the parked slot's class empties it again in this run.
    assert not _put(core, 5, MID)
    assert _status(core, "parked_segment_count") == 1
    held = _HeldWrite(outcome="fail")
    faults.write = held
    thread = _put_in_thread(core, 3, SMALL)
    assert held.started.wait(10)
    assert _put(core, 4, SMALL)
    assert _rel(core, 4) == 2 * SLOT + SMALL_STRIDE
    crash_point = path.read_bytes()
    held.release.set()
    thread.join(10)
    core.close()

    path.write_bytes(crash_point)
    with open(path, "r+b") as f:
        f.seek(CONTAINER)
        f.write(b"\0" * 4096)
    core = _open(path, slots=4)
    try:
        assert _read(core, 1, MID) == _payload(1, MID)
    finally:
        core.close()


def test_unreadable_metadata_copy_refuses_to_start(tmp_path: Path) -> None:
    path = _device(tmp_path, 2)
    core = _open(path, slots=2)
    assert _put(core, 1, SMALL)
    core.close()

    faults = _Faults(read_fails=lambda offsets: offsets[0] == CONTAINER)
    with pytest.raises(RuntimeError, match="clear the metadata region"):
        _open(path, faults, slots=2)
    assert faults.read_offsets.count(CONTAINER) == 3
    # Without size classes the same device opens, as in dev.
    core = _open(path, faults, slots=2, slot_size_classes_enabled=False)
    core.close()


def test_copy_with_another_meta_magic_refuses_to_start(tmp_path: Path) -> None:
    path = _device(tmp_path, 2)
    core = _open(path, slots=2, meta_magic=b"LMCIDX02")
    assert _put(core, 1, SMALL)
    core.close()
    with pytest.raises(RuntimeError, match="meta_magic"):
        _open(path, slots=2)


# --- Recovery ---------------------------------------------------------------


def test_recovery_fixed_checks_drop_corrupt_entries(tmp_path: Path) -> None:
    path = _device(tmp_path, 8)
    core = _open(path, slots=8)
    for chunk in range(4):
        assert _put(core, chunk, SMALL)
    assert _put(core, 10, MID)
    assert _put(core, 11, SMALL, salt="other")
    core.close()

    data = json.loads(_copy_payload(path, 0))
    entries = data["entries"]
    base = META
    # Slot 0: two entries share an offset -> the whole slot is dropped.
    entries[_key(1).encoded]["offset"] = base
    # Slot 1 (MID): an entry with a different class -> slot dropped.
    entries[_key(30).encoded] = dict(entries[_key(10).encoded], size=SMALL)
    entries[_key(30).encoded]["offset"] = base + SLOT + SMALL_STRIDE
    # Slot 2: misaligned offset, slot beyond next_slot, undecodable key.
    other = entries.pop(_key(11, "other").encoded)
    entries["not-an-object-key"] = dict(other)
    entries[_key(31).encoded] = dict(other, offset=other["offset"] + 4096)
    entries[_key(32).encoded] = dict(other, offset=base + 5 * SLOT)
    data["next_slot"] = 3
    _write_copy(path, 0, 1, msgspec.json.encode(data))

    core = _open(path, slots=8, meta_verify_on_load=False)
    try:
        assert core.indexed_key_count() == 0
        # Fixed-check drops need no gate: the slots are free, not parked.
        assert _status(core, "parked_segment_count") == 0
        assert _status(core, "free_slot_count") == 3
    finally:
        core.close()


@pytest.mark.parametrize("writer", _WRITERS)
def test_upgrade_with_small_newest_base_entry_stays_whole_slot(
    tmp_path: Path, writer: str
) -> None:
    """Taking the newer copy's small class would write inside the older object."""
    path = _device(tmp_path, 4)
    ops = [
        ["put", 2, BIG],
        ["checkpoint", 0, 0],
        ["delete", 2, 0],
        ["put", 1, SMALL],
        ["checkpoint", 0, 0],
    ]
    assert _run_writer(writer, path, 4, ops) == [META, META]

    core = _open(path, slots=4)
    try:
        assert _read(core, 1, SMALL) == _payload(1, SMALL)
        assert _put(core, 3, SMALL)
        assert _rel(core, 3) == SLOT
    finally:
        core.close()


@pytest.mark.parametrize("writer", _WRITERS)
def test_upgrade_from_dev_device_keeps_entries_and_whole_slot_base(
    tmp_path: Path, writer: str
) -> None:
    """Dev's two copies list different sizes at one base: whole-slot only."""
    path = _device(tmp_path, 4)
    ops = [
        ["put", 1, SMALL],
        ["checkpoint", 0, 0],
        ["delete", 1, 0],
        ["put", 2, BIG],
        ["put", 3, MID],
        ["checkpoint", 0, 0],
    ]
    assert _run_writer(writer, path, 4, ops) == [META, META, META + SLOT]

    core = _open(path, slots=4)
    try:
        assert _read(core, 2, BIG) == _payload(2, BIG)
        assert _read(core, 3, MID) == _payload(3, MID)
        # Slot 1 takes MID objects at its interior sub-slot.
        assert _put(core, 4, MID)
        assert _rel(core, 4) == SLOT + MID_STRIDE
        # Slot 0 stays whole-slot only while a copy names it.
        assert _put(core, 5, SMALL)
        assert _rel(core, 5) == 2 * SLOT
        assert core.delete_many([_key(2).encoded]) == [True]
        assert _status(core, "parked_segment_count") == 1
        assert _put(core, 6, SMALL) and _rel(core, 6) == 2 * SLOT + SMALL_STRIDE
        assert _put(core, 7, FULL) and _rel(core, 7) == 0
        for chunk, size in ((3, MID), (4, MID), (5, SMALL), (7, FULL)):
            assert _read(core, chunk, size) == _payload(chunk, size)
    finally:
        core.close()


# --- Checkpoint budget ------------------------------------------------------


def test_checkpoint_budget_bounds_index_and_restart_recovers_it(
    tmp_path: Path,
) -> None:
    meta = 64 * 1024
    slots = 64
    path = make_raw_block_file(tmp_path, meta + slots * SLOT)
    config = replace(
        make_raw_block_core_config(path, capacity_bytes=meta + slots * SLOT),
        slot_size_classes_enabled=True,
        meta_total_bytes=meta,
    )
    core = SizeClassRawBlockCore(config)
    stored = 0
    with patch.object(raw_block_core, "logger") as log:
        while _put(core, stored, SMALL):
            stored += 1
    # The refusal names the checkpoint budget, not a full device.
    assert any("meta_total_bytes" in c.args[0] for c in log.warning.call_args_list)
    assert not any("no free slot" in c.args[0] for c in log.warning.call_args_list)
    # The device still has room; the checkpoint index is full.
    assert 0 < stored < 8 * slots
    capacity = slots * SLOT
    # The refusal raises usage to the eviction watermark (1.0 here).
    assert core.size_class_usage(1.0) == (capacity, capacity, {"": capacity})
    core.checkpoint_now()
    _, _, payload_len, _ = _copy_header(path, 0)
    assert payload_len <= meta // 2 - 4096
    # Eviction makes room: once the refused record size fits, the floor goes.
    assert core.delete_many([_key(c).encoded for c in range(4)]) == [True] * 4
    _, total, by_salt = core.size_class_usage(1.0)
    assert total < capacity and by_salt[""] < capacity
    core.close()

    core = SizeClassRawBlockCore(config)
    try:
        assert core.indexed_key_count() == stored - 4
        assert _read(core, stored - 1, SMALL) == _payload(stored - 1, SMALL)
    finally:
        core.close()


# --- Usage and quarantine ---------------------------------------------------


def test_usage_is_the_sum_of_committed_strides(tmp_path: Path) -> None:
    held = _HeldWrite()
    held.armed = False
    core = _open(_device(tmp_path, 3), _Faults(write=held), slots=3)
    assert isinstance(core, SizeClassRawBlockCore)
    try:
        held.armed = True
        thread = _put_in_thread(core, 1, SMALL)
        assert held.started.wait(10)
        assert core.size_class_usage(1.0)[1] < SMALL_STRIDE  # reservations are free
        held.release.set()
        thread.join(10)
        assert _put(core, 2, SMALL)
        assert _put(core, 3, SMALL, salt="b")
        assert _put(core, 4, MID)
        _, total, by_salt = core.size_class_usage(1.0)
        assert total == 3 * SMALL_STRIDE + MID_STRIDE
        assert by_salt == {"": 2 * SMALL_STRIDE + MID_STRIDE, "b": SMALL_STRIDE}
        # Deleting any entry lowers usage, also with others in its segment.
        assert core.delete_many([_key(1).encoded]) == [True]
        assert core.size_class_usage(1.0) == (
            3 * SLOT,
            2 * SMALL_STRIDE + MID_STRIDE,
            {"": SMALL_STRIDE + MID_STRIDE, "b": SMALL_STRIDE},
        )
    finally:
        core.close()


def test_refused_store_raises_usage_until_its_class_can_allocate(
    tmp_path: Path,
) -> None:
    core = _open(_device(tmp_path, 2), slots=2)
    assert isinstance(core, SizeClassRawBlockCore)
    capacity = 2 * SLOT
    floor = math.ceil(0.8 * capacity)
    try:
        # One segment per class: logical bytes stay far below the watermark.
        assert _put(core, 1, MID, salt="a")
        assert _put(core, 2, SMALL, salt="a")
        logical = MID_STRIDE + SMALL_STRIDE
        assert core.size_class_usage(0.8)[1] == logical
        # No slot is free for a whole-slot object: usage reaches the watermark,
        # per salt on "a", whose open segments hold the fragmented space.
        assert not _put(core, 3, BIG, salt="a")
        assert not _put(core, 4, BIG, salt="b")
        _, total, by_salt = core.size_class_usage(0.8)
        assert total == floor and by_salt == {"a": floor}
        # A class with a free sub-slot still stores; the pressure stays.
        assert _put(core, 5, SMALL, salt="b")
        assert core.size_class_usage(0.8)[1] == floor
        # Evicting the small segment frees a slot: the pressure ends.
        assert core.delete_many([_key(2, "a").encoded, _key(5, "b").encoded]) == [
            True,
            True,
        ]
        assert core.size_class_usage(0.8) == (capacity, MID_STRIDE, {"a": MID_STRIDE})
        assert _put(core, 3, BIG, salt="a")
    finally:
        core.close()


def test_model_registered_later_with_larger_objects_stores_without_restart(
    tmp_path: Path,
) -> None:
    """The segment size only bounds the largest object; new sizes just work."""
    core = _open(_device(tmp_path, 4), slots=4)
    try:
        for chunk in range(3):
            assert _put(core, chunk, SMALL)
        # A later model with larger objects, up to the segment size.
        for chunk, size in ((10, MID), (11, MID), (12, BIG), (13, FULL)):
            assert _put(core, chunk, size)
        for chunk, size in [(c, SMALL) for c in range(3)] + [
            (10, MID),
            (11, MID),
            (12, BIG),
            (13, FULL),
        ]:
            assert _read(core, chunk, size) == _payload(chunk, size)
    finally:
        core.close()


def test_close_while_a_checkpoint_writer_holds_the_lock_does_not_stall(
    tmp_path: Path,
) -> None:
    held = _HeldWrite(metadata=True)
    core = _open(
        _device(tmp_path, 2),
        _Faults(write=held),
        slots=2,
        meta_enable_periodic=True,
        meta_checkpoint_interval_sec=1,
    )
    assert _put(core, 1, SMALL)
    writer = threading.Thread(target=core.checkpoint_now)
    writer.start()
    assert held.started.wait(10)
    closer = threading.Thread(target=core.close)
    closer.start()
    time.sleep(0.2)
    released = time.monotonic()
    held.release.set()
    closer.join(10)
    writer.join(10)
    assert not closer.is_alive() and not writer.is_alive()
    assert time.monotonic() - released < 2.0
    seq = _status(core, "metadata_seq")
    core.checkpoint_now()  # queued after close: writes nothing
    assert _status(core, "metadata_seq") == seq


def test_concurrent_manual_and_periodic_checkpoints_keep_both_copies_valid(
    tmp_path: Path,
) -> None:
    path = _device(tmp_path, 8)
    core = _open(
        path,
        slots=8,
        meta_enable_periodic=True,
        meta_checkpoint_interval_sec=1,
    )
    stop = threading.Event()

    def checkpoint_loop() -> None:
        while not stop.is_set():
            core.checkpoint_now()

    writers = [threading.Thread(target=checkpoint_loop) for _ in range(2)]
    for writer in writers:
        writer.start()
    deadline = time.monotonic() + 2.5
    chunk = 0
    while time.monotonic() < deadline:
        assert _put(core, chunk % 64, SMALL)
        if chunk >= 32:
            core.delete_many([_key((chunk - 32) % 64).encoded])
        chunk += 1
    stop.set()
    for writer in writers:
        writer.join(10)
    stored = core.snapshot_indexed_keys()
    core.close()

    seqs = sorted(_copy_header(path, idx)[1] for idx in (0, 1))
    assert seqs[1] == seqs[0] + 1
    for idx in (0, 1):
        json.loads(_copy_payload(path, idx))
    core = _open(path, slots=8)
    try:
        assert sorted(core.snapshot_indexed_keys()) == sorted(stored)
    finally:
        core.close()


@pytest.mark.parametrize("sibling", ["committed", "pending"])
def test_payload_uecc_drops_only_the_overlapping_owner(
    tmp_path: Path, sibling: str
) -> None:
    """A media error retires the slot but keeps a committed or pending sibling."""
    fake = _RecordingRawDevice(size=META + 2 * SLOT)
    config = replace(
        make_raw_block_core_config(tmp_path / "device", capacity_bytes=fake.size),
        slot_size_classes_enabled=True,
        io_engine="io_uring",
        use_uring_cmd=True,
        max_data_transfer_size=4096,
    )
    with (
        patch.object(IoUringBlockIO, "validate_uring_cmd_device"),
        patch("lmcache_rust_raw_block_io.RawBlockDevice", return_value=fake),
    ):
        core = SizeClassRawBlockCore(config)
    real_write = fake.batched_write
    started, release = threading.Event(), threading.Event()

    def held_write(offsets: Sequence[int], *args: Any, **kwargs: Any) -> int:
        if offsets[0] == META + SMALL_STRIDE:
            started.set()
            assert release.wait(10)
        return real_write(offsets, *args, **kwargs)

    try:
        assert _put(core, 1, SMALL)
        thread = None
        if sibling == "pending":
            fake.batched_write = held_write  # type: ignore[method-assign]
            thread = _put_in_thread(core, 2, SMALL)
            assert started.wait(10)
        else:
            assert _put(core, 2, SMALL)
        fake.uecc_on_next_wait_batch = True
        assert _read(core, 1, SMALL) is None
        assert _rel(core, 1) is None
        if thread is not None:
            release.set()
            thread.join(10)
        # The sibling does not overlap the failed read: it commits and serves.
        assert _rel(core, 2) == SMALL_STRIDE
        assert _read(core, 2, SMALL) == _payload(2, SMALL)
        status = core.report_status()
        assert status["quarantined_slot_count"] == 1
        assert status["usable_capacity_bytes"] == SLOT
        # A retired slot leaves the usage at once and takes no new owners;
        # only the checkpoint-index floor (a few bytes) remains.
        _, total, by_salt = core.size_class_usage(1.0)
        assert total < SMALL_STRIDE and by_salt.get("", 0) < SMALL_STRIDE
        assert _put(core, 3, SMALL)
        assert _rel(core, 3) == SLOT
        assert core.size_class_usage(1.0)[1] == SMALL_STRIDE
        assert core.delete_many([_key(2).encoded]) == [True]
        assert core.size_class_usage(1.0)[1] == SMALL_STRIDE
        assert _put(core, 4, SMALL)
        assert _rel(core, 4) == SLOT + SMALL_STRIDE
        assert core.size_class_usage(1.0)[1] == 2 * SMALL_STRIDE
        _assert_owner_buckets(core)
    finally:
        core.close()


def test_load_off_run_releases_pinned_slots_after_rewriting_both_copies(
    tmp_path: Path,
) -> None:
    path = _device(tmp_path, 2)
    core = _open(path, slots=2)
    assert _put(core, 1, SMALL) and _put(core, 2, BIG)
    core.close()

    core = _open(path, slots=2, load_checkpoint_on_init=False)
    try:
        assert not _put(core, 3, MID)  # both slots keep the unloaded classes
        assert _put(core, 4, SMALL)
        core.checkpoint_now()
        assert core.delete_many([_key(4).encoded]) == [True]
        core.checkpoint_now()
        # This run has rewritten both copies: the old cache is gone.
        assert _put(core, 3, MID)
        assert _read(core, 3, MID) == _payload(3, MID)
        core.checkpoint_now()
        assert _status(core, "parked_segment_count") == 0
    finally:
        core.close()


class _UnencodablePositions:
    """Cached positions whose list form the checkpoint encoder rejects."""

    def tolist(self) -> list[object]:
        return [object()]


def test_batch_record_preparation_failure_reserves_nothing(tmp_path: Path) -> None:
    core = _open(_device(tmp_path, 2), _Faults(batch=True), slots=2)
    try:
        objs = [make_memory_obj(_payload(c, SMALL)) for c in (1, 2, 3)]
        objs[1].metadata.cached_positions = cast(torch.Tensor, _UnencodablePositions())
        result = core.put_many([_key(c) for c in (1, 2, 3)], objs)
        assert result.results == [True, False, True]
        assert _status(core, "inflight_key_count") == 0
        assert [_rel(core, c) for c in (1, 3)] == [0, SMALL_STRIDE]
        assert _put(core, 2, SMALL)
        assert _rel(core, 2) == 2 * SMALL_STRIDE
        for chunk in (1, 2, 3):
            assert _read(core, chunk, SMALL) == _payload(chunk, SMALL)
    finally:
        core.close()


def _budget_core(
    tmp_path: Path, meta: int, faults: _Faults | None = None, **overrides: Any
) -> Any:
    slots = 64
    path = make_raw_block_file(tmp_path, meta + slots * SLOT)
    return _open(
        path,
        faults,
        slots=slots,
        capacity_bytes=meta + slots * SLOT,
        meta_total_bytes=meta,
        **overrides,
    )


def test_refusal_caused_by_reservations_raises_no_eviction_pressure(
    tmp_path: Path,
) -> None:
    held = _HeldWrite(outcome="fail", data_base=64 * 1024)
    held.armed = False
    core = _budget_core(tmp_path, 64 * 1024, _Faults(write=held))
    try:
        chunk = 0
        while _put(core, chunk, SMALL):
            chunk += 1
        assert core.delete_many([_key(c).encoded for c in range(3)]) == [True] * 3
        held.armed = True
        thread = _put_in_thread(core, 1000, SMALL)
        assert held.started.wait(10)
        refused = 2000
        while _put(core, refused, SMALL):
            refused += 1
        # The refused record fits the committed index: evicting would not
        # help, the held reservation will commit or fail.
        capacity, total, _ = core.size_class_usage(1.0)
        assert total < capacity
        held.release.set()
        thread.join(10)
        assert _put(core, refused, SMALL)
    finally:
        core.close()


def test_record_larger_than_an_empty_index_is_refused_without_pressure(
    tmp_path: Path,
) -> None:
    core = _budget_core(tmp_path, 16 * 1024)
    try:
        obj = make_memory_obj(_payload(1, SMALL))
        obj.metadata.cached_positions = torch.arange(4096)
        assert core.put_many([_key(1)], [obj]).results == [False]
        capacity, total, by_salt = core.size_class_usage(1.0)
        assert total < capacity and by_salt.get("", 0) < capacity
        assert _put(core, 2, SMALL)
    finally:
        core.close()


@pytest.mark.parametrize("first_metadata_write", ["ok", "fail"])
def test_blocked_store_fails_at_once_and_forced_checkpoint_releases(
    tmp_path: Path, first_metadata_write: str
) -> None:
    """A clean index with periodic checkpoints off still gets released.

    After a failed forced write the request stays pending and is retried.
    """
    path = _device(tmp_path, 2)
    core = _open(path, slots=2)
    assert _put(core, 1, SMALL) and _put(core, 2, BIG)
    core.checkpoint_now()
    assert core.delete_many([_key(1).encoded]) == [True]
    core.checkpoint_now()
    crash_point = path.read_bytes()
    core.close()

    # Restart: the newer copy names only slot 1; the older one still names
    # slot 0, which is parked from history. The index is clean.
    path.write_bytes(crash_point)
    attempts: list[int] = []

    def metadata_write(offsets: list[int]) -> str | None:
        if offsets[0] >= META:
            return None
        attempts.append(1)
        return "fail" if first_metadata_write == "fail" and len(attempts) == 1 else None

    core = _open(
        path, _Faults(write=metadata_write), slots=2, meta_checkpoint_interval_sec=1
    )
    try:
        assert _status(core, "parked_segment_count") == 1
        assert _status(core, "metadata_dirty_total") == 0
        seq = _status(core, "metadata_seq")
        start = time.monotonic()
        assert not _put(core, 3, MID)
        assert time.monotonic() - start < 1.0
        _wait_until(lambda: _status(core, "parked_segment_count") == 0)
        assert _status(core, "metadata_seq") > seq
        if first_metadata_write == "fail":
            assert len(attempts) >= 2
        assert _put(core, 3, MID)
        assert _rel(core, 3) == 0
        assert _read(core, 2, BIG) == _payload(2, BIG)
    finally:
        core.close()


def test_failed_store_in_a_load_off_run_writes_no_checkpoint(tmp_path: Path) -> None:
    """An uncommitted store must not make the run supersede the old copies."""
    path = _device(tmp_path, 4)
    core = _open(path, slots=4)
    assert _put(core, 1, SMALL)
    core.checkpoint_now()
    assert _put(core, 2, MID)
    core.checkpoint_now()
    core.close()
    before = path.read_bytes()[:META]

    faults = _Faults(write=lambda offsets: "fail" if offsets[0] >= META else None)
    core = _open(path, faults, slots=4, load_checkpoint_on_init=False)
    assert not _put(core, 3, SMALL)
    assert not core.put_many(
        [_key(4), _key(5)], [make_memory_obj(_payload(c, BIG)) for c in (4, 5)]
    ).results[0]
    core.close()
    assert path.read_bytes()[:META] == before

    core = _open(path, slots=4)
    try:
        assert _read(core, 1, SMALL) == _payload(1, SMALL)
        assert _read(core, 2, MID) == _payload(2, MID)
    finally:
        core.close()


def test_committed_index_is_reported_when_a_later_duplicate_commits(
    tmp_path: Path,
) -> None:
    attempts: list[int] = []

    def first_data_write_fails(offsets: list[int]) -> str | None:
        if offsets[0] < META:
            return None
        attempts.append(1)
        return "fail" if len(attempts) == 1 else None

    core = _open(_device(tmp_path, 2), _Faults(write=first_data_write_fails), slots=2)
    try:
        result = core.put_many(
            [_key(1), _key(1)],
            [make_memory_obj(_payload(1, SMALL)), make_memory_obj(_payload(9, MID))],
        )
        assert isinstance(result, RawBlockSizeClassPutResult)
        assert result.results == [False, True]
        assert result.committed == [(1, MID)]
        assert _read(core, 1, MID) == _payload(9, MID)
    finally:
        core.close()


def test_pressure_from_never_stored_salts_stays_bounded(tmp_path: Path) -> None:
    core = _budget_core(tmp_path, 64 * 1024)
    try:
        chunk = 0
        while _put(core, chunk, SMALL):
            chunk += 1
        for refused in range(200):
            assert not _put(core, 10_000 + refused, SMALL, salt=f"new-{refused}")
        capacity, total, by_salt = core.size_class_usage(1.0)
        # One global floor; no per-salt entry for salts without records.
        assert total == capacity and set(by_salt) == {""}
        assert core.delete_many([_key(c).encoded for c in range(4)]) == [True] * 4
        assert core.size_class_usage(1.0)[1] < capacity
    finally:
        core.close()


def test_budget_refusal_leaves_allocator_and_affinity_counters_untouched(
    tmp_path: Path,
) -> None:
    core = _budget_core(tmp_path, 64 * 1024, fdp_slot_affinity_enabled=True)
    try:
        chunk = 0
        while _put(core, chunk, SMALL, placement_id=1):
            chunk += 1
        before = {
            name: _status(core, name)
            for name in (
                "next_slot",
                "free_slot_count",
                "fdp_slot_affinity_hit_count",
                "fdp_slot_affinity_fallback_count",
            )
        }
        assert not _put(core, chunk + 1, MID, placement_id=2)
        assert {name: _status(core, name) for name in before} == before
    finally:
        core.close()


class _DeletingPositions:
    """Cached positions whose encoding deletes a key, between preparation
    and reservation of a store."""

    def __init__(self, core: RawBlockCore, encoded_key: str) -> None:
        self.core = core
        self.encoded_key = encoded_key

    def tolist(self) -> list[int]:
        self.core.delete_many([self.encoded_key])
        return []


@pytest.mark.parametrize("batch", [False, True], ids=["single", "batch"])
def test_key_deleted_between_preparation_and_reservation_is_stored(
    tmp_path: Path, batch: bool
) -> None:
    core = _open(_device(tmp_path, 4), _Faults(batch=batch), slots=4)
    try:
        assert _put(core, 1, SMALL)
        replacement = make_memory_obj(_payload(7, SMALL))
        if batch:
            other = make_memory_obj(_payload(2, SMALL))
            other.metadata.cached_positions = cast(
                torch.Tensor, _DeletingPositions(core, _key(1).encoded)
            )
            result = core.put_many([_key(1), _key(2)], [replacement, other])
            assert result.results == [True, True]
        else:
            replacement.metadata.cached_positions = cast(
                torch.Tensor, _DeletingPositions(core, _key(1).encoded)
            )
            assert core.put_many([_key(1)], [replacement]).results == [True]
        assert _read(core, 1, SMALL) == _payload(7, SMALL)
    finally:
        core.close()


def test_sparse_segment_hands_out_sub_slots_in_order_around_survivors(
    tmp_path: Path,
) -> None:
    segment = 1 << 20  # 128 sub-slots of 8 KiB
    path = make_raw_block_file(tmp_path, META + 2 * segment)
    config = replace(
        make_raw_block_core_config(path, capacity_bytes=META + 2 * segment),
        slot_size_classes_enabled=True,
        slot_bytes=segment,
    )
    core = SizeClassRawBlockCore(config)
    for chunk in range(50):
        assert _put(core, chunk, SMALL)
    assert (
        core.delete_many([_key(c).encoded for c in range(50) if c != 40]) == [True] * 49
    )
    core.close()

    core = SizeClassRawBlockCore(config)
    try:
        assert _rel(core, 40) == 40 * SMALL_STRIDE
        offsets = []
        for chunk in range(100, 227):
            assert _put(core, chunk, SMALL)
            offsets.append(_rel(core, chunk))
        expected = [j * SMALL_STRIDE for j in range(128) if j != 40]
        assert offsets == expected
        # A freed sub-slot is reused first.
        assert core.delete_many([_key(105).encoded]) == [True]
        assert _put(core, 300, SMALL)
        assert _rel(core, 300) == 5 * SMALL_STRIDE
        assert _put(core, 301, SMALL)
        assert _rel(core, 301) == segment
        assert _read(core, 40, SMALL) == _payload(40, SMALL)
    finally:
        core.close()


def _present_keys_core(tmp_path: Path) -> RawBlockCore:
    return _open(_device(tmp_path, 32), _Faults(batch=True), slots=32)


@pytest.mark.parametrize(
    ("stored", "requested"), [(3, 3), (64, 100)], ids=["all-present", "chunk-present"]
)
def test_batch_with_already_stored_keys_succeeds(
    tmp_path: Path, stored: int, requested: int
) -> None:
    """A batch (or a whole 64-key chunk) of stored keys reports success."""
    core = _present_keys_core(tmp_path)
    try:
        keys = [_key(c) for c in range(requested)]
        objs = [make_memory_obj(_payload(c, SMALL)) for c in range(requested)]
        assert core.put_many(keys[:stored], objs[:stored]).results == [True] * stored
        result = core.put_many(keys, objs)
        assert result.results == [True] * requested
        assert len(result.stored_keys) == requested - stored
        for chunk in {0, stored - 1, requested - 1}:
            assert _read(core, chunk, SMALL) == _payload(chunk, SMALL)
    finally:
        core.close()


def test_first_store_of_each_stride_logs_its_fit_once(tmp_path: Path) -> None:
    core = _open(_device(tmp_path, 4), slots=4)
    try:
        with patch.object(raw_block_core, "logger") as log:
            for chunk in range(3):
                assert _put(core, chunk, SMALL)
            assert not _put(core, 10, SLOT)
            assert not _put(core, 11, SLOT)
        infos = [
            call.args for call in log.info.call_args_list if "stride" in call.args[0]
        ]
        assert infos == [(infos[0][0], SMALL_STRIDE, 8, SLOT)]
        errors = [call.args for call in log.error.call_args_list]
        assert len(errors) == 1 and errors[0][1:] == (SLOT + 4096, SLOT, SLOT + 4096)
    finally:
        core.close()


def test_concurrent_first_stores_of_one_size_log_once(tmp_path: Path) -> None:
    core = _open(_device(tmp_path, 8), _Faults(batch=True), slots=8)
    try:
        with patch.object(raw_block_core, "logger") as log:
            threads = [
                threading.Thread(target=_put, args=(core, chunk, SMALL))
                for chunk in range(16)
            ]
            for thread in threads:
                thread.start()
            for thread in threads:
                thread.join(10)
        infos = [c.args for c in log.info.call_args_list if "stride" in c.args[0]]
        assert len(infos) == 1 and infos[0][1:] == (SMALL_STRIDE, 8, SLOT)
    finally:
        core.close()


def test_first_store_size_logging_stops_after_many_sizes(tmp_path: Path) -> None:
    core = _open(_device(tmp_path, 2), slots=2)
    try:
        with patch.object(raw_block_core, "logger") as log:
            for n in range(70):
                assert not _put(core, n, SLOT + 4096 * n)
        errors = [c for c in log.error.call_args_list if "stride" in c.args[0]]
        summaries = [c for c in log.info.call_args_list if "no longer" in c.args[0]]
        assert len(errors) == 64 and len(summaries) == 1
    finally:
        core.close()


def test_unexpected_write_path_error_releases_the_reservation(tmp_path: Path) -> None:
    faults = _Faults(batch=True)
    core = _open(_device(tmp_path, 2), faults, slots=2)
    try:
        assert _put(core, 1, SMALL)
        faults.lease_error = lambda: TypeError("unexpected")
        with pytest.raises(TypeError, match="unexpected"):
            core.put_many(
                [_key(2), _key(3)],
                [make_memory_obj(_payload(c, SMALL)) for c in (2, 3)],
            )
        faults.lease_error = lambda: None
        assert _status(core, "inflight_key_count") == 0
        assert _put(core, 4, SMALL)
        assert _rel(core, 4) == SMALL_STRIDE
    finally:
        core.close()


def test_recovery_skips_records_with_non_integer_fields(tmp_path: Path) -> None:
    path = _device(tmp_path, 4)
    core = _open(path, slots=4)
    for chunk in range(3):
        assert _put(core, chunk, SMALL)
    core.close()
    data = json.loads(_copy_payload(path, 0))
    entries = data["entries"]
    entries[_key(0).encoded]["offset"] = str(entries[_key(0).encoded]["offset"])
    entries[_key(1).encoded]["size"] = float(entries[_key(1).encoded]["size"])
    _write_copy(path, 0, 1, msgspec.json.encode(data))

    core = _open(path, slots=4)
    try:
        assert [_rel(core, c) for c in range(3)] == [None, None, 2 * SMALL_STRIDE]
        assert _read(core, 2, SMALL) == _payload(2, SMALL)
    finally:
        core.close()


def test_failed_chunk_cleanup_keeps_another_stores_reservation(
    tmp_path: Path,
) -> None:
    """Store A's handled failure frees key K; store B reserves K; A then fails
    unexpectedly. A's cleanup must leave B's reservation and bytes alone."""
    faults = _Faults(batch=True)
    core = _open(_device(tmp_path, 4), faults, slots=4)
    a_waiting, b_held, release_b = (threading.Event() for _ in range(3))
    a_leases: list[int] = []

    def lease_error() -> Exception | None:
        if threading.current_thread().name != "store-a":
            return None
        a_leases.append(1)
        if len(a_leases) == 1:
            return RuntimeError("handled lease failure for K")
        a_waiting.set()
        assert b_held.wait(10)
        return TypeError("unexpected failure for L")

    def hold_b(offsets: list[int]) -> str | None:
        if threading.current_thread().name == "store-b" and offsets[0] >= META:
            b_held.set()
            assert release_b.wait(10)
        return None

    faults.lease_error = lease_error
    faults.write = hold_b
    errors: list[BaseException] = []

    def store_a() -> None:
        try:
            core.put_many(
                [_key(1), _key(2)],
                [make_memory_obj(_payload(c, SMALL)) for c in (1, 2)],
            )
        except TypeError as e:
            errors.append(e)

    a = threading.Thread(target=store_a, name="store-a")
    b = threading.Thread(target=_put, args=(core, 1, MID), name="store-b")
    try:
        a.start()
        assert a_waiting.wait(10)
        b.start()
        a.join(10)
        assert not a.is_alive()
        assert len(errors) == 1
        assert core.exists_inflight(_key(1).encoded)
        assert not core.exists_inflight(_key(2).encoded)
        release_b.set()
        b.join(10)
        assert not b.is_alive()
        assert _read(core, 1, MID) == _payload(1, MID)
        assert _status(core, "inflight_key_count") == 0
        faults.lease_error = lambda: None
        faults.write = lambda offsets: None
        assert _put(core, 2, SMALL)
    finally:
        release_b.set()
        core.close()


def test_segment_reuses_lowest_freed_sub_slot_and_restarts_when_empty(
    tmp_path: Path,
) -> None:
    core = _open(_device(tmp_path, 1), slots=1)
    try:
        for chunk in range(8):
            assert _put(core, chunk, SMALL)
        core.checkpoint_now()  # gate slot 0 so an emptied segment stays parked
        assert core.delete_many([_key(c).encoded for c in (6, 2, 4)]) == [True] * 3
        for chunk in (10, 11, 12):
            assert _put(core, chunk, SMALL)
        # Freed sub-slots are reused lowest first.
        assert [_rel(core, c) for c in (10, 11, 12)] == [
            2 * SMALL_STRIDE,
            4 * SMALL_STRIDE,
            6 * SMALL_STRIDE,
        ]
        live = [0, 1, 3, 5, 7, 10, 11, 12]
        assert core.delete_many([_key(c).encoded for c in live]) == [True] * 8
        assert _status(core, "parked_segment_count") == 1
        # An emptied segment hands out sub-slots from the start again.
        for chunk in (20, 21):
            assert _put(core, chunk, SMALL)
        assert [_rel(core, c) for c in (20, 21)] == [0, SMALL_STRIDE]
        assert _read(core, 21, SMALL) == _payload(21, SMALL)
    finally:
        core.close()


def _evict_isolated(
    core: SizeClassRawBlockCore,
    quota: dict[str, int],
    lru: dict[str, list[int]],
) -> None:
    """One pass of per-salt eviction (watermark 0.8, ratio 0.2), oldest first."""
    _, _, by_salt = core.size_class_usage(0.8)
    for salt, used in by_salt.items():
        if used >= 0.8 * quota[salt]:
            count = math.ceil(len(lru[salt]) * 0.2)
            victims, lru[salt] = lru[salt][:count], lru[salt][count:]
            core.delete_many([_key(chunk, salt).encoded for chunk in victims])


@pytest.mark.parametrize("b_has_small_entry", [False, True])
def test_isolated_eviction_makes_room_for_a_refused_class(
    tmp_path: Path, b_has_small_entry: bool
) -> None:
    """Pressure lands on the salt holding the fragmented space, not on b."""
    core = _open(_device(tmp_path, 3), slots=3)
    assert isinstance(core, SizeClassRawBlockCore)
    quota = {"a": 3 * SLOT // 2, "b": 3 * SLOT // 2}
    try:
        for chunk in range(24):
            assert _put(core, chunk, SMALL, salt="a")
        # Two objects stay in each of a's three segments: no slot is free.
        assert all(
            core.delete_many(
                [_key(chunk, "a").encoded for chunk in range(24) if chunk % 8 >= 2]
            )
        )
        lru: dict[str, list[int]] = {
            "a": [chunk for chunk in range(24) if chunk % 8 < 2],
            "b": [],
        }
        if b_has_small_entry:
            # It lands in a's segment: evicting it would free nothing.
            assert _put(core, 100, SMALL, salt="b")
            lru["b"].append(100)
        for _ in range(10):
            if _put(core, 1000, BIG, salt="b"):
                break
            _evict_isolated(core, quota, lru)
        else:
            pytest.fail("b's whole-slot store starved under per-salt eviction")
        assert lru["b"] == ([100] if b_has_small_entry else [])
    finally:
        core.close()


def _assert_owner_buckets(core: SizeClassRawBlockCore) -> None:
    """White box: the owner-count buckets match a scan of the segments."""
    expected: dict[int, set[int]] = {}
    with core._lock:
        segments = core._segments
        buckets = core._owner_buckets
        for slot, seg in segments.items():
            if seg.committed and not seg.retired:
                expected.setdefault(len(seg.owners), set()).add(slot)
        assert {count: set(slots) for count, slots in buckets.items()} == expected


def test_owner_buckets_follow_stores_deletes_and_failed_writes(
    tmp_path: Path,
) -> None:
    rng = random.Random(7)
    faults = _Faults(write=lambda offsets: "fail" if rng.random() < 0.05 else None)
    core = _open(_device(tmp_path, 4), faults, slots=4)
    assert isinstance(core, SizeClassRawBlockCore)
    live: list[tuple[int, str]] = []
    try:
        for chunk in range(400):
            if live and rng.random() < 0.45:
                victim = live.pop(rng.randrange(len(live)))
                core.delete_many([_key(*victim).encoded])
            else:
                salt = rng.choice(["a", "b", "c"])
                if _put(core, chunk, rng.choice([SMALL, MID, BIG]), salt=salt):
                    live.append((chunk, salt))
            _assert_owner_buckets(core)
    finally:
        core.close()


def test_isolated_eviction_empties_a_segment_shared_by_salts(tmp_path: Path) -> None:
    """Pressure lands on the owners of a mixed segment, not only its home salt."""
    core = _open(_device(tmp_path, 3), slots=3)
    assert isinstance(core, SizeClassRawBlockCore)
    capacity = 3 * SLOT
    quota = {
        "a": int(capacity * 0.15),
        "b": int(capacity * 0.22),
        "c": int(capacity * 0.63),
    }
    lru: dict[str, list[int]] = {"a": [], "b": [], "c": []}

    def put(chunk: int, size: int, salt: str) -> bool:
        stored = _put(core, chunk, size, salt=salt)
        if stored:
            lru[salt].append(chunk)
        return stored

    def delete(chunk: int, salt: str) -> None:
        assert core.delete_many([_key(chunk, salt).encoded]) == [True]
        lru[salt].remove(chunk)

    try:
        for chunk in range(8):
            assert put(chunk, SMALL, "c")  # slot 0, home c
        for chunk in range(100, 108):
            assert put(chunk, SMALL, "a")  # slot 1, home a
        assert put(200, MID, "a")  # slot 2, home a
        assert put(300, MID, "c")  # into a's slot 2
        delete(200, "a")
        delete(100, "a")
        assert put(301, SMALL, "c")  # into a's slot 1
        for chunk in range(101, 106):
            delete(chunk, "a")
        new_chunk = 1000
        for _ in range(15):
            if _put(core, 5000, BIG, salt="b"):
                break
            _evict_isolated(core, quota, lru)
            # a keeps storing one small object per round.
            if put(new_chunk, SMALL, "a"):
                new_chunk += 1
        else:
            pytest.fail("b's whole-slot store starved behind a mixed segment")
    finally:
        core.close()


def test_requesting_salt_is_charged_only_with_entries_of_the_refused_class(
    tmp_path: Path,
) -> None:
    core = _open(_device(tmp_path, 2), slots=2)
    assert isinstance(core, SizeClassRawBlockCore)
    floor = math.ceil(0.8 * 2 * SLOT)
    try:
        # Two full MID segments, a's first: the fewest-owner pick is a's.
        assert _put(core, 1, MID, salt="a") and _put(core, 2, MID, salt="a")
        assert _put(core, 3, MID, salt="b") and _put(core, 4, MID, salt="b")
        # b's own MID entries are a way to free room: b is charged too.
        assert not _put(core, 5, MID, salt="b")
        assert core.size_class_usage(0.8)[2] == {"a": floor, "b": floor}
        # A refusal from c (no MID entries) charges only the segment's owners.
        assert not _put(core, 6, MID, salt="c")
        assert core.size_class_usage(0.8)[2] == {"a": floor, "b": 2 * MID_STRIDE}
    finally:
        core.close()


def test_delete_under_pressure_wakes_the_checkpoint_thread(tmp_path: Path) -> None:
    core = _open(
        _device(tmp_path, 2),
        slots=2,
        meta_enable_periodic=False,
        meta_checkpoint_interval_sec=1,
    )
    assert isinstance(core, SizeClassRawBlockCore)
    try:
        for chunk in range(16):
            assert _put(core, chunk, SMALL)
        core.checkpoint_now()
        assert not _put(core, 99, BIG)
        assert all(core.delete_many([_key(chunk).encoded for chunk in range(8)]))
        assert _status(core, "parked_segment_count") == 1
        # No store follows: only the delete can have asked for checkpoints.
        deadline = time.monotonic() + 10
        while _status(core, "parked_segment_count"):
            assert time.monotonic() < deadline
            time.sleep(0.05)
    finally:
        core.close()


def test_refused_store_waits_for_an_emptied_segment_instead_of_evicting(
    tmp_path: Path,
) -> None:
    """One eviction pass empties a segment; usage then waits for checkpoints."""
    core = _open(_device(tmp_path, 10), slots=10, meta_checkpoint_interval_sec=1)
    assert isinstance(core, SizeClassRawBlockCore)
    capacity = 10 * SLOT
    try:
        for chunk in range(80):
            assert _put(core, chunk, SMALL)
        core.checkpoint_now()
        assert _status(core, "occupied_segment_count") == 10
        assert not _put(core, 999, BIG)
        assert _status(core, "slot_refused_store_count") == 1
        assert core.size_class_usage(0.8)[1] >= math.ceil(0.8 * capacity)
        # The emptied segment stays named by a checkpoint: it is parked, and
        # the forced checkpoints, not more eviction, release it.
        assert all(core.delete_many([_key(chunk).encoded for chunk in range(8)]))
        assert _status(core, "parked_segment_count") == 1
        assert _status(core, "occupied_segment_count") == 9
        assert core.size_class_usage(0.8)[1] == 72 * SMALL_STRIDE
        deadline = time.monotonic() + 10
        while not _put(core, 999, BIG):
            assert time.monotonic() < deadline
            assert core.size_class_usage(0.8)[1] == 72 * SMALL_STRIDE
            time.sleep(0.05)
        assert core.indexed_key_count() == 73
    finally:
        core.close()


def test_record_larger_than_an_empty_copy_is_refused_without_pressure(
    tmp_path: Path,
) -> None:
    core = _open(_device(tmp_path, 2), slots=2)
    assert isinstance(core, SizeClassRawBlockCore)
    try:
        for chunk in range(SLOT // SMALL_STRIDE):
            assert _put(core, chunk, SMALL)
        assert _put(core, 50, MID)
        # No small sub-slot and no slot is free, so no candidate offset exists.
        obj = make_memory_obj(_payload(99, SMALL))
        obj.metadata.cached_positions = torch.arange(CONTAINER)
        assert core.put_many([_key(99)], [obj]).results == [False]
        stored = SLOT + MID_STRIDE  # below the 0.8 watermark of two slots
        assert core.size_class_usage(0.8)[1:] == (stored, {"": stored})
    finally:
        core.close()


def test_salt_churn_in_a_shared_segment_keeps_salts_independent(
    tmp_path: Path,
) -> None:
    core = _open(_device(tmp_path, 1), slots=1)
    assert isinstance(core, SizeClassRawBlockCore)
    try:
        live: list[int] = []
        for n in range(200):
            assert _put(core, n, SMALL, salt=f"salt-{n}")
            live.append(n)
            if len(live) > 3:
                old = live.pop(0)
                assert core.delete_many([_key(old, f"salt-{old}").encoded]) == [True]
        _, total, by_salt = core.size_class_usage(1.0)
        # Each salt is charged its own strides, whoever shares the segment.
        assert by_salt == {f"salt-{n}": SMALL_STRIDE for n in live}
        assert total == 3 * SMALL_STRIDE
    finally:
        core.close()


class _BlockingPositions:
    """Cached positions whose encoding waits until the core has closed."""

    def __init__(self, entered: threading.Event, closed: threading.Event) -> None:
        self.entered = entered
        self.closed = closed

    def tolist(self) -> list[int]:
        self.entered.set()
        assert self.closed.wait(10)
        return []


def test_store_prepared_across_close_does_not_report_success(tmp_path: Path) -> None:
    path = _device(tmp_path, 2)
    core = _open(path, _Faults(batch=True), slots=2)
    entered, closed = threading.Event(), threading.Event()
    obj = make_memory_obj(_payload(1, SMALL))
    obj.metadata.cached_positions = cast(
        torch.Tensor, _BlockingPositions(entered, closed)
    )
    results: list[list[bool]] = []
    store = threading.Thread(
        target=lambda: results.append(
            core.put_many([_key(1), _key(2)], [obj, obj]).results
        )
    )
    store.start()
    assert entered.wait(10)
    core.close()
    closed.set()
    store.join(10)
    assert not store.is_alive()
    assert results == [[False, False]]

    core = _open(path, slots=2)
    try:
        assert core.indexed_key_count() == 0
    finally:
        core.close()


def _positions_of_length(length: int) -> torch.Tensor:
    """Return cached positions whose JSON list form is ``length`` bytes."""
    # a zeros and b tens encode as 1 + 2a + 3b bytes ("[0,10]" is 6).
    need = length - 1
    tens = need % 2
    zeros = (need - 3 * tens) // 2
    return torch.tensor([0] * zeros + [10] * tens, dtype=torch.long)


@pytest.mark.parametrize("extra", [0, 1], ids=["exact-fit", "one-byte-over"])
def test_checkpoint_budget_is_exact_on_an_empty_device(
    tmp_path: Path, extra: int
) -> None:
    """A record that exactly fills an empty checkpoint copy is stored."""
    meta = 16 * 1024
    payload_cap = meta // 2 - 4096
    probe = _budget_core(tmp_path, meta)
    obj = make_memory_obj(_payload(1, SMALL))
    obj.metadata.cached_positions = _positions_of_length(3)
    assert probe.put_many([_key(1)], [obj]).results == [True]
    probe.checkpoint_now()
    probe.close()
    probe_payload = _copy_header(tmp_path / "raw_block_ci.bin", 0)[2]

    core = _budget_core(tmp_path, meta)
    try:
        obj = make_memory_obj(_payload(1, SMALL))
        obj.metadata.cached_positions = _positions_of_length(
            3 + payload_cap - probe_payload + extra
        )
        stored = core.put_many([_key(1)], [obj]).results == [True]
        assert stored is (extra == 0)
        capacity, total, _ = core.size_class_usage(1.0)
        # A full index reads as a full device; a refused lone record adds no
        # pressure.
        assert total == capacity if stored else total < capacity
        if stored:
            core.checkpoint_now()
            assert _copy_header(tmp_path / "raw_block_ci.bin", 0)[2] == payload_cap
    finally:
        core.close()


def test_uecc_on_a_stale_load_cancels_the_replacement_at_its_offset(
    tmp_path: Path,
) -> None:
    """A load holding an old entry fails with UECC after the entry was
    deleted and a replacement reserved its sub-slot: the replacement fails,
    the slot stays retired and the healthy sibling keeps serving."""
    fake = _RecordingRawDevice(size=META + 2 * SLOT)
    config = replace(
        make_raw_block_core_config(tmp_path / "device", capacity_bytes=fake.size),
        slot_size_classes_enabled=True,
        io_engine="io_uring",
        use_uring_cmd=True,
        max_data_transfer_size=4096,
    )
    with (
        patch.object(IoUringBlockIO, "validate_uring_cmd_device"),
        patch("lmcache_rust_raw_block_io.RawBlockDevice", return_value=fake),
    ):
        core = SizeClassRawBlockCore(config)
    real_read, real_write = fake.batched_read, fake.batched_write
    read_held, read_go = threading.Event(), threading.Event()
    write_held, write_go = threading.Event(), threading.Event()

    def held_read(offsets: Sequence[int], *args: Any, **kwargs: Any) -> int:
        if threading.current_thread().name == "old-load":
            read_held.set()
            assert read_go.wait(10)
        return real_read(offsets, *args, **kwargs)

    def held_write(offsets: Sequence[int], *args: Any, **kwargs: Any) -> int:
        if threading.current_thread().name == "replacement":
            write_held.set()
            assert write_go.wait(10)
        return real_write(offsets, *args, **kwargs)

    loaded: list[bytes | None] = []
    stored: list[bool] = []
    try:
        assert core.put_many(
            [_key(1), _key(2)], [make_memory_obj(_payload(c, SMALL)) for c in (1, 2)]
        ).results == [True, True]
        fake.batched_read = held_read  # type: ignore[method-assign]
        fake.batched_write = held_write  # type: ignore[method-assign]
        load = threading.Thread(
            target=lambda: loaded.append(_read(core, 1, SMALL)), name="old-load"
        )
        load.start()
        assert read_held.wait(10)
        assert core.delete_many([_key(1).encoded]) == [True]
        store = threading.Thread(
            target=lambda: stored.append(_put(core, 3, SMALL)), name="replacement"
        )
        store.start()
        assert write_held.wait(10)
        fake.uecc_on_next_wait_batch = True
        read_go.set()
        load.join(10)
        write_go.set()
        store.join(10)
        assert not load.is_alive() and not store.is_alive()
        assert loaded == [None] and stored == [False]
        assert _rel(core, 3) is None
        assert _status(core, "quarantined_slot_count") == 1
        assert _read(core, 2, SMALL) == _payload(2, SMALL)
        assert _put(core, 4, SMALL) and _rel(core, 4) == SLOT
    finally:
        read_go.set()
        write_go.set()
        core.close()


class _UnexpectedCheckpointError(Exception):
    """A failure that is not one of the expected device I/O errors."""


def test_close_cleans_up_when_the_final_checkpoint_fails_unexpectedly(
    tmp_path: Path,
) -> None:
    faults = _Faults()
    before = set(threading.enumerate())
    core = _open(_device(tmp_path, 2), faults, slots=2)
    # Other tests' cores may still run threads of the same name.
    own_threads = set(threading.enumerate()) - before
    assert _put(core, 1, SMALL)

    def fail_metadata_write(offsets: list[int]) -> str | None:
        if offsets[0] < META:
            raise _UnexpectedCheckpointError("final checkpoint")
        return None

    faults.write = fail_metadata_write
    with pytest.raises(_UnexpectedCheckpointError):
        core.close()
    assert faults.closed
    assert not _status(core, "is_healthy")
    assert [t.name for t in own_threads] == ["raw-block-core-checkpoint"]
    assert not any(thread.is_alive() for thread in own_threads)
