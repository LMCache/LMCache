# SPDX-License-Identifier: Apache-2.0

# Future
from __future__ import annotations

# Standard
from pathlib import Path
import ctypes
import errno
import os
import platform
import subprocess
import sys

# Third Party
import pytest

# First Party
from tests.v1.distributed.l2_adapters.raw_block.test_utils import (
    RAW_BLOCK_CI_BLOCK_ALIGN,
    RAW_BLOCK_CI_CAPACITY_BYTES,
    is_skip_safe_io_error,
    make_raw_block_file,
)

lmcache_rust_raw_block_io = pytest.importorskip("lmcache_rust_raw_block_io")
RawBlockDevice = lmcache_rust_raw_block_io.RawBlockDevice


def _buffer_address(buffer: bytearray | memoryview) -> int:
    return ctypes.addressof(ctypes.c_char.from_buffer(buffer))


def _make_aligned_buffer(size: int, alignment: int) -> tuple[bytearray, memoryview]:
    backing = bytearray(size + alignment - 1)
    offset = (-_buffer_address(backing)) % alignment
    return backing, memoryview(backing)[offset : offset + size]


def test_raw_block_device_posix_roundtrip_on_tmp_file(tmp_path):
    path = make_raw_block_file(tmp_path)
    dev = RawBlockDevice(
        str(path),
        writable=True,
        use_odirect=False,
        alignment=RAW_BLOCK_CI_BLOCK_ALIGN,
        io_engine="posix",
        iouring_queue_depth=8,
    )

    try:
        assert dev.size_bytes() == RAW_BLOCK_CI_CAPACITY_BYTES

        payload1 = bytearray(b"raw-block-posix-ci-payload")
        payload2 = bytearray(bytes(range(64)))
        out1 = bytearray(len(payload1))
        out2 = bytearray(len(payload2))

        dev.pwrite_from_buffer(4096, payload1, len(payload1), len(payload1))
        dev.pwrite_from_buffer(8192, payload2, len(payload2), len(payload2))

        dev.pread_into(4096, out1, len(out1), len(out1))
        dev.pread_into(8192, out2, len(out2), len(out2))

        assert out1 == payload1
        assert out2 == payload2
    finally:
        dev.close()


def test_raw_block_device_discard_zeroes_only_the_file_range(tmp_path: Path) -> None:
    path = tmp_path / "raw_block_discard.bin"
    path.write_bytes(b"\xab" * (1024 * 1024))
    start = 64 * 1024
    length = 256 * 1024
    dev = RawBlockDevice(
        str(path),
        writable=True,
        use_odirect=False,
        alignment=RAW_BLOCK_CI_BLOCK_ALIGN,
        io_engine="posix",
        iouring_queue_depth=8,
    )
    try:
        try:
            dev.discard(start, length)
        except OSError as exc:
            if exc.errno == errno.EOPNOTSUPP:
                pytest.skip("filesystem cannot punch holes")
            raise
    finally:
        dev.close()

    data = path.read_bytes()
    assert data[start : start + length].count(0) == length
    assert data[:start].count(0xAB) == start
    assert data[start + length :].count(0xAB) == len(data) - start - length


def test_raw_block_device_discard_rejects_character_device() -> None:
    dev = RawBlockDevice(
        os.devnull,
        writable=True,
        use_odirect=False,
        alignment=RAW_BLOCK_CI_BLOCK_ALIGN,
        io_engine="posix",
        iouring_queue_depth=8,
    )
    try:
        with pytest.raises(OSError) as exc_info:
            dev.discard(0, RAW_BLOCK_CI_BLOCK_ALIGN)
    finally:
        dev.close()
    assert exc_info.value.errno == errno.EOPNOTSUPP


def test_raw_block_device_read_past_capacity_raises(tmp_path):
    path = make_raw_block_file(tmp_path)
    dev = RawBlockDevice(
        str(path),
        writable=True,
        use_odirect=False,
        alignment=RAW_BLOCK_CI_BLOCK_ALIGN,
        io_engine="posix",
        iouring_queue_depth=8,
    )

    try:
        out = bytearray(1)
        with pytest.raises(RuntimeError, match="unexpected EOF"):
            dev.pread_into(RAW_BLOCK_CI_CAPACITY_BYTES, out, len(out), len(out))
    finally:
        dev.close()


@pytest.mark.skipif(platform.system() != "Linux", reason="io_uring is Linux only")
def test_raw_block_device_iouring_best_effort_roundtrip(tmp_path):
    path = make_raw_block_file(tmp_path)
    dev = None
    try:
        dev = RawBlockDevice(
            str(path),
            writable=True,
            use_odirect=False,
            alignment=RAW_BLOCK_CI_BLOCK_ALIGN,
            io_engine="io_uring",
            iouring_queue_depth=8,
        )

        payload = bytearray(b"raw-block-iouring-ci-payload")
        out = bytearray(len(payload))

        batch_id = dev.batched_write([4096], [payload], [len(payload)])
        assert dev.wait_iouring(batch_id) == ([True], [])
        batch_id = dev.batched_read([4096], [out], [len(out)])
        assert dev.wait_iouring(batch_id) == ([True], [])

        assert out == payload
    except Exception as e:
        if is_skip_safe_io_error(e):
            pytest.skip(f"io_uring is unavailable on this runner: {e}")
        raise
    finally:
        if dev is not None:
            dev.close()


def test_raw_block_device_iouring_batched_write_padded_roundtrip(tmp_path):
    path = make_raw_block_file(tmp_path)
    dev = None
    try:
        dev = RawBlockDevice(
            str(path),
            writable=True,
            use_odirect=False,
            alignment=RAW_BLOCK_CI_BLOCK_ALIGN,
            io_engine="io_uring",
            iouring_queue_depth=8,
        )

        payload = bytearray(b"padded-payload")
        total = RAW_BLOCK_CI_BLOCK_ALIGN
        out = bytearray(total)

        # payload_len < total_len: the source holds only len(payload) bytes but
        # the transfer is padded up to total. batched_write must copy only the
        # payload and zero-fill the tail.
        batch_id = dev.batched_write(
            [4096], [payload], [total], payload_lens=[len(payload)]
        )
        dev.wait_iouring(batch_id)
        batch_id = dev.batched_read([4096], [out], [total])
        dev.wait_iouring(batch_id)

        assert out[: len(payload)] == payload
        assert out[len(payload) :] == bytearray(total - len(payload))
    except Exception as e:
        if is_skip_safe_io_error(e):
            pytest.skip(f"io_uring is unavailable on this runner: {e}")
        raise
    finally:
        if dev is not None:
            dev.close()


def test_raw_block_device_iouring_batched_write_zeroes_existing_tail(tmp_path):
    path = make_raw_block_file(tmp_path)
    dev = None
    try:
        dev = RawBlockDevice(
            str(path),
            writable=True,
            use_odirect=False,
            alignment=RAW_BLOCK_CI_BLOCK_ALIGN,
            io_engine="io_uring",
            iouring_queue_depth=8,
        )

        payload = b"padded-payload"
        total = RAW_BLOCK_CI_BLOCK_ALIGN
        buf = bytearray([0xAB]) * total
        buf[: len(payload)] = payload
        out = bytearray(total)

        batch_id = dev.batched_write(
            [4096], [buf], [total], payload_lens=[len(payload)]
        )
        dev.wait_iouring(batch_id)
        batch_id = dev.batched_read([4096], [out], [total])
        dev.wait_iouring(batch_id)

        assert out[: len(payload)] == payload
        assert out[len(payload) :] == bytearray(total - len(payload))
    except Exception as e:
        if is_skip_safe_io_error(e):
            pytest.skip(f"io_uring is unavailable on this runner: {e}")
        raise
    finally:
        if dev is not None:
            dev.close()


def test_raw_block_device_iouring_batched_write_mixed_padding_batch(tmp_path):
    path = make_raw_block_file(tmp_path)
    dev = None
    try:
        dev = RawBlockDevice(
            str(path),
            writable=True,
            use_odirect=False,
            alignment=RAW_BLOCK_CI_BLOCK_ALIGN,
            io_engine="io_uring",
            iouring_queue_depth=8,
        )

        total = RAW_BLOCK_CI_BLOCK_ALIGN
        non_padded = bytearray(b"non-padded")
        zero_tail_payload = b"zero-tail-payload"
        zero_tail = bytearray(total)
        zero_tail[: len(zero_tail_payload)] = zero_tail_payload
        stale_tail_payload = b"stale-tail-payload"
        stale_tail = bytearray([0xEF]) * total
        stale_tail[: len(stale_tail_payload)] = stale_tail_payload
        short_payload = bytearray(b"short-source-payload")

        offsets = [4096, 8192, 12288, 16384]
        buffers = [non_padded, zero_tail, stale_tail, short_payload]
        total_lens = [len(non_padded), total, total, total]
        payload_lens = [
            len(non_padded),
            len(zero_tail_payload),
            len(stale_tail_payload),
            len(short_payload),
        ]

        batch_id = dev.batched_write(
            offsets, buffers, total_lens, payload_lens=payload_lens
        )
        dev.wait_iouring(batch_id)

        outs = [
            bytearray(len(non_padded)),
            bytearray(total),
            bytearray(total),
            bytearray(total),
        ]
        batch_id = dev.batched_read(offsets, outs, total_lens)
        dev.wait_iouring(batch_id)

        assert outs[0] == non_padded
        assert outs[1][: len(zero_tail_payload)] == zero_tail_payload
        assert outs[1][len(zero_tail_payload) :] == bytearray(
            total - len(zero_tail_payload)
        )
        assert outs[2][: len(stale_tail_payload)] == stale_tail_payload
        assert outs[2][len(stale_tail_payload) :] == bytearray(
            total - len(stale_tail_payload)
        )
        assert outs[3][: len(short_payload)] == short_payload
        assert outs[3][len(short_payload) :] == bytearray(total - len(short_payload))
    except Exception as e:
        if is_skip_safe_io_error(e):
            pytest.skip(f"io_uring is unavailable on this runner: {e}")
        raise
    finally:
        if dev is not None:
            dev.close()


def test_raw_block_device_iouring_write_uring_zeroes_existing_tail(tmp_path):
    path = make_raw_block_file(tmp_path)
    dev = None
    try:
        dev = RawBlockDevice(
            str(path),
            writable=True,
            use_odirect=False,
            alignment=RAW_BLOCK_CI_BLOCK_ALIGN,
            io_engine="io_uring",
            iouring_queue_depth=8,
        )

        payload = b"serial-padded-payload"
        total = RAW_BLOCK_CI_BLOCK_ALIGN
        buf = bytearray([0xCD]) * total
        buf[: len(payload)] = payload
        out = bytearray(total)

        dev.write_uring(4096, buf, len(payload), total)
        batch_id = dev.batched_read([4096], [out], [total])
        dev.wait_iouring(batch_id)

        assert out[: len(payload)] == payload
        assert out[len(payload) :] == bytearray(total - len(payload))
    except Exception as e:
        if is_skip_safe_io_error(e):
            pytest.skip(f"io_uring is unavailable on this runner: {e}")
        raise
    finally:
        if dev is not None:
            dev.close()


def test_raw_block_device_iouring_batched_write_validates_payload_lengths(tmp_path):
    path = make_raw_block_file(tmp_path)
    dev = None
    try:
        dev = RawBlockDevice(
            str(path),
            writable=True,
            use_odirect=False,
            alignment=RAW_BLOCK_CI_BLOCK_ALIGN,
            io_engine="io_uring",
            iouring_queue_depth=8,
        )

        with pytest.raises(
            ValueError, match="payload_lens must have same length as offsets"
        ):
            dev.batched_write([4096], [bytearray(b"payload")], [4096], payload_lens=[])

        with pytest.raises(ValueError, match="total_len must be >= payload_len"):
            dev.batched_write([4096], [bytearray(b"payload")], [4], payload_lens=[5])

        with pytest.raises(ValueError, match="input buffer too small"):
            dev.batched_write([4096], [bytearray(b"x")], [4096], payload_lens=[2])
    except Exception as e:
        if is_skip_safe_io_error(e):
            pytest.skip(f"io_uring is unavailable on this runner: {e}")
        raise
    finally:
        if dev is not None:
            dev.close()


@pytest.mark.skipif(
    os.getenv("LMCACHE_RUN_ODIRECT_SMOKE") != "1",
    reason="O_DIRECT smoke is opt-in and not part of default PR CI",
)
def test_raw_block_device_odirect_batched_write_padded_roundtrip(tmp_path):
    path = make_raw_block_file(tmp_path)
    dev = None
    try:
        dev = RawBlockDevice(
            str(path),
            writable=True,
            use_odirect=True,
            alignment=RAW_BLOCK_CI_BLOCK_ALIGN,
            io_engine="io_uring",
            iouring_queue_depth=8,
        )

        payload = bytearray(b"padded-odirect-payload")
        total = RAW_BLOCK_CI_BLOCK_ALIGN

        batch_id = dev.batched_write(
            [4096], [payload], [total], payload_lens=[len(payload)]
        )
        dev.wait_iouring(batch_id)
        dev.close()
        dev = None

        # Read the bytes physically written with a non-O_DIRECT device so the
        # padding region can be inspected without aligned-buffer requirements.
        verify = RawBlockDevice(
            str(path),
            writable=False,
            use_odirect=False,
            alignment=RAW_BLOCK_CI_BLOCK_ALIGN,
            io_engine="posix",
            iouring_queue_depth=8,
        )
        try:
            out = bytearray(total)
            verify.pread_into(4096, out, total, total)
            assert out[: len(payload)] == payload
            assert out[len(payload) :] == bytearray(total - len(payload))
        finally:
            verify.close()
    except Exception as e:
        if is_skip_safe_io_error(e):
            pytest.skip(f"O_DIRECT is unavailable on this runner: {e}")
        raise
    finally:
        if dev is not None:
            dev.close()


@pytest.mark.skipif(platform.system() != "Linux", reason="io_uring is Linux only")
def test_raw_block_device_iouring_fixed_buffer_subranges(tmp_path: Path) -> None:
    path = make_raw_block_file(tmp_path)
    dev = None
    try:
        dev = RawBlockDevice(
            str(path),
            writable=True,
            use_odirect=False,
            alignment=RAW_BLOCK_CI_BLOCK_ALIGN,
            io_engine="io_uring",
            iouring_queue_depth=8,
        )

        region_size = 2 * RAW_BLOCK_CI_BLOCK_ALIGN
        _backing, registered = _make_aligned_buffer(
            2 * region_size,
            RAW_BLOCK_CI_BLOCK_ALIGN,
        )
        base_ptr = _buffer_address(registered)

        assert dev.fixed_buffer_status() == (False, 0)

        with pytest.raises(ValueError, match="null pointer"):
            dev.register_fixed_buffers([0], [1])
        with pytest.raises(ValueError, match="zero size"):
            dev.register_fixed_buffers([base_ptr], [0])
        with pytest.raises(ValueError, match="1 GiB"):
            dev.register_fixed_buffers([base_ptr], [(1 << 30) + 1])
        with pytest.raises(ValueError, match="overlap"):
            dev.register_fixed_buffers(
                [base_ptr, base_ptr + RAW_BLOCK_CI_BLOCK_ALIGN],
                [region_size, region_size],
            )

        assert dev.fixed_buffer_status() == (False, 0)

        dev.register_fixed_buffers(
            [base_ptr, base_ptr + region_size],
            [region_size, region_size],
        )
        assert dev.fixed_buffer_status() == (True, 2 * region_size)
        with pytest.raises(RuntimeError, match="already registered"):
            dev.register_fixed_buffers([base_ptr], [region_size])
        assert dev.fixed_buffer_status() == (True, 2 * region_size)

        scalar_payload = b"fixed-buffer scalar interior subrange"
        scalar_view = registered[128 : 128 + len(scalar_payload)]
        scalar_view[:] = scalar_payload
        dev.write_uring(4096, scalar_view, len(scalar_view), len(scalar_view))
        scalar_view[:] = bytes(len(scalar_view))
        dev.read_uring(4096, scalar_view, len(scalar_view), len(scalar_view))
        assert bytes(scalar_view) == scalar_payload

        interior_payload = b"fixed-buffer batched interior subrange"
        interior_start = region_size + 128
        interior_view = registered[
            interior_start : interior_start + len(interior_payload)
        ]
        interior_view[:] = interior_payload

        crossing_payload = bytes(range(64))
        crossing_start = region_size - len(crossing_payload) // 2
        crossing_view = registered[
            crossing_start : crossing_start + len(crossing_payload)
        ]
        crossing_view[:] = crossing_payload

        batch_id = dev.batched_write(
            [8192, 12288],
            [interior_view, crossing_view],
            [len(interior_view), len(crossing_view)],
        )
        assert dev.wait_iouring(batch_id) == ([True, True], [])

        interior_view[:] = bytes(len(interior_view))
        crossing_view[:] = bytes(len(crossing_view))
        batch_id = dev.batched_read(
            [8192, 12288],
            [interior_view, crossing_view],
            [len(interior_view), len(crossing_view)],
        )
        assert dev.wait_iouring(batch_id) == ([True, True], [])
        assert bytes(interior_view) == interior_payload
        assert bytes(crossing_view) == crossing_payload
        dev.close()
        assert dev.fixed_buffer_status() == (False, 0)
    except Exception as e:
        message = str(e).lower()
        memlock_unavailable = (
            "register_buffers failed" in message and "cannot allocate memory" in message
        )
        if is_skip_safe_io_error(e) or memlock_unavailable:
            pytest.skip(f"io_uring fixed buffers are unavailable on this runner: {e}")
        raise
    finally:
        if dev is not None:
            dev.close()


@pytest.mark.skipif(platform.system() != "Linux", reason="io_uring is Linux only")
@pytest.mark.parametrize("queue_depth", [1, 2])
def test_raw_block_device_iouring_batch_exceeds_queue_depth(
    tmp_path: Path, queue_depth: int
) -> None:
    path = make_raw_block_file(tmp_path)
    try:
        device = RawBlockDevice(
            str(path),
            writable=True,
            use_odirect=False,
            io_engine="io_uring",
            iouring_queue_depth=queue_depth,
        )
    except Exception as error:
        if is_skip_safe_io_error(error):
            pytest.skip(f"io_uring unavailable: {error}")
        raise

    try:
        payloads = [bytearray([index]) * 4096 for index in range(32)]
        buffers = [bytearray(4096) for _ in payloads]
        offsets = [4096 * index for index in range(len(payloads))]
        lengths = [4096] * len(payloads)
        batch = device.batched_write(offsets, payloads, lengths)
        assert device.wait_iouring(batch) == ([True] * len(payloads), [])
        batch = device.batched_read(offsets, buffers, lengths)
        assert device.wait_iouring(batch) == ([True] * len(payloads), [])
        assert buffers == payloads
    finally:
        device.close()


@pytest.mark.skipif(platform.system() != "Linux", reason="io_uring is Linux only")
@pytest.mark.parametrize("remaining_bytes", [0, 4])
def test_raw_block_device_iouring_eof_terminates(
    tmp_path: Path, remaining_bytes: int
) -> None:
    path = make_raw_block_file(tmp_path)
    try:
        device = RawBlockDevice(
            str(path), writable=False, io_engine="io_uring", use_odirect=False
        )
    except Exception as error:
        if is_skip_safe_io_error(error):
            pytest.skip(f"io_uring unavailable: {error}")
        raise
    device.close()

    result = subprocess.run(
        [
            sys.executable,
            "-c",
            """
import sys
from lmcache_rust_raw_block_io import RawBlockDevice

device = RawBlockDevice(
    sys.argv[1], writable=False, io_engine="io_uring", use_odirect=False
)
try:
    for wait, error_type in (
        (device.wait_iouring, str), (device.wait_iouring_exceptions, Exception)
    ):
        batch = device.batched_read([int(sys.argv[2])], [bytearray(8)], [8])
        success, errors = wait(batch)
        assert success == [False], success
        assert len(errors) == 1, errors
        idx, error = errors[0]
        assert idx == 0 and isinstance(error, error_type), errors
finally:
    device.close()
""",
            str(path),
            str(RAW_BLOCK_CI_CAPACITY_BYTES - remaining_bytes),
        ],
        capture_output=True,
        text=True,
        timeout=15,
    )
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.skipif(platform.system() != "Linux", reason="io_uring is Linux only")
@pytest.mark.parametrize("cleanup", ["close", "drop", "exit"])
def test_raw_block_device_iouring_cleanup_without_wait(
    tmp_path: Path, cleanup: str
) -> None:
    """Clean up outstanding batches on close, deallocation, and interpreter exit."""
    path = make_raw_block_file(tmp_path)
    try:
        device = RawBlockDevice(
            str(path),
            writable=True,
            io_engine="io_uring",
            use_odirect=False,
            iouring_queue_depth=2,
        )
    except Exception as error:
        if is_skip_safe_io_error(error):
            pytest.skip(f"io_uring unavailable: {error}")
        raise
    device.close()

    result = subprocess.run(
        [
            sys.executable,
            "-c",
            """
import gc
import sys
from lmcache_rust_raw_block_io import RawBlockDevice

device = RawBlockDevice(
    sys.argv[1], writable=True, io_engine="io_uring", use_odirect=False,
    iouring_queue_depth=2,
)
buffers = [bytearray([index]) * 4096 for index in range(32)]
device.batched_write(
    [4096 * index for index in range(len(buffers))], buffers, [4096] * len(buffers)
)
del buffers
if sys.argv[2] == "close":
    device.close()
    device.close()
elif sys.argv[2] == "drop":
    del device
    gc.collect()
""",
            str(path),
            cleanup,
        ],
        capture_output=True,
        text=True,
        timeout=15,
    )
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.skipif(
    os.getenv("LMCACHE_RUN_ODIRECT_SMOKE") != "1",
    reason="O_DIRECT smoke is opt-in and not part of default PR CI",
)
def test_raw_block_device_odirect_optional_smoke(tmp_path):
    path = make_raw_block_file(tmp_path)
    dev = None
    try:
        dev = RawBlockDevice(
            str(path),
            writable=True,
            use_odirect=True,
            alignment=RAW_BLOCK_CI_BLOCK_ALIGN,
            io_engine="posix",
            iouring_queue_depth=8,
        )

        payload = bytearray([17]) * RAW_BLOCK_CI_BLOCK_ALIGN
        out = bytearray(len(payload))
        dev.pwrite_from_buffer(4096, payload, len(payload), len(payload))
        dev.pread_into(4096, out, len(out), len(out))
        assert out == payload
    except Exception as e:
        if is_skip_safe_io_error(e):
            pytest.skip(f"O_DIRECT is unavailable on this runner: {e}")
        raise
    finally:
        if dev is not None:
            dev.close()
