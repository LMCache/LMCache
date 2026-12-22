# SPDX-License-Identifier: Apache-2.0
"""CuFileReader: whole files into registered GPU memory."""

# Standard
import os
import time

# Third Party
import pytest
import torch

# First Party
from lmcache import torch_device_type
from lmcache.v1.gpu_connector import file_reader
from lmcache.v1.gpu_connector.file_reader import CuFileReader, FileTarget

PAGE = 4096
MIB = 1 << 20

needs_gds_dir = pytest.mark.skipif(
    torch_device_type != "cuda" or "LMCACHE_GDS_TEST_DIR" not in os.environ,
    reason="needs a GPU and LMCACHE_GDS_TEST_DIR",
)


@pytest.mark.parametrize("returned", [-1, -5, 2**64 - 1, 0, 99])
def test_errors_and_short_reads_raise(returned):
    with pytest.raises(OSError):
        file_reader._check_read(returned, 100, "f")


def test_reading_past_the_payload_is_fine():
    file_reader._check_read(100, 100, "f")
    file_reader._check_read(PAGE, 100, "f")


def _wait(read):
    deadline = time.monotonic() + 30
    while not read.is_finished():
        assert time.monotonic() < deadline
        time.sleep(1e-3)
    return read.succeeded()


@needs_gds_dir
def test_files_land_at_their_offsets_and_bad_files_fail():
    folder = os.path.join(os.environ["LMCACHE_GDS_TEST_DIR"], "reader-test")
    os.makedirs(folder, exist_ok=True)
    sizes = [100, PAGE, 5 * PAGE + 7, 16 * MIB, 33 * MIB + 5]
    raw = torch.zeros(64 * MIB + PAGE, dtype=torch.uint8, device="cuda")
    skip = -raw.data_ptr() % PAGE
    buffer = raw[skip : skip + 64 * MIB]
    reader = CuFileReader()
    region = reader.register_region(buffer)
    targets, expected, offset = [], [], PAGE
    try:
        for i, size in enumerate(sizes):
            data = os.urandom(size)
            path = os.path.join(folder, f"{i}")
            with open(path, "wb") as f:
                f.write(data)
            os.sync()
            targets.append(FileTarget(path, size, offset))
            expected.append(data)
            offset += -(-size // PAGE) * PAGE + PAGE
        assert _wait(reader.read_many(region, targets))
        for target, data in zip(targets, expected, strict=True):
            got = buffer[target.offset : target.offset + target.size]
            assert got.cpu().numpy().tobytes() == data
        missing = FileTarget(os.path.join(folder, "none"), PAGE, 0)
        assert not _wait(reader.read_many(region, [missing]))
        short = FileTarget(targets[0].path, 2 * PAGE, 0)
        assert not _wait(reader.read_many(region, [short]))
    finally:
        reader.deregister_region(region)
        for target in targets:
            os.remove(target.path)
        os.rmdir(folder)
