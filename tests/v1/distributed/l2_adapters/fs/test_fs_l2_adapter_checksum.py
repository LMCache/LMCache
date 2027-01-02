# SPDX-License-Identifier: Apache-2.0
"""FSL2Adapter with ``checksum="crc32"``: a file that fails its CRC32 is a miss."""

# Standard
from pathlib import Path
from typing import cast
import mmap
import time

# Third Party
import pytest

# First Party
from lmcache.v1.distributed.api import ObjectKey
from lmcache.v1.distributed.l2_adapters.fs_l2_adapter import (
    FSL2Adapter,
    FSL2AdapterConfig,
)
from lmcache.v1.memory_management import MemoryObj

_KEY = ObjectKey(chunk_hash=b"\xde\xad\xbe\xef", model_name="llama", kv_rank=0)
_PAYLOAD = bytes(range(256)) * 16


class _Buf:
    """MemoryObj stand-in. mmap memory is page-aligned, so with
    ``use_odirect`` the adapter takes its O_DIRECT path where it can."""

    def __init__(self, data: bytes) -> None:
        self.byte_array = memoryview(mmap.mmap(-1, len(data)))
        self.byte_array[:] = data

    def get_size(self) -> int:
        return len(self.byte_array)


def _wait(poll):
    deadline = time.monotonic() + 5.0
    while (result := poll()) is None:
        assert time.monotonic() < deadline, "task did not complete within 5s"
        time.sleep(0.01)
    return result


def _store(adp: FSL2Adapter) -> None:
    task_id = adp.submit_store_task([_KEY], cast("list[MemoryObj]", [_Buf(_PAYLOAD)]))
    assert _wait(lambda: adp.pop_completed_store_tasks().get(task_id)).is_successful()


def _load(adp: FSL2Adapter) -> bytes | None:
    """Return the loaded bytes, or None on a miss."""
    buf = _Buf(bytes(len(_PAYLOAD)))
    task_id = adp.submit_load_task([_KEY], cast("list[MemoryObj]", [buf]))
    hit = _wait(lambda: adp.query_load_result(task_id)).test(0)
    return bytes(buf.byte_array) if hit else None


@pytest.fixture(params=[False, True], ids=["buffered", "odirect"])
def adapter(request, tmp_path: Path):
    adp = FSL2Adapter(
        FSL2AdapterConfig(
            base_path=str(tmp_path), checksum="crc32", use_odirect=request.param
        )
    )
    yield adp
    adp.close()


def test_round_trip(adapter: FSL2Adapter) -> None:
    _store(adapter)
    size = adapter._key_to_path(_KEY).stat().st_size
    assert size == len(_PAYLOAD) + 8
    assert adapter.get_usage().total_bytes_used == size
    assert _load(adapter) == _PAYLOAD


@pytest.mark.parametrize("damage", ["payload", "trailer", "no_trailer"])
def test_damaged_file_is_a_miss_and_left_alone(
    adapter: FSL2Adapter, damage: str
) -> None:
    _store(adapter)
    path = adapter._key_to_path(_KEY)
    data = bytearray(path.read_bytes())
    if damage == "no_trailer":  # as written with checksum="none"
        del data[len(_PAYLOAD) :]
    else:
        data[0 if damage == "payload" else -1] ^= 1
    path.write_bytes(data)

    assert _load(adapter) is None
    assert path.read_bytes() == data


def test_unknown_checksum_is_rejected(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="checksum"):
        FSL2AdapterConfig.from_dict({"base_path": str(tmp_path), "checksum": "md5"})
