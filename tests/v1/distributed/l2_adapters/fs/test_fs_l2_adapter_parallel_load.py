# SPDX-License-Identifier: Apache-2.0
"""Parallel multi-file loads in the FS L2 adapter (issue #7892).

A load task used to read its files one after another. It now splits them into
bounded groups read concurrently. These tests pin that the results are
unchanged (every key lands in its own buffer, a missing, truncated or
corrupt file is a miss for that key alone) and that files of one batch are
actually read at the same time.
"""

# Standard
from pathlib import Path
from typing import cast
import threading
import time

# Third Party
import pytest

# First Party
from lmcache.v1.distributed.api import ObjectKey
from lmcache.v1.distributed.l2_adapters import fs_l2_adapter
from lmcache.v1.distributed.l2_adapters.fs_l2_adapter import (
    FSL2Adapter,
    FSL2AdapterConfig,
)
from lmcache.v1.memory_management import MemoryObj


class _Buf:
    def __init__(self, data: bytes) -> None:
        self._data = bytearray(data)

    def get_size(self) -> int:
        return len(self._data)

    @property
    def byte_array(self) -> memoryview:
        return memoryview(self._data)


def _key(i: int) -> ObjectKey:
    return ObjectKey(chunk_hash=i.to_bytes(32, "little"), model_name="llama", kv_rank=0)


def _wait(poll):
    deadline = time.monotonic() + 10.0
    while (result := poll()) is None:
        assert time.monotonic() < deadline, "task did not complete within 10s"
        time.sleep(0.002)
    return result


def _store(adp: FSL2Adapter, keys, payloads) -> None:
    bufs = cast("list[MemoryObj]", [_Buf(p) for p in payloads])
    task_id = adp.submit_store_task(keys, bufs)
    _wait(lambda: adp.pop_completed_store_tasks().get(task_id))


def _load(adp: FSL2Adapter, keys, size: int):
    bufs = [_Buf(bytes(size)) for _ in keys]
    task_id = adp.submit_load_task(keys, cast("list[MemoryObj]", bufs))
    bitmap = _wait(lambda: adp.query_load_result(task_id))
    return [bitmap.test(i) for i in range(len(keys))], [
        bytes(b.byte_array) for b in bufs
    ]


@pytest.fixture(params=["none", "crc32"])
def adapter(request, tmp_path: Path):
    adp = FSL2Adapter(
        FSL2AdapterConfig(base_path=str(tmp_path), checksum=request.param)
    )
    try:
        yield adp
    finally:
        adp.close()


def test_parallel_load_returns_each_key_in_its_own_buffer(adapter: FSL2Adapter) -> None:
    n = 40  # several groups
    keys = [_key(i) for i in range(n)]
    payloads = [bytes([i % 251]) * (1000 + 37 * i) for i in range(n)]
    for k, p in zip(keys, payloads, strict=True):
        _store(adapter, [k], [p])

    missing = _key(10_000)
    load_keys = keys[:20] + [missing] + keys[20:]
    bufs = [_Buf(bytes(len(p))) for p in payloads[:20]]
    bufs.append(_Buf(bytes(64)))
    bufs += [_Buf(bytes(len(p))) for p in payloads[20:]]
    task_id = adapter.submit_load_task(load_keys, cast("list[MemoryObj]", bufs))
    bitmap = _wait(lambda: adapter.query_load_result(task_id))

    for j, key in enumerate(load_keys):
        if key == missing:
            assert not bitmap.test(j)
            continue
        i = keys.index(key)
        assert bitmap.test(j), j
        assert bytes(bufs[j].byte_array) == payloads[i], j


def test_parallel_load_isolates_truncated_and_corrupt_files(
    adapter: FSL2Adapter,
) -> None:
    keys = [_key(i) for i in range(24)]
    payloads = [bytes([i + 1]) * 2048 for i in range(24)]
    _store(adapter, keys, payloads)
    # Truncate one file and, with crc32, corrupt another one's payload.
    p = adapter._key_to_path(keys[5])
    p.write_bytes(p.read_bytes()[:100])
    corrupt = None
    if adapter._use_crc32:
        corrupt = 17
        p = adapter._key_to_path(keys[corrupt])
        data = bytearray(p.read_bytes())
        data[3] ^= 0xFF
        p.write_bytes(bytes(data))

    hits, loaded = _load_mixed(adapter, keys, payloads)
    for i in range(len(keys)):
        if i == 5 or i == corrupt:
            assert not hits[i], i
        else:
            assert hits[i], i
            assert loaded[i] == payloads[i], i


def _load_mixed(adapter, keys, payloads):
    bufs = [_Buf(bytes(len(p))) for p in payloads]
    task_id = adapter.submit_load_task(keys, cast("list[MemoryObj]", bufs))
    bitmap = _wait(lambda: adapter.query_load_result(task_id))
    return [bitmap.test(i) for i in range(len(keys))], [
        bytes(b.byte_array) for b in bufs
    ]


def test_files_of_one_batch_are_read_concurrently(
    adapter: FSL2Adapter, monkeypatch: pytest.MonkeyPatch
) -> None:
    keys = [_key(i) for i in range(16)]
    payloads = [bytes([i + 1]) * 4096 for i in range(16)]
    _store(adapter, keys, payloads)

    # Every reader waits here until 2 readers are inside a read at once.
    # A sequential reader never gets company, so the barrier times out.
    barrier = threading.Barrier(2)
    overlapped = threading.Event()
    real_readinto = fs_l2_adapter._readinto_full

    def gated_readinto(f, buf):
        try:
            barrier.wait(timeout=3.0)
            overlapped.set()
        except threading.BrokenBarrierError:
            pass
        return real_readinto(f, buf)

    monkeypatch.setattr(fs_l2_adapter, "_readinto_full", gated_readinto)
    hits, loaded = _load_mixed(adapter, keys, payloads)
    assert all(hits)
    assert loaded == payloads
    assert overlapped.is_set(), "files of one load batch were read one at a time"


def test_concurrent_load_tasks_share_the_adapter(adapter: FSL2Adapter) -> None:
    keys = [_key(i) for i in range(32)]
    payloads = [bytes([i + 1]) * 3000 for i in range(32)]
    _store(adapter, keys, payloads)
    results: list = [None] * 4

    def run(t: int) -> None:
        sub = keys[t * 8 : (t + 1) * 8]
        results[t] = _load_mixed(adapter, sub, payloads[t * 8 : (t + 1) * 8])

    threads = [threading.Thread(target=run, args=(t,)) for t in range(4)]
    for th in threads:
        th.start()
    for th in threads:
        th.join()
    for t in range(4):
        hits, loaded = results[t]
        assert all(hits)
        assert loaded == payloads[t * 8 : (t + 1) * 8]
