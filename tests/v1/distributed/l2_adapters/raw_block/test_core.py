# SPDX-License-Identifier: Apache-2.0
"""Exercise the object store through the native connector's adapter."""

# Standard
from hashlib import blake2b
from pathlib import Path
from typing import cast
import json
import multiprocessing
import os
import resource
import signal
import struct
import time

# Third Party
import pytest

# First Party
from lmcache.v1.distributed.api import ObjectKey
from lmcache.v1.distributed.eviction import L2EvictionPolicy
from lmcache.v1.distributed.eviction_policy.lru import LRUEvictionPolicy
from lmcache.v1.distributed.l2_adapters.factory import (
    create_l2_adapter_from_registry,
)
from lmcache.v1.memory_management import MemoryObj
from tests.v1.distributed.l2_adapters.raw_block.test_raw_block_l2_adapter import (
    _make_config,
    _run_load,
    _run_lookup,
    _run_store,
    requires_raw_block_ext,
)
from tests.v1.distributed.l2_adapters.raw_block.test_utils import (
    is_skip_safe_device_setup_error,
    legacy_raw_block_key,
    make_aligned_memory_obj,
    make_memory_obj,
    make_object_key,
    make_raw_block_file,
    memory_obj_bytes,
)

pytestmark = requires_raw_block_ext


def _fail_overwrite_and_exit(path: Path, limit: int) -> None:
    adapter = create_l2_adapter_from_registry(_make_config(str(path)))
    adapter.delete([make_object_key(1)])
    assert adapter.get_usage().total_bytes_used == 0
    signal.signal(signal.SIGXFSZ, signal.SIG_IGN)
    _, hard = resource.getrlimit(resource.RLIMIT_FSIZE)
    resource.setrlimit(resource.RLIMIT_FSIZE, (limit, hard))
    assert not _run_store(adapter, [make_object_key(2)], [make_memory_obj(b"B" * 4096)])
    os._exit(0)  # Simulate process loss before the adapter writes a checkpoint.


def test_recovery_rejects_slot_after_partial_overwrite(tmp_path: Path) -> None:
    meta, slot, header = 1024 * 1024, 64 * 1024, 4096
    path = make_raw_block_file(tmp_path, meta + slot)
    config = _make_config(str(path))
    old_key = make_object_key(1)
    adapter = create_l2_adapter_from_registry(config)
    try:
        assert _run_store(adapter, [old_key], [make_memory_obj(b"A" * 4096)])
    finally:
        adapter.close()

    child = multiprocessing.get_context("spawn").Process(
        target=_fail_overwrite_and_exit, args=(path, meta + header + 2048)
    )
    child.start()
    try:
        child.join(15)
        assert child.exitcode == 0
    finally:
        if child.is_alive():
            child.kill()
            child.join()
        child.close()

    with path.open("rb") as device:
        device.seek(meta + header)
        assert device.read(4096) == b"B" * 2048 + b"A" * 2048

    adapter = create_l2_adapter_from_registry(config)
    try:
        _, hits = _run_lookup(adapter, [old_key, make_object_key(2)])
        assert hits is not None and hits.get_indices_list() == []
        assert adapter.get_usage().total_bytes_used == 0
    finally:
        adapter.close()


@pytest.mark.parametrize("partial", [False, True])
def test_posix_store_preserves_lru_prefix_order(tmp_path: Path, partial: bool) -> None:
    config = _make_config(str(make_raw_block_file(tmp_path)))
    adapter = create_l2_adapter_from_registry(config)
    policy = LRUEvictionPolicy()
    adapter.register_listener(L2EvictionPolicy(policy))
    keys = [make_object_key(i) for i in range(3)]
    objects: list[MemoryObj] = [make_memory_obj(b"payload") for _ in keys]
    soft, hard = resource.getrlimit(resource.RLIMIT_FSIZE)
    old_handler = signal.signal(signal.SIGXFSZ, signal.SIG_IGN)
    try:
        # In the partial case two prefixes commit and the last slot fails.
        if partial:
            resource.setrlimit(resource.RLIMIT_FSIZE, (1024 * 1024 + 2 * 65536, hard))
        assert _run_store(adapter, keys, objects) != partial
        committed = keys[:2] if partial else keys
        assert adapter.get_usage().total_bytes_used == len(committed) * 65536
        evicted = [key for act in policy.get_eviction_actions(1.0) for key in act.keys]
        assert evicted == committed[::-1]
    finally:
        resource.setrlimit(resource.RLIMIT_FSIZE, (soft, hard))
        signal.signal(signal.SIGXFSZ, old_handler)
        adapter.close()


@pytest.mark.parametrize(
    ("engine", "direct"),
    [("posix", False), ("io_uring", False), ("io_uring", True)],
)
def test_batch_roundtrip_and_duplicate(tmp_path: Path, engine: str, direct: bool):
    config = _make_config(str(make_raw_block_file(tmp_path)), io_engine=engine)
    config.setup_config["use_odirect"] = direct
    config.setup_config["iouring_queue_depth"] = 8
    try:
        adapter = create_l2_adapter_from_registry(config)
    except OSError as error:
        if is_skip_safe_device_setup_error(error):
            pytest.skip(f"{engine} direct={direct} unavailable: {error}")
        raise
    try:
        # Cross the connector's group boundary with an unaligned payload.
        keys = [make_object_key(i) for i in range(65)]
        payload = bytes(range(255)) * 17
        source = make_aligned_memory_obj(payload)
        assert _run_store(adapter, keys + [keys[-1]], [source] * (len(keys) + 1))
        assert _run_store(adapter, keys[:1], [make_memory_obj(b"duplicate")])
        slot_bytes = cast(int, config.setup_config["slot_bytes"])
        assert adapter.get_usage().total_bytes_used == len(keys) * slot_bytes
        _, found = _run_lookup(adapter, keys)
        assert found is not None and found.get_indices_list() == list(range(len(keys)))

        outputs = [make_aligned_memory_obj(bytes(len(payload))) for _ in keys]
        _, loaded = _run_load(adapter, keys, outputs)
        assert loaded is not None and loaded.get_indices_list() == list(
            range(len(keys))
        )
        assert [memory_obj_bytes(obj) for obj in outputs] == [payload] * len(keys)
        adapter.submit_unlock(keys)
    finally:
        adapter.close()


@pytest.mark.parametrize("direct", [False, True])
def test_recover_legacy_checkpoint_and_reuse_stale_slot(
    tmp_path: Path, direct: bool
) -> None:
    # Write a version-1 slot and index image using the original Python format.
    # The second checkpoint entry points to a header from a different key.
    # Third Party
    from lmcache_rust_raw_block_io import RawBlockDevice

    path = make_raw_block_file(tmp_path)
    block_align = header_bytes = 4096
    meta_total_bytes, slot_bytes = 1024 * 1024, 64 * 1024
    extra_keys = [make_object_key(i, cache_salt="tenant") for i in range(20, 35)]
    slot_count = 2 + len(extra_keys)
    capacity_bytes = meta_total_bytes + slot_count * slot_bytes
    meta_magic, meta_version = "LMCIDX01", 1
    config = _make_config(str(path), capacity_bytes=capacity_bytes)
    config.setup_config["use_odirect"] = direct
    good = ObjectKey(
        b"legacy-1",
        "org/模型-SEP-%",
        -1,
        1 << 80,
        "tenant",
        tags={"é": "😀", "ascii": "line\nline"},
    )
    stale = make_object_key(11, cache_salt="tenant")
    payload = b"old raw-block payload"
    entries = {}
    with path.open("r+b") as image:
        for slot, key in enumerate([good, stale, *extra_keys]):
            encoded = legacy_raw_block_key(key)
            offset = meta_total_bytes + slot * slot_bytes
            entries[encoded] = {"offset": offset, "size": len(payload)}
            identity = "reused-slot" if key == stale else encoded
            image.seek(offset)
            image.write(
                struct.pack(
                    "<8s8sQ",
                    b"LMCBLK01",
                    blake2b(identity.encode(), digest_size=8).digest(),
                    len(payload),
                )
            )
            image.seek(offset + header_bytes)
            image.write(payload)
    device = RawBlockDevice(str(path), writable=True, use_odirect=False)
    try:
        doc = {
            "version": 1,
            "device_path": str(path),
            "capacity_bytes": capacity_bytes,
            "block_align": block_align,
            "header_bytes": header_bytes,
            "slot_bytes": slot_bytes,
            "meta_total_bytes": meta_total_bytes,
            "meta_magic": meta_magic,
            "meta_version": meta_version,
            "data_base_offset": meta_total_bytes,
            "next_slot": slot_count,
            "entries": entries,
        }
        device.write_checkpoint(
            meta_total_bytes,
            meta_magic.encode(),
            meta_version,
            5,
            json.dumps(doc).encode(),
        )
    finally:
        device.close()

    try:
        adapter = create_l2_adapter_from_registry(config)
    except OSError as error:
        if direct and is_skip_safe_device_setup_error(error):
            pytest.skip(f"POSIX O_DIRECT unavailable: {error}")
        raise
    try:
        usage = adapter.get_usage()
        assert usage.total_capacity_bytes == slot_count * slot_bytes
        used_bytes = (slot_count - 1) * slot_bytes
        assert usage.total_bytes_used == used_bytes
        assert usage.bytes_by_cache_salt == {"tenant": used_bytes}
        _, hits = _run_lookup(adapter, [good, stale, *extra_keys])
        assert hits is not None and hits.get_indices_list() == [
            0,
            *range(2, slot_count),
        ]
        adapter.submit_unlock([good, *extra_keys])
        obj = make_memory_obj(bytes(len(payload)))
        _, loaded = _run_load(adapter, [good], [obj])
        assert loaded is not None and loaded.test(0)
        assert memory_obj_bytes(obj) == payload
        assert _run_store(adapter, [stale], [make_memory_obj(payload)])
        assert adapter.get_usage().total_bytes_used == slot_count * slot_bytes
        adapter.delete([good, stale, *extra_keys])
        assert adapter.get_usage().bytes_by_cache_salt == {}
    finally:
        adapter.close()


def test_checkpoint_can_run_while_adapter_is_open(tmp_path: Path) -> None:
    path = make_raw_block_file(tmp_path)
    config = _make_config(str(path))
    config.setup_config["meta_enable_periodic"] = True
    config.setup_config["meta_idle_quiet_ms"] = 0
    config.setup_config["meta_checkpoint_interval_sec"] = 2
    started = time.monotonic()
    adapter = create_l2_adapter_from_registry(config)
    try:
        key = make_object_key(1)
        assert _run_store(adapter, [key], [make_memory_obj(b"checkpoint")])
        deadline = time.monotonic() + 5
        while adapter.report_status()["core"]["metadata_seq"] == 0:
            assert time.monotonic() < deadline
            time.sleep(0.05)
        assert time.monotonic() - started >= 2
        reader_config = _make_config(str(path))
        reader = create_l2_adapter_from_registry(reader_config)
        try:
            assert (
                reader.get_usage().total_bytes_used == config.setup_config["slot_bytes"]
            )
        finally:
            reader.close()
    finally:
        adapter.close()
