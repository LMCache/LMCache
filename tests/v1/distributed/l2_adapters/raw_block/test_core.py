# SPDX-License-Identifier: Apache-2.0
"""Exercise the object store through the native connector's adapter."""

# Standard
from hashlib import blake2b
from pathlib import Path
import json
import struct
import time

# Third Party
import pytest

# First Party
from lmcache.v1.distributed.l2_adapters.raw_block import object_key_to_string
from lmcache.v1.distributed.l2_adapters.raw_block_l2_adapter import (
    RawBlockL2Adapter,
)
from tests.v1.distributed.l2_adapters.raw_block.test_raw_block_l2_adapter import (
    _make_config,
    _run_load,
    _run_lookup,
    _run_store,
    requires_raw_block_ext,
)
from tests.v1.distributed.l2_adapters.raw_block.test_utils import (
    is_skip_safe_device_setup_error,
    make_aligned_memory_obj,
    make_memory_obj,
    make_object_key,
    make_raw_block_file,
    memory_obj_bytes,
)

pytestmark = requires_raw_block_ext


@pytest.mark.parametrize(
    ("engine", "direct"),
    [("posix", False), ("io_uring", False), ("io_uring", True)],
)
def test_batch_roundtrip_and_duplicate(tmp_path: Path, engine: str, direct: bool):
    config = _make_config(str(make_raw_block_file(tmp_path)), io_engine=engine)
    config.use_odirect = direct
    config.iouring_queue_depth = 8
    try:
        adapter = RawBlockL2Adapter(config)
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
        assert adapter.get_usage().total_bytes_used == len(keys) * config.slot_bytes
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


def test_recover_legacy_checkpoint_and_reuse_stale_slot(tmp_path: Path):
    # Write a version-1 slot and index image using the original Python format.
    # The second checkpoint entry points to a header from a different key.
    # Third Party
    from lmcache_rust_raw_block_io import RawBlockDevice

    path = make_raw_block_file(tmp_path)
    config = _make_config(str(path), capacity_bytes=1024 * 1024 + 2 * 64 * 1024)
    good, stale = [make_object_key(i, cache_salt="tenant") for i in (10, 11)]
    payload = b"old raw-block payload"
    entries = {}
    with path.open("r+b") as image:
        for slot, key in enumerate((good, stale)):
            encoded = object_key_to_string(key)
            offset = config.meta_total_bytes + slot * config.slot_bytes
            entries[encoded] = {"offset": offset, "size": len(payload)}
            identity = encoded if slot == 0 else "reused-slot"
            image.seek(offset)
            image.write(
                struct.pack(
                    "<8s8sQ",
                    b"LMCBLK01",
                    blake2b(identity.encode(), digest_size=8).digest(),
                    len(payload),
                )
            )
            image.seek(offset + config.header_bytes)
            image.write(payload)
    device = RawBlockDevice(str(path), writable=True, use_odirect=False)
    try:
        doc = {
            "version": 1,
            "device_path": str(path),
            "capacity_bytes": config.capacity_bytes,
            "block_align": config.block_align,
            "header_bytes": config.header_bytes,
            "slot_bytes": config.slot_bytes,
            "meta_total_bytes": config.meta_total_bytes,
            "meta_magic": config.meta_magic,
            "meta_version": config.meta_version,
            "data_base_offset": config.meta_total_bytes,
            "next_slot": 2,
            "entries": entries,
        }
        device.write_checkpoint(
            config.meta_total_bytes,
            config.meta_magic.encode(),
            config.meta_version,
            5,
            json.dumps(doc).encode(),
        )
    finally:
        device.close()

    adapter = RawBlockL2Adapter(config)
    try:
        usage = adapter.get_usage()
        assert usage.total_capacity_bytes == 2 * config.slot_bytes
        assert usage.total_bytes_used == config.slot_bytes
        assert usage.bytes_by_cache_salt == {"tenant": config.slot_bytes}
        _, hits = _run_lookup(adapter, [good, stale])
        assert hits is not None and hits.get_indices_list() == [0]
        adapter.submit_unlock([good])
        obj = make_memory_obj(bytes(len(payload)))
        _, loaded = _run_load(adapter, [good], [obj])
        assert loaded is not None and loaded.test(0)
        assert memory_obj_bytes(obj) == payload
        assert _run_store(adapter, [stale], [make_memory_obj(payload)])
        assert adapter.get_usage().total_bytes_used == 2 * config.slot_bytes
    finally:
        adapter.close()


def test_checkpoint_can_run_while_adapter_is_open(tmp_path: Path) -> None:
    path = make_raw_block_file(tmp_path)
    config = _make_config(str(path))
    config.meta_enable_periodic = True
    config.meta_idle_quiet_ms = 0
    adapter = RawBlockL2Adapter(config)
    try:
        key = make_object_key(1)
        assert _run_store(adapter, [key], [make_memory_obj(b"checkpoint")])
        deadline = time.monotonic() + 5
        while adapter.report_status()["core"]["metadata_seq"] == 0:
            assert time.monotonic() < deadline
            time.sleep(0.05)
        reader_config = _make_config(str(path))
        reader = RawBlockL2Adapter(reader_config)
        try:
            assert reader.get_usage().total_bytes_used == config.slot_bytes
        finally:
            reader.close()
    finally:
        adapter.close()
