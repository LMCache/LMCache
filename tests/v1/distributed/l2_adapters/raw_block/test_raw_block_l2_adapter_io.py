# SPDX-License-Identifier: Apache-2.0

# Future
from __future__ import annotations

# Standard
from pathlib import Path

# Third Party
import pytest

# First Party
from tests.v1.distributed.l2_adapters.raw_block.test_utils import (
    RAW_BLOCK_CI_BLOCK_ALIGN,
    RAW_BLOCK_CI_CAPACITY_BYTES,
    RAW_BLOCK_CI_HEADER_BYTES,
    RAW_BLOCK_CI_META_TOTAL_BYTES,
    RAW_BLOCK_CI_SLOT_BYTES,
    install_lmcache_native_fallback,
    make_empty_memory_obj,
    make_memory_obj,
    make_object_key,
    make_raw_block_file,
    memory_obj_bytes,
    wait_for_event_fd,
)

install_lmcache_native_fallback()


# First Party
from lmcache.v1.distributed.api import MemoryLayoutDesc  # noqa: E402
from lmcache.v1.distributed.l2_adapters.raw_block_l2_adapter import (  # noqa: E402
    RawBlockL2Adapter,
    RawBlockL2AdapterConfig,
)

_EMPTY_LAYOUT = MemoryLayoutDesc(shapes=[], dtypes=[])


def _make_adapter(tmp_path: Path) -> RawBlockL2Adapter:
    native = pytest.importorskip("lmcache_rust_raw_block_io")
    if not hasattr(native, "RawBlockConnector"):
        pytest.skip("Rust RawBlock connector unavailable")
    path = make_raw_block_file(tmp_path)
    config = RawBlockL2AdapterConfig(
        device_path=str(path),
        capacity_bytes=RAW_BLOCK_CI_CAPACITY_BYTES,
        block_align=RAW_BLOCK_CI_BLOCK_ALIGN,
        header_bytes=RAW_BLOCK_CI_HEADER_BYTES,
        slot_bytes=RAW_BLOCK_CI_SLOT_BYTES,
        meta_total_bytes=RAW_BLOCK_CI_META_TOTAL_BYTES,
        use_odirect=False,
        enable_zero_copy=False,
        meta_enable_periodic=False,
        meta_idle_quiet_ms=0,
        io_engine="posix",
        iouring_queue_depth=8,
        num_store_workers=1,
        num_lookup_workers=1,
        num_load_workers=1,
    )
    return RawBlockL2Adapter(config)


def test_raw_block_l2_adapter_store_lookup_load_roundtrip(tmp_path):
    adapter = _make_adapter(tmp_path)
    try:
        key = make_object_key(1)
        missing_key = make_object_key(999)
        payload = b"raw-block-l2-adapter-payload"

        store_task_id = adapter.submit_store_task([key], [make_memory_obj(payload)])
        assert wait_for_event_fd(adapter.get_store_event_fd())
        store_result = adapter.pop_completed_store_tasks()[store_task_id]
        assert store_result.is_successful()
        assert store_result.bytes_transferred() == RAW_BLOCK_CI_SLOT_BYTES

        lookup_task_id = adapter.submit_lookup_and_lock_task(
            [key, missing_key], {0: _EMPTY_LAYOUT}
        )
        assert wait_for_event_fd(adapter.get_lookup_and_lock_event_fd())
        lookup_bitmap = adapter.query_lookup_and_lock_result(lookup_task_id)
        assert lookup_bitmap is not None
        assert lookup_bitmap.test(0) is True
        assert lookup_bitmap.test(1) is False

        loaded = make_empty_memory_obj(len(payload))
        missing = make_empty_memory_obj(len(payload))
        load_task_id = adapter.submit_load_task([key, missing_key], [loaded, missing])
        assert wait_for_event_fd(adapter.get_load_event_fd())
        load_bitmap = adapter.query_load_result(load_task_id)
        assert load_bitmap is not None
        assert load_bitmap.test(0) is True
        assert load_bitmap.test(1) is False
        assert memory_obj_bytes(loaded) == payload

        adapter.submit_unlock([key])
    finally:
        adapter.close()


def test_raw_block_l2_adapter_delete_makes_key_miss(tmp_path):
    adapter = _make_adapter(tmp_path)
    try:
        key = make_object_key(2)
        payload = b"delete-from-raw-block-l2"

        store_task_id = adapter.submit_store_task([key], [make_memory_obj(payload)])
        assert wait_for_event_fd(adapter.get_store_event_fd())
        store_result = adapter.pop_completed_store_tasks()[store_task_id]
        assert store_result.is_successful()
        assert store_result.bytes_transferred() == RAW_BLOCK_CI_SLOT_BYTES

        adapter.delete([key])

        lookup_task_id = adapter.submit_lookup_and_lock_task([key], {0: _EMPTY_LAYOUT})
        assert wait_for_event_fd(adapter.get_lookup_and_lock_event_fd())
        lookup_bitmap = adapter.query_lookup_and_lock_result(lookup_task_id)
        assert lookup_bitmap is not None
        assert lookup_bitmap.test(0) is False
    finally:
        adapter.close()


def _make_fdp_config(
    *,
    placement_ids: list[int] | None = None,
    data_placement_policy: str | None = None,
    slot_reuse_policy: str | None = None,
    meta_checkpoint_placement_id: int | None = None,
) -> RawBlockL2AdapterConfig:
    return RawBlockL2AdapterConfig(
        device_path="/dev/ng0n1",
        capacity_bytes=RAW_BLOCK_CI_CAPACITY_BYTES,
        block_align=RAW_BLOCK_CI_BLOCK_ALIGN,
        header_bytes=RAW_BLOCK_CI_HEADER_BYTES,
        slot_bytes=RAW_BLOCK_CI_SLOT_BYTES,
        meta_total_bytes=RAW_BLOCK_CI_META_TOTAL_BYTES,
        use_odirect=False,
        enable_zero_copy=False,
        meta_enable_periodic=False,
        meta_idle_quiet_ms=0,
        io_engine="io_uring",
        use_uring_cmd=True,
        iouring_queue_depth=8,
        fdp_enabled=True,
        fdp_placement_ids=placement_ids,
        fdp_data_placement_policy=data_placement_policy,
        fdp_slot_reuse_policy=slot_reuse_policy,
        meta_checkpoint_placement_id=meta_checkpoint_placement_id,
        num_store_workers=1,
        num_lookup_workers=1,
        num_load_workers=1,
    )


def test_raw_block_meta_checkpoint_placement_id_requires_uring_cmd() -> None:
    with pytest.raises(ValueError, match="meta_checkpoint_placement_id requires"):
        RawBlockL2AdapterConfig.from_dict(
            {
                "device_path": "/tmp/raw-block",
                "slot_bytes": RAW_BLOCK_CI_SLOT_BYTES,
                "io_engine": "posix",
                "meta_checkpoint_placement_id": 7,
            }
        )


def test_raw_block_meta_checkpoint_placement_id_rejects_zero() -> None:
    with pytest.raises(ValueError, match="placement identifier 0"):
        _make_fdp_config(meta_checkpoint_placement_id=0)


def test_raw_block_meta_checkpoint_placement_id_must_not_overlap_data_ids() -> None:
    with pytest.raises(ValueError, match="must not overlap"):
        _make_fdp_config(
            placement_ids=[1, 7],
            meta_checkpoint_placement_id=7,
        )


def test_raw_block_fdp_requires_uring_cmd_config():
    with pytest.raises(ValueError, match="fdp_enabled requires"):
        RawBlockL2AdapterConfig(
            device_path="/dev/ng0n1",
            slot_bytes=RAW_BLOCK_CI_SLOT_BYTES,
            io_engine="posix",
            use_uring_cmd=False,
            fdp_enabled=True,
        )


def test_raw_block_fdp_disabled_ignores_placement_ids() -> None:
    config = RawBlockL2AdapterConfig(
        device_path="/tmp/raw-block",
        slot_bytes=RAW_BLOCK_CI_SLOT_BYTES,
        fdp_enabled=False,
        fdp_placement_ids=[0, 1],
    )

    assert config.fdp_enabled is False
    assert config.fdp_placement_ids is None
    assert config.fdp_data_placement_policy == "none"
    assert config.fdp_slot_reuse_policy == "none"


def test_raw_block_fdp_data_placement_policy_requires_fdp_enabled() -> None:
    with pytest.raises(ValueError, match="requires fdp_enabled=true"):
        RawBlockL2AdapterConfig(
            device_path="/tmp/raw-block",
            slot_bytes=RAW_BLOCK_CI_SLOT_BYTES,
            fdp_enabled=False,
            fdp_data_placement_policy="cache_salt_prefix",
        )


def test_raw_block_fdp_data_placement_policy_rejects_unknown_value() -> None:
    with pytest.raises(ValueError, match="fdp_data_placement_policy"):
        _make_fdp_config(data_placement_policy="bucket_shuffle")


def test_raw_block_fdp_slot_reuse_policy_defaults_to_pid_affinity() -> None:
    config = _make_fdp_config()

    assert config.fdp_slot_reuse_policy == "pid_affinity"


def test_raw_block_fdp_slot_reuse_policy_can_be_disabled() -> None:
    config = _make_fdp_config(slot_reuse_policy="none")

    assert config.fdp_slot_reuse_policy == "none"


def test_raw_block_fdp_slot_reuse_policy_requires_fdp_enabled() -> None:
    with pytest.raises(ValueError, match="requires fdp_enabled=true"):
        RawBlockL2AdapterConfig(
            device_path="/tmp/raw-block",
            slot_bytes=RAW_BLOCK_CI_SLOT_BYTES,
            fdp_enabled=False,
            fdp_slot_reuse_policy="pid_affinity",
        )


def test_raw_block_fdp_slot_reuse_policy_rejects_unknown_value() -> None:
    with pytest.raises(ValueError, match="fdp_slot_reuse_policy"):
        _make_fdp_config(slot_reuse_policy="pid_strict")


def test_raw_block_fdp_slot_reuse_policy_from_dict() -> None:
    config = RawBlockL2AdapterConfig.from_dict(
        {
            "device_path": "/dev/ng0n1",
            "slot_bytes": RAW_BLOCK_CI_SLOT_BYTES,
            "io_engine": "io_uring",
            "use_uring_cmd": True,
            "fdp_enabled": True,
            "fdp_slot_reuse_policy": "none",
        }
    )

    assert config.fdp_slot_reuse_policy == "none"


def test_raw_block_fdp_from_dict_validates_enabled_id_elements() -> None:
    with pytest.raises(ValueError, match="fdp_placement_ids must contain"):
        RawBlockL2AdapterConfig.from_dict(
            {
                "device_path": "/dev/ng0n1",
                "slot_bytes": RAW_BLOCK_CI_SLOT_BYTES,
                "io_engine": "io_uring",
                "use_uring_cmd": True,
                "fdp_enabled": True,
                "fdp_placement_ids": [1, "x"],
            }
        )
