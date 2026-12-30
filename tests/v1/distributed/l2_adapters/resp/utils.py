# SPDX-License-Identifier: Apache-2.0
"""Shared helpers for native RESP adapter tests."""

# Standard
import select

# Third Party
import torch

# First Party
from lmcache.v1.distributed.api import ObjectKey
from lmcache.v1.distributed.l2_adapters.base import L2AdapterInterface
from lmcache.v1.memory_management import (
    MemoryFormat,
    MemoryObjMetadata,
    TensorMemoryObj,
)
from lmcache.v1.platform import consume_fd


def create_object_key(chunk_id: int, model_name: str = "test_model") -> ObjectKey:
    """Build a test key from its integer chunk ID and model name."""
    return ObjectKey(
        chunk_hash=ObjectKey.IntHash2Bytes(chunk_id),
        model_name=model_name,
        kv_rank=0,
    )


def create_memory_obj(size: int = 256, fill_value: float = 1.0) -> TensorMemoryObj:
    """Allocate a CPU buffer with the given number of float32 values."""
    raw_data = torch.empty(size, dtype=torch.float32)
    raw_data.fill_(fill_value)
    metadata = MemoryObjMetadata(
        shape=torch.Size([size]),
        dtype=torch.float32,
        address=0,
        phy_size=size * 4,
        fmt=MemoryFormat.KV_2LTD,
        ref_count=1,
    )
    return TensorMemoryObj(raw_data, metadata, parent_allocator=None)


def wait_for_event_fd(event_fd: int, timeout: float = 10.0) -> bool:
    """Wait up to timeout seconds and consume the completion notification."""
    poll = select.poll()
    poll.register(event_fd, select.POLLIN)
    events = poll.poll(timeout * 1000)
    if events:
        try:
            consume_fd(event_fd)
        except BlockingIOError:
            pass
        return True
    return False


def assert_store_fails(adapter: L2AdapterInterface) -> None:
    """Check that a rejected SET fails its task and charges no bytes."""
    obj = create_memory_obj(size=16, fill_value=-1.0)
    task_id = adapter.submit_store_task([create_object_key(1)], [obj])
    assert wait_for_event_fd(adapter.get_store_event_fd())
    assert not adapter.pop_completed_store_tasks()[task_id].is_successful()
    assert adapter.get_usage().total_bytes_used == 0


def assert_store_and_load(adapter: L2AdapterInterface) -> None:
    """Check byte accounting and exact readback for a second key on this adapter."""
    key = create_object_key(2)
    obj = create_memory_obj()
    task_id = adapter.submit_store_task([key], [obj])
    assert wait_for_event_fd(adapter.get_store_event_fd())
    result = adapter.pop_completed_store_tasks()[task_id]
    assert result.is_successful()
    assert result.bytes_transferred() == obj.get_size()
    assert adapter.get_usage().total_bytes_used == obj.get_size()

    dest = create_memory_obj(fill_value=0.0)
    task_id = adapter.submit_load_task([key], [dest])
    assert wait_for_event_fd(adapter.get_load_event_fd())
    loaded = adapter.query_load_result(task_id)
    assert loaded is not None and loaded.test(0)
    assert dest.byte_array.tobytes() == obj.byte_array.tobytes()
