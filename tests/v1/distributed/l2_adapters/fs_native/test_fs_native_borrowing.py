# SPDX-License-Identifier: Apache-2.0
"""fs_native load_mode borrow: binding, leases and read_many."""

# Standard
from pathlib import Path
from typing import Callable
import time

# Third Party
import pytest
import torch

# First Party
from lmcache.v1.distributed.api import (
    MemoryLayoutDesc,
    MemoryResidency,
    MemorySegment,
    MemoryTags,
    ObjectKey,
)
from lmcache.v1.distributed.l2_adapters import create_l2_adapter
from lmcache.v1.distributed.l2_adapters.fs_native_l2_adapter import (
    FSNativeL2AdapterConfig,
)
from lmcache.v1.distributed.memory_manager.shadow_l1_memory_manager import (
    ShadowL1MemoryManager,
)
from lmcache.v1.memory_management import (
    MemoryFormat,
    MemoryObjMetadata,
    TensorMemoryObj,
)
from lmcache.v1.multiprocess.object_group_transfer.nvme_dma import (
    register_host_staging,
    unregister_host_staging,
)

try:
    # First Party
    from lmcache.lmcache_fs import LMCacheFSClient
except ImportError:
    LMCacheFSClient = None  # type: ignore[assignment,misc]

pytestmark = pytest.mark.skipif(
    LMCacheFSClient is None, reason="native FS extension is not built"
)

NUM_BYTES = 64 * 1024
LAYOUT = MemoryLayoutDesc(shapes=[torch.Size([NUM_BYTES])], dtypes=[torch.uint8])


def _key(i: int) -> ObjectKey:
    return ObjectKey(chunk_hash=ObjectKey.IntHash2Bytes(i), model_name="m", kv_rank=0)


def _poll(query: Callable[[], object]) -> object:
    """Poll until a result; event fds stay readable across tasks."""
    deadline = time.monotonic() + 5.0
    while not (result := query()):
        assert time.monotonic() < deadline
        time.sleep(0.001)
    return result


@pytest.fixture
def views(tmp_path: Path):
    """Shadow views of keys 1 and 2, files of 7s and 9s, bound by a borrow
    adapter."""
    copy = create_l2_adapter(FSNativeL2AdapterConfig(str(tmp_path), num_workers=1))
    meta = dict(shape=torch.Size([NUM_BYTES]), dtype=torch.uint8, address=0)
    sources = [
        TensorMemoryObj(
            torch.full((NUM_BYTES,), fill, dtype=torch.uint8),
            MemoryObjMetadata(
                **meta, phy_size=NUM_BYTES, fmt=MemoryFormat.KV_2LTD, ref_count=1
            ),
            parent_allocator=None,
        )
        for fill in (7, 9)
    ]
    keys = [_key(1), _key(2)]
    copy.submit_store_task(keys, sources)
    _poll(copy.pop_completed_store_tasks)
    borrow = create_l2_adapter(
        FSNativeL2AdapterConfig(str(tmp_path), num_workers=1, load_mode="borrow")
    )
    lookup = borrow.submit_lookup_and_lock_task(keys, {0: LAYOUT})
    _poll(lambda: borrow.query_lookup_and_lock_result(lookup))
    _, objs = ShadowL1MemoryManager().allocate(LAYOUT, 2)
    load = borrow.submit_load_task(keys, objs)
    _poll(lambda: borrow.query_load_result(load))
    yield objs
    borrow.close()
    copy.close()


def test_borrow_mode_wants_the_storage_shadow() -> None:
    config = FSNativeL2AdapterConfig.from_dict(
        {"base_path": "/x", "load_mode": "borrow"}
    )
    assert config.get_wanted_l1_memory_tags() == (
        MemoryTags(MemorySegment.STORAGE, MemoryResidency.SHADOW),
    )
    with pytest.raises(ValueError, match="load_mode"):
        FSNativeL2AdapterConfig.from_dict({"base_path": "/x", "load_mode": "x"})


def test_read_many_reads_the_bound_files(views) -> None:
    staging = torch.zeros(2 * NUM_BYTES, dtype=torch.uint8)
    region = register_host_staging(staging)
    read = views[0].read_many(region, [(views[0], 0), (views[1], NUM_BYTES)])
    _poll(read.is_finished)
    unregister_host_staging(region)
    assert read.succeeded()
    assert torch.all(staging[:NUM_BYTES] == 7) and torch.all(staging[NUM_BYTES:] == 9)


def test_a_released_view_ends_its_lease(views) -> None:
    views[0].release()
    read = views[0].read_many(0, [(views[0], 0)])
    assert not views[0].is_valid() and read.is_finished() and not read.succeeded()
