# SPDX-License-Identifier: Apache-2.0
"""STORE into a DRAM L1 that uses NIC DMA: the handler waits for the gather
kernels and the write, and only then queues the completion."""

# Standard
from contextlib import nullcontext
from types import SimpleNamespace
from typing import Any, Iterator, cast
import time

# Third Party
import pytest

# First Party
from lmcache.v1.common.kv_layer_groups import ObjectGroupInfo
from lmcache.v1.common.token_hasher import TokenHasher
from lmcache.v1.distributed.transfer_channel import local_region
from lmcache.v1.multiprocess.affinity_pool import AffinityThreadPool
from lmcache.v1.multiprocess.modules import lmcache_driven_transfer as transfer
from lmcache.v1.multiprocess.object_group_transfer import nic_dma
from lmcache.v1.multiprocess.object_group_transfer.engines import (
    build_dma_contexts,
    choose_l1_engine,
    reset_l1_engine_choices,
    run_step,
    select_engine,
)
from tests.v1.multiprocess.modules.event_ipc_test_utils import (
    FakeEventBackend,
    FakeStorageManager,
    NoopDispatcher,
)
from tests.v1.multiprocess.object_group_transfer.nic_dma_test_utils import (
    CHUNK_BYTES,
    LOCAL_L1,
    LOCAL_L1_MEMORY,
    LOCAL_L1_TAGS,
    FakeCacheContext,
    FakeLocalChannel,
    gather_step,
)


@pytest.fixture(autouse=True)
def _reset_engine_choice() -> Iterator[None]:
    """The choice is process-wide: forget it however the test ends."""
    yield
    reset_l1_engine_choices()


@pytest.mark.parametrize(
    "written, completion", [(True, "finish_write"), (False, "abort_write")]
)
def test_a_store_is_completed_only_after_its_write_stopped(
    monkeypatch: pytest.MonkeyPatch, written: bool, completion: str
) -> None:
    """finish_write follows a write that landed, abort_write one that failed;
    neither is queued, and the reply is not sent, while the write runs."""
    log: list[Any] = []
    channel = FakeLocalChannel(log)
    obj = channel.local_obj(chunk=6)
    for patched in (nic_dma, local_region):
        monkeypatch.setattr(patched, "get_transfer_channel_context", lambda: channel)
    monkeypatch.setattr(nic_dma, "synchronize_stream", lambda device, stream: None)
    monkeypatch.setattr(nic_dma, "NIC_STAGING_BYTES", 4 * CHUNK_BYTES)
    monkeypatch.setattr(transfer, "DeviceHostFuncDispatcher", NoopDispatcher)
    monkeypatch.setattr(transfer, "downsample_and_stage_block_ids", lambda c, b: b)
    monkeypatch.setattr(transfer, "get_layout_desc", lambda *args, **kwargs: None)
    monkeypatch.setattr(transfer.torch_dev, "device", lambda d: nullcontext())
    monkeypatch.setattr(transfer.torch_dev, "stream", lambda s: nullcontext())

    def to_stream(stream: object, kind: str, payload: object) -> None:
        if kind in ("finish_write", "abort_write"):
            log.append(kind)

    monkeypatch.setattr(transfer, "submit_callback_to_stream", to_stream)

    class _Storage(FakeStorageManager):
        def reserve_write(self, keys, layout):
            return {"k": obj}, {"k": LOCAL_L1}

    ctx = SimpleNamespace(
        chunk_size=1,
        default_chunk_size=1,
        null_block_id=-1,
        storage_manager=_Storage(),
        event_bus=SimpleNamespace(
            publish=lambda event: None, publish_on_stream=lambda stream, event: None
        ),
        resolve_obj_keys=lambda *_args: [["k"]],
    )
    module: Any = transfer.LMCacheDrivenTransferModule(cast(Any, ctx))
    cache_context: Any = FakeCacheContext(max_batch_size=2)
    cache_context.hold_imported_event = lambda event: 0
    cache_context.kv_layer_groups_manager.object_groups = [
        ObjectGroupInfo(kernel_group_indices=[0])
    ]
    cache_context.calculate_num_blocks = lambda chunk_size, group_idx: 1

    def transfer_object_group(block_ids_gpu, memory_objs, **kwargs: Any) -> None:
        # What the staged loop does with a store's chunk: one step.
        engine = select_engine(cache_context, memory_objs[0])
        run_step(engine, cache_context, gather_step(memory_objs[0], 1, log))

    cache_context.transfer_object_group = transfer_object_group
    choose_l1_engine("nic_dma", LOCAL_L1, LOCAL_L1_MEMORY[LOCAL_L1])
    build_dma_contexts(cache_context, LOCAL_L1_TAGS)
    entry = transfer.ContextEntry(
        cache_context,
        "model",
        1,
        TokenHasher(256),
        event_backend=cast(Any, FakeEventBackend()),
    )
    monkeypatch.setattr(module, "get_and_touch_context_entry", lambda iid: entry)
    key = SimpleNamespace(
        request_id="r",
        worker_id=1,
        end=1,
        has_unfull_chunk=lambda size: False,
        request_configs=None,
    )
    pool = AffinityThreadPool(1, thread_name_prefix="instance")
    try:
        reply = pool.submit(module.store, key, 1, [[0]], b"producer", affinity_key=1)
        (task,) = channel.wait_for_tasks(1)
        time.sleep(0.05)
        assert not reply.done() and log == ["gathered", "write"]
        channel.finish(task, written)
        assert reply.result(timeout=5) == (b"completion-handle", written)
        assert log == ["gathered", "write", "landed", completion]
    finally:
        channel.finish(0, False)
        entry.close()
        pool.shutdown()
