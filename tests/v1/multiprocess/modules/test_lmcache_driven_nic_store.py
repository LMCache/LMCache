# SPDX-License-Identifier: Apache-2.0
"""STORE into a DRAM L1 that uses local NIC DMA: the handler waits for the
gather kernels and the write, and only then queues the completion."""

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
from lmcache.v1.mp_observability.event import EventType
from lmcache.v1.multiprocess.affinity_pool import AffinityThreadPool
from lmcache.v1.multiprocess.modules import lmcache_driven_transfer as transfer
from lmcache.v1.multiprocess.object_group_transfer import nic_dma
from lmcache.v1.multiprocess.object_group_transfer.engines import (
    build_dma_contexts,
    reset_l1_engine_choices,
    run_step,
    select_engine,
    use_nic_dma_for_dram_l1,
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

_CHUNK_SIZE = 256
_KEYS = ["k0", "k1"]


@pytest.fixture
def server(monkeypatch: pytest.MonkeyPatch) -> Iterator[SimpleNamespace]:
    """A transfer module whose DRAM L1 uses local NIC DMA, storing two
    chunks.

    store() submits the request on the instance's affinity worker and
    returns the future of its reply. log holds the gathers, the stream
    waits, the write and the completion calls in order.
    """
    log: list[Any] = []
    ended: list[dict] = []
    channel = FakeLocalChannel(log)
    objs = [channel.local_obj(chunk) for chunk in (6, 2)]
    monkeypatch.setattr(nic_dma, "get_transfer_channel_context", lambda: channel)
    monkeypatch.setattr(
        nic_dma, "synchronize_stream", lambda d, s: log.append("synchronized")
    )
    monkeypatch.setattr(nic_dma, "NIC_STAGING_BYTES", 4 * CHUNK_BYTES)
    monkeypatch.setattr(transfer, "DeviceHostFuncDispatcher", NoopDispatcher)
    monkeypatch.setattr(transfer, "downsample_and_stage_block_ids", lambda c, b: b)
    monkeypatch.setattr(transfer, "get_layout_desc", lambda *args, **kwargs: None)
    monkeypatch.setattr(transfer.torch_dev, "device", lambda d: nullcontext())
    monkeypatch.setattr(transfer.torch_dev, "stream", lambda s: nullcontext())
    monkeypatch.setattr(
        transfer, "submit_callback_to_stream", lambda s, kind, p: log.append(kind)
    )

    class _Storage(FakeStorageManager):
        def reserve_write(self, keys, layout):
            return dict(zip(keys, objs, strict=True)), dict.fromkeys(keys, LOCAL_L1)

    def publish_on_stream(stream: Any, event: Any) -> None:
        log.append(event.event_type)
        ended.append(event.metadata)

    ctx = SimpleNamespace(
        chunk_size=1,
        default_chunk_size=1,
        null_block_id=-1,
        storage_manager=_Storage(),
        event_bus=SimpleNamespace(
            publish=lambda event: None, publish_on_stream=publish_on_stream
        ),
        resolve_obj_keys=lambda *_args: [list(_KEYS)],
    )
    module: Any = transfer.LMCacheDrivenTransferModule(cast(Any, ctx))
    backend = FakeEventBackend()
    record = backend.record_event

    def record_event(event: object, stream: object) -> None:
        log.append("record")
        record(event, stream)

    monkeypatch.setattr(backend, "record_event", record_event)

    cache_context: Any = FakeCacheContext(max_batch_size=2)
    cache_context.hold_imported_event = lambda event: 0
    cache_context.kv_layer_groups_manager.object_groups = [
        ObjectGroupInfo(kernel_group_indices=[0])
    ]
    cache_context.calculate_num_blocks = lambda chunk_size, group_idx: 1

    def transfer_object_group(block_ids_gpu, memory_objs, **kwargs: Any) -> None:
        # What the staged loop does with a store's chunks: one step each.
        for fill, obj in enumerate(memory_objs, start=1):
            engine = select_engine(cache_context, obj)
            run_step(engine, cache_context, gather_step([obj], [fill], log))

    cache_context.transfer_object_group = transfer_object_group
    use_nic_dma_for_dram_l1(LOCAL_L1_MEMORY)
    build_dma_contexts(cache_context, LOCAL_L1_TAGS)
    entry = transfer.ContextEntry(
        cache_context,
        "model",
        1,
        TokenHasher(_CHUNK_SIZE),
        event_backend=cast(Any, backend),
    )
    monkeypatch.setattr(module, "get_and_touch_context_entry", lambda iid: entry)
    key = SimpleNamespace(
        request_id="r",
        worker_id=1,
        end=2,
        has_unfull_chunk=lambda size: False,
        request_configs=None,
    )
    pool = AffinityThreadPool(1, thread_name_prefix="instance")
    yield SimpleNamespace(
        store=lambda: pool.submit(
            module.store, key, 1, [[0, 1]], b"producer", affinity_key=1
        ),
        log=log,
        ended=ended,
        channel=channel,
        objs=objs,
    )
    for task_id in channel.unfinished_tasks():
        channel.finish(task_id, False)
    entry.close()
    pool.shutdown()
    reset_l1_engine_choices()


def _names(log: list[Any]) -> list[Any]:
    """The log with each tuple entry cut to its name."""
    return [entry[0] if isinstance(entry, tuple) else entry for entry in log]


def test_a_store_is_committed_after_its_writes_finished(server) -> None:
    """Each chunk is gathered, waited for and written before the next; the
    completion event, finish_write and the reply follow the last write."""
    reply = server.store()
    for task, obj in enumerate(server.objs):
        server.channel.wait_for_tasks(task + 1)
        time.sleep(0.05)
        assert not reply.done()
        assert "finish_write" not in server.log and "record" not in server.log
        server.channel.finish(task, True)
    assert reply.result(timeout=5) == (b"completion-handle", True)
    step = ["gathered", "synchronized", "write", "landed"]
    assert _names(server.log)[-11:] == [
        *step,
        *step,
        "record",
        "finish_write",
        EventType.MP_STORE_END,
    ]
    assert "abort_write" not in server.log
    assert [server.channel.l1_bytes(obj)[0] for obj in server.objs] == [1, 2]
    assert server.ended[-1]["stored_count"] == 2


def test_a_store_whose_write_failed_is_aborted(server) -> None:
    """Nothing is committed: the reservations are aborted on the stream and
    the reply reports the failure."""
    reply = server.store()
    (task,) = server.channel.wait_for_tasks(1)
    server.channel.finish(task, False)
    assert reply.result(timeout=5) == (b"completion-handle", False)
    assert _names(server.log)[-3:] == ["record", "abort_write", EventType.MP_STORE_END]
    assert "finish_write" not in server.log
    assert len(server.channel.tasks) == 1
    assert server.ended[-1]["stored_count"] == 0
