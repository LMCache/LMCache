# SPDX-License-Identifier: Apache-2.0
"""RETRIEVE of objects a peer owns: the handler returns, the bytes are read
from the peer, and the request is answered once their kernels are queued."""

# Standard
from contextlib import nullcontext
from types import SimpleNamespace
from typing import Any, Iterator, cast

# Third Party
import pytest

# First Party
from lmcache.v1.mp_observability.event import EventType
from lmcache.v1.multiprocess.affinity_pool import AffinityThreadPool
from lmcache.v1.multiprocess.modules import lmcache_driven_transfer as transfer
from lmcache.v1.multiprocess.object_group_transfer import nic_dma
from lmcache.v1.multiprocess.object_group_transfer.engines import (
    build_dma_contexts,
    run_step,
    select_engine,
)
from tests.v1.multiprocess.nic_dma_test_utils import (
    CHUNK_BYTES,
    SHADOW_L1,
    FakeCacheContext,
    FakeKernelEvent,
    FakeTransport,
    chunk_step,
    kernels,
    payload_of,
    shadow_tags,
    wait_until,
)
from tests.v1.multiprocess.test_event_ipc_handle_path import (
    _FakeEventBackend,
    _FakeStorageManager,
    _NoopDispatcher,
)

_CHUNK_SIZE = 256
_COMPLETION = ["record", "finish_read_by_owner", EventType.MP_RETRIEVE_END]


@pytest.fixture
def server(monkeypatch: pytest.MonkeyPatch) -> Iterator[SimpleNamespace]:
    """A transfer module whose two keys are borrowed from a fake peer.

    retrieve() submits the request on the instance's affinity worker and
    returns the future of its reply. log holds the reads, the kernels and
    the completion calls in order.
    """
    log: list[Any] = []
    ended: list[dict] = []
    transport = FakeTransport(log)
    objs = [transport.borrowed(), transport.borrowed()]
    monkeypatch.setattr(nic_dma, "get_transfer_channel_context", lambda: transport)
    events: list[FakeKernelEvent] = []

    def record_completion_event(device: object, stream: object) -> FakeKernelEvent:
        events.append(FakeKernelEvent())
        return events[-1]

    monkeypatch.setattr(nic_dma, "record_completion_event", record_completion_event)
    monkeypatch.setattr(nic_dma, "NIC_STAGING_BYTES", 4 * CHUNK_BYTES)
    monkeypatch.setattr(transfer, "DeviceHostFuncDispatcher", _NoopDispatcher)
    monkeypatch.setattr(transfer, "downsample_and_stage_block_ids", lambda c, b: b)
    monkeypatch.setattr(transfer.torch_dev, "device", lambda d: nullcontext())
    monkeypatch.setattr(transfer.torch_dev, "stream", lambda s: nullcontext())
    monkeypatch.setattr(
        transfer, "submit_callback_to_stream", lambda s, kind, p: log.append(kind)
    )

    class _Storage(_FakeStorageManager):
        def unsafe_read(self, keys, l1_owners=None):
            return list(keys), list(objs)

    def publish_on_stream(stream: Any, event: Any) -> None:
        log.append(event.event_type)
        ended.append(event.metadata)

    ctx = SimpleNamespace(
        chunk_size=1,
        default_chunk_size=1,
        storage_manager=_Storage(),
        get_read_owners=lambda request_id: None,
        event_bus=SimpleNamespace(
            publish=lambda event: None, publish_on_stream=publish_on_stream
        ),
        resolve_obj_keys=lambda key, group_ids: [["k0", "k1"]],
    )
    module: Any = transfer.LMCacheDrivenTransferModule(cast(Any, ctx))
    backend = _FakeEventBackend()
    record = backend.record_event

    def record_event(event: object, stream: object) -> None:
        log.append("record")
        record(event, stream)

    monkeypatch.setattr(backend, "record_event", record_event)

    cache_context: Any = FakeCacheContext(max_batch_size=2)
    cache_context.hold_imported_event = lambda event: 0
    cache_context.kv_layer_groups_manager.get_attn_desc = lambda: SimpleNamespace(
        num_chunks_in_sw=[-1], group_kinds=()
    )
    cache_context.calculate_num_blocks = lambda chunk_size, group_idx: 1

    def transfer_object_group(block_ids_gpu, memory_objs, **kwargs: Any) -> None:
        # What the staged loop does with a batch of same-engine chunks.
        engine = select_engine(cache_context, memory_objs[0])
        run_step(engine, cache_context, chunk_step(memory_objs, log))

    cache_context.transfer_object_group = transfer_object_group
    build_dma_contexts(cache_context, shadow_tags, [shadow_tags(SHADOW_L1)])
    entry = transfer.ContextEntry(
        cache_context, "model", 1, _CHUNK_SIZE, event_backend=cast(Any, backend)
    )
    monkeypatch.setattr(module, "get_and_touch_context_entry", lambda iid: entry)
    key = SimpleNamespace(
        request_id="r", cache_salt="", end=2, has_unfull_chunk=lambda size: False
    )
    pool = AffinityThreadPool(1, thread_name_prefix="instance")
    yield SimpleNamespace(
        retrieve=lambda: pool.submit(
            module.retrieve, key, 1, [[0, 1]], b"producer", affinity_key=1
        ),
        log=log,
        ended=ended,
        transport=transport,
        objs=objs,
    )
    for read in transport.reads:
        if not read.is_finished():
            read.finish(False)
    for event in events:
        event.complete = True
    entry.close()
    pool.shutdown()


def test_a_retrieve_of_borrowed_objects_is_answered_after_they_were_scattered(
    server,
) -> None:
    """The handler returns with the read in flight and nothing completed;
    once the bytes landed, the kernels run on the instance's worker, then
    the completion event, the read-lock release and the reply."""
    reply = server.retrieve()
    (read,) = server.transport.wait_for_reads(1)
    assert [obj for obj, _ in read.targets] == server.objs
    assert not reply.done()
    assert not any(entry in _COMPLETION for entry in server.log)

    read.finish(True)
    assert reply.result(timeout=5) == (b"completion-handle", True)
    assert server.log[-5:] == [
        ("landed", True),
        ("kernels", "instance-0", [payload_of(o) for o in server.objs], [[0, 1]]),
        *_COMPLETION,
    ]
    assert server.ended[-1]["num_tokens"] == 2 * _CHUNK_SIZE


def test_a_retrieve_whose_peer_read_fails_is_answered_false(server) -> None:
    """Nothing is scattered, the read locks are released once and no tokens
    are reported: the caller recomputes the blocks."""
    reply = server.retrieve()
    (read,) = server.transport.wait_for_reads(1)
    read.finish(False)
    assert reply.result(timeout=5) == (b"completion-handle", False)
    assert kernels(server.log) == []
    assert server.log.count("finish_read_by_owner") == 1
    assert server.ended[-1]["num_tokens"] == 0


def test_the_next_retrieve_of_an_instance_waits_for_the_pending_one(server) -> None:
    """Requests of one instance never overlap, so the second read starts
    only after the first retrieve was answered."""
    first, second = server.retrieve(), server.retrieve()
    (read,) = server.transport.wait_for_reads(1)
    read.finish(True)
    assert first.result(timeout=5) == (b"completion-handle", True)
    wait_until(lambda: len(server.transport.reads) == 2)
    assert not second.done()
    server.transport.reads[1].finish(True)
    assert second.result(timeout=5) == (b"completion-handle", True)
