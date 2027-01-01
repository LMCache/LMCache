# SPDX-License-Identifier: Apache-2.0
"""RETRIEVE completes exactly once (event, read-lock release, end event,
reply), when its DMA contexts report: before it returns for on-stream
work, later otherwise."""

# Standard
from contextlib import nullcontext
from types import SimpleNamespace
from typing import Any, Callable, cast
from unittest.mock import MagicMock
import threading
import weakref

# Third Party
import pytest
import torch

# First Party
from lmcache.lmcache_native import TransferDirection
from lmcache.v1.common.token_hasher import TokenHasher
from lmcache.v1.mp_observability.event import EventType
from lmcache.v1.multiprocess.modules import lmcache_driven_transfer as transfer
from lmcache.v1.multiprocess.object_group_transfer.api import (
    BulkyTransfer,
    StepTransfer,
)
from lmcache.v1.multiprocess.object_group_transfer.dma_context import (
    DMAContext,
    DMAFlushResult,
    UnconfirmedDMAError,
)
from lmcache.v1.multiprocess.object_group_transfer.engines import (
    TransferEngine,
    run_step,
)
from tests.v1.multiprocess.dma_test_utils import attach_dma_contexts
from tests.v1.multiprocess.modules.event_ipc_test_utils import (
    FakeEventBackend,
    FakeStorageManager,
    NoopDispatcher,
)

_CHUNK_SIZE = 256
_COMPLETION = ["record", "finish_read", EventType.MP_RETRIEVE_END]


class _Storage(FakeStorageManager):
    def unsafe_read(self, keys, l1_owners=None):
        return list(keys), [SimpleNamespace(get_size=lambda: 64) for _ in keys]

    def reserve_write(self, keys, layout):
        objects = {key: SimpleNamespace(get_size=lambda: 64) for key in keys}
        return objects, dict.fromkeys(keys, 7)


@pytest.fixture
def harness(monkeypatch: pytest.MonkeyPatch):
    """A transfer module whose transfer runs handed_off as steps of
    objects a peer owns. state.flush, if set, is the flush of their context;
    order logs completion calls, ended the end events' metadata."""
    order: list[Any] = []
    ended: list[dict] = []
    handed_off: list[StepTransfer] = []
    state = SimpleNamespace(
        flush=None,
        record_error=None,
        release=order.append,
        in_transfer=None,
        resolving=None,
        may_overlap=False,
    )
    monkeypatch.setattr(transfer, "DeviceHostFuncDispatcher", NoopDispatcher)
    monkeypatch.setattr(transfer, "downsample_and_stage_block_ids", lambda c, b: b)
    monkeypatch.setattr(transfer, "get_layout_desc", lambda *args, **kwargs: None)
    monkeypatch.setattr(
        transfer, "all_null_chunk_masks", lambda *args: [[False, False]]
    )
    monkeypatch.setattr(transfer.torch_dev, "device", lambda d: nullcontext())

    def stream(stream: Any) -> nullcontext[None]:
        order.append("stream")
        return nullcontext()

    monkeypatch.setattr(transfer.torch_dev, "stream", stream)
    monkeypatch.setattr(
        transfer, "submit_callback_to_stream", lambda s, kind, p: state.release(kind)
    )
    cache_context_close = lambda: order.append("close")  # noqa: E731
    close_dma_contexts = lambda: order.append("close_dma")  # noqa: E731

    def publish_on_stream(stream: Any, event: Any) -> None:
        order.append(event.event_type)
        ended.append(event.metadata)

    def resolve_obj_keys(
        key: Any, group_ids: Any, token_hasher: Any, engine_id: str | None = None
    ) -> list[list[str]]:
        if state.resolving is not None:
            state.resolving()
        return [["k0", "k1"]]

    ctx = SimpleNamespace(
        chunk_size=1,
        default_chunk_size=1,
        storage_manager=_Storage(),
        get_read_owners=lambda request_id: None,
        event_bus=SimpleNamespace(
            publish=lambda event: None,
            publish_on_stream=publish_on_stream,
            has_subscribers=lambda event_type: False,
        ),
        null_block_id=-1,
        resolve_obj_keys=resolve_obj_keys,
    )
    module: Any = transfer.LMCacheDrivenTransferModule(cast(Any, ctx))
    backend = FakeEventBackend()
    record = backend.record_event

    def record_event(event: object, stream: object) -> None:
        if state.record_error is not None:
            raise state.record_error
        order.append("record")
        record(event, stream)

    def transfer_object_group(*args: Any, **kwargs: Any) -> None:
        if state.in_transfer is not None:
            state.in_transfer()
        for step in handed_off:
            run_step(TransferEngine.NIC_DMA, cache_context, step)

    monkeypatch.setattr(backend, "record_event", record_event)
    cache_context = MagicMock(
        device=torch.device("cpu"),
        stream="stream",
        cupy_stream="cupy",
        hold_imported_event=lambda event: 0,
        max_batch_size=4,
        kv_layer_groups_manager=SimpleNamespace(
            num_object_groups=1,
            num_kernel_groups=1,
            object_groups=[SimpleNamespace(kernel_group_indices=[0])],
            get_attn_desc=lambda: SimpleNamespace(
                num_chunks_in_sw=[-1], group_kinds=()
            ),
        ),
        calculate_num_blocks=lambda chunk_size, group_idx: 1,
        transfer_object_group=transfer_object_group,
        close=lambda: cache_context_close(),
        close_dma_contexts=lambda: close_dma_contexts(),
    )
    attach_dma_contexts(cache_context)
    attached = cache_context.dma_context

    class _Context(DMAContext):
        """Keeps its steps; its flush is the test's."""

        def maybe_execute_bulky_transfer(self, transfer: BulkyTransfer) -> bool:
            return False

        def close(self) -> None:
            pass

        def run_step(self, step: StepTransfer) -> None:
            pass

        def flush(self, on_done: Callable[[DMAFlushResult], None]) -> None:
            state.flush(on_done)

        def settle(self) -> None:
            order.append("settle")

        def requests_may_overlap(self) -> bool:
            return state.may_overlap

    off_stream = _Context(MagicMock(), cache_context)
    cache_context.dma_context = lambda kind: (
        off_stream
        if kind is TransferEngine.NIC_DMA and state.flush is not None
        else attached(kind)
    )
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
        cache_salt="",
        end=2,
        worker_id=1,
        has_unfull_chunk=lambda size: False,
    )
    yield SimpleNamespace(
        retrieve=lambda: module.retrieve(key, 1, [[0, 1]], b"producer"),
        order=order,
        ended=ended,
        handed_off=handed_off,
        state=state,
        entry=entry,
        key=key,
        ctx=ctx,
        cache_context=cache_context,
        module=module,
        backend=backend,
    )


def _step() -> StepTransfer:
    return StepTransfer(
        [], [], lambda staging: [], lambda staging, ids: None, TransferDirection.H2D
    )


def _raise(on_done: Callable[[DMAFlushResult], None]) -> None:
    raise RuntimeError("flush failed")


@pytest.mark.parametrize(
    "flush",
    [
        lambda on_done: on_done(DMAFlushResult.FAILED),
        _raise,
        # The placeholder context: its run_step raises.
        None,
    ],
)
def test_a_retrieve_that_fails_at_the_flush_completes_once(harness, flush) -> None:
    """A context reports failure, its flush raises, or the step has no
    engine: the reply is False, the read locks are released once and no
    tokens are reported."""
    harness.state.flush = flush
    harness.handed_off.append(_step())
    response = harness.retrieve()
    assert response.result() == (b"completion-handle", False)
    assert harness.order[-3:] == _COMPLETION
    assert harness.order.count("finish_read") == 1
    assert harness.ended[-1]["num_tokens"] == 0


@pytest.mark.parametrize("succeeded", [True, False])
def test_a_retrieve_is_answered_when_its_last_context_reports(
    harness, succeeded
) -> None:
    """The event, the lock release and the reply wait for a context that
    reports after its flush returned; a second report changes nothing."""
    late: list[Callable[[DMAFlushResult], None]] = []
    harness.state.flush = late.append
    harness.handed_off.append(_step())
    response = harness.retrieve()
    assert not response.query()
    assert not set(_COMPLETION) & set(harness.order)
    late[0](DMAFlushResult.OK if succeeded else DMAFlushResult.FAILED)
    assert response.result() == (b"completion-handle", succeeded)
    assert harness.order[-3:] == _COMPLETION
    completed = list(harness.order)
    late[0](DMAFlushResult.FAILED if succeeded else DMAFlushResult.OK)
    assert harness.order == completed
    assert response.result() == (b"completion-handle", succeeded)


def test_an_error_while_completing_a_retrieve_becomes_the_reply(harness) -> None:
    """The caller gets the error instead of waiting for ever; the read locks
    are still released once and no tokens are reported."""
    harness.state.record_error = RuntimeError("record failed")
    response = harness.retrieve()
    with pytest.raises(RuntimeError, match="record failed"):
        response.result()
    assert harness.order.count("finish_read") == 1
    assert harness.ended[-1]["num_tokens"] == 0


def test_closing_an_entry_fails_its_pending_retrieve_first(harness) -> None:
    """Unregister, reap and shutdown close the entry: a retrieve whose
    context has not reported is answered False and its read locks released
    before the cache context closes; the late report, from another thread,
    changes nothing."""
    late: list[Callable[[DMAFlushResult], None]] = []
    harness.state.flush = late.append
    harness.handed_off.append(_step())
    response = harness.retrieve()
    assert not response.query()
    harness.entry.close()
    assert response.result() == (b"completion-handle", False)
    assert harness.order[-4:] == [*_COMPLETION, "close"]
    # The DMA contexts close first: one may still report the retrieve.
    assert harness.order.index("close_dma") < harness.order.index("record")
    completed = list(harness.order)
    reporter = threading.Thread(target=late[0], args=(DMAFlushResult.OK,))
    reporter.start()
    reporter.join(5)
    assert harness.order == completed


def test_a_late_report_that_cannot_release_the_locks_still_answers(harness) -> None:
    """Whatever fails while completing, the request is answered: otherwise
    the client's later requests would wait for ever."""
    late: list[Callable[[DMAFlushResult], None]] = []
    harness.state.flush = late.append
    harness.handed_off.append(_step())
    response = harness.retrieve()

    def fail(kind: str) -> None:
        raise RuntimeError("release failed")

    harness.state.release = fail
    late[0](DMAFlushResult.OK)
    with pytest.raises(RuntimeError, match="release failed"):
        response.result()


def test_a_reaped_entry_is_not_kept_alive_by_its_pending_retrieve(
    harness, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The reply and a late context's report outlive the entry; neither
    may hold it, or its IPC memory could not be reclaimed."""
    late: list[Callable[[DMAFlushResult], None]] = []
    harness.state.flush = late.append
    harness.handed_off.append(_step())
    registered = [
        transfer.ContextEntry(
            harness.cache_context,
            "model",
            1,
            TokenHasher(_CHUNK_SIZE),
            event_backend=harness.backend,
        )
    ]
    monkeypatch.setattr(
        harness.module, "get_and_touch_context_entry", lambda iid: registered[0]
    )
    response = harness.retrieve()
    entry = weakref.ref(registered[0])
    registered.pop().close()
    assert response.result() == (b"completion-handle", False)
    assert entry() is None
    late[0](DMAFlushResult.OK)


def test_a_retrieve_whose_entry_closed_before_its_device_work_is_refused(
    harness,
) -> None:
    """Unregistered while the handler still resolves its keys: it neither
    uses the closed cache context's stream nor publishes a start without
    an end."""
    harness.state.resolving = harness.entry.close
    response = harness.retrieve()
    assert response.result() == (b"", False)
    assert harness.order == ["close_dma", "close"]


@pytest.mark.parametrize("late", [False, True])
def test_closing_an_entry_waits_for_a_running_retrieve(harness, late) -> None:
    """Unregistered while the handler transfers: close waits for it, so the
    retrieve is answered and its read locks released once before the cache
    context closes; one a context would report late is answered False."""
    reports: list[Callable[[DMAFlushResult], None]] = []
    if late:
        harness.state.flush = reports.append
        harness.handed_off.append(_step())
    transferring, proceed = threading.Event(), threading.Event()

    def hold() -> None:
        transferring.set()
        assert proceed.wait(5)

    harness.state.in_transfer = hold
    replies: list[Any] = []
    handler = threading.Thread(target=lambda: replies.append(harness.retrieve()))
    handler.start()
    assert transferring.wait(5)
    closer = threading.Thread(target=harness.entry.close)
    closer.start()
    closer.join(0.2)
    assert closer.is_alive()
    proceed.set()
    handler.join(5)
    closer.join(5)
    assert replies[0].result() == (b"completion-handle", not late)
    completed = [call for call in harness.order if call != "close_dma"]
    assert completed[-4:] == [*_COMPLETION, "close"]
    for report in reports:
        report(DMAFlushResult.OK)
    assert harness.order.count("finish_read") == 1


def test_a_store_whose_entry_closed_before_its_device_work_is_refused(
    harness,
) -> None:
    """Unregistered while store still resolves its keys: it neither enters
    the closed cache context's stream nor touches DMA/IPC handles."""
    harness.state.resolving = harness.entry.close
    result = harness.module.store_with_chunk_mask(harness.key, 1, [[0, 1]], b"producer")
    assert result == (b"", False, [])
    assert harness.order == ["close_dma", "close"]


def test_closing_an_entry_waits_for_a_running_store(harness) -> None:
    """Unregistered while store transfers: close blocks until store finishes
    device work, callbacks, and event export before tearing down the context."""
    transferring, proceed = threading.Event(), threading.Event()

    def hold() -> None:
        transferring.set()
        assert proceed.wait(5)

    harness.state.in_transfer = hold
    replies: list[Any] = []
    handler = threading.Thread(
        target=lambda: replies.append(
            harness.module.store_with_chunk_mask(harness.key, 1, [[0, 1]], b"producer")
        )
    )
    handler.start()
    assert transferring.wait(5)
    closer = threading.Thread(target=harness.entry.close)
    closer.start()
    closer.join(0.2)
    assert closer.is_alive()
    proceed.set()
    handler.join(5)
    closer.join(5)
    assert replies == [(b"completion-handle", True, [True, True])]
    assert harness.order[-5:] == [
        "record",
        "finish_write",
        EventType.MP_STORE_END,
        "close_dma",
        "close",
    ]


def test_closing_an_entry_waits_for_a_late_report_being_completed(harness) -> None:
    """A context reports late and its completion is still queuing work when
    the entry closes: the cache context closes only after that work."""
    late: list[Callable[[DMAFlushResult], None]] = []
    harness.state.flush = late.append
    harness.handed_off.append(_step())
    response = harness.retrieve()
    releasing, proceed = threading.Event(), threading.Event()

    def slow_release(kind: str) -> None:
        releasing.set()
        assert proceed.wait(5)
        harness.order.append(kind)

    harness.state.release = slow_release
    reporter = threading.Thread(target=late[0], args=(DMAFlushResult.OK,))
    reporter.start()
    assert releasing.wait(5)
    closer = threading.Thread(target=harness.entry.close)
    closer.start()
    closer.join(0.2)
    proceed.set()
    reporter.join(5)
    closer.join(5)
    assert response.result() == (b"completion-handle", True)
    completed = [call for call in harness.order if call != "close_dma"]
    assert completed[-4:] == [*_COMPLETION, "close"]


def test_a_retrieve_whose_copy_may_still_run_keeps_its_read_locks(harness) -> None:
    """A context reports, after the handler returned, that a DMA may still
    run: the engine gets an error in place of the event, and the read locks
    stay."""
    late: list[Callable[[DMAFlushResult], None]] = []
    harness.state.flush = late.append
    harness.handed_off.append(_step())
    response = harness.retrieve()
    assert not response.query()
    late[0](DMAFlushResult.UNCONFIRMED)
    with pytest.raises(UnconfirmedDMAError):
        response.result()
    assert "finish_read" not in harness.order
    assert harness.ended[-1]["num_tokens"] == 0


@pytest.mark.parametrize("may_overlap", [True, False])
def test_a_pending_retrieve_lets_the_next_request_start_only_if_its_contexts_do(
    harness, may_overlap
) -> None:
    """The client's next request waits for the reply unless every context
    with work in flight takes overlapping requests."""
    harness.state.flush = lambda on_done: None
    harness.state.may_overlap = may_overlap
    harness.handed_off.append(_step())
    response = harness.retrieve()
    assert not response.query()
    assert response.overlap_allowed is may_overlap


def test_a_context_that_reports_as_it_closes_completes_the_retrieve(harness) -> None:
    """Closing the entry closes the DMA contexts first: what a context
    reports then is the retrieve's outcome, not the failure close gives a
    retrieve nobody reported."""
    late: list[Callable[[DMAFlushResult], None]] = []
    harness.state.flush = late.append
    harness.handed_off.append(_step())
    response = harness.retrieve()
    harness.cache_context.close_dma_contexts = lambda: late[0](DMAFlushResult.OK)
    harness.entry.close()
    assert response.result() == (b"completion-handle", True)


@pytest.mark.parametrize("block_ids, settles", [([0, 1, 1], True), ([0, 1, 2], False)])
def test_an_unfull_chunk_that_shares_a_block_waits_for_the_full_chunks(
    harness, monkeypatch, block_ids, settles
) -> None:
    """A context may still be scattering the full chunks when the handler
    queues the unfull chunk: on a shared block the late scatter would win."""
    harness.state.flush = lambda on_done: on_done(DMAFlushResult.OK)
    harness.handed_off.append(_step())
    harness.key.has_unfull_chunk = lambda size: True
    harness.ctx.resolve_unfull_chunk_obj_keys = lambda *args: ["tail"]

    def unfull(*args: Any) -> int:
        harness.order.append("unfull")
        return 0

    monkeypatch.setattr(harness.module, "_retrieve_unfull_chunk_objects", unfull)
    response = harness.module.retrieve(harness.key, 1, [block_ids], b"producer")
    assert response.result() == (b"completion-handle", True)
    queued = [call for call in harness.order if call in ("settle", "unfull")]
    assert queued == (["settle", "unfull"] if settles else ["unfull"])
