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

# Third Party
import pytest
import torch

# First Party
from lmcache.lmcache_native import TransferDirection
from lmcache.v1.mp_observability.event import EventType
from lmcache.v1.multiprocess.modules import lmcache_driven_transfer as transfer
from lmcache.v1.multiprocess.object_group_transfer.api import (
    BulkyTransfer,
    StepTransfer,
)
from lmcache.v1.multiprocess.object_group_transfer.dma_context import DMAContext
from lmcache.v1.multiprocess.object_group_transfer.engines import (
    TransferEngine,
    run_step,
)
from tests.v1.multiprocess.dma_test_utils import attach_dma_contexts
from tests.v1.multiprocess.test_event_ipc_handle_path import (
    _FakeEventBackend,
    _FakeStorageManager,
    _NoopDispatcher,
)

_CHUNK_SIZE = 256
_COMPLETION = ["record", "finish_read_by_owner", EventType.MP_RETRIEVE_END]


class _Storage(_FakeStorageManager):
    def unsafe_read(self, keys, l1_owners=None):
        return list(keys), [SimpleNamespace(get_size=lambda: 64) for _ in keys]


@pytest.fixture
def harness(monkeypatch: pytest.MonkeyPatch):
    """A transfer module whose transfer runs handed_off as steps of
    objects a peer owns. state.flush, if set, is the flush of their context;
    order logs completion calls, ended the end events' metadata."""
    order: list[Any] = []
    ended: list[dict] = []
    handed_off: list[StepTransfer] = []
    state = SimpleNamespace(
        flush=None, record_error=None, release=order.append, kernel_stream=None
    )
    monkeypatch.setattr(transfer, "DeviceHostFuncDispatcher", _NoopDispatcher)
    monkeypatch.setattr(transfer, "downsample_and_stage_block_ids", lambda c, b: b)
    monkeypatch.setattr(transfer.torch_dev, "device", lambda d: nullcontext())
    monkeypatch.setattr(transfer.torch_dev, "stream", lambda s: nullcontext())
    monkeypatch.setattr(
        transfer, "submit_callback_to_stream", lambda s, kind, p: state.release(kind)
    )
    cache_context_close = lambda: order.append("close")  # noqa: E731

    def publish_on_stream(stream: Any, event: Any) -> None:
        order.append(event.event_type)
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
        if state.record_error is not None:
            raise state.record_error
        order.append("record")
        record(event, stream)

    def transfer_object_group(*args: Any, **kwargs: Any) -> None:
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
            get_attn_desc=lambda: SimpleNamespace(
                num_chunks_in_sw=[-1], group_kinds=()
            ),
        ),
        calculate_num_blocks=lambda chunk_size, group_idx: 1,
        transfer_object_group=transfer_object_group,
        close=lambda: cache_context_close(),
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

        def flush(self, on_done: Callable[[bool], None]) -> None:
            state.flush(on_done)

        @property
        def kernel_stream(self) -> object:
            return state.kernel_stream or cache_context.stream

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
        _CHUNK_SIZE,
        event_backend=cast(Any, backend),
    )
    monkeypatch.setattr(module, "get_and_touch_context_entry", lambda iid: entry)
    key = SimpleNamespace(
        request_id="r", cache_salt="", end=2, has_unfull_chunk=lambda size: False
    )
    yield SimpleNamespace(
        retrieve=lambda: module.retrieve(key, 1, [[0, 1]], b"producer"),
        order=order,
        ended=ended,
        handed_off=handed_off,
        state=state,
        entry=entry,
        cache_context=cache_context,
        backend=backend,
    )


def _step() -> StepTransfer:
    return StepTransfer(
        [], [], lambda staging: [], lambda staging, ids: None, TransferDirection.H2D
    )


def _raise(on_done: Callable[[bool], None]) -> None:
    raise RuntimeError("flush failed")


@pytest.mark.parametrize(
    "flush",
    [
        lambda on_done: on_done(False),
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
    assert response.result(timeout=0) == (b"completion-handle", False)
    assert harness.order[-3:] == _COMPLETION
    assert harness.order.count("finish_read_by_owner") == 1
    assert harness.ended[-1]["num_tokens"] == 0


@pytest.mark.parametrize("succeeded", [True, False])
def test_a_retrieve_is_answered_when_its_last_context_reports(
    harness, succeeded
) -> None:
    """The event, the lock release and the reply wait for a context that
    reports after its flush returned; a second report changes nothing."""
    late: list[Callable[[bool], None]] = []
    harness.state.flush = late.append
    harness.handed_off.append(_step())
    response = harness.retrieve()
    assert not response.done()
    assert not set(_COMPLETION) & set(harness.order)
    late[0](succeeded)
    assert response.result(timeout=0) == (b"completion-handle", succeeded)
    assert harness.order[-3:] == _COMPLETION
    completed = list(harness.order)
    late[0](not succeeded)
    assert harness.order == completed
    assert response.result() == (b"completion-handle", succeeded)


def test_a_retrieve_completes_behind_kernels_on_a_stream_of_their_own(
    harness,
) -> None:
    """The completion event goes on the stream the off-stream context queues
    its kernels on; the cache context's stream waits for it before the read
    locks are released and the end event is published."""
    late: list[Callable[[bool], None]] = []
    harness.state.flush = late.append
    harness.state.kernel_stream = "own-stream"
    harness.handed_off.append(_step())
    response = harness.retrieve()
    late[0](True)
    assert response.result(timeout=0) == (b"completion-handle", True)
    calls = [call for call in harness.backend.calls if call[0] in ("record", "wait")]
    event = calls[-1][1]
    assert calls[-2:] == [("record", event, "own-stream"), ("wait", event, "stream")]
    assert harness.order[-3:] == _COMPLETION


def test_an_error_while_completing_a_retrieve_becomes_the_reply(harness) -> None:
    """The caller gets the error instead of waiting for ever; the read locks
    are still released once and no tokens are reported."""
    harness.state.record_error = RuntimeError("record failed")
    response = harness.retrieve()
    with pytest.raises(RuntimeError, match="record failed"):
        response.result(timeout=0)
    assert harness.order.count("finish_read_by_owner") == 1
    assert harness.ended[-1]["num_tokens"] == 0


def test_closing_an_entry_fails_its_pending_retrieve_first(harness) -> None:
    """Unregister, reap and shutdown close the entry: a retrieve whose
    context has not reported is answered False and its read locks released
    before the cache context closes; the late report, from another thread,
    changes nothing."""
    late: list[Callable[[bool], None]] = []
    harness.state.flush = late.append
    harness.handed_off.append(_step())
    response = harness.retrieve()
    assert not response.done()
    harness.entry.close()
    assert response.result(timeout=0) == (b"completion-handle", False)
    assert harness.order[-4:] == [*_COMPLETION, "close"]
    completed = list(harness.order)
    reporter = threading.Thread(target=late[0], args=(True,))
    reporter.start()
    reporter.join(5)
    assert harness.order == completed


def test_a_late_report_that_cannot_release_the_locks_still_answers(harness) -> None:
    """Whatever fails while completing, the request is answered: otherwise
    the client's later requests would wait for ever."""
    late: list[Callable[[bool], None]] = []
    harness.state.flush = late.append
    harness.handed_off.append(_step())
    response = harness.retrieve()

    def fail(kind: str) -> None:
        raise RuntimeError("release failed")

    harness.state.release = fail
    late[0](True)
    with pytest.raises(RuntimeError, match="release failed"):
        response.result(timeout=0)


def test_a_retrieve_pending_on_a_closed_entry_is_failed_at_once(harness) -> None:
    """The entry was closed (reaped) while the retrieve ran: nothing would
    fail it later, so it is answered False when the handler returns."""
    harness.state.flush = lambda on_done: None
    harness.handed_off.append(_step())
    harness.entry.close()
    response = harness.retrieve()
    assert response.result(timeout=0) == (b"completion-handle", False)
    assert harness.order.count("finish_read_by_owner") == 1
