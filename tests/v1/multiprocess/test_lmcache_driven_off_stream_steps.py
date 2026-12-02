# SPDX-License-Identifier: Apache-2.0
"""RETRIEVE completes exactly once (event, read-lock release, end event)
when its device work fails at the flush, after every transfer ran."""

# Standard
from contextlib import nullcontext
from types import SimpleNamespace
from typing import Any, cast

# Third Party
import pytest
import torch

# First Party
from lmcache.v1.mp_observability.event import EventType
from lmcache.v1.multiprocess.modules import lmcache_driven_transfer as transfer
from lmcache.v1.multiprocess.object_group_transfer import engines
from lmcache.v1.multiprocess.object_group_transfer.dma_context import DMAContext
from lmcache.v1.multiprocess.object_group_transfer.engines import (
    TransferEngine,
    run_step,
)
from lmcache.v1.multiprocess.object_group_transfer.transfer_step import TransferStep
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
    objects a peer owns, with engine as their context if it is set;
    order logs completion calls, ended the end events' metadata."""
    order: list[Any] = []
    ended: list[dict] = []
    handed_off: list[TransferStep] = []
    state = SimpleNamespace(engine=None, record_error=None)
    monkeypatch.setattr(transfer, "DeviceHostFuncDispatcher", _NoopDispatcher)
    monkeypatch.setattr(transfer, "downsample_and_stage_block_ids", lambda c, b: b)
    monkeypatch.setattr(transfer.torch_dev, "device", lambda d: nullcontext())
    monkeypatch.setattr(transfer.torch_dev, "stream", lambda s: nullcontext())
    monkeypatch.setattr(
        transfer, "submit_callback_to_stream", lambda s, kind, p: order.append(kind)
    )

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
        if state.engine is not None:
            monkeypatch.setitem(
                engines.DMA_CONTEXT_FACTORIES, TransferEngine.NIC_DMA, state.engine
            )
        for step in handed_off:
            run_step(TransferEngine.NIC_DMA, cast(Any, cache_context), step)

    monkeypatch.setattr(backend, "record_event", record_event)
    cache_context = SimpleNamespace(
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
    )
    entry = transfer.ContextEntry(
        cast(Any, cache_context),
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
    )


class _FailingContext(DMAContext):
    """An off-stream engine's context whose steps cannot be staged."""

    def run_step(self, step: TransferStep) -> None:
        pass

    def flush(self, on_done) -> None:
        on_done(False)


class _RaisingContext(_FailingContext):
    """A context whose flush raises."""

    def flush(self, on_done) -> None:
        raise RuntimeError("flush failed")


class _SilentContext(_FailingContext):
    """A context that has not called back when its flush returns."""

    late: list = []

    def flush(self, on_done) -> None:
        self.late.append(on_done)


@pytest.mark.parametrize(
    "engine",
    [
        _FailingContext,
        _RaisingContext,
        _SilentContext,
        # No engine runs the step: its bytes would never land.
        None,
    ],
)
def test_a_retrieve_that_fails_at_the_flush_completes_once(harness, engine) -> None:
    """Every transfer ran, then a context fails, raises or stays silent at
    the flush: the handler returns False, releases the read locks once and
    reports no tokens."""
    harness.state.engine = engine
    harness.handed_off.append(
        TransferStep([], [], lambda staging: [], lambda staging, ids: None)
    )
    assert harness.retrieve() == (b"completion-handle", False)
    assert harness.order[-3:] == _COMPLETION
    assert harness.order.count("finish_read_by_owner") == 1
    assert harness.ended[-1]["num_tokens"] == 0


def test_a_callback_after_the_retrieve_completed_changes_nothing(harness) -> None:
    """The retrieve already failed: a late callback releases no lock again."""
    _SilentContext.late.clear()
    harness.state.engine = _SilentContext
    harness.handed_off.append(
        TransferStep([], [], lambda staging: [], lambda staging, ids: None)
    )
    harness.retrieve()
    completed = list(harness.order)
    _SilentContext.late[0](True)
    assert harness.order == completed


def test_an_error_while_completing_a_retrieve_reaches_the_caller(harness) -> None:
    """Recording the completion event fails: the retrieve does not report
    success, and its read locks are still released."""
    harness.state.record_error = RuntimeError("record failed")
    with pytest.raises(RuntimeError, match="record failed"):
        harness.retrieve()
    assert harness.order.count("finish_read_by_owner") == 1
