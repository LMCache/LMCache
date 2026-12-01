# SPDX-License-Identifier: Apache-2.0
"""RETRIEVE completes (event, read-lock release, end event) once all its
device work is queued, whether its steps ran on or off the stream."""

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
    """A transfer module whose transfer runs ``handed_off`` as steps of
    objects a peer owns, with ``engine`` as their context if it is set;
    ``order`` logs completion calls, ``ended`` the end events' metadata."""
    order: list[Any] = []
    ended: list[dict] = []
    handed_off: list[TransferStep] = []
    state = SimpleNamespace(engine=None)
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
        order.append("record")
        record(event, stream)

    def transfer_object_group(*args: Any, **kwargs: Any) -> None:
        if state.engine is not None:
            monkeypatch.setitem(
                engines.DMA_CONTEXT_TYPES, TransferEngine.NIC_DMA, state.engine
            )
        for step in handed_off:
            run_step(TransferEngine.NIC_DMA, cast(Any, cache_context), step)

    backend.record_event = record_event  # type: ignore[method-assign]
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


def _context_done_with(result: bool) -> type[DMAContext]:
    """An off-stream engine's context that is done at once, with ``result``."""

    class _Context(DMAContext):
        def run_step(self, step: TransferStep) -> None:
            pass

        def flush(self, on_done) -> None:
            on_done(result)

    return _Context


@pytest.mark.parametrize(
    "off_stream, engine, succeeded",
    [
        (False, None, True),
        (True, _context_done_with(True), True),
        # Its steps could not be staged.
        (True, _context_done_with(False), False),
        # No engine runs the step: its bytes would never land.
        (True, None, False),
    ],
)
def test_a_retrieve_completes_once_whichever_way_its_steps_ran(
    harness, off_stream, engine, succeeded
) -> None:
    """A failed retrieve makes the inference engine recompute the blocks; its
    read locks are released and the end event reports no tokens."""
    harness.state.engine = engine
    if off_stream:
        harness.handed_off.append(
            TransferStep([], [], lambda staging: [], lambda staging, ids: None)
        )
    assert harness.retrieve() == (b"completion-handle", succeeded)
    assert harness.order[-3:] == _COMPLETION
    assert harness.order.count("finish_read_by_owner") == 1
    assert harness.ended[-1]["num_tokens"] == (2 * _CHUNK_SIZE if succeeded else 0)
