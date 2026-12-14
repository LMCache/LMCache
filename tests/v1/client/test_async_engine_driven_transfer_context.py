# SPDX-License-Identifier: Apache-2.0
# Standard
from collections.abc import Iterator
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any, Callable
from unittest.mock import MagicMock
import threading
import time

# Third Party
import pytest
import torch

# First Party
from lmcache.v1.client import (
    async_engine_driven,
    worker_transfer,
)
from lmcache.v1.client.async_engine_driven import (
    AsyncEngineDrivenTransferContext,
)
from lmcache.v1.client.worker_transfer import (
    EngineDrivenTransferContext,
)


@dataclass
class _FakeStoreContext:
    """Minimal engine-driven context for async store tests."""

    commit_impl: Callable[[list[torch.Tensor]], bool]
    prepare_result: tuple[list[torch.Tensor], list[int]] | None = None
    prepare_impl: Callable[[], None] | None = None

    def __post_init__(self) -> None:
        self.layout_desc = SimpleNamespace(
            shapes=[torch.Size([2, 1, 1, 1])], dtypes=[torch.float32]
        )

    def prepare_store(
        self, _key: object, _instance_id: int
    ) -> tuple[list[torch.Tensor], list[int]] | None:
        if self.prepare_impl is not None:
            self.prepare_impl()
        return self.prepare_result

    def commit_store(
        self, _key: object, _instance_id: int, chunks: list[torch.Tensor]
    ) -> bool:
        return bool(self.commit_impl(chunks))

    @contextmanager
    def transfer_guard(self) -> Iterator[None]:
        yield

    def close(self) -> None:
        return None


class _FakeEvent:
    def __init__(self, gate: threading.Event):
        self._gate = gate

    def record(self, stream: object | None = None) -> None:
        return None

    def wait(self, stream: object | None = None) -> None:
        return None

    def synchronize(self) -> None:
        self._gate.wait(timeout=2)

    def query(self) -> bool:
        return self._gate.is_set()

    def ipc_handle(self) -> object:
        return object()


class _FakeTorchDev:
    def __init__(self, gather_gate: threading.Event):
        self._stream = object()
        self._gather_gate = gather_gate

    def Stream(self) -> object:
        return SimpleNamespace(device=0)

    def set_device(self, device: int) -> None:
        pass

    def stream(self, stream: object) -> object:
        return nullcontext(stream)

    def current_stream(self) -> object:
        return self._stream

    def Event(self, interprocess: bool = False) -> _FakeEvent:
        return _FakeEvent(self._gather_gate)

    def synchronize(self) -> None:
        pass


def _install_fake_gather(monkeypatch: pytest.MonkeyPatch) -> None:
    def _gather(
        _kv_caches: dict[str, torch.Tensor],
        _block_ids: list[int],
        _blocks_in_chunk: int,
        **kwargs: object,
    ) -> list[torch.Tensor]:
        out = kwargs.get("out")
        if out is None:
            return [torch.ones(1)]
        assert isinstance(out, list)
        for tensor in out:
            tensor.fill_(1.0)
        return out

    # Patch gather in both modules so either path is exercised.
    monkeypatch.setattr(async_engine_driven, "gather_paged_kv_to_cpu", _gather)
    monkeypatch.setattr(worker_transfer, "gather_paged_kv_to_cpu", _gather)


def _new_context(
    monkeypatch: pytest.MonkeyPatch,
    *,
    gather_gate: threading.Event,
    commit_impl: Callable[[list[torch.Tensor]], bool],
    max_inflight: int = 8,
) -> AsyncEngineDrivenTransferContext:
    monkeypatch.setattr(async_engine_driven, "torch_dev", _FakeTorchDev(gather_gate))
    _install_fake_gather(monkeypatch)
    ctx = AsyncEngineDrivenTransferContext(1, MagicMock(), commit_workers=max_inflight)
    ctx._engine_driven_context = (
        _FakeStoreContext(commit_impl=commit_impl)  # type: ignore[assignment]
    )
    return ctx


def test_submit_store_returns_pending_future_until_gather_and_commit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gather_gate = threading.Event()
    ctx = _new_context(
        monkeypatch, gather_gate=gather_gate, commit_impl=lambda _c: True
    )
    future = ctx.submit_store(
        "r1", object(), {"k": torch.zeros(1)}, [[0]], _FakeEvent(gather_gate), 1
    )
    assert not future.query()
    gather_gate.set()
    assert future.result(timeout=1) is True
    ctx.close()


class _DeviceTrackingTorchDev(_FakeTorchDev):
    """Fake accelerator whose current device is per thread and starts at 0."""

    def __init__(self, gather_gate: threading.Event):
        super().__init__(gather_gate)
        self._local = threading.local()
        self.devices_on_stream_entry: list[int] = []

    def current_device(self) -> int:
        return getattr(self._local, "device", 0)

    def set_device(self, device: int) -> None:
        self._local.device = device

    def Stream(self) -> object:
        return SimpleNamespace(device=self.current_device())

    def stream(self, stream: object) -> object:
        self.devices_on_stream_entry.append(self.current_device())
        return nullcontext(stream)


def test_commit_threads_start_on_the_copy_stream_device(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A commit thread enters the copy stream from the engine's device.

    A new thread starts on device 0. If it enters the copy stream from there,
    leaving the stream restores device 0 and creates a context on it."""
    gather_gate = threading.Event()
    gather_gate.set()
    fake_torch_dev = _DeviceTrackingTorchDev(gather_gate)
    fake_torch_dev.set_device(1)  # the engine thread lives on device 1
    monkeypatch.setattr(async_engine_driven, "torch_dev", fake_torch_dev)
    _install_fake_gather(monkeypatch)
    ctx = AsyncEngineDrivenTransferContext(1, MagicMock(), commit_workers=2)
    ctx._engine_driven_context = (
        _FakeStoreContext(commit_impl=lambda _c: True)  # type: ignore[assignment]
    )

    future = ctx.submit_store(
        "r1", object(), {"k": torch.zeros(1)}, [[0]], _FakeEvent(gather_gate), 1
    )
    assert future.result(timeout=1) is True
    ctx.close()

    assert fake_torch_dev.devices_on_stream_entry
    assert set(fake_torch_dev.devices_on_stream_entry) == {1}


class _SetDeviceFailsTorchDev(_FakeTorchDev):
    """Fake accelerator whose ``set_device`` always raises."""

    def set_device(self, device: int) -> None:
        raise RuntimeError("set_device failed")


def test_store_resolves_when_commit_thread_set_device_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A failing set_device() in a commit thread does not hang the store.

    An exception in a thread-pool initializer breaks the pool and drops the
    queued task, so flush_inflight_stores() would wait forever."""
    gather_gate = threading.Event()
    gather_gate.set()
    monkeypatch.setattr(
        async_engine_driven, "torch_dev", _SetDeviceFailsTorchDev(gather_gate)
    )
    _install_fake_gather(monkeypatch)
    ctx = AsyncEngineDrivenTransferContext(1, MagicMock(), commit_workers=2)
    ctx._engine_driven_context = (
        _FakeStoreContext(commit_impl=lambda _c: True)  # type: ignore[assignment]
    )

    future = ctx.submit_store(
        "r1", object(), {"k": torch.zeros(1)}, [[0]], _FakeEvent(gather_gate), 1
    )
    assert future.result(timeout=1) is True
    ctx.flush_inflight_stores()
    ctx.close()


def test_create_recorded_event_uses_local_device_event(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Async engine-driven ordering uses a local, non-IPC event."""
    fake_torch_dev = MagicMock()
    event = fake_torch_dev.Event.return_value
    stream = fake_torch_dev.current_stream.return_value
    monkeypatch.setattr(async_engine_driven, "torch_dev", fake_torch_dev)
    ctx = AsyncEngineDrivenTransferContext(1, MagicMock())
    ctx._engine_driven_context = MagicMock()

    assert ctx.create_recorded_event() is event
    fake_torch_dev.Event.assert_called_once_with()
    event.record.assert_called_once_with(stream)
    ctx.close()


def test_submit_retrieve_waits_for_event_before_scatter(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Retrieve must wait for the producer event before scattering KV data."""
    gather_gate = threading.Event()
    monkeypatch.setattr(async_engine_driven, "torch_dev", _FakeTorchDev(gather_gate))
    transfer = MagicMock()
    transfer.prepare_retrieve.return_value = [torch.zeros(1)]
    monkeypatch.setattr(
        worker_transfer,
        "create_engine_driven_context",
        lambda *_args, **_kwargs: transfer,
    )
    call_order: list[str] = []
    event = MagicMock()
    event.wait.side_effect = lambda: call_order.append("wait")
    monkeypatch.setattr(
        worker_transfer,
        "scatter_cpu_to_paged_kv",
        lambda *_args, **_kwargs: call_order.append("scatter"),
    )
    kv_caches = {
        "layer_0": torch.zeros(2, 4, 4, 2, 8, dtype=torch.float32),
    }
    ctx = AsyncEngineDrivenTransferContext(1, MagicMock())
    ctx.register(
        kv_caches,
        model_name="test",
        world_size=1,
        blocks_in_chunk=4,
        mq_timeout=1.0,
        layout_hints={"kv_layout": "NHD"},
    )

    try:
        future = ctx.submit_retrieve(
            "request", "key", kv_caches, [[0, 1, 2, 3]], event, 4
        )

        assert future.result(timeout=1) is True
        assert call_order == ["wait", "scatter"]
    finally:
        ctx.close()


def test_submit_store_commit_waits_for_gather_done(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gather_gate = threading.Event()
    commit_called = threading.Event()

    def _commit(_chunks: list[torch.Tensor]) -> bool:
        commit_called.set()
        return True

    ctx = _new_context(monkeypatch, gather_gate=gather_gate, commit_impl=_commit)
    future = ctx.submit_store(
        "r1", object(), {"k": torch.zeros(1)}, [[0]], _FakeEvent(gather_gate), 1
    )
    assert not commit_called.wait(timeout=0.05)
    gather_gate.set()
    assert future.result(timeout=1) is True
    assert commit_called.is_set()
    ctx.close()


def test_close_drains_inflight_async_store(monkeypatch: pytest.MonkeyPatch) -> None:
    gather_gate = threading.Event()
    commit_gate = threading.Event()
    gather_gate.set()

    def _commit(_chunks: list[torch.Tensor]) -> bool:
        commit_gate.wait(timeout=2)
        return True

    ctx = _new_context(monkeypatch, gather_gate=gather_gate, commit_impl=_commit)
    future = ctx.submit_store(
        "r1", object(), {"k": torch.zeros(1)}, [[0]], _FakeEvent(gather_gate), 1
    )
    closed = threading.Event()

    def _close() -> None:
        ctx.close()
        closed.set()

    t = threading.Thread(target=_close, daemon=True)
    t.start()
    assert not closed.wait(timeout=0.05)
    commit_gate.set()
    t.join(timeout=1)
    assert closed.is_set()
    assert future.result(timeout=1) is True


def test_commit_failure_sets_false_and_logs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gather_gate = threading.Event()

    def _commit(_chunks: list[torch.Tensor]) -> bool:
        raise RuntimeError("commit failed")

    log_exception = MagicMock()
    monkeypatch.setattr(async_engine_driven.logger, "exception", log_exception)
    ctx = _new_context(monkeypatch, gather_gate=gather_gate, commit_impl=_commit)
    future = ctx.submit_store(
        "r1", object(), {"k": torch.zeros(1)}, [[0]], _FakeEvent(gather_gate), 1
    )
    gather_gate.set()
    assert future.result(timeout=1) is False
    log_exception.assert_called_once()
    ctx.close()


def test_flush_inflight_stores_no_inflight_is_noop(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gather_gate = threading.Event()
    gather_gate.set()
    ctx = _new_context(
        monkeypatch, gather_gate=gather_gate, commit_impl=lambda _c: True
    )
    # No in-flight events: flush is a cheap no-op and must not raise.
    ctx.flush_inflight_stores()
    ctx.close()


def test_sync_engine_driven_context_returns_resolved_future(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class _RecordingTorchDev:
        def __init__(self) -> None:
            self.synchronize_calls = 0

        def synchronize(self) -> None:
            self.synchronize_calls += 1

    fake = _RecordingTorchDev()
    monkeypatch.setattr(worker_transfer, "torch_dev", fake)
    _install_fake_gather(monkeypatch)
    ctx = EngineDrivenTransferContext(1, MagicMock())
    ctx._engine_driven_context = (
        _FakeStoreContext(commit_impl=lambda _c: True)  # type: ignore[assignment]
    )

    future = ctx.submit_store(
        "r1",
        object(),
        {"k": torch.zeros(1)},
        [[0]],
        _FakeEvent(threading.Event()),
        1,
    )

    # Sync path resolves inline.
    assert future.query()
    assert future.result(timeout=1) is True
    # CPU copies complete inline without synchronizing the global accelerator.
    assert fake.synchronize_calls == 0
    # flush_inflight_stores is the inherited base no-op; must not raise.
    ctx.flush_inflight_stores()
    ctx.close()


def test_sync_engine_driven_context_has_no_async_resources() -> None:
    ctx = EngineDrivenTransferContext(1, MagicMock())
    assert not hasattr(ctx, "_copy_stream")
    assert not hasattr(ctx, "_commit_executor")
    assert not hasattr(ctx, "_inflight_semaphore")
    # close() on an unregistered sync context must not raise.
    ctx.close()


def test_build_engine_driven_context_dispatches_on_capability(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(worker_transfer, "_supports_async_primitives", lambda: True)
    # Avoid touching real stream/event primitives when instantiating the async
    # context returned by the capable branch.
    monkeypatch.setattr(
        async_engine_driven, "torch_dev", _FakeTorchDev(threading.Event())
    )
    capable = worker_transfer._build_engine_driven_context(1, MagicMock())
    assert isinstance(capable, AsyncEngineDrivenTransferContext)
    capable.close()

    monkeypatch.setattr(worker_transfer, "_supports_async_primitives", lambda: False)
    fallback = worker_transfer._build_engine_driven_context(1, MagicMock())
    assert isinstance(fallback, EngineDrivenTransferContext)
    assert not isinstance(fallback, AsyncEngineDrivenTransferContext)
    fallback.close()


def test_supports_async_primitives_false_without_stream(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # A torch_dev without Stream/Event is not async-capable.
    monkeypatch.setattr(worker_transfer, "torch_dev", object())
    assert worker_transfer._supports_async_primitives() is False


def test_flush_inflight_stores_waits_for_pending_gather(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """flush_inflight_stores must not return before a submitted-but-not-yet-
    launched gather has recorded its CUDA event (preemption race condition)."""
    gather_gate = threading.Event()
    flush_returned = threading.Event()
    gather_started = threading.Event()

    # Gate that blocks gather from completing until we are ready.
    class _BlockingFakeTorchDev(_FakeTorchDev):
        def stream(self, stream: object) -> object:
            gather_started.set()
            # Block here until the test releases the gate — simulating the
            # background thread not yet recording the CUDA event.
            gather_gate.wait(timeout=2)
            return super().stream(stream)

    # Pass gather_gate so _FakeEvent.synchronize() also uses the same gate.
    monkeypatch.setattr(
        async_engine_driven, "torch_dev", _BlockingFakeTorchDev(gather_gate)
    )
    _install_fake_gather(monkeypatch)

    ctx = AsyncEngineDrivenTransferContext(1, MagicMock(), commit_workers=1)
    ctx._engine_driven_context = (
        _FakeStoreContext(commit_impl=lambda _c: True)  # type: ignore[assignment]
    )

    ctx.submit_store(
        "r1", object(), {"k": torch.zeros(1)}, [[0]], _FakeEvent(gather_gate), 1
    )

    # Wait until the background thread has started (entered stream()), proving
    # it has not yet recorded its CUDA event.
    assert gather_started.wait(timeout=1), "background thread never started"

    def _flush() -> None:
        ctx.flush_inflight_stores()
        flush_returned.set()

    t = threading.Thread(target=_flush, daemon=True)
    t.start()

    # flush_inflight_stores must NOT return while the gather is still pending.
    assert not flush_returned.wait(timeout=0.05), (
        "flush_inflight_stores returned before gather launched — race condition!"
    )

    # Now let the background gather proceed; flush should complete shortly.
    gather_gate.set()
    t.join(timeout=2)
    assert flush_returned.is_set(), "flush_inflight_stores did not complete"
    ctx.close()


def test_commit_store_serialized_by_commit_lock(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Concurrent commit_store calls must be serialized by _commit_lock."""
    gather_gate = threading.Event()
    gather_gate.set()
    concurrent_commits = threading.Event()
    active_commits = [0]

    def _commit(_chunks: list[torch.Tensor]) -> bool:
        active_commits[0] += 1
        if active_commits[0] > 1:
            concurrent_commits.set()
        # Briefly yield so a second commit could slip in if unlocked.
        time.sleep(0.02)
        active_commits[0] -= 1
        return True

    ctx = _new_context(
        monkeypatch, gather_gate=gather_gate, commit_impl=_commit, max_inflight=4
    )

    futures = [
        ctx.submit_store(
            f"r{i}",
            object(),
            {"k": torch.zeros(1)},
            [[0]],
            _FakeEvent(gather_gate),
            1,
        )
        for i in range(4)
    ]

    for f in futures:
        assert f.result(timeout=2) is True

    # With _commit_lock, no two commits should have been active simultaneously.
    assert not concurrent_commits.is_set(), (
        "commit_store called concurrently — _commit_lock not working"
    )
    ctx.close()


def test_prepare_store_runs_on_background_thread_not_forward_thread(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """submit_store must return immediately even when prepare_store is slow.

    The forward thread must not be blocked by the prepare_store RPC round-trip.
    Both prepare_store and buffer allocation now run entirely inside the
    background ``_prepare_gather_and_commit`` closure.
    """
    gather_gate = threading.Event()
    gather_gate.set()
    prepare_started = threading.Event()
    prepare_gate = threading.Event()

    def _slow_prepare() -> None:
        prepare_started.set()
        # Block until the test explicitly releases the gate.
        prepare_gate.wait(timeout=2)

    monkeypatch.setattr(async_engine_driven, "torch_dev", _FakeTorchDev(gather_gate))
    _install_fake_gather(monkeypatch)

    ctx = AsyncEngineDrivenTransferContext(1, MagicMock(), commit_workers=1)
    ctx._engine_driven_context = _FakeStoreContext(  # type: ignore[assignment]
        commit_impl=lambda _c: True,
        prepare_impl=_slow_prepare,
    )

    submit_returned = threading.Event()

    def _submit() -> None:
        ctx.submit_store(
            "r1", object(), {"k": torch.zeros(1)}, [[0]], _FakeEvent(gather_gate), 1
        )
        submit_returned.set()

    t = threading.Thread(target=_submit, daemon=True)
    t.start()

    # submit_store must return before prepare_store finishes.
    assert submit_returned.wait(timeout=1), (
        "submit_store blocked the forward thread — prepare_store is not async"
    )

    # Confirm prepare_store was actually reached by the background thread.
    assert prepare_started.wait(timeout=1), (
        "background thread never reached prepare_store"
    )

    # Now release prepare_store and let the background work complete.
    prepare_gate.set()
    t.join(timeout=1)
    ctx.close()


def _multigroup_async_context(
    monkeypatch: pytest.MonkeyPatch,
    gather_gate: threading.Event,
    *,
    torch_dev: object | None = None,
) -> tuple[AsyncEngineDrivenTransferContext, list[Any]]:
    """Async context with two registered groups over a real inline context."""
    # First Party
    from lmcache.v1.client.transfer_context.inline import (
        EngineDrivenContextInline,
    )
    from lmcache.v1.distributed.api import MemoryLayoutDesc

    monkeypatch.setattr(
        async_engine_driven, "torch_dev", torch_dev or _FakeTorchDev(gather_gate)
    )
    _install_fake_gather(monkeypatch)
    ctx = AsyncEngineDrivenTransferContext(1, MagicMock(), commit_workers=2)
    ctx._group_states = [
        worker_transfer._GroupState(
            layer_names=[f"layer_{gid}"],
            engine_kv_format=MagicMock(),
            blocks_in_chunk=1,
            blocks_per_window=1,
            layout_desc=MemoryLayoutDesc(
                shapes=[torch.Size([2, 1, 1, 1])], dtypes=[torch.float32]
            ),
        )
        for gid in range(2)
    ]
    inline = EngineDrivenContextInline(
        metadata=MagicMock(), req_client=MagicMock(), mq_timeout=0.1
    )
    committed: list[Any] = []
    monkeypatch.setattr(inline, "prepare_store", lambda _k, _i: None)

    def _commit(_k: object, _i: int, chunks: object) -> bool:
        committed.append(chunks)
        return True

    monkeypatch.setattr(inline, "commit_store", _commit)
    ctx._engine_driven_context = inline  # type: ignore[assignment]
    return ctx, committed


def test_multigroup_store_runs_off_the_forward_thread(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The multi-group store resolves only after its copy-stream gather
    completes, and commits only non-null chunks, gathered into pinned
    staging that is returned to the pool afterwards."""
    gather_gate = threading.Event()
    ctx, committed = _multigroup_async_context(monkeypatch, gather_gate)
    kv = {"layer_0": torch.zeros(1), "layer_1": torch.zeros(1)}

    # Group 0's chunk 0 is all null (block 0) and is not stored.
    future = ctx.submit_store(
        "r1", object(), kv, [[0, 5], [6, 7]], _FakeEvent(gather_gate), 1
    )
    assert not future.query()
    gather_gate.set()
    assert future.result(timeout=1) is True

    assert len(committed) == 1
    groups = committed[0]
    assert [indices for indices, _ in groups] == [[1], [0, 1]]
    assert all(torch.equal(t, torch.ones(2, 1, 1, 1)) for _, ts in groups for t in ts)
    pooled = ctx._staging_pool[((2, 1, 1, 1), torch.float32)]
    assert len(pooled) == 3
    ctx.close()


def test_multigroup_store_over_shm_gathers_into_server_slots(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gather_gate = threading.Event()
    gather_gate.set()
    ctx, _ = _multigroup_async_context(monkeypatch, gather_gate)
    slots = [torch.zeros(2, 1, 1, 1) for _ in range(2)]
    shm = MagicMock()
    shm.prepare_store_grouped.return_value = (slots, [1, 0], [0, 1])
    shm.commit_store.return_value = True
    ctx._engine_driven_context = shm  # type: ignore[assignment]
    kv = {"layer_0": torch.zeros(1), "layer_1": torch.zeros(1)}

    future = ctx.submit_store(
        "r1", object(), kv, [[0, 5], [6, 0]], _FakeEvent(gather_gate), 1
    )
    assert future.result(timeout=1) is True
    assert shm.prepare_store_grouped.call_args.args[2] == ((0,), (1,))
    assert all(torch.equal(s, torch.ones(2, 1, 1, 1)) for s in slots)
    shm.commit_store.assert_called_once()
    assert ctx._staging_pool == {}
    ctx.close()


def test_flush_inflight_stores_waits_for_pending_multigroup_gather(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gather_gate = threading.Event()
    gather_started = threading.Event()

    class _BlockingFakeTorchDev(_FakeTorchDev):
        def stream(self, stream: object) -> object:
            gather_started.set()
            gather_gate.wait(timeout=2)
            return super().stream(stream)

    ctx, _ = _multigroup_async_context(
        monkeypatch, gather_gate, torch_dev=_BlockingFakeTorchDev(gather_gate)
    )
    kv = {"layer_0": torch.zeros(1), "layer_1": torch.zeros(1)}
    future = ctx.submit_store(
        "r1", object(), kv, [[5], [6]], _FakeEvent(gather_gate), 1
    )
    # The background store has started but not yet recorded its gather event.
    assert gather_started.wait(timeout=1)

    flushed = threading.Event()

    def _flush() -> None:
        ctx.flush_inflight_stores()
        flushed.set()

    t = threading.Thread(target=_flush, daemon=True)
    t.start()
    assert not flushed.wait(timeout=0.05)
    gather_gate.set()
    t.join(timeout=2)
    assert flushed.is_set()
    assert future.result(timeout=1) is True
    ctx.close()


def _create_context_on(
    monkeypatch: pytest.MonkeyPatch, device: str, current_device: int = 0
) -> MagicMock:
    """Create an engine-driven context for KV caches reported to be on ``device``.

    Args:
        monkeypatch: Pytest fixture for replacing the accelerator module.
        device: Device the KV caches are reported to be on.
        current_device: Device the calling thread is reported to be on.

    Returns:
        The fake accelerator module that saw the calls.
    """
    fake_torch_dev = MagicMock()
    fake_torch_dev.current_device.return_value = current_device
    monkeypatch.setattr(worker_transfer, "torch_dev", fake_torch_dev)
    monkeypatch.setattr(worker_transfer, "get_device", lambda _t: torch.device(device))
    monkeypatch.setattr(
        worker_transfer, "_build_engine_driven_context", lambda *_a, **_k: object()
    )
    worker_transfer.create_transfer_context(
        {"layer.0": torch.zeros(1)},
        instance_id=1,
        req_client=MagicMock(),
        mode="engine_driven",
    )
    return fake_torch_dev


def test_create_builds_context_on_kv_device(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A context for cuda:1 is built inside ``torch_dev.device(1)``."""
    fake_torch_dev = _create_context_on(monkeypatch, "cuda:1")
    fake_torch_dev.device.assert_called_once_with(1)
    guard = fake_torch_dev.device.return_value
    guard.__enter__.assert_called_once()
    guard.__exit__.assert_called_once()


def test_create_does_not_switch_when_already_on_kv_device(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The engine thread is already on the KV device, so nothing is switched."""
    fake_torch_dev = _create_context_on(monkeypatch, "cuda:1", current_device=1)
    fake_torch_dev.device.assert_not_called()


def test_create_does_not_switch_device_for_cpu_kv(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """CPU KV caches have no accelerator device to switch to."""
    fake_torch_dev = _create_context_on(monkeypatch, "cpu")
    fake_torch_dev.device.assert_not_called()


def test_create_fails_when_device_switch_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A failing device switch fails creation instead of using another device."""
    fake_torch_dev = MagicMock()
    fake_torch_dev.device.side_effect = RuntimeError("device switch failed")
    monkeypatch.setattr(worker_transfer, "torch_dev", fake_torch_dev)
    monkeypatch.setattr(
        worker_transfer, "get_device", lambda _t: torch.device("cuda:1")
    )
    build = MagicMock()
    monkeypatch.setattr(worker_transfer, "_build_engine_driven_context", build)
    with pytest.raises(RuntimeError, match="device switch failed"):
        worker_transfer.create_transfer_context(
            {"layer.0": torch.zeros(1)},
            instance_id=1,
            req_client=MagicMock(),
            mode="engine_driven",
        )
    build.assert_not_called()
