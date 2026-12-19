# SPDX-License-Identifier: Apache-2.0
"""Event reuse is agreed at registration: the server advertises, the engine asks.

The engine reuses its events only for a server that keeps the events it
imports, and each registration with such a server gets its own event pool.
"""

# Standard
from contextlib import nullcontext
from typing import Any, Callable
from unittest.mock import MagicMock

# Third Party
import pytest
import torch

# First Party
from lmcache.v1.multiprocess.modules import lmcache_driven_transfer
from lmcache.v1.platform.base.event_ipc import REUSABLE_EVENT_HANDLES
from lmcache.v1.transport.futures import MessagingFuture
from tests.v1.multiprocess.modules.event_ipc_test_utils import FakeEventBackend


class _PeerView:
    """One registration's backend: records what it is asked to reuse."""

    def __init__(self, shared: "_SharedBackend") -> None:
        self._shared = shared
        self.reuse_after: list[tuple[object, Callable[[], bool]]] = []

    def __getattr__(self, name: str) -> Any:
        return getattr(self._shared, name)

    def reuse_event_after(
        self, event: object, transfer_done: Callable[[], bool]
    ) -> None:
        self.reuse_after.append((event, transfer_done))


class _SharedBackend(FakeEventBackend):
    """A device backend that reuses events."""

    def __init__(self) -> None:
        super().__init__()
        self.views: list[_PeerView] = []
        self.completion_done = True

    def for_peer(self) -> _PeerView:
        self.views.append(_PeerView(self))
        return self.views[-1]

    def query_event(self, event: object) -> bool:
        return self.completion_done


@pytest.mark.parametrize("reuses", [True, False])
def test_server_advertises_reusable_handles_when_its_backend_keeps_them(
    monkeypatch: pytest.MonkeyPatch, reuses: bool
) -> None:
    transfer = lmcache_driven_transfer
    backend = _SharedBackend() if reuses else FakeEventBackend()
    monkeypatch.setattr(transfer, "get_event_ipc_backend", lambda device: backend)
    monkeypatch.setattr(transfer, "DeviceHostFuncDispatcher", MagicMock())
    monkeypatch.setattr(transfer, "fd_channel_path", lambda port: "")
    build_ctx = MagicMock()
    build_ctx.mp_config.supported_transfer_mode = "lmcache_driven"

    module: Any = transfer.LMCacheDrivenTransferModule.create(build_ctx)
    try:
        advertised = [call.args[0] for call in build_ctx.add_experimental.mock_calls]
        assert advertised == ([REUSABLE_EVENT_HANDLES] if reuses else [])
    finally:
        module.close()


def test_server_without_event_ipc_advertises_nothing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def no_backend(device: object) -> object:
        raise RuntimeError("no event IPC")

    monkeypatch.setattr(lmcache_driven_transfer, "get_event_ipc_backend", no_backend)
    assert lmcache_driven_transfer._keeps_reusable_events() is False


def _worker_context(
    monkeypatch: pytest.MonkeyPatch, backend: object, experimental: object
) -> tuple[Any, MagicMock]:
    """A registered worker context over ``backend`` whose server answers
    ``get_experimental`` with ``experimental`` (an exception is raised)."""
    # First Party
    from lmcache.v1.client import worker_transfer

    monkeypatch.setattr(worker_transfer, "get_event_ipc_backend", lambda d: backend)
    monkeypatch.setattr(
        worker_transfer, "wrap_kv_caches", lambda kv_caches: list(kv_caches.values())
    )
    monkeypatch.setattr(
        worker_transfer,
        "kv_wrapper_fds_delivered",
        lambda wrappers, fd_channel_path, timeout: nullcontext(),
    )
    done: MessagingFuture[object] = MessagingFuture()
    done.set_result(True)
    features: MessagingFuture[object] = MessagingFuture()
    if isinstance(experimental, Exception):
        features.set_exception(experimental)
    else:
        features.set_result(experimental)
    client = MagicMock()
    client.register_kv_cache.return_value = done
    client.get_experimental.return_value = features
    context = worker_transfer.LMCacheDrivenTransferContext(1, client)
    context.register({"layer_0": torch.empty(1)}, "model", 1, 1, 1.0)
    return context, client


def test_worker_registration_owns_its_peer_backend(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    shared = _SharedBackend()
    context, _ = _worker_context(monkeypatch, shared, [REUSABLE_EVENT_HANDLES])
    assert context._event_backend is shared.views[0]

    # Heartbeat recovery registers again after a server restart.
    context.register({"layer_0": torch.empty(1)}, "model", 1, 1, 1.0)
    assert context._event_backend is shared.views[1]
    assert len(shared.views) == 2


@pytest.mark.parametrize(
    "experimental",
    [["transfer_query"], TimeoutError("no answer")],
    ids=["not-advertised", "no-answer"],
)
def test_worker_does_not_reuse_events_for_a_server_that_does_not_keep_them(
    monkeypatch: pytest.MonkeyPatch, experimental: object
) -> None:
    """Such a server opens every handle it gets, and rejects a reusable one."""
    shared = _SharedBackend()
    context, _ = _worker_context(monkeypatch, shared, experimental)
    assert context._event_backend is shared
    assert not shared.views


def test_worker_whose_backend_does_not_reuse_events_does_not_ask(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    plain = FakeEventBackend()
    context, client = _worker_context(monkeypatch, plain, [REUSABLE_EVENT_HANDLES])
    assert context._event_backend is plain
    client.get_experimental.assert_not_called()


@pytest.mark.parametrize("reply", ["no device work", "completion event", "failure"])
@pytest.mark.parametrize("submit", ["store", "store_q", "retrieve"])
def test_worker_lets_an_event_be_reused_when_its_transfer_has_completed(
    monkeypatch: pytest.MonkeyPatch, submit: str, reply: str
) -> None:
    shared = _SharedBackend()
    context, client = _worker_context(monkeypatch, shared, [REUSABLE_EVENT_HANDLES])
    response: MessagingFuture[tuple[bytes, object]] = MessagingFuture()
    getattr(client, submit).return_value = response
    event = ("local", 0)

    if submit == "store":
        future = context.submit_store("request", "key", {}, [[0]], event, 1)
    elif submit == "store_q":
        future = context.submit_q_store("request", "key", {}, [[0]], event, 1)
    else:
        future = context.submit_retrieve("request", "key", {}, [[0]], event, 1)

    ((reused, transfer_done),) = shared.views[0].reuse_after
    assert reused is event
    assert transfer_done() is False  # the server has not answered
    if reply == "no device work":
        response.set_result((b"", True))  # the server queued no wait
        assert transfer_done() is True
    elif reply == "completion event":
        # The server recorded its completion event behind its wait for the
        # engine's event: the wait is consumed when that event has completed.
        shared.completion_done = False
        response.set_result((b"completion-handle", True))
        assert transfer_done() is False
        shared.completion_done = True
        assert transfer_done() is True
    else:
        response.set_exception(RuntimeError("the server failed"))
        with pytest.raises(RuntimeError, match="the server failed"):
            transfer_done()  # the event is then never reused
        return
    assert future.query() is True
