# SPDX-License-Identifier: Apache-2.0
"""Public-API unit tests for LMCache MP vLLM adapters. The request client is
stubbed (see ``fake_adapter``); no GPU or live server needed. End-to-end
recovery: multiprocess ``workloads/common/restart-recovery.sh``."""

# Standard
from collections.abc import Iterator
from contextlib import nullcontext
from dataclasses import replace
from typing import Any, Callable, ClassVar, cast
from unittest.mock import MagicMock
import gc
import os
import queue
import threading
import time
import weakref

# Third Party
import pytest
import torch

# First Party
from lmcache.integration.vllm import vllm_multi_process_adapter as adapter_mod
from lmcache.integration.vllm.experimental.dispatcher import Dispatcher
from lmcache.integration.vllm.vllm_multi_process_adapter import (
    HeartbeatThread,
    LMCacheMPSchedulerAdapter,
    LMCacheMPWorkerAdapter,
    LoadStoreOp,
    ParallelStrategy,
    get_lmcache_chunk_size,
)
from lmcache.v1.client.worker_transfer import EngineDrivenTransferContext
from lmcache.v1.common.custom_types import (
    KVEventBatch,
    KVEventRecord,
    PrefetchStatus,
    RequestSnapshotEntry,
)
from lmcache.v1.common.group_view import EngineGroupInfo
from lmcache.v1.common.token_codec import pack_token_ids
from lmcache.v1.common.utils import CacheRemoveEvent, CacheStoreEvent
from lmcache.v1.platform.ipc_policy import (
    is_isolated_ipc,
    is_use_vmm_api,
    set_ipc_policy,
    set_isolated_ipc,
    set_use_vmm_api,
)
from lmcache.v1.transport.errors import MPServerUnavailableError
from lmcache.v1.transport.futures import MessagingFuture, MessagingStream
from lmcache.v1.transport.request_client import RequestClient

# Test helpers
from tests.v1.mp_scheduler_adapter_test_utils import (
    make_request_client,
    make_scheduler_adapter,
    ready_future,
)


class FakeRequestClient:
    """Request client double that records close calls."""

    def __init__(self, *_args, **_kwargs) -> None:
        self.closed = False

    def get_experimental(self):
        """Advertise no optional server capabilities."""
        future: MessagingFuture = MessagingFuture()
        future.set_result([])
        return future

    def close(self) -> None:
        """Record that the client was closed."""
        self.closed = True


def _parallel_strategy(
    *,
    vllm_worker_id: int = 0,
    tp_size: int = 1,
) -> ParallelStrategy:
    """Build a ``ParallelStrategy`` for a single-scheduler test setup.

    Args:
        vllm_worker_id: The worker's rank within its scheduler group.
        tp_size: The tensor parallel size.

    Returns:
        A ``ParallelStrategy`` whose world size covers ``vllm_worker_id``.
    """
    return ParallelStrategy(
        vllm_world_size=max(vllm_worker_id + 1, tp_size),
        vllm_worker_id=vllm_worker_id,
        tp_size=tp_size,
        pp_size=1,
        n_servers=1,
    )


def _event_adapter(
    fake_adapter: tuple,
    parallel_strategy: ParallelStrategy | None = None,
    extra_config: dict | None = None,
    n_servers: int = 1,
) -> tuple[LMCacheMPSchedulerAdapter, MagicMock, list[Callable]]:
    """Use cancellable streams at the stubbed network boundary."""
    _, client, _ = fake_adapter
    client.get_experimental.return_value.result.return_value = []
    senders = []
    ready = threading.Event()

    def subscribe(*args: object, **kwargs: object) -> MessagingStream[KVEventBatch]:
        inbox: queue.Queue = queue.Queue()
        processed: threading.Event | None = None

        def read(closed: threading.Event) -> KVEventBatch:
            nonlocal processed
            if processed is not None:
                processed.set()
            value, processed = inbox.get()
            if closed.is_set():
                raise StopIteration
            if isinstance(value, Exception):
                raise value
            return value

        def cancel() -> None:
            if processed is not None:
                processed.set()
            inbox.put((None, threading.Event()))

        def send(value: KVEventBatch | Exception) -> None:
            done = threading.Event()
            inbox.put((value, done))
            assert done.wait(5), "receiver did not process the pushed batch"

        senders.append(send)
        if len(senders) == n_servers:
            ready.set()
        return MessagingStream(read, cancel)

    client.subscribe_kv_events.side_effect = subscribe
    adapter = LMCacheMPSchedulerAdapter(
        server_urls=[f"tcp://127.0.0.1:{index}" for index in range(n_servers)],
        context=MagicMock(),
        model_name="test-model",
        vllm_block_size=16,
        parallel_strategy=parallel_strategy or _parallel_strategy(),
        extra_config=extra_config,
        enable_kv_events=True,
    )
    assert ready.wait(5)
    return adapter, client, senders


def _event_record(kind: str = "stored", chunk: bytes = b"chunk") -> KVEventRecord:
    return KVEventRecord(
        seq=1,
        kind=kind,
        medium="CPU",
        model_name="test-model",
        block_hashes=[chunk],
        parent_block_hash=None,
        token_ids=[1, 2] if kind == "stored" else [],
    )


def _complete_event_store(adapter: LMCacheMPWorkerAdapter) -> None:
    adapter.transfer_ctx = MagicMock()
    adapter.transfer_ctx.submit_store.return_value.query.return_value = True
    adapter.transfer_ctx.submit_store.return_value.result.return_value = True
    size = adapter.lmcache_tokens_per_chunk
    op = replace(_op([[0]]), token_bytes=pack_token_ids(range(size)), end=size)
    adapter.submit_store_request("own-store", op, None)
    adapter.get_finished({"own-store"})


class FakeCudaEvent:
    def ipc_handle(self) -> bytes:
        return b"fake-ipc-handle"


class FakeHeartbeatThread:
    """Test double mirroring ``HeartbeatThread``'s public surface.
    ``start()`` invokes class-level ``start_hook`` when set, otherwise
    simulates a successful first ping. Class state reset per test."""

    instances: ClassVar[list["FakeHeartbeatThread"]] = []
    start_hook: ClassVar[Callable[["FakeHeartbeatThread"], None] | None] = None

    def __init__(
        self,
        req_client: object = None,
        health_event: threading.Event | None = None,
        interval: float = 0.0,
        instance_id: int | None = None,
    ) -> None:
        self.req_client = req_client
        self.health_event = (
            health_event if health_event is not None else threading.Event()
        )
        self.interval = interval
        self.instance_id = instance_id
        # Snapshot of the health event at construction time: lets tests
        # assert the adapter starts the heartbeat healthy (event still set).
        self.health_event_set_at_init = self.health_event.is_set()
        self.recover_callback: Callable[[], bool] | None = None
        self.probe_callback: Callable[[], bool | None] | None = None
        # Ordered record of public calls ("register_recover_callback",
        # "start", "stop") for call-order assertions.
        self.calls: list[str] = []
        self.stop_requested = False
        FakeHeartbeatThread.instances.append(self)

    def register_recover_callback(self, callback: Callable[[], bool]) -> None:
        self.calls.append("register_recover_callback")
        self.recover_callback = callback

    def register_probe_callback(self, callback: Callable[[], bool | None]) -> None:
        self.probe_callback = callback

    def start(self) -> None:
        self.calls.append("start")
        hook = FakeHeartbeatThread.start_hook
        if hook is not None:
            hook(self)
        else:
            self.simulate_successful_ping()

    def stop(self, timeout: float = 5.0) -> None:
        self.calls.append("stop")
        self.stop_requested = True

    def simulate_successful_ping(self) -> None:
        """Mimic one successful heartbeat cycle: on the unhealthy->healthy
        edge the recover callback runs first, and the event is set only
        when the callback returns ``True``."""
        was_healthy = self.health_event.is_set()
        ok = True
        if not was_healthy and self.recover_callback is not None:
            ok = self.recover_callback()
        if ok:
            self.health_event.set()


def _make_worker_adapter(
    extra_config: dict[str, object] | None = None,
    parallel_strategy: ParallelStrategy | None = None,
) -> LMCacheMPWorkerAdapter:
    """Construct a worker adapter with the standard test arguments; the
    network boundary must already be patched (see ``fake_adapter``).
    ``extra_config`` forwards ``lmcache.mp.*`` overrides, and
    ``parallel_strategy`` overrides the default single-rank placement."""
    if parallel_strategy is None:
        parallel_strategy = ParallelStrategy(
            vllm_world_size=1,
            vllm_worker_id=0,
            tp_size=1,
            pp_size=1,
            n_servers=1,
        )
    return LMCacheMPWorkerAdapter(
        server_url="tcp://127.0.0.1:0",
        context=None,
        model_name="test-model",
        vllm_block_size=16,
        parallel_strategy=parallel_strategy,
        mq_timeout=5.0,
        extra_config=extra_config,
    )


def _make_scheduler_adapter(
    servers: list[str],
) -> tuple[LMCacheMPSchedulerAdapter, dict[str, MagicMock]]:
    """Build scheduler reset state around transport-neutral client mocks."""
    clients: dict[str, MagicMock] = {
        server: MagicMock(name=f"req_client[{server}]", spec=RequestClient)
        for server in servers
    }
    adapter = LMCacheMPSchedulerAdapter.__new__(LMCacheMPSchedulerAdapter)
    adapter._server_urls = servers
    adapter.req_clients = cast(dict[str, RequestClient], clients)
    adapter._mq_timeout = 5.0
    adapter._health_events = {}
    for server in servers:
        adapter._health_events[server] = threading.Event()
        adapter._health_events[server].set()
    return adapter, clients


def _op(block_ids: list[list[int]]) -> LoadStoreOp:
    """Build a minimal four-token ``LoadStoreOp`` over *block_ids*."""
    return LoadStoreOp(
        token_bytes=pack_token_ids([1, 2, 3, 4]), block_ids=block_ids, start=0, end=4
    )


@pytest.mark.parametrize(
    ("server_minimum", "client_minimum", "alignment", "expected"),
    [
        (256, None, 16, 256),
        (256, 128, 16, 256),
        (256, 512, 16, 512),
        (256, 500, 16, 512),
        (256, 300, 80, 320),
        (256, None, 80, 320),
    ],
)
def test_get_lmcache_chunk_size_resolves_client_effective_size(
    server_minimum: int,
    client_minimum: int | None,
    alignment: int,
    expected: int,
) -> None:
    client = MagicMock()
    client.get_chunk_size.return_value.result.return_value = server_minimum

    assert (
        get_lmcache_chunk_size(
            client,
            required_chunk_alignment=alignment,
            client_minimum_chunk_size=client_minimum,
        )
        == expected
    )

    client.get_chunk_size.assert_called_once_with()


def test_get_lmcache_chunk_size_rejects_non_positive_client_minimum() -> None:
    client = MagicMock()
    client.get_chunk_size.return_value.result.return_value = 256

    with pytest.raises(ValueError, match="client minimum chunk size"):
        get_lmcache_chunk_size(
            client,
            required_chunk_alignment=16,
            client_minimum_chunk_size=0,
        )

    client.get_chunk_size.assert_called_once_with()


def _patch_transfer_context_factory(
    monkeypatch: pytest.MonkeyPatch,
) -> list[MagicMock]:
    """Patch ``create_transfer_context`` to mint recorded MagicMocks,
    returning the list every created context is appended to."""
    contexts: list[MagicMock] = []

    def fake_create_transfer_context(
        kv_caches: dict[str, torch.Tensor],
        *,
        instance_id: int,
        req_client: RequestClient,
        mode: str,
        fd_channel_path: str,
        worker_set_id: str | None,
    ) -> MagicMock:
        del kv_caches, instance_id, req_client, mode, fd_channel_path, worker_set_id
        ctx = MagicMock(name=f"transfer_ctx_{len(contexts)}")
        contexts.append(ctx)
        return ctx

    monkeypatch.setattr(
        adapter_mod, "create_transfer_context", fake_create_transfer_context
    )
    return contexts


def _patch_request_client_factory(
    monkeypatch: pytest.MonkeyPatch,
    client: MagicMock | FakeRequestClient,
) -> None:
    """Make the transport-neutral factory return the supplied client double."""
    factory = MagicMock(name="request_client_factory")
    factory.create.return_value = client
    monkeypatch.setattr(adapter_mod, "RequestClientFactory", factory)


def _return_future_from_request_methods(
    client: MagicMock,
    future: MagicMock,
) -> None:
    """Configure every request method on a client mock with one future."""
    for name, method in RequestClient.__dict__.items():
        if not name.startswith("_") and name != "close" and callable(method):
            getattr(client, name).return_value = future


def _cuda_kv_caches() -> dict[str, Any]:
    """KV caches that route to the LMCache-driven transfer context."""
    fake_tensor = MagicMock()
    fake_tensor.device.type = "cuda"
    return {"layer.0": fake_tensor}


def _registered_adapter(
    fake_adapter: tuple, monkeypatch: pytest.MonkeyPatch
) -> tuple[LMCacheMPWorkerAdapter, list[MagicMock]]:
    """Register fake CUDA caches through recorded mock transfer contexts."""
    adapter, _req_client, _future = fake_adapter
    contexts = _patch_transfer_context_factory(monkeypatch)
    adapter.register_kv_caches(_cuda_kv_caches())
    return adapter, contexts


@pytest.fixture
def fake_adapter(monkeypatch):
    """Build an adapter with the network boundary stubbed. Returns
    ``(adapter, req_client, future)``; ``future.result()`` defaults to succeed.
    ``HeartbeatThread`` is replaced by ``FakeHeartbeatThread``."""
    req_client = MagicMock(name="req_client", spec=RequestClient)
    _patch_request_client_factory(monkeypatch, req_client)
    monkeypatch.setattr(adapter_mod, "get_lmcache_chunk_size", lambda *a, **kw: 256)

    future = MagicMock(name="future")
    future.result.return_value = None
    _return_future_from_request_methods(req_client, future)
    req_client.get_experimental.return_value = MagicMock()
    req_client.get_experimental.return_value.result.return_value = []

    FakeHeartbeatThread.instances.clear()
    FakeHeartbeatThread.start_hook = None
    monkeypatch.setattr(adapter_mod, "HeartbeatThread", FakeHeartbeatThread)

    # KV-cache wrapping pulls in CUDA IPC; bypass for unit tests.
    # First Party
    from lmcache.v1.client import worker_transfer

    monkeypatch.setattr(
        worker_transfer,
        "wrap_kv_caches",
        lambda kv: list(kv.values()),
    )
    monkeypatch.setattr(
        worker_transfer,
        "kv_wrapper_fds_delivered",
        lambda wrappers, fd_channel_path, timeout: nullcontext(),
    )
    # ``vllm_layout_hints`` returns a ``LayoutHints`` (TypedDict / dict at
    # runtime); stub it with an empty dict.
    monkeypatch.setattr(
        "lmcache.integration.vllm.utils.vllm_layout_hints",
        lambda: {},
    )

    adapter = _make_worker_adapter()
    req_client.reset_mock()
    return adapter, req_client, future


@pytest.fixture
def snapshot_scheduler(
    fake_adapter: tuple[LMCacheMPWorkerAdapter, MagicMock, MagicMock],
    monkeypatch: pytest.MonkeyPatch,
) -> Iterator[tuple[LMCacheMPSchedulerAdapter, dict[str, MagicMock]]]:
    """Construct a scheduler with independent mock clients for two servers."""
    clients = {url: MagicMock(spec=RequestClient) for url in ("server-a", "server-b")}
    for client in clients.values():
        client.report_request_snapshot.return_value.query.return_value = False
    monkeypatch.setattr(
        adapter_mod.RequestClientFactory,
        "create",
        lambda url, **kwargs: clients[url],
    )
    adapter = LMCacheMPSchedulerAdapter(
        server_urls=list(clients),
        context=MagicMock(),
        model_name="test-model",
        vllm_block_size=16,
        parallel_strategy=ParallelStrategy(
            vllm_world_size=2,
            vllm_worker_id=0,
            tp_size=2,
            pp_size=1,
            n_servers=2,
        ),
    )
    try:
        yield adapter, clients
    finally:
        adapter.shutdown()


def test_request_snapshots_do_not_wait_for_previous_reports(
    snapshot_scheduler: tuple[LMCacheMPSchedulerAdapter, dict[str, MagicMock]],
) -> None:
    """Send every step, including empty snapshots, without waiting for replies."""
    adapter, clients = snapshot_scheduler
    requests = (RequestSnapshotEntry("waiting", (1, 2, 3), -1, 1.0, "WAITING"),)
    adapter.report_request_snapshot(requests, "priority")
    first = clients["server-a"].report_request_snapshot.call_args.args[0]
    assert first.requests == requests
    assert first.model_name == "test-model"
    assert first.scheduling_policy == "priority"
    assert first.scheduler_id
    assert first.sequence > 0
    clients["server-b"].report_request_snapshot.assert_called_once_with(first)

    adapter.report_request_snapshot((), "priority")
    for client in clients.values():
        assert client.report_request_snapshot.call_count == 2
        future = client.report_request_snapshot.return_value
        future.result.assert_not_called()
        future.wait.assert_not_called()

    latest = clients["server-a"].report_request_snapshot.call_args.args[0]
    assert latest.requests == ()
    assert latest.scheduler_id == first.scheduler_id
    assert latest.sequence > first.sequence
    clients["server-b"].report_request_snapshot.assert_called_with(latest)


def test_request_snapshots_skip_unhealthy_servers(
    snapshot_scheduler: tuple[LMCacheMPSchedulerAdapter, dict[str, MagicMock]],
) -> None:
    """Snapshot reporting respects the adapter's existing health decision."""
    adapter, clients = snapshot_scheduler
    adapter.maybe_submit_lookup_request("lookup", list(range(256)))
    FakeHeartbeatThread.instances[0].health_event.clear()
    assert not adapter.is_healthy
    assert adapter.report_request_snapshot((), "fcfs") is False
    for client in clients.values():
        client.report_request_snapshot.assert_not_called()

    FakeHeartbeatThread.instances[0].health_event.set()
    assert adapter.is_healthy
    assert adapter.report_request_snapshot((), "fcfs") is True
    for client in clients.values():
        client.report_request_snapshot.assert_called_once()


def test_scheduler_reset_cache_clears_every_server_without_force(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Reset sends non-forced CLEAR to every server within one budget."""
    adapter, clients = _make_scheduler_adapter(["server-a", "server-b"])
    futures = {server: MagicMock(name=f"future[{server}]") for server in clients}
    for server, client in clients.items():
        client.clear.return_value = futures[server]
    monotonic_values = iter([100.0, 101.0, 106.0])
    monkeypatch.setattr(adapter_mod.time, "monotonic", lambda: next(monotonic_values))

    assert adapter.reset_cache() is True

    expected_timeouts = {"server-a": 4.0, "server-b": 0.0}
    for server, client in clients.items():
        client.clear.assert_called_once_with(force=False)
        futures[server].result.assert_called_once_with(
            timeout=expected_timeouts[server]
        )


def test_scheduler_reset_cache_keeps_lookups_in_flight(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A lookup submitted before a reset still resolves after it."""
    client = make_request_client(chunk_size=256)
    adapter = make_scheduler_adapter(monkeypatch, {"server-a": client}, 16)
    assert adapter.maybe_submit_lookup_request("req-1", list(range(512)))

    assert adapter.reset_cache() is True

    client.query_prefetch_status.return_value = ready_future(PrefetchStatus(512))
    client.lookup.return_value.set_result(None)
    assert adapter.check_lookup_result("req-1") == 512


@pytest.mark.parametrize(
    "error",
    [TimeoutError("server down"), RuntimeError("rpc failed")],
)
def test_scheduler_reset_cache_failure_preserves_server_health(
    error: Exception,
) -> None:
    """A best-effort CLEAR failure does not disable cache data operations."""
    adapter, clients = _make_scheduler_adapter(["server-a"])
    future = MagicMock(name="clear_future")
    future.result.side_effect = error
    clients["server-a"].clear.return_value = future

    assert adapter.reset_cache() is False
    assert adapter.is_healthy is True


def test_connector_reset_cache_forwards_with_active_requests() -> None:
    """Scheduler reset delegates without discarding active request trackers."""
    connector_mod = pytest.importorskip("lmcache.integration.vllm.lmcache_mp_connector")
    connector = connector_mod.LMCacheMPConnector.__new__(
        connector_mod.LMCacheMPConnector
    )
    tracker = MagicMock(name="request_tracker")
    connector._role = connector_mod.KVConnectorRole.SCHEDULER
    connector.scheduler_adapter = MagicMock(name="scheduler_adapter")
    connector.scheduler_adapter.reset_cache.return_value = True
    connector.request_trackers = {"req-1": tracker}

    assert connector.reset_cache() is True
    connector.scheduler_adapter.reset_cache.assert_called_once_with()
    assert connector.request_trackers == {"req-1": tracker}


def test_connector_reset_cache_is_noop_on_worker() -> None:
    """Worker-role connectors do not own scheduler cache reset."""
    connector_mod = pytest.importorskip("lmcache.integration.vllm.lmcache_mp_connector")
    connector = connector_mod.LMCacheMPConnector.__new__(
        connector_mod.LMCacheMPConnector
    )
    connector._role = connector_mod.KVConnectorRole.WORKER

    assert connector.reset_cache() is None


def test_scheduler_adapter_does_not_autostart(monkeypatch) -> None:
    """Scheduler adapter keeps connect-only behavior for MP server startup."""
    maybe_start = MagicMock(name="maybe_start_mp_server_from_url")
    wait_for_server = MagicMock(name="wait_for_mp_server_from_url")

    monkeypatch.setattr(adapter_mod, "maybe_start_mp_server_from_url", maybe_start)
    monkeypatch.setattr(adapter_mod, "wait_for_mp_server_from_url", wait_for_server)
    _patch_request_client_factory(monkeypatch, FakeRequestClient())
    monkeypatch.setattr(adapter_mod, "get_lmcache_chunk_size", lambda *a, **kw: 256)

    LMCacheMPSchedulerAdapter(
        server_urls=["tcp://localhost:5555"],
        context=None,
        model_name="test-model",
        vllm_block_size=16,
        parallel_strategy=_parallel_strategy(),
        extra_config={"lmcache.mp.autostart": True},
    )

    maybe_start.assert_not_called()
    wait_for_server.assert_not_called()


def test_scheduler_starts_one_heartbeat_per_server_on_first_lookup(monkeypatch) -> None:
    """The first lookup starts and retains every server heartbeat exactly once."""
    servers = ["tcp://server-a:5555", "tcp://server-b:5555"]
    clients: dict[str, MagicMock] = {
        server: MagicMock(name=f"req_client[{server}]", spec=RequestClient)
        for server in servers
    }
    for client in clients.values():
        client.lookup.return_value = MagicMock(name="lookup_future")

    monkeypatch.setattr(
        adapter_mod.RequestClientFactory,
        "create",
        lambda server_url, **_kwargs: clients[server_url],
    )
    monkeypatch.setattr(
        adapter_mod, "get_lmcache_chunk_size", lambda *_args, **_kwargs: 256
    )
    FakeHeartbeatThread.instances.clear()
    FakeHeartbeatThread.start_hook = None
    monkeypatch.setattr(adapter_mod, "HeartbeatThread", FakeHeartbeatThread)

    adapter = LMCacheMPSchedulerAdapter(
        server_urls=servers,
        context=None,
        model_name="test-model",
        vllm_block_size=16,
        parallel_strategy=ParallelStrategy(
            vllm_world_size=2,
            vllm_worker_id=0,
            tp_size=2,
            pp_size=1,
            n_servers=2,
        ),
    )

    assert FakeHeartbeatThread.instances == []
    adapter.maybe_submit_lookup_request("request-1", list(range(256)))

    assert len(FakeHeartbeatThread.instances) == len(servers)
    for heartbeat in FakeHeartbeatThread.instances:
        assert heartbeat.req_client in clients.values()
        assert heartbeat.calls == ["register_recover_callback", "start"]

    adapter.maybe_submit_lookup_request("request-1", list(range(256)))
    assert len(FakeHeartbeatThread.instances) == len(servers)

    adapter.shutdown()
    for client in clients.values():
        client.close.assert_called_once()
    for heartbeat in FakeHeartbeatThread.instances:
        assert heartbeat.calls == ["register_recover_callback", "start", "stop"]


def test_scheduler_recovery_keeps_mismatched_server_unhealthy(monkeypatch) -> None:
    server = "tcp://server-a:5555"
    client = MagicMock(name="req_client", spec=RequestClient)
    client.lookup.return_value = MagicMock(name="lookup_future")
    monkeypatch.setattr(
        adapter_mod.RequestClientFactory, "create", lambda *_args, **_kwargs: client
    )
    get_chunk_size = MagicMock(return_value=256)
    monkeypatch.setattr(adapter_mod, "get_lmcache_chunk_size", get_chunk_size)
    FakeHeartbeatThread.instances.clear()
    FakeHeartbeatThread.start_hook = None
    monkeypatch.setattr(adapter_mod, "HeartbeatThread", FakeHeartbeatThread)
    adapter = LMCacheMPSchedulerAdapter(
        server_urls=[server],
        context=None,
        model_name="test-model",
        vllm_block_size=16,
        parallel_strategy=_parallel_strategy(),
        required_chunk_alignment=32,
    )
    adapter.maybe_submit_lookup_request("request-1", list(range(256)))
    heartbeat = FakeHeartbeatThread.instances[0]

    get_chunk_size.return_value = 512
    heartbeat.health_event.clear()
    heartbeat.simulate_successful_ping()

    assert not adapter.is_healthy
    get_chunk_size.assert_called_with(
        client,
        timeout=adapter._mq_timeout,
        required_chunk_alignment=32,
        client_minimum_chunk_size=None,
    )


def test_worker_zero_autostarts_before_request_client(monkeypatch) -> None:
    """Actual worker 0 ensures the MP server is ready before the client connects."""
    events: list[str] = []
    launcher = MagicMock(name="launcher")

    def fake_maybe_start(**kwargs):
        events.append("maybe_start")
        assert kwargs["server_url"] == "tcp://localhost:5555"
        return launcher

    class RecordingRequestClient(FakeRequestClient):
        def __init__(self, *_args, **_kwargs) -> None:
            events.append("request_client")
            super().__init__(*_args, **_kwargs)

    monkeypatch.setattr(adapter_mod, "maybe_start_mp_server_from_url", fake_maybe_start)
    wait_for_server = MagicMock(name="wait_for_mp_server_from_url")
    monkeypatch.setattr(adapter_mod, "wait_for_mp_server_from_url", wait_for_server)
    monkeypatch.setattr(
        adapter_mod.RequestClientFactory, "create", RecordingRequestClient
    )
    monkeypatch.setattr(adapter_mod, "get_lmcache_chunk_size", lambda *a, **kw: 256)
    monkeypatch.setattr(adapter_mod, "get_experimental", lambda *a, **kw: set())

    LMCacheMPWorkerAdapter(
        server_url="tcp://localhost:5555",
        context=None,
        model_name="test-model",
        vllm_block_size=16,
        parallel_strategy=_parallel_strategy(vllm_worker_id=0),
        extra_config={"lmcache.mp.autostart": True},
    )

    assert events == ["maybe_start", "request_client"]
    wait_for_server.assert_not_called()
    launcher.shutdown.assert_not_called()


def test_nonzero_worker_waits_before_request_client(monkeypatch) -> None:
    """Nonzero vLLM worker ranks wait even when ``kv_worker_id`` is zero."""
    events: list[str] = []

    def fake_wait_for_server(**kwargs):
        events.append("wait_for_server")
        assert kwargs["server_url"] == "tcp://localhost:5555"

    class RecordingRequestClient(FakeRequestClient):
        def __init__(self, *_args, **_kwargs) -> None:
            events.append("request_client")
            super().__init__(*_args, **_kwargs)

    maybe_start = MagicMock(name="maybe_start_mp_server_from_url")
    monkeypatch.setattr(adapter_mod, "maybe_start_mp_server_from_url", maybe_start)
    monkeypatch.setattr(
        adapter_mod, "wait_for_mp_server_from_url", fake_wait_for_server
    )
    monkeypatch.setattr(
        adapter_mod.RequestClientFactory, "create", RecordingRequestClient
    )
    monkeypatch.setattr(adapter_mod, "get_lmcache_chunk_size", lambda *a, **kw: 256)
    monkeypatch.setattr(adapter_mod, "get_experimental", lambda *a, **kw: set())

    LMCacheMPWorkerAdapter(
        server_url="tcp://localhost:5555",
        context=None,
        model_name="test-model",
        vllm_block_size=16,
        # Rank 1 must wait rather than race rank 0 for server ownership.
        parallel_strategy=_parallel_strategy(vllm_worker_id=1, tp_size=2),
        extra_config={"lmcache.mp.autostart": True},
    )

    assert events == ["wait_for_server", "request_client"]
    maybe_start.assert_not_called()


def test_legacy_worker_adapter_does_not_autostart(monkeypatch) -> None:
    """Legacy positional callers stay connect-only without actual worker rank."""
    maybe_start = MagicMock(name="maybe_start_mp_server_from_url")
    wait_for_server = MagicMock(name="wait_for_mp_server_from_url")

    monkeypatch.setattr(adapter_mod, "maybe_start_mp_server_from_url", maybe_start)
    monkeypatch.setattr(adapter_mod, "wait_for_mp_server_from_url", wait_for_server)
    _patch_request_client_factory(monkeypatch, FakeRequestClient())
    monkeypatch.setattr(adapter_mod, "get_lmcache_chunk_size", lambda *a, **kw: 256)
    monkeypatch.setattr(adapter_mod, "get_experimental", lambda *a, **kw: set())

    LMCacheMPWorkerAdapter(
        "tcp://localhost:5555",
        None,
        "test-model",
        1,
        0,
        16,
        extra_config={"lmcache.mp.autostart": True},
    )

    maybe_start.assert_not_called()
    wait_for_server.assert_not_called()


def test_worker_adapter_does_not_shutdown_autostarted_server_on_init_failure(
    monkeypatch,
) -> None:
    """Worker init failure does not call the launcher's shutdown method."""
    launcher = MagicMock(name="launcher")
    fake_client = FakeRequestClient()

    monkeypatch.setattr(
        adapter_mod,
        "maybe_start_mp_server_from_url",
        MagicMock(return_value=launcher),
    )
    monkeypatch.setattr(
        adapter_mod,
        "wait_for_mp_server_from_url",
        MagicMock(name="wait_for_mp_server_from_url"),
    )
    _patch_request_client_factory(monkeypatch, fake_client)
    monkeypatch.setattr(
        adapter_mod,
        "get_lmcache_chunk_size",
        MagicMock(side_effect=TimeoutError),
    )

    with pytest.raises(ConnectionError, match="Cannot reach the LMCache MP server"):
        LMCacheMPWorkerAdapter(
            server_url="tcp://localhost:5555",
            context=None,
            model_name="test-model",
            vllm_block_size=16,
            parallel_strategy=_parallel_strategy(),
            extra_config={"lmcache.mp.autostart": True},
        )

    assert fake_client.closed
    launcher.shutdown.assert_not_called()


def test_register_kv_caches_updates_kv_caches_and_submits(fake_adapter):
    """Public register_kv_caches stores the dict and submits one request."""
    adapter, req_client, _ = fake_adapter
    fake_tensor = MagicMock()
    fake_tensor.device.type = "cuda"
    new_caches = {"layer.0": fake_tensor, "layer.1": fake_tensor}

    adapter.register_kv_caches(new_caches)

    assert adapter.kv_caches is new_caches
    req_client.register_kv_cache.assert_called_once()


def test_register_kv_caches_raises_connection_error_on_timeout(fake_adapter):
    """Public register_kv_caches surfaces ConnectionError on request timeout."""
    adapter, _send_mock, future = fake_adapter
    future.result.side_effect = TimeoutError("server down")

    with pytest.raises(ConnectionError, match="did not respond"):
        fake_tensor = MagicMock()
        fake_tensor.device.type = "cuda"
        adapter.register_kv_caches({"layer.0": fake_tensor})


def test_register_timeout_rolls_back_and_closes_unregistered_ctx(
    fake_adapter, monkeypatch
):
    """A failed re-registration closes the never-registered context and
    keeps the previous context current (the next successful recovery
    displaces and closes it through the normal path)."""
    adapter, _send_mock, future = fake_adapter
    contexts = _patch_transfer_context_factory(monkeypatch)

    fake_tensor = MagicMock()
    fake_tensor.device.type = "cuda"
    adapter.register_kv_caches({"layer.0": fake_tensor})  # contexts[0]
    assert adapter.transfer_ctx is contexts[0]

    # The factory mints mock contexts, so the timeout must come from the
    # next context's own register.
    def _create_timing_out_ctx(
        kv_caches: dict[str, torch.Tensor],
        *,
        instance_id: int,
        req_client: RequestClient,
        mode: str,
        fd_channel_path: str,
        worker_set_id: str | None,
    ) -> MagicMock:
        del kv_caches, instance_id, req_client, mode, fd_channel_path, worker_set_id
        ctx = MagicMock(name=f"transfer_ctx_{len(contexts)}")
        ctx.register.side_effect = TimeoutError("server down")
        contexts.append(ctx)
        return ctx

    monkeypatch.setattr(adapter_mod, "create_transfer_context", _create_timing_out_ctx)
    with pytest.raises(ConnectionError, match="did not respond"):
        adapter.register_kv_caches({"layer.0": fake_tensor})  # contexts[1]

    assert len(contexts) == 2
    # Old context stays current and open; the unregistered one is closed.
    assert adapter.transfer_ctx is contexts[0]
    contexts[0].close.assert_not_called()
    contexts[1].close.assert_called_once()


@pytest.mark.parametrize(
    "extra_config,expected_set_id",
    [
        ({}, "env-set"),
        ({"lmcache.mp.worker_set_id": "config-set"}, "config-set"),
        ({"lmcache.mp.worker_set_id": ""}, None),
    ],
)
def test_register_kv_caches_cpu_submits_engine_driven_context_registration(
    fake_adapter, monkeypatch, extra_config, expected_set_id
):
    """CPU-only capability fallback registers without requiring an event."""
    _, req_client, _ = fake_adapter
    monkeypatch.setenv("LMCACHE_WORKER_SET_ID", "env-set")
    adapter = _make_worker_adapter(extra_config=extra_config)
    monkeypatch.setattr(
        "lmcache.v1.client.worker_transfer._supports_async_primitives",
        lambda: False,
    )
    monkeypatch.setattr(
        "lmcache.integration.vllm.utils.vllm_layout_hints",
        lambda: {},
        raising=False,
    )
    cpu_kv = {"layer.0": torch.randn(2, 8, 4, 2, 8)}

    adapter.register_kv_caches(cpu_kv)

    assert adapter.kv_caches is cpu_kv
    req_client.register_kv_cache_engine_driven_context.assert_called_once()
    (payload,) = req_client.register_kv_cache_engine_driven_context.call_args.args
    assert payload.worker_set_id == expected_set_id
    assert adapter.create_recorded_event() is None


def test_worker_set_id_requires_a_string(fake_adapter):
    with pytest.raises(ValueError, match="lmcache.mp.worker_set_id must be a string"):
        _make_worker_adapter(extra_config={"lmcache.mp.worker_set_id": 42})


def test_register_kv_caches_tuple_caches_use_engine_driven_context(
    fake_adapter, monkeypatch
):
    """CPU-only tuple caches register without requiring an IPC event."""
    adapter, req_client, _ = fake_adapter
    monkeypatch.setattr(
        "lmcache.v1.client.worker_transfer._supports_async_primitives",
        lambda: False,
    )
    monkeypatch.setattr(
        "lmcache.integration.vllm.utils.vllm_layout_hints",
        lambda: {},
        raising=False,
    )
    # NL_X_TWO_X_NB_BS_NH_HS layout: [NB, BS, NH, HS] per plane.
    k = torch.randn(2, 8, 4, 8)
    v = torch.randn(2, 8, 4, 8)
    tuple_kv = {"layer.0": (k, v), "layer.1": (k, v)}

    adapter.register_kv_caches(tuple_kv)

    assert adapter.kv_caches is tuple_kv
    req_client.register_kv_cache_engine_driven_context.assert_called_once()
    assert adapter.create_recorded_event() is None


def test_submit_store_request_tracks_returned_future(fake_adapter, monkeypatch):
    """submit_store_request stores the returned future in store_futures."""
    adapter, _send_mock, _ = fake_adapter
    monkeypatch.setattr(adapter, "_ensure_heartbeat_started", lambda: None)
    fake_tensor = MagicMock()
    fake_tensor.device.type = "cuda"
    adapter.kv_caches = {"layer.0": fake_tensor}
    transfer_ctx = MagicMock()
    fake_future = MagicMock()
    transfer_ctx.submit_store.return_value = fake_future
    adapter.transfer_ctx = transfer_ctx
    op = LoadStoreOp(
        token_bytes=pack_token_ids([1, 2, 3, 4]), block_ids=[[0]], start=0, end=4
    )

    adapter.submit_store_request(
        "req-1",
        op,
        event=MagicMock(),
        request_configs={"lmcache.skip_save": True},
    )

    assert transfer_ctx.submit_store.called
    assert transfer_ctx.submit_store.call_args.kwargs == {}
    assert transfer_ctx.submit_store.call_args.args[1].request_configs == {
        "lmcache.skip_save": True
    }
    assert transfer_ctx.submit_store.call_args.args[3] == [[0]]
    assert adapter.store_futures["req-1"] is fake_future


def test_submit_store_request_expands_block_ids_to_views(fake_adapter, monkeypatch):
    adapter, _send_mock, _ = fake_adapter
    monkeypatch.setattr(adapter, "_ensure_heartbeat_started", lambda: None)
    fake_tensor = MagicMock()
    fake_tensor.device.type = "cuda"
    adapter.kv_caches = {"layer.0": fake_tensor}
    adapter.engine_group_infos = [
        EngineGroupInfo(0, (0, 2)),
        EngineGroupInfo(0, (4,)),
        EngineGroupInfo(1, (1, 3)),
    ]
    transfer_ctx = MagicMock()
    fake_future = MagicMock()
    transfer_ctx.submit_store.return_value = fake_future
    adapter.transfer_ctx = transfer_ctx
    op = LoadStoreOp(
        token_bytes=pack_token_ids([1, 2, 3, 4]),
        block_ids=[[0, 1], [10, 11]],
        start=0,
        end=4,
    )

    adapter.submit_store_request("req-1", op, event=MagicMock())

    assert transfer_ctx.submit_store.call_args.args[3] == [
        [0, 1],
        [0, 1],
        [10, 11],
    ]


@pytest.mark.parametrize("store_result", [True, False, None])
def test_lazy_store_preserves_completion_and_failure_reporting(
    fake_adapter,
    store_result: bool | None,
) -> None:
    """Every lazy store reports completion and unsuccessful stores report failure."""
    adapter = _make_worker_adapter(extra_config={"lmcache.mp.lazy_offload": True})
    try:
        adapter.transfer_ctx = MagicMock()
        future = adapter.transfer_ctx.submit_store.return_value
        future.query.return_value = True
        future.result.return_value = store_result
        chunk_size = adapter.lmcache_tokens_per_chunk
        op = LoadStoreOp(
            token_bytes=pack_token_ids(range(chunk_size)),
            block_ids=[[0]],
            start=0,
            end=chunk_size,
        )
        adapter.submit_store_request("req-1", op, event=None)
        if store_result is None:
            # Lose server health while the store is pending.
            FakeHeartbeatThread.instances[-1].health_event.clear()

        adapter.get_finished_with_lazy_offload()

        assert adapter.get_completed_store_requests() == {"req-1": 1}
        assert adapter.get_completed_store_requests() is None
        assert adapter.get_failed_store_requests() == (
            None if store_result else {"req-1"}
        )
        assert adapter.get_failed_store_requests() is None
    finally:
        adapter.shutdown()


def test_submit_retrieve_request_tracks_returned_future(fake_adapter, monkeypatch):
    """submit_retrieve_request stores returned future and block IDs."""
    adapter, _send_mock, _ = fake_adapter
    monkeypatch.setattr(adapter, "_ensure_heartbeat_started", lambda: None)
    fake_tensor = MagicMock()
    fake_tensor.device.type = "cuda"
    adapter.kv_caches = {"layer.0": fake_tensor}
    transfer_ctx = MagicMock()
    fake_future = MagicMock()
    transfer_ctx.submit_retrieve.return_value = fake_future
    adapter.transfer_ctx = transfer_ctx
    op = LoadStoreOp(
        token_bytes=pack_token_ids([1, 2, 3, 4]),
        block_ids=[[0]],
        start=0,
        end=4,
        skip_first_n_tokens=1,
    )

    adapter.submit_retrieve_request(
        "req-1",
        op,
        event=MagicMock(),
        request_configs={"lmcache.skip_save": True},
    )

    assert transfer_ctx.submit_retrieve.called
    assert transfer_ctx.submit_retrieve.call_args.kwargs == {"skip_first_n_tokens": 1}
    assert transfer_ctx.submit_retrieve.call_args.args[1].request_configs == {
        "lmcache.skip_save": True
    }
    assert transfer_ctx.submit_retrieve.call_args.args[3] == [[0]]
    assert adapter.retrieve_futures["req-1"] == (fake_future, [0])


@pytest.mark.parametrize(
    "method_name",
    ["batched_submit_store_requests", "batched_submit_retrieve_requests"],
)
def test_batched_submit_rejects_mismatched_parallel_lists(
    fake_adapter, method_name: str
) -> None:
    adapter, _send_mock, _future = fake_adapter
    method = getattr(adapter, method_name)

    with pytest.raises(ValueError, match="must have the same length"):
        method(["req-1"], [], MagicMock())

    with pytest.raises(ValueError, match="must have the same length"):
        method(
            ["req-1"],
            [_op([[0]])],
            MagicMock(),
            request_configs_list=[],
        )


def test_load_store_op_accepts_per_group_block_ids():
    op = LoadStoreOp(
        token_bytes=pack_token_ids([1, 2, 3, 4]),
        block_ids=[[0, 1], [10, 11]],
        start=0,
        end=4,
    )

    assert op.block_ids == [[0, 1], [10, 11]]
    assert op.flat_block_ids == [0, 1, 10, 11]


@pytest.fixture
def restore_isolated_ipc():
    """Restore the process-global isolated-IPC switch after the test."""
    previous = is_isolated_ipc()
    yield
    set_isolated_ipc(previous)


@pytest.mark.parametrize(
    "raw,expected",
    [(False, False), (True, True), ("false", False), ("true", True)],
)
def test_isolated_ipc_extra_config_sets_process_switch(
    fake_adapter, restore_isolated_ipc, raw, expected
):
    """The lmcache.mp.isolated_ipc key drives the process-global switch,
    accepting both JSON booleans and their string spellings."""
    _make_worker_adapter(extra_config={"lmcache.mp.isolated_ipc": raw})
    assert is_isolated_ipc() is expected


def test_isolated_ipc_untouched_without_extra_config(
    fake_adapter, restore_isolated_ipc
):
    """Legacy callers passing no extra_config leave the process switch alone."""
    set_isolated_ipc(True)
    _make_worker_adapter(extra_config=None)
    assert is_isolated_ipc() is True


def test_isolated_ipc_is_set_before_transfer_context_creation(
    fake_adapter, restore_isolated_ipc, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Backend selection sees isolated IPC before transfer registration."""
    calls: list[tuple[str, bool, bool | str | None]] = []
    original_set_ipc_policy = adapter_mod.set_ipc_policy

    def record_ipc_policy(
        *,
        isolated_ipc: bool | None = None,
        use_vmm_api: bool | None = None,
    ) -> None:
        original_set_ipc_policy(
            isolated_ipc=isolated_ipc,
            use_vmm_api=use_vmm_api,
        )
        calls.append(("set_ipc_policy", is_isolated_ipc(), use_vmm_api))

    transfer_ctx = MagicMock(name="transfer_ctx")

    def create_context(
        _kv_caches: dict[str, torch.Tensor],
        *,
        instance_id: int,
        req_client: RequestClient,
        mode: str | None,
        fd_channel_path: str,
        worker_set_id: str | None,
    ) -> MagicMock:
        del instance_id, req_client, fd_channel_path, worker_set_id
        calls.append(("create_transfer_context", is_isolated_ipc(), mode))
        return transfer_ctx

    monkeypatch.setattr(adapter_mod, "set_ipc_policy", record_ipc_policy)
    monkeypatch.setattr(adapter_mod, "create_transfer_context", create_context)

    set_ipc_policy(isolated_ipc=False, use_vmm_api=False)
    adapter = _make_worker_adapter(extra_config={"lmcache.mp.isolated_ipc": True})
    adapter.register_kv_caches({"layer.0": torch.zeros(1)})

    assert calls == [
        ("set_ipc_policy", True, False),
        ("create_transfer_context", True, None),
    ]
    transfer_ctx.register.assert_called_once()


@pytest.fixture
def restore_use_vmm_api():
    """Restore the process-global VMM-API switch after the test."""
    previous = is_use_vmm_api()
    yield
    set_use_vmm_api(previous)


@pytest.mark.parametrize(
    "raw,expected",
    [(False, False), (True, True), ("false", False), ("true", True)],
)
def test_use_vmm_api_extra_config_sets_process_switch(
    fake_adapter, restore_use_vmm_api, raw, expected
):
    """The lmcache.mp.use_vmm_api key drives the process-global switch,
    accepting both JSON booleans and their string spellings."""
    _make_worker_adapter(extra_config={"lmcache.mp.use_vmm_api": raw})
    assert is_use_vmm_api() is expected


def test_create_recorded_event_delegates_to_transfer_context(fake_adapter, monkeypatch):
    """The active transfer context owns ordering-event creation."""
    adapter, _send_mock, _future = fake_adapter
    contexts = _patch_transfer_context_factory(monkeypatch)
    kv = torch.zeros(1)

    created_event = MagicMock(name="event")
    adapter.register_kv_caches({"layer.0": kv})
    context = contexts[0]
    context.create_recorded_event.return_value = created_event
    event = adapter.create_recorded_event()
    adapter.create_recorded_event()

    assert event is created_event
    assert context.create_recorded_event.call_count == 2


def test_create_recorded_event_before_registration_raises(fake_adapter):
    adapter, _send_mock, _future = fake_adapter
    with pytest.raises(RuntimeError, match="register_kv_caches"):
        adapter.create_recorded_event()


def test_create_recorded_event_skips_unregistered_recovery_context(fake_adapter):
    """Degraded-mode forwards must not touch a context still registering."""
    adapter, _send_mock, _future = fake_adapter
    recovery_context = MagicMock()
    adapter.transfer_ctx = recovery_context
    adapter._health_event.clear()

    assert adapter.create_recorded_event() is None
    recovery_context.create_recorded_event.assert_not_called()


def test_none_event_is_not_retained(fake_adapter, monkeypatch):
    """Synchronous engine-driven requests do not retain a placeholder event."""
    adapter, _send_mock, _future = fake_adapter
    monkeypatch.setattr(adapter, "_ensure_heartbeat_started", lambda: None)
    transfer_ctx = MagicMock()
    transfer_ctx.submit_store.return_value = MagicMock()
    transfer_ctx.submit_retrieve.return_value = MagicMock()
    adapter.transfer_ctx = transfer_ctx

    adapter.submit_store_request("store", _op([[0]]), None)
    adapter.submit_retrieve_request("retrieve", _op([[1]]), None)

    assert "store" not in adapter.store_events
    assert "retrieve" not in adapter.retrieve_events


def test_store_keeps_event_until_future_finishes(fake_adapter):
    """Store requests keep the exported CUDA event alive while pending."""
    adapter, _send_mock, _future = fake_adapter
    cuda_future = MagicMock(name="cuda_future")
    cuda_future.query.return_value = False
    transfer_ctx = MagicMock()
    transfer_ctx.submit_store.return_value = cuda_future
    adapter.transfer_ctx = transfer_ctx

    event = FakeCudaEvent()
    event_ref = weakref.ref(event)
    op = LoadStoreOp(
        token_bytes=pack_token_ids([1, 2]), block_ids=[[7]], start=0, end=2
    )

    adapter.submit_store_request("req-1", op, event)
    del event
    gc.collect()
    assert event_ref() is not None

    cuda_future.query.return_value = True
    cuda_future.result.return_value = True
    finished_stores, finished_retrieves = adapter.get_finished({"req-1"})

    assert finished_stores == {"req-1"}
    assert finished_retrieves == set()
    assert "req-1" not in adapter.store_events
    transfer_ctx.reset_mock()
    gc.collect()
    assert event_ref() is None


def test_retrieve_keeps_event_until_future_finishes(fake_adapter):
    """Retrieve requests keep the exported CUDA event alive while pending."""
    adapter, _send_mock, _future = fake_adapter
    cuda_future = MagicMock(name="cuda_future")
    cuda_future.query.return_value = False
    transfer_ctx = MagicMock()
    transfer_ctx.submit_retrieve.return_value = cuda_future
    adapter.transfer_ctx = transfer_ctx

    event = FakeCudaEvent()
    event_ref = weakref.ref(event)
    op = LoadStoreOp(
        token_bytes=pack_token_ids([1, 2]), block_ids=[[7]], start=0, end=2
    )

    adapter.submit_retrieve_request("req-1", op, event)
    del event
    gc.collect()
    assert event_ref() is not None

    cuda_future.query.return_value = True
    cuda_future.result.return_value = True
    finished_stores, finished_retrieves = adapter.get_finished(set())

    assert finished_stores == set()
    assert finished_retrieves == {"req-1"}
    assert "req-1" not in adapter.retrieve_events
    transfer_ctx.reset_mock()
    gc.collect()
    assert event_ref() is None


@pytest.mark.parametrize("lazy_offload", [False, True])
def test_failed_retrieve_marks_blocks_for_recompute(
    fake_adapter,
    lazy_offload: bool,
) -> None:
    """A terminal False retrieve never exposes unloaded KV to vLLM."""
    adapter, _send_mock, _future = fake_adapter
    adapter.lazy_offload = lazy_offload
    retrieve_future = MagicMock(name="retrieve_future")
    retrieve_future.query.return_value = True
    retrieve_future.result.return_value = False
    adapter.retrieve_futures["req-1"] = (retrieve_future, [7, 8])

    if lazy_offload:
        finished_stores, finished_retrieves = adapter.get_finished_with_lazy_offload()
        assert finished_stores is None
    else:
        finished_stores, finished_retrieves = adapter.get_finished(set())
        assert finished_stores == set()

    assert finished_retrieves == {"req-1"}
    assert adapter.get_block_ids_with_load_errors() == {7, 8}
    assert "req-1" not in adapter.retrieve_futures


@pytest.mark.parametrize("lazy_offload", [False, True])
@pytest.mark.parametrize("failure", ["failed", "pending_when_unhealthy", "dropped"])
def test_failed_receive_request_ids(
    fake_adapter, lazy_offload: bool, failure: str
) -> None:
    """Every failed receive is reported once with its completion, then drained."""
    adapter, _, _ = fake_adapter
    adapter.lazy_offload = lazy_offload
    adapter.transfer_ctx = MagicMock()
    future = adapter.transfer_ctx.submit_retrieve.return_value
    future.query.return_value = failure == "failed"
    future.result.return_value = False
    if failure == "dropped":
        FakeHeartbeatThread.start_hook = lambda hb: hb.health_event.clear()
    adapter.submit_retrieve_request("req-1", _op([[7, 8]]), None)
    if failure == "pending_when_unhealthy":
        FakeHeartbeatThread.instances[0].health_event.clear()
    poll = (
        adapter.get_finished_with_lazy_offload
        if lazy_offload
        else lambda: adapter.get_finished(set())
    )
    assert poll()[1] == {"req-1"}
    assert adapter.get_failed_request_ids() == {"req-1"}
    assert adapter.get_block_ids_with_load_errors() == set()
    assert not poll()[1]
    assert adapter.get_failed_request_ids() == set()


@pytest.mark.parametrize("unhealthy", [False, True])
def test_failed_retrieve_does_not_report_skipped_prefix_blocks(
    fake_adapter, unhealthy: bool
) -> None:
    adapter, _, _ = fake_adapter
    adapter.transfer_ctx = MagicMock()
    future = adapter.transfer_ctx.submit_retrieve.return_value
    future.query.return_value = True
    future.result.return_value = False
    if unhealthy:
        FakeHeartbeatThread.start_hook = lambda hb: hb.health_event.clear()
    op = LoadStoreOp(
        token_bytes=pack_token_ids(list(range(64))),
        block_ids=[[3, 4, 5, 6]],
        start=0,
        end=64,
        skip_first_n_tokens=32,
    )

    adapter.submit_retrieve_request("req-1", op, None)

    assert adapter.get_finished(set())[1] == {"req-1"}
    assert adapter.get_block_ids_with_load_errors() == {5, 6}


def test_failed_full_retrieve_is_recomputed_instead_of_retried_remotely() -> None:
    """A failed full async load must not re-enter remote wait forever."""
    pytest.importorskip("vllm")

    # Third Party
    from vllm.v1.request import RequestStatus

    # First Party
    from lmcache.integration.vllm.lmcache_mp_connector import LMCacheMPConnector
    from lmcache.integration.vllm.lmcache_mp_metadata import (
        LMCacheMPRequestState,
        LMCacheMPRequestTracker,
    )

    class _Request:
        def __init__(self) -> None:
            self.request_id = "req-1"
            self.status = RequestStatus.WAITING
            self.num_computed_tokens = 0
            self.num_preemptions = 0
            self.cache_salt = ""
            self.lora_request = None
            self.prompt_token_ids = [1, 2, 3, 4]
            self.num_prompt_tokens = 4
            self.all_token_ids = [1, 2, 3, 4]
            self.mm_features: list[object] = []

    request = _Request()
    tracker = LMCacheMPRequestTracker(request)  # type: ignore[arg-type]
    tracker.state = LMCacheMPRequestState.READY
    tracker.num_lmcache_hit_tokens = 4
    tracker.num_stored_tokens = 4
    tracker.allocated_block_ids = {0: [7]}

    connector = LMCacheMPConnector.__new__(LMCacheMPConnector)
    connector.request_trackers = {request.request_id: tracker}
    connector.scheduler_adapter = MagicMock(name="scheduler_adapter")

    matched_tokens, load_async = connector.get_num_new_matched_tokens(
        request,
        num_computed_tokens=0,  # type: ignore[arg-type]
    )
    second_result = connector.get_num_new_matched_tokens(
        request,
        num_computed_tokens=0,  # type: ignore[arg-type]
    )

    assert (matched_tokens, load_async) == (0, False)
    assert second_result == (0, False)
    connector.scheduler_adapter.maybe_submit_lookup_request.assert_not_called()
    connector.scheduler_adapter.free_lookup_locks.assert_not_called()
    connector.scheduler_adapter.cleanup_lookup_result.assert_called_once_with("req-1")
    assert tracker.state == LMCacheMPRequestState.BYPASS_LMCACHE
    assert tracker.allocated_block_ids == {}
    assert tracker.num_stored_tokens == 0
    assert tracker.num_vllm_hit_tokens == 0
    assert tracker.num_lmcache_hit_tokens == 0

    blocks = MagicMock()
    blocks.get_block_ids.return_value = ([7],)
    connector.update_state_after_alloc(request, blocks, num_external_tokens=0)
    assert tracker.state == LMCacheMPRequestState.READY


def test_instance_id_is_uuid_derived_63_bit_int(fake_adapter) -> None:
    """instance_id is a 63-bit int, not the PID, and unique per adapter."""
    adapter, _send_mock, _ = fake_adapter

    assert isinstance(adapter.instance_id, int)
    assert not isinstance(adapter.instance_id, bool)
    assert 0 <= adapter.instance_id < 2**63
    assert adapter.instance_id != os.getpid()

    other = _make_worker_adapter()
    assert other.instance_id != adapter.instance_id


def test_instance_id_logged_at_info_on_construction(fake_adapter, monkeypatch) -> None:
    """The constructor logs instance_id at INFO for correlating server-side
    reap warnings. The module logger does not propagate (``propagate=False``),
    so the test spies on it directly instead of using ``caplog``."""
    _adapter, _send_mock, _ = fake_adapter
    messages: list[str] = []

    def spy_info(msg: object, *args: object, **kwargs: object) -> None:
        messages.append(str(msg) % args if args else str(msg))

    monkeypatch.setattr(adapter_mod.logger, "info", spy_info)

    adapter = _make_worker_adapter()

    assert any(str(adapter.instance_id) in msg for msg in messages)


def test_heartbeat_lazy_start_wires_callback_before_start(fake_adapter) -> None:
    """The lazy create path starts the heartbeat healthy (no pessimistic
    clear) and wires the recover callback before ``start()``; the first
    store is not gated. Idempotent on re-entry (no second thread)."""
    adapter, _send_mock, _ = fake_adapter
    adapter.transfer_ctx = MagicMock()
    assert adapter.is_healthy  # the constructor leaves the event set

    adapter.submit_store_request("req-1", _op([[0]]), MagicMock())

    assert len(FakeHeartbeatThread.instances) == 1
    heartbeat = FakeHeartbeatThread.instances[0]
    # Started healthy: the event was NOT cleared before construction, so
    # the first store is not dropped.
    assert heartbeat.health_event_set_at_init is True
    # The recover callback is wired before start() (for genuine recovery).
    assert heartbeat.calls == ["register_recover_callback", "start"]
    assert adapter.is_healthy
    assert adapter.transfer_ctx.submit_store.call_count == 1

    # Re-entry is idempotent: no new thread.
    adapter.submit_store_request("req-2", _op([[1]]), MagicMock())
    assert len(FakeHeartbeatThread.instances) == 1
    assert adapter.transfer_ctx.submit_store.call_count == 2


@pytest.mark.parametrize("engine_driven", [False, True])
def test_worker_probes_selected_registration_and_skips_released_kv(
    fake_adapter, monkeypatch: pytest.MonkeyPatch, engine_driven: bool
) -> None:
    """Active KV is checked directly and sleep uses ordinary PING."""
    adapter, contexts = _registered_adapter(fake_adapter, monkeypatch)
    client = fake_adapter[1]
    client.get_experimental.return_value.result.side_effect = TimeoutError(
        "capability discovery timed out"
    )
    if engine_driven:
        adapter.transfer_ctx = MagicMock(spec=EngineDrivenTransferContext)
    adapter.submit_store_request("start-probe", _op([[0]]), None)
    probe = FakeHeartbeatThread.instances[0].probe_callback
    assert probe is not None
    client.ping_registered.return_value.result.return_value = True
    assert probe() is True
    client.get_experimental.assert_not_called()
    client.ping_registered.reset_mock()

    client.ping_registered.return_value.result.return_value = False
    assert probe() is False
    expected_type = (
        "register_kv_cache_engine_driven_context"
        if engine_driven
        else "register_kv_cache"
    )
    client.ping_registered.assert_called_once_with(adapter.instance_id, expected_type)
    client.ping_registered.reset_mock()

    adapter.unregister_kv_caches()
    client.ping.return_value.result.return_value = True
    assert probe() is True
    client.ping_registered.assert_not_called()
    client.ping.assert_called_once_with(adapter.instance_id)


def test_worker_rebuilds_context_when_registration_is_missing(
    fake_adapter, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The real heartbeat must recover a healthy worker whose entry was reaped."""
    adapter, contexts = _registered_adapter(fake_adapter, monkeypatch)
    client = fake_adapter[1]
    client.ping_registered.return_value.result.return_value = False
    old = contexts[0]
    replacement = MagicMock()

    def register(*args, **kwargs) -> None:
        assert not adapter.is_healthy
        client.ping_registered.return_value.result.return_value = True

    replacement.register.side_effect = register
    monkeypatch.setattr(
        adapter_mod, "create_transfer_context", lambda *a, **k: replacement
    )
    threads: list[HeartbeatThread] = []

    def heartbeat_factory(**kwargs) -> HeartbeatThread:
        kwargs["interval"] = 0.01
        heartbeat = HeartbeatThread(**kwargs)
        threads.append(heartbeat)
        return heartbeat

    monkeypatch.setattr(adapter_mod, "HeartbeatThread", heartbeat_factory)
    try:
        adapter.submit_store_request("start-recovery", _op([[0]]), None)
        deadline = time.monotonic() + 5
        while threads[0].total_runs == 0 and time.monotonic() < deadline:
            time.sleep(0.001)
        assert threads[0].total_runs > 0
        assert adapter.is_healthy
        assert adapter.transfer_ctx is replacement
        old.close.assert_called_once()
        replacement.register.assert_called_once()
    finally:
        adapter.shutdown()


@pytest.mark.parametrize("probes", [(None, True), (True, True)])
def test_warmup_heartbeat_does_not_reregister_a_live_registration(
    fake_adapter, monkeypatch: pytest.MonkeyPatch, probes: tuple[bool | None, bool]
) -> None:
    """Pings that warmup delays must not export KV memory again."""
    adapter, contexts = _registered_adapter(fake_adapter, monkeypatch)
    monkeypatch.setattr(adapter_mod, "HeartbeatThread", HeartbeatThread)
    results = iter(probes)
    monkeypatch.setattr(
        adapter_mod, "probe_worker_registration", lambda *a, **k: next(results)
    )
    monkeypatch.setattr(HeartbeatThread, "start", lambda self: None)
    adapter.start_heartbeat(warming_up=True)
    heartbeat = adapter._heartbeat
    assert heartbeat is not None

    heartbeat._execute()
    assert adapter.is_healthy is (probes[0] is True)
    heartbeat._execute()
    assert adapter.is_healthy
    assert len(contexts) == 1


def test_warmup_heartbeat_leaves_a_lost_registration_to_the_first_transfer(
    fake_adapter, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A worker reaped in warmup recomputes its first load, then recovers."""
    adapter, contexts = _registered_adapter(fake_adapter, monkeypatch)
    client = fake_adapter[1]
    client.ping_registered.return_value.result.side_effect = lambda **kw: (
        len(contexts) > 1
    )
    monkeypatch.setattr(adapter_mod, "HeartbeatThread", HeartbeatThread)
    adapter.start_heartbeat(warming_up=True)
    heartbeat = adapter._heartbeat
    assert heartbeat is not None
    try:
        deadline = time.monotonic() + 5
        while heartbeat.total_runs == 0 and time.monotonic() < deadline:
            time.sleep(0.001)
        assert not adapter.is_healthy
        assert len(contexts) == 1

        # The default interval is 10 s: recovery within 5 s needs the wake.
        adapter.submit_retrieve_request("first", _op([[0]]), None)
        contexts[0].submit_retrieve.assert_not_called()
        assert adapter._health_event.wait(timeout=5)
        assert len(contexts) == 2
        adapter.submit_retrieve_request("second", _op([[0]]), None)
        contexts[1].submit_retrieve.assert_called_once()
    finally:
        adapter.shutdown()


def test_heartbeat_first_ping_runs_callback_before_setting_event() -> None:
    """Real HeartbeatThread: started with the health event cleared, the
    first successful ping invokes the recover callback while the event
    is still cleared, then sets the event."""
    req_client = MagicMock(name="req_client")
    req_client.ping.return_value.result.return_value = True
    health_event = threading.Event()  # cleared: pessimistic start state
    heartbeat = HeartbeatThread(
        req_client=req_client,
        health_event=health_event,
        interval=60.0,
    )
    event_state_during_callback: list[bool] = []

    def recover() -> bool:
        event_state_during_callback.append(health_event.is_set())
        return True

    heartbeat.register_recover_callback(recover)
    try:
        heartbeat.start()
        assert health_event.wait(timeout=10.0)
    finally:
        heartbeat.stop(timeout=10.0)

    assert event_state_during_callback == [False]


def test_dropped_retrieve_reported_once_via_unhealthy_get_finished(
    fake_adapter,
) -> None:
    """A retrieve submitted while unhealthy is dropped (blocks flagged,
    nothing sent) and reported exactly once by the unhealthy branch of
    ``get_finished``."""
    adapter, _send_mock, _ = fake_adapter
    transfer_ctx = MagicMock()
    adapter.transfer_ctx = transfer_ctx
    # Simulate a failed first ping: the heartbeat start clears the event.
    FakeHeartbeatThread.start_hook = lambda hb: hb.health_event.clear()

    adapter.submit_retrieve_request("req-1", _op([[3, 4]]), MagicMock())

    assert not adapter.is_healthy
    assert not transfer_ctx.submit_retrieve.called

    ret_stores, finished_retrieves = adapter.get_finished(set())
    assert ret_stores == set()
    assert finished_retrieves == {"req-1"}
    assert adapter.get_block_ids_with_load_errors() == {3, 4}

    # Exactly once: a second poll must not re-report the request.
    _ret_stores, finished_retrieves = adapter.get_finished(set())
    assert finished_retrieves == set()


class _FailedFuture:
    """A transfer future that raises like one whose server went away."""

    def __init__(self, raises_in: str) -> None:
        self._raises_in = raises_in

    def query(self) -> bool:
        if self._raises_in == "query":
            raise MPServerUnavailableError("UNAVAILABLE", "connection reset")
        return True

    def result(self, timeout: float | None = None) -> bool:
        raise MPServerUnavailableError("UNAVAILABLE", "connection reset")


@pytest.mark.parametrize("raises_in", ["query", "result"])
@pytest.mark.parametrize("lazy_offload", [False, True])
def test_failed_transfers_end_instead_of_raising(
    fake_adapter, lazy_offload: bool, raises_in: str
) -> None:
    """A transfer in flight when the server dies must not take the engine
    down: it ends as failed, and a failed retrieve flags its blocks."""
    adapter, _send_mock, _ = fake_adapter
    adapter.lazy_offload = lazy_offload
    adapter.store_futures["store"] = _FailedFuture(raises_in)
    adapter.retrieve_futures["retrieve"] = (_FailedFuture(raises_in), [3, 4])

    if lazy_offload:
        _stores, finished_retrieves = adapter.get_finished_with_lazy_offload()
        assert adapter._failed_store_requests == {"store"}
    else:
        stores, finished_retrieves = adapter.get_finished({"store"})
        assert stores == {"store"}

    assert finished_retrieves == {"retrieve"}
    assert adapter.get_block_ids_with_load_errors() == {3, 4}
    assert adapter.store_futures == {}
    assert adapter.retrieve_futures == {}


def test_unexpected_transfer_error_stays_fatal(fake_adapter) -> None:
    """Only a failed request ends a transfer. After any other error the server
    may still be using the blocks, so they must not go back to the engine."""
    adapter, _send_mock, _ = fake_adapter
    future = MagicMock()
    future.query.side_effect = ValueError("bad event handle")
    adapter.store_futures["store"] = future

    with pytest.raises(ValueError):
        adapter.get_finished({"store"})


@pytest.mark.parametrize(
    "ends_by",
    ["done", "failed", "not_a_writer", "unhealthy_at_submit", "unhealthy_later"],
)
def test_pinned_store_reports_its_pin_once_when_it_ends(
    fake_adapter, monkeypatch, ends_by: str
) -> None:
    """A store that reads pinned blocks reports its pin exactly once, when it
    ends in any way ``get_finished`` would end it; a store without a pin
    reports nothing."""
    adapter, _send_mock, _ = fake_adapter
    monkeypatch.setattr(adapter, "_ensure_heartbeat_started", lambda: None)
    monkeypatch.setattr(
        LMCacheMPWorkerAdapter,
        "is_kv_writer",
        property(lambda self: ends_by != "not_a_writer"),
    )
    running = MagicMock(name="running")
    running.query.return_value = False
    adapter.transfer_ctx = MagicMock()
    adapter.transfer_ctx.submit_store.side_effect = [
        _FailedFuture("query") if ends_by == "failed" else running,
        MagicMock(name="unpinned"),
    ]
    if ends_by == "unhealthy_at_submit":
        adapter._health_event.clear()

    adapter.submit_store_request("req-0", replace(_op([[0]]), pin_id=7), None)
    adapter.submit_store_request("req-1", _op([[1]]), None)

    if ends_by in ("done", "unhealthy_later"):
        assert adapter.pop_ended_pins() == []
        if ends_by == "done":
            running.query.return_value = True
        else:
            adapter._health_event.clear()
    assert adapter.pop_ended_pins() == [7]
    assert adapter.pop_ended_pins() == []


def test_dropped_retrieve_reported_once_via_healthy_get_finished(
    fake_adapter,
) -> None:
    """A retrieve dropped while unhealthy is still reported exactly once
    by the healthy branch of ``get_finished`` after the server
    recovers."""
    adapter, _send_mock, _ = fake_adapter
    adapter.transfer_ctx = MagicMock()
    # Simulate a failed first ping: the heartbeat start clears the event.
    FakeHeartbeatThread.start_hook = lambda hb: hb.health_event.clear()

    adapter.submit_retrieve_request("req-1", _op([[5]]), MagicMock())
    assert not adapter.is_healthy

    # Server recovers: the next heartbeat cycle takes the edge.
    FakeHeartbeatThread.instances[0].simulate_successful_ping()
    assert adapter.is_healthy

    _ret_stores, finished_retrieves = adapter.get_finished(set())
    assert finished_retrieves == {"req-1"}
    assert adapter.get_block_ids_with_load_errors() == {5}

    _ret_stores, finished_retrieves = adapter.get_finished(set())
    assert finished_retrieves == set()


def test_polls_with_no_finished_requests_report_each_transfer_once(
    fake_adapter,
) -> None:
    """vLLM polls ``get_finished(set())`` between steps. A finished retrieve
    is reported on the first poll, and a finished store only once vLLM has
    reported its request finished."""
    adapter, _send_mock, _ = fake_adapter
    adapter.transfer_ctx = MagicMock()
    adapter.submit_retrieve_request("load", _op([[1]]), MagicMock())
    adapter.submit_store_request("store", _op([[2]]), MagicMock())

    assert adapter.get_finished(set()) == (set(), {"load"})
    assert adapter.get_finished(set()) == (set(), set())
    assert adapter.get_finished({"store"}) == ({"store"}, set())
    assert adapter.get_finished(set()) == (set(), set())


def test_shutdown_stops_heartbeat_before_unregister(fake_adapter) -> None:
    """shutdown() stops the heartbeat before sending UNREGISTER, so no
    stray heartbeat ping can race the closing req_client."""
    adapter, req_client, future = fake_adapter
    transfer_context = MagicMock()
    adapter.transfer_ctx = transfer_context
    adapter.submit_store_request("req-1", _op([[0]]), MagicMock())
    heartbeat = FakeHeartbeatThread.instances[0]

    stop_state_at_unregister: list[bool] = []

    def record_unregister() -> MagicMock:
        stop_state_at_unregister.append(heartbeat.stop_requested)
        return future

    transfer_context.unregister.side_effect = record_unregister

    adapter.shutdown()

    assert "stop" in heartbeat.calls
    assert stop_state_at_unregister == [True]
    transfer_context.unregister.assert_called_once_with()
    req_client.unregister_kv_cache.assert_not_called()


def test_cold_shutdown_skips_unregister(fake_adapter) -> None:
    """shutdown() on an adapter whose heartbeat was never lazily started
    (cold shutdown before registration) does not send UNREGISTER."""
    adapter, req_client, _future = fake_adapter

    adapter.shutdown()

    assert FakeHeartbeatThread.instances == []
    req_client.unregister_kv_cache.assert_not_called()


def test_straggler_cycle_after_stop_skips_callback_and_event() -> None:
    """Real HeartbeatThread: a ping still in flight when ``stop()`` returns
    completes without firing the recover callback or setting the health
    event — a straggler success must not re-register a ghost context."""
    ping_entered = threading.Event()
    release_ping = threading.Event()

    def slow_ping(instance_id: int | None) -> MessagingFuture[bool]:
        del instance_id
        ping_entered.set()
        release_ping.wait(timeout=10.0)
        future: MessagingFuture[bool] = MessagingFuture()
        future.set_result(True)
        return future

    req_client = MagicMock(name="req_client")
    req_client.ping.side_effect = slow_ping
    health_event = threading.Event()  # cleared: a success would take the edge
    heartbeat = HeartbeatThread(
        req_client=req_client,
        health_event=health_event,
        interval=60.0,
    )
    callback = MagicMock(name="recover_callback", return_value=True)
    heartbeat.register_recover_callback(callback)

    heartbeat.start()
    assert ping_entered.wait(timeout=10.0)
    # The join times out while the ping is still in flight.
    heartbeat.stop(timeout=0.05)
    release_ping.set()

    # Wait for the straggler cycle to complete.
    deadline = time.time() + 10.0
    while heartbeat.total_runs == 0 and time.time() < deadline:
        time.sleep(0.01)

    assert heartbeat.total_runs == 1
    callback.assert_not_called()
    assert not health_event.is_set()


def test_recover_callback_skips_register_after_stop_requested(
    fake_adapter, monkeypatch
) -> None:
    """A recover callback that observes a requested stop bails out before
    submitting REGISTER: a REGISTER submitted after UNREGISTER would
    re-create a ghost server-side context."""
    adapter, _send_mock, _ = fake_adapter
    contexts = _patch_transfer_context_factory(monkeypatch)

    fake_tensor = MagicMock()
    fake_tensor.device.type = "cuda"
    adapter.register_kv_caches({"layer.0": fake_tensor})
    adapter.submit_store_request("req-1", _op([[0]]), MagicMock())
    heartbeat = FakeHeartbeatThread.instances[0]
    assert heartbeat.recover_callback is not None
    rebuilds_before = len(contexts)

    # Simulate a stop landing while a recovery cycle is in flight: the
    # pre-submission re-check must refuse to re-register.
    heartbeat.stop()
    assert heartbeat.recover_callback() is False

    assert len(contexts) == rebuilds_before  # no new transfer context
    assert contexts[-1].register.call_count == 1  # no second REGISTER


def test_register_uses_local_context_when_self_transfer_ctx_nulled(
    monkeypatch,
) -> None:
    """register must call register() on the local context, not re-read
    self.transfer_ctx: a concurrent shutdown() can null the attribute
    between publish and the call, which previously raised AttributeError."""

    class _NullingTransferCtxAdapter(LMCacheMPWorkerAdapter):
        # Models self.transfer_ctx already nulled by a racing shutdown():
        # the getter always reports None, so any code re-reading the
        # attribute (rather than the local) hits None.register.
        @property
        def transfer_ctx(self):
            return None

        @transfer_ctx.setter
        def transfer_ctx(self, value):
            pass

    req_client = MagicMock(name="req_client", spec=RequestClient)
    _patch_request_client_factory(monkeypatch, req_client)
    monkeypatch.setattr(adapter_mod, "get_lmcache_chunk_size", lambda *a, **kw: 256)
    monkeypatch.setattr(adapter_mod, "get_experimental", lambda *a, **kw: set())
    future = MagicMock(name="future")
    future.result.return_value = None
    _return_future_from_request_methods(req_client, future)
    monkeypatch.setattr(adapter_mod, "HeartbeatThread", FakeHeartbeatThread)
    # First Party
    from lmcache.v1.client import worker_transfer

    monkeypatch.setattr(
        worker_transfer,
        "wrap_kv_caches",
        lambda kv: list(kv.values()),
    )
    monkeypatch.setattr(
        worker_transfer,
        "kv_wrapper_fds_delivered",
        lambda wrappers, fd_channel_path, timeout: nullcontext(),
    )
    monkeypatch.setattr("lmcache.integration.vllm.utils.vllm_layout_hints", lambda: {})
    local_ctx = MagicMock(name="local_transfer_ctx")
    monkeypatch.setattr(
        adapter_mod, "create_transfer_context", lambda kv, **_kwargs: local_ctx
    )

    parallel_strategy = ParallelStrategy(
        vllm_world_size=1,
        vllm_worker_id=0,
        tp_size=1,
        pp_size=1,
        n_servers=1,
    )
    adapter = _NullingTransferCtxAdapter(
        server_url="tcp://127.0.0.1:0",
        context=None,
        model_name="test-model",
        vllm_block_size=16,
        parallel_strategy=parallel_strategy,
        mq_timeout=5.0,
    )

    fake_tensor = MagicMock()
    fake_tensor.device.type = "cuda"
    # Under the bug this raises AttributeError (None.register).
    adapter.register_kv_caches({"layer.0": fake_tensor})

    local_ctx.register.assert_called_once()


def test_startup_warns_when_heartbeat_interval_exceeds_reap_floor(
    fake_adapter, monkeypatch
) -> None:
    """3 x heartbeat_interval > 30 s emits a startup WARNING to raise the
    server's worker reap timeout. The module logger does not propagate
    (``propagate=False``), so the test spies on it instead of ``caplog``."""
    _adapter, _send_mock, _ = fake_adapter
    warnings: list[str] = []
    monkeypatch.setattr(
        adapter_mod.logger,
        "warning",
        lambda msg, *args, **kwargs: warnings.append(str(msg)),
    )

    _make_worker_adapter(extra_config={"lmcache.mp.heartbeat_interval": 15})

    assert any("reap" in msg for msg in warnings)


def test_startup_does_not_warn_for_default_heartbeat_interval(
    fake_adapter, monkeypatch
) -> None:
    """The default 10 s heartbeat interval (3 x 10 s == 30 s floor) must
    not emit the reap-timeout startup WARNING."""
    _adapter, _send_mock, _ = fake_adapter
    warnings: list[str] = []
    monkeypatch.setattr(
        adapter_mod.logger,
        "warning",
        lambda msg, *args, **kwargs: warnings.append(str(msg)),
    )

    _make_worker_adapter()

    assert not any("reap" in msg for msg in warnings)


def test_recover_callback_rebuilds_and_closes_previous_transfer_ctx(
    fake_adapter, monkeypatch
) -> None:
    """Every recover-callback invocation rebuilds ``transfer_ctx`` and closes
    the displaced context deterministically. Closing is safe now that
    ``close()`` drains in-flight transfers before releasing resources
    (transfer guard); this replaces the previously pinned behavior of
    abandoning the old context to GC timing (a known IPC leak)."""
    adapter, _send_mock, _ = fake_adapter
    contexts = _patch_transfer_context_factory(monkeypatch)

    fake_tensor = MagicMock()
    fake_tensor.device.type = "cuda"
    adapter.register_kv_caches({"layer.0": fake_tensor})  # contexts[0]
    # Start the heartbeat (healthy, no recover) so the callback is wired.
    adapter.submit_store_request("req-1", _op([[0]]), MagicMock())
    heartbeat = FakeHeartbeatThread.instances[0]
    assert heartbeat.recover_callback is not None
    assert len(contexts) == 1
    assert adapter.transfer_ctx is contexts[0]

    assert heartbeat.recover_callback() is True
    assert len(contexts) == 2
    assert adapter.transfer_ctx is contexts[1]
    contexts[0].close.assert_called_once()
    contexts[1].close.assert_not_called()

    assert heartbeat.recover_callback() is True
    assert len(contexts) == 3
    assert adapter.transfer_ctx is contexts[2]
    contexts[1].close.assert_called_once()
    contexts[2].close.assert_not_called()


def test_recover_after_shutdown_discards_registered_ctx(
    fake_adapter, monkeypatch
) -> None:
    """A straggler recovery whose register() completes after shutdown()
    must not publish its context: it is unregistered and closed here, and
    shutdown's own close of the previous context is not repeated."""
    adapter, _send_mock, _ = fake_adapter
    contexts = _patch_transfer_context_factory(monkeypatch)

    fake_tensor = MagicMock()
    fake_tensor.device.type = "cuda"
    adapter.register_kv_caches({"layer.0": fake_tensor})  # contexts[0]
    adapter.submit_store_request("req-1", _op([[0]]), MagicMock())
    heartbeat = FakeHeartbeatThread.instances[0]

    # The next context's register() lets shutdown run to completion before
    # returning, as when the recovery cycle outlives shutdown's heartbeat join.
    def _create_ctx_registering_past_shutdown(
        kv_caches: dict[str, torch.Tensor],
        *,
        instance_id: int,
        req_client: RequestClient,
        mode: str,
        fd_channel_path: str,
        worker_set_id: str | None,
    ) -> MagicMock:
        del kv_caches, instance_id, req_client, mode, fd_channel_path, worker_set_id
        ctx = MagicMock(name=f"transfer_ctx_{len(contexts)}")
        ctx.register.side_effect = lambda *a, **kw: adapter.shutdown()
        contexts.append(ctx)
        return ctx

    monkeypatch.setattr(
        adapter_mod, "create_transfer_context", _create_ctx_registering_past_shutdown
    )
    assert heartbeat.recover_callback is not None
    assert heartbeat.recover_callback() is False

    assert len(contexts) == 2
    assert adapter.transfer_ctx is None
    contexts[0].close.assert_called_once()
    contexts[1].unregister.assert_called_once()
    contexts[1].close.assert_called_once()


def test_worker_recovery_rejects_changed_chunk_size(fake_adapter, monkeypatch) -> None:
    adapter, _send_mock, _ = fake_adapter
    contexts = _patch_transfer_context_factory(monkeypatch)
    fake_tensor = MagicMock()
    fake_tensor.device.type = "cuda"
    adapter.register_kv_caches({"layer.0": fake_tensor})
    adapter.submit_store_request("req-1", _op([[0]]), MagicMock())
    heartbeat = FakeHeartbeatThread.instances[0]

    monkeypatch.setattr(adapter_mod, "get_lmcache_chunk_size", lambda *a, **kw: 640)
    heartbeat.health_event.clear()
    heartbeat.simulate_successful_ping()

    assert not adapter.is_healthy
    assert len(contexts) == 1


# Unregistering and restoring KV caches around engine memory release
@pytest.mark.parametrize(
    "on_cpu, register_rpc, unregister_rpc",
    [
        (False, "register_kv_cache", "unregister_kv_cache"),
        (
            True,
            "register_kv_cache_engine_driven_context",
            "unregister_kv_cache_engine_driven_context",
        ),
    ],
    ids=["lmcache_driven", "engine_driven"],
)
def test_unregister_and_restore_redo_server_registration(
    fake_adapter: tuple,
    monkeypatch: pytest.MonkeyPatch,
    on_cpu: bool,
    register_rpc: str,
    unregister_rpc: str,
) -> None:
    """Both transfer modes unregister on the server and register the same
    caches again on restore. Repeated calls change nothing."""
    adapter, req_client, _future = fake_adapter
    if on_cpu:
        monkeypatch.setattr(
            "lmcache.v1.client.worker_transfer._supports_async_primitives",
            lambda: False,
        )
        kv_caches = {"layer.0": torch.randn(2, 8, 4, 2, 8)}
    else:
        kv_caches = _cuda_kv_caches()
    adapter.register_kv_caches(kv_caches)
    first_ctx = adapter.transfer_ctx

    adapter.unregister_kv_caches()
    adapter.unregister_kv_caches()

    assert getattr(req_client, unregister_rpc).call_count == 1
    assert adapter.transfer_ctx is None

    adapter.restore_kv_caches()
    adapter.restore_kv_caches()

    assert getattr(req_client, register_rpc).call_count == 2
    assert adapter.transfer_ctx is not None
    assert adapter.transfer_ctx is not first_ctx
    assert adapter.kv_caches is kv_caches


def test_restore_without_unregister_is_noop(fake_adapter, monkeypatch) -> None:
    adapter, contexts = _registered_adapter(fake_adapter, monkeypatch)

    adapter.restore_kv_caches()

    assert len(contexts) == 1
    assert adapter.transfer_ctx is contexts[0]


def test_unregister_before_registration_is_noop(fake_adapter) -> None:
    adapter, req_client, _future = fake_adapter

    adapter.unregister_kv_caches()
    adapter.restore_kv_caches()

    req_client.unregister_kv_cache.assert_not_called()
    req_client.register_kv_cache.assert_not_called()


def test_unregister_waits_for_inflight_transfers_first(
    fake_adapter, monkeypatch
) -> None:
    """The server is done with the KV caches for every submitted store and
    retrieve before it is told to unregister them, and the requests are
    still reported as finished afterwards."""
    adapter, contexts = _registered_adapter(fake_adapter, monkeypatch)
    order: list[str] = []

    def _settled_future(name: str) -> MagicMock:
        def wait(timeout: float) -> bool:
            order.append(name)
            return True

        future = MagicMock(name=f"{name}_future")
        future.wait.side_effect = wait
        return future

    store_future = _settled_future("store")
    retrieve_future = _settled_future("retrieve")
    contexts[0].submit_store.return_value = store_future
    contexts[0].submit_retrieve.return_value = retrieve_future
    contexts[0].unregister.side_effect = lambda: order.append("unregister")
    adapter.submit_store_request("store-req", _op([[0]]), MagicMock())
    adapter.submit_retrieve_request("retrieve-req", _op([[1]]), MagicMock())

    adapter.unregister_kv_caches()

    assert order == ["store", "retrieve", "unregister"]
    contexts[0].close.assert_called_once_with()
    for future in (store_future, retrieve_future):
        future.query.return_value = True
        future.result.return_value = True
    finished_stores, finished_retrieves = adapter.get_finished({"store-req"})
    assert finished_stores == {"store-req"}
    assert finished_retrieves == {"retrieve-req"}


def test_failed_inflight_transfer_does_not_block_unregister(
    fake_adapter, monkeypatch
) -> None:
    adapter, contexts = _registered_adapter(fake_adapter, monkeypatch)
    store_future = MagicMock(name="store_future")
    store_future.wait.side_effect = MPServerUnavailableError("UNAVAILABLE", "gone")
    contexts[0].submit_store.return_value = store_future
    adapter.submit_store_request("store-req", _op([[0]]), MagicMock())

    adapter.unregister_kv_caches()

    contexts[0].unregister.assert_called_once_with()


def test_unacknowledged_unregister_still_releases_context(
    fake_adapter, monkeypatch
) -> None:
    adapter, contexts = _registered_adapter(fake_adapter, monkeypatch)
    contexts[0].unregister.return_value.result.side_effect = TimeoutError("slow")

    adapter.unregister_kv_caches()

    contexts[0].close.assert_called_once_with()
    adapter.restore_kv_caches()
    assert adapter.transfer_ctx is contexts[1]


def test_transfers_raise_while_unregistered(fake_adapter, monkeypatch) -> None:
    """Nothing reaches the released KV caches until they are restored."""
    adapter, contexts = _registered_adapter(fake_adapter, monkeypatch)
    adapter.unregister_kv_caches()

    with pytest.raises(RuntimeError, match="restore_kv_caches"):
        adapter.submit_store_request("store-req", _op([[0]]), MagicMock())
    with pytest.raises(RuntimeError, match="restore_kv_caches"):
        adapter.submit_retrieve_request("retrieve-req", _op([[0]]), MagicMock())
    with pytest.raises(RuntimeError, match="restore_kv_caches"):
        adapter.create_recorded_event()
    contexts[0].submit_store.assert_not_called()
    contexts[0].submit_retrieve.assert_not_called()

    adapter.restore_kv_caches()
    adapter.submit_store_request("store-req", _op([[0]]), MagicMock())
    contexts[1].submit_store.assert_called_once()


def test_server_recovery_while_unregistered_waits_for_restore(
    fake_adapter, monkeypatch
) -> None:
    """A server restart during sleep does not register the released caches.
    Restoring registers them with the restarted server."""
    adapter, contexts = _registered_adapter(fake_adapter, monkeypatch)
    adapter.submit_store_request("store-req", _op([[0]]), MagicMock())
    heartbeat = FakeHeartbeatThread.instances[0]
    adapter.unregister_kv_caches()

    heartbeat.health_event.clear()
    heartbeat.simulate_successful_ping()

    assert adapter.is_healthy
    assert len(contexts) == 1

    adapter.restore_kv_caches()

    assert len(contexts) == 2
    assert adapter.transfer_ctx is contexts[1]
    contexts[1].register.assert_called_once()


def test_restore_while_unhealthy_leaves_registration_to_recovery(
    fake_adapter, monkeypatch
) -> None:
    """Waking while the server is down degrades like any outage instead of
    failing. The next successful heartbeat registers the caches."""
    adapter, contexts = _registered_adapter(fake_adapter, monkeypatch)
    adapter.submit_store_request("store-req", _op([[0]]), MagicMock())
    heartbeat = FakeHeartbeatThread.instances[0]
    adapter.unregister_kv_caches()
    heartbeat.health_event.clear()

    adapter.restore_kv_caches()

    assert len(contexts) == 1
    assert adapter.create_recorded_event() is None
    adapter.submit_retrieve_request("retrieve-req", _op([[3]]), MagicMock())
    assert adapter.get_block_ids_with_load_errors() == {3}

    heartbeat.simulate_successful_ping()

    assert adapter.is_healthy
    assert adapter.transfer_ctx is contexts[1]
    contexts[1].register.assert_called_once()


def test_restore_timeout_raises_and_can_be_retried(fake_adapter, monkeypatch) -> None:
    adapter, contexts = _registered_adapter(fake_adapter, monkeypatch)
    adapter.unregister_kv_caches()

    def _create_timing_out_ctx(
        kv_caches: dict[str, torch.Tensor],
        *,
        instance_id: int,
        req_client: RequestClient,
        mode: str,
        fd_channel_path: str,
        worker_set_id: str | None,
    ) -> MagicMock:
        del kv_caches, instance_id, req_client, mode, fd_channel_path, worker_set_id
        ctx = MagicMock(name=f"transfer_ctx_{len(contexts)}")
        ctx.register.side_effect = TimeoutError("server down")
        contexts.append(ctx)
        return ctx

    with monkeypatch.context() as patch:
        patch.setattr(adapter_mod, "create_transfer_context", _create_timing_out_ctx)
        with pytest.raises(ConnectionError, match="did not respond"):
            adapter.restore_kv_caches()
    assert adapter.transfer_ctx is None

    adapter.restore_kv_caches()

    assert adapter.transfer_ctx is contexts[2]
    contexts[2].register.assert_called_once()


# For the experimental dispatcher
def test_enabled_feature_receives_reclaim_and_shutdown(fake_adapter):
    """get_finished reclaims ring blocks and shutdown unregisters the ring."""
    adapter, _, _ = fake_adapter
    assert adapter.dispatcher is None

    dispatcher = MagicMock(spec=Dispatcher)
    adapter.dispatcher = dispatcher

    adapter.get_finished(set())
    adapter.shutdown()

    dispatcher.reclaim.assert_called_once_with(finished_req_ids=set())
    dispatcher.shutdown.assert_called_once_with()


@pytest.mark.parametrize("ring_ok", [True, False])
def test_recovery_reports_the_ring_re_registration_result(fake_adapter, ring_ok):
    """A worker whose Q ring failed to re-register must not be reported
    healthy: the server would have no Q context, so every later STORE_Q would
    raise. The success path must still report healthy so the health event can
    be set."""
    adapter, _, _ = fake_adapter
    dispatcher = MagicMock(spec=Dispatcher)
    dispatcher.reregister.return_value = ring_ok
    adapter.dispatcher = dispatcher
    fake_tensor = MagicMock()
    fake_tensor.device.type = "cuda"
    adapter.register_kv_caches({"layer.0": fake_tensor})

    assert adapter._reregister_kv_caches_callback() is ring_ok


def test_pushed_cpu_events_preserve_transitions_without_worker_polls(
    fake_adapter: tuple,
) -> None:
    adapter, client, senders = _event_adapter(fake_adapter)
    try:
        _complete_event_store(fake_adapter[0])
        assert adapter.get_kv_events() == []
        stored = replace(_event_record(), parent_block_hash=b"parent")
        batch = KVEventBatch(
            True,
            7,
            4,
            False,
            [
                _event_record("removed", b"unknown"),
                stored,
                stored,
                replace(stored, medium="STORAGE"),
            ],
        )
        senders[-1](batch)
        assert any(
            sample.name == "vllm:lmcache_mp_kv_events_buffered"
            and sample.labels
            == {"model_name": "test-model", "worker_id": str(adapter.instance_id)}
            and sample.value == 1
            for metric in adapter_mod._KV_EVENTS_BUFFERED.collect()
            for sample in metric.samples
        )
        events = adapter.get_kv_events()
        assert len(events) == 1 and isinstance(events[0], CacheStoreEvent)
        assert (events[0].parent_block_hash, events[0].token_ids, events[0].medium) == (
            b"parent",
            [1, 2],
            "CPU",
        )
        senders[-1](replace(batch, events=[_event_record("removed"), stored]))
        assert [type(e) for e in adapter.get_kv_events()] == [
            CacheRemoveEvent,
            CacheStoreEvent,
        ]
        senders[-1](replace(batch, events=[_event_record("removed")] * 2))
        assert len(adapter.get_kv_events()) == 1
        # Repeated engine drains never issue a new request.
        for _ in range(10):
            assert adapter.get_kv_events() == []
        client.subscribe_kv_events.assert_called_once_with(
            adapter.instance_id, "test-model", 0, 1024
        )
    finally:
        adapter.shutdown()


@pytest.mark.parametrize(
    "reset", ["restart", "lost", "disabled", "error", "disconnect"]
)
def test_stream_failure_or_loss_withdraws_announced_cpu_placements(
    fake_adapter: tuple,
    reset: str,
) -> None:
    adapter, client, senders = _event_adapter(fake_adapter)
    try:
        batch = KVEventBatch(True, 7, 1, False, [_event_record()])
        reconnected = threading.Event()
        subscribe = client.subscribe_kv_events.side_effect

        def reconnect(*args: Any, **kwargs: Any) -> MessagingStream[KVEventBatch]:
            stream = subscribe(*args, **kwargs)
            reconnected.set()
            return stream

        client.subscribe_kv_events.side_effect = reconnect
        senders[-1](batch)
        assert isinstance(adapter.get_kv_events()[0], CacheStoreEvent)
        if reset in ("restart", "lost"):
            senders[-1](
                replace(
                    batch,
                    incarnation=8 if reset == "restart" else 7,
                    lost=reset == "lost",
                    next_cursor=41,
                    events=[_event_record(chunk=b"new")],
                )
            )
        elif reset == "disabled":
            senders[-1](replace(batch, enabled=False, events=[]))
        else:
            error = ConnectionError if reset == "disconnect" else RuntimeError
            senders[-1](error("stream failed"))
        events = adapter.get_kv_events()
        assert isinstance(events[0], CacheRemoveEvent)
        assert events[0].block_hashes == [b"chunk"] and events[0].medium == "CPU"
        if reset in ("restart", "lost"):
            assert isinstance(events[1], CacheStoreEvent)
            assert events[1].block_hashes == [b"new"]
        elif reset != "disconnect":
            _complete_event_store(fake_adapter[0])
            assert adapter.get_kv_events() == []
            assert len(senders) == 1
        else:
            assert reconnected.wait(5)
            assert client.subscribe_kv_events.call_args.args[2] == 0
            senders[-1](batch)
            assert isinstance(adapter.get_kv_events()[0], CacheStoreEvent)
    finally:
        adapter.shutdown()


@pytest.mark.parametrize("failure", ["ended", "read_error", "subscribe_error"])
def test_kv_event_reconnect_is_delayed_and_shutdown_stops_receiver(
    fake_adapter: tuple,
    failure: str,
) -> None:
    """Broken subscriptions retry at a bounded rate and leave no receiver behind."""
    _, client, _ = fake_adapter
    attempts: list[float] = []
    receivers: list[threading.Thread] = []
    retried = threading.Event()

    def read(closed: threading.Event) -> KVEventBatch:
        if failure == "read_error":
            raise ConnectionError("stream disconnected")
        raise StopIteration

    def subscribe(*args: object, **kwargs: object) -> MessagingStream[KVEventBatch]:
        attempts.append(time.monotonic())
        receivers.append(threading.current_thread())
        if len(attempts) >= 2:
            retried.set()
        if failure == "subscribe_error":
            raise ConnectionError("server unavailable")
        return MessagingStream(read, lambda: None)

    client.subscribe_kv_events.side_effect = subscribe
    adapter = LMCacheMPSchedulerAdapter(
        ["tcp://127.0.0.1:0"],
        MagicMock(),
        "test-model",
        16,
        _parallel_strategy(),
        enable_kv_events=True,
    )
    try:
        assert adapter.get_kv_events() == []
        assert retried.wait(5), "receiver did not retry the subscription"
    finally:
        adapter.shutdown()

    assert attempts[1] - attempts[0] >= 0.9
    assert all(not receiver.is_alive() for receiver in receivers)


def test_disabled_server_stream_has_no_local_store_fallback(
    fake_adapter: tuple,
) -> None:
    """Disabled streams stop; successful worker stores cannot synthesize events."""
    adapter, client, senders = _event_adapter(fake_adapter)
    try:
        assert len(senders) == 1
        senders[-1](KVEventBatch(False, 7, 0, False, []))
        _complete_event_store(fake_adapter[0])
        assert adapter.get_kv_events() == []
        assert len(senders) == 1
        assert client.subscribe_kv_events.call_count == 1
    finally:
        adapter.shutdown()


def test_scheduler_subscription_starts_before_worker_step_and_uses_own_identity(
    fake_adapter: tuple,
) -> None:
    """Two schedulers in one process use separate int64-safe liveness identities."""
    first, _, _ = _event_adapter(fake_adapter)
    second, _, _ = _event_adapter(fake_adapter)
    try:
        assert first.instance_id != second.instance_id != fake_adapter[0].instance_id
        assert all(
            value is not None and 0 <= value < 2**63
            for value in (first.instance_id, second.instance_id)
        )
        assert [hb.instance_id for hb in FakeHeartbeatThread.instances] == [
            first.instance_id,
            second.instance_id,
        ]
        for hb in FakeHeartbeatThread.instances:
            assert hb.calls == ["register_recover_callback", "start"]
    finally:
        first.shutdown()
        second.shutdown()
        first.shutdown()
        second.shutdown()


def test_disabled_events_do_not_subscribe_or_start_heartbeat(
    fake_adapter: tuple,
) -> None:
    """Events off leaves scheduler startup and lookup heartbeat behavior unchanged."""
    _, client, _ = fake_adapter
    adapter = LMCacheMPSchedulerAdapter(
        ["tcp://127.0.0.1:0"], MagicMock(), "test-model", 16, _parallel_strategy()
    )
    try:
        assert adapter.get_kv_events() == []
        client.subscribe_kv_events.assert_not_called()
        assert FakeHeartbeatThread.instances == []
        adapter.maybe_submit_lookup_request("lookup", pack_token_ids(range(256)))
        assert len(FakeHeartbeatThread.instances) == 1
        assert FakeHeartbeatThread.instances[0].instance_id is None
    finally:
        adapter.shutdown()


def test_scheduler_keeps_server_incarnations_and_resets_separate(
    fake_adapter: tuple,
) -> None:
    """A reset on one server does not forget another server's announcements."""
    adapter, client, senders = _event_adapter(fake_adapter, n_servers=2)
    try:
        assert client.subscribe_kv_events.call_count == 2
        assert len(FakeHeartbeatThread.instances) == 2
        assert all(
            hb.instance_id == adapter.instance_id
            for hb in FakeHeartbeatThread.instances
        )
        senders[0](KVEventBatch(True, 7, 1, False, [_event_record(chunk=b"first")]))
        senders[1](KVEventBatch(True, 11, 1, False, [_event_record(chunk=b"second")]))
        assert [type(event) for event in adapter.get_kv_events()] == [
            CacheStoreEvent,
            CacheStoreEvent,
        ]
        senders[0](KVEventBatch(True, 8, 2, False, []))
        events = adapter.get_kv_events()
        assert len(events) == 1 and events[0].block_hashes == [b"first"]
        senders[1](
            KVEventBatch(True, 11, 2, False, [_event_record("removed", b"second")])
        )
        events = adapter.get_kv_events()
        assert len(events) == 1 and events[0].block_hashes == [b"second"]
    finally:
        adapter.shutdown()


def test_scheduler_metrics_follow_background_reception_and_drain(
    fake_adapter: tuple,
) -> None:
    """Generated and buffered metrics advance before the scheduler drains."""
    adapter, _, senders = _event_adapter(fake_adapter)

    def metrics() -> tuple[float, ...]:
        labels = {"model_name": "test-model", "worker_id": str(adapter.instance_id)}
        return tuple(
            next(
                sample.value
                for family in metric.collect()
                for sample in family.samples
                if sample.name == f"vllm:lmcache_mp_kv_events_{name}"
                and sample.labels == labels
            )
            for metric, name in (
                (adapter_mod._KV_EVENTS_BUFFERED, "buffered"),
                (adapter_mod._KV_EVENTS_GENERATED, "generated_total"),
                (adapter_mod._KV_EVENTS_DRAINED, "drained_total"),
            )
        )

    try:
        assert metrics() == (0, 0, 0)
        senders[0](
            KVEventBatch(
                True,
                7,
                3,
                False,
                [_event_record(), _event_record("removed"), _event_record()],
            )
        )
        assert metrics() == (3, 3, 0)
        assert len(adapter.get_kv_events()) == 3
        assert metrics() == (0, 3, 3)
        assert adapter.get_kv_events() == []
        assert metrics() == (0, 3, 3)
    finally:
        adapter.shutdown()


def test_scheduler_shutdown_waits_for_callback_before_heartbeat_and_client_close(
    fake_adapter: tuple,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Shutdown joins callbacks before stopping heartbeats or closing clients."""
    adapter, client, senders = _event_adapter(fake_adapter)
    entered = threading.Event()
    release = threading.Event()
    event_type = adapter_mod.CacheStoreEvent

    def blocking_event(**kwargs: Any) -> CacheStoreEvent:
        entered.set()
        assert release.wait(5)
        return event_type(**kwargs)

    monkeypatch.setattr(adapter_mod, "CacheStoreEvent", blocking_event)
    sender = threading.Thread(
        target=senders[0], args=(KVEventBatch(True, 7, 1, False, [_event_record()]),)
    )
    shutdown = threading.Thread(target=adapter.shutdown)
    try:
        sender.start()
        assert entered.wait(5)
        shutdown.start()
        shutdown.join(0.05)
        assert shutdown.is_alive()
        client.close.assert_not_called()
        assert not FakeHeartbeatThread.instances[0].stop_requested
    finally:
        release.set()
        sender.join(5)
        shutdown.join(5)
        adapter.shutdown()
    assert not sender.is_alive() and not shutdown.is_alive()
    assert FakeHeartbeatThread.instances[0].stop_requested
    client.close.assert_called()


def _register_cpu_lmcache_driven(
    monkeypatch: pytest.MonkeyPatch,
    req_client: MagicMock,
) -> tuple[LMCacheMPWorkerAdapter, dict[str, torch.Tensor], str, int]:
    """Build a worker adapter registered with a real CPU SHM-backed context."""
    # First Party
    from lmcache.v1.client import worker_transfer
    from lmcache.v1.platform.kv_wrap import wrap_kv_caches

    monkeypatch.setattr(worker_transfer, "wrap_kv_caches", wrap_kv_caches)
    adapter = _make_worker_adapter(
        extra_config={"lmcache.mp.mp_transfer_mode": "lmcache_driven"}
    )
    kv_caches = {"layer.0": torch.arange(16, dtype=torch.float32)}
    adapter.register_kv_caches(kv_caches)
    wrappers = req_client.register_kv_cache.call_args.args[1]
    assert len(wrappers) == 1
    return adapter, kv_caches, wrappers[0].shm_name, wrappers[0].nbytes


@pytest.mark.parametrize("unregister_error", [None, TimeoutError("down")])
def test_shutdown_unlinks_cpu_shm_segments_while_tensors_live(
    fake_adapter: tuple[LMCacheMPWorkerAdapter, MagicMock, MagicMock],
    monkeypatch: pytest.MonkeyPatch,
    unregister_error: Exception | None,
) -> None:
    """shutdown() unlinks CPU SHM even if unregister fails or caller holds tensors."""
    # First Party
    from lmcache.v1.platform.posix_shm import shm_map_readwrite, shm_unlink

    _adapter, req_client, _future = fake_adapter
    adapter, kv_caches, shm_name, nbytes = _register_cpu_lmcache_driven(
        monkeypatch, req_client
    )
    try:
        if unregister_error is not None:
            req_client.unregister_kv_cache.side_effect = unregister_error
        adapter.shutdown()
        with pytest.raises(OSError):
            shm_map_readwrite(shm_name, nbytes)
        assert torch.equal(kv_caches["layer.0"], torch.arange(16, dtype=torch.float32))
    finally:
        shm_unlink(shm_name)


def test_unregister_kv_caches_keeps_cpu_shm_until_shutdown(
    fake_adapter: tuple[LMCacheMPWorkerAdapter, MagicMock, MagicMock],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Sleep-mode unregister keeps CPU SHM for restore; shutdown unlinks it."""
    # First Party
    from lmcache.v1.platform.posix_shm import (
        shm_map_readwrite,
        shm_munmap,
        shm_unlink,
    )

    _adapter, req_client, _future = fake_adapter
    adapter, kv_caches, shm_name, nbytes = _register_cpu_lmcache_driven(
        monkeypatch, req_client
    )
    try:
        adapter.unregister_kv_caches()
        addr = shm_map_readwrite(shm_name, nbytes)
        shm_munmap(addr, nbytes)

        adapter.restore_kv_caches()
        addr = shm_map_readwrite(shm_name, nbytes)
        shm_munmap(addr, nbytes)

        adapter.unregister_kv_caches()
        assert adapter.transfer_ctx is None
        adapter.shutdown()
        with pytest.raises(OSError):
            shm_map_readwrite(shm_name, nbytes)
        assert torch.equal(kv_caches["layer.0"], torch.arange(16, dtype=torch.float32))
    finally:
        shm_unlink(shm_name)


def test_recover_after_shutdown_unlinks_discarded_ctx_shm(
    fake_adapter: tuple[LMCacheMPWorkerAdapter, MagicMock, MagicMock],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Discarded recovery registration unlinks SHM after unregister and before close."""
    adapter, _send_mock, _ = fake_adapter
    contexts = _patch_transfer_context_factory(monkeypatch)
    call_order: list[str] = []

    fake_tensor = MagicMock()
    fake_tensor.device.type = "cuda"
    adapter.register_kv_caches({"layer.0": fake_tensor})
    adapter.submit_store_request("req-1", _op([[0]]), MagicMock())
    heartbeat = FakeHeartbeatThread.instances[0]

    def _create_discarded_ctx(
        kv_caches: dict[str, torch.Tensor],
        *,
        instance_id: int,
        req_client: RequestClient,
        mode: str,
        fd_channel_path: str,
        worker_set_id: str | None,
    ) -> MagicMock:
        del kv_caches, instance_id, req_client, mode, fd_channel_path, worker_set_id
        ctx = MagicMock(name="discarded_ctx")
        ctx.register.side_effect = lambda *a, **kw: adapter.shutdown()
        ctx.unregister.side_effect = lambda: (call_order.append("unregister"), None)[1]
        ctx.unlink_shm_segments.side_effect = lambda: call_order.append("unlink")
        ctx.close.side_effect = lambda: call_order.append("close")
        contexts.append(ctx)
        return ctx

    monkeypatch.setattr(adapter_mod, "create_transfer_context", _create_discarded_ctx)
    assert heartbeat.recover_callback is not None
    assert heartbeat.recover_callback() is False
    assert call_order == ["unregister", "unlink", "close"]
