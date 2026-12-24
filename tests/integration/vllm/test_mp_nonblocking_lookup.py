# SPDX-License-Identifier: Apache-2.0
"""Public adapter contracts for nonblocking status polling."""

# Standard
from collections import deque
from collections.abc import Callable, Iterator
from typing import Any
import threading

# Third Party
import pytest

# First Party
from lmcache.integration.vllm import vllm_multi_process_adapter as adapter_module
from lmcache.integration.vllm.vllm_multi_process_adapter import (
    LMCacheMPSchedulerAdapter,
    ParallelStrategy,
)
from lmcache.v1.common.custom_types import PrefetchStatus
from lmcache.v1.common.token_codec import pack_token_ids
from lmcache.v1.transport.futures import MessagingFuture


class CheckedFuture(MessagingFuture[Any]):
    """Use real completion state while rejecting a blocking read."""

    def result(self, timeout: float | None = None) -> Any:
        """Enforce nonblocking reads of completed replies."""
        assert timeout == 0, "lookup callback attempted a blocking future read"
        assert self.query(), "result read before the reply arrived"
        return super().result(timeout)


def ready(value: Any) -> MessagingFuture[Any]:
    """Return a completed real messaging future."""
    future: MessagingFuture[Any] = MessagingFuture()
    future.set_result(value)
    return future


class NoopHeartbeatThread:
    """Keep lookup-status tests independent of background health polling."""

    def __init__(self, *_args: Any, **kwargs: Any) -> None:
        self.recover_callback: Callable[[], bool] | None = None
        self.health_event: threading.Event = kwargs["health_event"]
        HEARTBEATS.append(self)

    def register_recover_callback(self, callback: Callable[[], bool]) -> None:
        """Mirror the production heartbeat interface without running it."""
        self.recover_callback = callback

    def start(self) -> None:
        """Do not start a thread in a synchronous polling test."""

    def stop(self) -> None:
        """Match the scheduler shutdown interface."""


class Client:
    """Old-peer RPC surface only; no L0 capabilities or GPU API are supplied."""

    def __init__(self, readers: int = 1) -> None:
        self.readers = readers
        self.ack = CheckedFuture()
        self.status = CheckedFuture()
        self.replies: deque[MessagingFuture[Any]] = deque([self.status])
        self.lookups: list[Any] = []
        self.lookup_engine_id: str | None = None
        self.queries: list[str] = []
        self.frees: list[Any] = []
        self.ends: list[str] = []
        self.free_ack = ready(None)
        self.end_ack: MessagingFuture[Any] = MessagingFuture()

    def get_chunk_size(self) -> MessagingFuture[Any]:
        """Advertise the fixed chunk64 test geometry."""
        return ready(64)

    def get_experimental(self) -> MessagingFuture[Any]:
        """Advertise no optional server capabilities."""
        return ready([])

    def lookup(
        self, key: Any, tp_size: int, engine_id: str | None = None
    ) -> MessagingFuture[Any]:
        """Record submission and return its controllable acknowledgement."""
        assert key.world_size == tp_size == self.readers
        self.lookups.append(key)
        self.lookup_engine_id = engine_id
        return self.ack

    def query_prefetch_status(self, request_id: str) -> MessagingFuture[Any]:
        """Return the next explicitly prepared status response."""
        self.queries.append(request_id)
        assert self.replies, "duplicate status RPC while previous one is pending"
        return self.replies.popleft()

    def free_lookup_locks(
        self, key: Any, tp_size: int, extra_ranges: tuple = ()
    ) -> MessagingFuture[Any]:
        """Record released ranges and expose their acknowledgement."""
        assert tp_size == self.readers
        self.frees.append(key)
        return self.free_ack

    def end_session(self, request_id: str) -> MessagingFuture[Any]:
        """Record session removal after its preceding obligations."""
        self.ends.append(request_id)
        return self.end_ack

    def close(self) -> None:
        """Close the stub, which owns no transport resources."""
        pass


AdapterFactory = Callable[..., tuple[LMCacheMPSchedulerAdapter, list[Client]]]

# Heartbeats the adapters under test created, in creation order.
HEARTBEATS: list[NoopHeartbeatThread] = []


@pytest.fixture
def make_adapter(monkeypatch: pytest.MonkeyPatch) -> Iterator[AdapterFactory]:
    """Construct public adapters against controllable old-peer clients."""
    adapters: list[LMCacheMPSchedulerAdapter] = []
    HEARTBEATS.clear()
    monkeypatch.setattr(adapter_module, "HeartbeatThread", NoopHeartbeatThread)

    def create(
        count: int = 1,
        timeout: float = 5,
        nonblocking: bool | str | None = None,
        extra_config: dict[str, Any] | None = None,
        engine_id: str | None = None,
        pipeline: bool = False,
    ) -> tuple[LMCacheMPSchedulerAdapter, list[Client]]:
        """Return a scheduler and its per-server RPC stubs."""
        clients = [Client(2 if pipeline else 1) for _ in range(count)]
        urls = {f"tcp://test-{index}": client for index, client in enumerate(clients)}
        monkeypatch.setattr(
            adapter_module.RequestClientFactory,
            "create",
            lambda url, **kwargs: urls[url],
        )
        adapter = LMCacheMPSchedulerAdapter(
            list(urls),
            None,
            "model",
            16,
            ParallelStrategy(2 * count, 0, 2, count, count)
            if pipeline
            else ParallelStrategy(count, 0, count, 1, count),
            mq_timeout=timeout,
            extra_config=extra_config
            if nonblocking is None
            else {
                "lmcache.mp.nonblocking_lookup_status": nonblocking,
                "lmcache.mp.mq_timeout": timeout,
            },
            engine_id=engine_id,
        )
        adapters.append(adapter)
        return adapter, clients

    yield create
    for adapter in adapters:
        adapter.shutdown()


def submit(adapter: LMCacheMPSchedulerAdapter, clients: list[Client]) -> None:
    """Submit one salted request and complete its LOOKUP acknowledgements."""
    adapter.maybe_submit_lookup_request(
        "r",
        pack_token_ids(range(256)),
        cache_salt="tenant",
        request_configs={"tag": "value"},
    )
    for client in clients:
        client.ack.set_result(None)


def test_reserving_last_token_preserves_full_request_identity(
    make_adapter: AdapterFactory,
) -> None:
    """A lookup cap changes the queried prefix, not the request token IDs."""
    adapter, (client,) = make_adapter()
    token_ids = list(range(128))

    adapter.maybe_submit_lookup_request(
        "r",
        pack_token_ids(token_ids),
        reserve_last_token=True,
    )

    assert len(client.lookups) == 1
    key = client.lookups[0]
    assert key.end == 64
    assert key.token_bytes == pack_token_ids(token_ids)


def resolved(adapter: LMCacheMPSchedulerAdapter) -> int:
    """Observe a completed response across bounded scheduler ticks."""
    for _ in range(5):
        result = adapter.check_lookup_result("r")
        if result is not None:
            return result
    raise AssertionError("completed status did not become observable")


@pytest.mark.parametrize("setting", [False, "false"])
def test_explicit_blocking_status_reply_is_consumed_in_the_same_callback(
    make_adapter: AdapterFactory, setting: bool | str
) -> None:
    adapter, (client,) = make_adapter(nonblocking=setting)
    waiting = threading.Event()
    done = threading.Event()
    results: list[int | None] = []
    errors: list[BaseException] = []
    waits: list[float | None] = []

    class StatusFuture(MessagingFuture[Any]):
        def wait(self, timeout: float | None = None) -> bool:
            """Signal that the callback waits for this actual RPC future."""
            waits.append(timeout)
            waiting.set()
            return super().wait(timeout)

    status = StatusFuture()
    client.replies = deque([status])
    submit(adapter, [client])

    def check() -> None:
        try:
            results.append(adapter.check_lookup_result("r"))
        except BaseException as error:
            errors.append(error)
        finally:
            done.set()

    thread = threading.Thread(target=check)
    thread.start()
    try:
        assert waiting.wait(1)
        assert not done.is_set()
        status.set_result(PrefetchStatus(2 * 64))
        assert done.wait(1)
        assert not errors and results == [128]
        assert client.queries == ["r"]
        assert waits[0] is not None and 0 < waits[0] <= 5
    finally:
        status.set_result(PrefetchStatus(2 * 64))
        thread.join(timeout=6)
        assert not thread.is_alive()


@pytest.mark.parametrize(
    ("setting", "extra_config"),
    [(None, None), (None, {}), (True, None), ("true", None)],
)
def test_status_polling_is_nonblocking_by_default(
    make_adapter: AdapterFactory,
    setting: bool | str | None,
    extra_config: dict[str, Any] | None,
) -> None:
    adapter, (client,) = make_adapter(nonblocking=setting, extra_config=extra_config)
    submit(adapter, [client])
    assert adapter.check_lookup_result("r") is None
    assert client.queries == ["r"]
    client.status.set_result(PrefetchStatus(2 * 64))
    assert adapter.check_lookup_result("r") == 128
    assert client.queries == ["r"]


def test_blocking_status_none_defers_and_zero_is_cached(
    make_adapter: AdapterFactory,
) -> None:
    adapter, (client,) = make_adapter(nonblocking=False)
    client.replies = deque([ready(PrefetchStatus()), ready(PrefetchStatus(0))])
    adapter.maybe_submit_lookup_request("r", pack_token_ids(range(256)))
    assert adapter.check_lookup_result("r") is None
    assert not client.queries
    client.ack.set_result(None)
    assert client.queries == ["r"]
    assert adapter.check_lookup_result("r") == 0
    assert adapter.check_lookup_result("r") == 0
    assert client.queries == ["r", "r"]


def test_blocking_mode_preserves_nonblocking_lookup_ack(
    make_adapter: AdapterFactory,
) -> None:
    adapter, (client,) = make_adapter(nonblocking=False)
    adapter.maybe_submit_lookup_request("r", pack_token_ids(range(256)))
    assert adapter.check_lookup_result("r") is None
    assert not client.queries


def test_blocking_status_timeout_preserves_unhealthy_result(
    make_adapter: AdapterFactory,
) -> None:
    adapter, (client,) = make_adapter(nonblocking=False, timeout=0)
    submit(adapter, [client])
    client.replies = deque([MessagingFuture()])
    assert adapter.check_lookup_result("r") == 0
    assert not adapter.is_healthy


def test_ack_ordering_and_one_status_in_flight_per_server(
    make_adapter: AdapterFactory,
) -> None:
    adapter, clients = make_adapter(2)
    adapter.maybe_submit_lookup_request("r", pack_token_ids(range(256)))
    assert adapter.check_lookup_result("r") is None
    assert not any(client.queries for client in clients)
    clients[0].ack.set_result(None)
    for _ in range(10):
        adapter.maybe_submit_lookup_request("r", pack_token_ids(range(256)))
        assert adapter.check_lookup_result("r") is None
    assert all(len(client.lookups) == 1 for client in clients)
    assert clients[0].queries == ["r"] and not clients[1].queries
    clients[1].ack.set_result(None)
    for _ in range(10):
        assert adapter.check_lookup_result("r") is None
    assert all(client.queries == ["r"] for client in clients)
    clients[0].status.set_result(PrefetchStatus(2 * 64))
    for _ in range(10):
        assert adapter.check_lookup_result("r") is None
    clients[1].status.set_result(PrefetchStatus(2 * 64))
    assert resolved(adapter) == 128
    assert [adapter.check_lookup_result("r") for _ in range(5)] == [128] * 5
    assert all(client.queries == ["r"] for client in clients)


def test_status_is_sent_when_its_own_server_acks(
    make_adapter: AdapterFactory,
) -> None:
    adapter, clients = make_adapter(2)
    adapter.maybe_submit_lookup_request("r", pack_token_ids(range(256)))
    clients[0].ack.set_result(None)
    assert clients[0].queries == ["r"] and not clients[1].queries
    clients[1].ack.set_result(None)
    assert all(client.queries == ["r"] for client in clients)
    for client in clients:
        client.status.set_result(PrefetchStatus(2 * 64))
    assert adapter.check_lookup_result("r") == 128


def test_end_session_waits_for_a_status_query_sent_on_ack(
    make_adapter: AdapterFactory,
) -> None:
    adapter, (client,) = make_adapter()
    ends_when_waited: list[list[str]] = []

    class StatusFuture(MessagingFuture[Any]):
        def wait(self, timeout: float | None = None) -> bool:
            ends_when_waited.append(list(client.ends))
            return True

    client.replies = deque([StatusFuture()])
    adapter.maybe_submit_lookup_request("r", pack_token_ids(range(256)))
    client.ack.set_result(None)
    assert client.queries == ["r"]

    adapter.end_session("r")
    assert ends_when_waited == [[]]
    assert client.ends == ["r"]


def test_no_status_query_after_cleanup(make_adapter: AdapterFactory) -> None:
    adapter, (client,) = make_adapter()
    adapter.maybe_submit_lookup_request("r", pack_token_ids(range(256)))
    adapter.cleanup_lookup_result("r")
    client.ack.set_result(None)
    assert not client.queries
    assert adapter.check_lookup_result("r") == 0


def test_timed_out_lookup_stays_a_miss_after_recovery(
    make_adapter: AdapterFactory, monkeypatch: pytest.MonkeyPatch
) -> None:
    now = [10.0]
    monkeypatch.setattr(adapter_module.time, "monotonic", lambda: now[0])
    adapter, (client,) = make_adapter(timeout=5)
    adapter.maybe_submit_lookup_request("r", pack_token_ids(range(256)))
    now[0] = 15.1
    assert adapter.check_lookup_result("r") == 0
    assert not adapter.is_healthy

    # The heartbeat brings the server back, then the late ack lands.
    for heartbeat in HEARTBEATS:
        heartbeat.health_event.set()
    client.ack.set_result(None)
    assert adapter.check_lookup_result("r") == 0
    assert not client.queries

    adapter.end_session("r")
    assert adapter.is_healthy
    assert client.ends == ["r"]


@pytest.mark.parametrize("chunks", [0, 2])
def test_none_is_unresolved_and_terminal_zero_is_cached(
    make_adapter: AdapterFactory, chunks: int
) -> None:
    adapter, (client,) = make_adapter()
    submit(adapter, [client])
    client.status.set_result(PrefetchStatus())
    final = CheckedFuture()
    client.replies.append(final)
    for _ in range(5):
        assert adapter.check_lookup_result("r") is None
    assert client.queries == ["r", "r"]
    final.set_result(PrefetchStatus(chunks * 64))
    assert resolved(adapter) == chunks * 64
    assert adapter.check_lookup_result("r") == chunks * 64
    assert client.queries == ["r", "r"]


def test_inflight_status_is_request_scoped(make_adapter: AdapterFactory) -> None:
    adapter, (client,) = make_adapter()
    other = CheckedFuture()
    client.replies.append(other)
    for request_id in ("a", "b"):
        adapter.maybe_submit_lookup_request(request_id, pack_token_ids(range(256)))
    client.ack.set_result(None)
    for _ in range(3):
        assert adapter.check_lookup_result("a") is None
        assert adapter.check_lookup_result("b") is None
    other.set_result(PrefetchStatus(2 * 64))
    assert adapter.check_lookup_result("b") == 128
    assert adapter.check_lookup_result("a") is None
    client.status.set_result(PrefetchStatus(0))
    assert adapter.check_lookup_result("a") == 0
    assert client.queries == ["a", "b"]


def test_status_deadline_does_not_restart_on_poll(
    make_adapter: AdapterFactory, monkeypatch: pytest.MonkeyPatch
) -> None:
    now = [10.0]
    monkeypatch.setattr(adapter_module.time, "monotonic", lambda: now[0])
    adapter, (client,) = make_adapter(timeout=5)
    submit(adapter, [client])
    assert adapter.check_lookup_result("r") is None
    for value in (11.0, 13.0, 14.9):
        now[0] = value
        assert adapter.check_lookup_result("r") is None
    now[0] = 15.1
    assert adapter.check_lookup_result("r") == 0
    assert not adapter.is_healthy
    assert client.queries == ["r"]


def test_long_wait_for_a_check_keeps_a_responsive_server_healthy(
    make_adapter: AdapterFactory, monkeypatch: pytest.MonkeyPatch
) -> None:
    now = [10.0]
    monkeypatch.setattr(adapter_module.time, "monotonic", lambda: now[0])
    adapter, (client,) = make_adapter(timeout=5)
    requery = CheckedFuture()
    client.replies = deque([ready(PrefetchStatus()), requery])
    submit(adapter, [client])

    # The scheduler does not check the waiting request for longer than the
    # timeout; the server already answered the first query.
    now[0] = 70.0
    assert adapter.check_lookup_result("r") is None
    assert adapter.is_healthy
    assert client.queries == ["r", "r"]

    requery.set_result(PrefetchStatus(2 * 64))
    assert adapter.check_lookup_result("r") == 128


def test_status_exception_is_requeried_without_raising(
    make_adapter: AdapterFactory,
) -> None:
    adapter, (client,) = make_adapter()
    submit(adapter, [client])
    client.status.set_exception(RuntimeError("status failed"))
    client.replies.append(ready(PrefetchStatus(2 * 64)))
    assert adapter.check_lookup_result("r") == 128
    assert client.queries == ["r", "r"]
    assert adapter.is_healthy


def test_pipeline_miss_releases_only_the_stage_that_hit(
    make_adapter: AdapterFactory,
) -> None:
    """A partial PP hit is unusable. Release it under its original stage key."""
    adapter, clients = make_adapter(2, pipeline=True)
    submit(adapter, clients)
    clients[0].status.set_result(PrefetchStatus(0))
    clients[1].status.set_result(PrefetchStatus(128))
    assert resolved(adapter) == 0
    first, second = (c.lookups[0].model_name for c in clients)
    assert first != second
    assert not clients[0].frees
    assert [(k.model_name, k.start, k.end) for k in clients[1].frees] == [
        (second, 0, 128)
    ]


def test_pipeline_different_boundaries_release_both_hits(
    make_adapter: AdapterFactory,
) -> None:
    """A longer stage may retain recurrent state only at its own boundary."""
    adapter, clients = make_adapter(2, pipeline=True)
    adapter.maybe_submit_lookup_request(
        "r", pack_token_ids(range(256)), start=64, cache_salt="tenant"
    )
    for client, end in zip(clients, (128, 192), strict=True):
        client.ack.set_result(None)
        client.status.set_result(PrefetchStatus(end, 256))
    assert resolved(adapter) == 0
    assert adapter.get_full_hit_tokens("r") == 256  # Advisory, never restored.
    for client, end in zip(clients, (128, 192), strict=True):
        assert [(k.model_name, k.start, k.end) for k in client.frees] == [
            (client.lookups[0].model_name, 64, end)
        ]


@pytest.mark.parametrize("hits", [(128, 192), (192, 128), (209, 136)])
def test_pipeline_retry_keeps_only_exact_reads(
    make_adapter: AdapterFactory, hits: tuple[int, int]
) -> None:
    """A shorter boundary needs its own recurrent and window state on every stage."""
    adapter, clients = make_adapter(2, pipeline=True, engine_id="pipeline")
    changing = clients[0] if hits[1] == 128 else clients[1]
    changing.free_ack = CheckedFuture()
    adapter.maybe_submit_lookup_request(
        "r", pack_token_ids(range(256)), cache_salt="tenant", include_unfull_chunk=True
    )
    for client, end in zip(clients, hits, strict=True):
        client.replies.append(ready(PrefetchStatus(128)))
        client.ack.set_result(None)
        client.status.set_result(PrefetchStatus(end))
    assert adapter.check_lookup_result("r") is None
    assert all(len(client.lookups) == 1 for client in clients)
    changing.free_ack.set_result(None)
    assert resolved(adapter) == 128
    assert adapter.get_full_hit_tokens("r") == 128
    for client, end in zip(clients, hits, strict=True):
        if end == 128:
            # The exact read stays pinned for retrieval.
            assert len(client.lookups) == len(client.queries) == 1
            assert not client.frees
            continue
        first, retry = client.lookups
        assert retry.model_name == first.model_name
        assert retry.cache_salt == "tenant" and retry.token_bytes == first.token_bytes
        assert (retry.start, retry.end) == (0, 128)
        assert client.lookup_engine_id == "pipeline"
        assert [(key.start, key.end) for key in client.frees] == [(0, end)]


def test_pipeline_recheck_stops_after_a_second_mismatch(
    make_adapter: AdapterFactory,
) -> None:
    """Eviction racing the retry must release its locks and force recompute."""
    adapter, clients = make_adapter(2, pipeline=True)
    adapter.maybe_submit_lookup_request("r", pack_token_ids(range(256)))
    for client, end in zip(clients, (128, 192), strict=True):
        client.replies.append(ready(PrefetchStatus(64)))
        client.ack.set_result(None)
        client.status.set_result(PrefetchStatus(end))
    assert resolved(adapter) == 0
    assert [[key.end for key in client.frees] for client in clients] == [
        [128],
        [192, 64],
    ]
    assert [len(client.lookups) for client in clients] == [1, 2]


@pytest.mark.parametrize("cancel", [False, True])
def test_pipeline_recheck_requires_successful_release_and_a_live_request(
    make_adapter: AdapterFactory, cancel: bool
) -> None:
    """A cancelled request or failed unlock cannot acquire a second set of locks."""
    adapter, clients = make_adapter(2, pipeline=True)
    clients[1].free_ack = CheckedFuture()
    adapter.maybe_submit_lookup_request("r", pack_token_ids(range(256)))
    for client, end in zip(clients, (128, 192), strict=True):
        client.ack.set_result(None)
        client.status.set_result(PrefetchStatus(end))
    assert adapter.check_lookup_result("r") is None
    if cancel:
        adapter.cleanup_lookup_result("r")
        clients[1].free_ack.set_result(None)
    else:
        clients[1].free_ack.set_exception(RuntimeError("cannot release"))
    assert resolved(adapter) == 0
    assert all(len(c.lookups) == 1 for c in clients)
    assert [[k.end for k in c.frees] for c in clients] == [[128], [192]]


def test_pipeline_failed_release_still_drains_the_other_stage(
    make_adapter: AdapterFactory,
) -> None:
    """A failed release must not make the other release invisible to cleanup."""
    adapter, clients = make_adapter(2, pipeline=True)
    for client in clients:
        client.free_ack = CheckedFuture()
    submit(adapter, clients)
    clients[0].status.set_result(PrefetchStatus(136))
    clients[1].status.set_result(PrefetchStatus(192))
    clients[0].free_ack.set_exception(RuntimeError("release failed"))
    assert adapter.check_lookup_result("r") is None
    clients[1].free_ack.set_result(None)
    assert resolved(adapter) == 0
    assert all(len(client.lookups) == 1 for client in clients)


@pytest.mark.parametrize("cancel", [True, False])
def test_pipeline_interrupted_lookup_releases_only_confirmed_reads(
    make_adapter: AdapterFactory, monkeypatch: pytest.MonkeyPatch, cancel: bool
) -> None:
    """Losing the other stage must not strand the first stage's read locks."""
    now = [10.0]
    monkeypatch.setattr(adapter_module.time, "monotonic", lambda: now[0])
    adapter, clients = make_adapter(2, pipeline=True, timeout=5)
    adapter.maybe_submit_lookup_request(
        "r", pack_token_ids(range(256)), start=64, cache_salt="tenant"
    )
    for client in clients:
        client.ack.set_result(None)
    clients[0].status.set_result(PrefetchStatus(128))
    if cancel:
        adapter.cleanup_lookup_result("r")
    else:
        now[0] += 6
    assert adapter.check_lookup_result("r") == 0
    adapter.cleanup_lookup_result("r")
    (key,) = clients[0].frees
    assert (key.start, key.end, key.cache_salt) == (64, 128, "tenant")
    assert key.model_name == clients[0].lookups[0].model_name
    assert not clients[1].frees


@pytest.mark.parametrize("cancel", [True, False])
def test_pipeline_interrupted_recheck_releases_the_confirmed_stage(
    make_adapter: AdapterFactory, monkeypatch: pytest.MonkeyPatch, cancel: bool
) -> None:
    """A resolved stage has locks even when its peer times out or is cancelled."""
    now = [10.0]
    monkeypatch.setattr(adapter_module.time, "monotonic", lambda: now[0])
    adapter, clients = make_adapter(2, pipeline=True, timeout=5)
    submit(adapter, clients)
    clients[1].replies.append(CheckedFuture())
    clients[0].status.set_result(PrefetchStatus(128))
    clients[1].status.set_result(PrefetchStatus(192))
    assert adapter.check_lookup_result("r") is None
    assert [len(client.queries) for client in clients] == [1, 2]
    if cancel:
        adapter.cleanup_lookup_result("r")
    else:
        now[0] += 6
    assert adapter.check_lookup_result("r") == 0
    assert [key.end for key in clients[0].frees] == [128]
    assert [key.end for key in clients[1].frees] == [192]


def test_pipeline_cancel_sees_completed_recheck_before_its_callback(
    make_adapter: AdapterFactory,
) -> None:
    """Closing can race a completed reply whose status callback has not run yet."""
    adapter, clients = make_adapter(2, pipeline=True)
    submit(adapter, clients)
    received = CheckedFuture()
    received.add_done_callback(lambda _: adapter.cleanup_lookup_result("r"))
    clients[0].replies.append(received)
    clients[1].replies.append(CheckedFuture())
    clients[0].status.set_result(PrefetchStatus(136))
    clients[1].status.set_result(PrefetchStatus(192))
    assert adapter.check_lookup_result("r") is None
    received.set_result(PrefetchStatus(64))

    assert adapter.check_lookup_result("r") == 0
    assert [key.end for key in clients[0].frees] == [136, 64]
    assert [key.end for key in clients[1].frees] == [192]


@pytest.mark.parametrize("hits", [(144, 128), (128, 144), (144, 136)])
def test_pipeline_tail_mismatch_keeps_same_full_chunks(
    make_adapter: AdapterFactory, hits: tuple[int, int]
) -> None:
    """Only tails differ. Both stages locked the same full chunks and state."""
    adapter, clients = make_adapter(2, pipeline=True)
    adapter.maybe_submit_lookup_request(
        "r", pack_token_ids(range(150)), start=64, include_unfull_chunk=True
    )
    for client, hit in zip(clients, hits, strict=True):
        client.ack.set_result(None)
        client.status.set_result(PrefetchStatus(hit))

    assert resolved(adapter) == 128
    for client, hit in zip(clients, hits, strict=True):
        assert [(k.model_name, k.start, k.end) for k in client.frees] == (
            [(client.lookups[0].model_name, 128, hit)] if hit > 128 else []
        )


def test_pipeline_cancellation_releases_each_stage_key(
    make_adapter: AdapterFactory,
) -> None:
    adapter, clients = make_adapter(2, pipeline=True, engine_id="pp-engine")
    submit(adapter, clients)
    for client in reversed(clients):
        client.status.set_result(PrefetchStatus(128))
    assert resolved(adapter) == 128
    assert all(c.lookup_engine_id == "pp-engine" and not c.frees for c in clients)
    adapter.free_lookup_locks(pack_token_ids(range(256)), 0, 128, "r", "tenant")
    for client in clients:
        assert client.frees[0].model_name == client.lookups[0].model_name
        assert client.frees[0].cache_salt == "tenant"


def test_unequal_hits_release_only_excess_tail_once(
    make_adapter: AdapterFactory,
) -> None:
    adapter, clients = make_adapter(2, engine_id="replica")
    submit(adapter, clients)
    for client, chunks in zip(clients, (4, 2), strict=True):
        client.status.set_result(PrefetchStatus(chunks * 64))
    assert resolved(adapter) == 128
    assert [adapter.check_lookup_result("r") for _ in range(5)] == [128] * 5
    assert [(key.start, key.end) for key in clients[0].frees] == [(128, 256)]
    assert not clients[1].frees
    assert all(client.queries == ["r"] for client in clients)
    assert all(client.lookup_engine_id == "replica" for client in clients)
    assert clients[0].lookups[0].request_configs == {"tag": "value"}


def test_cleanup_discards_old_status_before_request_id_reuse(
    make_adapter: AdapterFactory,
) -> None:
    adapter, (client,) = make_adapter()
    submit(adapter, [client])
    assert adapter.check_lookup_result("r") is None
    adapter.cleanup_lookup_result("r")
    adapter.cleanup_lookup_result("r")
    assert adapter.check_lookup_result("r") == 0
    client.replies.append(ready(PrefetchStatus(0)))
    adapter.maybe_submit_lookup_request("r", pack_token_ids(range(256)))
    client.status.set_result(PrefetchStatus(4 * 64))
    assert resolved(adapter) == 0
    assert len(client.lookups) == 2 and client.queries == ["r", "r"]
    assert not client.frees


@pytest.mark.parametrize("reply", [None, 2])
def test_end_waits_for_already_sent_status_only(
    make_adapter: AdapterFactory, reply: int | None
) -> None:
    adapter, (client,) = make_adapter()
    submit(adapter, [client])
    assert adapter.check_lookup_result("r") is None
    done = threading.Event()
    errors: list[BaseException] = []

    def finish() -> None:
        try:
            adapter.end_session("r")
        except BaseException as error:
            errors.append(error)
        finally:
            done.set()

    thread = threading.Thread(target=finish)
    thread.start()
    try:
        assert not done.wait(0.05)
        assert not client.ends
        client.status.set_result(PrefetchStatus(reply))
        assert done.wait(1)
        assert not errors
        assert client.queries == ["r"] and client.ends == ["r"]
        assert not client.frees
        assert not client.end_ack.query()
    finally:
        client.status.set_result(PrefetchStatus(reply))
        thread.join(timeout=6)
        assert not thread.is_alive()


def test_unfull_chunk_lookup_sends_its_length_and_is_answered_in_tokens(
    make_adapter: AdapterFactory,
) -> None:
    """With the last token reserved the lookup covers P - 1 tokens, unaligned,
    and the server's count is a token count: the hit may stop inside a chunk, at
    an unfull chunk's boundary."""
    adapter, (client,) = make_adapter()
    adapter.maybe_submit_lookup_request(
        "r",
        pack_token_ids(range(150)),
        reserve_last_token=True,
        include_unfull_chunk=True,
    )

    key = client.lookups[0]
    assert key.end == 149
    client.ack.set_result(None)
    client.status.set_result(PrefetchStatus(144))
    assert resolved(adapter) == 144


def test_servers_hitting_different_unfull_chunks_keep_their_full_chunks(
    make_adapter: AdapterFactory,
) -> None:
    adapter, clients = make_adapter(2)
    adapter.maybe_submit_lookup_request(
        "r", pack_token_ids(range(150)), include_unfull_chunk=True
    )
    for client, hit in zip(clients, (144, 136), strict=True):
        client.ack.set_result(None)
        client.status.set_result(PrefetchStatus(hit))

    assert resolved(adapter) == 128
    assert [(key.start, key.end) for client in clients for key in client.frees] == [
        (128, 144),
        (128, 136),
    ]
