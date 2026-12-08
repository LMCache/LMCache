# SPDX-License-Identifier: Apache-2.0
"""Public adapter contracts for nonblocking status polling."""

# Standard
from collections import deque
from collections.abc import Callable, Iterator
from typing import Any
import threading
import time

# Third Party
import pytest

# First Party
from lmcache.integration.vllm import vllm_multi_process_adapter as adapter_module
from lmcache.integration.vllm.vllm_multi_process_adapter import (
    LMCacheMPSchedulerAdapter,
    ParallelStrategy,
)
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

    def __init__(self) -> None:
        self.ack = CheckedFuture()
        self.status = CheckedFuture()
        self.replies: deque[MessagingFuture[Any]] = deque([self.status])
        self.lookups: list[Any] = []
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

    def lookup(self, key: Any, tp_size: int) -> MessagingFuture[Any]:
        """Record submission and return its controllable acknowledgement."""
        assert key.world_size == 1 and tp_size == 1
        self.lookups.append(key)
        return self.ack

    def query_prefetch_status(self, request_id: str) -> MessagingFuture[Any]:
        """Return the next explicitly prepared status response."""
        self.queries.append(request_id)
        assert self.replies, "duplicate status RPC while previous one is pending"
        return self.replies.popleft()

    def free_lookup_locks(self, key: Any, tp_size: int) -> MessagingFuture[Any]:
        """Record released ranges and expose their acknowledgement."""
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
    ) -> tuple[LMCacheMPSchedulerAdapter, list[Client]]:
        """Return a scheduler and its per-server RPC stubs."""
        clients = [Client() for _ in range(count)]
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
            ParallelStrategy(count, 0, count, 1, count),
            mq_timeout=timeout,
            extra_config=extra_config
            if nonblocking is None
            else {
                "lmcache.mp.nonblocking_lookup_status": nonblocking,
                "lmcache.mp.mq_timeout": timeout,
            },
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
        status.set_result(2 * 64)
        assert done.wait(1)
        assert not errors and results == [128]
        assert client.queries == ["r"]
        assert waits[0] is not None and 0 < waits[0] <= 5
    finally:
        status.set_result(2 * 64)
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
    client.status.set_result(2 * 64)
    assert adapter.check_lookup_result("r") == 128
    assert client.queries == ["r"]


def test_blocking_status_none_defers_and_zero_is_cached(
    make_adapter: AdapterFactory,
) -> None:
    adapter, (client,) = make_adapter(nonblocking=False)
    client.replies = deque([ready(None), ready(0)])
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
    clients[0].status.set_result(2 * 64)
    for _ in range(10):
        assert adapter.check_lookup_result("r") is None
    clients[1].status.set_result(2 * 64)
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
        client.status.set_result(2 * 64)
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
    client.status.set_result(None)
    final = CheckedFuture()
    client.replies.append(final)
    for _ in range(5):
        assert adapter.check_lookup_result("r") is None
    assert client.queries == ["r", "r"]
    final.set_result(chunks * 64)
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
    other.set_result(2 * 64)
    assert adapter.check_lookup_result("b") == 128
    assert adapter.check_lookup_result("a") is None
    client.status.set_result(0)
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
    client.replies = deque([ready(None), requery])
    submit(adapter, [client])

    # The scheduler does not check the waiting request for longer than the
    # timeout; the server already answered the first query.
    now[0] = 70.0
    assert adapter.check_lookup_result("r") is None
    assert adapter.is_healthy
    assert client.queries == ["r", "r"]

    requery.set_result(2 * 64)
    assert adapter.check_lookup_result("r") == 128


def test_status_exception_is_requeried_without_raising(
    make_adapter: AdapterFactory,
) -> None:
    adapter, (client,) = make_adapter()
    submit(adapter, [client])
    client.status.set_exception(RuntimeError("status failed"))
    client.replies.append(ready(2 * 64))
    assert adapter.check_lookup_result("r") == 128
    assert client.queries == ["r", "r"]
    assert adapter.is_healthy


def test_unequal_hits_release_only_excess_tail_once(
    make_adapter: AdapterFactory,
) -> None:
    adapter, clients = make_adapter(2)
    submit(adapter, clients)
    for client, chunks in zip(clients, (4, 2), strict=True):
        client.status.set_result(chunks * 64)
    assert resolved(adapter) == 128
    assert [adapter.check_lookup_result("r") for _ in range(5)] == [128] * 5
    assert [(key.start, key.end) for key in clients[0].frees] == [(128, 256)]
    assert not clients[1].frees
    assert all(client.queries == ["r"] for client in clients)


def test_cleanup_discards_old_status_before_request_id_reuse(
    make_adapter: AdapterFactory,
) -> None:
    adapter, (client,) = make_adapter()
    submit(adapter, [client])
    assert adapter.check_lookup_result("r") is None
    adapter.cleanup_lookup_result("r")
    adapter.cleanup_lookup_result("r")
    assert adapter.check_lookup_result("r") == 0
    client.replies.append(ready(0))
    adapter.maybe_submit_lookup_request("r", pack_token_ids(range(256)))
    client.status.set_result(4 * 64)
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
        client.status.set_result(reply)
        assert done.wait(1)
        assert not errors
        assert client.queries == ["r"] and client.ends == ["r"]
        assert not client.frees
        assert not client.end_ack.query()
    finally:
        client.status.set_result(reply)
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
    client.status.set_result(144)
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
        client.status.set_result(hit)

    assert resolved(adapter) == 128
    assert [(key.start, key.end) for client in clients for key in client.frees] == [
        (128, 144),
        (128, 136),
    ]


@pytest.mark.parametrize(
    ("num_tokens", "start"),
    [(256, 256), (40, 0)],
    ids=["engine-covered", "shorter-than-a-chunk"],
)
def test_empty_range_lookup_is_answered_before_its_reply(
    make_adapter: AdapterFactory, num_tokens: int, start: int
) -> None:
    """A lookup of no chunks has nothing to wait for: nothing can be loaded."""
    adapter, _ = make_adapter()
    adapter.maybe_submit_lookup_request(
        "r", pack_token_ids(range(num_tokens)), start=start
    )
    assert adapter.check_lookup_result("r") == 0


def test_non_empty_lookup_still_waits_for_its_reply(
    make_adapter: AdapterFactory,
) -> None:
    adapter, _ = make_adapter()
    adapter.maybe_submit_lookup_request("r", pack_token_ids(range(256)), start=192)
    assert adapter.check_lookup_result("r") is None


@pytest.mark.parametrize("start", [0, 128], ids=["shorter-than-a-chunk", "covered"])
def test_an_unfull_chunk_lookup_still_waits_for_its_reply(
    make_adapter: AdapterFactory, start: int
) -> None:
    """With the unfull chunk included the range ends past the last whole chunk.

    That tail may be loadable, so the lookup is not answered early.
    """
    adapter, _ = make_adapter()
    adapter.maybe_submit_lookup_request(
        "r", pack_token_ids(range(150)), include_unfull_chunk=True, start=start
    )
    assert adapter.check_lookup_result("r") is None


@pytest.mark.parametrize("reply", [256, 0], ids=["served", "declined"])
def test_early_answered_lookup_still_settles_with_the_server(
    make_adapter: AdapterFactory, reply: int
) -> None:
    """The status query still goes out, and later checks return its reply."""
    adapter, (client,) = make_adapter()
    adapter.maybe_submit_lookup_request("r", pack_token_ids(range(256)), start=256)
    assert adapter.check_lookup_result("r") == 0

    client.ack.set_result(None)
    assert client.queries == ["r"]
    client.status.set_result(reply)

    assert adapter.check_lookup_result("r") == reply


def test_cleanup_before_the_ack_still_retires_the_server_job(
    make_adapter: AdapterFactory,
) -> None:
    """Only the status query removes the server's job for an empty lookup."""
    adapter, (client,) = make_adapter()
    adapter.maybe_submit_lookup_request("r", pack_token_ids(range(256)), start=256)
    assert adapter.check_lookup_result("r") == 0
    adapter.cleanup_lookup_result("r")

    client.ack.set_result(None)

    assert client.queries == ["r"]
    assert not client.frees


def test_no_new_lookup_while_the_previous_one_retires(
    make_adapter: AdapterFactory,
) -> None:
    """A status query names only the request, so two lookups must not overlap.

    While the old lookup is unanswered the request reads a miss; once it is
    answered a new lookup goes out.
    """
    adapter, (client,) = make_adapter()
    tokens = pack_token_ids(range(256))
    adapter.maybe_submit_lookup_request("r", tokens, start=256)
    adapter.cleanup_lookup_result("r")

    assert not adapter.maybe_submit_lookup_request("r", tokens)
    assert adapter.check_lookup_result("r") == 0
    assert len(client.lookups) == 1

    client.ack.set_result(None)
    client.status.set_result(4)
    client.replies.append(CheckedFuture())
    assert adapter.maybe_submit_lookup_request("r", tokens)
    assert len(client.lookups) == 2


def test_an_unanswered_retiring_lookup_times_out_like_any_lookup(
    make_adapter: AdapterFactory,
) -> None:
    """A timeout marks the server unhealthy while its RPC still owns the ID."""
    adapter, (client,) = make_adapter(timeout=0.05)
    tokens = pack_token_ids(range(256))
    adapter.maybe_submit_lookup_request("r", tokens, start=256)
    adapter.cleanup_lookup_result("r")

    time.sleep(0.1)

    assert not adapter.maybe_submit_lookup_request("r", tokens)
    assert not adapter.is_healthy
    HEARTBEATS[0].health_event.set()
    assert not adapter.maybe_submit_lookup_request("r", tokens)
    client.ack.set_result(None)
    client.ack = CheckedFuture()
    assert adapter.maybe_submit_lookup_request("r", tokens)
    assert len(client.lookups) == 2


def test_end_session_waits_for_a_retired_lookup(
    make_adapter: AdapterFactory,
) -> None:
    """A retired lookup's LOOKUP or status query would recreate an ended session.

    END_SESSION therefore goes out with the next adapter call after that
    lookup has its result, without blocking the caller.
    """
    adapter, (client,) = make_adapter()
    adapter.maybe_submit_lookup_request("r", pack_token_ids(range(256)), start=256)
    assert adapter.check_lookup_result("r") == 0
    adapter.cleanup_lookup_result("r")

    adapter.end_session("r")
    assert not client.ends

    client.ack.set_result(None)
    client.status.set_result(4)
    adapter.end_session("other")
    assert client.ends == ["r", "other"]


def test_a_retired_lookup_re_sends_a_failed_status_query(
    make_adapter: AdapterFactory,
) -> None:
    """Later adapter calls advance a retired lookup like a scheduler check."""
    adapter, (client,) = make_adapter()
    tokens = pack_token_ids(range(256))
    adapter.maybe_submit_lookup_request("r", tokens, start=256)
    adapter.cleanup_lookup_result("r")
    retry = CheckedFuture()
    client.replies.append(retry)
    client.ack.set_result(None)
    client.status.set_exception(RuntimeError("status RPC failed"))

    client.replies.append(CheckedFuture())
    adapter.maybe_submit_lookup_request("other", pack_token_ids(range(64)))
    assert client.queries[:2] == ["r", "r"]

    retry.set_result(4)
    client.replies.append(CheckedFuture())
    assert adapter.maybe_submit_lookup_request("r", tokens)


@pytest.mark.parametrize("failed", [False, True], ids=["pending-result", "rpc-error"])
def test_expired_retired_lookup_does_not_requery(
    make_adapter: AdapterFactory, monkeypatch: pytest.MonkeyPatch, failed: bool
) -> None:
    """An expired retry must not race with the deferred session end."""
    now = 100.0
    monkeypatch.setattr(time, "monotonic", lambda: now)
    adapter, (client,) = make_adapter(timeout=5)
    adapter.maybe_submit_lookup_request("r", pack_token_ids(range(256)), start=256)
    adapter.cleanup_lookup_result("r")
    adapter.end_session("r")

    now += 1
    client.ack.set_result(None)
    if failed:
        client.status.set_exception(RuntimeError("status RPC failed"))
    else:
        client.status.set_result(None)
    client.replies.append(CheckedFuture())

    now += 5
    adapter.end_session("other")
    assert client.queries == ["r"]
    assert client.ends == ["r", "other"]


@pytest.mark.parametrize("end_requested", [False, True])
def test_expired_retirement_drains_a_status_rpc_before_reusing_the_id(
    make_adapter: AdapterFactory,
    monkeypatch: pytest.MonkeyPatch,
    end_requested: bool,
) -> None:
    """The status deadline is independent of retirement, even after timeout."""
    now = 100.0
    monkeypatch.setattr(time, "monotonic", lambda: now)
    adapter, (client,) = make_adapter(timeout=5)
    tokens = pack_token_ids(range(256))
    adapter.maybe_submit_lookup_request("r", tokens, start=256)
    adapter.cleanup_lookup_result("r")
    if end_requested:
        adapter.end_session("r")

    now += 4
    client.ack.set_result(None)
    now += 2
    client.ack = CheckedFuture()
    assert not adapter.maybe_submit_lookup_request("r", tokens)
    assert adapter.is_healthy
    assert not client.ends

    now += 4
    assert not adapter.maybe_submit_lookup_request("r", tokens)
    assert not adapter.is_healthy
    HEARTBEATS[0].health_event.set()
    assert not adapter.maybe_submit_lookup_request("r", tokens)

    client.status.set_result(256)
    if end_requested:
        assert not adapter.maybe_submit_lookup_request("r", tokens)
        assert client.ends == ["r"]
        client.end_ack.set_result(None)
    assert adapter.maybe_submit_lookup_request("r", tokens)
    assert len(client.lookups) == 2


def test_empty_lookup_reports_no_unconfirmed_hits_or_status_waits(
    make_adapter: AdapterFactory,
) -> None:
    """An early answer admits the request without claiming a cache hit."""

    class NonblockingStatus(CheckedFuture):
        def wait(self, timeout: float | None = None) -> bool:
            assert timeout == 0, "an empty-range lookup waited for status"
            return super().wait(timeout)

    adapter, (client,) = make_adapter(nonblocking=False)
    status = NonblockingStatus()
    client.replies = deque([status])
    adapter.maybe_submit_lookup_request("r", pack_token_ids(range(256)), start=256)
    client.ack.set_result(None)
    assert adapter.check_lookup_result("r") == 0
    status.set_result(256)
    assert adapter.check_lookup_result("r") == 256


def test_empty_lookup_with_mixed_server_results_has_no_tail_to_free(
    make_adapter: AdapterFactory,
) -> None:
    adapter, (served, declined) = make_adapter(count=2)
    adapter.maybe_submit_lookup_request("r", pack_token_ids(range(256)), start=256)
    served.ack.set_result(None)
    declined.ack.set_result(None)
    served.status.set_result(256)
    declined.status.set_result(0)

    assert adapter.check_lookup_result("r") == 0
    assert not served.frees
    assert not declined.frees
