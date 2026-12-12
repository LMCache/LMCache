# SPDX-License-Identifier: Apache-2.0
"""Regression tests for releasing unused lookup locks in LMCacheSDKContext."""

# Standard
from collections.abc import Iterator, Sequence
from contextlib import nullcontext
from types import SimpleNamespace
from typing import Any, cast

# First Party
from lmcache.sdk.context import LMCacheSDKContext


class _FakeFuture:
    def __init__(self, raise_timeout: bool = False) -> None:
        self._raise_timeout = raise_timeout

    def result(self, timeout: float | None = None) -> None:
        if self._raise_timeout:
            raise TimeoutError("timed out")


class _FakeReqClient:
    def __init__(
        self,
        events: list[tuple[Any, ...]],
        *,
        raise_timeout: bool = False,
    ) -> None:
        self.events = events
        self.raise_timeout = raise_timeout
        self.free_calls: list[tuple[Any, int]] = []

    def free_lookup_locks(self, lock_key: Any, world_size: int) -> _FakeFuture:
        self.free_calls.append((lock_key, world_size))
        self.events.append(("free", lock_key.request_id, lock_key.start, lock_key.end))
        return _FakeFuture(raise_timeout=self.raise_timeout)


class _FakeKey:
    def __init__(
        self,
        *,
        start: int,
        end: int,
        request_id: str,
        worker_id: int | None = None,
    ) -> None:
        self.start = start
        self.end = end
        self.request_id = request_id
        self.worker_id = worker_id

    def no_worker_id_version(self) -> "_FakeKey":
        return _FakeKey(
            start=self.start,
            end=self.end,
            request_id=self.request_id,
            worker_id=None,
        )


class _FakeTransferCtx:
    def __init__(self, events: list[tuple[Any, ...]]) -> None:
        self._events = events
        self.transfer_slot = nullcontext()

    def retrieve(self, key: Any, instance_id: int) -> tuple[str, None]:
        self._events.append(("transfer", key.request_id))
        return ("kv", None)


class _TestableSDKContext(LMCacheSDKContext):
    def __init__(
        self,
        events: list[tuple[Any, ...]],
        *,
        lookup_results: list[int] | None = None,
        chunk_size: int = 256,
        window_chunks: int = 0,
        raise_timeout: bool = False,
    ) -> None:
        self.req_client = _FakeReqClient(events, raise_timeout=raise_timeout)
        self._events = events
        self._window_chunks_val = window_chunks
        self._lookup_seq: Iterator[int] = iter(lookup_results or ())
        self._kind = cast(Any, SimpleNamespace(name="KV"))
        self._chunk_size = chunk_size
        self.instance_id = 0
        self._world_size = 1
        self._mq_timeout = 1.0
        self._read_ttl = 300
        self._req_client = cast(Any, self.req_client)
        self._transfer_ctx = cast(Any, _FakeTransferCtx(events))

    def _create_key(
        self,
        token_ids: list[int],
        start: int,
        end: int,
        request_id: str,
        cache_salt: str = "",
        request_configs: dict[str, object] | None = None,
        worker_id: int | None = None,
    ) -> Any:
        return _FakeKey(
            start=start,
            end=end,
            request_id=request_id,
            worker_id=worker_id,
        )

    def windowed_range(self, num_tokens: int) -> tuple[int, int]:
        if self._window_chunks_val <= 0:
            return 0, num_tokens
        win = self._window_chunks_val * self._chunk_size
        return max(0, num_tokens - win), min(num_tokens, win)

    def end_session(self, request_id: str, block_ids: list[int] | None = None) -> None:
        self._events.append(("end", request_id))

    def maybe_submit_lookup_request(
        self,
        request_id: str,
        token_ids: list[int],
        cache_salt: str = "",
        request_configs: dict[str, object] | None = None,
    ) -> None:
        return None

    def _await_lookup_result(self, request_id: str) -> int:
        return next(self._lookup_seq)

    def wait_for_lookup(
        self,
        request_id: str,
        tokens: Sequence[int],
        cache_salt: str = "",
        request_configs: dict[str, object] | None = None,
        total_tokens: int | None = None,
    ) -> int:
        return next(self._lookup_seq)


def test_lookup_positive_hit_releases_locks_before_end_session() -> None:
    events: list[tuple[Any, ...]] = []
    ctx = _TestableSDKContext(events, lookup_results=[512])

    hits = ctx.lookup(list(range(512)))

    assert hits == 512
    assert len(ctx.req_client.free_calls) == 1
    assert [e[0] for e in events] == ["free", "end"]
    assert events[0][2:] == (0, 512)
    assert events[0][1] == events[1][1]


def test_lookup_zero_hit_skips_free_lookup_locks() -> None:
    events: list[tuple[Any, ...]] = []
    ctx = _TestableSDKContext(events, lookup_results=[0])

    hits = ctx.lookup(list(range(512)))

    assert hits == 0
    assert ctx.req_client.free_calls == []
    assert [e[0] for e in events] == ["end"]


def test_retrieve_short_hit_releases_request_and_warmup_locks() -> None:
    events: list[tuple[Any, ...]] = []
    ctx = _TestableSDKContext(events, lookup_results=[256, 256])

    res = ctx.retrieve(list(range(512)), start_token_id=256)

    assert res is None
    assert len(ctx.req_client.free_calls) == 2
    assert [e[0] for e in events] == ["free", "end", "free", "end"]
    assert events[0][1].startswith("retrieve-")
    assert not events[0][1].startswith("retrieve-warmup-")
    assert events[0][2:] == (0, 256)
    assert events[2][1].startswith("retrieve-warmup-")
    assert events[2][2:] == (0, 256)


def test_retrieve_window_mismatch_releases_request_and_warmup_locks() -> None:
    events: list[tuple[Any, ...]] = []
    ctx = _TestableSDKContext(events, lookup_results=[512, 1024], window_chunks=1)

    res = ctx.retrieve(list(range(512)), start_token_id=0)

    assert res is None
    assert len(ctx.req_client.free_calls) == 2
    assert [e[0] for e in events] == ["free", "end", "free", "end"]
    assert events[0][2:] == (0, 1024)
    assert events[2][2:] == (0, 512)


def test_retrieve_normal_transfer_does_not_double_release_request_locks() -> None:
    events: list[tuple[Any, ...]] = []
    ctx = _TestableSDKContext(events, lookup_results=[512, 512])

    res = ctx.retrieve(list(range(512)), start_token_id=0)

    assert res == ("kv", None)
    assert len(ctx.req_client.free_calls) == 1
    assert [e[0] for e in events] == ["transfer", "end", "free", "end"]
    assert events[2][1].startswith("retrieve-warmup-")


def test_release_lookup_locks_timeout_still_ends_session() -> None:
    events: list[tuple[Any, ...]] = []
    ctx = _TestableSDKContext(events, lookup_results=[256], raise_timeout=True)

    hits = ctx.lookup(list(range(256)))

    assert hits == 256
    assert len(ctx.req_client.free_calls) == 1
    assert [e[0] for e in events] == ["free", "end"]


def test_retrieve_with_duck_typed_stub_context_releases_locks() -> None:
    events: list[tuple[Any, ...]] = []
    req_client = _FakeReqClient(events)

    class _DuckTypedStub:
        chunk_size = 256
        kind = SimpleNamespace(name="QUERY")
        instance_id = 0
        _world_size = 1
        _mq_timeout = 1.0
        _read_ttl = 300
        _req_client = req_client
        transfer_ctx = _FakeTransferCtx(events)
        _seq = iter([256, 256])

        def wait_for_lookup(
            self,
            request_id: str,
            tokens: Sequence[int],
            cache_salt: str = "",
            request_configs: dict[str, object] | None = None,
            total_tokens: int | None = None,
        ) -> int:
            return next(self._seq)

        def windowed_range(self, num_tokens: int) -> tuple[int, int]:
            return 0, num_tokens

        def end_session(self, request_id: str) -> None:
            events.append(("end", request_id))

        def _create_key(
            self,
            token_ids: list[int],
            start: int,
            end: int,
            request_id: str,
            cache_salt: str = "",
            request_configs: dict[str, object] | None = None,
            worker_id: int | None = None,
        ) -> Any:
            return _FakeKey(
                start=start,
                end=end,
                request_id=request_id,
                worker_id=worker_id,
            )

    res = LMCacheSDKContext.retrieve(
        cast(LMCacheSDKContext, _DuckTypedStub()),
        list(range(512)),
        start_token_id=256,
    )

    assert res is None
    assert len(req_client.free_calls) == 2
    assert [e[0] for e in events] == ["free", "end", "free", "end"]
