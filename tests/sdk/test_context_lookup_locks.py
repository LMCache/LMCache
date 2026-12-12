# SPDX-License-Identifier: Apache-2.0
"""Regression tests for releasing unused lookup locks in LMCacheSDKContext."""

# Standard
from contextlib import nullcontext
from types import SimpleNamespace
from typing import Any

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
        events: list[tuple[str, Any]],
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


def _make_ctx(
    *,
    events: list[tuple[str, Any]],
    chunk_size: int = 256,
    window_chunks: int = 0,
    raise_timeout: bool = False,
) -> tuple[LMCacheSDKContext, _FakeReqClient]:
    ctx = object.__new__(LMCacheSDKContext)
    req_client = _FakeReqClient(events, raise_timeout=raise_timeout)
    ctx._kind = SimpleNamespace(name="KV")
    ctx._chunk_size = chunk_size
    ctx.instance_id = "inst-0"
    ctx._world_size = 1
    ctx._mq_timeout = 1.0
    ctx._read_ttl = 300.0
    ctx._req_client = req_client
    ctx._transfer_ctx = SimpleNamespace(
        transfer_slot=nullcontext(),
        retrieve=lambda key, inst_id: (
            events.append(("transfer", key.request_id)),
            ("kv", None),
        )[1],
    )
    ctx._create_key = lambda **kw: _FakeKey(
        start=kw["start"],
        end=kw["end"],
        request_id=kw["request_id"],
        worker_id=kw.get("worker_id"),
    )
    ctx.windowed_range = lambda num_tokens: (
        (max(0, num_tokens - window_chunks * chunk_size), min(num_tokens, window_chunks * chunk_size))
        if window_chunks > 0
        else (0, num_tokens)
    )
    ctx.end_session = lambda req_id: events.append(("end", req_id))
    return ctx, req_client


def test_lookup_positive_hit_releases_locks_before_end_session() -> None:
    events: list[tuple[Any, ...]] = []
    ctx, req_client = _make_ctx(events=events)
    ctx.maybe_submit_lookup_request = lambda req_id, toks, salt: None
    ctx._await_lookup_result = lambda req_id: 512

    hits = ctx.lookup(list(range(512)))

    assert hits == 512
    assert len(req_client.free_calls) == 1
    assert [e[0] for e in events] == ["free", "end"]
    assert events[0][2:] == (0, 512)
    assert events[0][1] == events[1][1]


def test_lookup_zero_hit_skips_free_lookup_locks() -> None:
    events: list[tuple[Any, ...]] = []
    ctx, req_client = _make_ctx(events=events)
    ctx.maybe_submit_lookup_request = lambda req_id, toks, salt: None
    ctx._await_lookup_result = lambda req_id: 0

    hits = ctx.lookup(list(range(512)))

    assert hits == 0
    assert req_client.free_calls == []
    assert [e[0] for e in events] == ["end"]


def test_retrieve_short_hit_releases_request_and_warmup_locks() -> None:
    events: list[tuple[Any, ...]] = []
    ctx, req_client = _make_ctx(events=events)
    lookup_calls = iter([256, 256])
    ctx.wait_for_lookup = lambda *args, **kwargs: next(lookup_calls)

    res = ctx.retrieve(list(range(512)), start_token_id=256)

    assert res is None
    assert len(req_client.free_calls) == 2
    assert [e[0] for e in events] == ["free", "end", "free", "end"]
    assert events[0][1].startswith("retrieve-") and not events[0][1].startswith("retrieve-warmup-")
    assert events[0][2:] == (0, 256)
    assert events[2][1].startswith("retrieve-warmup-")
    assert events[2][2:] == (0, 256)


def test_retrieve_window_mismatch_releases_request_and_warmup_locks() -> None:
    events: list[tuple[Any, ...]] = []
    ctx, req_client = _make_ctx(events=events, window_chunks=1)
    lookup_calls = iter([512, 1024])
    ctx.wait_for_lookup = lambda *args, **kwargs: next(lookup_calls)

    res = ctx.retrieve(list(range(512)), start_token_id=0)

    assert res is None
    assert len(req_client.free_calls) == 2
    assert [e[0] for e in events] == ["free", "end", "free", "end"]
    assert events[0][2:] == (0, 1024)
    assert events[2][2:] == (0, 512)


def test_retrieve_normal_transfer_does_not_double_release_request_locks() -> None:
    events: list[tuple[Any, ...]] = []
    ctx, req_client = _make_ctx(events=events)
    lookup_calls = iter([512, 512])
    ctx.wait_for_lookup = lambda *args, **kwargs: next(lookup_calls)

    res = ctx.retrieve(list(range(512)), start_token_id=0)

    assert res == ("kv", None)
    assert len(req_client.free_calls) == 1
    assert [e[0] for e in events] == ["transfer", "end", "free", "end"]
    assert events[2][1].startswith("retrieve-warmup-")


def test_release_lookup_locks_timeout_still_ends_session() -> None:
    events: list[tuple[Any, ...]] = []
    ctx, req_client = _make_ctx(events=events, raise_timeout=True)
    ctx.maybe_submit_lookup_request = lambda req_id, toks, salt: None
    ctx._await_lookup_result = lambda req_id: 256

    hits = ctx.lookup(list(range(256)))

    assert hits == 256
    assert len(req_client.free_calls) == 1
    assert [e[0] for e in events] == ["free", "end"]
