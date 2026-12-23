# SPDX-License-Identifier: Apache-2.0

"""Tests for :class:`CallDispatcher` and the default v1 registrations."""

# Future
from __future__ import annotations

# Standard
from typing import Any

# Third Party
import pytest

# First Party
from lmcache.cli.commands.trace._dispatch import (
    CallDispatcher,
    ReplayContext,
    build_default_dispatcher,
)
from lmcache.v1.distributed.api import ObjectKey

_SM_PREFIX = "lmcache.v1.distributed.storage_manager.StorageManager"


class _FakeSM:
    """Minimal StorageManager stand-in for dispatcher tests.

    Records each call into ``self.calls`` so assertions can match
    forwarded arguments exactly.  ``unsafe_read`` leaves out the keys in
    ``missing``, like a read of keys the caller holds no lock on.
    """

    def __init__(
        self, owner: int | None = None, missing: tuple[ObjectKey, ...] = ()
    ) -> None:
        self.calls: list[tuple[str, dict[str, Any]]] = []
        self._owner = owner
        self._missing = set(missing)

    def reserve_write(self, **kw: Any) -> tuple[dict[Any, Any], dict[Any, int]]:
        self.calls.append(("reserve_write", kw))
        if self._owner is None:
            return {}, {}
        keys = kw["keys"]
        return {key: object() for key in keys}, {key: self._owner for key in keys}

    def finish_write(self, **kw: Any) -> None:
        self.calls.append(("finish_write", kw))

    def abort_write(self, **kw: Any) -> None:
        self.calls.append(("abort_write", kw))

    def submit_prefetch_task(self, **kw: Any) -> None:
        self.calls.append(("submit_prefetch_task", kw))

    def finish_read(self, **kw: Any) -> None:
        self.calls.append(("finish_read", kw))

    def unsafe_read(
        self, keys: list[ObjectKey], l1_owners: Any = None
    ) -> tuple[list[ObjectKey], list[object]]:
        self.calls.append(("unsafe_read", {"keys": keys}))
        found = [k for k in keys if k not in self._missing]
        return found, [object() for _ in found]


def _key(i: int) -> ObjectKey:
    return ObjectKey(chunk_hash=bytes([i]), model_name="test", kv_rank=0)


class TestCallDispatcher:
    def test_register_and_has(self):
        d = CallDispatcher()
        assert not d.has("x")
        d.register("x", lambda c, a: None)
        assert d.has("x")

    def test_duplicate_registration_raises(self):
        d = CallDispatcher()
        d.register("x", lambda c, a: None)
        with pytest.raises(ValueError):
            d.register("x", lambda c, a: None)

    def test_dispatch_unknown_qualname_raises_keyerror(self):
        d = CallDispatcher()
        with pytest.raises(KeyError):
            d.dispatch("no.such.qualname", ReplayContext(sm=_FakeSM()), {})

    def test_registered_qualnames_returns_new_list(self):
        d = CallDispatcher()
        d.register("a", lambda c, a: None)
        qns = d.registered_qualnames()
        qns.append("b")
        assert "b" not in d.registered_qualnames()


class TestDefaultDispatcher:
    def test_registers_all_v1_qualnames(self):
        d = build_default_dispatcher()
        expected = {
            f"{_SM_PREFIX}.reserve_write",
            f"{_SM_PREFIX}.finish_write",
            f"{_SM_PREFIX}.abort_write",
            f"{_SM_PREFIX}.submit_prefetch_task",
            f"{_SM_PREFIX}.finish_read",
            f"{_SM_PREFIX}.finish_read_prefetched",
            f"{_SM_PREFIX}.read_prefetched_results.__enter__",
            f"{_SM_PREFIX}.read_prefetched_results.__exit__",
        }
        assert set(d.registered_qualnames()) == expected

    def test_legacy_finish_read_qualname_replays_as_finish_read(self):
        sm = _FakeSM()
        d = build_default_dispatcher()
        d.dispatch(
            f"{_SM_PREFIX}.finish_read_prefetched",
            ReplayContext(sm=sm),
            {"keys": ["k"], "read_locks": 1},
        )
        assert sm.calls == [("finish_read", {"keys": ["k"], "read_locks": 1})]

    def test_simple_method_forwarded_with_kwargs(self):
        sm = _FakeSM()
        ctx = ReplayContext(sm=sm)
        d = build_default_dispatcher()
        d.dispatch(
            f"{_SM_PREFIX}.reserve_write",
            ctx,
            {"keys": [_key(1)], "layout_desc": "LAYOUT", "mode": "new"},
        )
        assert sm.calls == [
            (
                "reserve_write",
                {"keys": [_key(1)], "layout_desc": "LAYOUT", "mode": "new"},
            ),
        ]

    @pytest.mark.parametrize("operation", ["finish_write", "abort_write"])
    def test_write_completion_carries_owners_from_replayed_reservation(
        self, operation: str
    ) -> None:
        sm = _FakeSM(owner=7)
        ctx = ReplayContext(sm=sm)
        d = build_default_dispatcher()
        d.dispatch(
            f"{_SM_PREFIX}.reserve_write",
            ctx,
            {"keys": [_key(1), _key(2)], "layout_desc": "LAYOUT"},
        )
        d.dispatch(f"{_SM_PREFIX}.{operation}", ctx, {"keys": [_key(1), _key(2)]})
        assert sm.calls[-1] == (
            operation,
            {"keys": [_key(1), _key(2)], "l1_owners": {_key(1): 7, _key(2): 7}},
        )
        assert ctx.write_owners == {}

    @pytest.mark.parametrize("first_completion", ["finish_write", "abort_write"])
    def test_overlapping_writers_complete_only_their_own_write(
        self, first_completion: str
    ) -> None:
        sm = _FakeSM(owner=7)
        ctx = ReplayContext(sm=sm)
        d = build_default_dispatcher()
        operations = ((first_completion, "a"), ("finish_write", "b"))
        for _, tag in operations:
            d.dispatch(
                f"{_SM_PREFIX}.reserve_write",
                ctx,
                {"keys": [_key(1)], "writer_tag": tag},
            )
        for name, tag in operations:
            d.dispatch(
                f"{_SM_PREFIX}.{name}", ctx, {"keys": [_key(1)], "writer_tag": tag}
            )
        assert sm.calls[2:] == [
            (
                name,
                {"keys": [_key(1)], "l1_owners": {_key(1): 7}, "writer_tag": tag},
            )
            for name, tag in operations
        ]

    def test_finish_write_without_reservation_is_warning_only(self):
        """Keys with no replayed reservation are skipped; the rest still finish."""
        sm = _FakeSM(owner=7)
        ctx = ReplayContext(sm=sm)
        d = build_default_dispatcher()
        d.dispatch(
            f"{_SM_PREFIX}.reserve_write",
            ctx,
            {"keys": [_key(1)], "layout_desc": "LAYOUT"},
        )
        d.dispatch(f"{_SM_PREFIX}.finish_write", ctx, {"keys": [_key(1), _key(2)]})
        d.dispatch(f"{_SM_PREFIX}.finish_write", ctx, {"keys": [_key(3)]})
        assert [c for c in sm.calls if c[0] == "finish_write"] == [
            ("finish_write", {"keys": [_key(1)], "l1_owners": {_key(1): 7}}),
        ]

    def test_legacy_read_context_replays_as_unsafe_read(self):
        """A recorded read context reads through ``unsafe_read`` and, when
        every key was read, leaves the read locks for a later finish_read."""
        sm = _FakeSM()
        ctx = ReplayContext(sm=sm)
        d = build_default_dispatcher()
        keys = [_key(1), _key(2)]

        d.dispatch(
            f"{_SM_PREFIX}.read_prefetched_results.__enter__", ctx, {"keys": keys}
        )
        d.dispatch(
            f"{_SM_PREFIX}.read_prefetched_results.__exit__", ctx, {"keys": keys}
        )

        assert sm.calls == [("unsafe_read", {"keys": keys})]
        assert ctx.open_read_contexts == {}

    def test_legacy_failed_read_releases_the_read_keys_on_exit(self):
        """A recorded read that could not read every key releases the keys
        it did read when its context exits, as the recorded run did."""
        sm = _FakeSM(missing=(_key(2),))
        ctx = ReplayContext(sm=sm)
        d = build_default_dispatcher()
        keys = [_key(1), _key(2), _key(3)]

        d.dispatch(
            f"{_SM_PREFIX}.read_prefetched_results.__enter__", ctx, {"keys": keys}
        )
        assert sm.calls == [("unsafe_read", {"keys": keys})]
        d.dispatch(
            f"{_SM_PREFIX}.read_prefetched_results.__exit__", ctx, {"keys": keys}
        )

        assert sm.calls[1:] == [("finish_read", {"keys": [_key(1), _key(3)]})]

    def test_legacy_read_contexts_exit_in_fifo_order(self):
        """Two overlapping contexts with identical keys exit in FIFO order."""
        keys = [_key(1), _key(2)]
        sm = _FakeSM()
        ctx = ReplayContext(sm=sm)
        d = build_default_dispatcher()
        enter = f"{_SM_PREFIX}.read_prefetched_results.__enter__"
        exit_ = f"{_SM_PREFIX}.read_prefetched_results.__exit__"

        d.dispatch(enter, ctx, {"keys": keys})
        d.dispatch(enter, ctx, {"keys": keys})
        assert len(ctx.open_read_contexts[tuple(keys)]) == 2
        d.dispatch(exit_, ctx, {"keys": keys})
        assert len(ctx.open_read_contexts[tuple(keys)]) == 1
        d.dispatch(exit_, ctx, {"keys": keys})
        # Fully drained → dict cleaned up.
        assert ctx.open_read_contexts == {}

    def test_exit_without_matching_enter_is_warning_only(self, caplog):
        sm = _FakeSM()
        ctx = ReplayContext(sm=sm)
        d = build_default_dispatcher()

        with caplog.at_level("WARNING"):
            d.dispatch(
                f"{_SM_PREFIX}.read_prefetched_results.__exit__",
                ctx,
                {"keys": [_key(1)]},
            )
        # No crash, no effect on sm.
        assert sm.calls == []
