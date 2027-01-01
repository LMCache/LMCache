# SPDX-License-Identifier: Apache-2.0
"""CPU tests for the zero-serde token completion path and guardrails."""

# Standard
from types import ModuleType, SimpleNamespace
import sys
import threading
import time

# Third Party
import msgspec
import pytest

# First Party
from lmcache.v1.distributed.api import ObjectKey
from lmcache.v1.multiprocess import native_completion
from lmcache.v1.multiprocess.native_completion import (
    DeviceHostFuncDispatcher,
    submit_callback_to_stream,
)
from lmcache.v1.platform.base.device_ops import DeviceOps


class _FakeTokenRecorder:
    def __init__(self) -> None:
        self._cond = threading.Condition()
        self._tokens: list[int] = []
        self._legacy: list[tuple[str, bytes]] = []
        self._wake_epoch = 0

    def record_completion_token_on_stream(self, _stream_ptr: int, token: int) -> None:
        with self._cond:
            self._tokens.append(token)
            self._cond.notify()

    def wait_recorded_completion_tokens(self, timeout_us: int = 0) -> list[int]:
        with self._cond:
            if not self._tokens and timeout_us > 0:
                epoch = self._wake_epoch
                self._cond.wait_for(
                    lambda: bool(self._tokens) or self._wake_epoch != epoch,
                    timeout=timeout_us / 1_000_000.0,
                )
            out, self._tokens = self._tokens, []
            return out

    def wake_recorded_completions(self) -> None:
        with self._cond:
            self._wake_epoch += 1
            self._cond.notify_all()

    def record_completion_on_stream(
        self, _stream_ptr: int, kind: str, payload: bytes
    ) -> None:
        with self._cond:
            self._legacy.append((kind, payload))

    def drain_recorded_completions(self) -> list[tuple[str, bytes]]:
        with self._cond:
            out, self._legacy = self._legacy, []
            return out


def _make_native_bound_ops(
    monkeypatch: pytest.MonkeyPatch,
) -> tuple[DeviceOps, _FakeTokenRecorder]:
    rec = _FakeTokenRecorder()
    fake_mod = ModuleType("lmcache.cuda_ops")
    for name in (
        "record_completion_token_on_stream",
        "wait_recorded_completion_tokens",
        "wake_recorded_completions",
        "record_completion_on_stream",
        "drain_recorded_completions",
    ):
        setattr(fake_mod, name, getattr(rec, name))
    monkeypatch.setitem(sys.modules, "lmcache.cuda_ops", fake_mod)
    ops = DeviceOps()
    ops.bind_native(fake_mod)
    ops._native_bound = True
    monkeypatch.setattr(native_completion, "_device_ops", ops)
    return ops, rec


def test_zero_serde_and_stop_wakeup(monkeypatch: pytest.MonkeyPatch) -> None:
    _make_native_bound_ops(monkeypatch)
    key = ObjectKey(b"chunk-0", "model", 0, 0)
    cached_hash = hash(key)
    payload: object = {key: 42}
    received: list[object] = []
    ready = threading.Event()

    def handler(item: object) -> None:
        received.append(item)
        ready.set()

    d = DeviceHostFuncDispatcher(drain_interval_seconds=2.0)
    d.register("finish_write", handler, payload_type=dict[ObjectKey, int])
    d.start()
    try:
        time.sleep(0.02)
        t0 = time.perf_counter()
        submit_callback_to_stream(SimpleNamespace(ptr=1), "finish_write", payload)
        assert ready.wait(timeout=1.0) and (time.perf_counter() - t0) < 0.05
        assert received[0] is payload
        got_key = next(iter(received[0]))  # type: ignore[call-overload]
        assert got_key is key and got_key.__dict__["_hash_value"] == cached_hash

        t0 = time.perf_counter()
        d.stop()
        assert (time.perf_counter() - t0) < 0.05

        submit_callback_to_stream(SimpleNamespace(ptr=1), "finish_write", [b"last"])
        d.stop()
        assert received[1] == [b"last"]
    finally:
        d.stop()


def test_launch_failure_reclaims_pending_token(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ops, _ = _make_native_bound_ops(monkeypatch)
    before = len(native_completion._pending_callbacks)
    monkeypatch.setattr(
        ops,
        "record_completion_token_on_stream",
        lambda _s, _t: (_ for _ in ()).throw(RuntimeError("cudaLaunchHostFunc failed")),
    )
    with pytest.raises(RuntimeError, match="cudaLaunchHostFunc failed"):
        submit_callback_to_stream(SimpleNamespace(ptr=7), "finish_write", [b"a"])
    assert len(native_completion._pending_callbacks) == before


def test_monkeypatch_legacy_ops_falls_back(monkeypatch: pytest.MonkeyPatch) -> None:
    ops, _ = _make_native_bound_ops(monkeypatch)
    captured: list[tuple[int, str, bytes]] = []
    monkeypatch.setattr(
        ops,
        "record_completion_on_stream",
        lambda ptr, kind, data: captured.append((ptr, kind, data)),
    )
    submit_callback_to_stream(SimpleNamespace(ptr=9), "finish_write", [b"k1"])
    assert captured and msgspec.msgpack.decode(captured[0][2], type=list[bytes]) == [
        b"k1"
    ]

    monkeypatch.undo()
    ops, rec = _make_native_bound_ops(monkeypatch)
    drain_calls = 0

    def spy_drain() -> list[tuple[str, bytes]]:
        nonlocal drain_calls
        drain_calls += 1
        return rec.drain_recorded_completions()

    monkeypatch.setattr(ops, "drain_recorded_completions", spy_drain)
    submit_callback_to_stream(SimpleNamespace(ptr=9), "finish_write", [b"k2"])
    d = DeviceHostFuncDispatcher(drain_interval_seconds=0.05)
    seen: list[list[bytes]] = []
    d.register("finish_write", seen.append, payload_type=list[bytes])
    d.stop()
    assert drain_calls >= 1 and seen == [[b"k2"]]

    ns_queued: list[tuple[str, bytes]] = []
    monkeypatch.setattr(
        native_completion,
        "_device_ops",
        SimpleNamespace(
            record_completion_on_stream=lambda _p, k, d_: ns_queued.append((k, d_)),
            drain_recorded_completions=lambda: [
                ns_queued.pop(0) for _ in range(len(ns_queued))
            ],
        ),
    )
    submit_callback_to_stream(SimpleNamespace(ptr=123), "finish_write", [b"k3"])
    d2 = DeviceHostFuncDispatcher(drain_interval_seconds=0.05)
    ns_seen: list[list[bytes]] = []
    d2.register("finish_write", ns_seen.append, payload_type=list[bytes])
    d2.stop()
    assert ns_seen == [[b"k3"]]
