# SPDX-License-Identifier: Apache-2.0

"""Dispatch device-stream-ordered host callbacks without GIL contention.

Call graph (native token fast path)::

    Server.store / Server.retrieve  (Python, holds GIL)
        |
        v
    submit_callback_to_stream(stream, kind, payload)
        |
        v  Python: stash (kind, payload) in process-local table under uint64 token
        v  C++:    record_completion_token_on_stream (gil_scoped_release)
        v  C++:    cudaLaunchHostFunc / hipLaunchHostFunc
        |
        v  -------- on the CUDA/HIP driver thread (no GIL) --------
        v  completion_token_host_callback: push uint64 token & notify CV
        |
        v  -------- on DeviceHostFuncDispatcher drain thread (Python) --
        v  wait_recorded_completion_tokens (gil_scoped_release, CV wakeup)
        v  pop (kind, payload) by token (zero msgpack serde)
        v  handler(payload)  ← finish_write / finish_read

Backends without the native token primitives (or monkeypatched legacy ops)
transparently fall back to MessagePack encode/decode over
``record_completion_on_stream`` / ``drain_recorded_completions``.

Payload round-trips as a single object (or opaque blob on fallback). For
multi-arg handlers, wrap the args in a tuple/struct matching the registered
``payload_type``.

Extends PR #2952's AB-BA fix (GIL x driver lock) to Server.store/retrieve.
"""

# Future
from __future__ import annotations

# Standard
from typing import Any, Callable
import itertools
import sys
import threading

# Third Party
import msgspec
import torch  # noqa: F401 — must be imported before native extensions

# First Party
from lmcache import device_ops as _device_ops
from lmcache.v1.common.logging import init_logger
from lmcache.v1.common.periodic_thread import (
    PeriodicThread,
    PeriodicThreadRegistry,
    ThreadLevel,
    ThreadRunSummary,
)

logger = init_logger(__name__)

# Runs on dispatcher thread with the decoded payload for one submission.
DeviceHostFunc = Callable[[Any], None]

_TokenOps = tuple[
    Callable[[int, int], None],
    Callable[[int], list[int]],
    Callable[[], None],
]

# Process-local token table for zero-serde native stream completions.
_pending_lock = threading.Lock()
_next_token = itertools.count(1)
_pending_callbacks: dict[int, tuple[str, Any]] = {}

_INITIAL_DEVICE_OPS = _device_ops
_INITIAL_RECORD_FN = getattr(_device_ops, "record_completion_on_stream", None)
_INITIAL_DRAIN_FN = getattr(_device_ops, "drain_recorded_completions", None)


def _resolve_native_module(record_token_fn: Any) -> Any:
    """Return the native module that owns *record_token_fn*, if loaded."""
    mod_name = getattr(record_token_fn, "__module__", None)
    if mod_name:
        mod = sys.modules.get(mod_name)
        if (
            mod is not None
            and getattr(mod, "record_completion_token_on_stream", None)
            is record_token_fn
        ):
            return mod
    cuda_ops = sys.modules.get("lmcache.cuda_ops")
    if (
        cuda_ops is not None
        and getattr(cuda_ops, "record_completion_token_on_stream", None)
        is record_token_fn
    ):
        return cuda_ops
    return None


def _get_token_ops() -> _TokenOps | None:
    """Return ``(record_token, wait_tokens, wake)`` when the zero-serde token
    path is active, or ``None`` to use the legacy MessagePack path.

    Falls back to ``None`` if legacy ``record_completion_on_stream`` or
    ``drain_recorded_completions`` was monkeypatched on a native-bound
    ``DeviceOps`` instance, so test hooks on the legacy API are never bypassed.
    """
    ops = _device_ops
    record_token_fn = getattr(ops, "record_completion_token_on_stream", None)
    wait_tokens_fn = getattr(ops, "wait_recorded_completion_tokens", None)
    wake_fn = getattr(ops, "wake_recorded_completions", None)
    if not (
        callable(record_token_fn) and callable(wait_tokens_fn) and callable(wake_fn)
    ):
        return None

    if getattr(ops, "_native_bound", False):
        record_fn = getattr(ops, "record_completion_on_stream", None)
        drain_fn = getattr(ops, "drain_recorded_completions", None)
        native_mod = _resolve_native_module(record_token_fn)
        if native_mod is not None:
            native_record = getattr(native_mod, "record_completion_on_stream", None)
            native_drain = getattr(native_mod, "drain_recorded_completions", None)
            if (native_record is not None and record_fn is not native_record) or (
                native_drain is not None and drain_fn is not native_drain
            ):
                return None
        elif ops is _INITIAL_DEVICE_OPS and (
            record_fn != _INITIAL_RECORD_FN or drain_fn != _INITIAL_DRAIN_FN
        ):
            return None

    return record_token_fn, wait_tokens_fn, wake_fn


class _Registration(msgspec.Struct):
    handler: DeviceHostFunc
    decoder: msgspec.msgpack.Decoder


class DeviceHostFuncDispatcher(PeriodicThread):
    """Drain buffered C++ completions and dispatch each payload to the handler
    registered for its ``kind``. One instance per process; owned by
    ``MPCacheServer``."""

    def __init__(self, drain_interval_seconds: float = 0.005) -> None:
        super().__init__(
            name="DeviceHostFuncDispatcher",
            interval=drain_interval_seconds,
            level=ThreadLevel.HIGH,
            init_wait=0.0,
        )
        self._registry: dict[str, _Registration] = {}
        self._registry_lock = threading.Lock()
        self._dispatched_count = 0
        self._exception_counts: dict[str, int] = {}
        PeriodicThreadRegistry.get_instance().register(self)

    def register(self, kind: str, handler: DeviceHostFunc, payload_type: Any) -> None:
        """Register *handler* for *kind*. ``payload_type`` is the msgspec
        decode type for the whole payload (e.g. ``list[ObjectKey]``)."""
        with self._registry_lock:
            self._registry[kind] = _Registration(
                handler=handler,
                decoder=msgspec.msgpack.Decoder(type=payload_type),
            )

    def start(self) -> None:  # type: ignore[override]
        if self.is_running:
            return
        super().start()

    def stop(self, timeout: float = 5.0) -> None:
        self._stop_event.set()
        self._wake_event.set()
        token_ops = _get_token_ops()
        if token_ops is not None:
            wake_fn = token_ops[2]
            try:
                wake_fn()
            except Exception:
                logger.exception("DeviceHostFuncDispatcher: wake failed")
            thread = self._thread
            if thread is not None and thread.is_alive():
                thread.join(timeout=min(timeout, 0.01))
                if thread.is_alive():
                    try:
                        wake_fn()
                    except Exception:
                        logger.exception("DeviceHostFuncDispatcher: wake failed")
        super().stop(timeout=timeout)
        PeriodicThreadRegistry.get_instance().unregister(self.name)
        self._drain_once(timeout_us=0)

    def dispatched_count(self) -> int:
        return self._dispatched_count  # single-writer; read is GIL-atomic

    def handler_exception_counts(self) -> dict[str, int]:
        with self._registry_lock:
            return dict(self._exception_counts)

    def _execute(self) -> ThreadRunSummary:
        before = self._dispatched_count
        token_ops = _get_token_ops()
        if token_ops is not None and not self._stop_event.is_set():
            timeout_us = max(1, int(self._interval * 1_000_000))
            waited = self._drain_once(timeout_us=timeout_us)
            if waited and not self._stop_event.is_set():
                self._wake_event.set()
        else:
            self._drain_once(timeout_us=0)
        return ThreadRunSummary(
            success=True,
            message="dispatched=%d" % (self._dispatched_count - before),
        )

    def _dispatch_one(
        self,
        registry: dict[str, _Registration],
        kind: str,
        payload: Any,
        *,
        decode: bool,
    ) -> None:
        reg = registry.get(kind)
        if reg is None:
            logger.warning(
                "DeviceHostFuncDispatcher: no handler for kind=%r (dropped)",
                kind,
            )
            return
        try:
            item = reg.decoder.decode(payload) if decode else payload
            reg.handler(item)
            self._dispatched_count += 1
        except Exception:
            with self._registry_lock:
                self._exception_counts[kind] = self._exception_counts.get(kind, 0) + 1
            logger.exception("DeviceHostFuncDispatcher: handler for %r raised", kind)

    def _drain_once(self, timeout_us: int = 0) -> bool:
        # Broad except keeps the drain thread alive across native/handler errors.
        token_ops = _get_token_ops()
        waited = False
        token_items: list[tuple[str, Any]] = []
        if token_ops is not None:
            _, wait_tokens_fn, _ = token_ops
            try:
                tokens = wait_tokens_fn(timeout_us)
                waited = True
            except Exception:
                logger.exception("DeviceHostFuncDispatcher: token drain failed")
                tokens = []
            if tokens:
                with _pending_lock:
                    for token in tokens:
                        entry = _pending_callbacks.pop(token, None)
                        if entry is None:
                            logger.warning(
                                "DeviceHostFuncDispatcher: unknown completion "
                                "token=%r (dropped)",
                                token,
                            )
                        else:
                            token_items.append(entry)

        legacy_completions: list[tuple[str, bytes]] = []
        legacy_drain_fn = getattr(_device_ops, "drain_recorded_completions", None)
        if callable(legacy_drain_fn):
            try:
                legacy_completions = legacy_drain_fn()
            except Exception:
                logger.exception("DeviceHostFuncDispatcher: drain failed")

        if not token_items and not legacy_completions:
            return waited

        with self._registry_lock:
            registry = dict(self._registry)
        for kind, payload in token_items:
            self._dispatch_one(registry, kind, payload, decode=False)
        for kind, encoded_payload in legacy_completions:
            self._dispatch_one(registry, kind, encoded_payload, decode=True)
        return waited


def submit_callback_to_stream(stream: Any, kind: str, payload: Any) -> None:
    """Schedule a stream-ordered host callback for *kind* with *payload*.
    Runs on the dispatcher worker registered for *kind*; never acquires the
    GIL on the driver thread. ``payload`` is delivered to the handler as a
    single argument."""
    token_ops = _get_token_ops()
    if token_ops is not None:
        record_token_fn = token_ops[0]
        stream_ptr = stream.ptr
        with _pending_lock:
            token = next(_next_token)
            _pending_callbacks[token] = (kind, payload)
        try:
            record_token_fn(stream_ptr, token)
        except BaseException:
            with _pending_lock:
                _pending_callbacks.pop(token, None)
            raise
        return
    encoded = msgspec.msgpack.encode(payload)
    _device_ops.record_completion_on_stream(stream.ptr, kind, encoded)
