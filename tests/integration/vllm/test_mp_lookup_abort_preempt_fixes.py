# SPDX-License-Identifier: Apache-2.0
"""Deterministic CPU unit tests for MP lookup livelock, abort leaks, and preemption.

Covers every defect addressed by this PR without requiring CUDA or vLLM:
1. ``LookupState`` single immutable ``_overall_deadline``, fail-fast on fatal
   RPC errors or ``>= 2`` consecutive non-fatal RPC errors, and once-only
   reporting of failed/expired server URLs from ``on_scheduler_check()``.
2. ``Session`` and ``LookupModule`` non-zombie-session cleanup (``get()``
   instead of ``get_or_create()`` in ``free_lookup_locks()`` and
   ``_consume_prefetch_result()``), abandoning displaced prefetch jobs in
   ``_register_prefetch_job()``, releasing unreleased consumed prefetch locks
   in ``end_session()``, and one-shot per-worker ``claim_retrieve_locks()``.
3. ``LMCacheDrivenTransferModule.retrieve()`` early capture of
   ``read_completion`` before fallible block-ID/staging/``import_event`` steps,
   rejected-retrieve one-shot per-worker lock release without recreating zombie
   sessions, ``release_imported_event`` rollback on callback error, and
   ``_RetrieveCompletion`` CPU fallback on stream callback failure.
4. ``LMCacheDrivenTransferContext`` retaining unsettled futures in
   ``flush_inflight_stores()`` under a shared timeout budget and snapshotting
   ``(device, event_backend)`` so concurrent ``close()`` cannot raise
   ``AttributeError``.
5. ``LMCacheMPConnector`` + ``LMCacheMPSchedulerAdapter`` calling
   ``end_session()`` before ``cleanup_lookup_result()`` so ``lookup.drain()``
   runs, tracking ``last_preemption_count`` so failed-retrieve demotions enter
   ``BYPASS_LMCACHE``, and safely guarding missing trackers for
   ``cached_token_stats``.
"""

# Standard
from collections.abc import Iterator
from dataclasses import dataclass, field
from enum import Enum, IntEnum
from types import ModuleType, SimpleNamespace
from typing import Any, cast
from unittest.mock import MagicMock
import hashlib
import importlib
import importlib.util
import sys
import threading
import time

# Third Party
import pytest
import torch

# First Party
from lmcache.integration.vllm.mp_lookup_state import LookupState
from lmcache.v1.common.custom_types import IPCCacheServerKey
from lmcache.v1.common.token_codec import pack_token_ids
from lmcache.v1.transport.errors import MPRequestError, MPServerUnavailableError
from lmcache.v1.transport.futures import MessagingFuture
from lmcache.v1.transport.request_client import RequestClient


def _install_stub_module(
    installed: dict[str, ModuleType | None],
    name: str,
    attrs: dict[str, Any] | None = None,
) -> ModuleType:
    """Create and register a stub module, saving any prior ``sys.modules`` entry."""
    parts = name.split(".")
    for i in range(1, len(parts)):
        pkg_name = ".".join(parts[:i])
        if pkg_name not in sys.modules:
            pkg = ModuleType(pkg_name)
            pkg.__path__ = []  # type: ignore[attr-defined]
            installed[pkg_name] = None
            sys.modules[pkg_name] = pkg
            if i > 1:
                parent_pkg = sys.modules[".".join(parts[: i - 1])]
                setattr(parent_pkg, parts[i - 1], pkg)
    mod = ModuleType(name)
    for k, v in (attrs or {}).items():
        setattr(mod, k, v)
    installed[name] = sys.modules.get(name)
    sys.modules[name] = mod
    if len(parts) > 1:
        parent_pkg = sys.modules[".".join(parts[:-1])]
        setattr(parent_pkg, parts[-1], mod)
    return mod


class _FakeBitmap:
    """Pure-Python fallback for ``lmcache.lmcache_native.Bitmap`` on CPU hosts."""

    def __init__(self, size: int, prefix_bits: int = 0) -> None:
        self._bits = [i < prefix_bits for i in range(size)]

    def __len__(self) -> int:
        return len(self._bits)

    def set(self, index: int) -> None:
        if 0 <= index < len(self._bits):
            self._bits[index] = True

    def test(self, index: int) -> bool:
        return 0 <= index < len(self._bits) and self._bits[index]

    def copy(self) -> "_FakeBitmap":
        out = _FakeBitmap(len(self._bits))
        out._bits = list(self._bits)
        return out

    def count(self) -> int:
        return sum(self._bits)

    def popcount(self) -> int:
        return sum(self._bits)

    def get_indices_list(self) -> list[int]:
        return [i for i, bit in enumerate(self._bits) if bit]

    def highest_set_bit(self) -> int:
        for i in range(len(self._bits) - 1, -1, -1):
            if self._bits[i]:
                return i
        return -1

    def count_leading_ones(self) -> int:
        count = 0
        for bit in self._bits:
            if not bit:
                break
            count += 1
        return count


def _fake_fold_grouped(
    found_rows: list[_FakeBitmap], row_windows: list[int]
) -> _FakeBitmap:
    if not found_rows:
        return _FakeBitmap(0)
    num_chunks = len(found_rows[0])
    servable = _FakeBitmap(num_chunks)
    for j in range(num_chunks):
        ok = True
        for row, win in zip(found_rows, row_windows, strict=True):
            lo = 0 if win <= 0 else max(0, (j + 1) - win)
            if not all(row.test(k) for k in range(lo, j + 1)):
                ok = False
                break
        if ok:
            servable.set(j)
    return servable


def _fake_unfold_grouped(
    prefix_len: int, num_chunks: int, row_windows: list[int]
) -> list[_FakeBitmap]:
    rows: list[_FakeBitmap] = []
    for win in row_windows:
        bm = _FakeBitmap(num_chunks)
        lo = 0 if win <= 0 else max(0, prefix_len - win)
        for k in range(lo, prefix_len):
            bm.set(k)
        rows.append(bm)
    return rows


def _build_native_stub(installed: dict[str, ModuleType | None]) -> None:
    """Install a minimal ``lmcache.lmcache_native`` stub when not compiled."""
    if (
        "lmcache.lmcache_native" in sys.modules
        or importlib.util.find_spec("lmcache.lmcache_native") is not None
    ):
        return

    class _EngineKVFormat(IntEnum):
        NB_NL_TWO_BS_NH_HS = 0
        NL_X_TWO_NB_BS_NH_HS = 1
        NL_X_NB_TWO_BS_NH_HS = 2
        NL_X_NB_BS_HS = 3
        NL_X_TWO_NB_NH_BS_HS = 6
        NL_X_NB_TWO_NH_BS_HS = 7
        NB_NL_TWO_NH_BS_HS = 8
        NL_X_NB_NH_BS_TWO_HS = 10
        NL_X_NB_BS_NH_TWO_HS = 11
        NL_X_NB_NH_BS_CS = 12
        NL_X_NB_BS_NH_CS = 13
        NL_X_NB_BSV_BSS = 14
        NL_X_TWO_NB_NH_ONE_BS_HS = 15
        NL_X_TWO_X_NB_BS_NH_HS = 16
        NL_X_NP_X_NB_BS_ONE_HS = 17
        NL_X_NB_BS_NH_HS = 18
        NL_X_NB_TWO_NH_ONE_BS_HS = 19

    class _TransferDirection(IntEnum):
        H2D = 0
        D2H = 1

    class _PageBufferShapeDesc:
        pass

    class _KernelGroupSpec:
        pass

    class _PeriodicEventNotifier:
        def __init__(self, *_args: Any, **_kwargs: Any) -> None:
            pass

        def notify(self) -> None:
            pass

        def wait(self, *_args: Any, **_kwargs: Any) -> bool:
            return False

    class _TTLLock:
        def __init__(self, *_args: Any, **_kwargs: Any) -> None:
            pass

    _install_stub_module(
        installed,
        "lmcache.lmcache_native",
        {
            "Bitmap": _FakeBitmap,
            "PeriodicEventNotifier": _PeriodicEventNotifier,
            "TTLLock": _TTLLock,
            "fold": _fake_fold_grouped,
            "unfold": _fake_unfold_grouped,
            "fold_grouped": _fake_fold_grouped,
            "unfold_grouped": _fake_unfold_grouped,
            "EngineKVFormat": _EngineKVFormat,
            "GPUKVFormat": _EngineKVFormat,
            "TransferDirection": _TransferDirection,
            "PageBufferShapeDesc": _PageBufferShapeDesc,
            "KernelGroupSpec": _KernelGroupSpec,
            "is_kv_list": lambda _fmt: False,
            "is_layer_list": lambda _fmt: True,
            "is_cross_layer": lambda _fmt: False,
            "is_mla": lambda _fmt: False,
            "is_kv_second_tuple": lambda _fmt: False,
        },
    )


def _build_vllm_stubs(installed: dict[str, ModuleType | None]) -> None:
    """Install minimal vLLM stubs when ``vllm`` is not installed."""
    if "vllm" in sys.modules or importlib.util.find_spec("vllm") is not None:
        return

    class _KVConnectorRole(Enum):
        SCHEDULER = 0
        WORKER = 1

    class _KVConnectorMetadata:
        pass

    class _KVConnectorWorkerMetadata:
        pass

    class _KVConnectorBaseV1:
        def __init__(
            self,
            vllm_config: Any,
            role: _KVConnectorRole,
            kv_cache_config: Any = None,
        ) -> None:
            self._vllm_config = vllm_config
            self._role = role
            self._kv_cache_config = kv_cache_config
            self._connector_metadata: Any = None

    class _SupportsHMA:
        pass

    class _RequestStatus(Enum):
        WAITING = 0
        WAITING_FOR_REMOTE_KVS = 1
        RUNNING = 2
        PREEMPTED = 3
        FINISHED_STOPPED = 4
        FINISHED_ABORTED = 5

    @dataclass
    class _KVConnectorOutput:
        finished_sending: set[str] | None = None
        finished_recving: set[str] | None = None
        kv_connector_worker_meta: Any = None
        kv_cache_events: Any = None

    @dataclass
    class _SchedulerOutput:
        scheduled_new_reqs: list[Any] = field(default_factory=list)
        scheduled_cached_reqs: Any = field(
            default_factory=lambda: SimpleNamespace(
                req_ids=[],
                new_block_ids=[],
                resumed_req_ids=set(),
                num_computed_tokens=[],
            )
        )
        num_scheduled_tokens: dict[str, int] = field(default_factory=dict)
        total_num_scheduled_tokens: int = 0

    class _ConstantList(list):
        pass

    @dataclass
    class _KVConnectorStats:
        data: dict[str, Any] = field(default_factory=dict)

    class _KVConnectorPromMetrics:
        pass

    class _KVCacheSpecKind(Enum):
        FULL_ATTENTION = "full_attention"
        SLIDING_WINDOW = "sliding_window"
        CHUNKED_LOCAL_ATTENTION = "chunked_local_attention"
        SINK_FULL_ATTENTION = "sink_full_attention"
        CROSS_ATTENTION = "cross_attention"
        MAMBA = "mamba"
        MLA_ATTENTION = "mla_attention"

    _install_stub_module(installed, "vllm.config", {"VllmConfig": object})
    _install_stub_module(
        installed,
        "vllm.distributed.kv_events",
        {
            "BlockRemoved": object,
            "BlockStored": object,
            "KVCacheEvent": object,
        },
    )
    _install_stub_module(
        installed,
        "vllm.distributed.kv_transfer.kv_connector.v1.base",
        {
            "KVConnectorBase_V1": _KVConnectorBaseV1,
            "KVConnectorMetadata": _KVConnectorMetadata,
            "KVConnectorWorkerMetadata": _KVConnectorWorkerMetadata,
            "KVConnectorRole": _KVConnectorRole,
            "SupportsHMA": _SupportsHMA,
        },
    )
    _install_stub_module(
        installed,
        "vllm.distributed.kv_transfer.kv_connector.v1.metrics",
        {
            "KVConnectorPromMetrics": _KVConnectorPromMetrics,
            "KVConnectorStats": _KVConnectorStats,
            "PromMetric": object,
            "PromMetricT": Any,
        },
    )
    _install_stub_module(
        installed,
        "vllm.v1.attention.backend",
        {"AttentionMetadata": object},
    )
    _install_stub_module(
        installed,
        "vllm.v1.kv_cache_interface",
        {
            "KVCacheConfig": object,
            "KVCacheSpec": object,
            "KVCacheSpecKind": _KVCacheSpecKind,
            "get_kv_cache_spec_kind": lambda spec: getattr(spec, "kind", None),
        },
    )
    _install_stub_module(
        installed,
        "vllm.v1.core.kv_cache_utils",
        {"BlockHash": bytes, "maybe_convert_block_hash": lambda h: h},
    )
    _install_stub_module(
        installed,
        "vllm.v1.core.sched.output",
        {"SchedulerOutput": _SchedulerOutput},
    )
    _install_stub_module(
        installed,
        "vllm.v1.outputs",
        {"KVConnectorOutput": _KVConnectorOutput},
    )
    _install_stub_module(
        installed,
        "vllm.v1.request",
        {"RequestStatus": _RequestStatus},
    )
    _install_stub_module(
        installed,
        "vllm.v1.utils",
        {"ConstantList": _ConstantList},
    )


def _build_optional_dep_stubs(installed: dict[str, ModuleType | None]) -> None:
    """Install minimal ``numba`` / ``blake3`` stubs when absent on CPU hosts."""
    if "numba" not in sys.modules and importlib.util.find_spec("numba") is None:

        def _njit(*args: Any, **_kwargs: Any) -> Any:
            if args and callable(args[0]):
                return args[0]
            return lambda fn: fn

        _install_stub_module(installed, "numba", {"njit": _njit})

    if "blake3" not in sys.modules and importlib.util.find_spec("blake3") is None:

        class _FakeBlake3:
            def __init__(self, data: bytes = b"") -> None:
                self._h = hashlib.sha256(data)

            def update(self, data: bytes | memoryview) -> "_FakeBlake3":
                self._h.update(data)
                return self

            def digest(self, length: int = 32) -> bytes:
                return self._h.digest()[:length]

            def hexdigest(self, length: int = 32) -> str:
                return self._h.digest()[:length].hex()

        _install_stub_module(installed, "blake3", {"blake3": _FakeBlake3})

    if (
        "sortedcontainers" not in sys.modules
        and importlib.util.find_spec("sortedcontainers") is None
    ):
        _install_stub_module(installed, "sortedcontainers", {"SortedList": list})

    if (
        "cryptography" not in sys.modules
        and importlib.util.find_spec("cryptography") is None
    ):
        _install_stub_module(
            installed,
            "cryptography.hazmat.primitives.ciphers.aead",
            {"AESGCM": object},
        )
        _install_stub_module(
            installed,
            "cryptography.hazmat.primitives.hashes",
            {"SHA256": object},
        )
        _install_stub_module(
            installed,
            "cryptography.hazmat.primitives.kdf.hkdf",
            {"HKDF": object},
        )

    if (
        "cachetools" not in sys.modules
        and importlib.util.find_spec("cachetools") is None
    ):

        class _FakeTTLCache(dict):
            def __init__(self, *_args: Any, **_kwargs: Any) -> None:
                super().__init__()

        _install_stub_module(installed, "cachetools", {"TTLCache": _FakeTTLCache})

    if "zmq" not in sys.modules and importlib.util.find_spec("zmq") is None:
        _install_stub_module(installed, "zmq", {"Context": MagicMock})

    p2p_pb2 = "lmcache.v1.transport.grpc._proto_gen.cache_server.p2p.p2p_service_pb2"
    if p2p_pb2 not in sys.modules and importlib.util.find_spec(p2p_pb2) is None:
        importlib.import_module("lmcache.v1.distributed")
        _install_stub_module(
            installed,
            "lmcache.v1.distributed.p2p",
            {"LOOKUP_RPC_TIMEOUT_S": 10.0, "P2PClient": MagicMock},
        )


@pytest.fixture(scope="module")
def mp_env() -> Iterator[SimpleNamespace]:
    """Import real MP modules, installing minimal CPU stubs only if absent."""
    installed: dict[str, ModuleType | None] = {}
    _build_native_stub(installed)
    _build_vllm_stubs(installed)
    _build_optional_dep_stubs(installed)
    # First Party
    import lmcache as lmcache_pkg

    had_device_ops = hasattr(lmcache_pkg, "device_ops")
    if not had_device_ops:
        lmcache_pkg.device_ops = MagicMock()  # type: ignore[attr-defined]
    try:
        # Third Party
        from vllm.v1.request import RequestStatus

        # First Party
        from lmcache.integration.vllm import lmcache_mp_connector as connector_mod
        from lmcache.integration.vllm import lmcache_mp_metadata as metadata_mod
        from lmcache.integration.vllm import vllm_multi_process_adapter as adapter_mod
        from lmcache.lmcache_native import Bitmap
        from lmcache.v1.client import worker_transfer as worker_transfer_mod
        from lmcache.v1.common.attn_window import AttnWindowDesc
        from lmcache.v1.common.token_hasher import TokenHasher
        from lmcache.v1.distributed.api import (
            DEFAULT_SHARD_REPLICATION_DESC,
            ObjectKey,
            PrefetchHandle,
            PrefetchResult,
            ShardReplicationDesc,
        )
        from lmcache.v1.mp_observability.event import EventType
        from lmcache.v1.multiprocess.modules import (
            engine_driven_transfer as engine_transfer_mod,
        )
        from lmcache.v1.multiprocess.modules import (
            lmcache_driven_transfer as transfer_mod,
        )
        from lmcache.v1.multiprocess.modules import lookup as lookup_mod
        from lmcache.v1.multiprocess.session import Session, SessionManager

        yield SimpleNamespace(
            RequestStatus=RequestStatus,
            connector_mod=connector_mod,
            metadata_mod=metadata_mod,
            adapter_mod=adapter_mod,
            Bitmap=Bitmap,
            worker_transfer_mod=worker_transfer_mod,
            AttnWindowDesc=AttnWindowDesc,
            TokenHasher=TokenHasher,
            DEFAULT_SHARD_REPLICATION_DESC=DEFAULT_SHARD_REPLICATION_DESC,
            ObjectKey=ObjectKey,
            PrefetchHandle=PrefetchHandle,
            PrefetchResult=PrefetchResult,
            ShardReplicationDesc=ShardReplicationDesc,
            EventType=EventType,
            engine_transfer_mod=engine_transfer_mod,
            transfer_mod=transfer_mod,
            lookup_mod=lookup_mod,
            Session=Session,
            SessionManager=SessionManager,
        )
    finally:
        if not had_device_ops and hasattr(lmcache_pkg, "device_ops"):
            delattr(lmcache_pkg, "device_ops")
        for name, prev in reversed(list(installed.items())):
            if prev is None:
                sys.modules.pop(name, None)
                if "." in name:
                    parent_name, leaf = name.rsplit(".", 1)
                    parent_mod = sys.modules.get(parent_name)
                    if parent_mod is not None and hasattr(parent_mod, leaf):
                        delattr(parent_mod, leaf)
            else:
                sys.modules[name] = prev


# ============================================================================
# 1. LookupState: overall deadline, fail-fast errors, and clean URL reporting
# ============================================================================


class _StubLookupClient:
    """Controllable RequestClient stub for LookupState unit tests."""

    def __init__(self) -> None:
        self.lookups: list[MessagingFuture[Any]] = []
        self.queries: list[MessagingFuture[Any]] = []
        self.frees: list[IPCCacheServerKey] = []

    def lookup(self, key: IPCCacheServerKey, tp_size: int) -> MessagingFuture[Any]:
        fut: MessagingFuture[Any] = MessagingFuture()
        self.lookups.append(fut)
        return fut

    def query_prefetch_status(self, request_id: str) -> MessagingFuture[Any]:
        fut: MessagingFuture[Any] = MessagingFuture()
        self.queries.append(fut)
        return fut

    def free_lookup_locks(
        self, key: IPCCacheServerKey, tp_size: int
    ) -> MessagingFuture[Any]:
        self.frees.append(key)
        fut: MessagingFuture[Any] = MessagingFuture()
        fut.set_result(None)
        return fut


def _make_lookup_key(request_id: str = "req-1", num_tokens: int = 256) -> Any:
    return IPCCacheServerKey.from_token_ids(
        model_name="model",
        world_size=1,
        worker_id=None,
        token_ids=range(num_tokens),
        start=0,
        end=num_tokens,
        request_id=request_id,
    )


@pytest.mark.parametrize(
    "exc",
    [
        MPRequestError("DEADLINE_EXCEEDED", "rpc deadline exceeded"),
        MPRequestError("UNAVAILABLE", "server down"),
        MPRequestError("CANCELLED", "cancelled"),
        MPRequestError("INVALID_ARGUMENT", "bad arg"),
        MPRequestError("UNIMPLEMENTED", "unimplemented"),
        MPServerUnavailableError("UNAVAILABLE", "gone"),
        ConnectionError("broken pipe"),
        TimeoutError("timed out"),
    ],
)
@pytest.mark.parametrize("stage", ["lookup", "query"])
def test_lookup_state_fails_fast_on_fatal_rpc_errors_and_reports_url_once(
    exc: BaseException, stage: str
) -> None:
    """Fatal RPC errors must fail fast without retrying and report the URL once."""
    client = _StubLookupClient()
    state = LookupState(
        _make_lookup_key(),
        {"s0": cast(RequestClient, client)},
        tp_size=1,
        tokens_per_chunk=64,
        timeout=300.0,
        blocking_lookup=False,
    )
    state.submit()

    if stage == "lookup":
        client.lookups[0].set_exception(exc)
        assert not client.queries
    else:
        client.lookups[0].set_result(None)
        assert len(client.queries) == 1
        client.queries[0].set_exception(exc)
        assert len(client.queries) == 1

    assert state.get_result() == 0
    # Even though the async callback already set _result = 0, on_scheduler_check
    # must still surface ["s0"] once so the adapter marks the server unhealthy.
    assert state.on_scheduler_check() == ["s0"]
    assert state.on_scheduler_check() == []


def test_lookup_state_overall_deadline_never_resets_across_requeries(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A single immutable overall deadline bounds the whole lookup chain."""
    now = [1000.0]
    monkeypatch.setattr(time, "monotonic", lambda: now[0])

    client = _StubLookupClient()
    state = LookupState(
        _make_lookup_key(),
        {"s0": cast(RequestClient, client)},
        tp_size=1,
        tokens_per_chunk=64,
        timeout=10.0,
        blocking_lookup=False,
    )
    state.submit()
    client.lookups[0].set_result(None)

    # Repeated None responses advance time toward the original deadline (1010.0)
    # without resetting it.
    for step in (3.0, 3.0, 3.0):
        now[0] += step
        client.queries[-1].set_result(None)
        assert state.on_scheduler_check() == []
        assert state.get_result() is None

    # Crossing the original deadline expires immediately on the next check.
    now[0] += 1.1
    assert state.on_scheduler_check() == ["s0"]
    assert state.get_result() == 0
    assert state.on_scheduler_check() == []


def test_lookup_state_consecutive_non_fatal_errors_reset_and_cap() -> None:
    """One non-fatal error retries, a clean None resets the streak, two fail fast."""
    client = _StubLookupClient()
    state = LookupState(
        _make_lookup_key(),
        {"s0": cast(RequestClient, client)},
        tp_size=1,
        tokens_per_chunk=64,
        timeout=300.0,
        blocking_lookup=False,
    )
    state.submit()
    # 1st non-fatal error on LOOKUP still probes status once.
    client.lookups[0].set_exception(MPRequestError("INTERNAL", "transient 1"))
    assert len(client.queries) == 1
    assert state.get_result() is None

    # A clean None response resets consecutive_errors back to 0.
    client.queries[0].set_result(None)
    assert state.on_scheduler_check() == []
    assert len(client.queries) == 2

    # First error after reset still allows one retry.
    client.queries[1].set_exception(MPRequestError("INTERNAL", "transient 2"))
    assert state.on_scheduler_check() == []
    assert len(client.queries) == 3
    assert state.get_result() is None

    # Second consecutive error fails fast and reports the server URL.
    client.queries[2].set_exception(MPRequestError("INTERNAL", "transient 3"))
    assert state.get_result() == 0
    assert state.on_scheduler_check() == ["s0"]
    assert len(client.queries) == 3
    assert state.on_scheduler_check() == []


def test_lookup_state_multi_server_stops_requerying_sibling_after_failure() -> None:
    """When server s0 fails fatally, s1 in NEEDS_REQUERY is not re-queried."""
    c0, c1 = _StubLookupClient(), _StubLookupClient()
    state = LookupState(
        _make_lookup_key(),
        {"s0": cast(RequestClient, c0), "s1": cast(RequestClient, c1)},
        tp_size=1,
        tokens_per_chunk=64,
        timeout=300.0,
        blocking_lookup=False,
    )
    state.submit()
    c0.lookups[0].set_result(None)
    c1.lookups[0].set_result(None)
    # s1 defers to NEEDS_REQUERY while s0 fails fatally.
    c1.queries[0].set_result(None)
    c0.queries[0].set_exception(MPRequestError("DEADLINE_EXCEEDED", "timeout"))

    assert state.on_scheduler_check() == ["s0"]
    assert state.get_result() == 0
    assert len(c1.queries) == 1


# ============================================================================
# 2. Session + LookupModule: no zombie sessions, displaced jobs, end_session
# ============================================================================


def _make_lookup_module(
    env: SimpleNamespace,
    *,
    chunk_size: int = 256,
    world_size: int = 1,
    windows: list[int] | None = None,
) -> tuple[Any, MagicMock, Any]:
    """Build a real LookupModule backed by a real SessionManager."""
    hasher = env.TokenHasher(chunk_size=chunk_size)
    ctx = MagicMock()
    ctx.default_token_hasher = hasher
    ctx.event_bus.has_subscribers.return_value = False
    ctx.get_read_owners.return_value = None
    ctx.stores_unfull_chunks = False
    registry = ctx.layout_desc_registry
    registry.find.return_value = MagicMock()
    registry.get_chunk_size.return_value = chunk_size
    registry.get_token_hasher.return_value = hasher
    registry.find_attn_desc.return_value = env.AttnWindowDesc(
        num_chunks_in_sw=windows or [-1], world_size=world_size
    )
    registry.find_shard_replication_desc.return_value = (
        env.DEFAULT_SHARD_REPLICATION_DESC
    )
    registry.find_group_layout_descs.return_value = {
        gid: MagicMock() for gid in range(len(windows or [-1]))
    }
    session_manager = env.SessionManager(hasher, ttl=600.0, cleanup_interval=None)
    ctx.session_manager = session_manager
    ctx.storage_manager.l2_adapters.return_value = []
    module = env.lookup_mod.LookupModule(ctx)
    return module, ctx, session_manager


def _make_ipc_key(
    request_id: str,
    *,
    start: int = 0,
    end: int = 512,
    num_tokens: int = 512,
    worker_id: int | None = None,
    world_size: int = 1,
) -> IPCCacheServerKey:
    return IPCCacheServerKey.from_token_ids(
        model_name="m",
        world_size=world_size,
        worker_id=worker_id,
        token_ids=range(num_tokens),
        start=start,
        end=end,
        request_id=request_id,
    )


def test_session_claim_and_unreleased_prefetch_owners_contracts(
    mp_env: SimpleNamespace,
) -> None:
    """Session tracks one-shot per-worker claims and filters released keys."""
    hasher = mp_env.TokenHasher(chunk_size=256)
    session = mp_env.Session(request_id="req-sess", hasher=hasher)
    k0 = mp_env.ObjectKey(
        chunk_hash=mp_env.ObjectKey.IntHash2Bytes(0), model_name="m", kv_rank=0
    )
    k1 = mp_env.ObjectKey(
        chunk_hash=mp_env.ObjectKey.IntHash2Bytes(1), model_name="m", kv_rank=0
    )
    session.record_prefetch_result(2, (0,), {k0: 1, k1: 1})

    # Partial FREE_LOOKUP_LOCKS leaves only k1 unreleased.
    session.mark_lookup_keys_released([k0])
    assert session.consume_unreleased_prefetch_owners() == {k1: 1}
    # Second consume is a no-op (one-shot).
    assert session.consume_unreleased_prefetch_owners() == {}

    # New lookup resets claim & released state.
    session.record_prefetch_result(2, (0,), {k0: 1, k1: 1})
    assert session.claim_retrieve_locks(0) is True
    assert session.claim_retrieve_locks(0) is False
    assert session.claim_retrieve_locks(1) is True
    assert session.claim_retrieve_locks(1) is False
    # Once any worker claimed retrieve locks, end_session releases nothing.
    assert session.consume_unreleased_prefetch_owners() == {}


def test_free_lookup_locks_after_end_session_does_not_create_zombie_session(
    mp_env: SimpleNamespace,
) -> None:
    """Late FREE_LOOKUP_LOCKS after END_SESSION must skip without creating a session."""
    module, ctx, session_manager = _make_lookup_module(mp_env)
    key = _make_ipc_key("req-zombie-free")

    # Session already ended (never present / removed).
    module.free_lookup_locks(key, tp_size=1)

    assert session_manager.active_count() == 0
    assert session_manager.get("req-zombie-free") is None
    ctx.storage_manager.finish_read_prefetched.assert_not_called()


def test_consume_prefetch_result_after_end_session_releases_locks_and_no_zombie(
    mp_env: SimpleNamespace,
) -> None:
    """If END_SESSION raced ahead of _consume_prefetch_result, release l1_owners
    immediately without recreating a zombie session."""
    module, ctx, session_manager = _make_lookup_module(mp_env)
    k0 = mp_env.ObjectKey(
        chunk_hash=mp_env.ObjectKey.IntHash2Bytes(10), model_name="m", kv_rank=0
    )
    owners = {k0: 3}
    handle = mp_env.PrefetchHandle(
        prefetch_request_id=42,
        external_request_id="req-race-consume",
        total_requested_keys=2,
        submit_time=0.0,
    )
    ctx.storage_manager.submit_prefetch_task.return_value = handle
    ctx.storage_manager.abandon_prefetch_task.return_value = {}
    ctx.storage_manager.query_prefetch_status.return_value = mp_env.PrefetchResult(
        hit_cells=[mp_env.Bitmap(2, 1)],
        l1_hit_cells=[mp_env.Bitmap(2, 1)],
        l2_hit_cells=[mp_env.Bitmap(2)],
        l1_owners=owners,
    )

    module.lookup(_make_ipc_key("req-race-consume"), tp_size=1)
    # Grab job handle as if query_prefetch_status fetched it before end_session.
    job = module._prefetch_jobs["req-race-consume"]
    module.end_session("req-race-consume")
    assert session_manager.active_count() == 0

    assert module._consume_prefetch_result(job) == 0
    assert session_manager.active_count() == 0
    assert "req-race-consume" not in module._prefetch_jobs
    ctx.storage_manager.finish_read_prefetched.assert_called_once_with(
        [k0], read_locks=1, l1_owners=owners
    )


def test_early_exit_empty_lookup_emits_event_without_zombie_session(
    mp_env: SimpleNamespace,
) -> None:
    """no_gpu_context / empty_chunk_hashes early exits emit END without a session."""
    module, ctx, session_manager = _make_lookup_module(mp_env)
    ctx.layout_desc_registry.find.return_value = None
    ctx.storage_manager.query_prefetch_status.return_value = mp_env.PrefetchResult(
        hit_cells=[], l1_hit_cells=[], l2_hit_cells=[]
    )

    module.lookup(_make_ipc_key("req-no-gpu"), tp_size=1)
    assert session_manager.active_count() == 0
    assert module.query_prefetch_status("req-no-gpu") == 0
    assert session_manager.active_count() == 0
    assert "req-no-gpu" not in module._prefetch_jobs
    end_events = [
        call.args[0]
        for call in ctx.event_bus.publish.call_args_list
        if call.args[0].event_type is mp_env.EventType.MP_LOOKUP_PREFETCH_END
    ]
    assert len(end_events) == 1
    assert end_events[0].metadata["early_exit_reason"] == "no_gpu_context"


def test_end_session_cleans_up_early_empty_job_predating_session(
    mp_env: SimpleNamespace,
) -> None:
    """end_session removes an unqueried early empty job that never made a session."""
    module, ctx, session_manager = _make_lookup_module(mp_env)
    ctx.layout_desc_registry.find.return_value = None

    module.lookup(_make_ipc_key("req-early-end"), tp_size=1)
    assert "req-early-end" in module._prefetch_jobs
    assert session_manager.active_count() == 0

    module.end_session("req-early-end")
    assert "req-early-end" not in module._prefetch_jobs


def test_register_prefetch_job_abandons_displaced_job_and_releases_locks(
    mp_env: SimpleNamespace,
) -> None:
    """Overwriting an unconsumed _prefetch_jobs entry abandons the displaced job."""
    module, ctx, _ = _make_lookup_module(mp_env)
    k0 = mp_env.ObjectKey(
        chunk_hash=mp_env.ObjectKey.IntHash2Bytes(7), model_name="m", kv_rank=0
    )
    h1 = mp_env.PrefetchHandle(
        prefetch_request_id=1,
        external_request_id="req-disp",
        total_requested_keys=2,
        submit_time=0.0,
    )
    h2 = mp_env.PrefetchHandle(
        prefetch_request_id=2,
        external_request_id="req-disp",
        total_requested_keys=2,
        submit_time=1.0,
    )
    ctx.storage_manager.submit_prefetch_task.side_effect = [h1, h2]
    ctx.storage_manager.abandon_prefetch_task.return_value = {k0: 5}

    module.lookup(_make_ipc_key("req-disp"), tp_size=1)
    module.lookup(_make_ipc_key("req-disp"), tp_size=1)

    ctx.storage_manager.abandon_prefetch_task.assert_called_once_with(h1)
    ctx.storage_manager.finish_read_prefetched.assert_called_once_with(
        [k0], read_locks=1, l1_owners={k0: 5}
    )
    assert module._prefetch_jobs["req-disp"].handle is h2


def test_end_session_releases_only_unfreed_locks_after_partial_free(
    mp_env: SimpleNamespace,
) -> None:
    """Partial FREE_LOOKUP_LOCKS + END_SESSION releases only the remaining locks."""
    module, ctx, _ = _make_lookup_module(mp_env)
    hasher = ctx.default_token_hasher
    key = _make_ipc_key("req-partial-free", start=0, end=512, num_tokens=512)
    chunk_hashes = hasher.compute_packed_chunk_hashes(key.token_bytes, start=0, end=512)
    kv_rank = mp_env.ObjectKey.ComputeKVRank(
        world_size=1, global_rank=0, local_world_size=1, local_rank=0
    )
    k0 = mp_env.ObjectKey(chunk_hash=chunk_hashes[0], model_name="m", kv_rank=kv_rank)
    k1 = mp_env.ObjectKey(chunk_hash=chunk_hashes[1], model_name="m", kv_rank=kv_rank)
    owners = {k0: 1, k1: 1}

    ctx.storage_manager.submit_prefetch_task.return_value = mp_env.PrefetchHandle(
        prefetch_request_id=9,
        external_request_id="req-partial-free",
        total_requested_keys=2,
        submit_time=0.0,
    )
    ctx.storage_manager.query_prefetch_status.return_value = mp_env.PrefetchResult(
        hit_cells=[mp_env.Bitmap(2, 2)],
        l1_hit_cells=[mp_env.Bitmap(2, 2)],
        l2_hit_cells=[mp_env.Bitmap(2)],
        l1_owners=owners,
    )

    module.lookup(key, tp_size=1)
    assert module.query_prefetch_status("req-partial-free") == 512

    # Free chunk 0 only, then abort before RETRIEVE runs for chunk 1.
    free_key = _make_ipc_key("req-partial-free", start=0, end=256, num_tokens=512)
    module.free_lookup_locks(free_key, tp_size=1)
    assert ctx.storage_manager.finish_read_prefetched.call_count == 1
    assert ctx.storage_manager.finish_read_prefetched.call_args_list[0].args == ([k0],)

    module.end_session("req-partial-free")
    assert ctx.storage_manager.finish_read_prefetched.call_count == 2
    assert ctx.storage_manager.finish_read_prefetched.call_args_list[1].args == ([k1],)
    assert ctx.storage_manager.finish_read_prefetched.call_args_list[1].kwargs[
        "l1_owners"
    ] == {k1: 1}


def test_wait_prefetch_status_returns_zero_when_job_displaced_while_waiting(
    mp_env: SimpleNamespace,
) -> None:
    """If another lookup replaced _prefetch_jobs[req] during wait, return 0."""
    module, ctx, _ = _make_lookup_module(mp_env)
    h1 = mp_env.PrefetchHandle(
        prefetch_request_id=10,
        external_request_id="req-wait",
        total_requested_keys=2,
        submit_time=0.0,
    )
    h2 = mp_env.PrefetchHandle(
        prefetch_request_id=11,
        external_request_id="req-wait",
        total_requested_keys=2,
        submit_time=1.0,
    )
    ctx.storage_manager.submit_prefetch_task.side_effect = [h1, h2]
    ctx.storage_manager.abandon_prefetch_task.return_value = {}

    def _displace(_handle: Any, _timeout: float) -> bool:
        module.lookup(_make_ipc_key("req-wait"), tp_size=1)
        return True

    ctx.storage_manager.wait_prefetch_status.side_effect = _displace

    module.lookup(_make_ipc_key("req-wait"), tp_size=1)
    assert module.wait_prefetch_status("req-wait", timeout=1.0) == 0
    ctx.storage_manager.query_prefetch_status.assert_not_called()


# ============================================================================
# 3. LMCacheDrivenTransferModule: early read_completion & rejected retrieve
# ============================================================================


def _make_transfer_module(
    env: SimpleNamespace,
    monkeypatch: pytest.MonkeyPatch,
    *,
    registered: bool = True,
    chunk_size: int = 256,
    world_size: int = 1,
) -> tuple[Any, MagicMock, Any, Any]:
    """Build a minimal LMCacheDrivenTransferModule for CPU retrieve tests."""
    transfer_mod = env.transfer_mod
    hasher = env.TokenHasher(chunk_size=chunk_size)
    session_manager = env.SessionManager(hasher, ttl=600.0, cleanup_interval=None)
    ctx = MagicMock()
    ctx.session_manager = session_manager
    ctx.get_read_owners.return_value = None
    ctx.layout_desc_registry.find_shard_replication_desc.return_value = (
        env.DEFAULT_SHARD_REPLICATION_DESC
    )
    ctx.storage_manager.prepare_read_completion.side_effect = lambda keys, owners: (
        "completion",
        list(keys),
        owners,
    )
    ctx.storage_manager.unsafe_read.side_effect = lambda keys, l1_owners=None: (
        list(keys),
        [MagicMock(get_size=MagicMock(return_value=64)) for _ in keys],
    )

    k0 = env.ObjectKey(
        chunk_hash=env.ObjectKey.IntHash2Bytes(1), model_name="m", kv_rank=0
    )
    k1 = env.ObjectKey(
        chunk_hash=env.ObjectKey.IntHash2Bytes(2), model_name="m", kv_rank=0
    )
    ctx.resolve_obj_keys.return_value = [[k0, k1]]

    cache_context = MagicMock()
    cache_context.device = "cpu"
    cache_context.stream = MagicMock()
    cache_context.cupy_stream = MagicMock()
    cache_context.max_batch_size = 4
    cache_context.kv_layer_groups_manager.num_object_groups = 1
    cache_context.kv_layer_groups_manager.num_kernel_groups = 1
    cache_context.kv_layer_groups_manager.get_attn_desc.return_value = SimpleNamespace(
        num_chunks_in_sw=[-1], group_kinds=("attention",)
    )
    cache_context.calculate_num_blocks.return_value = 2
    cache_context.hold_imported_event.return_value = 777

    event_backend = MagicMock()
    event_backend.create_event.return_value = MagicMock()
    event_backend.export_event.return_value = b"evt"
    event_backend.import_event.return_value = MagicMock()

    entry = transfer_mod.ContextEntry(
        cache_context=cache_context,
        model_name="m",
        world_size=world_size,
        token_hasher=hasher,
        event_backend=event_backend,
    )

    module = object.__new__(transfer_mod.LMCacheDrivenTransferModule)
    module._ctx = ctx
    module._lock = threading.Lock()
    module._cache_contexts = {1: entry} if registered else {}
    module._closing_contexts = []

    monkeypatch.setattr(transfer_mod, "torch_dev", MagicMock())
    monkeypatch.setattr(transfer_mod, "downsample_and_stage_block_ids", lambda cc, b: b)
    monkeypatch.setattr(transfer_mod, "submit_callback_to_stream", MagicMock())
    return module, ctx, entry, session_manager


def test_retrieve_unregistered_releases_worker_locks_one_shot_and_no_zombie(
    mp_env: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    """entry is None releases only this worker's locks once without creating zombies."""
    module, ctx, _entry, session_manager = _make_transfer_module(
        mp_env, monkeypatch, registered=False, world_size=2
    )
    rank0 = mp_env.ObjectKey.ComputeKVRank(2, 0, 2, 0)
    rank1 = mp_env.ObjectKey.ComputeKVRank(2, 1, 2, 1)
    k_r0 = mp_env.ObjectKey(
        chunk_hash=mp_env.ObjectKey.IntHash2Bytes(1), model_name="m", kv_rank=rank0
    )
    k_r1 = mp_env.ObjectKey(
        chunk_hash=mp_env.ObjectKey.IntHash2Bytes(1), model_name="m", kv_rank=rank1
    )

    # Case 1: Session already ended -> no zombie session created, no lock release.
    stale_key = _make_ipc_key("req-ended", worker_id=0, world_size=2)
    assert module.retrieve(stale_key, 99, [[0, 1, 2, 3]], b"h").result(0) == (
        b"",
        False,
    )
    assert session_manager.active_count() == 0
    ctx.storage_manager.finish_read_prefetched.assert_not_called()

    # Case 2: Live session with 2 workers -> each worker releases ONLY its own rank
    # and a duplicate call from worker 0 does not double-release.
    sess = session_manager.get_or_create("req-live")
    sess.record_prefetch_result(1, (0,), {k_r0: 1, k_r1: 2})
    w0_key = _make_ipc_key("req-live", worker_id=0, world_size=2)
    w1_key = _make_ipc_key("req-live", worker_id=1, world_size=2)

    assert module.retrieve(w0_key, 99, [[0, 1]], b"h").result(0) == (b"", False)
    assert module.retrieve(w0_key, 99, [[0, 1]], b"h").result(0) == (b"", False)
    assert module.retrieve(w1_key, 99, [[0, 1]], b"h").result(0) == (b"", False)

    assert ctx.storage_manager.finish_read_prefetched.call_count == 2
    assert ctx.storage_manager.finish_read_prefetched.call_args_list[0].args == (
        [k_r0],
    )
    assert ctx.storage_manager.finish_read_prefetched.call_args_list[1].args == (
        [k_r1],
    )


def test_retrieve_closed_entry_releases_locks_without_recreating_zombie_session(
    mp_env: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A closed entry rejects without calling resolve_obj_keys (no zombie session)."""
    module, ctx, entry, session_manager = _make_transfer_module(
        mp_env, monkeypatch, registered=True
    )
    entry.close()
    key = _make_ipc_key("req-closed-entry", worker_id=0)

    res = module.retrieve(key, 1, [[0, 1, 2, 3]], b"h").result(0)
    assert res == (b"", False)
    ctx.resolve_obj_keys.assert_not_called()
    assert session_manager.active_count() == 0


@pytest.mark.parametrize(
    "failure_mode",
    ["block_underflow", "stage_raises", "import_event_raises", "callback_raises"],
)
def test_retrieve_early_failures_release_read_locks_and_publish_end_event(
    mp_env: SimpleNamespace,
    monkeypatch: pytest.MonkeyPatch,
    failure_mode: str,
) -> None:
    """Early failures before GPU transfer must release read_completion on CPU
    and emit fallback MP_RETRIEVE_END."""
    module, ctx, entry, session_manager = _make_transfer_module(
        mp_env, monkeypatch, registered=True
    )
    transfer_mod = mp_env.transfer_mod
    sess = session_manager.get_or_create("req-early-fail")
    sess.record_prefetch_result(2, (0,), {})
    key = _make_ipc_key("req-early-fail", worker_id=0)
    block_ids = [[0, 1, 2, 3]]

    if failure_mode == "block_underflow":
        block_ids = [[0]]  # needs 2 chunks * 2 blocks = 4
        deferred = module.retrieve(key, 1, block_ids, b"h")
        assert deferred.result(0) == (b"evt", False)
    elif failure_mode == "stage_raises":
        monkeypatch.setattr(
            transfer_mod,
            "downsample_and_stage_block_ids",
            MagicMock(side_effect=RuntimeError("staging boom")),
        )
        with pytest.raises(RuntimeError, match="staging boom"):
            module.retrieve(key, 1, block_ids, b"h")
    elif failure_mode == "import_event_raises":
        entry.event_backend.import_event.side_effect = RuntimeError(
            "CUDA_ERROR_INVALID_HANDLE"
        )
        with pytest.raises(RuntimeError, match="CUDA_ERROR_INVALID_HANDLE"):
            module.retrieve(key, 1, block_ids, b"h")
    else:
        monkeypatch.setattr(
            transfer_mod,
            "submit_callback_to_stream",
            MagicMock(side_effect=RuntimeError("launch host func failed")),
        )
        with pytest.raises(RuntimeError, match="launch host func failed"):
            module.retrieve(key, 1, block_ids, b"h")
        # Held imported event must also be released on callback submission failure.
        entry.cache_context.release_imported_event.assert_called_once_with(777)

    # Read locks were claimed and released on CPU via finish_read_by_owner.
    assert sess.retrieve_locks_claimed is True
    ctx.storage_manager.finish_read_by_owner.assert_called_once()
    released = ctx.storage_manager.finish_read_by_owner.call_args.args[0]
    assert released[0] == "completion"
    assert len(released[1]) == 2

    # Fallback MP_RETRIEVE_END paired with MP_RETRIEVE_SUBMITTED.
    published_types = [
        call.args[0].event_type for call in ctx.event_bus.publish.call_args_list
    ]
    assert mp_env.EventType.MP_RETRIEVE_SUBMITTED in published_types
    assert mp_env.EventType.MP_RETRIEVE_END in published_types


def test_retrieve_completion_falls_back_to_cpu_release_on_stream_callback_error(
    mp_env: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    """If submit_callback_to_stream raises inside _RetrieveCompletion.finish(),
    read_completion is still released on CPU instead of leaking."""
    transfer_mod = mp_env.transfer_mod
    monkeypatch.setattr(transfer_mod, "torch_dev", MagicMock())
    monkeypatch.setattr(
        transfer_mod,
        "submit_callback_to_stream",
        MagicMock(side_effect=RuntimeError("cudaLaunchHostFunc failed")),
    )
    storage_manager = MagicMock()
    event_backend = MagicMock()
    event_backend.export_event.return_value = b"evt"
    read_completion = [("owner", ["k0"])]
    completion = transfer_mod._RetrieveCompletion(
        cache_context=MagicMock(device="cpu"),
        event_backend=event_backend,
        event=MagicMock(),
        read_completion=read_completion,
        event_bus=MagicMock(),
        end_event=MagicMock(metadata={}),
        tokens_if_succeeded=256,
        started_at=0.0,
        storage_manager=storage_manager,
    )

    completion.finish(True)

    storage_manager.finish_read_by_owner.assert_called_once_with(read_completion)
    with pytest.raises(RuntimeError, match="cudaLaunchHostFunc failed"):
        completion.response.result(timeout=0)


def test_store_releases_import_token_on_stream_callback_failure(
    mp_env: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    """If submit_callback_to_stream fails for release_imported_event in store(),
    the held import_token is rolled back immediately."""
    transfer_mod = mp_env.transfer_mod
    monkeypatch.setattr(transfer_mod, "torch_dev", MagicMock())
    module, ctx, entry, _ = _make_transfer_module(mp_env, monkeypatch, registered=True)
    monkeypatch.setattr(
        transfer_mod,
        "submit_callback_to_stream",
        MagicMock(side_effect=RuntimeError("callback failed")),
    )
    ctx.resolve_obj_keys.return_value = [["k0"]]
    ctx.resolve_unfull_chunk_obj_keys.return_value = []
    ctx.storage_manager.reserve_write.return_value = {
        "k0": MagicMock(get_size=MagicMock(return_value=16))
    }
    entry.cache_context.hold_imported_event.return_value = 99
    entry.event_backend.import_event.return_value = MagicMock()

    key = _make_ipc_key("req-store-cb", start=0, end=256, num_tokens=256)
    with pytest.raises(RuntimeError, match="callback failed"):
        module.store(key, 1, [[0, 1, 2, 3]], b"evt-ipc")

    entry.cache_context.release_imported_event.assert_called_once_with(99)


def test_engine_driven_prepare_retrieve_claims_retrieve_locks(
    mp_env: SimpleNamespace,
) -> None:
    """EngineDrivenTransferModule.prepare_retrieve claims retrieve locks on the
    session so a subsequent END_SESSION does not double-release them."""
    etm_cls = mp_env.engine_transfer_mod.EngineDrivenTransferModule
    module = etm_cls.__new__(etm_cls)
    hasher = mp_env.TokenHasher(chunk_size=256)
    session_manager = mp_env.SessionManager(hasher, ttl=600.0, cleanup_interval=None)
    ctx = MagicMock()
    ctx.session_manager = session_manager
    ctx.event_bus.has_subscribers.return_value = False
    ctx.resolve_obj_keys.return_value = [["k0"]]
    ctx.layout_desc_registry.find_attn_desc.return_value = MagicMock(
        num_chunks_in_sw=[-1], num_object_groups=1
    )

    k0 = mp_env.ObjectKey(
        chunk_hash=mp_env.ObjectKey.IntHash2Bytes(1), model_name="m", kv_rank=0
    )
    session = session_manager.get_or_create("req-engine", hasher)
    session.record_prefetch_result({k0: 1}, 1)

    strategy = MagicMock()
    strategy.prepare_retrieve.return_value = SimpleNamespace(
        success=True, data=b"ok", context=None
    )
    entry = SimpleNamespace(
        token_hasher=hasher,
        transfer_strategy=strategy,
        num_object_groups=1,
        kv_layer_groups_manager=MagicMock(num_object_groups=1),
        device="cpu",
        attn_window_desc=mp_env.AttnWindowDesc(num_chunks_in_sw=(-1,)),
        chunk_size=256,
        last_seen=0.0,
        metadata=SimpleNamespace(
            group_layouts=None,
            group_windows=(-1,),
            attn_window_desc=mp_env.AttnWindowDesc(num_chunks_in_sw=(-1,)),
            chunk_size=256,
        ),
    )
    module._ctx = ctx
    module._lock = threading.Lock()
    module._engine_driven_contexts = {1: entry}
    module._strategies = {1: strategy}
    module._unread_retrieve_pages = {}
    module._start_transfer = MagicMock()  # type: ignore[method-assign]

    key = _make_ipc_key("req-engine", start=0, end=256, num_tokens=256)
    resp = module.prepare_retrieve(key, 1)

    assert resp.success is True
    assert session.retrieve_locks_claimed is True
    assert session.consume_unreleased_prefetch_owners() == {}


# ============================================================================
# 4. LMCacheDrivenTransferContext: flush retention & concurrent close snapshot
# ============================================================================


def test_flush_inflight_stores_retains_unsettled_futures_under_shared_budget(
    mp_env: SimpleNamespace,
) -> None:
    """Unsettled futures on timeout must stay in _inflight_stores for later flushes."""
    ctx = mp_env.worker_transfer_mod.LMCacheDrivenTransferContext(1, MagicMock())
    ctx._mq_timeout = 5.0

    f_done: MessagingFuture[bool] = MessagingFuture()
    f_done.set_result(True)
    f_slow1: MessagingFuture[bool] = MessagingFuture()
    f_slow2: MessagingFuture[bool] = MessagingFuture()
    ctx._inflight_stores = [f_done, f_slow1, f_slow2]

    t0 = time.monotonic()
    ctx.flush_inflight_stores(timeout=0.05)
    elapsed = time.monotonic() - t0

    # Shared budget across all pending futures (not 2x) and both unsettled retained.
    assert elapsed < 0.5
    assert ctx._inflight_stores == [f_slow1, f_slow2]

    # Once they complete, the next flush drains them completely.
    f_slow1.set_result(True)
    f_slow2.set_result(True)
    ctx.flush_inflight_stores(timeout=0.5)
    assert ctx._inflight_stores == []


def test_flush_inflight_stores_is_noop_when_closed(mp_env: SimpleNamespace) -> None:
    """Closed transfer context returns immediately from flush_inflight_stores."""
    ctx = mp_env.worker_transfer_mod.LMCacheDrivenTransferContext(1, MagicMock())
    ctx._mq_timeout = 5.0
    stuck: MessagingFuture[bool] = MessagingFuture()
    ctx._inflight_stores = [stuck]
    ctx.close()

    t0 = time.monotonic()
    ctx.flush_inflight_stores(timeout=5.0)
    assert time.monotonic() - t0 < 0.2


@pytest.mark.parametrize(
    "op", ["create_recorded_event", "submit_store", "submit_q_store", "submit_retrieve"]
)
def test_lmcache_driven_transfer_context_snapshots_device_on_concurrent_close(
    mp_env: SimpleNamespace,
    monkeypatch: pytest.MonkeyPatch,
    op: str,
) -> None:
    """Concurrent close() clearing _device/_event_backend mid-call must not raise
    AttributeError, and calls after close() must raise RuntimeError cleanly."""
    wt_mod = mp_env.worker_transfer_mod
    monkeypatch.setattr(wt_mod, "torch_dev", MagicMock())

    req_client = MagicMock()
    raw_future = MagicMock()
    dev_future: MessagingFuture[bool] = MessagingFuture()
    dev_future.set_result(True)
    raw_future.to_device_future.return_value = dev_future
    req_client.store.return_value = raw_future
    req_client.store_q.return_value = raw_future
    req_client.retrieve.return_value = raw_future

    ctx = wt_mod.LMCacheDrivenTransferContext(1, req_client)
    device = torch.device("cpu")
    event_backend = MagicMock()

    def _close_mid_call(*_args: Any, **_kwargs: Any) -> Any:
        # Simulate HeartbeatThread calling old_ctx.close() right after the check.
        ctx.close()
        return b"ipc-handle"

    event_backend.create_event.side_effect = _close_mid_call
    event_backend.export_event.side_effect = _close_mid_call
    ctx._device = device
    ctx._event_backend = event_backend

    kv = {"layer.0": torch.zeros(1)}
    event = MagicMock()

    # In-flight call completes using snapshotted locals (no AttributeError).
    if op == "create_recorded_event":
        ctx.create_recorded_event()
        event_backend.record_event.assert_called_once()
    elif op == "submit_store":
        assert ctx.submit_store("r", object(), kv, [[0]], event, 1) is dev_future
        raw_future.to_device_future.assert_called_once_with(
            device=device, event_backend=event_backend
        )
    elif op == "submit_q_store":
        assert ctx.submit_q_store("r", object(), kv, [[0]], event, 1) is dev_future
        raw_future.to_device_future.assert_called_once_with(
            device=device, event_backend=event_backend
        )
    else:
        assert ctx.submit_retrieve("r", object(), kv, [[0]], event, 1) is dev_future
        raw_future.to_device_future.assert_called_once_with(
            device=device, event_backend=event_backend
        )

    # Subsequent call after close() raises RuntimeError (not AttributeError).
    with pytest.raises(RuntimeError, match="not registered"):
        if op == "create_recorded_event":
            ctx.create_recorded_event()
        elif op == "submit_store":
            ctx.submit_store("r", object(), kv, [[0]], event, 1)
        elif op == "submit_q_store":
            ctx.submit_q_store("r", object(), kv, [[0]], event, 1)
        else:
            ctx.submit_retrieve("r", object(), kv, [[0]], event, 1)


# ============================================================================
# 5. Connector & SchedulerAdapter: end_session before cleanup, preemption
#    failed-retrieve demotion -> BYPASS_LMCACHE, and cached_token_stats guard
# ============================================================================


def _make_bare_connector(env: SimpleNamespace, *, lazy_offload: bool = False) -> Any:
    connector_cls = env.connector_mod.LMCacheMPConnector
    connector = connector_cls.__new__(connector_cls)
    connector.request_trackers = {}
    connector.lazy_offload = lazy_offload
    connector._request_snapshot_enabled = False
    connector._observed_requests = {}
    connector._delay_free_req_ids = set()
    connector._store_pins = env.metadata_mod.StorePins(num_workers=1)
    connector._revision_tag = ""
    connector._kv_dtype_tag = ""
    connector.scheduler_adapter = MagicMock()
    if lazy_offload:
        connector._lazy_offload_manager = MagicMock()
    return connector


def _make_fake_request(
    env: SimpleNamespace,
    request_id: str = "req-1",
    *,
    status: Any = None,
    num_computed_tokens: int = 0,
    num_preemptions: int = 0,
    kv_transfer_params: dict[str, Any] | None = None,
) -> Any:
    return SimpleNamespace(
        request_id=request_id,
        status=status if status is not None else env.RequestStatus.WAITING,
        num_computed_tokens=num_computed_tokens,
        num_preemptions=num_preemptions,
        cache_salt="",
        lora_request=None,
        prompt_token_ids=[1, 2, 3, 4],
        num_prompt_tokens=4,
        all_token_ids=[1, 2, 3, 4],
        mm_features=[],
        kv_transfer_params=kv_transfer_params,
    )


@pytest.mark.parametrize("lazy_offload", [False, True])
def test_request_finished_orders_end_session_before_cleanup_lookup_result(
    mp_env: SimpleNamespace, lazy_offload: bool
) -> None:
    """request_finished must call end_session() before cleanup_lookup_result()
    so LMCacheMPSchedulerAdapter.end_session() actually drains in-flight lookups."""
    connector = _make_bare_connector(mp_env, lazy_offload=lazy_offload)
    call_order: list[str] = []
    connector.scheduler_adapter.end_session.side_effect = (
        lambda req_id: call_order.append(f"end:{req_id}")
    )
    connector.scheduler_adapter.cleanup_lookup_result.side_effect = (
        lambda req_id: call_order.append(f"cleanup:{req_id}")
    )
    if lazy_offload:
        connector._lazy_offload_manager.on_request_finished.return_value = (
            SimpleNamespace(sessions_to_end=("req-order",))
        )

    req = _make_fake_request(mp_env, "req-order")
    connector.request_finished(req, [])

    assert call_order == ["end:req-order", "cleanup:req-order"]


def test_request_finished_drains_inflight_lookup_before_sending_end_session(
    mp_env: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    """End-to-end with real LMCacheMPSchedulerAdapter: request_finished() waits
    for the in-flight LOOKUP RPC via lookup.drain() before emitting END_SESSION."""
    adapter_mod = mp_env.adapter_mod
    ack_future: MessagingFuture[None] = MessagingFuture()
    status_future: MessagingFuture[int | None] = MessagingFuture()
    ends: list[str] = []

    class _Client:
        def get_chunk_size(self) -> MessagingFuture[int]:
            f: MessagingFuture[int] = MessagingFuture()
            f.set_result(64)
            return f

        def get_experimental(self) -> MessagingFuture[list[str]]:
            f: MessagingFuture[list[str]] = MessagingFuture()
            f.set_result([])
            return f

        def lookup(self, key: Any, tp_size: int) -> MessagingFuture[None]:
            return ack_future

        def query_prefetch_status(self, request_id: str) -> MessagingFuture[int | None]:
            return status_future

        def end_session(self, request_id: str) -> MessagingFuture[None]:
            ends.append(request_id)
            f: MessagingFuture[None] = MessagingFuture()
            f.set_result(None)
            return f

        def close(self) -> None:
            pass

    class _NoopHB:
        def __init__(self, *_a: Any, **_kw: Any) -> None:
            pass

        def register_recover_callback(self, _cb: Any) -> None:
            pass

        def start(self) -> None:
            pass

        def stop(self) -> None:
            pass

    client = _Client()
    monkeypatch.setattr(adapter_mod, "HeartbeatThread", _NoopHB)
    monkeypatch.setattr(
        adapter_mod.RequestClientFactory,
        "create",
        lambda url, **kwargs: client,
    )
    adapter = adapter_mod.LMCacheMPSchedulerAdapter(
        ["tcp://test-0"],
        None,
        "model",
        16,
        adapter_mod.ParallelStrategy(1, 0, 1, 1, 1),
        mq_timeout=5.0,
    )
    try:
        adapter.maybe_submit_lookup_request("req-drain", pack_token_ids(range(256)))
        assert adapter.get_resolved_lookup_result("req-drain") is None

        connector = _make_bare_connector(mp_env, lazy_offload=False)
        connector.scheduler_adapter = adapter
        req = _make_fake_request(mp_env, "req-drain")

        done = threading.Event()

        def _finish_request() -> None:
            connector.request_finished(req, [])
            done.set()

        thread = threading.Thread(target=_finish_request)
        thread.start()
        try:
            # Blocked in lookup.drain() waiting for in-flight LOOKUP ack.
            assert not done.wait(0.05)
            assert ends == []
            ack_future.set_result(None)
            assert done.wait(1.0)
            assert ends == ["req-drain"]
            assert "req-drain" not in adapter._lookups
        finally:
            ack_future.set_result(None)
            thread.join(timeout=5.0)
    finally:
        adapter.shutdown()


def test_scheduler_adapter_end_session_unhealthy_closes_and_pops_lookup(
    mp_env: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    """When unhealthy, end_session() still pops and closes the tracked LookupState."""
    adapter_mod = mp_env.adapter_mod
    adapter = object.__new__(adapter_mod.LMCacheMPSchedulerAdapter)
    ev = threading.Event()  # cleared -> unhealthy
    adapter._health_events = {"s0": ev}
    adapter._server_urls = ["s0"]
    adapter.req_clients = {"s0": MagicMock()}
    lookup = MagicMock()
    lookup.get_result.return_value = 128
    adapter._lookups = {"req-unhealthy": lookup}

    assert adapter.get_resolved_lookup_result("req-unhealthy") == 128
    adapter.end_session("req-unhealthy")

    lookup.close.assert_called_once()
    assert "req-unhealthy" not in adapter._lookups
    assert adapter.get_resolved_lookup_result("req-unhealthy") is None
    adapter.req_clients["s0"].end_session.assert_not_called()


def test_failed_retrieve_demotion_to_preempted_enters_bypass_lmcache(
    mp_env: SimpleNamespace,
) -> None:
    """vLLM demoting a failed async load to PREEMPTED without incrementing
    num_preemptions must keep the READY tracker so it transitions to
    BYPASS_LMCACHE instead of retrying forever; a genuine preemption resets it."""
    state_cls = mp_env.metadata_mod.LMCacheMPRequestState
    tracker_cls = mp_env.metadata_mod.LMCacheMPRequestTracker
    connector = _make_bare_connector(mp_env, lazy_offload=False)

    req = _make_fake_request(
        mp_env,
        "req-demote",
        status=mp_env.RequestStatus.WAITING,
        num_computed_tokens=0,
        num_preemptions=0,
    )
    tracker = tracker_cls(req)
    assert tracker.last_preemption_count == 0
    tracker.state = state_cls.READY
    tracker.num_lmcache_hit_tokens = 4
    tracker.num_stored_tokens = 4
    tracker.allocated_block_ids = {0: [7]}
    connector.request_trackers[req.request_id] = tracker

    # Failed async load: vLLM sets status = PREEMPTED with num_preemptions == 0.
    req.status = mp_env.RequestStatus.PREEMPTED
    assert connector.get_num_new_matched_tokens(req, 0) == (0, False)
    assert connector.request_trackers[req.request_id] is tracker
    assert tracker.state == state_cls.BYPASS_LMCACHE
    connector.scheduler_adapter.maybe_submit_lookup_request.assert_not_called()

    # Repeated polls while PREEMPTED stay in BYPASS_LMCACHE.
    assert connector.get_num_new_matched_tokens(req, 0) == (0, False)
    assert tracker.state == state_cls.BYPASS_LMCACHE

    # Once locally admitted (READY) and later genuinely preempted
    # (num_preemptions incremented 0 -> 1), tracker resets cleanly.
    tracker.state = state_cls.READY
    req.num_preemptions = 1
    new_tracker = connector._get_or_create_request_tracker(req)
    assert new_tracker is not tracker
    assert new_tracker.state == state_cls.PREFETCHING
    assert new_tracker.last_preemption_count == 1


def test_request_finished_cached_token_stats_guards_missing_tracker(
    mp_env: SimpleNamespace,
) -> None:
    """request_finished with cached_token_stats and no tracker must not assert."""
    connector = _make_bare_connector(mp_env, lazy_offload=False)
    req = _make_fake_request(
        mp_env,
        "req-aborted-early",
        status=mp_env.RequestStatus.FINISHED_ABORTED,
        kv_transfer_params={"cached_token_stats": True},
    )

    delay_free, return_params = connector.request_finished(req, [])

    assert delay_free is False
    assert return_params == {
        "cached_token_stats": {
            "num_vllm_cached_tokens": 0,
            "num_lmcache_cached_tokens": 0,
            "num_lmcache_extra_cached_tokens": 0,
        }
    }
