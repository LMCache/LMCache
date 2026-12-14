# SPDX-License-Identifier: Apache-2.0
"""CPU unit tests for the degraded-mode GPU block UAF fence.

Covers:
- gRPC transport cancellation, wait_for_ready=False, finite timeout
  (LMCacheTimeoutError), and loopback metadata round-trip on sync and aio
  servers.
- Server-side LMCacheDrivenTransferModule epoch rejection, monotonic lease
  rejection, cross-host CLOCK_MONOTONIC guard, backward compatibility without
  metadata headers, and drain_cv draining/replacement on newer-epoch
  re-registration.
- Client-side LMCacheMPWorkerAdapter monotonic registration epochs,
  per-RPC lease stamping, and non-blocking degraded-mode fencing in
  get_finished(), get_finished_with_lazy_offload(), and pop_ended_pins().
"""

# Standard
from dataclasses import replace
from types import SimpleNamespace
from typing import Any, Literal, cast
from unittest.mock import MagicMock
import socket
import threading
import time

# Third Party
import grpc
import pytest
import torch

# First Party
from lmcache.integration.vllm import vllm_multi_process_adapter as adapter_mod
from lmcache.integration.vllm.vllm_multi_process_adapter import (
    LMCacheMPWorkerAdapter,
    LoadStoreOp,
)
from lmcache.v1.client.transport.grpc_impl.client import (
    GrpcMultiprocessClient,
    _ClientRpc,
)
from lmcache.v1.common.attn_window import AttnWindowDesc
from lmcache.v1.common.custom_types import EngineType, IPCCacheServerKey
from lmcache.v1.common.errors import LMCacheTimeoutError
from lmcache.v1.common.group_view import EngineGroupInfo
from lmcache.v1.common.token_codec import pack_token_ids
from lmcache.v1.common.token_hasher import TokenHasher
from lmcache.v1.distributed.api import MemoryLayoutDesc
from lmcache.v1.multiprocess.config import MPServerConfig
from lmcache.v1.multiprocess.engine_context import LayoutDescRegistry
from lmcache.v1.multiprocess.modules import lmcache_driven_transfer as transfer_mod
from lmcache.v1.multiprocess.modules.lmcache_driven_transfer import (
    ContextEntry,
    LMCacheDrivenTransferModule,
)
from lmcache.v1.multiprocess.request_handler import HandlerType, request_handler
from lmcache.v1.multiprocess.transport.grpc_impl.server_builder import (
    build_grpc_request_server,
)
from lmcache.v1.transport.errors import (
    REQUEST_FAILURES,
    InvalidRequestError,
    MPRequestError,
    MPServerUnavailableError,
)
from lmcache.v1.transport.futures import DeviceMessagingFuture, MessagingFuture
from lmcache.v1.transport.rpc_context import (
    RpcContext,
    get_clock_boot_id,
    get_rpc_context,
    rpc_context,
)


def _sample_key(request_id: str = "req-1") -> IPCCacheServerKey:
    return IPCCacheServerKey(
        model_name="model",
        world_size=1,
        worker_id=0,
        token_bytes=pack_token_ids(list(range(16))),
        start=0,
        end=16,
        request_id=request_id,
    )


def _make_bare_transfer_module(
    monkeypatch: pytest.MonkeyPatch,
) -> tuple[LMCacheDrivenTransferModule, list[MagicMock]]:
    """Build a CPU-only LMCacheDrivenTransferModule with stubbed device calls."""
    module = LMCacheDrivenTransferModule.__new__(LMCacheDrivenTransferModule)
    ctx = MagicMock(name="ctx")
    ctx.default_chunk_size = 16
    ctx.hash_algorithm_name = "blake3"
    ctx.null_block_id = 0
    ctx.stores_unfull_chunks = False
    ctx.event_bus.has_subscribers.return_value = False
    ctx.layout_desc_registry = LayoutDescRegistry()
    ctx.get_read_owners.return_value = None
    ctx.resolve_obj_keys.return_value = [["k0"]]
    ctx.resolve_unfull_chunk_obj_keys.return_value = []
    ctx.storage_manager.reserve_write.side_effect = lambda keys, layout: {
        k: MagicMock(get_size=MagicMock(return_value=16)) for k in keys
    }
    ctx.storage_manager.unsafe_read.side_effect = lambda keys, l1_owners=None: (
        list(keys),
        [MagicMock(get_size=MagicMock(return_value=16)) for _ in keys],
    )
    module._ctx = ctx
    module._cache_contexts = {}
    module._lock = threading.Lock()

    created: list[MagicMock] = []

    def create_ctx(*args: Any, **kwargs: Any) -> MagicMock:
        del args, kwargs
        cc = MagicMock(name=f"cache_context_{len(created)}")
        cc.num_layers = 1
        cc.device = "cpu"
        cc.stream = MagicMock()
        cc.cupy_stream = MagicMock()
        cc.max_batch_size = 4
        cc.calculate_num_blocks.return_value = 1
        cc.kv_layer_groups_manager = SimpleNamespace(
            num_object_groups=1,
            num_kernel_groups=1,
            object_groups=[SimpleNamespace(kernel_group_indices=[0])],
            get_attn_desc=lambda: AttnWindowDesc(
                num_chunks_in_sw=[-1], group_kinds=("attention",)
            ),
        )
        created.append(cc)
        return cc

    event_backend = MagicMock(name="event_backend")
    event_backend.export_event.return_value = b"done-evt"
    monkeypatch.setattr(transfer_mod, "create_cache_context", create_ctx)
    monkeypatch.setattr(
        transfer_mod, "get_event_ipc_backend", lambda *a, **kw: event_backend
    )
    monkeypatch.setattr(
        transfer_mod, "get_layout_desc", lambda *a, **kw: MemoryLayoutDesc([], [])
    )
    monkeypatch.setattr(
        transfer_mod,
        "get_unfull_chunk_layout_desc",
        lambda *a, **kw: MemoryLayoutDesc([], []),
    )
    monkeypatch.setattr(transfer_mod, "build_dma_contexts", lambda *a, **kw: None)
    monkeypatch.setattr(
        transfer_mod, "downsample_and_stage_block_ids", lambda cc, ids: ids
    )
    monkeypatch.setattr(
        transfer_mod, "submit_callback_to_stream", lambda *a, **kw: None
    )
    monkeypatch.setattr(transfer_mod, "torch_dev", MagicMock())
    monkeypatch.setattr(transfer_mod, "Event", MagicMock())
    return module, created


def _register_instance(
    module: LMCacheDrivenTransferModule,
    instance_id: int = 1,
    *,
    reg_epoch: int = 0,
) -> None:
    def _do() -> None:
        module.register_kv_cache(
            instance_id=instance_id,
            kv_caches=[],
            model_name="model",
            world_size=1,
            engine_type=EngineType.VLLM,
            layout_hints={},
            engine_group_infos=[EngineGroupInfo(0, (0,), tokens_per_block=16)],
            event_profile=None,
            chunk_size=16,
            worker_set_id=None,
        )

    if reg_epoch > 0:
        with rpc_context(reg_epoch=reg_epoch):
            _do()
    else:
        _do()


# ------------------------------------------------------------------ #
#  gRPC client/server transport: cancel, timeout, wait_for_ready,    #
#  and loopback metadata round-trip                                  #
# ------------------------------------------------------------------ #


@pytest.mark.parametrize("grpc_server_mode", ["sync", "aio"])
def test_grpc_loopback_metadata_round_trip(
    grpc_server_mode: Literal["sync", "aio"],
) -> None:
    """Loopback gRPC calls propagate epoch/lease/boot-id headers across pools."""
    seen: dict[str, RpcContext | None] = {}

    class _ProbeModule:
        @request_handler(HandlerType.SERIALIZED)
        def get_chunk_size(self) -> int:
            seen["serialized"] = get_rpc_context()
            return 256

        @request_handler(HandlerType.BLOCKING)
        def ping_registered(self, instance_id: int, registration_type: str) -> bool:
            del instance_id, registration_type
            seen["normal"] = get_rpc_context()
            return True

        @request_handler(HandlerType.BLOCKING, requires_client_affinity=True)
        def store(
            self,
            key: IPCCacheServerKey,
            instance_id: int,
            block_ids: list[list[int]],
            event_ipc_handle: bytes,
        ) -> tuple[bytes, bool]:
            del key, instance_id, block_ids, event_ipc_handle
            seen["affinity"] = get_rpc_context()
            return b"evt", True

    server = build_grpc_request_server(
        [cast(Any, _ProbeModule())],
        MPServerConfig(
            transport="grpc",
            host="127.0.0.1",
            port=0,
            max_cpu_workers=2,
            max_gpu_workers=1,
            grpc_server_workers=4,
            grpc_server_mode=grpc_server_mode,
        ),
    )
    server.start()
    client = GrpcMultiprocessClient(  # type: ignore[abstract]
        f"grpc://127.0.0.1:{server.bound_port}"
    )
    try:
        lease_ns = time.monotonic_ns() + 10_000_000_000
        with rpc_context(reg_epoch=3, lease_until_ns=lease_ns, timeout_s=5.0):
            assert client.get_chunk_size().result(timeout=5.0) == 256
            assert (
                client.ping_registered(1, "register_kv_cache").result(timeout=5.0)
                is True
            )
            assert client.store(_sample_key(), 1, [[0]], b"in").result(timeout=5.0) == (
                b"evt",
                True,
            )

        expected = RpcContext(
            reg_epoch=3,
            lease_until_ns=lease_ns,
            clock_boot_id=get_clock_boot_id(),
        )
        assert seen == {
            "serialized": expected,
            "normal": expected,
            "affinity": expected,
        }
    finally:
        client.close()
        server.close()


@pytest.mark.parametrize("grpc_server_mode", ["sync", "aio"])
def test_grpc_cancel_and_finite_timeout_and_wait_for_ready_false(
    grpc_server_mode: Literal["sync", "aio"],
) -> None:
    """MessagingFuture.cancel() cancels in-flight gRPC calls, finite timeout
    raises LMCacheTimeoutError, and data-plane RPCs use wait_for_ready=False."""
    entered = threading.Event()
    release = threading.Event()

    class _SlowModule:
        @request_handler(HandlerType.BLOCKING, requires_client_affinity=True)
        def store(
            self,
            key: IPCCacheServerKey,
            instance_id: int,
            block_ids: list[list[int]],
            event_ipc_handle: bytes,
        ) -> tuple[bytes, bool]:
            del key, instance_id, block_ids, event_ipc_handle
            entered.set()
            release.wait(10.0)
            return b"evt", True

    server = build_grpc_request_server(
        [cast(Any, _SlowModule())],
        MPServerConfig(
            transport="grpc",
            host="127.0.0.1",
            port=0,
            max_cpu_workers=2,
            max_gpu_workers=2,
            grpc_server_workers=4,
            grpc_server_mode=grpc_server_mode,
        ),
    )
    server.start()
    client = GrpcMultiprocessClient(  # type: ignore[abstract]
        f"grpc://127.0.0.1:{server.bound_port}"
    )
    try:
        # 1. Cancel an in-flight call through MessagingFuture.cancel().
        fut = client.store(_sample_key("cancel-req"), 1, [[0]], b"in")
        assert entered.wait(timeout=5.0)
        assert fut.cancel() is True
        assert fut.cancelled() is True
        with pytest.raises(MPServerUnavailableError) as cancel_exc:
            fut.result(timeout=5.0)
        assert cancel_exc.value.code == "CANCELLED"

        # 2. Finite RPC timeout surfaces LMCacheTimeoutError.
        with rpc_context(timeout_s=0.15, wait_for_ready=False):
            timeout_fut = client.store(_sample_key("timeout-req"), 1, [[0]], b"in")
        with pytest.raises(LMCacheTimeoutError):
            timeout_fut.result(timeout=5.0)
    finally:
        release.set()
        client.close()
        server.close()

    # 3. Data-plane RPC against closed port fails fast (wait_for_ready=False).
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        dead_port = sock.getsockname()[1]
    dead_client = GrpcMultiprocessClient(  # type: ignore[abstract]
        f"grpc://127.0.0.1:{dead_port}"
    )
    try:
        t0 = time.monotonic()
        dead_fut = dead_client.store(_sample_key("dead-req"), 1, [[0]], b"in")
        with pytest.raises(MPServerUnavailableError):
            dead_fut.result(timeout=5.0)
        assert time.monotonic() - t0 < 3.0
    finally:
        dead_client.close()


# ------------------------------------------------------------------ #
#  Server-side LMCacheDrivenTransferModule epoch, lease, and drain   #
# ------------------------------------------------------------------ #


def test_server_rejects_stale_epoch_before_store_and_retrieve(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Stale registration epoch is rejected BEFORE touching GPU/storage."""
    module, created = _make_bare_transfer_module(monkeypatch)
    _register_instance(module, instance_id=1, reg_epoch=2)
    cache_ctx = created[0]

    # Stale epoch=1 STORE is rejected before reserve_write or transfer.
    with rpc_context(reg_epoch=1, lease_until_ns=time.monotonic_ns() + 10_000_000_000):
        handle, ok = module.store(_sample_key("s-stale"), 1, [[1]], b"evt")
    assert (handle, ok) == (b"", False)
    cache_ctx.transfer_object_group.assert_not_called()
    cast(MagicMock, module._ctx.storage_manager.reserve_write).assert_not_called()

    # Stale epoch=1 RETRIEVE is rejected before unsafe_read or H2D transfer,
    # and releases reserved lookup read locks on CPU.
    with rpc_context(reg_epoch=1, lease_until_ns=time.monotonic_ns() + 10_000_000_000):
        deferred = module.retrieve(_sample_key("r-stale"), 1, [[1]], b"evt")
    assert deferred.result() == (b"", False)
    cache_ctx.transfer_object_group.assert_not_called()
    cast(MagicMock, module._ctx.storage_manager.unsafe_read).assert_not_called()
    cast(
        MagicMock, module._ctx.storage_manager.finish_read_by_owner
    ).assert_called_once()


def test_server_rejects_expired_monotonic_lease_before_store_and_retrieve(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Expired monotonic lease on same host is rejected before any copy."""
    module, created = _make_bare_transfer_module(monkeypatch)
    _register_instance(module, instance_id=1, reg_epoch=1)
    cache_ctx = created[0]
    expired_ns = time.monotonic_ns() - 1_000_000

    with rpc_context(
        reg_epoch=1,
        lease_until_ns=expired_ns,
        clock_boot_id=get_clock_boot_id(),
    ):
        assert module.store(_sample_key("s-exp"), 1, [[1]], b"evt") == (b"", False)
        assert module.retrieve(_sample_key("r-exp"), 1, [[1]], b"evt").result() == (
            b"",
            False,
        )

    cache_ctx.transfer_object_group.assert_not_called()
    cast(MagicMock, module._ctx.storage_manager.reserve_write).assert_not_called()
    cast(MagicMock, module._ctx.storage_manager.unsafe_read).assert_not_called()


def test_server_same_host_clock_boot_id_guard_skips_cross_host_lease(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A mismatched clock_boot_id skips incomparable CLOCK_MONOTONIC comparison
    while still enforcing reg_epoch."""
    module, created = _make_bare_transfer_module(monkeypatch)
    _register_instance(module, instance_id=1, reg_epoch=2)
    cache_ctx = created[0]
    remote_boot = f"{get_clock_boot_id()}-remote-node"

    # Matching epoch + remote clock_boot_id with small timestamp is allowed.
    with rpc_context(reg_epoch=2, lease_until_ns=1, clock_boot_id=remote_boot):
        handle, ok = module.store(_sample_key("remote-ok"), 1, [[1]], b"evt")
    assert ok is True
    assert handle == b"done-evt"
    assert cache_ctx.transfer_object_group.call_count == 1

    # Mismatched epoch is STILL rejected even for remote clock_boot_id.
    with rpc_context(reg_epoch=1, lease_until_ns=1, clock_boot_id=remote_boot):
        assert module.store(_sample_key("remote-stale"), 1, [[1]], b"evt") == (
            b"",
            False,
        )


def test_server_reregister_newer_epoch_drains_inflight_and_replaces_context(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Re-registration with a newer epoch waits on drain_cv for active epoch-1
    transfers to complete, closes old context, and installs a fresh context."""
    module, created = _make_bare_transfer_module(monkeypatch)
    _register_instance(module, instance_id=1, reg_epoch=1)
    assert len(created) == 1
    old_ctx = created[0]

    # Legacy / same-epoch re-register remains NOOP.
    _register_instance(module, instance_id=1, reg_epoch=1)
    assert len(created) == 1

    # Block an epoch-1 STORE inside transfer_object_group.
    in_transfer = threading.Event()
    release_transfer = threading.Event()

    def slow_transfer(*args: Any, **kwargs: Any) -> None:
        del args, kwargs
        in_transfer.set()
        assert release_transfer.wait(timeout=5.0)

    old_ctx.transfer_object_group.side_effect = slow_transfer

    store_results: list[tuple[bytes, bool]] = []

    def run_store() -> None:
        with rpc_context(
            reg_epoch=1, lease_until_ns=time.monotonic_ns() + 10_000_000_000
        ):
            store_results.append(module.store(_sample_key("inflight"), 1, [[1]], b"e"))

    store_thread = threading.Thread(target=run_store)
    store_thread.start()
    assert in_transfer.wait(timeout=5.0)

    # Start epoch-2 re-registration: it must block on drain_cv until epoch-1 finishes.
    rereg_done = threading.Event()

    def run_rereg() -> None:
        _register_instance(module, instance_id=1, reg_epoch=2)
        rereg_done.set()

    rereg_thread = threading.Thread(target=run_rereg)
    rereg_thread.start()
    assert not rereg_done.wait(timeout=0.15)
    old_ctx.close.assert_not_called()

    # Release epoch-1 transfer -> drain_cv wakes re-register -> old ctx closed,
    # new ctx installed with epoch=2.
    release_transfer.set()
    store_thread.join(timeout=5.0)
    rereg_thread.join(timeout=5.0)
    assert rereg_done.is_set()
    assert store_results == [(b"done-evt", True)]
    old_ctx.close.assert_called_once()
    assert len(created) == 2
    entry = module.context_entries_snapshot()[1]
    assert entry.cache_context is created[1]
    assert entry.registration_epoch == 2

    # Stale epoch-1 re-registration is rejected with InvalidRequestError.
    with pytest.raises(InvalidRequestError, match="Stale registration epoch"):
        _register_instance(module, instance_id=1, reg_epoch=1)

    # touch_instance rejects stale epoch and accepts matching/unversioned epoch.
    with rpc_context(reg_epoch=1):
        assert module.touch_instance(1) is False
    with rpc_context(reg_epoch=2):
        assert module.touch_instance(1) is True
    assert module.touch_instance(1) is True


def test_server_backward_compat_without_metadata_headers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Handlers called directly with no rpc_context remain accepted."""
    module, created = _make_bare_transfer_module(monkeypatch)
    _register_instance(module, instance_id=1, reg_epoch=0)
    _register_instance(module, instance_id=1, reg_epoch=0)
    assert len(created) == 1

    handle, ok = module.store(_sample_key("legacy-s"), 1, [[1]], b"evt")
    assert (handle, ok) == (b"done-evt", True)
    assert module.retrieve(_sample_key("legacy-r"), 1, [[1]], b"evt").result() == (
        b"done-evt",
        True,
    )


# ------------------------------------------------------------------ #
#  Client-side LMCacheMPWorkerAdapter epoch & non-blocking fence     #
# ------------------------------------------------------------------ #


def _make_worker_adapter_for_fence(
    *, lazy_offload: bool = False, transfer_lease_s: float = 0.08
) -> LMCacheMPWorkerAdapter:
    """Create a lightweight LMCacheMPWorkerAdapter without real network I/O."""
    adapter = LMCacheMPWorkerAdapter.__new__(LMCacheMPWorkerAdapter)
    adapter.instance_id = 12345
    adapter.model_name = "model"
    adapter.vllm_block_size = 16
    adapter.blocks_in_chunk = 1
    adapter.lmcache_tokens_per_chunk = 16
    adapter._mq_timeout = 5.0
    adapter._heartbeat_interval = 1.0
    adapter._server_url = "grpc://127.0.0.1:1"
    adapter._mp_transfer_mode = None
    adapter._worker_set_id = None
    adapter.parallel_strategy = SimpleNamespace(  # type: ignore[assignment]
        kv_world_size=1, kv_worker_id=0
    )
    adapter.engine_group_infos = [EngineGroupInfo(0, (0,), tokens_per_block=16)]
    adapter.kv_caches = {"layer.0": torch.zeros(1)}
    adapter._layout_hints = None
    adapter.req_client = MagicMock(name="req_client")
    adapter.transfer_ctx = MagicMock(name="transfer_ctx")
    adapter._transfer_ctx_lock = threading.Lock()
    adapter._shutdown_started = False
    adapter._registration_lock = threading.Lock()
    adapter._kv_caches_released = False
    adapter.dispatcher = None
    adapter.request_telemetry = SimpleNamespace(  # type: ignore[assignment]
        on_request_store_finished=lambda **kwargs: None,
        close=lambda: None,
    )
    adapter.lazy_offload = lazy_offload
    adapter._health_event = threading.Event()
    adapter._health_event.set()
    adapter._heartbeat = cast(Any, object())
    adapter._heartbeat_lock = threading.Lock()
    adapter.store_futures = {}
    adapter._pinned_store_futures = {}
    adapter._ended_pins = []
    adapter.retrieve_futures = {}
    adapter.store_events = {}
    adapter.retrieve_events = {}
    adapter.error_block_ids = set()
    adapter._failed_request_ids = set()
    adapter._dropped_retrieves = set()
    adapter.finished_stores = set()
    adapter.previously_finished = set()
    adapter._returned_finished = set()
    adapter._completed_store_requests = {}
    adapter._failed_store_requests = set()
    adapter._ensure_fence_state()
    adapter._transfer_lease_s = transfer_lease_s
    return adapter


def _make_load_store_op(blocks: list[int], pin_id: int | None = None) -> LoadStoreOp:
    return LoadStoreOp(
        token_bytes=pack_token_ids(list(range(16))),
        block_ids=[blocks],
        start=0,
        end=16,
        pin_id=pin_id,
    )


def test_worker_adapter_increments_epoch_and_stamps_rpc_context(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Registration increments _registration_epoch and transfers stamp epoch + lease."""
    adapter = _make_worker_adapter_for_fence(transfer_lease_s=2.0)
    captured: list[tuple[str, RpcContext | None]] = []

    def make_ctx(*args: Any, **kwargs: Any) -> MagicMock:
        del args, kwargs
        ctx = MagicMock()

        def _register(*a: Any, **kw: Any) -> None:
            del a, kw
            captured.append(("register", get_rpc_context()))

        def _submit_store(*a: Any, **kw: Any) -> MessagingFuture[bool]:
            del a, kw
            captured.append(("store", get_rpc_context()))
            return MessagingFuture()

        def _submit_retrieve(*a: Any, **kw: Any) -> MessagingFuture[bool]:
            del a, kw
            captured.append(("retrieve", get_rpc_context()))
            return MessagingFuture()

        ctx.register.side_effect = _register
        ctx.submit_store.side_effect = _submit_store
        ctx.submit_retrieve.side_effect = _submit_retrieve
        return ctx

    monkeypatch.setattr(adapter_mod, "create_transfer_context", make_ctx)
    monkeypatch.setattr(adapter_mod, "vllm_layout_hints", lambda: {})

    adapter.register_kv_caches({"layer.0": torch.zeros(1)})
    assert adapter._registration_epoch == 1
    assert captured[-1][0] == "register"
    assert captured[-1][1] is not None
    assert captured[-1][1].reg_epoch == 1
    assert captured[-1][1].wait_for_ready is True

    before_ns = time.monotonic_ns()
    adapter.submit_store_request("s-1", _make_load_store_op([1, 2]), None)
    adapter.submit_retrieve_request("r-1", _make_load_store_op([3, 4]), None)
    for op_name, ctx in captured[-2:]:
        assert op_name in ("store", "retrieve")
        assert ctx is not None
        assert ctx.reg_epoch == 1
        assert ctx.lease_until_ns > before_ns
        assert ctx.wait_for_ready is False
        assert ctx.timeout_s == 2.0

    # Unhealthy transition bumps epoch and cancels in-flight futures.
    cancel_s = MagicMock(return_value=True)
    cancel_r = MagicMock(return_value=True)
    adapter.store_futures["s-1"].set_cancel_callback(cancel_s)
    adapter.retrieve_futures["r-1"][0].set_cancel_callback(cancel_r)
    adapter._on_unhealthy_transition()
    assert adapter._registration_epoch == 2
    cancel_s.assert_called_once()
    cancel_r.assert_called_once()

    # Subsequent re-registration advances epoch monotonically again.
    adapter._send_register_kv_caches_request(adapter.kv_caches)
    assert adapter._registration_epoch == 3
    assert captured[-1][1] is not None
    assert captured[-1][1].reg_epoch == 3


def test_degraded_get_finished_nonblocking_lease_fence() -> None:
    """In degraded mode, get_finished() cancels futures and holds GPU blocks
    without blocking until each in-flight transfer's monotonic lease expires."""
    adapter = _make_worker_adapter_for_fence(transfer_lease_s=0.12)
    adapter._registration_epoch = 1

    store_fut: MessagingFuture[bool] = MessagingFuture()
    retrieve_fut: MessagingFuture[bool] = MessagingFuture()
    store_cancel = MagicMock(return_value=True)
    retrieve_cancel = MagicMock(return_value=True)

    def _cancel_and_fail(fut: MessagingFuture[bool], hook: MagicMock) -> Any:
        def _do() -> bool:
            hook()
            # Mimic gRPC immediately resolving a cancelled future locally.
            fut.set_exception(MPServerUnavailableError("CANCELLED", "cancelled"))
            return True

        return _do

    store_fut.set_cancel_callback(_cancel_and_fail(store_fut, store_cancel))
    retrieve_fut.set_cancel_callback(_cancel_and_fail(retrieve_fut, retrieve_cancel))
    adapter.transfer_ctx.submit_store.return_value = store_fut  # type: ignore[union-attr]
    adapter.transfer_ctx.submit_retrieve.return_value = retrieve_fut  # type: ignore[union-attr]

    adapter.submit_store_request("req-store", _make_load_store_op([10, 11]), None)
    adapter.submit_retrieve_request("req-recv", _make_load_store_op([20, 21]), None)

    # Enter degraded mode and also drop a new retrieve at submit time.
    adapter._health_event.clear()
    adapter.submit_retrieve_request("req-dropped", _make_load_store_op([30]), None)

    # Immediate poll: must NOT block, cancels both futures, releases dropped
    # retrieve immediately, and keeps in-flight store/retrieve fenced.
    t0 = time.monotonic()
    ret_stores, ret_retrieves = adapter.get_finished({"req-store"})
    elapsed = time.monotonic() - t0
    assert elapsed < 0.05
    store_cancel.assert_called_once()
    retrieve_cancel.assert_called_once()
    assert ret_stores == set()
    assert ret_retrieves == {"req-dropped"}
    assert "req-store" in adapter._pending_degraded_stores
    assert "req-recv" in adapter._pending_degraded_retrieves
    assert adapter.get_block_ids_with_load_errors() == {30}

    # Still before lease expiry: stays fenced, non-blocking.
    ret_stores, ret_retrieves = adapter.get_finished(set())
    assert ret_stores == set()
    assert ret_retrieves == set()

    # Wait past lease expiry -> both release cleanly.
    time.sleep(0.15)
    ret_stores, ret_retrieves = adapter.get_finished(set())
    assert ret_stores == {"req-store"}
    assert ret_retrieves == {"req-recv"}
    assert adapter.get_block_ids_with_load_errors() == {20, 21}
    assert adapter._pending_degraded_stores == {}
    assert adapter._pending_degraded_retrieves == {}


def test_degraded_get_finished_releases_immediately_when_server_settled() -> None:
    """An RPC already completed or rejected by the server before degraded
    cancellation releases immediately without waiting for its long lease."""
    adapter = _make_worker_adapter_for_fence(transfer_lease_s=30.0)
    adapter._registration_epoch = 1

    done_store: MessagingFuture[bool] = MessagingFuture()
    done_store.set_result(True)
    rejected_retrieve: MessagingFuture[bool] = MessagingFuture()
    rejected_retrieve.set_exception(MPRequestError("INVALID_ARGUMENT", "stale"))

    adapter.transfer_ctx.submit_store.return_value = done_store  # type: ignore[union-attr]
    adapter.transfer_ctx.submit_retrieve.return_value = rejected_retrieve  # type: ignore[union-attr]

    adapter.submit_store_request("req-s", _make_load_store_op([1]), None)
    adapter.submit_retrieve_request("req-r", _make_load_store_op([2, 3]), None)
    adapter._health_event.clear()

    ret_stores, ret_retrieves = adapter.get_finished({"req-s"})
    assert ret_stores == {"req-s"}
    assert ret_retrieves == {"req-r"}
    assert adapter.get_block_ids_with_load_errors() == {2, 3}
    assert adapter._pending_degraded_stores == {}
    assert adapter._pending_degraded_retrieves == {}


def test_degraded_lazy_offload_and_pinned_stores_and_recovery_drain() -> None:
    """Lazy offload receipts and pinned stores obey the non-blocking lease
    fence, and pending degraded entries still drain after recovering healthy."""
    adapter = _make_worker_adapter_for_fence(lazy_offload=True, transfer_lease_s=0.1)
    adapter._registration_epoch = 1

    store_fut: MessagingFuture[bool] = MessagingFuture()
    store_fut.set_cancel_callback(lambda: True)
    retrieve_fut: MessagingFuture[bool] = MessagingFuture()
    retrieve_fut.set_cancel_callback(lambda: True)
    adapter.transfer_ctx.submit_store.return_value = store_fut  # type: ignore[union-attr]
    adapter.transfer_ctx.submit_retrieve.return_value = retrieve_fut  # type: ignore[union-attr]

    adapter.submit_store_request("req-s", _make_load_store_op([5], pin_id=99), None)
    adapter.submit_retrieve_request("req-r", _make_load_store_op([6]), None)

    adapter._health_event.clear()
    # Before lease expires: store receipt, retrieve, and pin stay held.
    assert adapter.get_finished_with_lazy_offload() == (None, set())
    assert adapter.get_completed_store_requests() is None
    assert adapter.pop_ended_pins() == []

    # Recover back to healthy BEFORE lease expires: entries must still drain
    # once the lease expires so nothing leaks across recovery.
    adapter._health_event.set()
    assert adapter.get_finished_with_lazy_offload() == (None, set())
    assert adapter.pop_ended_pins() == []

    time.sleep(0.13)
    assert adapter.get_finished_with_lazy_offload() == (None, {"req-r"})
    assert adapter.get_completed_store_requests() == {"req-s": 1}
    assert adapter.get_failed_store_requests() == {"req-s"}
    assert adapter.get_failed_request_ids() == {"req-r"}
    assert adapter.pop_ended_pins() == [99]
    assert adapter.pop_ended_pins() == []


def test_context_entry_active_transfer_drain_cv() -> None:
    """ContextEntry.close() blocks on drain_cv for active stores and retrieves."""
    cache_ctx = MagicMock()
    entry = ContextEntry(
        cache_context=cache_ctx,
        model_name="model",
        world_size=1,
        token_hasher=TokenHasher(16),
        registration_epoch=1,
    )
    entered = threading.Event()
    release = threading.Event()
    closed = threading.Event()

    def hold_transfer() -> None:
        with entry.running_transfer(RpcContext(reg_epoch=1)) as rejection:
            assert rejection is None
            entered.set()
            assert release.wait(timeout=5.0)

    def close_entry() -> None:
        entry.close()
        closed.set()

    t_hold = threading.Thread(target=hold_transfer)
    t_hold.start()
    assert entered.wait(timeout=5.0)

    t_close = threading.Thread(target=close_entry)
    t_close.start()
    assert not closed.wait(timeout=0.1)
    cache_ctx.close.assert_not_called()

    # New transfer arriving while closing is rejected immediately.
    with entry.running_transfer(RpcContext(reg_epoch=1)) as rejection:
        assert rejection == "closed registration"

    release.set()
    t_hold.join(timeout=5.0)
    t_close.join(timeout=5.0)
    assert closed.is_set()
    cache_ctx.close.assert_called_once()
    assert replace(entry, registration_epoch=2).registration_epoch == 2


def test_degraded_cancel_device_future_then_recover_poll_transfer() -> None:
    """Regression: degraded-mode cancel on an in-flight DeviceMessagingFuture
    followed by recovery back to healthy mode must never crash WorkerProc via
    an uncaught exception in _poll_transfer() / get_finished()."""
    adapter = _make_worker_adapter_for_fence(transfer_lease_s=1.0)
    adapter._registration_epoch = 1

    # Simulate GrpcMultiprocessClient._call() cancellation setting
    # MPServerUnavailableError("CANCELLED", ...) on the raw future.
    raw_retrieve: MessagingFuture[tuple[bytes, bool]] = MessagingFuture()

    def _cancel_grpc_retrieve() -> bool:
        raw_retrieve.set_exception(
            MPServerUnavailableError("CANCELLED", "gRPC request cancelled")
        )
        return True

    raw_retrieve.set_cancel_callback(_cancel_grpc_retrieve)
    dev_retrieve = DeviceMessagingFuture.FromMessagingFuture(raw_retrieve, device="cpu")

    # Also cover a timed-out store future (LMCacheTimeoutError).
    raw_store: MessagingFuture[tuple[bytes, bool]] = MessagingFuture()

    def _cancel_grpc_store() -> bool:
        raw_store.set_exception(LMCacheTimeoutError("LMCache gRPC store timed out"))
        return True

    raw_store.set_cancel_callback(_cancel_grpc_store)
    dev_store = DeviceMessagingFuture.FromMessagingFuture(raw_store, device="cpu")

    adapter.transfer_ctx.submit_retrieve.return_value = dev_retrieve  # type: ignore[union-attr]
    adapter.transfer_ctx.submit_store.return_value = dev_store  # type: ignore[union-attr]

    adapter.submit_retrieve_request("req-r-cancel", _make_load_store_op([40, 41]), None)
    adapter.submit_store_request("req-s-cancel", _make_load_store_op([42]), None)

    # 1. Heartbeat enters degraded mode and cancels in-flight DeviceMessagingFutures.
    adapter._health_event.clear()
    adapter._on_unhealthy_transition()
    assert dev_retrieve.cancelled() is True
    assert dev_store.cancelled() is True

    # 2. Direct _poll_transfer() check: must return (True, False), never raise.
    assert adapter_mod._poll_transfer("req-r-cancel", dev_retrieve) == (True, False)
    assert adapter_mod._poll_transfer("req-s-cancel", dev_store) == (True, False)

    # 3. Server recovers to healthy BEFORE get_finished() runs in degraded mode.
    adapter._health_event.set()
    ret_stores, ret_retrieves = adapter.get_finished({"req-s-cancel"})
    assert ret_stores == {"req-s-cancel"}
    assert ret_retrieves == {"req-r-cancel"}
    assert adapter.get_block_ids_with_load_errors() == {40, 41}
    assert "req-r-cancel" not in adapter.retrieve_futures
    assert "req-s-cancel" not in adapter.store_futures


def test_grpc_client_cancel_and_timeout_always_in_request_failures() -> None:
    """Every gRPC cancel / FutureCancelledError / FutureTimeoutError /
    DEADLINE_EXCEEDED / RpcError failure on GrpcMultiprocessClient._call() maps
    into REQUEST_FAILURES so _poll_transfer() never crashes WorkerProc."""
    client = cast(
        GrpcMultiprocessClient, object.__new__(cast(Any, GrpcMultiprocessClient))
    )
    client._metadata = (("x-client-id-bin", b"0"),)
    codec = cast(
        Any,
        SimpleNamespace(
            request_encoder=lambda args, kwargs: b"",
            response_decoder=lambda msg: msg,
        ),
    )

    class _FakeRpcError(grpc.RpcError):
        def __init__(self, status: grpc.StatusCode, detail: str) -> None:
            self._status = status
            self._detail = detail

        def code(self) -> grpc.StatusCode:
            return self._status

        def details(self) -> str:
            return self._detail

    class _FakeGrpcFuture:
        def __init__(self, mode: str) -> None:
            self._mode = mode
            self._cancelled = False
            self._cb: Any = None

        def cancel(self) -> bool:
            self._cancelled = True
            if self._cb is not None:
                self._cb(self)
            return True

        def cancelled(self) -> bool:
            return self._mode == "cancelled" and self._cancelled

        def result(self) -> Any:
            if self._mode == "future_cancelled_race":
                raise grpc.FutureCancelledError()
            if self._mode == "future_timeout":
                raise grpc.FutureTimeoutError()
            if self._mode == "deadline_exceeded":
                raise _FakeRpcError(grpc.StatusCode.DEADLINE_EXCEEDED, "deadline")
            if self._mode == "rpc_cancelled":
                raise _FakeRpcError(grpc.StatusCode.CANCELLED, "peer cancelled")
            if self._mode == "rpc_invalid_argument":
                raise _FakeRpcError(grpc.StatusCode.INVALID_ARGUMENT, "stale epoch")
            return b"ok"

        def add_done_callback(self, fn: Any) -> None:
            self._cb = fn
            if self._mode != "cancelled":
                fn(self)

    for mode, expected_cls in (
        ("cancelled", MPServerUnavailableError),
        ("future_cancelled_race", MPServerUnavailableError),
        ("future_timeout", LMCacheTimeoutError),
        ("deadline_exceeded", LMCacheTimeoutError),
        ("rpc_cancelled", MPServerUnavailableError),
        ("rpc_invalid_argument", MPRequestError),
    ):
        fake_call = _FakeGrpcFuture(mode)
        stub_method = MagicMock()
        stub_method.future.return_value = fake_call
        rpc = _ClientRpc(stub_method=stub_method, codec=codec, name="retrieve")
        fut = client._call(rpc, (), {})
        assert isinstance(fut, MessagingFuture)
        if mode == "cancelled":
            assert fut.cancel() is True
        with pytest.raises(expected_cls) as err:
            fut.result(timeout=1.0)
        assert isinstance(err.value, REQUEST_FAILURES)
        # Verify _poll_transfer catches it cleanly even through DeviceMessagingFuture.
        dev = DeviceMessagingFuture.FromMessagingFuture(
            cast(MessagingFuture[tuple[bytes, Any]], fut), device="cpu"
        )
        assert adapter_mod._poll_transfer(f"req-{mode}", dev) == (True, False)
