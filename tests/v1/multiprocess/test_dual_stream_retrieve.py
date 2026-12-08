# SPDX-License-Identifier: Apache-2.0
"""Unit tests for dual-stream full-duplex retrieve and affinity lane isolation."""

# Standard
from types import SimpleNamespace
from typing import Any, Literal
from unittest.mock import MagicMock
import importlib.util
import threading

# Third Party
import pytest
import torch

# First Party
from lmcache.v1.client.transport.factory import RequestClientFactory
from lmcache.v1.memory_management import TensorMemoryObj
from lmcache.v1.multiprocess.config import MPServerConfig
from lmcache.v1.multiprocess.modules import lmcache_driven_transfer as transfer_mod
from lmcache.v1.multiprocess.object_group_transfer import (
    DeferredBlockIds,
    build_dma_contexts,
    downsample_and_stage_block_ids,
    transfer_kv_per_object_group,
    transfer_unfull_chunk,
    trim_unfull_chunk_block_ids,
)
from lmcache.v1.multiprocess.object_group_transfer.gpu_dma import (
    GpuDmaContext,
    GpuDmaEngine,
)
from lmcache.v1.multiprocess.request_handler import (
    HandlerType,
    get_request_handler_options,
    request_handler,
)
from lmcache.v1.multiprocess.transport.server_factory import create_request_server
from lmcache.v1.platform.base.cache_context import BaseCacheContext
from lmcache.v1.platform.devices.cpu.cache_context import CPUCacheContext
import lmcache.lmcache_native as lmcache_native


class _StubStream:
    """Minimal stream token with distinct identity and synchronize tracking."""

    def __init__(self, name: str) -> None:
        self.name = name
        self.ptr = id(self)
        self.sync_count = 0
        self.waited_on: list[Any] = []

    def synchronize(self) -> None:
        self.sync_count += 1

    def wait_stream(self, other: Any) -> None:
        self.waited_on.append(other)


class _DualStreamCPUContext(CPUCacheContext):
    """CPUCacheContext subclass simulating a backend with a separate retrieve stream."""

    def __init__(self, kv_caches: list[Any], chunk_size: int = 32) -> None:
        super().__init__(kv_caches, lmcache_tokens_per_chunk=chunk_size)
        self._ret_stream = _StubStream("retrieve-stream")
        self._ret_cupy_stream = _StubStream("retrieve-cupy-stream")
        self.dma_staging_alloc_count = 0

    @property
    def has_separate_retrieve_stream(self) -> bool:
        return True

    @property
    def retrieve_stream(self) -> Any:
        return self._ret_stream

    @property
    def retrieve_cupy_stream(self) -> Any:
        return self._ret_cupy_stream

    def allocate_dma_staging(self, slots: int, alignment: int = 1) -> Any:
        self.dma_staging_alloc_count += 1
        return super().allocate_dma_staging(slots, alignment=alignment)


class _FakeIPCWrapper:
    def __init__(self, tensor: torch.Tensor) -> None:
        self._tensor = tensor

    def to_tensor(self) -> torch.Tensor:
        return self._tensor

    def close(self) -> None:
        return None


def _make_kv_caches(num_layers: int = 2, num_blocks: int = 8) -> list[Any]:
    return [
        _FakeIPCWrapper(torch.zeros((2, num_blocks, 4, 16, 128), dtype=torch.bfloat16))
        for _ in range(num_layers)
    ]


# ----------------------------------------------------------------------
# 1. BaseCacheContext stream & block_ids isolation
# ----------------------------------------------------------------------


def test_base_cache_context_defaults_retrieve_stream_to_stream() -> None:
    """Backends that do not override retrieve_stream fall back to stream."""
    ctx = CPUCacheContext(_make_kv_caches(), lmcache_tokens_per_chunk=32)
    assert isinstance(ctx, BaseCacheContext)
    assert ctx.retrieve_stream is ctx.stream
    assert ctx.retrieve_cupy_stream is ctx.cupy_stream


def test_stage_block_ids_for_retrieve_isolated_when_dual_stream() -> None:
    """Store and retrieve stage_block_ids write into disjoint GPU buffers."""
    ctx = _DualStreamCPUContext(_make_kv_caches(), chunk_size=32)
    ret_views = ctx.stage_block_ids([[10, 11, 12, 13]], for_retrieve=True)
    store_views = ctx.stage_block_ids([[1, 2, 3, 4]], for_retrieve=False)

    assert ret_views[0].tolist() == [10, 11, 12, 13]
    assert store_views[0].tolist() == [1, 2, 3, 4]
    assert ret_views[0].data_ptr() != store_views[0].data_ptr()


def test_stage_block_ids_for_retrieve_shares_buffer_when_single_stream() -> None:
    """Single-stream backends do not allocate a second block_ids buffer."""
    ctx = CPUCacheContext(_make_kv_caches(), lmcache_tokens_per_chunk=32)
    ret_views = ctx.stage_block_ids([[10, 11]], for_retrieve=True)
    store_views = ctx.stage_block_ids([[1, 2]], for_retrieve=False)

    assert ret_views[0].data_ptr() == store_views[0].data_ptr()


def test_downsample_and_stage_block_ids_respects_for_retrieve() -> None:
    """downsample_and_stage_block_ids isolates retrieve block_ids on dual-stream."""
    ctx = _DualStreamCPUContext(_make_kv_caches(), chunk_size=32)
    ret_gpu = downsample_and_stage_block_ids(ctx, [[4, 5]], for_retrieve=True)
    store_gpu = downsample_and_stage_block_ids(ctx, [[0, 1]], for_retrieve=False)

    assert ret_gpu[0].tolist() == [4, 5]
    assert store_gpu[0].tolist() == [0, 1]
    assert ret_gpu[0].data_ptr() != store_gpu[0].data_ptr()


# ----------------------------------------------------------------------
# 2. GpuDmaContext lazy retrieve staging isolation
# ----------------------------------------------------------------------


def test_gpu_dma_context_direct_copy_allocates_no_retrieve_staging(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Direct-copy H2D transfers must not allocate extra staging VRAM."""
    ctx = _DualStreamCPUContext(_make_kv_caches(), chunk_size=32)
    build_dma_contexts(ctx, lambda _id: (_ for _ in ()).throw(LookupError()))
    shape, dtype = ctx.get_kernel_group_shape_dtype(32, 0)
    raw = torch.zeros(shape.numel() * dtype.itemsize, dtype=torch.uint8)
    obj = TensorMemoryObj(raw, MagicMock(shape=shape, dtype=dtype), None)

    # First Party
    from lmcache.v1.multiprocess.object_group_transfer import gpu_dma as gpu_dma_mod

    monkeypatch.setattr(gpu_dma_mod, "batch_memcpy_available", lambda: True)
    monkeypatch.setattr(gpu_dma_mod, "direct_transfer_supported", lambda *a, **k: True)
    direct_called = MagicMock()
    monkeypatch.setattr(gpu_dma_mod, "run_direct_transfer", direct_called)

    block_ids = downsample_and_stage_block_ids(ctx, [[0, 1]], for_retrieve=True)
    transfer_kv_per_object_group(
        ctx,
        block_ids,
        [obj],
        object_group_id=0,
        batch_size=1,
        skip_first_n_tokens=0,
        direction=lmcache_native.TransferDirection.H2D,
        transfer_key="t-direct",
        block_ids_host=[[0, 1]],
    )

    assert direct_called.call_count == 1
    assert ctx.dma_staging_alloc_count == 0


def test_gpu_dma_context_staged_h2d_uses_separate_staging_buffer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Staged H2D on a dual-stream context lazily allocates dedicated SlotStaging,
    leaving D2H on the context's own staging buffer."""
    ctx = _DualStreamCPUContext(_make_kv_caches(), chunk_size=32)
    dma = GpuDmaContext(GpuDmaEngine(), ctx)

    # First Party
    from lmcache.v1.multiprocess.object_group_transfer import gpu_dma as gpu_dma_mod

    seen_stagings: list[tuple[Any, Any]] = []

    def fake_plan(
        cache_context: Any,
        block_ids_gpu: Any,
        memory_objs: Any,
        object_group_id: int,
        batch_size: int,
        skip_first_n_tokens: int,
        direction: Any,
        *,
        transfer_key: str,
        chunk_range: Any = None,
        staging: Any = None,
    ) -> None:
        seen_stagings.append((direction, staging))

    monkeypatch.setattr(gpu_dma_mod, "batch_memcpy_available", lambda: False)
    monkeypatch.setattr(gpu_dma_mod, "native_plan_available", lambda: True)
    monkeypatch.setattr(gpu_dma_mod, "run_object_group_transfer_plan", fake_plan)

    # First Party
    from lmcache.v1.multiprocess.object_group_transfer.api import BulkyTransfer

    shape, dtype = ctx.get_kernel_group_shape_dtype(32, 0)
    raw = torch.zeros(shape.numel() * dtype.itemsize, dtype=torch.uint8)
    obj = TensorMemoryObj(raw, MagicMock(shape=shape, dtype=dtype), None)
    block_ids = [torch.tensor([0, 1], dtype=torch.long)]

    # D2H must use cache_context staging without allocating retrieve staging.
    d2h = BulkyTransfer(
        [obj],
        0,
        (0, 1),
        0,
        lmcache_native.TransferDirection.D2H,
        1,
        "k-s",
        block_ids,
        (),
    )
    assert dma.maybe_execute_bulky_transfer(d2h) is True
    assert ctx.dma_staging_alloc_count == 0
    assert seen_stagings[-1][1] is ctx

    # First H2D lazily allocates dedicated SlotStaging; second H2D reuses it.
    h2d = BulkyTransfer(
        [obj],
        0,
        (0, 1),
        0,
        lmcache_native.TransferDirection.H2D,
        1,
        "k-r",
        block_ids,
        (),
    )
    assert dma.maybe_execute_bulky_transfer(h2d) is True
    assert dma.maybe_execute_bulky_transfer(h2d) is True
    assert ctx.dma_staging_alloc_count == 1
    assert seen_stagings[-1][1] is not ctx
    assert seen_stagings[-1][1] is seen_stagings[-2][1]

    dma.close()


def test_gpu_dma_context_single_stream_allocates_no_extra_staging(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Single-stream contexts keep using cache_context staging for H2D too."""
    ctx = CPUCacheContext(_make_kv_caches(), lmcache_tokens_per_chunk=32)
    alloc_spy = MagicMock(wraps=ctx.allocate_dma_staging)
    monkeypatch.setattr(ctx, "allocate_dma_staging", alloc_spy)
    dma = GpuDmaContext(GpuDmaEngine(), ctx)

    # First Party
    from lmcache.v1.multiprocess.object_group_transfer import gpu_dma as gpu_dma_mod
    from lmcache.v1.multiprocess.object_group_transfer.api import BulkyTransfer

    seen: list[Any] = []
    monkeypatch.setattr(gpu_dma_mod, "batch_memcpy_available", lambda: False)
    monkeypatch.setattr(gpu_dma_mod, "native_plan_available", lambda: True)
    monkeypatch.setattr(
        gpu_dma_mod,
        "run_object_group_transfer_plan",
        lambda *a, staging=None, **k: seen.append(staging),
    )

    shape, dtype = ctx.get_kernel_group_shape_dtype(32, 0)
    raw = torch.zeros(shape.numel() * dtype.itemsize, dtype=torch.uint8)
    obj = TensorMemoryObj(raw, MagicMock(shape=shape, dtype=dtype), None)
    h2d = BulkyTransfer(
        [obj],
        0,
        (0, 1),
        0,
        lmcache_native.TransferDirection.H2D,
        1,
        "k-r",
        [torch.tensor([0, 1], dtype=torch.long)],
        (),
    )
    assert dma.maybe_execute_bulky_transfer(h2d) is True
    assert alloc_spy.call_count == 0
    assert seen == [ctx]


def test_unfull_chunk_h2d_uses_retrieve_staging_and_block_ids(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Unfull chunk H2D routes through retrieve block_ids and retrieve staging."""
    ctx = _DualStreamCPUContext(_make_kv_caches(), chunk_size=32)
    build_dma_contexts(ctx, lambda _id: (_ for _ in ()).throw(LookupError()))

    ret_host = [[5]]
    skip, lead = trim_unfull_chunk_block_ids(ctx, ret_host, num_tokens=16)
    ret_deferred = DeferredBlockIds(ctx, ret_host, for_retrieve=True)

    store_host = [[2]]
    trim_unfull_chunk_block_ids(ctx, store_host, num_tokens=16)
    store_deferred = DeferredBlockIds(ctx, store_host, for_retrieve=False)

    assert ret_deferred.staged()[0].data_ptr() != store_deferred.staged()[0].data_ptr()

    staged_ptrs: list[int] = []

    def fake_stage(objs: Any, regions: Any, direction: Any) -> None:
        staged_ptrs.append(regions[0].data_ptr())

    # First Party
    from lmcache.v1.multiprocess.object_group_transfer import gpu_dma as gpu_dma_mod
    from lmcache.v1.multiprocess.object_group_transfer import unfull_chunk as unfull_mod

    monkeypatch.setattr(gpu_dma_mod, "batch_memcpy_available", lambda: False)
    monkeypatch.setattr(GpuDmaEngine, "stage", lambda self, *a: fake_stage(*a))
    monkeypatch.setattr(unfull_mod, "_launch_unfull_chunk_kernels", lambda *a: None)

    shape, dtype = ctx.get_kernel_group_shape_dtype(32, 0)
    raw = torch.zeros(shape.numel() * dtype.itemsize, dtype=torch.uint8)
    obj = TensorMemoryObj(raw, MagicMock(shape=shape, dtype=dtype), None)
    store_buf = ctx.get_temp_object_group_buffer(0, 0)

    transfer_unfull_chunk(
        ctx,
        ret_deferred,
        skip,
        lead,
        obj,
        0,
        store_buf,
        lmcache_native.TransferDirection.H2D,
    )
    assert ctx.dma_staging_alloc_count == 1
    assert staged_ptrs[0] != store_buf.data_ptr()


# ----------------------------------------------------------------------
# 3. RequestHandler affinity_lane & parallel store/retrieve dispatch
# ----------------------------------------------------------------------


def test_request_handler_affinity_lane_validation() -> None:
    """affinity_lane requires requires_client_affinity=True."""
    with pytest.raises(ValueError, match="affinity"):

        @request_handler(
            HandlerType.BLOCKING,
            requires_client_affinity=False,
            affinity_lane="retrieve",
        )
        def _bad() -> None:
            return None


def test_lmcache_driven_transfer_store_and_retrieve_use_distinct_lanes() -> None:
    """store and retrieve declare distinct affinity lanes for the same client."""
    store_opts = get_request_handler_options(
        transfer_mod.LMCacheDrivenTransferModule.store
    )
    ret_opts = get_request_handler_options(
        transfer_mod.LMCacheDrivenTransferModule.retrieve
    )
    assert store_opts is not None and ret_opts is not None
    assert store_opts.requires_client_affinity is True
    assert ret_opts.requires_client_affinity is True
    assert store_opts.affinity_lane != ret_opts.affinity_lane
    assert ret_opts.affinity_lane == "retrieve"


_GRPC_MODES: list[Literal["sync", "aio", "native"]] = ["sync", "aio"]
if importlib.util.find_spec("pygrpc_native") is not None:
    _GRPC_MODES.append("native")


class _DualLaneTestModule:
    """Minimal server module exposing default-lane and retrieve-lane RPCs."""

    def __init__(self, barrier: threading.Barrier) -> None:
        self._barrier = barrier
        self.retrieve_gate: threading.Event | None = None
        self.retrieve_entered = threading.Event()

    @property
    def context(self) -> Any:
        return None

    def report_status(self) -> dict[str, Any]:
        return {}

    def close(self) -> None:
        if self.retrieve_gate is not None:
            self.retrieve_gate.set()

    @request_handler(HandlerType.BLOCKING, requires_client_affinity=True)
    def noop(self) -> str:
        self._barrier.wait()
        return threading.current_thread().name

    @request_handler(
        HandlerType.BLOCKING,
        requires_client_affinity=True,
        affinity_lane="retrieve",
    )
    def list_worker_sets(self) -> list[str]:
        if self.retrieve_gate is not None:
            self.retrieve_entered.set()
            assert self.retrieve_gate.wait(timeout=5.0)
        else:
            self._barrier.wait()
        return [threading.current_thread().name]


@pytest.mark.parametrize("grpc_mode", _GRPC_MODES)
def test_grpc_server_isolates_lanes_with_single_gpu_worker(
    grpc_mode: Literal["sync", "aio", "native"],
) -> None:
    """Even with default max_gpu_workers=1, default and retrieve lanes get
    independent pools and run concurrently for the same client."""
    barrier = threading.Barrier(2, timeout=3.0)
    module = _DualLaneTestModule(barrier)
    config = MPServerConfig(
        transport="grpc",
        host="127.0.0.1",
        port=0,
        max_cpu_workers=1,
        max_gpu_workers=1,
        grpc_server_workers=4,
        grpc_server_mode=grpc_mode,
    )
    server: Any = create_request_server([module], config)
    url = f"grpc://127.0.0.1:{server.bound_port}"
    server.start()
    client = RequestClientFactory.create(url)
    try:
        f_store = client.noop()
        f_ret = client.list_worker_sets()

        t_store = f_store.result(timeout=5.0)
        (t_ret,) = f_ret.result(timeout=5.0)
        assert t_store != t_ret
        assert "retrieve" not in t_store
        assert "retrieve" in t_ret
    finally:
        client.close()
        server.close(wait=True)


@pytest.mark.parametrize("grpc_mode", _GRPC_MODES)
def test_grpc_server_tp_clients_do_not_collide_across_lanes(
    grpc_mode: Literal["sync", "aio", "native"],
) -> None:
    """With max_gpu_workers=2 and 2 clients (TP=2), both clients run default
    and retrieve lanes concurrently without wrapping onto shared threads,
    while same-client calls within the retrieve lane remain serialized."""
    barrier = threading.Barrier(4, timeout=3.0)
    module = _DualLaneTestModule(barrier)
    config = MPServerConfig(
        transport="grpc",
        host="127.0.0.1",
        port=0,
        max_cpu_workers=1,
        max_gpu_workers=2,
        grpc_server_workers=8,
        grpc_server_mode=grpc_mode,
    )
    server: Any = create_request_server([module], config)
    url = f"grpc://127.0.0.1:{server.bound_port}"
    server.start()
    client_a = RequestClientFactory.create(url)
    client_b = RequestClientFactory.create(url)
    try:
        # All 4 calls (2 clients x 2 lanes) must overlap simultaneously.
        fa_store = client_a.noop()
        fb_store = client_b.noop()
        fa_ret = client_a.list_worker_sets()
        fb_ret = client_b.list_worker_sets()

        ta_store = fa_store.result(timeout=5.0)
        tb_store = fb_store.result(timeout=5.0)
        (ta_ret,) = fa_ret.result(timeout=5.0)
        (tb_ret,) = fb_ret.result(timeout=5.0)

        assert len({ta_store, tb_store, ta_ret, tb_ret}) == 4

        # Same-client calls on the retrieve lane stay serialized on one thread.
        module.retrieve_gate = threading.Event()
        first = client_a.list_worker_sets()
        assert module.retrieve_entered.wait(timeout=5.0)
        second = client_a.list_worker_sets()
        assert not second.wait(timeout=0.15)
        module.retrieve_gate.set()
        assert first.result(timeout=5.0) == [ta_ret]
        assert second.result(timeout=5.0) == [ta_ret]
    finally:
        if module.retrieve_gate is not None:
            module.retrieve_gate.set()
        client_a.close()
        client_b.close()
        server.close(wait=True)


# ----------------------------------------------------------------------
# 4. LMCacheDrivenTransferModule.retrieve stream routing
# ----------------------------------------------------------------------


def test_retrieve_routes_events_and_callbacks_to_retrieve_stream(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """retrieve() must bind all stream waits, events, and callbacks to
    retrieve_stream / retrieve_cupy_stream, never the store stream."""
    store_stream = _StubStream("store-stream")
    store_cupy = _StubStream("store-cupy")
    ret_stream = _StubStream("retrieve-stream")
    ret_cupy = _StubStream("retrieve-cupy")

    events_recorded: list[Any] = []
    events_waited: list[Any] = []
    bus_streams: list[tuple[Any, Any]] = []
    cb_streams: list[tuple[Any, str]] = []
    active_streams: list[Any] = []
    stage_flags: list[bool] = []

    class _FakeStreamCtx:
        def __init__(self, stream: Any) -> None:
            self._stream = stream

        def __enter__(self) -> None:
            active_streams.append(self._stream)

        def __exit__(self, *args: Any) -> None:
            return None

    class _FakeDeviceCtx:
        def __enter__(self) -> None:
            return None

        def __exit__(self, *args: Any) -> None:
            return None

    monkeypatch.setattr(
        transfer_mod,
        "torch_dev",
        SimpleNamespace(
            device=lambda _d: _FakeDeviceCtx(),
            stream=lambda s: _FakeStreamCtx(s),
        ),
    )
    monkeypatch.setattr(
        transfer_mod,
        "submit_callback_to_stream",
        lambda stream, kind, payload: cb_streams.append((stream, kind)),
    )

    def _stage_ids(
        cc: Any, ids: list[list[int]], *, for_retrieve: bool = False
    ) -> list[torch.Tensor]:
        stage_flags.append(for_retrieve)
        return [torch.tensor(g) for g in ids]

    monkeypatch.setattr(
        transfer_mod,
        "downsample_and_stage_block_ids",
        _stage_ids,
    )

    event_backend = SimpleNamespace(
        create_event=lambda dev: ("ev", dev),
        import_event=lambda handle, dev: ("imp", handle),
        wait_event=lambda ev, stream: events_waited.append(stream),
        record_event=lambda ev, stream: events_recorded.append(stream),
        export_event=lambda ev, dev: b"exported",
    )
    monkeypatch.setattr(transfer_mod, "DeviceHostFuncDispatcher", MagicMock())
    storage_manager = SimpleNamespace(
        prepare_read_completion=lambda keys, owners: [(0, list(keys))],
        finish_read_prefetched=lambda keys: None,
        finish_read_by_owner=lambda c: None,
        unsafe_read=lambda keys, l1_owners=None: (
            list(keys),
            [SimpleNamespace(get_size=lambda: 64) for _ in keys],
        ),
    )
    server_ctx = SimpleNamespace(
        default_chunk_size=32,
        null_block_id=0,
        storage_manager=storage_manager,
        get_read_owners=lambda req_id: {},
        event_bus=SimpleNamespace(
            publish=lambda event: None,
            publish_on_stream=lambda stream, event: bus_streams.append(
                (stream, event.event_type)
            ),
            has_subscribers=lambda _t: False,
        ),
        resolve_obj_keys=lambda key, group_ids: [["k0"]],
    )
    module = transfer_mod.LMCacheDrivenTransferModule(server_ctx)  # type: ignore[arg-type]

    cache_context = SimpleNamespace(
        device=torch.device("cpu"),
        stream=store_stream,
        cupy_stream=store_cupy,
        has_separate_retrieve_stream=True,
        retrieve_stream=ret_stream,
        retrieve_cupy_stream=ret_cupy,
        hold_imported_event=lambda ev: 42,
        release_imported_event=lambda tok: None,
        max_batch_size=4,
        kv_layer_groups_manager=SimpleNamespace(
            num_object_groups=1,
            num_kernel_groups=1,
            object_groups=[SimpleNamespace(kernel_group_indices=[0])],
            get_attn_desc=lambda: SimpleNamespace(
                num_chunks_in_sw=[-1], group_kinds=("attention",)
            ),
        ),
        calculate_num_blocks=lambda chunk_size, group_idx: 2,
        transfer_object_group=lambda *a, **k: None,
    )
    entry = transfer_mod.ContextEntry(
        cache_context=cache_context,  # type: ignore[arg-type]
        model_name="m",
        world_size=1,
        chunk_size=32,
        event_backend=event_backend,  # type: ignore[arg-type]
    )
    monkeypatch.setattr(module, "get_and_touch_context_entry", lambda _id: entry)

    key = SimpleNamespace(
        request_id="req-1",
        cache_salt="",
        worker_id=0,
        end=32,
        has_unfull_chunk=lambda _c: False,
    )
    handle, ok = module.retrieve(
        key,  # type: ignore[arg-type]
        1,
        [[0, 1]],
        b"producer",
    )

    assert ok is True
    assert handle == b"exported"
    assert active_streams == [ret_stream]
    assert events_waited == [ret_stream]
    assert events_recorded == [ret_stream]
    assert stage_flags == [True]
    assert all(s is ret_cupy for s, _ in bus_streams)
    assert len(bus_streams) == 2
    assert cb_streams == [
        (ret_cupy, "release_imported_event"),
        (ret_cupy, "finish_read_by_owner"),
    ]


def test_nvme_dma_context_orders_cross_stream_steps() -> None:
    """NvmeDmaContext inserts wait_stream handoffs when D2H and H2D alternate
    across separate store and retrieve streams."""
    # First Party
    from lmcache.v1.multiprocess.object_group_transfer.api import StepTransfer
    from lmcache.v1.multiprocess.object_group_transfer.nvme_dma import (
        NvmeDmaContext,
    )

    store_stream = _StubStream("store-stream")
    ret_stream = _StubStream("retrieve-stream")
    ctx = SimpleNamespace(
        stream=store_stream,
        retrieve_stream=ret_stream,
        has_separate_retrieve_stream=True,
    )
    engine = SimpleNamespace(stage=lambda *a, **k: None)
    nvme_ctx = NvmeDmaContext(
        engine,  # type: ignore[arg-type]
        ctx,  # type: ignore[arg-type]
    )

    def _step(direction: Any) -> StepTransfer:
        return StepTransfer(
            memory_objs=[],
            block_ids=[],
            staging_regions=lambda _s: [],
            launch_kernels=lambda _s, _b: None,
            direction=direction,
        )

    nvme_ctx.run_step(_step(lmcache_native.TransferDirection.D2H))
    assert store_stream.waited_on == []
    assert ret_stream.waited_on == []

    nvme_ctx.run_step(_step(lmcache_native.TransferDirection.H2D))
    assert ret_stream.waited_on == [store_stream]

    nvme_ctx.run_step(_step(lmcache_native.TransferDirection.D2H))
    assert store_stream.waited_on == [ret_stream]
