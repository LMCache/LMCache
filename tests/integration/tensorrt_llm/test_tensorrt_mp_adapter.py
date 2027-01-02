# SPDX-License-Identifier: Apache-2.0
"""CPU-only caller tests for the TensorRT-LLM multiprocess adapter."""

# Standard
from types import ModuleType, SimpleNamespace
from unittest.mock import MagicMock
import builtins
import importlib
import sys

# Third Party
import pytest

# First Party
from lmcache.v1.common.custom_types import PrefetchStatus


@pytest.fixture
def trt_mp_module(monkeypatch: pytest.MonkeyPatch):
    """Import the adapter with its optional TensorRT-LLM API stubbed."""

    class _ConnectorBase:
        def __init__(self, llm_args: object) -> None:
            self._llm_args = llm_args

    modules = {
        name: ModuleType(name)
        for name in (
            "tensorrt_llm",
            "tensorrt_llm._torch",
            "tensorrt_llm._torch.pyexecutor",
            "tensorrt_llm._torch.pyexecutor.connectors",
            "tensorrt_llm._torch.pyexecutor.connectors.kv_cache_connector",
            "tensorrt_llm.bindings",
            "tensorrt_llm.bindings.internal",
            "tensorrt_llm.bindings.internal.batch_manager",
            "tensorrt_llm.llmapi",
            "tensorrt_llm.llmapi.llm_args",
        )
    }
    modules["tensorrt_llm"].mpi_rank = lambda: 0  # type: ignore[attr-defined]
    connector_module = modules[
        "tensorrt_llm._torch.pyexecutor.connectors.kv_cache_connector"
    ]
    connector_module.KvCacheConnectorScheduler = _ConnectorBase  # type: ignore[attr-defined]
    connector_module.KvCacheConnectorWorker = _ConnectorBase  # type: ignore[attr-defined]
    connector_module.SchedulerOutput = object  # type: ignore[attr-defined]
    modules["tensorrt_llm.bindings.internal.batch_manager"].LlmRequest = object  # type: ignore[attr-defined]
    modules["tensorrt_llm.llmapi.llm_args"].TorchLlmArgs = object  # type: ignore[attr-defined]

    for name, module in modules.items():
        monkeypatch.setitem(sys.modules, name, module)

    module_name = "lmcache.integration.tensorrt_llm.tensorrt_mp_adapter"
    monkeypatch.delitem(sys.modules, module_name, raising=False)
    module = importlib.import_module(module_name)
    yield module
    sys.modules.pop(module_name, None)


def test_failed_retrieve_waits_for_device_result_and_fails_closed(
    trt_mp_module,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A False device transfer result cannot be treated as a loaded KV hit."""
    module = trt_mp_module
    worker = module.LMCacheMPKvConnectorWorker.__new__(
        module.LMCacheMPKvConnectorWorker
    )
    worker._metadata = module.LMCacheMPConnectorMetadata(
        loads={7: module._BlockSpec(tokens=[1, 2], block_ids=[3])}
    )
    worker._req_client = MagicMock(name="req_client")
    worker._mq_timeout = 5.0
    worker._instance_id = 42
    worker._device = "cpu"
    worker._create_key = MagicMock(return_value=SimpleNamespace())

    event = MagicMock(name="event")
    event.ipc_handle.return_value = b"producer-event"
    event_backend = MagicMock(name="event_backend")
    event_backend.create_event.return_value = event
    event_backend.export_event.side_effect = (
        lambda exported_event, device: exported_event.ipc_handle()
    )
    worker._event_backend = event_backend

    device_future = MagicMock(name="device_future")
    device_future.result.return_value = False
    raw_future = MagicMock(name="raw_future")
    raw_future.to_device_future.return_value = device_future
    worker._req_client.retrieve.return_value = raw_future

    with pytest.raises(RuntimeError, match="refusing to use unloaded KV blocks"):
        worker.start_load_kv(MagicMock(name="stream"))

    raw_future.to_device_future.assert_called_once_with(
        device="cpu",
        event_backend=event_backend,
    )
    raw_future.retain_reference.assert_called_once_with(event)
    device_future.result.assert_called_once_with(timeout=5.0)


def test_lookup_uses_block_aligned_server_chunk_size(
    trt_mp_module,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """TensorRT-LLM lookup boundaries use the aligned server minimum."""
    module = trt_mp_module
    client = MagicMock(name="req_client")
    client.get_chunk_size.return_value.result.return_value = 250
    client.query_prefetch_status.return_value.result.return_value = PrefetchStatus(0)
    monkeypatch.setattr(
        module.RequestClientFactory,
        "create",
        MagicMock(return_value=client),
    )
    llm_args = SimpleNamespace(
        kv_cache_config=SimpleNamespace(tokens_per_block=64),
        kv_connector_config=SimpleNamespace(server_url="tcp://127.0.0.1:5555"),
        tensor_parallel_size=1,
        pipeline_parallel_size=1,
        model="trt-test-model",
    )
    scheduler = module.LMCacheMPKvConnectorScheduler(llm_args)
    request = SimpleNamespace(request_id=7, get_tokens=lambda beam: list(range(300)))

    assert scheduler.get_num_new_matched_tokens(request, 0) == (0, False)
    assert client.lookup.call_args.args[0].end == 256


def test_store_wait_retains_event_on_raw_future(
    trt_mp_module,
) -> None:
    """A timed store keeps its exported event alive on the raw future."""
    module = trt_mp_module
    worker = module.LMCacheMPKvConnectorWorker.__new__(
        module.LMCacheMPKvConnectorWorker
    )
    worker._metadata = module.LMCacheMPConnectorMetadata(
        saves={7: module._BlockSpec(tokens=[1, 2], block_ids=[3])}
    )
    worker._req_client = MagicMock(name="req_client")
    worker._mq_timeout = 5.0
    worker._instance_id = 42
    worker._device = "cpu"
    worker._create_key = MagicMock(return_value=SimpleNamespace())

    event = MagicMock(name="event")
    event.ipc_handle.return_value = b"producer-event"
    event_backend = MagicMock(name="event_backend")
    event_backend.create_event.return_value = event
    event_backend.export_event.side_effect = (
        lambda exported_event, device: exported_event.ipc_handle()
    )
    worker._event_backend = event_backend

    device_future = MagicMock(name="device_future")
    device_future.result.return_value = True
    raw_future = MagicMock(name="raw_future")
    raw_future.to_device_future.return_value = device_future
    worker._req_client.store.return_value = raw_future

    worker.wait_for_save(MagicMock(name="stream"))

    raw_future.to_device_future.assert_called_once_with(
        device="cpu",
        event_backend=event_backend,
    )
    raw_future.retain_reference.assert_called_once_with(event)
    device_future.result.assert_called_once_with(timeout=5.0)


def test_lookup_carries_trt_prefix_hit_hint(trt_mp_module) -> None:
    """The LOOKUP reports TensorRT-LLM's prefix-cache hit to the server's KV
    load policy."""
    module = trt_mp_module
    scheduler = module.LMCacheMPKvConnectorScheduler.__new__(
        module.LMCacheMPKvConnectorScheduler
    )
    scheduler._block_size = 4
    scheduler._chunk_size = 4
    scheduler._pending = {}
    scheduler._mq_timeout = 5.0
    scheduler._model_name = "m"
    scheduler._world_size = 1
    scheduler._req_client = MagicMock(name="req_client")
    scheduler._req_client.query_prefetch_status.return_value.result.return_value = (
        PrefetchStatus(0)
    )
    request = SimpleNamespace(request_id=7, get_tokens=lambda beam: list(range(16)))

    assert scheduler.get_num_new_matched_tokens(request, 4) == (0, False)

    lookup_key = scheduler._req_client.lookup.call_args.args[0]
    assert lookup_key.request_configs == {"lmcache.hint.engine_computed_tokens": 4}


def test_package_import_does_not_load_inprocess(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The MP package must not attempt to import the optional InProcess engine."""
    original_import = builtins.__import__

    def import_without_inprocess(
        name: str,
        globals: dict[str, object] | None = None,
        locals: dict[str, object] | None = None,
        fromlist: tuple[str, ...] = (),
        level: int = 0,
    ) -> ModuleType:
        if name == "lmcache.inprocess" or name.startswith("lmcache.inprocess."):
            pytest.fail(f"core TensorRT package attempted optional import: {name}")
        return original_import(name, globals, locals, fromlist, level)

    monkeypatch.setattr(builtins, "__import__", import_without_inprocess)
    module = importlib.import_module("lmcache.integration.tensorrt_llm")
    importlib.reload(module)
    assert "LMCacheKvConnectorScheduler" not in module.__all__


@pytest.mark.parametrize(
    ("num_computed", "cached", "start", "skip"),
    [(0, 80, 0, 0), (32, 80, 32, 0), (36, 80, 32, 4), (12, 16, 0, 12)],
    ids=[
        "no-trt-prefix",
        "trt-holds-two-chunks",
        "trt-prefix-mid-chunk",
        "hit-within-first-chunk",
    ],
)
def test_retrieve_covers_only_the_locked_range(
    trt_mp_module: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
    num_computed: int,
    cached: int,
    start: int,
    skip: int,
) -> None:
    """A lookup hit frees the chunks inside TensorRT-LLM's prefix and
    retrieves the rest, so each lookup lock is released exactly once."""
    module = trt_mp_module
    client = MagicMock(spec=module.RequestClient)
    client.get_chunk_size.return_value.result.return_value = 16
    client.query_prefetch_status.return_value.result.return_value = PrefetchStatus(
        cached
    )
    monkeypatch.setattr(
        module.RequestClientFactory, "create", MagicMock(return_value=client)
    )
    monkeypatch.setattr(module, "RawCudaIPCWrapper", MagicMock())
    monkeypatch.setattr(module, "get_event_ipc_backend", MagicMock())
    monkeypatch.setattr(
        "transformers.AutoConfig.from_pretrained",
        lambda name: SimpleNamespace(hidden_size=128, num_attention_heads=8),
    )
    llm_args = SimpleNamespace(
        kv_cache_config=SimpleNamespace(tokens_per_block=4),
        kv_connector_config=None,
        tensor_parallel_size=1,
        pipeline_parallel_size=1,
        model="m",
    )
    scheduler = module.LMCacheMPKvConnectorScheduler(llm_args)
    worker = module.LMCacheMPKvConnectorWorker(llm_args)
    worker.register_kv_caches(module.torch.empty(32, 1, 2, 512))

    tokens = list(range(128))
    request = SimpleNamespace(request_id=7, get_tokens=lambda beam: tokens)
    assert scheduler.get_num_new_matched_tokens(request, num_computed) == (
        cached - num_computed,
        False,
    )
    new_request = SimpleNamespace(
        request_id=7,
        new_block_ids=list(range(32)),
        computed_position=num_computed,
        num_scheduled_tokens=len(tokens) - cached,
        new_tokens=tokens,
    )
    worker._metadata = scheduler.build_connector_meta(
        SimpleNamespace(new_requests=[new_request], cached_requests=[])
    )
    worker.start_load_kv(MagicMock())

    if start:
        free_key = client.free_lookup_locks.call_args.args[0]
        assert (free_key.start, free_key.end) == (0, start)
    else:
        client.free_lookup_locks.assert_not_called()
    key, _, block_ids, _, skip_first_n_tokens = client.retrieve.call_args.args
    assert (key.start, key.end) == (start, cached)
    assert block_ids == [list(range(start // 4, cached // 4))]
    assert skip_first_n_tokens == skip


def _scheduler_and_worker(module: ModuleType, monkeypatch, lmcache_hit: int = 0):
    """A real scheduler and worker with 4-token blocks and 16-token chunks."""
    client = MagicMock(spec=module.RequestClient)
    client.get_chunk_size.return_value.result.return_value = 16
    client.query_prefetch_status.return_value.result.return_value = PrefetchStatus(
        lmcache_hit
    )
    client.retrieve.return_value.to_device_future.return_value.result.return_value = (
        True
    )
    client.store.return_value.to_device_future.return_value.result.return_value = True
    monkeypatch.setattr(
        module.RequestClientFactory, "create", MagicMock(return_value=client)
    )
    monkeypatch.setattr(module, "RawCudaIPCWrapper", MagicMock())
    monkeypatch.setattr(module, "get_event_ipc_backend", MagicMock())
    monkeypatch.setattr(
        "transformers.AutoConfig.from_pretrained",
        lambda name: SimpleNamespace(hidden_size=128, num_attention_heads=8),
    )
    llm_args = SimpleNamespace(
        kv_cache_config=SimpleNamespace(tokens_per_block=4),
        kv_connector_config=None,
        tensor_parallel_size=1,
        pipeline_parallel_size=1,
        model="m",
    )
    scheduler = module.LMCacheMPKvConnectorScheduler(llm_args)
    worker = module.LMCacheMPKvConnectorWorker(llm_args)
    worker.register_kv_caches(module.torch.empty(32, 1, 2, 512))
    return scheduler, worker, client


def _run_step(scheduler, worker, client, step, first: bool) -> list:
    """Build one step's metadata, run the worker and return its STOREs."""
    worker._metadata = scheduler.build_connector_meta(
        SimpleNamespace(
            new_requests=[step] if first else [],
            cached_requests=[] if first else [step],
        )
    )
    worker.start_load_kv(MagicMock())
    client.store.reset_mock()
    worker.wait_for_save(MagicMock())
    return [
        (key.start, key.end, block_ids)
        for key, _, block_ids, _ in (c.args for c in client.store.call_args_list)
    ]


@pytest.mark.parametrize(
    ("prompt_len", "first_step", "step_len", "trt_prefix", "lmcache_hit", "expected"),
    [
        (128, 32, 32, 0, 0, [(32, 0, 32), (64, 32, 64), (96, 64, 96), (128, 96, 128)]),
        (128, 32, 32, 0, 48, [(80, 0, 80), (112, 80, 112), (128, 112, 128)]),
        (
            120,
            24,
            24,
            8,
            0,
            [(32, 0, 32), (56, 32, 48), (80, 48, 80), (104, 80, 96), (120, 96, 112)],
        ),
        (128, 2, 32, 0, 0, [(34, 0, 32), (66, 32, 64), (98, 64, 96), (128, 96, 128)]),
    ],
    ids=[
        "miss",
        "lmcache-hit",
        "unaligned-steps-trt-prefix",
        "first-step-under-a-block",
    ],
)
@pytest.mark.parametrize(
    "all_blocks_on_first_step", [True, False], ids=["kv-manager-v1", "kv-manager-v2"]
)
def test_chunked_prefill_stores_only_computed_chunks(
    trt_mp_module: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
    all_blocks_on_first_step: bool,
    prompt_len: int,
    first_step: int,
    step_len: int,
    trt_prefix: int,
    lmcache_hit: int,
    expected: list,
) -> None:
    """With chunked prefill, TensorRT-LLM reports the whole prompt in the first
    step's ``new_tokens``. KVCacheManager (V1) also reports every block it
    allocated for the prompt on that step; KVCacheManagerV2 reports a block once
    its rows are computed, and the last step reports the partial block. Each
    step may store only the whole chunks that the TensorRT-LLM prefix, the
    LMCache load and the forward passes so far have completed. A first step
    that completes no block must not stop the later steps from storing."""
    scheduler, worker, client = _scheduler_and_worker(
        trt_mp_module, monkeypatch, lmcache_hit
    )
    tokens = list(range(prompt_len))
    request = SimpleNamespace(request_id=7, get_tokens=lambda beam: tokens)
    assert scheduler.get_num_new_matched_tokens(request, trt_prefix) == (
        lmcache_hit,
        False,
    )

    # TensorRT-LLM's context position starts after its prefix and the LMCache
    # match. On the first step its scheduler output reports the position
    # without the match.
    num_blocks = -(-prompt_len // 4)
    stored = []
    position, reported_blocks, first = trt_prefix + lmcache_hit, 0, True
    while position < prompt_len:
        num_scheduled = min(prompt_len - position, first_step if first else step_len)
        computed_end = position + num_scheduled
        if all_blocks_on_first_step or computed_end == prompt_len:
            blocks_after_step = num_blocks
        else:
            blocks_after_step = computed_end // 4
        step = SimpleNamespace(
            request_id=7,
            new_tokens=tokens if first else [],
            new_block_ids=list(range(reported_blocks, blocks_after_step)),
            computed_position=position - lmcache_hit if first else position,
            num_scheduled_tokens=num_scheduled,
        )
        reported_blocks = max(reported_blocks, blocks_after_step)
        for start, end, block_ids in _run_step(scheduler, worker, client, step, first):
            stored.append((computed_end, start, end, block_ids))
        position, first = computed_end, False

    assert stored == [
        (computed_end, start, end, [list(range(start // 4, end // 4))])
        for computed_end, start, end in expected
    ]


@pytest.mark.parametrize(
    "call_reset", [True, False], ids=["request-reset", "replay-only"]
)
def test_replayed_request_does_not_store_from_released_blocks(
    trt_mp_module: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
    call_reset: bool,
) -> None:
    """KVCacheManagerV2 can release a request's blocks mid-prefill and run it
    again in a new allocation, which TensorRT-LLM reports in ``new_requests``.
    Newer TensorRT-LLM also calls ``request_reset``; 1.3.0 does not. The
    replay here needs no new save: TensorRT-LLM's own prefix covers every full
    block. Later steps must not store from the released blocks."""
    scheduler, worker, client = _scheduler_and_worker(trt_mp_module, monkeypatch)
    tokens = list(range(130))
    request = SimpleNamespace(request_id=7, get_tokens=lambda beam: tokens)

    # First allocation, blocks 0..7: the first step computes [0, 32).
    assert scheduler.get_num_new_matched_tokens(request, 0) == (0, False)
    first_step = SimpleNamespace(
        request_id=7,
        new_tokens=tokens,
        new_block_ids=list(range(8)),
        computed_position=0,
        num_scheduled_tokens=32,
    )
    assert _run_step(scheduler, worker, client, first_step, True) == [
        (0, 32, [list(range(8))])
    ]

    # The blocks are released. The replay finds [0, 128) in TensorRT-LLM's
    # prefix cache, in blocks 100..132, and computes the last 2 tokens.
    if call_reset:
        scheduler.request_reset(request)
    assert scheduler.get_num_new_matched_tokens(request, 128) == (0, False)
    replay = SimpleNamespace(
        request_id=7,
        new_tokens=tokens,
        new_block_ids=list(range(100, 133)),
        computed_position=128,
        num_scheduled_tokens=2,
    )
    stored = _run_step(scheduler, worker, client, replay, True)

    # Decode steps add a block every 4 tokens.
    for i in range(16):
        step = SimpleNamespace(
            request_id=7,
            new_tokens=[],
            new_block_ids=[133 + i // 4] if i % 4 == 3 else [],
            computed_position=130 + i,
            num_scheduled_tokens=1,
        )
        stored += _run_step(scheduler, worker, client, step, False)

    assert stored == []
