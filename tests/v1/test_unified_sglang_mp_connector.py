# SPDX-License-Identifier: Apache-2.0
"""Contract and CPU distributed tests for the unified SGLang MP connector."""

# Standard
from collections.abc import Callable, Iterator
from contextlib import ExitStack, contextmanager
from datetime import timedelta
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock, patch
import threading
import time
import unittest

# Third Party
import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

# First Party
from lmcache.integration.sglang.lmcache_mp_metadata import (
    LMCacheLoadOperation,
    LMCacheLookupOperation,
    LMCacheStoreOperation,
    SGLangKVComponentGroup,
)
from lmcache.integration.sglang.unified_lmcache_mp_connector import (
    UnifiedLMCacheMPConnector,
)
from lmcache.v1.client.async_engine_driven import AsyncEngineDrivenTransferContext
from lmcache.v1.client.heartbeat import HeartbeatThread
from lmcache.v1.client.worker_transfer import (
    EngineDrivenTransferContext,
    LMCacheDrivenTransferContext,
    TransferContext,
)
from lmcache.v1.common.custom_types import EngineType
from lmcache.v1.common.kv_format import detect_format
from lmcache.v1.common.token_codec import unpack_token_ids
from lmcache.v1.distributed.api import (
    DEFAULT_SHARD_REPLICATION_DESC,
    ipc_key_to_object_keys,
)
from lmcache.v1.transport.errors import MPRequestError
from lmcache.v1.transport.request_client import RequestClient
import lmcache.lmcache_native as lmcache_native


@contextmanager
def _store_connector(
    rank: int = 0,
    parallel_axis: str = "single",
    *,
    revision: str | None = None,
    client: Mock | None = None,
    transfer: Mock | None = None,
) -> Iterator[tuple[UnifiedLMCacheMPConnector, Mock, Mock]]:
    """Construct a connector with mocked transfer and heartbeat dependencies."""
    adapter = Mock()
    adapter.resolve_registered_groups.return_value = [
        SGLangKVComponentGroup(
            "full", (torch.empty(32, 2, 3),), tokens_per_block=4, slots_per_block=4
        )
    ]
    adapter.is_mla_enabled.return_value = False
    adapter_name = "lmcache.integration.sglang.unified_kv_adapter"
    adapter_module = ModuleType(adapter_name)
    vars(adapter_module)["SGLangUnifiedKVAdapter"] = Mock(return_value=adapter)
    config = SimpleNamespace(mp_host="127.0.0.1", mp_port=5555)
    config.get_extra_config_value = lambda _key, default: default
    if client is None:
        client = Mock()
    client.get_chunk_size.return_value.result.return_value = 8
    if transfer is None:
        transfer = Mock()
        transfer.submit_store.return_value.query.return_value = True
        transfer.submit_store.return_value.result.return_value = True
    heartbeat = Mock(stop_requested=False)
    with (
        patch.dict("sys.modules", {adapter_name: adapter_module}),
        patch(
            "lmcache.v1.client.client_config.load_mp_client_config",
            return_value=config,
        ),
        patch(
            "lmcache.v1.client.transport.factory.RequestClientFactory.create",
            return_value=client,
        ),
        patch(
            "lmcache.v1.client.worker_transfer.create_transfer_context",
            return_value=transfer,
        ),
        patch(
            "lmcache.integration.sglang.unified_lmcache_mp_connector.HeartbeatThread",
            return_value=heartbeat,
        ),
    ):
        connector = UnifiedLMCacheMPConnector(
            config_file=None,
            model_config=SimpleNamespace(model_path="test-model", revision=revision),
            tp_size=2 if parallel_axis == "tp" else 1,
            tp_rank=rank if parallel_axis == "tp" else 0,
            tp_group=dist.group.WORLD if parallel_axis == "tp" else None,
            pp_size=2 if parallel_axis == "pp" else 1,
            pp_rank=rank if parallel_axis == "pp" else 0,
            pp_group=dist.group.WORLD if parallel_axis == "pp" else None,
            page_size=4,
            token_to_kv_pool_allocator=Mock(),
            req_to_token_pool=Mock(),
            tree_components=(),
            mamba_component=None,
            sliding_window_size=None,
        )
        try:
            yield connector, transfer, heartbeat
        finally:
            connector.close()


@contextmanager
def _real_heartbeat_connector(
    *,
    client: Mock,
    create_transfer_context: Callable[..., Mock],
    heartbeat_interval: float = 30.0,
) -> Iterator[tuple[UnifiedLMCacheMPConnector, HeartbeatThread]]:
    """Construct a connector with mocked transport and a real HeartbeatThread.

    Args:
        client: Mocked MP request client shared by the connector and heartbeat.
        create_transfer_context: Factory returning mocked transfer contexts for
            initial registration and subsequent recovery attempts.
        heartbeat_interval: Heartbeat interval and probe timeout in seconds.

    Yields:
        Tuple of the initialized connector and its live ``HeartbeatThread``.
    """
    adapter = Mock()
    adapter.resolve_registered_groups.return_value = [
        SGLangKVComponentGroup(
            "full", (torch.empty(32, 2, 3),), tokens_per_block=4, slots_per_block=4
        )
    ]
    adapter.is_mla_enabled.return_value = False
    adapter_name = "lmcache.integration.sglang.unified_kv_adapter"
    adapter_module = ModuleType(adapter_name)
    vars(adapter_module)["SGLangUnifiedKVAdapter"] = Mock(return_value=adapter)
    config = SimpleNamespace(mp_host="127.0.0.1", mp_port=5555)
    config.get_extra_config_value = lambda key, default: (
        heartbeat_interval if key == "lmcache.mp.heartbeat_interval" else default
    )
    client.get_chunk_size.return_value.result.return_value = 8
    heartbeats: list[HeartbeatThread] = []

    def capture_heartbeat(
        req_client: RequestClient,
        health_event: threading.Event,
        interval: float = 10.0,
        instance_id: int | None = None,
        *,
        name: str = "lmcache-heartbeat",
    ) -> HeartbeatThread:
        heartbeat = HeartbeatThread(
            req_client=req_client,
            health_event=health_event,
            interval=interval,
            instance_id=instance_id,
            name=name,
        )
        heartbeats.append(heartbeat)
        return heartbeat

    with (
        patch.dict("sys.modules", {adapter_name: adapter_module}),
        patch(
            "lmcache.v1.client.client_config.load_mp_client_config",
            return_value=config,
        ),
        patch(
            "lmcache.v1.client.transport.factory.RequestClientFactory.create",
            return_value=client,
        ),
        patch(
            "lmcache.v1.client.worker_transfer.create_transfer_context",
            side_effect=create_transfer_context,
        ),
        patch(
            "lmcache.integration.sglang.unified_lmcache_mp_connector.HeartbeatThread",
            side_effect=capture_heartbeat,
        ),
    ):
        connector = UnifiedLMCacheMPConnector(
            config_file=None,
            model_config=SimpleNamespace(model_path="test-model", revision=None),
            tp_size=1,
            tp_rank=0,
            tp_group=None,
            pp_size=1,
            pp_rank=0,
            pp_group=None,
            page_size=4,
            token_to_kv_pool_allocator=Mock(),
            req_to_token_pool=Mock(),
            tree_components=(),
            mamba_component=None,
            sliding_window_size=None,
        )
        try:
            assert len(heartbeats) == 1
            yield connector, heartbeats[0]
        finally:
            connector.close()


def _wait_for_heartbeat_runs(
    heartbeat: HeartbeatThread, target_runs: int, timeout: float = 5.0
) -> None:
    """Wait until ``heartbeat`` finishes at least ``target_runs`` cycles.

    Args:
        heartbeat: Running heartbeat thread to observe.
        target_runs: Minimum completed execution count.
        timeout: Maximum seconds to wait before failing the test.

    Raises:
        AssertionError: If ``target_runs`` is not reached before ``timeout``.
    """
    deadline = time.monotonic() + timeout
    while heartbeat.total_runs < target_runs and time.monotonic() < deadline:
        time.sleep(0.002)
    assert heartbeat.total_runs >= target_runs, (
        f"HeartbeatThread completed {heartbeat.total_runs} runs; "
        f"expected at least {target_runs}"
    )


def _make_transfer_context_mock(
    context_cls: type[TransferContext] = LMCacheDrivenTransferContext,
) -> Mock:
    """Build a mocked transfer context with immediately ready store/unregister RPCs.

    Args:
        context_cls: Transfer context class to mirror via ``Mock(spec=...)``.

    Returns:
        Mock instance matching ``isinstance(..., context_cls)``.
    """
    ctx = Mock(spec=context_cls)
    ctx.submit_store.return_value = _ResultFuture(True, True)
    ctx.unregister.return_value = _ResultFuture(True, None)
    return ctx


def _submit_store(
    connector: UnifiedLMCacheMPConnector, end: int, request_id: str = "request"
) -> LMCacheStoreOperation:
    """Submit the request's currently planned suffix and require acceptance."""
    start = connector.get_store_start(request_id, end)
    operation = connector.submit_store(
        request_id,
        list(range(end)),
        torch.arange(4 + start, 4 + end),
        device_indices_start=start,
        cache_salt="",
    )
    assert operation is not None
    return operation


def test_constructor_starts_heartbeat_before_first_cache_operation() -> None:
    """An idle registered connector stays live without waiting for cache I/O."""
    with _store_connector() as (connector, transfer, heartbeat):
        transfer.register.assert_called_once()
        heartbeat.start.assert_called_once_with()
        transfer.submit_store.assert_not_called()

        operation = _submit_store(connector, 8)
        assert connector.complete_store(operation)
        heartbeat.start.assert_called_once_with()

    heartbeat.stop_and_wait.assert_called_once_with()


def _run_staggered_recovery(rank: int, rendezvous: str, parallel_axis: str) -> None:
    """Check suffix planning while two real scheduler ranks recover separately."""
    dist.init_process_group(
        "gloo",
        init_method=rendezvous,
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=20),
    )
    try:
        with _store_connector(rank, parallel_axis) as (connector, _, heartbeat):
            first = _submit_store(connector, 8)
            assert connector.complete_store(first)
            recover = heartbeat.register_recover_callback.call_args.args[0]

            if rank == 0:
                assert recover()
            dist.barrier()
            assert connector.get_store_start("request", 8) == 8

            # Every scheduler polls, even with no transfers awaiting completion.
            assert connector.ready_prefix_count([]) == 0
            assert connector.get_store_start("request", 8) == 0
            retry = _submit_store(connector, 8)
            assert (retry.start, retry.end) == (0, 8)
            assert connector.complete_store(retry)

            if rank == 1:
                assert recover()
            dist.barrier()
            # A late recovery cannot turn only one rank's no-op into a store.
            assert (
                connector.submit_store(
                    "request",
                    list(range(8)),
                    torch.arange(4, 12),
                    device_indices_start=0,
                    cache_salt="",
                )
                is None
            )
            assert connector.ready_prefix_count([retry]) == 1
            assert connector.get_store_start("request", 8) == 0
            refreshed = _submit_store(connector, 16)
            assert (refreshed.start, refreshed.end) == (0, 16)
            assert connector.complete_store(refreshed)

            # Ordinary polling must preserve progress once notifications stop.
            assert connector.ready_prefix_count([]) == 0
            suffix = _submit_store(connector, 24)
            assert (suffix.start, suffix.end) == (16, 24)
            assert connector.complete_store(suffix)

        # Keep both ranks alive until every collective and connector close has
        # completed before either tears down Gloo.
        dist.barrier()
    finally:
        dist.destroy_process_group()


class _Future:
    def __init__(self, ready: bool):
        self.ready = ready

    def query(self):
        return self.ready

    def retain_reference(self, value):
        self.value = value


class _ResultFuture(_Future):
    def __init__(self, ready: bool, value):
        super().__init__(ready)
        self.value = value

    def result(self, timeout=None):
        del timeout
        if not self.ready:
            raise TimeoutError("future is not ready")
        return self.value

    def wait_on_stream(self, stream, timeout=None):
        del timeout
        self.waited_stream = stream
        return self.result()


class _TransferContext:
    def __init__(self):
        self.store_args = None
        self.retrieve_args = None
        self.event = object()
        self.event_calls = 0

    def create_recorded_event(self) -> object:
        self.event_calls += 1
        return self.event

    def submit_store(self, *args):
        self.store_args = args
        return _Future(True)

    def submit_retrieve(self, *args, **kwargs):
        self.retrieve_args = (args, kwargs)
        return _Future(True)


def _new_connector() -> UnifiedLMCacheMPConnector:
    """Create a healthy connector shell for server-free unit tests."""
    connector = object.__new__(UnifiedLMCacheMPConnector)
    connector._health_event = threading.Event()
    connector._health_event.set()
    connector._heartbeat = Mock(stop_requested=False)
    connector._heartbeat_lock = threading.Lock()
    connector._needs_store_progress_reset = False
    connector._transfer_ctx_lock = threading.Lock()
    connector._closed = False
    connector._model_revision = None
    connector.tp_size = 1
    connector.pp_size = 1
    connector.tp_group = None
    connector.pp_group = None
    return connector


class TestUnifiedLMCacheMPConnector(unittest.TestCase):
    def setUp(self):
        self.connector = _new_connector()
        self.connector.page_size = 4

    def test_init_resolves_client_chunk_minimum_and_converts_to_blocks(self) -> None:
        source_tensor = Mock(
            device=torch.device("cuda"),
            dtype=torch.float16,
            shape=(32, 2, 3),
        )
        source_tensor.dim.return_value = 3
        source_tensor.is_contiguous.return_value = True
        wire_tensor = Mock(
            device=torch.device("cuda"),
            dtype=torch.float16,
            shape=(8, 4, 2, 3),
        )
        source_tensor.view.return_value = wire_tensor
        adapter = Mock()
        adapter.resolve_registered_groups.return_value = [
            SGLangKVComponentGroup(
                "full",
                (source_tensor,),
                tokens_per_block=4,
                slots_per_block=4,
                tensor_rows_per_block=(4,),
            )
        ]
        adapter.is_mla_enabled.return_value = False
        config = SimpleNamespace(mp_host="127.0.0.1", mp_port=5555)
        config.get_extra_config_value = lambda key, default: (
            10 if key == "lmcache.mp.chunk_size" else default
        )
        request_client = Mock()
        request_client.get_chunk_size.return_value.result.return_value = 8
        adapter_module_name = "lmcache.integration.sglang.unified_kv_adapter"
        adapter_module = ModuleType(adapter_module_name)
        vars(adapter_module)["SGLangUnifiedKVAdapter"] = Mock(return_value=adapter)

        with (
            patch.dict(
                "sys.modules",
                {adapter_module_name: adapter_module},
            ),
            patch(
                "lmcache.v1.client.client_config.load_mp_client_config",
                return_value=config,
            ),
            patch(
                "lmcache.v1.client.transport.factory.RequestClientFactory.create",
                return_value=request_client,
            ),
            patch.object(UnifiedLMCacheMPConnector, "register_kv_cache"),
        ):
            connector = UnifiedLMCacheMPConnector(
                config_file=None,
                model_config=SimpleNamespace(model_path="test-model", revision=None),
                tp_size=1,
                tp_rank=0,
                tp_group=None,
                page_size=4,
                token_to_kv_pool_allocator=object(),
                req_to_token_pool=object(),
                tree_components=(object(),),
                mamba_component=None,
                sliding_window_size=None,
            )

        self.assertEqual(connector.chunk_size, 12)
        self.assertEqual(connector.blocks_in_chunk, 3)

    def test_slots_to_blocks_accepts_noncontiguous_pages(self):
        slots = torch.tensor([4, 5, 6, 7, 12, 13, 14, 15])
        self.assertEqual(self.connector._slots_to_blocks(slots), [1, 3])

    def test_pp_parallel_geometry_uses_global_worker_ids(self):
        actual = []
        for pp_rank in range(2):
            for tp_rank in range(2):
                geometry = self.connector._resolve_parallel_geometry(
                    2, tp_rank, 2, pp_rank
                )
                actual.append((geometry[4], geometry[5]))

        self.assertEqual(actual, [(4, 0), (4, 1), (4, 2), (4, 3)])

    def test_parallel_geometry_rejects_invalid_pp_rank(self):
        with self.assertRaisesRegex(ValueError, "Invalid LMCache PP topology"):
            self.connector._resolve_parallel_geometry(2, 0, 2, 2)

    def test_parallel_all_reduce_covers_tp_then_pp(self):
        self.connector.tp_size = 2
        self.connector.pp_size = 2
        self.connector.tp_group = object()
        self.connector.pp_group = object()
        value = torch.tensor([1], dtype=torch.int32)

        with patch.object(torch.distributed, "all_reduce") as all_reduce:
            self.connector._parallel_all_reduce(value, torch.distributed.ReduceOp.MIN)

        self.assertEqual(all_reduce.call_count, 2)
        self.assertIs(
            all_reduce.call_args_list[0].kwargs["group"], self.connector.tp_group
        )
        self.assertIs(
            all_reduce.call_args_list[1].kwargs["group"], self.connector.pp_group
        )

    def test_heartbeat_uses_shared_component_with_recovery_callback(self) -> None:
        connector = _new_connector()
        connector._heartbeat = None
        connector._req_client = Mock()
        connector._heartbeat_interval = 2.5
        connector.instance_id = 17

        with patch(
            "lmcache.integration.sglang.unified_lmcache_mp_connector.HeartbeatThread"
        ) as heartbeat_cls:
            heartbeat = heartbeat_cls.return_value
            connector._ensure_heartbeat_started()

        heartbeat_cls.assert_called_once_with(
            req_client=connector._req_client,
            health_event=connector._health_event,
            interval=2.5,
            instance_id=17,
            name="sglang-lmcache-heartbeat",
        )
        heartbeat.register_probe_callback.assert_called_once_with(
            connector._probe_registration
        )
        heartbeat.register_recover_callback.assert_called_once_with(
            connector._reregister_kv_cache_after_recovery
        )
        heartbeat.register_healthy_callback.assert_called_once_with(
            connector._mark_healthy
        )
        heartbeat.start.assert_called_once_with()
        self.assertIs(connector._heartbeat, heartbeat)

    def test_recovery_reregisters_context(self) -> None:
        connector = _new_connector()
        connector._registered = True

        with patch.object(
            connector, "_register_transfer_context", return_value=True
        ) as register:
            self.assertTrue(connector._reregister_kv_cache_after_recovery())

        register.assert_called_once_with()

    def test_unhealthy_lookup_reuses_submission_consensus(self) -> None:
        connector = _new_connector()
        connector._health_event.clear()
        connector.chunk_size = 4
        connector._lookups = {}
        connector._active_sessions = set()
        connector._lookup_leader = True
        connector._req_client = Mock()
        with patch.object(
            connector, "_sync_success", side_effect=lambda success: success
        ) as sync_success:
            operation = connector.submit_lookup(
                "request",
                [1, 2, 3, 4],
                local_hit_tokens=0,
                cache_salt="",
            )

        self.assertEqual(operation.total_hit_tokens, 0)
        connector._req_client.lookup.assert_not_called()
        sync_success.assert_called_once_with(False)
        self.assertNotIn("request", connector._active_sessions)

    def test_unhealthy_poll_reuses_lookup_status_consensus(self) -> None:
        connector = _new_connector()
        connector._health_event.clear()
        connector._lookup_leader = True
        connector.chunk_size = 4
        connector._store_submitted_tokens = {}
        operation = LMCacheLookupOperation(
            request_id="request",
            token_ids=[1, 2, 3, 4],
            local_hit_tokens=0,
            cache_salt="",
            submission_future=Mock(),
        )

        with patch.object(
            connector, "_sync_leader_int", side_effect=lambda value: value
        ) as sync_leader_int:
            self.assertEqual(connector.poll_lookup(operation), 0)

        sync_leader_int.assert_called_once_with(0)
        operation.submission_future.query.assert_not_called()

    def test_unhealthy_store_reuses_store_admission_consensus(self) -> None:
        connector = _new_connector()
        connector._health_event.clear()
        connector.page_size = 4
        connector.chunk_size = 4
        connector._kv_groups = (
            SGLangKVComponentGroup("full", (), tokens_per_block=4, slots_per_block=4),
        )
        connector._kernel_group_to_engine_group = (0,)
        connector._store_submitted_tokens = {}
        connector._active_sessions = set()
        connector._is_kv_writer = True
        with patch.object(
            connector, "_sync_success", side_effect=lambda success: success
        ) as sync_success:
            operation = connector.submit_store(
                "request",
                [1, 2, 3, 4],
                torch.arange(4, 8),
                device_indices_start=0,
                cache_salt="",
            )

        self.assertIsNone(operation)
        sync_success.assert_called_once_with(False)

    def test_unhealthy_load_returns_failed_placeholder(self) -> None:
        connector = _new_connector()
        connector._health_event.clear()
        connector.chunk_size = 4
        connector._kv_groups = (
            SGLangKVComponentGroup("full", (), tokens_per_block=4, slots_per_block=4),
        )
        lookup = LMCacheLookupOperation(
            request_id="request",
            token_ids=[1, 2, 3, 4],
            local_hit_tokens=0,
            cache_salt="",
            total_hit_tokens=4,
            locks_held=True,
        )
        connector._lookups = {lookup.request_id: lookup}
        with patch.object(connector, "_sync_success") as sync_success:
            operation = connector.submit_load(
                lookup,
                torch.arange(4),
                local_hit_tokens=0,
            )

        self.assertTrue(operation.query())
        self.assertFalse(operation.future.result())
        self.assertFalse(lookup.locks_held)
        self.assertNotIn(lookup.request_id, connector._lookups)
        sync_success.assert_not_called()

    def test_close_stops_shared_heartbeat_before_unregistering(self) -> None:
        connector = _new_connector()
        connector._registered = True
        connector._active_sessions = set()
        connector._control_futures = []
        connector._mq_timeout = 5.0
        connector._req_client = Mock()
        transfer_ctx = Mock()
        heartbeat = Mock(stop_requested=False)
        connector._heartbeat = heartbeat
        calls: list[str] = []

        def stop_heartbeat() -> None:
            calls.append("heartbeat")

        def unregister() -> _ResultFuture:
            calls.append("unregister")
            return _ResultFuture(True, None)

        heartbeat.stop_and_wait.side_effect = stop_heartbeat
        transfer_ctx.unregister.side_effect = unregister
        connector._transfer_ctx = transfer_ctx

        connector.close()

        heartbeat.stop_and_wait.assert_called_once_with()
        transfer_ctx.unregister.assert_called_once_with()
        transfer_ctx.close.assert_called_once_with()
        connector._req_client.close.assert_called_once_with()
        self.assertEqual(calls, ["heartbeat", "unregister"])
        self.assertFalse(connector.is_healthy)

    def test_readiness_polling_failure_still_reaches_collective(self) -> None:
        connector = _new_connector()
        connector._store_submitted_tokens = {"request": 8}
        future = Mock()
        future.query.side_effect = RuntimeError("injected query failure")
        future.result.side_effect = RuntimeError("injected result failure")
        operation = LMCacheStoreOperation("request", 0, 8, future)

        with (
            patch.object(connector, "_parallel_all_reduce") as parallel_all_reduce,
            patch.object(
                connector, "_sync_success", return_value=False
            ) as sync_success,
        ):
            self.assertEqual(connector.ready_prefix_count([operation]), 1)

            future.query.assert_called_once_with()
            parallel_all_reduce.assert_called_once()

            self.assertFalse(connector.complete_store(operation))
            future.result.assert_called_once_with(timeout=0)
            sync_success.assert_called_once_with(False)
            self.assertEqual(connector._store_submitted_tokens["request"], 0)

    def test_register_kv_cache_uses_context_owned_identity_and_client(self):
        connector = _new_connector()
        connector._registered = False
        connector._transfer_ctx = None
        connector._kv_caches = {"kv_0": torch.empty(1)}
        connector._engine_group_info_specs = []
        connector.device = torch.device("cpu")
        connector.instance_id = 17
        connector._req_client = Mock()
        connector.model_name = "test-model"
        connector.kv_world_size = 2
        connector.kv_worker_id = 0
        connector.blocks_in_chunk = 4
        connector.chunk_size = 256
        connector._mq_timeout = 5.0
        connector._mp_transfer_mode = "engine_driven"
        transfer_ctx = Mock()

        with patch(
            "lmcache.v1.client.worker_transfer.create_transfer_context",
            return_value=transfer_ctx,
        ) as create_context:
            connector.register_kv_cache()

        create_context.assert_called_once_with(
            connector._kv_caches,
            instance_id=17,
            req_client=connector._req_client,
            mode="engine_driven",
        )
        transfer_ctx.register.assert_called_once_with(
            connector._kv_caches,
            "test-model",
            2,
            4,
            5.0,
            engine_group_infos=[],
            engine_type=EngineType.SGLANG,
            lmcache_chunk_tokens=256,
        )
        self.assertIs(connector._transfer_ctx, transfer_ctx)
        self.assertTrue(connector._registered)

    def test_register_kv_cache_rolls_back_failed_context(self) -> None:
        """A rejected registration releases all partially created resources."""
        connector = _new_connector()
        connector._registered = False
        connector._transfer_ctx = None
        connector._kv_caches = {"kv_0": torch.empty(1)}
        connector._engine_group_info_specs = []
        connector.device = torch.device("cpu")
        connector.instance_id = 17
        connector._req_client = Mock()
        connector.model_name = "test-model"
        connector.kv_world_size = 2
        connector.kv_worker_id = 0
        connector.blocks_in_chunk = 4
        connector.chunk_size = 256
        connector._mq_timeout = 5.0
        connector._mp_transfer_mode = "engine_driven"
        transfer_ctx = Mock()
        transfer_ctx.register.side_effect = RuntimeError("registration rejected")
        transfer_ctx.unregister.return_value = _ResultFuture(True, None)

        with (
            patch(
                "lmcache.v1.client.worker_transfer.create_transfer_context",
                return_value=transfer_ctx,
            ),
            patch.object(connector, "_ensure_heartbeat_started") as start_heartbeat,
        ):
            with self.assertRaisesRegex(RuntimeError, "registration rejected"):
                connector.register_kv_cache()

        start_heartbeat.assert_not_called()
        transfer_ctx.unregister.assert_called_once_with()
        transfer_ctx.close.assert_called_once_with()
        self.assertIsNone(connector._transfer_ctx)
        self.assertFalse(connector._registered)

    def test_register_kv_cache_rejects_duplicate_registration(self) -> None:
        """Registering the same connector twice fails before creating a context."""
        connector = _new_connector()
        connector._registered = True

        with (
            patch(
                "lmcache.v1.client.worker_transfer.create_transfer_context"
            ) as create_context,
            self.assertRaisesRegex(RuntimeError, "already registered"),
        ):
            connector.register_kv_cache()

        create_context.assert_not_called()

    def test_build_cache_salt_namespaces_extra_keys(self) -> None:
        """Extra keys produce deterministic namespaces without changing plain salt."""
        self.assertEqual(
            UnifiedLMCacheMPConnector.build_cache_salt("tenant", None), "tenant"
        )
        self.assertEqual(UnifiedLMCacheMPConnector.build_cache_salt(None, None), "")
        combined = UnifiedLMCacheMPConnector.build_cache_salt("tenant", "image-a")

        self.assertEqual(
            combined,
            UnifiedLMCacheMPConnector.build_cache_salt("tenant", "image-a"),
        )
        self.assertNotEqual(
            combined,
            UnifiedLMCacheMPConnector.build_cache_salt("tenant", "image-b"),
        )
        self.assertNotEqual(
            combined,
            UnifiedLMCacheMPConnector.build_cache_salt("other", "image-a"),
        )

    def test_aligned_empty_lookup_does_not_send_end_session(self):
        self.connector.chunk_size = 8
        self.connector._lookups = {}
        self.connector._active_sessions = set()
        self.connector._lookup_leader = True
        self.connector._req_client = Mock()
        self.connector._track_control_future = Mock()

        operation = self.connector.submit_lookup(
            "short-request",
            [1, 2, 3],
            local_hit_tokens=0,
            cache_salt="",
        )
        self.connector.end_session("short-request")

        self.assertEqual(operation.total_hit_tokens, 0)
        self.connector._req_client.lookup.assert_not_called()
        self.connector._req_client.end_session.assert_not_called()
        self.connector._track_control_future.assert_not_called()

    def test_submitted_lookup_tracks_server_session(self):
        self.connector.chunk_size = 4
        self.connector.kv_world_size = 1
        self.connector._lookups = {}
        self.connector._active_sessions = set()
        self.connector._lookup_leader = True
        self.connector._req_client = Mock()
        self.connector._req_client.lookup.return_value = _Future(False)
        self.connector._create_key = Mock(return_value=object())
        self.connector._sync_success = lambda success: success

        self.connector.submit_lookup(
            "lookup-request",
            [1, 2, 3, 4],
            local_hit_tokens=0,
            cache_salt="",
        )

        self.assertIn("lookup-request", self.connector._active_sessions)

    def test_lookup_carries_sglang_prefix_hit_hint(self):
        self.connector.chunk_size = 4
        self.connector.kv_world_size = 1
        self.connector._lookups = {}
        self.connector._active_sessions = set()
        self.connector._lookup_leader = True
        self.connector._req_client = Mock()
        self.connector._req_client.lookup.return_value = _Future(False)
        self.connector._create_key = Mock(return_value=object())
        self.connector._sync_success = lambda success: success

        self.connector.submit_lookup(
            "lookup-request",
            [1, 2, 3, 4, 5, 6, 7, 8],
            local_hit_tokens=4,
            cache_salt="",
        )

        self.assertEqual(
            self.connector._create_key.call_args.kwargs["request_configs"],
            {"lmcache.hint.engine_computed_tokens": 4},
        )

    def test_submitted_lookup_keeps_cache_salt(self) -> None:
        self.connector.chunk_size = 4
        self.connector.kv_world_size = 1
        self.connector._lookups = {}
        self.connector._active_sessions = set()
        self.connector._lookup_leader = True
        self.connector._req_client = Mock()
        self.connector._req_client.lookup.return_value = _Future(False)
        self.connector._create_key = Mock(return_value=object())
        self.connector._sync_success = lambda success: success

        operation = self.connector.submit_lookup(
            "lookup-request",
            [1, 2, 3, 4],
            local_hit_tokens=0,
            cache_salt="tenant-a",
        )

        self.assertEqual(operation.cache_salt, "tenant-a")

    def test_create_key_carries_cache_salt(self) -> None:
        self.assertEqual(self._ipc_key_for_salt("tenant-a").cache_salt, "tenant-a")
        self.assertEqual(self._ipc_key_for_salt("tenant-b").cache_salt, "tenant-b")
        self.assertEqual(self._ipc_key_for_salt("").cache_salt, "")

    def test_cache_salt_produces_distinct_object_keys(self) -> None:
        chunk_hashes = [b"\xab" * 32]

        objects_a = ipc_key_to_object_keys(
            self._ipc_key_for_salt("tenant-a"),
            chunk_hashes,
            [0],
            DEFAULT_SHARD_REPLICATION_DESC,
        )
        objects_b = ipc_key_to_object_keys(
            self._ipc_key_for_salt("tenant-b"),
            chunk_hashes,
            [0],
            DEFAULT_SHARD_REPLICATION_DESC,
        )
        objects_a2 = ipc_key_to_object_keys(
            self._ipc_key_for_salt("tenant-a"),
            chunk_hashes,
            [0],
            DEFAULT_SHARD_REPLICATION_DESC,
        )

        self.assertNotEqual(objects_a, objects_b)
        self.assertEqual(objects_a, objects_a2)

    def test_poll_lookup_uses_short_lived_status_queries(self):
        self.connector.chunk_size = 4
        self.connector._lookup_leader = True
        self.connector._req_client = Mock()
        self.connector._sync_leader_int = lambda value: value
        self.connector._store_submitted_tokens = {}
        pending_query = _ResultFuture(False, None)
        completed_query = _ResultFuture(True, 12)
        self.connector._req_client.query_prefetch_status.side_effect = [
            pending_query,
            completed_query,
        ]
        operation = LMCacheLookupOperation(
            request_id="lookup-request",
            token_ids=list(range(16)),
            local_hit_tokens=0,
            cache_salt="",
            submission_future=_ResultFuture(True, None),
        )

        # Submit one non-blocking status query. An outstanding query must
        # not be duplicated by subsequent scheduler polls.
        self.assertIsNone(self.connector.poll_lookup(operation))
        self.assertIsNone(self.connector.poll_lookup(operation))
        self.assertEqual(self.connector._req_client.query_prefetch_status.call_count, 1)

        # A None response means prefetch is still running. The following
        # scheduler pass issues a fresh query, which returns the final hit.
        pending_query.ready = True
        self.assertIsNone(self.connector.poll_lookup(operation))
        self.assertIsNone(self.connector.poll_lookup(operation))
        self.assertEqual(self.connector.poll_lookup(operation), 12)

        self.assertEqual(self.connector._req_client.query_prefetch_status.call_count, 2)
        self.connector._req_client.query_prefetch_status.assert_called_with(
            "lookup-request"
        )
        self.assertTrue(operation.locks_held)
        self.assertEqual(self.connector._store_submitted_tokens["lookup-request"], 12)

    def test_slots_to_blocks_rejects_partial_page(self):
        with self.assertRaisesRegex(ValueError, "complete SGLang pages"):
            self.connector._slots_to_blocks(torch.tensor([4, 5, 6]))

    def test_slots_to_blocks_rejects_unaligned_page(self):
        with self.assertRaisesRegex(ValueError, "page-aligned"):
            self.connector._slots_to_blocks(torch.tensor([5, 6, 7, 8]))

    def test_slots_to_blocks_accepts_explicit_dummy_page_for_load(self):
        slots = torch.tensor([0, 0, 0, 0, 8, 9, 10, 11])
        self.assertEqual(
            self.connector._slots_to_blocks(slots, allow_dummy_page=True), [0, 2]
        )

    def test_component_block_ids_expand_to_kernel_groups(self):
        self.connector._kv_groups = (
            SGLangKVComponentGroup("full", (), tokens_per_block=4, slots_per_block=4),
            SGLangKVComponentGroup("swa", (), tokens_per_block=4, slots_per_block=4),
        )
        self.connector._kernel_group_to_engine_group = (0, 1, 1)
        block_ids = self.connector._block_ids_for_transfer(
            [
                torch.tensor([4, 5, 6, 7, 12, 13, 14, 15]),
                torch.tensor([8, 9, 10, 11, 16, 17, 18, 19]),
            ],
            allow_dummy_page=False,
        )
        self.assertEqual(block_ids, [[1, 3], [2, 4], [2, 4]])

    def test_wire_view_folds_opaque_page_into_single_plane(self):
        tensor = torch.arange(4 * 2 * 3).reshape(4, 2, 3)

        wire = self.connector._to_wire_block_tensor(tensor, slots_per_block=4)

        self.assertEqual(tuple(wire.shape), (1, 1, 1, 24))
        self.assertEqual(wire.data_ptr(), tensor.data_ptr())
        self.assertTrue(torch.equal(wire.reshape(-1), tensor.reshape(-1)))
        fmt, _ = detect_format([wire], EngineType.SGLANG)
        self.assertEqual(fmt, lmcache_native.EngineKVFormat.NL_X_NB_BS_NH_HS)
        self.assertFalse(lmcache_native.is_mla(fmt))

    def test_wire_view_can_preserve_attention_head_geometry(self) -> None:
        tensor = torch.arange(4 * 2 * 3).reshape(4, 2, 3)

        wire = self.connector._to_wire_block_tensor(
            tensor, slots_per_block=4, preserve_head_geometry=True
        )

        self.assertEqual(tuple(wire.shape), (1, 4, 2, 3))
        self.assertEqual(wire.data_ptr(), tensor.data_ptr())

    def test_wire_view_can_preserve_mla_block_geometry(self) -> None:
        tensor = torch.arange(4 * 1 * 6).reshape(4, 1, 6)

        wire = self.connector._to_wire_block_tensor(
            tensor, slots_per_block=4, preserve_mla_geometry=True
        )

        self.assertEqual(tuple(wire.shape), (1, 4, 6))
        self.assertEqual(wire.data_ptr(), tensor.data_ptr())

    def test_wire_view_keeps_one_mamba_state_slot_per_block(self):
        tensor = torch.arange(5 * 2 * 3).reshape(5, 2, 3)

        wire = self.connector._to_wire_block_tensor(tensor, slots_per_block=1)

        self.assertEqual(tuple(wire.shape), (5, 1, 1, 6))
        self.assertEqual(wire.data_ptr(), tensor.data_ptr())

    def test_group_info_specs_preserve_component_address_spaces(self):
        connector = _new_connector()
        connector.tp_size = 4
        connector.mla_enabled = False
        connector.page_size = 4
        connector._kv_groups = (
            SGLangKVComponentGroup(
                "full",
                (
                    torch.empty(5, 4, 1, 8),
                    torch.empty(5, 4, 1, 8),
                ),
                tokens_per_block=4,
                slots_per_block=4,
            ),
            SGLangKVComponentGroup(
                "swa",
                (
                    torch.empty(12, 1, 8),
                    torch.empty(12, 1, 16),
                ),
                sliding_window_size=8,
                tokens_per_block=4,
                slots_per_block=4,
            ),
        )

        specs, kernel_to_engine = connector._build_engine_group_info_specs()

        self.assertEqual(kernel_to_engine, (0, 1, 1))
        self.assertEqual(
            [spec["layer_indices"] for spec in specs], [(0, 1), (2,), (3,)]
        )
        self.assertEqual([spec["sw_size_tokens"] for spec in specs], [-1, 8, 8])

    def test_group_info_specs_mark_mamba_as_recurrent_one_block_window(self):
        connector = _new_connector()
        connector.tp_size = 4
        connector.mla_enabled = False
        connector._kv_groups = (
            SGLangKVComponentGroup(
                "mamba",
                (torch.empty(12, 1, 32),),
                sliding_window_size=256,
                tokens_per_block=256,
                slots_per_block=1,
                recurrent_state=True,
            ),
        )

        specs, kernel_to_engine = connector._build_engine_group_info_specs()

        self.assertEqual(kernel_to_engine, (0,))
        self.assertEqual(specs[0]["tokens_per_block"], 256)
        self.assertEqual(specs[0]["sw_size_tokens"], 256)
        self.assertTrue(specs[0]["recurrent_state"])

    def test_group_info_specs_replicate_mla_groups_per_tp_group(self):
        """MLA latent KV is identical on every TP rank, so the server keeps
        one object per TP group of it; recurrent state stays per rank."""
        connector = _new_connector()
        connector.tp_size = 4
        connector.mla_enabled = True
        connector._kv_groups = (
            SGLangKVComponentGroup(
                "full",
                (torch.empty(3, 1, 64),),
                tokens_per_block=4,
                slots_per_block=4,
            ),
            SGLangKVComponentGroup(
                "mamba",
                (torch.empty(12, 1, 32),),
                sliding_window_size=256,
                tokens_per_block=256,
                slots_per_block=1,
                recurrent_state=True,
            ),
        )

        specs, _ = connector._build_engine_group_info_specs()

        self.assertEqual([spec["tp_replicas"] for spec in specs], [4, 1])

    def test_group_info_specs_keep_dsa_sidecar_in_full_address_space(self):
        connector = _new_connector()
        connector.tp_size = 4
        connector.mla_enabled = False
        connector._kv_groups = (
            SGLangKVComponentGroup(
                "full",
                (
                    torch.empty(3, 1, 64, dtype=torch.bfloat16),
                    torch.empty(3, 1, 528, dtype=torch.uint8),
                ),
                tokens_per_block=4,
                slots_per_block=4,
                tensor_rows_per_block=(1, 1),
            ),
        )

        specs, kernel_to_engine = connector._build_engine_group_info_specs()

        self.assertEqual(kernel_to_engine, (0, 0))
        self.assertEqual([spec["layer_indices"] for spec in specs], [(0,), (1,)])
        self.assertEqual([spec["engine_group_id"] for spec in specs], [0, 0])

    def test_non_writer_rank_uses_collective_placeholder(self):
        """A rank whose every group another of its server's TP ranks writes
        sends no STORE but still returns an operation for the completion
        collectives."""
        connector = _new_connector()
        connector.page_size = 4
        connector.chunk_size = 8
        connector.blocks_in_chunk = 2
        connector.kv_worker_id = 1
        connector.instance_id = 1
        connector._kv_groups = (
            SGLangKVComponentGroup("full", (), tokens_per_block=4, slots_per_block=4),
        )
        connector._kernel_group_to_engine_group = (0,)
        connector._store_submitted_tokens = {}
        connector._active_sessions = set()
        connector._kv_caches = {}
        connector._transfer_ctx = _TransferContext()
        connector._is_kv_writer = False
        connector._sync_success = lambda success: success
        # A peer TP0 submitted the shared MLA object.
        connector._sync_leader_int = lambda value: 1

        operation = connector.submit_store(
            "request",
            list(range(8)),
            [torch.tensor([4, 5, 6, 7, 8, 9, 10, 11])],
            device_indices_start=0,
            cache_salt="",
        )

        self.assertIsNotNone(operation)
        self.assertIsNone(connector._transfer_ctx.store_args)
        self.assertTrue(operation.query())
        self.assertTrue(connector.complete_store(operation))
        self.assertIn("request", connector._active_sessions)

    def test_submit_store_passes_list_of_block_ids_per_group(self):
        connector = _new_connector()
        connector.page_size = 4
        connector.chunk_size = 8
        connector.blocks_in_chunk = 2
        connector.kv_worker_id = 0
        connector.instance_id = 1
        connector._kv_groups = (
            SGLangKVComponentGroup("full", (), tokens_per_block=4, slots_per_block=4),
            SGLangKVComponentGroup("swa", (), tokens_per_block=4, slots_per_block=4),
        )
        connector._kernel_group_to_engine_group = (0, 1)
        connector._store_submitted_tokens = {}
        connector._active_sessions = set()
        connector._kv_caches = {}
        connector._transfer_ctx = _TransferContext()
        connector._is_kv_writer = True
        connector._create_key = Mock(return_value=object())
        connector._sync_success = lambda success: success
        connector._sync_leader_int = lambda value: value

        operation = connector.submit_store(
            "request",
            list(range(8)),
            [
                torch.tensor([4, 5, 6, 7, 8, 9, 10, 11]),
                torch.tensor([12, 13, 14, 15, 20, 21, 22, 23]),
            ],
            device_indices_start=0,
            cache_salt="",
        )

        self.assertIsNotNone(operation)
        self.assertIn("request", connector._active_sessions)
        self.assertEqual(
            connector._transfer_ctx.store_args[3],
            [[1, 2], [3, 5]],
        )
        self.assertEqual(connector._create_key.call_args.kwargs["worker_id"], 0)

    def test_get_store_start_uses_remote_progress(self):
        connector = _new_connector()
        connector.chunk_size = 8
        connector._store_submitted_tokens = {"request": 12}

        self.assertEqual(connector.get_store_start("request", 24), 8)
        self.assertEqual(connector.get_store_start("missing", 24), 0)
        self.assertEqual(connector.get_store_start("request", 4), 0)

    def test_submit_store_accepts_suffix_indices_after_cached_prefix(self):
        connector = _new_connector()
        connector.page_size = 4
        connector.chunk_size = 8
        connector.blocks_in_chunk = 2
        connector.kv_worker_id = 0
        connector.instance_id = 1
        connector._kv_groups = (
            SGLangKVComponentGroup("full", (), tokens_per_block=4, slots_per_block=4),
            SGLangKVComponentGroup(
                "mamba",
                (),
                sliding_window_size=4,
                tokens_per_block=4,
                slots_per_block=1,
                recurrent_state=True,
            ),
        )
        connector._kernel_group_to_engine_group = (0, 1)
        connector._store_submitted_tokens = {"request": 8}
        connector._active_sessions = set()
        connector._kv_caches = {}
        connector._transfer_ctx = _TransferContext()
        connector._is_kv_writer = True
        connector._create_key = Mock(return_value=object())
        connector._sync_success = lambda success: success
        connector._sync_leader_int = lambda value: value

        operation = connector.submit_store(
            "request",
            list(range(16)),
            [torch.arange(8, 16), torch.tensor([0, 7])],
            device_indices_start=8,
            cache_salt="",
        )

        self.assertIsNotNone(operation)
        self.assertEqual(
            connector._transfer_ctx.store_args[3],
            [[2, 3], [0, 7]],
        )

    def test_failed_store_completion_allows_suffix_retry(self) -> None:
        """A failed tail moves submitted progress back to the operation start."""
        connector = _new_connector()
        connector._store_submitted_tokens = {"request": 16}
        operation = LMCacheStoreOperation(
            request_id="request",
            start=8,
            end=16,
            future=_ResultFuture(True, False),
        )

        with patch.object(connector, "_sync_success", side_effect=lambda value: value):
            self.assertFalse(connector.complete_store(operation))

        self.assertEqual(connector._store_submitted_tokens["request"], 8)

    def test_submit_store_accepts_all_null_historical_swa_chunk(self):
        connector = _new_connector()
        connector.page_size = 4
        connector.chunk_size = 8
        connector.blocks_in_chunk = 2
        connector.kv_worker_id = 0
        connector.instance_id = 1
        connector._kv_groups = (
            SGLangKVComponentGroup("full", (), tokens_per_block=4, slots_per_block=4),
            SGLangKVComponentGroup(
                "swa",
                (),
                sliding_window_size=8,
                tokens_per_block=4,
                slots_per_block=4,
            ),
        )
        connector._kernel_group_to_engine_group = (0, 1)
        connector._store_submitted_tokens = {}
        connector._active_sessions = set()
        connector._kv_caches = {}
        connector._transfer_ctx = _TransferContext()
        connector._is_kv_writer = True
        connector._create_key = Mock(return_value=object())
        connector._sync_success = lambda success: success
        connector._sync_leader_int = lambda value: value

        operation = connector.submit_store(
            "request",
            list(range(16)),
            [
                torch.arange(4, 20),
                torch.tensor([0] * 8 + list(range(12, 20))),
            ],
            device_indices_start=0,
            cache_salt="",
        )

        self.assertIsNotNone(operation)
        self.assertEqual(
            connector._transfer_ctx.store_args[3],
            [[1, 2, 3, 4], [0, 0, 3, 4]],
        )

    def test_submit_store_defers_partly_unmapped_retained_swa_chunk(self):
        connector = _new_connector()
        connector.page_size = 4
        connector.chunk_size = 8
        connector._kv_groups = (
            SGLangKVComponentGroup("full", (), tokens_per_block=4, slots_per_block=4),
            SGLangKVComponentGroup(
                "swa",
                (),
                sliding_window_size=8,
                tokens_per_block=4,
                slots_per_block=4,
            ),
        )
        connector._kernel_group_to_engine_group = (0, 1)
        connector._store_submitted_tokens = {}
        connector._active_sessions = set()
        connector._sync_success = lambda success: success

        operation = connector.submit_store(
            "request",
            list(range(8)),
            [
                torch.arange(4, 12),
                torch.tensor([0, 0, 0, 0, 12, 13, 14, 15]),
            ],
            device_indices_start=0,
            cache_salt="",
        )

        self.assertIsNone(operation)
        self.assertNotIn("request", connector._active_sessions)
        self.assertNotIn("request", connector._store_submitted_tokens)

    def test_submit_store_accepts_dummy_mamba_blocks(self):
        connector = _new_connector()
        connector.page_size = 1
        connector.chunk_size = 8
        connector.blocks_in_chunk = 8
        connector.kv_worker_id = 0
        connector.instance_id = 1
        connector._kv_groups = (
            SGLangKVComponentGroup("full", (), tokens_per_block=1, slots_per_block=1),
            SGLangKVComponentGroup(
                "mamba",
                (),
                sliding_window_size=4,
                tokens_per_block=4,
                slots_per_block=1,
                recurrent_state=True,
            ),
        )
        connector._kernel_group_to_engine_group = (0, 1)
        connector._store_submitted_tokens = {}
        connector._active_sessions = set()
        connector._kv_caches = {}
        connector._transfer_ctx = _TransferContext()
        connector._is_kv_writer = True
        connector._create_key = lambda *args, **kwargs: object()
        connector._sync_success = lambda success: success
        connector._sync_leader_int = lambda value: value

        operation = connector.submit_store(
            "request",
            list(range(8)),
            [torch.arange(1, 9), torch.tensor([0, 7])],
            device_indices_start=0,
            cache_salt="",
        )

        self.assertIsNotNone(operation)
        self.assertEqual(
            connector._transfer_ctx.store_args[3],
            [list(range(1, 9)), [0, 7]],
        )

    def test_submit_load_uses_compressed_mamba_block_ids(self):
        connector = _new_connector()
        connector.page_size = 1
        connector.chunk_size = 8
        connector.blocks_in_chunk = 8
        connector.kv_worker_id = 0
        connector.instance_id = 1
        connector._kv_groups = (
            SGLangKVComponentGroup("full", (), tokens_per_block=1, slots_per_block=1),
            SGLangKVComponentGroup(
                "mamba",
                (),
                sliding_window_size=4,
                tokens_per_block=4,
                slots_per_block=1,
                recurrent_state=True,
            ),
        )
        connector._kernel_group_to_engine_group = (0, 1)
        connector._kv_caches = {}
        connector._transfer_ctx = _TransferContext()
        connector._is_kv_writer = True
        connector.device = torch.device("cuda")
        connector._create_key = lambda *args, **kwargs: object()
        lookup = LMCacheLookupOperation(
            request_id="request",
            token_ids=list(range(8)),
            local_hit_tokens=3,
            cache_salt="",
            total_hit_tokens=8,
            locks_held=True,
        )

        producer_stream = object()
        with patch.object(torch, "get_device_module") as get_device_module:
            operation = connector.submit_load(
                lookup,
                [torch.arange(4, 9), torch.tensor([0, 7])],
                local_hit_tokens=3,
                producer_stream=producer_stream,
            )

        args, kwargs = connector._transfer_ctx.retrieve_args
        self.assertEqual(args[3], [[0, 0, 0, 4, 5, 6, 7, 8], [0, 7]])
        self.assertEqual(kwargs["skip_first_n_tokens"], 3)
        get_device_module.assert_called_once_with(connector.device)
        get_device_module.return_value.stream.assert_called_once_with(producer_stream)
        self.assertEqual(connector._transfer_ctx.event_calls, 1)
        self.assertIs(args[4], connector._transfer_ctx.event)
        self.assertEqual(operation.start, 0)
        self.assertEqual(operation.end, 8)

    def test_prepare_load_orders_forward_stream_without_completing_future(self):
        connector = _new_connector()
        connector._mq_timeout = 10
        connector._sync_success = lambda success: success
        lookup = LMCacheLookupOperation(
            request_id="request",
            token_ids=list(range(8)),
            local_hit_tokens=0,
            cache_salt="",
            total_hit_tokens=8,
            locks_held=True,
        )
        future = _ResultFuture(True, True)
        operation = LMCacheLoadOperation(
            request_id="request",
            token_ids=list(range(8)),
            start=0,
            end=8,
            local_hit_tokens=0,
            device_indices=torch.arange(8),
            future=future,
            lookup=lookup,
        )

        self.assertTrue(connector.prepare_load_on_stream(operation, "forward"))
        self.assertEqual(future.waited_stream, "forward")
        self.assertIsNone(operation.result)
        self.assertTrue(lookup.locks_held)

    def test_prepare_load_drains_failed_retrieve_before_releasing_slots(self):
        connector = _new_connector()
        connector._mq_timeout = 10
        connector._sync_success = lambda success: success
        lookup = LMCacheLookupOperation(
            request_id="request",
            token_ids=list(range(8)),
            local_hit_tokens=0,
            cache_salt="",
            total_hit_tokens=8,
            locks_held=True,
        )
        connector._lookups = {lookup.request_id: lookup}
        future = Mock()
        future.wait_on_stream.return_value = False
        future.result.return_value = False
        operation = LMCacheLoadOperation(
            request_id="request",
            token_ids=list(range(8)),
            start=0,
            end=8,
            local_hit_tokens=0,
            device_indices=torch.arange(8),
            future=future,
            lookup=lookup,
        )

        self.assertFalse(connector.prepare_load_on_stream(operation, "forward"))

        future.wait_on_stream.assert_called_once_with("forward", timeout=10)
        future.result.assert_called_once_with(timeout=10)
        self.assertFalse(lookup.locks_held)
        self.assertFalse(operation.result)

    def test_free_lookup_locks_sends_one_leader_prefix_range(self):
        connector = _new_connector()
        connector._lookup_leader = True
        connector.kv_world_size = 2
        connector._req_client = Mock()
        connector._req_client.free_lookup_locks.return_value = _Future(True)
        connector._track_control_future = Mock()
        connector._create_key = Mock(return_value="prefix-key")
        lookup = LMCacheLookupOperation(
            request_id="request",
            token_ids=list(range(8)),
            local_hit_tokens=4,
            cache_salt="",
            total_hit_tokens=8,
            locks_held=True,
        )
        connector._lookups = {lookup.request_id: lookup}
        connector.free_lookup_locks("request", start=0, end=4)

        connector._create_key.assert_called_once_with(
            lookup, start=0, end=4, worker_id=None
        )
        connector._req_client.free_lookup_locks.assert_called_once_with("prefix-key", 2)
        self.assertEqual(lookup.lock_start, 4)
        self.assertTrue(lookup.locks_held)
        self.assertIs(connector._lookups["request"], lookup)

    def test_complete_load_relies_on_retrieve_to_release_read_locks(self):
        connector = _new_connector()
        connector._sync_success = lambda success: success
        connector._free_lookup_locks = Mock()
        lookup = LMCacheLookupOperation(
            request_id="request",
            token_ids=list(range(8)),
            local_hit_tokens=0,
            cache_salt="",
            total_hit_tokens=8,
            locks_held=True,
        )
        connector._lookups = {lookup.request_id: lookup}
        operation = LMCacheLoadOperation(
            request_id="request",
            token_ids=list(range(8)),
            start=0,
            end=8,
            local_hit_tokens=0,
            device_indices=torch.arange(8),
            future=_ResultFuture(True, True),
            lookup=lookup,
        )

        self.assertTrue(connector.complete_load(operation))

        connector._free_lookup_locks.assert_not_called()
        self.assertFalse(lookup.locks_held)
        self.assertNotIn("request", connector._lookups)

    def test_completed_operation_does_not_requery_future(self):
        operation = object.__new__(LMCacheLoadOperation)
        operation.result = False
        operation.future = _Future(ready=True)
        self.assertTrue(operation.query())

    def test_create_key_declares_single_kv_reader(self):
        self.connector.model_name = "model"
        self.connector.kv_world_size = 2
        operation = LMCacheLookupOperation(
            request_id="request",
            token_ids=[1, 2, 3, 4],
            local_hit_tokens=0,
            cache_salt="salt",
        )
        key = self.connector._create_key(operation, start=0, end=4, worker_id=None)

        self.assertEqual(key.world_size, 2)
        self.assertEqual(unpack_token_ids(key.token_bytes), [1, 2, 3, 4])

    def _ipc_key_for_salt(self, cache_salt: str):
        self.connector.model_name = "test-model"
        self.connector.kv_world_size = 1
        operation = LMCacheLookupOperation(
            request_id="req",
            token_ids=[1, 2, 3, 4],
            local_hit_tokens=0,
            cache_salt=cache_salt,
        )
        return self.connector._create_key(operation, start=0, end=4, worker_id=0)


class TestSGLangStoreRetry(unittest.TestCase):
    """Exercise asynchronous store progress through the public connector API."""

    def setUp(self) -> None:
        stack = ExitStack()
        self.addCleanup(stack.close)
        self.connector, self.transfer, _ = stack.enter_context(_store_connector())

    def test_failed_prefix_remains_retryable_with_a_later_store_pending(self) -> None:
        """A later store must not hide an earlier failed range from retries."""
        for later_success in (True, False):
            with self.subTest(later_success=later_success):
                rid = f"retry-{later_success}"
                prefix = self._submit(rid, 8)
                self.assertTrue(self.connector.complete_store(prefix))
                failed = self._submit(rid, 16, success=False)
                later = self._submit(rid, 24, success=later_success)
                self.assertFalse(self.connector.complete_store(failed))
                self.assertEqual(self.connector.get_store_start(rid, 24), 8)
                self.assertEqual(self.connector.complete_store(later), later_success)
                self.assertEqual(self.connector.get_store_start(rid, 24), 8)
                retry = self._submit(rid, 24)
                self.assertEqual((retry.start, retry.end), (8, 24))
                self.assertTrue(self.connector.complete_store(retry))
                # Polling a completed failure cannot undo a successful retry.
                self.assertFalse(self.connector.complete_store(failed))
                self.assertEqual(self.connector.get_store_start(rid, 24), 24)
                self.connector.finish_request(rid)
                self.assertEqual(self.connector.get_store_start(rid, 24), 0)

    def test_successful_pending_stores_do_not_resubmit_the_prefix(self) -> None:
        """Successful overlapping lifetimes preserve suffix-only submissions."""
        first = self._submit("success", 8)
        later = self._submit("success", 16)
        self.assertEqual((later.start, later.end), (8, 16))
        self.assertTrue(self.connector.complete_store(first))
        self.assertTrue(self.connector.complete_store(later))
        self.assertEqual(self.connector.get_store_start("success", 16), 16)
        self.assertIsNone(
            self.connector.submit_store(
                "success",
                list(range(16)),
                torch.arange(4, 20),
                device_indices_start=0,
                cache_salt="",
            )
        )

    def _submit(
        self, request_id: str, end: int, *, success: bool = True
    ) -> LMCacheStoreOperation:
        """Submit resident full-attention pages with a controlled RPC result."""
        future = Mock()
        future.result.return_value = success
        self.transfer.submit_store.return_value = future
        return _submit_store(self.connector, end, request_id)


class TestSGLangRecovery:
    """Exercise coordinated recovery through the public connector API."""

    @pytest.mark.parametrize(
        ("context_cls", "expected_registration"),
        [
            (LMCacheDrivenTransferContext, "register_kv_cache"),
            (
                EngineDrivenTransferContext,
                "register_kv_cache_engine_driven_context",
            ),
            (
                AsyncEngineDrivenTransferContext,
                "register_kv_cache_engine_driven_context",
            ),
        ],
    )
    def test_probe_selects_registration_type_for_transfer_context(
        self,
        context_cls: type[TransferContext],
        expected_registration: str,
    ) -> None:
        """Probe queries the server registration matching the active context."""
        client = Mock()
        client.ping_registered.return_value = _ResultFuture(True, True)
        transfer = _make_transfer_context_mock(context_cls)

        with _store_connector(client=client, transfer=transfer) as (
            connector,
            _,
            heartbeat,
        ):
            probe = heartbeat.register_probe_callback.call_args.args[0]
            assert probe() is True
            client.ping_registered.assert_called_once_with(
                connector.instance_id, expected_registration
            )
            client.get_experimental.assert_not_called()
            client.ping.assert_not_called()

    def test_heartbeat_recovers_missing_registration_while_ping_succeeds(self) -> None:
        """Real HeartbeatThread re-registers KV cache when ping_registered is False."""
        registered_on_server = threading.Event()
        registered_on_server.set()
        client = Mock()
        client.ping.return_value = _ResultFuture(True, True)
        client.end_session.return_value = _ResultFuture(True, None)
        client.ping_registered.side_effect = lambda *_args: _ResultFuture(
            True, registered_on_server.is_set()
        )
        initial_ctx = _make_transfer_context_mock(LMCacheDrivenTransferContext)
        replacement_ctx = _make_transfer_context_mock(LMCacheDrivenTransferContext)
        create_instance_ids: list[int] = []
        health_during_recovery: list[bool] = []
        contexts = iter((initial_ctx, replacement_ctx))

        def create_ctx(
            _kv_caches: dict[str, torch.Tensor],
            *,
            instance_id: int,
            req_client: RequestClient,
            mode: str | None,
        ) -> Mock:
            del req_client, mode
            create_instance_ids.append(instance_id)
            return next(contexts)

        with _real_heartbeat_connector(
            client=client, create_transfer_context=create_ctx
        ) as (connector, heartbeat):

            def register_replacement(*_args: object, **_kwargs: object) -> None:
                health_during_recovery.append(connector.is_healthy)
                registered_on_server.set()

            replacement_ctx.register.side_effect = register_replacement

            _wait_for_heartbeat_runs(heartbeat, 1)
            assert connector.is_healthy
            first = _submit_store(connector, 8)
            assert connector.complete_store(first)
            assert connector.get_store_start("request", 16) == 8

            # Ordinary PING still succeeds when registration disappears on the server.
            assert client.ping(connector.instance_id).result() is True
            client.ping.reset_mock()
            registered_on_server.clear()
            heartbeat.wake()
            _wait_for_heartbeat_runs(heartbeat, 2)

            assert connector.is_healthy
            assert health_during_recovery == [False]
            assert create_instance_ids == [connector.instance_id, connector.instance_id]
            replacement_ctx.register.assert_called_once()
            initial_ctx.close.assert_called_once_with()
            client.ping.assert_not_called()

            # Readiness sync clears stale store progress and routes stores to
            # the replacement transfer context.
            assert connector.get_store_start("request", 16) == 8
            assert connector.ready_prefix_count([]) == 0
            assert connector.get_store_start("request", 16) == 0
            retried = _submit_store(connector, 8)
            assert (retried.start, retried.end) == (0, 8)
            assert connector.complete_store(retried)
            assert initial_ctx.submit_store.call_count == 1
            assert replacement_ctx.submit_store.call_count == 1

    def test_failed_reregistration_degrades_until_retry_succeeds(self) -> None:
        """Failed re-registration keeps health False and degrades I/O until retry."""
        registered_on_server = threading.Event()
        registered_on_server.set()
        client = Mock()
        client.lookup.return_value = _ResultFuture(True, None)
        client.end_session.return_value = _ResultFuture(True, None)
        client.ping_registered.side_effect = lambda *_args: _ResultFuture(
            True, registered_on_server.is_set()
        )
        initial_ctx = _make_transfer_context_mock(LMCacheDrivenTransferContext)
        failing_ctx = _make_transfer_context_mock(LMCacheDrivenTransferContext)
        failing_ctx.register.side_effect = RuntimeError("server still starting")
        replacement_ctx = _make_transfer_context_mock(LMCacheDrivenTransferContext)
        create_instance_ids: list[int] = []
        health_during_retry: list[bool] = []
        contexts = iter((initial_ctx, failing_ctx, replacement_ctx))

        def create_ctx(
            _kv_caches: dict[str, torch.Tensor],
            *,
            instance_id: int,
            req_client: RequestClient,
            mode: str | None,
        ) -> Mock:
            del req_client, mode
            create_instance_ids.append(instance_id)
            return next(contexts)

        with _real_heartbeat_connector(
            client=client, create_transfer_context=create_ctx
        ) as (connector, heartbeat):

            def register_replacement(*_args: object, **_kwargs: object) -> None:
                health_during_retry.append(connector.is_healthy)
                registered_on_server.set()

            replacement_ctx.register.side_effect = register_replacement

            _wait_for_heartbeat_runs(heartbeat, 1)
            first = _submit_store(connector, 8)
            assert connector.complete_store(first)
            assert connector.get_store_start("request", 16) == 8

            # First recovery attempt fails: connector stays unhealthy and
            # degrades lookup/store without submitting to the server.
            registered_on_server.clear()
            heartbeat.wake()
            _wait_for_heartbeat_runs(heartbeat, 2)

            assert not connector.is_healthy
            failing_ctx.register.assert_called_once()
            failing_ctx.unregister.assert_called_once_with()
            failing_ctx.close.assert_called_once_with()
            initial_ctx.close.assert_not_called()

            degraded_lookup = connector.submit_lookup(
                "degraded-req",
                list(range(8)),
                local_hit_tokens=0,
                cache_salt="",
            )
            assert degraded_lookup.total_hit_tokens == 0
            client.lookup.assert_not_called()
            degraded_store = connector.submit_store(
                "degraded-req",
                list(range(8)),
                torch.arange(4, 12),
                device_indices_start=0,
                cache_salt="",
            )
            assert degraded_store is None
            assert initial_ctx.submit_store.call_count == 1
            assert connector.ready_prefix_count([]) == 0
            assert connector.get_store_start("request", 16) == 8

            # Subsequent heartbeat retry succeeds, restores health, and resets
            # store progress.
            heartbeat.wake()
            _wait_for_heartbeat_runs(heartbeat, 3)

            assert connector.is_healthy
            assert health_during_retry == [False]
            assert create_instance_ids == [connector.instance_id] * 3
            replacement_ctx.register.assert_called_once()
            initial_ctx.close.assert_called_once_with()
            assert connector.ready_prefix_count([]) == 0
            assert connector.get_store_start("request", 16) == 0

            connector.submit_lookup(
                "resumed-req",
                list(range(8)),
                local_hit_tokens=0,
                cache_salt="",
            )
            client.lookup.assert_called_once()
            resumed_store = _submit_store(connector, 8)
            assert (resumed_store.start, resumed_store.end) == (0, 8)
            assert connector.complete_store(resumed_store)
            assert replacement_ctx.submit_store.call_count == 1
            assert initial_ctx.submit_store.call_count == 1

    def test_legacy_server_probe_falls_back_to_ping_without_reregistering(
        self,
    ) -> None:
        """Legacy servers without ping_registered stay healthy via PING fallback."""
        direct_client = Mock()
        direct_client.ping_registered.return_value.result.side_effect = MPRequestError(
            "UNIMPLEMENTED", "ping_registered is not implemented"
        )
        direct_client.get_experimental.return_value = _ResultFuture(True, [])
        direct_client.ping.return_value = _ResultFuture(True, True)
        with _store_connector(
            client=direct_client,
            transfer=_make_transfer_context_mock(LMCacheDrivenTransferContext),
        ) as (connector, _, mock_heartbeat):
            probe = mock_heartbeat.register_probe_callback.call_args.args[0]
            assert probe() is True
            direct_client.ping_registered.assert_called_once_with(
                connector.instance_id, "register_kv_cache"
            )
            direct_client.get_experimental.assert_called_once_with()
            direct_client.ping.assert_called_once_with(connector.instance_id)

        live_client = Mock()
        live_client.ping_registered.return_value.result.side_effect = MPRequestError(
            "UNIMPLEMENTED", "ping_registered is not implemented"
        )
        live_client.get_experimental.return_value = _ResultFuture(True, [])
        live_client.ping.return_value = _ResultFuture(True, True)
        initial_ctx = _make_transfer_context_mock(LMCacheDrivenTransferContext)
        create_calls = 0

        def create_ctx(*_args: object, **_kwargs: object) -> Mock:
            nonlocal create_calls
            create_calls += 1
            return initial_ctx

        with _real_heartbeat_connector(
            client=live_client, create_transfer_context=create_ctx
        ) as (connector, live_heartbeat):
            _wait_for_heartbeat_runs(live_heartbeat, 1)

            assert connector.is_healthy
            assert create_calls == 1
            initial_ctx.register.assert_called_once()
            initial_ctx.close.assert_not_called()
            live_client.ping_registered.assert_called_once_with(
                connector.instance_id, "register_kv_cache"
            )
            live_client.get_experimental.assert_called_once_with()
            live_client.ping.assert_called_once_with(connector.instance_id)

    def test_recovery_preserves_a_prepared_store_range(self) -> None:
        """A heartbeat between planning and submission cannot invalidate its indices."""
        with _store_connector() as (connector, _, heartbeat):
            assert connector.complete_store(_submit_store(connector, 8))
            start = connector.get_store_start("request", 16)
            assert heartbeat.register_recover_callback.call_args.args[0]()
            operation = connector.submit_store(
                "request",
                list(range(16)),
                torch.arange(4 + start, 20),
                device_indices_start=start,
                cache_salt="",
            )
            assert operation is not None
            assert (operation.start, operation.end) == (8, 16)
            assert connector.ready_prefix_count([operation]) == 1
            assert connector.complete_store(operation)
            assert connector.get_store_start("request", 16) == 0

    @pytest.mark.skipif(
        not dist.is_available() or not dist.is_gloo_available(),
        reason="requires CPU Gloo process groups",
    )
    @pytest.mark.parametrize("parallel_axis", ["tp", "pp"])
    def test_staggered_recovery_keeps_store_decisions_in_sync(
        self, tmp_path: Path, parallel_axis: str
    ) -> None:
        """Two scheduler ranks reset together and retain suffix-only healthy stores."""
        mp.spawn(
            _run_staggered_recovery,
            args=((tmp_path / "rendezvous").as_uri(), parallel_axis),
            nprocs=2,
            join=True,
        )


class TestSGLangModelRevision(unittest.TestCase):
    """Exercise revision isolation through public cache operations."""

    def test_free_lookup_locks_uses_lookup_revision(self) -> None:
        """Lock release uses the revision of the lookup that acquired the locks."""
        revision = "a" * 40
        tokens = list(range(16))
        client = Mock()
        client.lookup.return_value = _ResultFuture(True, None)
        client.query_prefetch_status.return_value = _ResultFuture(True, len(tokens))
        client.free_lookup_locks.return_value = _ResultFuture(True, None)

        with _store_connector(revision=revision, client=client) as (connector, _, _):
            lookup = connector.submit_lookup(
                "request", tokens, local_hit_tokens=8, cache_salt="tenant"
            )
            self.assertIsNone(connector.poll_lookup(lookup))
            self.assertEqual(connector.poll_lookup(lookup), len(tokens))
            connector.free_lookup_locks("request", start=0, end=8)

        client.free_lookup_locks.assert_called_once()
        lookup_key = client.lookup.call_args.args[0]
        release_key = client.free_lookup_locks.call_args.args[0]
        tag = "lmcache.tag.revision"
        self.assertEqual((lookup_key.request_configs or {}).get(tag), revision)
        self.assertEqual((release_key.request_configs or {}).get(tag), revision)

    def test_model_revision_partitions_cache_objects(self) -> None:
        """Lookup and store agree on the namespace of each model revision."""
        tokens = list(range(8))
        revisions = ("a" * 40, "b" * 40)
        identities = set()
        for revision in (*revisions, None):
            with self.subTest(revision=revision):
                client = Mock()
                with _store_connector(revision=revision, client=client) as (
                    connector,
                    transfer,
                    _,
                ):
                    connector.submit_lookup(
                        "lookup", tokens, local_hit_tokens=4, cache_salt="tenant"
                    )
                    connector.submit_store(
                        "store",
                        tokens,
                        torch.arange(4, 12),
                        device_indices_start=0,
                        cache_salt="tenant",
                    )

                lookup_key = client.lookup.call_args.args[0]
                store_key = transfer.submit_store.call_args.args[1]
                self.assertEqual(
                    lookup_key.request_configs["lmcache.hint.engine_computed_tokens"], 4
                )
                lookup_objects = ipc_key_to_object_keys(
                    lookup_key, [b"\xab" * 32], [0], DEFAULT_SHARD_REPLICATION_DESC
                )
                store_objects = ipc_key_to_object_keys(
                    store_key, [b"\xab" * 32], [0], DEFAULT_SHARD_REPLICATION_DESC
                )
                lookup_identity = lookup_objects[0][0].identity
                self.assertEqual(lookup_identity, store_objects[0][0].identity)
                self.assertEqual(
                    dict(lookup_identity.tags),
                    {"revision": revision} if revision is not None else {},
                )
                identities.add(lookup_identity)

        self.assertEqual(len(identities), 3)
