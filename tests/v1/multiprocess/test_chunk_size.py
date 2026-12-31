# SPDX-License-Identifier: Apache-2.0
"""Tests for MP server chunk-size reporting and validation."""

# Standard
from unittest.mock import MagicMock, patch

# Third Party
import pytest
import torch

# First Party
from lmcache.v1.common.custom_types import IPCCacheServerKey
from lmcache.v1.common.token_hasher import TokenHasher
from lmcache.v1.distributed.api import MemoryLayoutDesc, PrefetchResult
from lmcache.v1.multiprocess.engine_context import MPCacheServerContext
from lmcache.v1.multiprocess.modules.engine_driven_transfer import (
    EngineDrivenTransferModule,
)
from lmcache.v1.multiprocess.modules.lookup import LookupModule
from lmcache.v1.multiprocess.modules.management import ManagementModule
from lmcache.v1.multiprocess.server import MPCacheServer
from lmcache.v1.transport.grpc._proto_gen.cache_server.client import (
    engine_driven_service_pb2 as engine_driven_pb,
)
from lmcache.v1.transport.grpc._proto_gen.cache_server.client import (
    lookup_service_pb2 as lookup_pb,
)
from lmcache.v1.transport.grpc._proto_gen.cache_server.client import (
    management_service_pb2 as management_pb,
)
from lmcache.v1.transport.grpc.messages import cache_key_to_proto
from lmcache.v1.transport.tensor_wire import encode_tensors
from tests.v1.multiprocess.transport_test_utils import in_process_client


def _storage_manager_config() -> MagicMock:
    config = MagicMock()
    config.l1_manager_config.gds_l1_config = None
    memory_config = config.l1_manager_config.memory_config
    memory_config.shm_name = ""
    memory_config.use_lazy = False
    memory_config.devdax_path = None
    memory_config.size_in_bytes = 0
    return config


def _context(
    chunk_size: int = 256,
    *,
    requires_global_chunk_size: bool = False,
) -> MPCacheServerContext:
    return MPCacheServerContext(
        _storage_manager_config(),
        chunk_size=chunk_size,
        requires_global_chunk_size=requires_global_chunk_size,
    )


def test_management_get_chunk_size_always_returns_server_minimum() -> None:
    with (
        patch("lmcache.v1.multiprocess.engine_context.StorageManager"),
        patch("lmcache.v1.multiprocess.engine_context.get_event_bus"),
    ):
        module = ManagementModule(_context(chunk_size=256))

        reply = in_process_client(module).get_chunk_size(
            management_pb.GetChunkSizeRequest()
        )
        assert reply.result().chunk_size == 256


def test_global_chunk_size_mode_rejects_model_specific_size() -> None:
    """CacheBlend and Coordinator accept only the server chunk size."""
    with (
        patch("lmcache.v1.multiprocess.engine_context.StorageManager"),
        patch("lmcache.v1.multiprocess.engine_context.get_event_bus"),
    ):
        context = _context(chunk_size=256, requires_global_chunk_size=True)

        context.validate_chunk_size(256)
        with pytest.raises(ValueError, match="requires one global chunk size"):
            context.validate_chunk_size(512)


def test_server_status_reports_default_chunk_size() -> None:
    with (
        patch("lmcache.v1.multiprocess.engine_context.StorageManager") as storage_mgr,
        patch("lmcache.v1.multiprocess.engine_context.get_event_bus"),
    ):
        storage_mgr.return_value.report_status.return_value = {"is_healthy": True}
        ctx = _context(chunk_size=256)
        server = MPCacheServer(ctx, modules=[])

        status = server.report_status()

        assert status["chunk_size"] == 256
        assert status["hash_algorithm"] == "blake3"
        assert status["active_sessions"] == 0


@pytest.mark.parametrize("chunk_size", [320, 512])
def test_lookup_early_exit_preserves_registered_token_hasher(
    chunk_size: int,
) -> None:
    """Empty-chunk-hash early exits must keep the registered token hasher."""
    layout = MemoryLayoutDesc(
        shapes=[torch.Size([2, 1, chunk_size, 4])], dtypes=[torch.float32]
    )
    with (
        patch("lmcache.v1.multiprocess.engine_context.StorageManager") as storage_mgr,
        patch("lmcache.v1.multiprocess.engine_context.get_event_bus") as get_bus,
    ):
        get_bus.return_value.has_subscribers.return_value = False
        storage_mgr.return_value.query_prefetch_status.return_value = PrefetchResult(
            hit_cells=[], l1_hit_cells=[], l2_hit_cells=[]
        )
        ctx = _context(chunk_size=256)
        module = LookupModule(ctx)
        try:
            ctx.layout_desc_registry.register(
                "model-a", 1, layout, chunk_size, "blake3"
            )
            short_key = IPCCacheServerKey.from_token_ids(
                "model-a", 1, None, list(range(100)), start=0, end=0, request_id="req-1"
            )
            module.lookup(
                lookup_pb.LookupRequest(key=cache_key_to_proto(short_key), tp_size=1)
            )
            status = module.query_prefetch_status(
                lookup_pb.QueryPrefetchStatusRequest(request_id="req-1")
            )
            assert (
                status.HasField("restorable_hit_tokens")
                and status.restorable_hit_tokens == 0
            )
            store_key = IPCCacheServerKey.from_token_ids(
                "model-a", 1, 0, list(range(chunk_size)), 0, chunk_size, "req-1"
            )
            expected = TokenHasher(chunk_size, "blake3").compute_packed_chunk_hashes(
                store_key.token_bytes
            )
            hasher = ctx.layout_desc_registry.get_token_hasher("model-a", 1)
            assert [
                k.chunk_hash for k in ctx.resolve_obj_keys(store_key, [0], hasher)[0]
            ] == expected
        finally:
            module.close()
            ctx.close()


@pytest.mark.parametrize("chunk_size", [320, 512])
def test_engine_driven_inline_transfer_uses_registered_token_hasher(
    chunk_size: int,
) -> None:
    """Engine-driven prepare/commit must pass the registered token hasher."""
    with (
        patch("lmcache.v1.multiprocess.engine_context.StorageManager") as storage_mgr,
        patch("lmcache.v1.multiprocess.engine_context.get_event_bus"),
    ):
        mgr = storage_mgr.return_value
        mgr.reserve_write.return_value = ({}, {})
        mgr.unsafe_read.return_value = ([], [])
        ctx = _context(chunk_size=256)
        module = EngineDrivenTransferModule(ctx)
        try:
            module.register_kv_cache_engine_driven_context(
                engine_driven_pb.RegisterKvCacheEngineDrivenContextRequest(
                    instance_id=1,
                    model_name="model-b",
                    world_size=1,
                    block_size=16,
                    num_layers=1,
                    hidden_dim_size=4,
                    dtype_str="float32",
                    use_mla=False,
                    chunk_size=chunk_size,
                    num_physical_slots=chunk_size,
                )
            )
            key = IPCCacheServerKey.from_token_ids(
                "model-b", 1, 0, list(range(chunk_size)), 0, chunk_size, "req-ed"
            )
            payload = encode_tensors([torch.zeros((2, 1, chunk_size, 4))])
            expected = TokenHasher(chunk_size, "blake3").compute_packed_chunk_hashes(
                key.token_bytes
            )
            key_pb = cache_key_to_proto(key)
            module.prepare_store(
                engine_driven_pb.PrepareStoreRequest(key=key_pb, instance_id=1)
            )
            commit = engine_driven_pb.CommitStoreRequest(
                key=key_pb, instance_id=1, data=payload
            )
            assert module.commit_store(commit).success
            assert [
                k.chunk_hash for k in mgr.reserve_write.call_args.args[0]
            ] == expected
            ctx.session_manager.remove("req-ed")
            mgr.reserve_write.reset_mock()
            assert module.commit_store(commit).success
            assert [
                k.chunk_hash for k in mgr.reserve_write.call_args.args[0]
            ] == expected
            ctx.session_manager.remove("req-ed")
            module.prepare_retrieve(
                engine_driven_pb.PrepareRetrieveRequest(key=key_pb, instance_id=1)
            )
            ctx.session_manager.remove("req-ed")
            assert module.commit_retrieve(
                engine_driven_pb.CommitRetrieveRequest(key=key_pb, instance_id=1)
            ).success
            hasher = ctx.layout_desc_registry.get_token_hasher("model-b", 1)
            assert [
                k.chunk_hash for k in ctx.resolve_obj_keys(key, [0], hasher)[0]
            ] == expected
        finally:
            module.close()
            ctx.close()
