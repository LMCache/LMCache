# SPDX-License-Identifier: Apache-2.0
"""Tests for MP server chunk-size reporting and validation."""

# Standard
from collections.abc import Iterator
from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

# Third Party
import pytest
import torch

# First Party
from lmcache.v1.common.custom_types import (
    IPCCacheServerKey,
    RegisterEngineDrivenContextPayload,
)
from lmcache.v1.common.token_hasher import TokenHasher
from lmcache.v1.distributed.api import MemoryLayoutDesc, ObjectKey, PrefetchResult
from lmcache.v1.multiprocess.engine_context import MPCacheServerContext
from lmcache.v1.multiprocess.modules.engine_driven_transfer import (
    EngineDrivenTransferModule,
)
from lmcache.v1.multiprocess.modules.lookup import LookupModule
from lmcache.v1.multiprocess.modules.management import ManagementModule
from lmcache.v1.multiprocess.server import MPCacheServer
from lmcache.v1.transport.tensor_wire import encode_tensors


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

        assert module.get_chunk_size() == 256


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


def _register_layout(
    ctx: MPCacheServerContext, model_name: str, chunk_size: int
) -> None:
    ctx.layout_desc_registry.register(
        model_name,
        1,
        MemoryLayoutDesc(
            shapes=[torch.Size([2, 1, chunk_size, 4])], dtypes=[torch.float32]
        ),
        chunk_size,
        ctx.hash_algorithm_name,
    )


def _expected_chunk_hash(
    chunk_size: int, tokens: list[int], hash_algorithm: str = "blake3"
) -> bytes:
    return TokenHasher.hash_to_bytes(
        TokenHasher(chunk_size, hash_algorithm).compute_chunk_hashes(tokens)[0]
    )


@pytest.mark.parametrize("early_exit", ["empty_chunk_hashes", "no_gpu_context"])
@pytest.mark.parametrize("chunk_size", [320, 512])
def test_lookup_early_exit_preserves_registered_token_hasher(
    early_exit: str, chunk_size: int
) -> None:
    """Early-exit lookups must not pin sessions to the server default hasher."""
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
            if early_exit == "empty_chunk_hashes":
                _register_layout(ctx, "model-a", chunk_size)

            short_key = IPCCacheServerKey.from_token_ids(
                "model-a", 1, None, list(range(100)), start=0, end=0, request_id="req-1"
            )
            module.lookup(short_key, tp_size=1)
            assert module.query_prefetch_status("req-1") == 0

            if early_exit == "no_gpu_context":
                _register_layout(ctx, "model-a", chunk_size)

            tokens = list(range(chunk_size))
            store_key = IPCCacheServerKey.from_token_ids(
                "model-a", 1, 0, tokens, start=0, end=chunk_size, request_id="req-1"
            )
            resolved = ctx.resolve_obj_keys(store_key, [0])[0]
            assert [k.chunk_hash for k in resolved] == [
                _expected_chunk_hash(chunk_size, tokens, ctx.hash_algorithm_name)
            ]
        finally:
            module.close()
            ctx.close()


def test_global_chunk_size_mode_shares_hash_seed_between_lookup_and_store() -> None:
    """Global-chunk-size mode shares one none_hash seed across lookup and store."""
    with (
        patch("lmcache.v1.multiprocess.engine_context.StorageManager"),
        patch("lmcache.v1.multiprocess.engine_context.get_event_bus"),
    ):
        ctx = _context(chunk_size=256, requires_global_chunk_size=True)
        try:
            ctx.default_token_hasher.none_hash = b"s" * 32
            _register_layout(ctx, "model-cb", 256)
            tokens = list(range(256))
            store_key = IPCCacheServerKey.from_token_ids(
                "model-cb", 1, 0, tokens, start=0, end=256, request_id="req-store"
            )
            expected = ctx.default_token_hasher.compute_packed_chunk_hashes(
                store_key.token_bytes
            )
            assert [k.chunk_hash for k in ctx.resolve_obj_keys(store_key, [0])[0]] == (
                expected
            )
        finally:
            ctx.close()


@pytest.mark.parametrize("chunk_size", [320, 512])
def test_engine_driven_inline_transfer_uses_registered_token_hasher(
    chunk_size: int,
) -> None:
    """Engine-driven prepare/commit timing must not pin sessions to default hasher."""
    with (
        patch("lmcache.v1.multiprocess.engine_context.StorageManager") as storage_mgr,
        patch("lmcache.v1.multiprocess.engine_context.get_event_bus"),
    ):
        stored_keys: list[ObjectKey] = []

        def _reserve_write(
            keys: list[ObjectKey], layout_desc: MemoryLayoutDesc
        ) -> dict[ObjectKey, SimpleNamespace]:
            stored_keys.extend(keys)
            return {
                k: SimpleNamespace(
                    tensor=torch.empty(
                        layout_desc.shapes[0], dtype=layout_desc.dtypes[0]
                    ),
                    get_l1_manager=lambda: 0,
                )
                for k in keys
            }

        @contextmanager
        def _read_prefetched(
            keys: list[ObjectKey], l1_owners: dict[ObjectKey, int] | None = None
        ) -> Iterator[list[SimpleNamespace]]:
            if not all(k in stored_keys for k in keys):
                yield []
                return
            yield [
                SimpleNamespace(tensor=torch.zeros((2, 1, chunk_size, 4))) for _ in keys
            ]

        storage_mgr.return_value.is_multi_l1 = False
        storage_mgr.return_value.reserve_write.side_effect = _reserve_write
        storage_mgr.return_value.read_prefetched_results.side_effect = _read_prefetched
        ctx = _context(chunk_size=256)
        module = EngineDrivenTransferModule(ctx)
        try:
            module.register_kv_cache_engine_driven_context(
                RegisterEngineDrivenContextPayload(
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
            tokens = list(range(chunk_size))
            key = IPCCacheServerKey.from_token_ids(
                "model-b", 1, 0, tokens, start=0, end=chunk_size, request_id="req-ed"
            )
            payload = encode_tensors([torch.zeros((2, 1, chunk_size, 4))])
            module.prepare_store(key, instance_id=1)
            assert module.commit_store(key, instance_id=1, cpu_data=payload) is True
            assert [k.chunk_hash for k in stored_keys] == [
                _expected_chunk_hash(chunk_size, tokens, ctx.hash_algorithm_name)
            ]
            assert module.prepare_retrieve(key, instance_id=1).success is True
            assert module.commit_retrieve(key, instance_id=1) is True
        finally:
            module.close()
            ctx.close()
