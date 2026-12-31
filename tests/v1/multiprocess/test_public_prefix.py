# SPDX-License-Identifier: Apache-2.0
"""Public-prefix isolation through the MP transfer and lookup handlers."""

# Standard
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import replace
from uuid import uuid4

# Third Party
import pytest
import torch

# First Party
from lmcache.v1.common.custom_types import (
    IPCCacheServerKey,
    RegisterEngineDrivenContextPayload,
)
from lmcache.v1.distributed.config import (
    EvictionConfig,
    L1ManagerConfig,
    L1MemoryManagerConfig,
    StorageManagerConfig,
)
from lmcache.v1.multiprocess.engine_context import (
    MPCacheServerContext,
    count_public_chunks,
)
from lmcache.v1.multiprocess.modules.engine_driven_transfer import (
    EngineDrivenTransferModule,
)
from lmcache.v1.multiprocess.modules.lookup import LookupModule
from lmcache.v1.transport.tensor_wire import decode_tensors, encode_tensors


@contextmanager
def _server(
    shm_name: str = "",
) -> Iterator[tuple[MPCacheServerContext, EngineDrivenTransferModule, LookupModule]]:
    """Register a 256-token CPU layout on a server with a 128-token minimum."""
    config = StorageManagerConfig(
        l1_manager_config=L1ManagerConfig(
            memory_config=L1MemoryManagerConfig(
                size_in_bytes=8 << 20, use_lazy=False, shm_name=shm_name
            )
        ),
        eviction_config=EvictionConfig(eviction_policy="LRU"),
    )
    ctx = MPCacheServerContext(config, chunk_size=128)
    transfer = EngineDrivenTransferModule(ctx)
    lookup = LookupModule(ctx)
    try:
        transfer.register_kv_cache_engine_driven_context(
            RegisterEngineDrivenContextPayload(
                instance_id=1,
                model_name="m",
                world_size=1,
                block_size=16,
                num_layers=1,
                hidden_dim_size=4,
                dtype_str="float32",
                use_mla=False,
                chunk_size=256,
                num_physical_slots=256,
            )
        )
        yield ctx, transfer, lookup
    finally:
        lookup.close()
        transfer.close()
        ctx.close()


@pytest.mark.parametrize("same_suffix", [False, True])
def test_only_complete_public_chunks_cross_tenants(same_suffix: bool) -> None:
    """A new tenant misses the private suffix even when its tokens match."""
    with _server() as (ctx, transfer, lookup):
        writer = IPCCacheServerKey.from_token_ids(
            "m",
            1,
            0,
            range(768),
            end=768,
            request_id="write",
            cache_salt="acme",
            request_configs={"lmcache.cache_salt_start": 500},
        )
        public = torch.ones(2, 1, 256, 4)
        for key, chunks in (
            (replace(writer, end=256), [public]),
            (replace(writer, start=256), [public * 2, public * 3]),
        ):
            transfer.prepare_store(key, 1)
            assert transfer.commit_store(key, 1, encode_tensors(chunks))
        lookup.end_session(writer.request_id)

        reader = IPCCacheServerKey.from_token_ids(
            "m",
            1,
            None,
            range(768) if same_suffix else [*range(256), *range(1000, 1512)],
            end=768,
            request_id="read",
            cache_salt="globex",
            request_configs=writer.request_configs,
        )
        lookup.lookup(reader, tp_size=1)
        assert lookup.wait_prefetch_status("read", timeout=5) == 256
        hit = replace(reader, worker_id=0, end=256)
        result = transfer.prepare_retrieve(hit, 1)
        assert result.success
        (loaded,) = decode_tensors(
            result.data,
            expected_shape=public.shape,
            expected_dtype=public.dtype,
            expected_count=1,
        )
        assert torch.equal(loaded, public)
        assert transfer.commit_retrieve(hit, 1)
        lookup.end_session("read")

        # Starting the probe past the shared chunk must not move the boundary.
        for salt, expected in (("globex", 256), ("acme", 768)):
            probe = replace(
                writer, worker_id=None, start=256, cache_salt=salt, request_id=salt
            )
            lookup.lookup(probe, tp_size=1)
            assert lookup.wait_prefetch_status(salt, timeout=5) == expected
            lookup.free_lookup_locks(replace(probe, end=expected), tp_size=1)
            lookup.end_session(salt)
        statuses = ctx.storage_manager.report_status()["l1_managers"].values()
        assert all(status["read_locked_count"] == 0 for status in statuses)


def test_pending_shm_writes_with_different_boundaries() -> None:
    """Identical prompts can reserve different objects on the same worker."""
    with _server(f"lmcache_l1_pool_{uuid4().hex[:12]}") as (ctx, transfer, _):
        private = IPCCacheServerKey.from_token_ids(
            "m",
            1,
            0,
            range(256),
            end=256,
            request_id="a",
            cache_salt="acme",
        )
        public = replace(
            private, request_id="b", request_configs={"lmcache.cache_salt_start": 256}
        )
        for key in (private, public):
            assert transfer.prepare_store(key, 1).context["chunk_indices"] == [0]
        for key in (private, public):
            assert transfer.commit_store(key, 1, b"")
        statuses = ctx.storage_manager.report_status()["l1_managers"].values()
        assert all(status["write_locked_count"] == 0 for status in statuses)


def test_blend_and_unfull_transfers_keep_tenant_salt() -> None:
    """The shared transfer path must agree with the single-salt blend lookup."""
    with _server() as (ctx, _, _lookup):
        key = IPCCacheServerKey.from_token_ids(
            "m",
            1,
            0,
            range(300),
            end=300,
            request_id="r",
            cache_salt="acme",
            request_configs={"lmcache.cache_salt_start": 512},
        )
        hasher = ctx.layout_desc_registry.get_token_hasher("m", 1)
        assert (
            ctx.resolve_unfull_chunk_obj_keys(key, [0], hasher)[0].cache_salt == "acme"
        )
        ctx.engine_type = "blend"
        assert ctx.resolve_obj_keys(key, [0], hasher)[0][0].cache_salt == "acme"


@pytest.mark.parametrize(
    ("boundary", "start_chunk", "count", "expected"),
    [
        (0, 0, 3, 0),
        (500, 0, 3, 1),
        (512, 0, 3, 2),
        (512, 1, 3, 1),
        (512, 3, 1, 0),
        (4096, 0, 3, 3),
        (4096, 0, 0, 0),
    ],
)
def test_public_count_in_slice(
    boundary: int, start_chunk: int, count: int, expected: int
) -> None:
    key = IPCCacheServerKey.from_token_ids(
        "m",
        1,
        None,
        [],
        cache_salt="acme",
        request_configs={"lmcache.cache_salt_start": boundary},
    )
    assert count_public_chunks(key, 256, count, start_chunk=start_chunk) == expected


def test_no_salt_override_by_default_or_without_tenant() -> None:
    key = IPCCacheServerKey.from_token_ids("m", 1, None, [], cache_salt="acme")
    assert count_public_chunks(key, 256, 3) == 0
    unsalted = replace(
        key, cache_salt="", request_configs={"lmcache.cache_salt_start": 512}
    )
    assert count_public_chunks(unsalted, 256, 3) == 0


@pytest.mark.parametrize("invalid", [-1, "256", True, 1.5, None])
def test_invalid_salt_start(invalid: object) -> None:
    key = IPCCacheServerKey.from_token_ids(
        "m",
        1,
        None,
        [],
        cache_salt="acme",
        request_configs={"lmcache.cache_salt_start": invalid},
    )
    with pytest.raises(ValueError, match="lmcache.cache_salt_start"):
        count_public_chunks(key, 256, 3)
