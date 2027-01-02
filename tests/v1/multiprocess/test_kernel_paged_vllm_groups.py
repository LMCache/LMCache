# SPDX-License-Identifier: Apache-2.0
"""Kernel-paged vLLM groups round-trip through the unchanged MP transfer path.

When the attention backend cannot page at the configured block size, vLLM
pages the tensor at a smaller kernel block size, so block ID ``b`` covers
pages ``b*k .. b*k+k-1``. The vLLM connector describes such a group per page
(``create_engine_group_infos_from_vllm``) and expands its block IDs to page IDs
(``expand_block_ids_to_kernel_pages``). These tests drive the connector's
worker adapter against a real server and check that every page of each block
moves, which ``dev`` got wrong by reading the extra pages as slot compression.

Tensors are ``[2, NB, X, X, HS]`` with the two middle axes equal, so the block
size is the same whichever of NHD / HND the detector resolves.
"""

# Standard
from dataclasses import dataclass
from types import SimpleNamespace
from uuid import uuid4

# Third Party
import pytest
import torch

# First Party
from lmcache.integration.vllm.kv_cache_groups import (
    create_engine_group_infos_from_vllm,
)
from lmcache.integration.vllm.vllm_multi_process_adapter import (
    LMCacheMPWorkerAdapter,
    LoadStoreOp,
    ParallelStrategy,
)
from lmcache.v1.client.transport.factory import RequestClientFactory
from lmcache.v1.common.custom_types import IPCCacheServerKey
from lmcache.v1.common.token_codec import pack_token_ids
from lmcache.v1.distributed.config import (
    EvictionConfig,
    L1ManagerConfig,
    L1MemoryManagerConfig,
    StorageManagerConfig,
)
from lmcache.v1.multiprocess.config import MPServerConfig
from lmcache.v1.multiprocess.engine_context import MPCacheServerContext
from lmcache.v1.multiprocess.modules.engine_driven_transfer import (
    EngineDrivenTransferModule,
)
from lmcache.v1.multiprocess.modules.lookup import LookupModule
from lmcache.v1.multiprocess.modules.management import ManagementModule
from lmcache.v1.multiprocess.transport.server_factory import create_request_server

CHUNK_TOKENS = 32
BLOCK_TOKENS = 16  # tokens one vLLM block ID covers
PAGE_TOKENS = 8  # kernel page size of the kernel-paged group
PAGES_PER_BLOCK = BLOCK_TOKENS // PAGE_TOKENS
NUM_BLOCKS = 6  # vLLM block IDs; block 0 is the null block
NUM_TOKENS = 64  # two chunks, four vLLM blocks
HEAD_SIZE = 4


@dataclass
class FullAttentionSpec:
    """vLLM spec double; the connector reads specs by class name."""

    block_size: int


@dataclass
class SlidingWindowSpec:
    """vLLM spec double; the connector reads specs by class name."""

    block_size: int
    sliding_window: int


def _cache(num_pages: int, page_tokens: int, seed: int) -> torch.Tensor:
    torch.manual_seed(seed)
    return torch.randn(2, num_pages, page_tokens, page_tokens, HEAD_SIZE)


def _pages(block_id: int) -> slice:
    return slice(block_id * PAGES_PER_BLOCK, (block_id + 1) * PAGES_PER_BLOCK)


def _round_trip(
    port: int,
    use_shm: bool,
    kv_cache_config: SimpleNamespace,
    source: dict[str, torch.Tensor],
    store_ids: list[list[int]],
    retrieve_ids: list[list[int]],
    first_chunk_hits: bool = True,
    scheduler_block_tokens: int = BLOCK_TOKENS,
) -> dict[str, torch.Tensor]:
    """Register a copy of ``source`` through the connector's worker adapter,
    store it from ``store_ids``, zero it, then retrieve at ``retrieve_ids``.

    Block IDs are vLLM block IDs, one list per vLLM group; the adapter expands
    them to page IDs and counts the chunk in the IDs it sends.
    ``first_chunk_hits`` is whether a prompt of only the first chunk must hit
    after the store. ``scheduler_block_tokens`` is vLLM's scheduler block size.

    Returns:
        The registered tensors after the retrieve.
    """
    tensors = {name: tensor.clone() for name, tensor in source.items()}
    infos, pages_per_block = create_engine_group_infos_from_vllm(
        kv_cache_config, tensors
    )
    shm_name = f"lmcache_l1_pool_test_kernel_paged_{uuid4().hex}" if use_shm else ""
    config = StorageManagerConfig(
        l1_manager_config=L1ManagerConfig(
            memory_config=L1MemoryManagerConfig(
                size_in_bytes=8 * 1024 * 1024, use_lazy=False, shm_name=shm_name
            )
        ),
        eviction_config=EvictionConfig(eviction_policy="LRU"),
    )
    engine = MPCacheServerContext(config, chunk_size=CHUNK_TOKENS)
    module = EngineDrivenTransferModule(engine)
    lookup = LookupModule(engine)
    # Without the registration target the adapter's first heartbeat finds no
    # registration, and transfers submitted while it recovers are dropped.
    management = ManagementModule(
        engine,
        [module],
        registration_targets={"register_kv_cache_engine_driven_context": module},
    )
    server = create_request_server(
        [module, lookup, management], MPServerConfig(host="127.0.0.1", port=port)
    )
    server.start()
    client = RequestClientFactory.create(f"grpc://127.0.0.1:{port}")
    adapter = LMCacheMPWorkerAdapter(
        server_url=f"grpc://127.0.0.1:{port}",
        context=None,
        model_name="kp",
        vllm_block_size=scheduler_block_tokens,
        parallel_strategy=ParallelStrategy(
            vllm_world_size=1, vllm_worker_id=0, tp_size=1, pp_size=1, n_servers=1
        ),
        extra_config={
            "lmcache.mp.mq_timeout": 5.0,
            "lmcache.mp.mp_transfer_mode": "engine_driven",
        },
    )
    token_bytes = pack_token_ids([1] * NUM_TOKENS)
    key = IPCCacheServerKey.from_token_ids(
        "kp", 1, None, [1] * NUM_TOKENS, start=0, end=NUM_TOKENS, request_id="kp"
    )
    try:
        adapter.register_kv_caches(
            tensors,
            engine_group_infos=infos,
            layout_hints={},
            kernel_pages_per_block=pages_per_block,
        )
        adapter.submit_store_request(
            "kp",
            LoadStoreOp(token_bytes, store_ids, start=0, end=NUM_TOKENS),
            adapter.create_recorded_event(),
        )
        assert adapter.store_futures["kp"].result(timeout=5)
        first_chunk = IPCCacheServerKey.from_token_ids(
            "kp",
            1,
            None,
            [1] * CHUNK_TOKENS,
            start=0,
            end=CHUNK_TOKENS,
            request_id="kp1",
        )
        client.lookup(first_chunk, 1).result(timeout=5)
        assert client.wait_prefetch_status("kp1", 5).result(timeout=10) == (
            CHUNK_TOKENS if first_chunk_hits else 0
        )
        client.end_session("kp1").result(timeout=5)
        client.lookup(key, 1).result(timeout=5)
        assert (
            client.wait_prefetch_status(key.request_id, 5).result(timeout=10)
            == NUM_TOKENS
        )
        for tensor in tensors.values():
            tensor.zero_()
        adapter.submit_retrieve_request(
            "kp",
            LoadStoreOp(token_bytes, retrieve_ids, start=0, end=NUM_TOKENS),
            adapter.create_recorded_event(),
        )
        retrieve_future, _ = adapter.retrieve_futures["kp"]
        assert retrieve_future.result(timeout=5)
        client.end_session(key.request_id).result(timeout=5)
    finally:
        adapter.shutdown()
        client.close()
        server.close()
        management.close()
        lookup.close()
        module.close()
        engine.close()
    return tensors


@pytest.mark.parametrize(
    "scheduler_block_tokens",
    [BLOCK_TOKENS, 2 * BLOCK_TOKENS],
    ids=["scheduler-block-is-group-block", "scheduler-block-is-larger"],
)
@pytest.mark.parametrize("pages_per_block", [1, 2])
@pytest.mark.parametrize("use_shm", [False, True], ids=["inline", "shm"])
def test_single_full_attention_group_moves_every_page(
    use_shm: bool,
    pages_per_block: int,
    scheduler_block_tokens: int,
    unused_tcp_port: int,
) -> None:
    """Retrieving into other vLLM blocks restores every page of each block,
    and pages outside the request stay untouched. The scheduler's block size
    is the lcm over every group, so a pipeline stage holding only this group
    can see a larger one; the chunk is still counted in this group's pages."""
    k = pages_per_block
    source = {"layer.0": _cache(NUM_BLOCKS * k, BLOCK_TOKENS // k, seed=1)}
    kv_cache_config = SimpleNamespace(
        kv_cache_groups=[
            SimpleNamespace(
                layer_names=["layer.0"],
                kv_cache_spec=FullAttentionSpec(block_size=BLOCK_TOKENS),
            )
        ],
        num_blocks=NUM_BLOCKS,
    )
    store_ids, retrieve_ids = [1, 2, 3, 4], [5, 4, 3, 2]

    destination = _round_trip(
        unused_tcp_port,
        use_shm,
        kv_cache_config,
        source,
        [store_ids],
        [retrieve_ids],
        scheduler_block_tokens=scheduler_block_tokens,
    )

    expected = torch.zeros_like(source["layer.0"])
    for s, d in zip(store_ids, retrieve_ids, strict=True):
        expected[:, d * k : (d + 1) * k] = source["layer.0"][:, s * k : (s + 1) * k]
    assert torch.equal(destination["layer.0"], expected)


@pytest.mark.parametrize("use_shm", [False, True], ids=["inline", "shm"])
def test_kernel_paged_sliding_window_group_beside_full_attention(
    use_shm: bool, unused_tcp_port: int
) -> None:
    """A full-attention group paged at its block size and a kernel-paged
    sliding-window group round-trip together. The window group's chunk of
    null blocks is never stored, and only its last block (the one-block
    window of the last chunk) comes back, page by page."""
    source = {
        "full.0": _cache(NUM_BLOCKS, BLOCK_TOKENS, seed=2),
        "swa.0": _cache(NUM_BLOCKS * PAGES_PER_BLOCK, PAGE_TOKENS, seed=3),
    }
    kv_cache_config = SimpleNamespace(
        kv_cache_groups=[
            SimpleNamespace(
                layer_names=["full.0"],
                kv_cache_spec=FullAttentionSpec(block_size=BLOCK_TOKENS),
            ),
            SimpleNamespace(
                layer_names=["swa.0"],
                kv_cache_spec=SlidingWindowSpec(
                    block_size=BLOCK_TOKENS, sliding_window=BLOCK_TOKENS
                ),
            ),
        ],
        num_blocks=NUM_BLOCKS,
    )
    # vLLM nulls the window group's out-of-window blocks.
    full_store, full_retrieve = [1, 2, 3, 4], [5, 4, 3, 2]
    swa_store, swa_retrieve = [0, 0, 2, 3], [0, 0, 4, 5]

    destination = _round_trip(
        unused_tcp_port,
        use_shm,
        kv_cache_config,
        source,
        [full_store, swa_store],
        [full_retrieve, swa_retrieve],
        first_chunk_hits=False,
    )

    expected_full = torch.zeros_like(source["full.0"])
    for s, d in zip(full_store, full_retrieve, strict=True):
        expected_full[:, d] = source["full.0"][:, s]
    assert torch.equal(destination["full.0"], expected_full)
    expected_swa = torch.zeros_like(source["swa.0"])
    expected_swa[:, _pages(5)] = source["swa.0"][:, _pages(3)]
    assert torch.equal(destination["swa.0"], expected_swa)


@pytest.mark.parametrize("pages_per_block", [1, 2])
@pytest.mark.parametrize("use_shm", [False, True], ids=["inline", "shm"])
def test_single_sliding_window_group_skips_null_chunks(
    use_shm: bool, pages_per_block: int, unused_tcp_port: int
) -> None:
    """Without a full-attention group beside it, a sliding-window group still
    never stores its chunk of null blocks (a shorter prompt would hit it), and
    a retrieve writes only the window, not the null block."""
    source = {
        "swa.0": _cache(
            NUM_BLOCKS * pages_per_block, BLOCK_TOKENS // pages_per_block, seed=4
        ),
    }
    kv_cache_config = SimpleNamespace(
        kv_cache_groups=[
            SimpleNamespace(
                layer_names=["swa.0"],
                kv_cache_spec=SlidingWindowSpec(
                    block_size=BLOCK_TOKENS, sliding_window=BLOCK_TOKENS
                ),
            )
        ],
        num_blocks=NUM_BLOCKS,
    )

    destination = _round_trip(
        unused_tcp_port,
        use_shm,
        kv_cache_config,
        source,
        [[0, 0, 2, 3]],
        [[0, 0, 4, 5]],
        first_chunk_hits=False,
    )

    expected = torch.zeros_like(source["swa.0"])
    k = pages_per_block
    expected[:, 5 * k : 6 * k] = source["swa.0"][:, 3 * k : 4 * k]
    assert torch.equal(destination["swa.0"], expected)
