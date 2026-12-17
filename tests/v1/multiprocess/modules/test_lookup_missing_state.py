# SPDX-License-Identifier: Apache-2.0
"""QUERY_PREFETCH_STATUS reports where a hybrid model lacks a recurrent state.

Real storage (L1 over a mock L2) behind a real gRPC server.
"""

# Standard
from collections.abc import Callable, Iterator
from typing import cast
from unittest import mock
import time

# Third Party
import pytest
import torch

# First Party
from lmcache.v1.client.transport.factory import RequestClientFactory
from lmcache.v1.common.attn_window import AttnWindowDesc
from lmcache.v1.common.custom_types import IPCCacheServerKey, PrefetchHit
from lmcache.v1.common.token_codec import pack_token_ids
from lmcache.v1.common.token_hasher import TokenHasher
from lmcache.v1.distributed.api import (
    DEFAULT_SHARD_REPLICATION_DESC,
    MemoryLayoutDesc,
    ipc_key_to_object_keys,
)
from lmcache.v1.distributed.config import (
    EvictionConfig,
    L1ManagerConfig,
    L1MemoryManagerConfig,
    StorageManagerConfig,
)
from lmcache.v1.distributed.l2_adapters.config import L2AdaptersConfig
from lmcache.v1.distributed.l2_adapters.mock_l2_adapter import (
    MockL2Adapter,
    MockL2AdapterConfig,
)
from lmcache.v1.distributed.storage_manager import StorageManager, l1_owners_of
from lmcache.v1.multiprocess.config import MPServerConfig
from lmcache.v1.multiprocess.engine_context import LayoutDescRegistry
from lmcache.v1.multiprocess.engine_module import EngineModule
from lmcache.v1.multiprocess.modules.lookup import LookupModule
from lmcache.v1.multiprocess.session import SessionManager
from lmcache.v1.multiprocess.transport.grpc_impl.server_builder import (
    build_grpc_request_server,
)
from lmcache.v1.transport.request_client import RequestClient

CHUNK = 16
TOKENS = list(range(5 * CHUNK))
LAYOUT = MemoryLayoutDesc(shapes=[torch.Size([CHUNK, 1, 8])], dtypes=[torch.uint8])
HASHER = TokenHasher(chunk_size=CHUNK)
Chunks = tuple[int, ...]


def _key(ranks: int, start: int = 0, rank: int | None = None) -> IPCCacheServerKey:
    return IPCCacheServerKey(
        model_name="hybrid",
        world_size=ranks,
        worker_id=rank,
        token_bytes=pack_token_ids(TOKENS),
        start=start * CHUNK,
        end=len(TOKENS),
        request_id="r",
    )


def _wait_until(condition: Callable[[], bool]) -> None:
    deadline = time.monotonic() + 10
    while not condition():
        assert time.monotonic() < deadline
        time.sleep(0.01)


@pytest.fixture
def server() -> Iterator[tuple[RequestClient, StorageManager]]:
    """Serve a model with one attention and one recurrent group, on 1-2 ranks."""
    storage = StorageManager(
        StorageManagerConfig(
            l1_manager_config=L1ManagerConfig(
                memory_config=L1MemoryManagerConfig(
                    size_in_bytes=16 * 1024 * 1024, use_lazy=False
                ),
            ),
            eviction_config=EvictionConfig(eviction_policy="LRU"),
            l2_adapter_config=L2AdaptersConfig(
                adapters=[MockL2AdapterConfig(max_size_gb=1, mock_bandwidth_gb=10)]
            ),
        )
    )
    ctx = mock.Mock(
        default_chunk_size=CHUNK,
        storage_manager=storage,
        default_token_hasher=HASHER,
        session_manager=SessionManager(HASHER, cleanup_interval=None),
        stores_unfull_chunks=False,
        layout_desc_registry=LayoutDescRegistry(),
    )
    ctx.get_read_owners.return_value = None
    ctx.event_bus.has_subscribers.return_value = False
    for ranks in (1, 2):
        ctx.layout_desc_registry.register(
            "hybrid",
            ranks,
            LAYOUT,
            CHUNK,
            HASHER.hash_algorithm_name,
            attn_desc=AttnWindowDesc(num_chunks_in_sw=[-1, 1]),
        )
    grpc_server = build_grpc_request_server(
        [cast(EngineModule, LookupModule(ctx))],
        MPServerConfig(host="127.0.0.1", port=0, grpc_server_mode="sync"),
    )
    grpc_server.start()
    client = RequestClientFactory.create(f"grpc://127.0.0.1:{grpc_server.bound_port}")
    yield client, storage
    client.close()
    grpc_server.close()
    storage.close()


@pytest.mark.parametrize("only_in_l2", [False, True])
@pytest.mark.parametrize(
    ("attention", "states", "start", "expected"),
    [
        pytest.param([(0, 1, 2)], [()], 0, (0, 3), id="no_state"),
        pytest.param([(0, 1, 2)], [(4,)], 0, (0, 3), id="state_past_the_shared_part"),
        pytest.param([(0, 1, 2, 3)], [(1,)], 0, (2, 4), id="partial_hit"),
        pytest.param([(0, 1, 2)], [(2,)], 0, (3, 0), id="state_at_the_end"),
        pytest.param([(0, 2, 3)], [()], 0, (0, 1), id="gap_in_attention"),
        pytest.param([()], [(0, 1)], 0, (0, 0), id="state_without_attention"),
        pytest.param([(2, 3)], [()], 2, (2, 4), id="after_an_engine_hit"),
        pytest.param([(0, 1, 2)] * 2, [(2,), ()], 0, (0, 3), id="rank_lacks_state"),
        pytest.param([(0, 1, 2), (0, 1)], [()] * 2, 0, (0, 2), id="rank_lacks_chunk"),
    ],
)
def test_reply_names_where_the_state_is_missing(
    server: tuple[RequestClient, StorageManager],
    attention: list[Chunks],
    states: list[Chunks],
    start: int,
    expected: tuple[int, int],
    only_in_l2: bool,
) -> None:
    """Each rank stores the listed chunks; expected is (hit, boundary) in chunks."""
    client, storage = server
    ranks = len(attention)
    hashes = HASHER.compute_chunk_hashes(TOKENS, end=len(TOKENS))
    keys = [
        ipc_key_to_object_keys(
            _key(ranks, rank=rank), hashes, [group], DEFAULT_SHARD_REPLICATION_DESC
        )[0][chunk]
        for group, stored in enumerate((attention, states))
        for rank in range(ranks)
        for chunk in stored[rank]
    ]
    storage.finish_write(keys, l1_owners_of(storage.reserve_write(keys, LAYOUT)))
    if only_in_l2:
        ((_, adapter),) = storage.l2_adapters()
        l2 = cast(MockL2Adapter, adapter)
        _wait_until(lambda: all(l2.debug_has_key(key) for key in keys))
        _wait_until(lambda: storage.delete_l1_keys(keys)[1] == 0)

    client.lookup(_key(ranks, start), 1).result(timeout=10)
    replies: list[PrefetchHit | None] = []

    def finished() -> bool:
        replies.append(client.query_prefetch_status("r").result(timeout=10))
        return replies[-1] is not None

    _wait_until(finished)
    hit = cast(PrefetchHit, replies[-1])
    assert (hit // CHUNK, hit.missing_state_boundary // CHUNK) == expected
