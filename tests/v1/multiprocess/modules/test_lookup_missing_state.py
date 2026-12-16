# SPDX-License-Identifier: Apache-2.0
"""QUERY_PREFETCH_STATUS reports where a hybrid model lacks a recurrent state.

A hybrid prefix is servable only where its attention data and a recurrent
state are both stored. These tests store a chosen set of objects in a real
storage manager (L1 over a mock L2) and read the reply through a real gRPC
server.
"""

# Standard
from collections.abc import Iterator
from dataclasses import dataclass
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
    ObjectKey,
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
NUM_CHUNKS = 5
TOKENS = list(range(NUM_CHUNKS * CHUNK))
LAYOUT = MemoryLayoutDesc(shapes=[torch.Size([CHUNK, 1, 8])], dtypes=[torch.uint8])
HYBRID = "hybrid"
DENSE = "dense"
TWO_RANKS = "hybrid-two-ranks"
WORLD_SIZE = {HYBRID: 1, DENSE: 1, TWO_RANKS: 2}
ATTENTION, STATE = 0, 1


def _key(model: str, start: int = 0, worker_id: int | None = None) -> IPCCacheServerKey:
    return IPCCacheServerKey(
        model_name=model,
        world_size=WORLD_SIZE[model],
        worker_id=worker_id,
        token_bytes=pack_token_ids(TOKENS),
        start=start,
        end=len(TOKENS),
        request_id="r",
    )


@dataclass
class _Server:
    """A running lookup server and the storage behind it."""

    client: RequestClient
    storage: StorageManager
    hasher: TokenHasher

    def store(
        self, model: str, group: int, chunks: tuple[int, ...], rank: int = 0
    ) -> list[ObjectKey]:
        """Store one rank's objects of a group for the given chunk indices."""
        rows = ipc_key_to_object_keys(
            _key(model, worker_id=rank),
            self.hasher.compute_chunk_hashes(TOKENS, end=len(TOKENS)),
            [group],
            DEFAULT_SHARD_REPLICATION_DESC,
        )
        keys = [rows[0][chunk] for chunk in chunks]
        reserved = self.storage.reserve_write(keys, LAYOUT)
        assert set(reserved) == set(keys)
        self.storage.finish_write(keys, l1_owners_of(reserved))
        return keys

    def move_to_l2(self, keys: list[ObjectKey]) -> None:
        """Wait until L2 holds the keys, then drop them from L1."""
        ((_, adapter),) = self.storage.l2_adapters()
        l2 = cast(MockL2Adapter, adapter)
        deadline = time.monotonic() + 10
        while not all(l2.debug_has_key(key) for key in keys):
            assert time.monotonic() < deadline, "the keys did not reach L2"
            time.sleep(0.01)
        while self.storage.delete_l1_keys(keys)[1]:
            assert time.monotonic() < deadline, "the keys stayed locked in L1"
            time.sleep(0.01)

    def lookup(self, model: str, start: int = 0) -> PrefetchHit:
        """Look the prompt up and poll until the server is done."""
        self.client.lookup(_key(model, start), 1).result(timeout=10)
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline:
            status = self.client.query_prefetch_status("r").result(timeout=10)
            if status is not None:
                return status
            time.sleep(0.01)
        raise AssertionError("the prefetch did not finish")


@pytest.fixture
def server() -> Iterator[_Server]:
    """Serve a hybrid (attention + recurrent) and an attention-only model."""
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
    hasher = TokenHasher(chunk_size=CHUNK)
    ctx = mock.Mock()
    ctx.default_chunk_size = CHUNK
    ctx.storage_manager = storage
    ctx.default_token_hasher = hasher
    ctx.session_manager = SessionManager(hasher, cleanup_interval=None)
    ctx.get_read_owners.return_value = None
    ctx.event_bus.has_subscribers.return_value = False
    ctx.stores_unfull_chunks = False
    ctx.layout_desc_registry = LayoutDescRegistry()
    for model, windows in (
        (HYBRID, [-1, 1]),
        (DENSE, [-1]),
        (TWO_RANKS, [-1, 1]),
    ):
        ctx.layout_desc_registry.register(
            model,
            WORLD_SIZE[model],
            LAYOUT,
            CHUNK,
            hasher.hash_algorithm_name,
            attn_desc=AttnWindowDesc(num_chunks_in_sw=windows),
        )
    grpc_server = build_grpc_request_server(
        [cast(EngineModule, LookupModule(ctx))],
        MPServerConfig(host="127.0.0.1", port=0, grpc_server_mode="sync"),
    )
    grpc_server.start()
    client = RequestClientFactory.create(f"grpc://127.0.0.1:{grpc_server.bound_port}")
    try:
        yield _Server(client, storage, hasher)
    finally:
        client.close()
        grpc_server.close()
        storage.close()


@pytest.mark.parametrize(
    ("attention", "states", "start", "expected"),
    [
        pytest.param((), (), 0, (0, 0), id="nothing_stored"),
        pytest.param((0, 1, 2), (), 0, (0, 3), id="no_state"),
        # The earlier prompt's only state covers its own text, so this prompt
        # does not find it.
        pytest.param((0, 1, 2), (4,), 0, (0, 3), id="state_past_the_shared_part"),
        pytest.param((0, 1, 2, 3), (1,), 0, (2, 4), id="partial_hit"),
        pytest.param((0, 1, 2), (2,), 0, (3, 0), id="state_at_the_end"),
        pytest.param((0, 2, 3), (), 0, (0, 1), id="gap_in_attention"),
        pytest.param((), (0, 1), 0, (0, 0), id="state_without_attention"),
        # The engine holds the first two chunks and looks up the rest.
        pytest.param((2, 3), (), 2, (2, 4), id="after_engine_hit"),
        pytest.param((), (), 2, (2, 0), id="nothing_after_engine_hit"),
    ],
)
def test_hybrid_reply_tells_the_hit_from_the_attention_data(
    server: _Server,
    attention: tuple[int, ...],
    states: tuple[int, ...],
    start: int,
    expected: tuple[int, int],
) -> None:
    server.store(HYBRID, ATTENTION, attention)
    server.store(HYBRID, STATE, states)

    hit = server.lookup(HYBRID, start=start * CHUNK)

    assert (hit // CHUNK, hit.missing_state_boundary // CHUNK) == expected


def test_attention_only_model_lacks_no_state(server: _Server) -> None:
    server.store(DENSE, ATTENTION, (0, 1, 2))

    hit = server.lookup(DENSE)

    assert (hit, hit.missing_state_boundary) == (3 * CHUNK, 0)


def test_saving_the_missing_state_makes_the_shared_prefix_a_hit(
    server: _Server,
) -> None:
    """The reply names the point where one more state is enough."""
    server.store(HYBRID, ATTENTION, (0, 1, 2))
    missing = server.lookup(HYBRID).missing_state_boundary

    server.store(HYBRID, STATE, (missing // CHUNK - 1,))

    assert server.lookup(HYBRID) == missing


@pytest.mark.parametrize(
    ("states", "expected"),
    [
        pytest.param((), (0, 3), id="no_state"),
        pytest.param((2,), (3, 0), id="state_at_the_end"),
    ],
)
def test_data_held_only_in_l2_counts(
    server: _Server, states: tuple[int, ...], expected: tuple[int, int]
) -> None:
    """After L1 eviction the reply is the same as before it."""
    keys = server.store(HYBRID, ATTENTION, (0, 1, 2))
    keys += server.store(HYBRID, STATE, states)
    server.move_to_l2(keys)

    hit = server.lookup(HYBRID)

    assert (hit // CHUNK, hit.missing_state_boundary // CHUNK) == expected


@pytest.mark.parametrize(
    ("attention", "states", "expected"),
    [
        pytest.param(((0, 1, 2), (0, 1, 2)), ((2,), (2,)), (3, 0), id="complete"),
        pytest.param(((0, 1, 2), (0, 1, 2)), ((2,), ()), (0, 3), id="state_missing"),
        pytest.param(((0, 1, 2), (0, 1)), ((), ()), (0, 2), id="attention_missing"),
    ],
)
def test_every_rank_must_hold_its_shard(
    server: _Server,
    attention: tuple[tuple[int, ...], ...],
    states: tuple[tuple[int, ...], ...],
    expected: tuple[int, int],
) -> None:
    for rank in range(WORLD_SIZE[TWO_RANKS]):
        server.store(TWO_RANKS, ATTENTION, attention[rank], rank)
        server.store(TWO_RANKS, STATE, states[rank], rank)

    hit = server.lookup(TWO_RANKS)

    assert (hit // CHUNK, hit.missing_state_boundary // CHUNK) == expected
