# SPDX-License-Identifier: Apache-2.0
"""The node's token-addressed warm prefetch.

A prefetch arrives as tokens -- the coordinator forwards them rather than
keys -- so the node resolves them itself, and it is the only place that
knows every object group's layout and attention window. These cases pin
that it resolves all of them, the way the lookup path does, and that a
model it cannot resolve for is reported as unavailable rather than as a
bad request.
"""

# Standard
from collections.abc import Callable
from dataclasses import dataclass, field
import time

# Third Party
import pytest
import torch

# First Party
from lmcache.v1.common.attn_window import AttnWindowDesc
from lmcache.v1.common.token_hasher import TokenHasher
from lmcache.v1.distributed.api import (
    MemoryLayoutDesc,
    ObjectKey,
    Tier,
)
from lmcache.v1.distributed.config import (
    EvictionConfig,
    L1ManagerConfig,
    L1MemoryManagerConfig,
    StorageManagerConfig,
)
from lmcache.v1.distributed.l2_adapters.config import L2AdaptersConfig
from lmcache.v1.distributed.l2_adapters.mock_l2_adapter import MockL2AdapterConfig
from lmcache.v1.distributed.storage_manager import StorageManager
from lmcache.v1.multiprocess.cache_control import key_resolver
from lmcache.v1.multiprocess.cache_control.errors import (
    InvalidRequest,
    Unavailable,
)
from lmcache.v1.multiprocess.cache_control.prefetch_service import PrefetchService
from lmcache.v1.multiprocess.engine_context import LayoutDescRegistry

CHUNK_SIZE = 4
CHUNKS = 2
TOKENS = list(range(CHUNKS * CHUNK_SIZE))


class _Handle:
    def __init__(self, total: int) -> None:
        self.total_requested_keys = total


@dataclass
class _StorageManager:
    """Records what a prefetch asked for; nothing is loaded."""

    rows: list = field(default_factory=list)

    def submit_prefetch_task(self, spec):
        self.rows = list(spec.key_groups)
        return _Handle(sum(len(row.keys) for row in self.rows))


class _Registry(LayoutDescRegistry):
    def __init__(self, layouts: dict[int, MemoryLayoutDesc], windows: AttnWindowDesc):
        super().__init__()
        self.register(
            "m",
            windows.world_size,
            layouts[0],
            CHUNK_SIZE,
            "blake3",
            attn_desc=windows,
            group_layout_descs=layouts,
        )


@dataclass
class _Context:
    layout_desc_registry: LayoutDescRegistry


@dataclass
class _Engine:
    context: _Context
    storage_manager: _StorageManager


def _layout(width: int) -> MemoryLayoutDesc:
    return MemoryLayoutDesc(shapes=[torch.Size([width])], dtypes=[torch.float16])


def _service(registry: LayoutDescRegistry) -> tuple[PrefetchService, _StorageManager]:
    storage = _StorageManager()
    engine = _Engine(context=_Context(registry), storage_manager=storage)
    return PrefetchService(engine), storage


def _submit(service: PrefetchService, tokens=TOKENS, world_size: int = 2):
    return service.submit("m", world_size, tokens, "alice", Tier.L2, Tier.L1)


def test_a_prefetch_warms_every_object_group():
    """Each chunk is stored once per group, so a warm that reached group 0
    alone would load part of every chunk and report success. The rows the
    storage manager receives cover every group, with that group's own
    layout, on every rank."""
    layouts = {0: _layout(8), 1: _layout(16), 2: _layout(32)}
    windows = AttnWindowDesc(num_chunks_in_sw=[-1, 3, 1], world_size=2)
    service, storage = _service(_Registry(layouts, windows))

    reply = _submit(service)

    assert reply["chunks"] == CHUNKS
    assert reply["status"] == "submitted"
    assert [row.object_group_id for row in storage.rows] == [0, 0, 1, 1, 2, 2]
    assert [row.sliding_window_size for row in storage.rows] == [-1, -1, 3, 3, 1, 1]
    for row in storage.rows:
        assert row.layout_desc == layouts[row.object_group_id]
        assert len(row.keys) == CHUNKS
        assert {key.object_group_id for key in row.keys} == {row.object_group_id}
    total = sum(len(row.keys) for row in storage.rows)
    assert total == CHUNKS * 2 * len(layouts)  # chunks * ranks * groups


def _real_storage_manager() -> StorageManager:
    return StorageManager(
        StorageManagerConfig(
            l1_manager_config=L1ManagerConfig(
                memory_config=L1MemoryManagerConfig(
                    size_in_bytes=8 * 1024 * 1024, use_lazy=False
                ),
            ),
            eviction_config=EvictionConfig(eviction_policy="LRU"),
            l2_adapter_config=L2AdaptersConfig(
                adapters=[MockL2AdapterConfig(max_size_gb=0.01, mock_bandwidth_gb=10.0)]
            ),
        )
    )


def _wait_for(predicate: Callable[[], bool], timeout: float = 10.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.02)
    return False


def test_a_prefetch_of_a_windowed_model_loads_the_chunks_its_lookup_needs():
    """The full fetch refuses windowed rows, so the warm uses a prefix fetch:
    every chunk of the full-attention group, and only the last chunk of a
    group with a one-chunk window. A warm pins nothing, so each loaded chunk
    is evictable."""
    layouts = {0: _layout(8), 1: _layout(8)}
    registry = _Registry(layouts, AttnWindowDesc(num_chunks_in_sw=[-1, 1]))
    planner, recorded = _service(registry)
    _submit(planner, world_size=1)

    sm = _real_storage_manager()
    try:
        keys = [key for row in recorded.rows for key in row.keys]
        written, owners = sm.reserve_write(keys, layouts[0])
        sm.finish_write(list(written), owners)
        _, adapter = sm.l2_adapters()[0]
        assert _wait_for(
            lambda: all(
                adapter.debug_has_key(key) and sm.l1_managers()[0].is_key_evictable(key)
                for key in keys
            )
        )
        sm.clear()

        service = PrefetchService(
            _Engine(context=_Context(registry), storage_manager=sm)
        )
        request_id = _submit(service, world_size=1)["request_id"]
        replies = []
        assert _wait_for(
            lambda: replies.append(service.status(request_id))
            or replies[-1]["status"] == "completed"
        )

        assert replies[-1]["found_keys"] == CHUNKS + 1
        assert replies[-1]["total_keys"] == CHUNKS * len(layouts)
        l1 = sm.l1_managers()[0]
        assert [l1.is_key_evictable(key) for key in keys] == [True, True, False, True]
    finally:
        sm.close()


def test_a_registered_group_without_a_layout_is_a_bad_request():
    windows = AttnWindowDesc(num_chunks_in_sw=[-1, 3], world_size=2)
    service, _ = _service(_Registry({0: _layout(8)}, windows))

    with pytest.raises(InvalidRequest):
        _submit(service)


def test_a_model_without_separate_groups_still_warms_its_one_group():
    """The ordinary case is one group; it must come out exactly as before."""
    windows = AttnWindowDesc(num_chunks_in_sw=[-1], world_size=2)
    service, storage = _service(_Registry({0: _layout(8)}, windows))

    _submit(service)

    assert [row.object_group_id for row in storage.rows] == [0, 0]


def test_explicit_engine_overrides_legacy_layout_for_one_request() -> None:
    registry = LayoutDescRegistry()
    legacy, selected = _layout(8), _layout(16)
    registry.register("m", 2, legacy, CHUNK_SIZE, "blake3")
    registry.register("m", 2, selected, len(TOKENS), "blake3", engine_id="b")
    service, storage = _service(registry)

    reply = service.submit("m", 2, TOKENS, "alice", Tier.L2, Tier.L1, engine_id="b")
    assert reply["chunks"] == 1
    assert [row.layout_desc for row in storage.rows] == [selected, selected]

    assert _submit(service)["chunks"] == CHUNKS
    assert [row.layout_desc for row in storage.rows] == [legacy, legacy]


def test_a_model_not_registered_here_is_unavailable():
    service, _ = _service(LayoutDescRegistry())

    with pytest.raises(Unavailable, match="no layout registered"):
        _submit(service)


def test_a_sequence_past_the_token_cap_is_still_a_bad_request(monkeypatch):
    monkeypatch.setattr(key_resolver, "MAX_TOKEN_IDS", 4)
    windows = AttnWindowDesc(num_chunks_in_sw=[-1], world_size=1)
    service, _ = _service(_Registry({0: _layout(8)}, windows))

    with pytest.raises(InvalidRequest, match="too many token_ids"):
        _submit(service, world_size=1)


def _chunk_keys(chunk: int, world_size: int = 2, salt: str = "alice") -> list:
    """Every rank's group-0 key for one chunk of ``TOKENS``, as a caller
    holding keys (from the directory, say) would name it."""
    keys, _ = key_resolver.resolve_chunk_object_keys(
        key_resolver.hash_token_ids(
            TokenHasher(chunk_size=CHUNK_SIZE, hash_algorithm="blake3"), TOKENS
        ),
        "m",
        world_size,
        salt,
    )
    return keys[chunk * world_size : (chunk + 1) * world_size]


def test_a_prefetch_by_key_warms_that_chunk_in_every_group_and_rank():
    """Keys name chunks: the named mid-prompt chunk is warmed in every
    object group and rank, whichever rank's key named it, and with no
    sliding window -- named chunks are not a contiguous prefix, and the
    full fetch refuses windowed rows."""
    layouts = {0: _layout(8), 1: _layout(16), 2: _layout(32)}
    windows = AttnWindowDesc(num_chunks_in_sw=[-1, 3, 1], world_size=2)
    service, storage = _service(_Registry(layouts, windows))
    second_chunk = _chunk_keys(1)

    reply = service.submit_keys(second_chunk, Tier.L2, Tier.L1)

    assert reply["chunks"] == 1
    assert reply["status"] == "submitted"
    assert [row.object_group_id for row in storage.rows] == [0, 0, 1, 1, 2, 2]
    assert {row.sliding_window_size for row in storage.rows} == {-1}
    assert {key.chunk_hash for row in storage.rows for key in row.keys} == {
        second_chunk[0].chunk_hash
    }
    for row in storage.rows:
        assert row.layout_desc == layouts[row.object_group_id]
        assert len(row.keys) == 1


def test_a_prefetch_by_keys_of_different_tenants_is_a_bad_request():
    """One prefetch warms one model's content for one tenant; keys that
    disagree on identity cannot share its layout lookup."""
    windows = AttnWindowDesc(num_chunks_in_sw=[-1], world_size=2)
    service, storage = _service(_Registry({0: _layout(8)}, windows))
    mixed = [_chunk_keys(0, salt="alice")[0], _chunk_keys(1, salt="bob")[0]]

    with pytest.raises(InvalidRequest, match="same model"):
        service.submit_keys(mixed, Tier.L2, Tier.L1)
    assert storage.rows == []


def test_a_prefetch_by_a_key_with_no_world_size_is_a_bad_request():
    """A ``kv_rank`` that packs no world size (``0``) is the caller's error,
    not a missing layout."""
    windows = AttnWindowDesc(num_chunks_in_sw=[-1], world_size=1)
    service, storage = _service(_Registry({0: _layout(8)}, windows))
    key = _chunk_keys(0)[0]
    malformed = ObjectKey(
        chunk_hash=key.chunk_hash, model_name=key.model_name, kv_rank=0
    )

    with pytest.raises(InvalidRequest, match="world size"):
        service.submit_keys([malformed], Tier.L2, Tier.L1)
    assert storage.rows == []
