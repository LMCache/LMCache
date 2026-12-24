# SPDX-License-Identifier: Apache-2.0
"""Native PAGE aliases and sparse recurrent checkpoints share one safe endpoint.

Uses real group metadata, prefix hashes, the native bitmap fold, and the public
lookup handler. Only storage is an in-memory presence/lock double.
"""

# Standard
from collections import Counter
from dataclasses import replace
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import MagicMock

# Third Party
import pytest
import torch

# First Party
from lmcache.lmcache_native import Bitmap, EngineKVFormat
from lmcache.v1.common.custom_types import IPCCacheServerKey, PrefetchStatus
from lmcache.v1.common.group_view import EngineGroupInfo
from lmcache.v1.common.kv_format.contiguity import (
    attempt_permute_to_contiguous_view,
)
from lmcache.v1.common.kv_layer_groups import KVLayerGroupsManager
from lmcache.v1.common.token_hasher import TokenHasher
from lmcache.v1.distributed.api import (
    DEFAULT_SHARD_REPLICATION_DESC,
    MemoryLayoutDesc,
    ObjectKey,
    PrefetchHandle,
    ipc_key_to_object_keys,
)
from lmcache.v1.distributed.bitmap_ops.fold import fold_unfold_grouped
from lmcache.v1.multiprocess.engine_context import (
    LayoutDescRegistry,
    MPCacheServerContext,
)
from lmcache.v1.multiprocess.modules.lmcache_driven_transfer import all_null_chunk_masks
from lmcache.v1.multiprocess.modules.lookup import LookupModule
from lmcache.v1.multiprocess.recurrent_plan import earlier_checkpoint_keys
from lmcache.v1.multiprocess.session import SessionManager

CHUNK = 16
TOKENS = tuple(range(CHUNK * 8))


class _PresenceStorage:
    """Emulate completed L1 prefetches with real fold-selected read locks."""

    def __init__(self, present: set[ObjectKey]) -> None:
        self.present = present
        self.locked: Counter[ObjectKey] = Counter()
        self.found: dict[int, list[Bitmap]] = {}
        self.results: dict[int, list[Bitmap]] = {}
        self.requests: list[Any] = []

    def submit_prefetch_task(
        self,
        request: Any,
        external_request_id: str,
    ) -> PrefetchHandle:
        """Retain exactly the objects needed at the longest joint endpoint."""
        task_id = len(self.requests)
        self.requests.append(request)

        rows = request.key_groups
        presence_rows: list[Bitmap] = []
        for row in rows:
            presence = Bitmap(len(row.keys))
            for index, key in enumerate(row.keys):
                if key in self.present:
                    presence.set(index)
            presence_rows.append(presence)
        hit, retained_rows = fold_unfold_grouped(
            presence_rows,
            [row.sliding_window_size for row in rows],
        )
        self.found[task_id] = presence_rows
        self.results[task_id] = retained_rows
        for row, retained in zip(rows, retained_rows, strict=True):
            for index in retained.get_indices_list():
                self.locked[row.keys[index]] += row.num_kv_readers
        return PrefetchHandle(
            prefetch_request_id=task_id,
            external_request_id=external_request_id,
            total_requested_keys=sum(len(row.keys) for row in rows),
            submit_time=0.0,
        )

    def query_prefetch_status(self, handle: PrefetchHandle) -> Any:
        """Return the completed prefetch's retain mask; every hit is served
        from L1 in this double."""
        # First Party
        from lmcache.v1.distributed.api import PrefetchResult

        rows = self.results[handle.prefetch_request_id]
        return PrefetchResult(
            hit_cells=rows,
            found_cells=self.found[handle.prefetch_request_id],
            l1_hit_cells=[row.copy() for row in rows],
            l2_hit_cells=[Bitmap(len(row)) for row in rows],
        )

    def finish_read(
        self,
        keys: list[ObjectKey],
        read_locks: int,
        l1_owners: dict[ObjectKey, int] | None = None,
    ) -> None:
        """Release only locks actually acquired by a lookup."""
        for key in keys:
            assert self.locked[key] >= read_locks
            self.locked[key] -= read_locks


def _groups() -> KVLayerGroupsManager:
    # State aliases truncate each checkpoint to its payload; the row stride
    # still includes neighboring bytes in the checkpoint allocation.
    page = torch.empty(32, 1, 64, dtype=torch.uint8)
    state = torch.empty(8, 1, 128, dtype=torch.uint8)
    aliases = [
        page,
        state.as_strided((8, 1, 32), (128, 32, 1)),
        state.as_strided((8, 1, 48), (128, 48, 1), storage_offset=48),
    ]
    for alias in aliases:
        normalized = attempt_permute_to_contiguous_view(alias)
        assert not isinstance(normalized, list)
        assert normalized.data_ptr() == alias.data_ptr()
        assert normalized.shape == alias.shape
    manager = KVLayerGroupsManager(
        aliases,
        [EngineKVFormat.NL_X_NB_BS_HS] * 3,
        [
            EngineGroupInfo(0, (0,), tokens_per_block=4),
            EngineGroupInfo(
                1,
                (1,),
                tokens_per_block=CHUNK,
                sw_size_tokens=CHUNK,
                recurrent_state=True,
            ),
            EngineGroupInfo(
                2,
                (2,),
                tokens_per_block=CHUNK,
                sw_size_tokens=CHUNK,
                recurrent_state=True,
            ),
        ],
        lmcache_tokens_per_chunk=CHUNK,
        separate_object_groups=True,
    )
    assert manager.get_attn_desc().num_chunks_in_sw == [-1, 1]
    assert manager.get_attn_desc().group_kinds == ("attention", "recurrent")
    assert [g.shape_desc.block_stride_elems for g in manager.kernel_groups] == [
        64,
        128,
        128,
    ]
    return manager


def _key(world_size: int = 1, tokens: tuple[int, ...] = TOKENS) -> IPCCacheServerKey:
    return IPCCacheServerKey.from_token_ids(
        model_name="native-state",
        world_size=world_size,
        worker_id=None,
        token_ids=tokens,
        start=0,
        end=len(tokens),
        request_id="native-request",
    )


def _lookup(
    checkpoint_ends: list[list[int]],
    *,
    query_tokens: tuple[int, ...] = TOKENS,
    query_end: int | None = None,
    missing_page_chunk: int | None = None,
    full_chunks: int | None = None,
) -> tuple[int, _PresenceStorage, LookupModule, IPCCacheServerKey]:
    manager = _groups()
    hasher = TokenHasher(CHUNK)
    hashes = hasher.compute_chunk_hashes(list(TOKENS))
    world_size = len(checkpoint_ends)
    key = _key(world_size, query_tokens)
    if query_end is not None:
        key = replace(key, end=query_end)
    present: set[ObjectKey] = set()
    for rank, endpoints in enumerate(checkpoint_ends):
        worker_key = replace(key, worker_id=rank)
        per_group = ipc_key_to_object_keys(
            worker_key, hashes, [0, 1], DEFAULT_SHARD_REPLICATION_DESC
        )
        # Every native store contributes PAGE for its token range and only
        # one STATE object at its endpoint, exactly as the ATOM worker emits.
        for ordinal, endpoint in enumerate(endpoints):
            masks = all_null_chunk_masks(
                [
                    list(range(endpoint * 4)),
                    [-1] * (endpoint - 1) + [ordinal],
                    [-1] * (endpoint - 1) + [ordinal],
                ],
                manager.object_groups,
                [4, 1, 1],
                endpoint,
                -1,
            )
            for group_id, mask in enumerate(masks):
                present.update(
                    key
                    for key, skipped in zip(per_group[group_id], mask, strict=False)
                    if not skipped
                )
        # PAGE may advance beyond the latest available native checkpoint.
        present.update(per_group[0])
        if missing_page_chunk is not None:
            present.discard(per_group[0][missing_page_chunk])

    registry = LayoutDescRegistry()
    layouts = {
        gid: MemoryLayoutDesc(
            shapes=[
                torch.Size(
                    (
                        manager.get_slots_per_chunk_in_sw(kg),
                        manager.kernel_groups[kg].hidden_dim_size,
                    )
                )
                for kg in group.kernel_group_indices
            ],
            dtypes=[torch.uint8] * len(group.kernel_group_indices),
        )
        for gid, group in enumerate(manager.object_groups)
    }
    registry.register(
        "native-state",
        world_size,
        layouts[0],
        chunk_size=CHUNK,
        hash_algorithm="blake3",
        attn_desc=manager.get_attn_desc(),
        group_layout_descs=layouts,
    )
    storage = _PresenceStorage(present)
    ctx = SimpleNamespace(
        get_read_owners=lambda request_id: None,
        storage_manager=storage,
        default_token_hasher=hasher,
        layout_desc_registry=registry,
        session_manager=SessionManager(hasher, cleanup_interval=None),
        event_bus=MagicMock(),
        default_chunk_size=CHUNK,
    )
    ctx.event_bus.has_subscribers.return_value = False
    module = LookupModule(cast(MPCacheServerContext, ctx))
    module.lookup(key, tp_size=world_size)
    status = module.query_prefetch_status(key.request_id)
    if full_chunks is not None:
        assert status.full_hit_tokens == full_chunks * CHUNK
    hit_tokens = status.restorable_hit_tokens
    assert hit_tokens is not None and hit_tokens % CHUNK == 0
    return hit_tokens // CHUNK, storage, module, key


@pytest.mark.parametrize(
    ("endpoints", "missing_page", "expected"),
    [
        ([[2, 5]], None, 5),
        ([[]], None, 0),
        ([[2, 5]], 3, 2),
        ([[2, 5], [2]], None, 2),
        ([[2, 5], [2, 5]], None, 5),
    ],
)
def test_sparse_state_selects_latest_joint_endpoint(
    endpoints: list[list[int]],
    missing_page: int | None,
    expected: int,
) -> None:
    hit, storage, module, key = _lookup(endpoints, missing_page_chunk=missing_page)
    assert hit == expected
    state_keys = [
        k for k, count in storage.locked.items() if count and k.object_group_id == 1
    ]
    assert len(state_keys) == (len(endpoints) if expected else 0)
    if expected:
        expected_hash = module.context.default_token_hasher.compute_chunk_hashes(
            list(TOKENS)
        )[expected - 1]
        assert {k.chunk_hash for k in state_keys} == {expected_hash}
    module.free_lookup_locks(key, tp_size=len(endpoints))
    assert not +storage.locked


def test_endpoint_limit_bounds_sparse_checkpoint_lookup() -> None:
    hit, storage, module, key = _lookup([[2, 5]], query_end=4 * CHUNK)
    assert hit == 2
    module.free_lookup_locks(key, tp_size=1)
    assert not +storage.locked


def test_history_plan_uses_all_ranks_and_preserves_primary_endpoint() -> None:
    key = replace(_key(world_size=2), end=3 * CHUNK)
    context = MagicMock(spec=MPCacheServerContext)
    registration = context.layout_desc_registry.require_registration.return_value
    registration.chunk_size = CHUNK
    registration.token_hasher = TokenHasher(CHUNK)
    registration.attn_desc = _groups().get_attn_desc()
    rows = [
        [ObjectKey(bytes([index]), "native-state", rank, 1) for index in range(3)]
        for rank in range(2)
    ]
    context.resolve_obj_keys.side_effect = [[rows[0]], [rows[1]]]

    groups, candidates = earlier_checkpoint_keys(context, key, {CHUNK})

    assert groups == [1]
    assert candidates == {2 * CHUNK: (rows[0][1], rows[1][1])}
    for rank, call in enumerate(context.resolve_obj_keys.call_args_list):
        assert call.args == (
            replace(key, worker_id=rank),
            groups,
            registration.token_hasher,
        )


def test_leaving_last_prompt_token_uncached_uses_previous_checkpoint() -> None:
    hit, _storage, _module, _key_value = _lookup(
        [[2, 5]], query_tokens=TOKENS[: 5 * CHUNK - 1]
    )
    assert hit == 2


@pytest.mark.parametrize(
    ("endpoints", "missing_page", "joint_chunks", "full_chunks"),
    [
        ([[2, 5], [2]], None, 2, 8),
        ([[]], None, 0, 8),
        ([[2, 5]], 3, 2, 3),
    ],
)
def test_full_hint_keeps_read_locks_at_joint_endpoint(
    endpoints, missing_page, joint_chunks, full_chunks
):
    hit, storage, module, key = _lookup(
        endpoints, missing_page_chunk=missing_page, full_chunks=full_chunks
    )
    assert hit == joint_chunks
    full_locks = sum(
        count for k, count in storage.locked.items() if k.object_group_id == 0
    )
    assert full_locks == len(endpoints) * joint_chunks
    module.free_lookup_locks(key, tp_size=len(endpoints))
    assert not +storage.locked


@pytest.mark.parametrize(
    "hit",
    [
        PrefetchStatus(),
        PrefetchStatus(0),
        PrefetchStatus(0, 128),
        PrefetchStatus(32, 128),
    ],
)
def test_prefetch_hit_grpc_preserves_pending_and_full_only_results(hit):
    # First Party
    from lmcache.v1.transport.grpc import proto_codec
    from lmcache.v1.transport.grpc._proto_gen.cache_server.client import (
        lookup_service_pb2,
    )

    response = lookup_service_pb2.QueryPrefetchStatusResponse
    encode = proto_codec.compile_response_encoder_for_type(response, PrefetchStatus)
    decode = proto_codec.compile_response_decoder_for_type(response, PrefetchStatus)
    assert decode(response.FromString(encode(hit).SerializeToString())) == hit

    # The wait response has the same field layout as the old polling response.
    legacy_response = lookup_service_pb2.WaitPrefetchStatusResponse
    old_client_reply = legacy_response.FromString(encode(hit).SerializeToString())
    assert old_client_reply.HasField("chunk_count") == (
        hit.restorable_hit_tokens is not None
    )
    old_server_reply = legacy_response()
    if hit.restorable_hit_tokens is not None:
        assert old_client_reply.chunk_count == hit.restorable_hit_tokens
        old_server_reply.chunk_count = hit.restorable_hit_tokens
    assert decode(response.FromString(old_server_reply.SerializeToString())) == (
        PrefetchStatus(hit.restorable_hit_tokens)
    )
