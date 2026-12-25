# SPDX-License-Identifier: Apache-2.0
"""Tests for unfull-chunk keys, lookup and lock release.

The lookup tests run the ``LookupModule`` handlers against a real L1-only
``StorageManager`` and real sessions; only the layout registry and the event
bus are mocked.
"""

# Standard
from dataclasses import replace
from types import SimpleNamespace
from typing import Any, Callable, Literal, cast
from unittest import mock
import time

# Third Party
import msgspec
import pytest
import torch

# First Party
from lmcache.v1.common.custom_types import IPCCacheServerKey, PrefetchStatus
from lmcache.v1.common.token_codec import pack_token_ids
from lmcache.v1.common.token_hasher import TokenHasher
from lmcache.v1.distributed.api import (
    CHUNK_SIZE_TAG,
    DEFAULT_SHARD_REPLICATION_DESC,
    REPLACES_UNFULL_CHUNK_ATTRIBUTE,
    UNFULL_CHUNK_ATTRIBUTE,
    L1ManagerId,
    MemoryLayoutDesc,
    ObjectKey,
    ipc_key_to_object_keys,
    is_l1_only,
    is_unfull_chunk,
)
from lmcache.v1.distributed.config import (
    UNFULL_CHUNK_L1_TAG,
    EvictionConfig,
    L1ManagerConfig,
    L1MemoryManagerConfig,
    StorageManagerConfig,
)
from lmcache.v1.distributed.error import L1Error
from lmcache.v1.distributed.internal_api import L1ManagerInterface
from lmcache.v1.distributed.l2_adapters.config import L2AdaptersConfig
from lmcache.v1.distributed.l2_adapters.mock_l2_adapter import (
    MockL2Adapter,
    MockL2AdapterConfig,
)
from lmcache.v1.distributed.storage_manager import StorageManager
from lmcache.v1.mp_observability.event import EventType
from lmcache.v1.multiprocess import object_group_transfer
from lmcache.v1.multiprocess.engine_context import (
    LayoutDescRegistry,
    MPCacheServerContext,
)
from lmcache.v1.multiprocess.modules.lookup import LookupModule
from lmcache.v1.multiprocess.object_group_transfer import (
    DeferredBlockIds,
    get_unfull_chunk_layout_desc,
    get_unfull_chunk_staging_buffer,
    split_unfull_chunk_block_ids,
    transfer_unfull_chunk,
    trim_unfull_chunk_block_ids,
)
from lmcache.v1.multiprocess.object_group_transfer.dma_context import DMAContext
from lmcache.v1.multiprocess.object_group_transfer.gpu_dma import GpuDmaContext
from lmcache.v1.multiprocess.object_group_transfer.nic_dma import NicDmaContext
from lmcache.v1.multiprocess.object_group_transfer.nvme_dma import NvmeDmaContext
from lmcache.v1.multiprocess.session import SessionManager
from lmcache.v1.platform import torch_ops
from lmcache.v1.platform.base.cache_context import BaseCacheContext
from tests.v1.distributed.utils import l1_managers_of, record_l1_managers
from tests.v1.multiprocess.dma_test_utils import (
    attach_dma_contexts,
    l1_memory_tags_of,
)
import lmcache.lmcache_native as lmcache_native

CHUNK_SIZE = 16
MODEL = "model"
LAYOUT = MemoryLayoutDesc(shapes=[torch.Size([CHUNK_SIZE, 1, 8])], dtypes=[torch.uint8])
UNFULL_CHUNK_L1_SIZE = 16 * 1024 * 1024


def test_unfull_chunk_key_differs_from_the_full_chunk_it_starts():
    hasher = TokenHasher(chunk_size=4)
    session = SessionManager(hasher, cleanup_interval=None).get_or_create("req")
    session.set_tokens(pack_token_ids(range(8)))

    full_chunk = session.get_hashes(4, 8)[0]

    assert session.get_unfull_chunk_hash(7) != full_chunk
    assert session.get_unfull_chunk_hash(7) != session.get_unfull_chunk_hash(6)


def test_session_unfull_chunk_hash_chains_from_full_chunks():
    hasher = TokenHasher(chunk_size=4)
    session = SessionManager(hasher, cleanup_interval=None).get_or_create("req")
    tokens = list(range(10))
    session.set_tokens(pack_token_ids(tokens))

    expected = hasher.hash_tokens(
        tokens[8:10], hasher.hash_tokens(tokens[4:8], hasher.hash_tokens(tokens[:4]))
    )
    assert session.get_unfull_chunk_hash(10) == expected
    assert session.get_unfull_chunk_hash(3) == hasher.hash_tokens(tokens[:3])
    with pytest.raises(ValueError, match="multiple"):
        session.get_unfull_chunk_hash(8)
    with pytest.raises(ValueError, match="exceeds"):
        session.get_unfull_chunk_hash(11)


def test_key_has_unfull_chunk_only_with_an_unaligned_end():
    def key(end: int) -> IPCCacheServerKey:
        return IPCCacheServerKey(
            model_name=MODEL,
            world_size=1,
            worker_id=None,
            token_bytes=pack_token_ids(range(40)),
            start=0,
            end=end,
            request_id="req",
        )

    assert key(35).has_unfull_chunk(CHUNK_SIZE)
    assert not key(32).has_unfull_chunk(CHUNK_SIZE)


def test_unfull_chunk_key_is_namespaced_by_registered_chunk_size():
    ipc_key = _key(list(range(CHUNK_SIZE)), 0, CHUNK_SIZE, "writer")
    chunk_hash = b"same-content-hash"

    full_key = ipc_key_to_object_keys(
        ipc_key,
        [chunk_hash],
        [0],
        DEFAULT_SHARD_REPLICATION_DESC,
    )[0][0]
    unfull_16 = ipc_key_to_object_keys(
        ipc_key,
        [chunk_hash],
        [0],
        DEFAULT_SHARD_REPLICATION_DESC,
        chunk_size=16,
    )[0][0]
    unfull_32 = ipc_key_to_object_keys(
        ipc_key,
        [chunk_hash],
        [0],
        DEFAULT_SHARD_REPLICATION_DESC,
        chunk_size=32,
    )[0][0]

    assert not full_key.identity.tags
    assert unfull_16.identity.tags[CHUNK_SIZE_TAG] == "16"
    assert unfull_32.identity.tags[CHUNK_SIZE_TAG] == "32"
    assert len({full_key, unfull_16, unfull_32}) == 3

    pretagged_key = replace(
        ipc_key, request_configs={"lmcache.tag.chunk_size": "configured"}
    )
    with pytest.raises(ValueError, match="chunk_size.*reserved"):
        ipc_key_to_object_keys(
            pretagged_key,
            [chunk_hash],
            [0],
            DEFAULT_SHARD_REPLICATION_DESC,
            chunk_size=16,
        )


def _resolving_context() -> MPCacheServerContext:
    """A server context that resolves keys of ``MODEL``; its storage manager
    is a mock."""
    with (
        mock.patch("lmcache.v1.multiprocess.engine_context.StorageManager"),
        mock.patch("lmcache.v1.multiprocess.engine_context.get_event_bus"),
    ):
        ctx = MPCacheServerContext(mock.MagicMock(), chunk_size=CHUNK_SIZE)
    ctx.layout_desc_registry.register(
        MODEL,
        1,
        LAYOUT,
        chunk_size=CHUNK_SIZE,
        hash_algorithm=ctx.hash_algorithm_name,
    )
    return ctx


@pytest.mark.parametrize(
    ("store_policy", "eviction_policy", "unfull_chunk_l1_size", "stores"),
    [
        ("default", "LRU", UNFULL_CHUNK_L1_SIZE, True),
        ("p2p", "LRU", UNFULL_CHUNK_L1_SIZE, True),
        ("skip_l1", "noop", UNFULL_CHUNK_L1_SIZE, True),
        ("default", "LRU", 0, False),
    ],
)
def test_server_stores_unfull_chunks_only_with_an_unfull_chunk_l1(
    store_policy: str,
    eviction_policy: Literal["LRU", "noop"],
    unfull_chunk_l1_size: int,
    stores: bool,
):
    """Tails live only in the unfull-chunk L1, which frees them itself, so
    the store and eviction policies do not matter; without that L1 no tail
    is stored."""
    config = StorageManagerConfig(
        l1_manager_config=L1ManagerConfig(
            memory_config=L1MemoryManagerConfig(
                size_in_bytes=16 * 1024 * 1024, use_lazy=False
            ),
        ),
        eviction_config=EvictionConfig(eviction_policy=eviction_policy),
        l2_adapter_config=L2AdaptersConfig(adapters=[]),
        store_policy=store_policy,
        unfull_chunk_l1_size_in_bytes=unfull_chunk_l1_size,
    )
    with mock.patch("lmcache.v1.multiprocess.engine_context.get_event_bus"):
        ctx = MPCacheServerContext(config, chunk_size=CHUNK_SIZE)
    try:
        assert ctx.stores_unfull_chunks is stores
    finally:
        ctx.close()


def _store_key(tokens: list[int]) -> IPCCacheServerKey:
    return IPCCacheServerKey(
        model_name=MODEL,
        world_size=1,
        worker_id=0,
        token_bytes=pack_token_ids(tokens),
        start=0,
        end=len(tokens),
        request_id="store",
    )


def test_server_resolves_full_chunk_keys_and_the_tail_key_of_an_unaligned_key():
    """A STORE or RETRIEVE key ending inside a chunk resolves to the full
    chunks below its end, plus the tail's key on its own. Only the tail's key
    carries the unfull-chunk mark, which leaves its identity unchanged."""
    ctx = _resolving_context()
    hasher = ctx.layout_desc_registry.get_token_hasher(MODEL, 1)
    tokens = list(range(2 * CHUNK_SIZE + 5))
    key = _store_key(tokens)

    full_keys = ctx.resolve_obj_keys(key, [0], hasher)
    unfull_keys = ctx.resolve_unfull_chunk_obj_keys(key, [0], hasher)
    assert full_keys == [_chunk_keys(hasher, tokens, 2)]
    assert unfull_keys == _unfull_keys(hasher, tokens, len(tokens))
    assert all(is_unfull_chunk(k) and is_l1_only(k) for k in unfull_keys)
    assert not any(is_unfull_chunk(k) or is_l1_only(k) for k in full_keys[0])


def _resident(l1_manager: L1ManagerInterface, keys: list[ObjectKey]) -> list[bool]:
    """Whether each key is readable in ``l1_manager``; releases the reads."""
    read = l1_manager.reserve_read(keys)
    found = [k for k in keys if read[k][0] is L1Error.SUCCESS]
    if found:
        l1_manager.finish_read(found)
    return [k in found for k in keys]


def test_stored_tail_stays_in_the_unfull_chunk_l1_while_full_chunks_go_to_l2(
    monkeypatch: pytest.MonkeyPatch,
):
    """#6747: the tail mark survives the store's commit (the keys go through
    the host-func dispatcher's msgpack round-trip and finish_write); the tail
    lands in the unfull-chunk L1 and never reaches L2, and full chunks in
    the main L1, which writes them through to L2."""
    ctx = _resolving_context()
    hasher = ctx.layout_desc_registry.get_token_hasher(MODEL, 1)
    key = _store_key(list(range(2 * CHUNK_SIZE + 5)))
    full_keys = ctx.resolve_obj_keys(key, [0], hasher)[0]
    unfull_keys = ctx.resolve_unfull_chunk_obj_keys(key, [0], hasher)
    assert not any(is_l1_only(k) for k in full_keys)
    record_l1_managers(monkeypatch)
    manager = StorageManager(
        StorageManagerConfig(
            l1_manager_config=L1ManagerConfig(
                memory_config=L1MemoryManagerConfig(
                    size_in_bytes=16 * 1024 * 1024,
                    use_lazy=False,
                ),
            ),
            eviction_config=EvictionConfig(eviction_policy="LRU"),
            l2_adapter_config=L2AdaptersConfig(
                adapters=[MockL2AdapterConfig(max_size_gb=1, mock_bandwidth_gb=10)]
            ),
            unfull_chunk_l1_size_in_bytes=UNFULL_CHUNK_L1_SIZE,
        )
    )
    try:
        reserved, owners = manager.reserve_write(full_keys + unfull_keys, LAYOUT)
        assert set(reserved) == set(full_keys + unfull_keys)
        # As LMCacheDrivenTransferModule._finish_write receives them.
        l1_owners = msgspec.msgpack.Decoder(type=dict[ObjectKey, L1ManagerId]).decode(
            msgspec.msgpack.encode(owners)
        )
        manager.finish_write(list(l1_owners), l1_owners=l1_owners)

        ((_, adapter),) = manager.l2_adapters()
        mock_adapter = cast(MockL2Adapter, adapter)
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline and not all(
            mock_adapter.debug_has_key(k) for k in full_keys
        ):
            time.sleep(0.05)
        time.sleep(0.3)
        assert all(mock_adapter.debug_has_key(k) for k in full_keys)
        assert not any(mock_adapter.debug_has_key(k) for k in unfull_keys)
        assert mock_adapter.debug_get_stored_object_count() == len(full_keys)
        # The tail is resident in the unfull-chunk L1 and only there.
        l1_manager, tail_l1 = l1_managers_of(manager)
        assert tail_l1.config.tag == UNFULL_CHUNK_L1_TAG
        assert _resident(tail_l1, unfull_keys) == [True] * len(unfull_keys)
        assert _resident(l1_manager, unfull_keys) == [False] * len(unfull_keys)
        assert _resident(l1_manager, full_keys) == [True] * len(full_keys)
        assert _resident(tail_l1, full_keys) == [False] * len(full_keys)
    finally:
        manager.close()


def test_split_unfull_chunk_block_ids():
    full, unfull = split_unfull_chunk_block_ids(
        [[1, 2, 3, 4, 5], [7, 8, 9], [42, 42, 42]],
        blocks_per_chunk=[2, 1, 1],
        num_chunks=2,
        has_unfull_chunk=True,
    )
    assert full == [[1, 2, 3, 4], [7, 8], [42, 42]]
    assert unfull == [[5], [9], [42]]

    block_ids = [[1, 2]]
    assert split_unfull_chunk_block_ids(block_ids, [1], 2, False) == (block_ids, [])


def test_right_aligned_unfull_blocks_round_trip_through_the_copy_op():
    """A 2-block unfull list padded to the 4-block window and skipped moves
    exactly its real blocks: the copy op needs a full window per object."""
    num_layers, num_blocks, block_size, num_heads, head_size = 2, 8, 4, 2, 8
    window_blocks = 4
    shape_desc = torch_ops.PageBufferShapeDesc()
    shape_desc.nl = num_layers
    shape_desc.nb = num_blocks
    shape_desc.bs = block_size
    shape_desc.nh = num_heads
    shape_desc.hs = head_size
    shape_desc.element_size = 4
    shape_desc.kv_size = 2
    paged_shape = (2, num_blocks, block_size, num_heads, head_size)
    prefill = [torch.randn(paged_shape) for _ in range(num_layers)]
    decode = [torch.zeros(paged_shape) for _ in range(num_layers)]
    chunk = torch.zeros(
        2, num_layers, window_blocks * block_size, num_heads * head_size
    )

    def copy(layers, block_ids, direction):
        padding = window_blocks - len(block_ids)
        torch_ops.multi_layer_block_kv_transfer(
            layers,
            [chunk],
            torch.tensor(block_ids[:1] * padding + block_ids),
            torch.device("cpu"),
            direction,
            shape_desc,
            window_blocks * block_size,
            lmcache_native.EngineKVFormat.NL_X_TWO_NB_BS_NH_HS,
            padding,
        )

    copy(prefill, [6, 2], lmcache_native.TransferDirection.D2H)
    copy(decode, [1, 5], lmcache_native.TransferDirection.H2D)

    for layer in range(num_layers):
        assert torch.equal(decode[layer][:, 1], prefill[layer][:, 6])
        assert torch.equal(decode[layer][:, 5], prefill[layer][:, 2])
        untouched = [0, 2, 3, 4, 6, 7]
        assert not decode[layer][:, untouched].any()


@pytest.mark.parametrize(
    ("num_tokens", "expected_ids", "expected_skip", "expected_lead"),
    [
        # Window W=8 over blocks of T=4: the next token attends to
        # [num_tokens - 7, num_tokens), which spans a third block when it
        # starts in the block before the last two.
        (9, [10, 11, 12], 0, 1),
        (10, [10, 11, 12], 0, 1),
        (11, [11, 12], 0, 0),
        (12, [11, 12], 0, 0),
        (13, [11, 12, 13], 0, 1),
        (3, [10, 10], 1, 0),
    ],
)
def test_unfull_chunk_keeps_a_lead_block_when_the_window_spans_one_more(
    num_tokens: int, expected_ids: list[int], expected_skip: int, expected_lead: int
) -> None:
    context = _stub_context(windows=(8,))
    block_ids = [list(range(10, 10 + -(-num_tokens // 4)))]

    skip_blocks, lead_blocks = trim_unfull_chunk_block_ids(
        context, block_ids, num_tokens
    )

    assert block_ids[0] == expected_ids
    assert skip_blocks == [expected_skip]
    assert lead_blocks == [expected_lead]


@pytest.mark.parametrize(
    ("windows", "num_tokens", "skip_tokens", "expected_ids", "expected_skip", "lead"),
    [
        # 8-token window, 4 kept blocks, lead block 11: the engine holds 10.
        ((8,), 13, 4, [11, 12, 13], 0, 1),
        # The engine holds the lead block 11 too: it is not copied.
        ((8,), 13, 8, [12, 13], 0, 0),
        # The engine also holds 12, the first regular block.
        ((8,), 13, 12, [12, 13], 1, 0),
        # Full attention: one padding block plus the engine's block 10.
        ((CHUNK_SIZE,), 9, 4, [10, 10, 11, 12], 2, 0),
    ],
)
def test_unfull_chunk_skips_the_blocks_the_engine_already_holds(
    windows: tuple[int, ...],
    num_tokens: int,
    skip_tokens: int,
    expected_ids: list[int],
    expected_skip: int,
    lead: int,
) -> None:
    context = _stub_context(windows=windows)
    block_ids = [list(range(10, 10 + -(-num_tokens // 4)))]

    skip_blocks, lead_blocks = trim_unfull_chunk_block_ids(
        context, block_ids, num_tokens, skip_tokens
    )

    assert block_ids[0] == expected_ids
    assert (skip_blocks, lead_blocks) == ([expected_skip], [lead])


def test_unfull_chunk_without_a_narrow_window_has_no_lead_block() -> None:
    context = _stub_context(windows=(CHUNK_SIZE,))

    block_ids = [[10, 11, 12]]
    skip_blocks, lead_blocks = trim_unfull_chunk_block_ids(context, block_ids, 9)

    assert block_ids[0] == [10, 10, 11, 12]
    assert (skip_blocks, lead_blocks) == ([1], [0])


def test_unfull_layout_appends_one_block_per_narrow_window_group() -> None:
    context = _stub_context(windows=(CHUNK_SIZE, 8))

    layout = get_unfull_chunk_layout_desc(context, 0)

    full_shapes = [
        context.get_kernel_group_shape_dtype(CHUNK_SIZE, group)[0] for group in (0, 1)
    ]
    lead_shape = torch.Size((2, _NUM_LAYERS, _BLOCK_SIZE, _HIDDEN))
    assert layout.shapes == [*full_shapes, lead_shape]
    assert layout.dtypes == [torch.float32] * 3

    no_lead = get_unfull_chunk_layout_desc(_stub_context(windows=(16, 16)), 0)
    assert len(no_lead.shapes) == 2


def test_unfull_chunk_round_trip_carries_the_window_lead_block(
    storage_manager: StorageManager,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A 9-token unfull chunk under an 8-token window needs three blocks of
    the sliding-window group; all three, and the full-attention group's
    blocks, land in the decode-side blocks."""
    # The stub holds CPU tensors, which only the torch kernel accepts; a
    # native build binds the pointer-based kernel to ``device_ops``.
    monkeypatch.setattr(
        object_group_transfer.unfull_chunk,
        "device_ops",
        SimpleNamespace(
            multi_layer_block_kv_transfer=torch_ops.multi_layer_block_kv_transfer
        ),
    )
    stub = attach_dma_contexts(
        _StubCacheContext(windows=(CHUNK_SIZE, 8)), l1_memory_tags_of(storage_manager)
    )
    context = cast(BaseCacheContext, stub)
    layout = get_unfull_chunk_layout_desc(context, 0)
    key = _unfull_keys(TokenHasher(chunk_size=CHUNK_SIZE), list(range(9)), 9)[0]
    reserved, owners = storage_manager.reserve_write([key], layout)
    memory_obj = reserved[key]
    prefill = [_paged_layers(torch.randn) for _ in range(2)]
    decode = [_paged_layers(torch.zeros) for _ in range(2)]

    def copy(layers, block_ids, direction, skip_tokens=0):
        stub.paged_layers = layers
        skip_blocks, lead_blocks = trim_unfull_chunk_block_ids(
            context, block_ids, 9, skip_tokens
        )
        object_buffer = get_unfull_chunk_staging_buffer(context, 0)
        assert object_buffer is not None
        transfer_unfull_chunk(
            context,
            DeferredBlockIds(context, block_ids),
            skip_blocks,
            lead_blocks,
            memory_obj,
            0,
            object_buffer,
            direction,
        )

    copy(prefill, [[1, 2, 3], [5, 6, 7]], lmcache_native.TransferDirection.D2H)
    # The object, lead block included, staged in the context's staging buffer.
    object_bytes = memory_obj.raw_tensor
    assert object_bytes is not None
    assert torch.equal(
        stub.staging_buffer[: memory_obj.get_size()],
        object_bytes.view(torch.uint8).flatten()[: memory_obj.get_size()],
    )
    copy(decode, [[0, 4, 6], [2, 3, 7]], lmcache_native.TransferDirection.H2D)
    storage_manager.finish_write([key], owners)

    moved = {0: {0: 1, 4: 2, 6: 3}, 1: {2: 5, 3: 6, 7: 7}}
    _assert_moved(prefill, decode, moved)

    # The engine already holds the first 4 tokens (decode blocks 0 and 2,
    # the window group's lead block): those blocks are not written.
    held = [_paged_layers(torch.zeros) for _ in range(2)]
    copy(held, [[0, 4, 6], [2, 3, 7]], lmcache_native.TransferDirection.H2D, 4)
    _assert_moved(prefill, held, {0: {4: 2, 6: 3}, 1: {3: 6, 7: 7}})


def test_unfull_chunk_with_a_lead_block_stages_only_if_it_fits() -> None:
    stub = _StubCacheContext(windows=(CHUNK_SIZE, 8))
    context = cast(BaseCacheContext, stub)
    layout = get_unfull_chunk_layout_desc(context, 0)
    object_bytes = sum(
        shape.numel() * dtype.itemsize
        for shape, dtype in zip(layout.shapes, layout.dtypes, strict=True)
    )

    object_buffer = get_unfull_chunk_staging_buffer(context, 0)
    assert object_buffer is not None and object_buffer.numel() == object_bytes

    stub.staging_buffer = torch.zeros(object_bytes - 1, dtype=torch.uint8)
    assert get_unfull_chunk_staging_buffer(context, 0) is None


def _direct_copy_double(host_bytes: dict[int, torch.Tensor]) -> SimpleNamespace:
    """``device_ops`` double whose direct copy follows the native executor's
    addressing over the stub's CPU tensors.

    Block ``b`` of (kv plane, layer) of a group spec sits at
    ``byte_offset_in_object + (kv * nl + layer) * layer_bytes + b *
    block_bytes`` of the object (``execute_direct_copy_transfer`` in
    ``csrc/cuda/mp_mem_kernels.cu``); blocks below an object's
    ``skip_prefix_n_blocks`` are not touched.

    Args:
        host_bytes: The byte view of every object, keyed by its ``data_ptr``.

    Returns:
        The double; ``calls`` counts the executed transfers.
    """
    double = SimpleNamespace(
        multi_layer_block_kv_transfer=torch_ops.multi_layer_block_kv_transfer,
        calls=0,
    )

    def group_spec(pointers, shape_desc, engine_kv_format, slots, offset, block_ids):
        return SimpleNamespace(
            paged_layers=pointers,
            shape_desc=shape_desc,
            slots_per_chunk=slots,
            byte_offset_in_object=offset,
            block_ids=block_ids,
        )

    def copy_object(host_ptr, host_offset, nbytes, chunk_idx, skip_prefix_n_blocks):
        return SimpleNamespace(
            host_ptr=host_ptr,
            nbytes=nbytes,
            chunk_idx=chunk_idx,
            skip_prefix_n_blocks=skip_prefix_n_blocks,
        )

    def execute(direction, device, host_buffer_alignment, group_specs, objects):
        double.calls += 1
        is_h2d = direction == lmcache_native.TransferDirection.H2D
        for obj in objects:
            host = host_bytes[obj.host_ptr]
            assert obj.nbytes == host.numel()
            for spec, skip in zip(group_specs, obj.skip_prefix_n_blocks, strict=True):
                shape_desc = spec.shape_desc
                assert spec.slots_per_chunk % shape_desc.bs == 0
                blocks = spec.slots_per_chunk // shape_desc.bs
                block_bytes = (
                    shape_desc.bs
                    * shape_desc.nh
                    * shape_desc.hs
                    * shape_desc.element_size
                )
                layer_bytes = blocks * block_bytes
                planes = shape_desc.kv_size * shape_desc.nl
                assert 0 <= skip <= blocks
                assert (obj.chunk_idx + 1) * blocks <= len(spec.block_ids)
                assert spec.byte_offset_in_object + planes * layer_bytes <= obj.nbytes
                for kv in range(shape_desc.kv_size):
                    for layer in range(shape_desc.nl):
                        base = (
                            spec.byte_offset_in_object
                            + (kv * shape_desc.nl + layer) * layer_bytes
                        )
                        for block in range(skip, blocks):
                            block_id = spec.block_ids[obj.chunk_idx * blocks + block]
                            paged = (
                                spec.paged_layers[layer][kv, block_id]
                                .view(torch.uint8)
                                .reshape(-1)
                            )
                            start = base + block * block_bytes
                            in_object = host[start : start + block_bytes]
                            if is_h2d:
                                paged.copy_(in_object)
                            else:
                                in_object.copy_(paged)

    double.DirectCopyGroupSpec = group_spec
    double.DirectCopyObject = copy_object
    double.execute_direct_copy_transfer = execute
    return double


def _use_direct_copy_double(
    monkeypatch: pytest.MonkeyPatch,
    double: SimpleNamespace,
    available: Callable[[], bool],
) -> None:
    """Route the staged kernels and the direct copy through ``double``.

    ``available`` stands for the build's batched copy: the direct path is
    taken while it returns True, the staged path otherwise. The stub's
    layouts always qualify for the direct copy.
    """
    monkeypatch.setattr(object_group_transfer.unfull_chunk, "device_ops", double)
    monkeypatch.setattr(object_group_transfer.direct_copy, "device_ops", double)
    monkeypatch.setattr(
        object_group_transfer.gpu_dma, "batch_memcpy_available", available
    )
    monkeypatch.setattr(
        object_group_transfer.gpu_dma,
        "direct_transfer_supported",
        lambda cache_context, object_group_id, memory_objs, block_ids_host: bool(
            block_ids_host
        ),
    )


def _object_bytes(memory_obj: Any) -> torch.Tensor:
    """The object's bytes as a view."""
    raw_tensor = memory_obj.raw_tensor
    assert raw_tensor is not None
    return raw_tensor.view(torch.uint8).flatten()[: memory_obj.get_size()]


def _direct_written_mask(
    context: BaseCacheContext,
    windows: tuple[int, ...],
    skip_blocks: list[int],
    lead_blocks: list[int],
) -> torch.Tensor:
    """Bytes of an unfull-chunk object the direct path moves: every window
    block that is not skipped, and the lead blocks that are copied."""
    layout = get_unfull_chunk_layout_desc(context, 0)
    sizes = [
        shape.numel() * dtype.itemsize
        for shape, dtype in zip(layout.shapes, layout.dtypes, strict=True)
    ]
    offsets = [sum(sizes[:index]) for index in range(len(sizes))]
    mask = torch.zeros(sum(sizes), dtype=torch.bool)
    block_bytes = _BLOCK_SIZE * _HIDDEN * 4
    for group, window in enumerate(windows):
        blocks = min(CHUNK_SIZE, window) // _BLOCK_SIZE
        for plane in range(2 * _NUM_LAYERS):
            start = offsets[group] + plane * blocks * block_bytes
            mask[
                start + skip_blocks[group] * block_bytes : start + blocks * block_bytes
            ] = True
    lead_groups = [group for group, window in enumerate(windows) if window < CHUNK_SIZE]
    for position, group in enumerate(lead_groups):
        if lead_blocks[group]:
            region = len(windows) + position
            mask[offsets[region] : offsets[region] + sizes[region]] = True
    return mask


_STORE_BLOCK_IDS = [1, 2, 3, 4]
_LOAD_BLOCK_IDS = [7, 5, 0, 6]


@pytest.mark.parametrize("windows", [(CHUNK_SIZE, 8), (8, 8), (8, CHUNK_SIZE, 8)])
@pytest.mark.parametrize(
    ("num_tokens", "skip_tokens"),
    [
        # One block: padded in every group, no lead block.
        (3, 0),
        # Two blocks: fills the 8-token window, no lead block.
        (8, 0),
        (8, 4),
        # The window spans a third block: a lead block.
        (9, 0),
        (9, 4),
        (9, 8),
        (13, 0),
        (13, 4),
        (13, 12),
    ],
)
def test_unfull_chunk_direct_path_matches_the_staged_path(
    storage_manager: StorageManager,
    monkeypatch: pytest.MonkeyPatch,
    windows: tuple[int, ...],
    num_tokens: int,
    skip_tokens: int,
) -> None:
    """The direct path moves the same bytes to the same places as the staged
    path, in both directions, with and without a lead block: an object
    stored by either path loads bit-exactly by either, and a direct store
    writes only the blocks it copies."""
    stub = attach_dma_contexts(
        _StubCacheContext(windows=windows), l1_memory_tags_of(storage_manager)
    )
    context = cast(BaseCacheContext, stub)
    layout = get_unfull_chunk_layout_desc(context, 0)
    hasher = TokenHasher(chunk_size=CHUNK_SIZE)
    staged_key = _unfull_keys(hasher, list(range(num_tokens)), num_tokens)[0]
    direct_key = _unfull_keys(hasher, list(range(100, 100 + num_tokens)), num_tokens)[0]
    reserved, owners = storage_manager.reserve_write([staged_key, direct_key], layout)
    staged_obj, direct_obj = reserved[staged_key], reserved[direct_key]
    sentinel = 0xAB
    for memory_obj in (staged_obj, direct_obj):
        _object_bytes(memory_obj).fill_(sentinel)
    double = _direct_copy_double(
        {
            memory_obj.data_ptr: _object_bytes(memory_obj)
            for memory_obj in (staged_obj, direct_obj)
        }
    )
    use_direct = [True]
    _use_direct_copy_double(monkeypatch, double, lambda: use_direct[0])
    num_blocks = -(-num_tokens // _BLOCK_SIZE)

    def copy(layers, ids, memory_obj, direction, direct, skip=0):
        stub.paged_layers = layers
        use_direct[0] = direct
        block_ids = [list(ids[:num_blocks]) for _ in windows]
        skip_blocks, lead_blocks = trim_unfull_chunk_block_ids(
            context, block_ids, num_tokens, skip
        )
        object_buffer = get_unfull_chunk_staging_buffer(context, 0)
        assert object_buffer is not None
        calls_before = double.calls
        copied_bytes = transfer_unfull_chunk(
            context,
            DeferredBlockIds(context, block_ids),
            skip_blocks,
            lead_blocks,
            memory_obj,
            0,
            object_buffer,
            direction,
        )
        assert double.calls - calls_before == int(direct)
        return copied_bytes, skip_blocks, lead_blocks

    d2h = lmcache_native.TransferDirection.D2H
    h2d = lmcache_native.TransferDirection.H2D
    prefill = [_paged_layers(torch.randn) for _ in windows]
    staged_bytes, _, _ = copy(prefill, _STORE_BLOCK_IDS, staged_obj, d2h, False)
    direct_bytes, skip_blocks, lead_blocks = copy(
        prefill, _STORE_BLOCK_IDS, direct_obj, d2h, True
    )
    storage_manager.finish_write([staged_key, direct_key], owners)

    # A staged store moves the whole object; a direct store the blocks only.
    written = _direct_written_mask(context, windows, skip_blocks, lead_blocks)
    assert staged_bytes == staged_obj.get_size() == written.numel()
    assert direct_bytes == int(written.sum())
    assert any(lead_blocks) == (num_tokens > 8)
    assert torch.equal(
        _object_bytes(direct_obj)[written], _object_bytes(staged_obj)[written]
    )
    assert (_object_bytes(direct_obj)[~written] == sentinel).all()

    # Loaded by either path from either object, the blocks are the same.
    loaded = []
    for memory_obj in (staged_obj, direct_obj):
        for direct in (False, True):
            decode = [_paged_layers(torch.zeros) for _ in windows]
            copied_bytes, load_skip, load_lead = copy(
                decode, _LOAD_BLOCK_IDS, memory_obj, h2d, direct, skip_tokens
            )
            if direct:
                assert copied_bytes == int(
                    _direct_written_mask(context, windows, load_skip, load_lead).sum()
                )
            else:
                assert copied_bytes == memory_obj.get_size()
            loaded.append(decode)
    reference = loaded[0]
    for decode in loaded[1:]:
        for group in range(len(windows)):
            for layer in range(_NUM_LAYERS):
                assert torch.equal(decode[group][layer], reference[group][layer])
    # The reference is not vacuous: the last block arrives, and blocks the
    # engine already holds are not written.
    src, dst = _STORE_BLOCK_IDS[num_blocks - 1], _LOAD_BLOCK_IDS[num_blocks - 1]
    for group in range(len(windows)):
        for layer in range(_NUM_LAYERS):
            assert torch.equal(
                reference[group][layer][:, dst], prefill[group][layer][:, src]
            )
            held = _LOAD_BLOCK_IDS[: skip_tokens // _BLOCK_SIZE]
            assert not reference[group][layer][:, held].any()


def test_unfull_chunk_stays_staged_without_the_batch_copy(
    storage_manager: StorageManager,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    stub = attach_dma_contexts(
        _StubCacheContext(windows=(CHUNK_SIZE, 8)), l1_memory_tags_of(storage_manager)
    )
    context = cast(BaseCacheContext, stub)
    layout = get_unfull_chunk_layout_desc(context, 0)
    key = _unfull_keys(TokenHasher(chunk_size=CHUNK_SIZE), list(range(9)), 9)[0]
    reserved, owners = storage_manager.reserve_write([key], layout)
    double = _direct_copy_double({})
    _use_direct_copy_double(monkeypatch, double, lambda: False)
    stub.paged_layers = [_paged_layers(torch.randn) for _ in range(2)]
    block_ids = [[1, 2, 3], [5, 6, 7]]
    skip_blocks, lead_blocks = trim_unfull_chunk_block_ids(context, block_ids, 9)
    object_buffer = get_unfull_chunk_staging_buffer(context, 0)
    assert object_buffer is not None

    copied_bytes = transfer_unfull_chunk(
        context,
        DeferredBlockIds(context, block_ids),
        skip_blocks,
        lead_blocks,
        reserved[key],
        0,
        object_buffer,
        lmcache_native.TransferDirection.D2H,
    )
    storage_manager.finish_write([key], owners)

    assert double.calls == 0
    assert copied_bytes == reserved[key].get_size()


@pytest.mark.parametrize(
    ("windows", "num_tokens", "skip_tokens"),
    [
        ((8,), 3, 0),
        ((8,), 9, 0),
        ((8,), 13, 8),
        ((CHUNK_SIZE,), 9, 4),
        ((CHUNK_SIZE, 8), 13, 4),
    ],
)
def test_trim_unfull_chunk_block_ids_stages_nothing(
    windows: tuple[int, ...], num_tokens: int, skip_tokens: int
) -> None:
    """Fitting is host work only; the ids reach the GPU through
    ``DeferredBlockIds``, once, as fitted."""
    stub = _CountingStubCacheContext(windows)
    context = cast(BaseCacheContext, stub)
    num_blocks = -(-num_tokens // _BLOCK_SIZE)
    block_ids = [list(range(10, 10 + num_blocks)) for _ in windows]

    trim_unfull_chunk_block_ids(context, block_ids, num_tokens, skip_tokens)
    assert stub.staged_block_ids == []

    deferred = DeferredBlockIds(context, block_ids)
    assert deferred.host is block_ids
    assert stub.staged_block_ids == []
    staged = deferred.staged()
    assert deferred.staged() is staged
    assert stub.staged_block_ids == [block_ids]
    assert [ids.tolist() for ids in staged] == block_ids

    with pytest.raises(ValueError, match="no block"):
        trim_unfull_chunk_block_ids(context, [[] for _ in windows], num_tokens)


@pytest.mark.parametrize(
    "direct_paths", [(True, True), (False, False), (True, False), (False, True)]
)
@pytest.mark.parametrize(("num_tokens", "skip_tokens"), [(3, 0), (9, 4), (13, 0)])
def test_unfull_chunk_deferred_block_ids_are_staged_once_and_only_when_needed(
    storage_manager: StorageManager,
    monkeypatch: pytest.MonkeyPatch,
    direct_paths: tuple[bool, bool],
    num_tokens: int,
    skip_tokens: int,
) -> None:
    """The objects of one unfull chunk share one ``DeferredBlockIds``. With
    every object on the direct path nothing is staged; otherwise the ids are
    staged once, at the first object that takes the staged path. Each object
    then holds, and loads, bit for bit what it does with the ids staged up
    front, whichever path each object takes."""
    windows = (CHUNK_SIZE, 8)
    stub = attach_dma_contexts(
        _CountingStubCacheContext(windows), l1_memory_tags_of(storage_manager)
    )
    context = cast(BaseCacheContext, stub)
    layout = get_unfull_chunk_layout_desc(context, 0)
    hasher = TokenHasher(chunk_size=CHUNK_SIZE)
    keys = [
        _unfull_keys(hasher, list(range(base, base + num_tokens)), num_tokens)[0]
        for base in (0, 100, 200, 300)
    ]
    reserved, owners = storage_manager.reserve_write(keys, layout)
    assert set(reserved) == set(keys)
    upfront_objs = [reserved[key] for key in keys[:2]]
    deferred_objs = [reserved[key] for key in keys[2:]]
    sentinel = 0xAB
    for memory_obj in upfront_objs + deferred_objs:
        _object_bytes(memory_obj).fill_(sentinel)
    double = _direct_copy_double(
        {
            memory_obj.data_ptr: _object_bytes(memory_obj)
            for memory_obj in upfront_objs + deferred_objs
        }
    )
    use_direct = [True]
    _use_direct_copy_double(monkeypatch, double, lambda: use_direct[0])
    num_blocks = -(-num_tokens // _BLOCK_SIZE)

    def copy(layers, ids, memory_objs, direction, upfront, skip=0):
        """Move the objects, each by its path in ``direct_paths``. Returns
        the lists staged meanwhile, how many were staged before each object,
        and the fitted lists."""
        stub.paged_layers = layers
        # A staged store copies the whole region: make its unwritten bytes
        # the same in every run.
        stub.staging_buffer.zero_()
        stub.staged_block_ids.clear()
        block_ids = [list(ids[:num_blocks]) for _ in windows]
        skip_blocks, lead_blocks = trim_unfull_chunk_block_ids(
            context, block_ids, num_tokens, skip
        )
        deferred = DeferredBlockIds(context, block_ids)
        if upfront:
            deferred.staged()
        object_buffer = get_unfull_chunk_staging_buffer(context, 0)
        assert object_buffer is not None
        staged_before_object: list[int] = []
        for memory_obj, direct in zip(memory_objs, direct_paths, strict=True):
            staged_before_object.append(len(stub.staged_block_ids))
            calls_before = double.calls
            use_direct[0] = direct
            transfer_unfull_chunk(
                context,
                deferred,
                skip_blocks,
                lead_blocks,
                memory_obj,
                0,
                object_buffer,
                direction,
            )
            assert double.calls - calls_before == int(direct)
        return list(stub.staged_block_ids), staged_before_object, block_ids

    def assert_staged_on_demand(staged, staged_before_object, fitted) -> None:
        assert staged == ([] if all(direct_paths) else [fitted])
        # Not before the first object that takes the staged path.
        assert staged_before_object == [
            int(not all(direct_paths[:index])) for index in range(len(direct_paths))
        ]

    d2h = lmcache_native.TransferDirection.D2H
    h2d = lmcache_native.TransferDirection.H2D
    prefill = [_paged_layers(torch.randn) for _ in windows]
    staged, staged_before_object, fitted = copy(
        prefill, _STORE_BLOCK_IDS, upfront_objs, d2h, True
    )
    assert (staged, staged_before_object) == ([fitted], [1, 1])
    assert_staged_on_demand(*copy(prefill, _STORE_BLOCK_IDS, deferred_objs, d2h, False))
    storage_manager.finish_write(keys, owners)
    for upfront_obj, deferred_obj in zip(upfront_objs, deferred_objs, strict=True):
        assert torch.equal(_object_bytes(deferred_obj), _object_bytes(upfront_obj))
        assert (_object_bytes(deferred_obj) != sentinel).any()

    upfront_pages = [_paged_layers(torch.zeros) for _ in windows]
    copy(upfront_pages, _LOAD_BLOCK_IDS, upfront_objs, h2d, True, skip_tokens)
    deferred_pages = [_paged_layers(torch.zeros) for _ in windows]
    assert_staged_on_demand(
        *copy(deferred_pages, _LOAD_BLOCK_IDS, deferred_objs, h2d, False, skip_tokens)
    )
    src, dst = _STORE_BLOCK_IDS[num_blocks - 1], _LOAD_BLOCK_IDS[num_blocks - 1]
    for group in range(len(windows)):
        for layer in range(_NUM_LAYERS):
            assert torch.equal(
                deferred_pages[group][layer], upfront_pages[group][layer]
            )
            # Not vacuous: the last block arrived.
            assert torch.equal(
                deferred_pages[group][layer][:, dst], prefill[group][layer][:, src]
            )


def test_only_the_gpu_dma_context_moves_an_unfull_chunk_itself() -> None:
    """Host memory takes the direct copy; storage-backed and peer-owned
    objects keep the default, which leaves the unfull chunk to be staged."""
    default = DMAContext.maybe_execute_unfull_chunk_transfer
    assert GpuDmaContext.maybe_execute_unfull_chunk_transfer is not default
    assert NvmeDmaContext.maybe_execute_unfull_chunk_transfer is default
    assert NicDmaContext.maybe_execute_unfull_chunk_transfer is default
    transfer = cast(Any, None)
    assert default(cast(Any, None), transfer) is None


def test_registry_falls_back_to_full_layouts_for_unfull_chunks() -> None:
    registry = LayoutDescRegistry()
    registry.register(
        "m",
        1,
        LAYOUT,
        chunk_size=256,
        hash_algorithm="blake3",
        group_layout_descs={0: LAYOUT},
    )
    assert registry.find_group_unfull_chunk_layout_descs("m", 1) == {0: LAYOUT}

    unfull = MemoryLayoutDesc(
        shapes=[*LAYOUT.shapes, torch.Size([4, 1, 8])], dtypes=[torch.uint8] * 2
    )
    registry.register(
        "m",
        1,
        LAYOUT,
        chunk_size=256,
        hash_algorithm="blake3",
        group_layout_descs={0: LAYOUT},
        group_unfull_chunk_layout_descs={0: unfull},
    )
    assert registry.find_group_unfull_chunk_layout_descs("m", 1) == {0: unfull}
    assert registry.find_group_unfull_chunk_layout_descs("other", 1) is None


def _l1_only_storage_config() -> StorageManagerConfig:
    return StorageManagerConfig(
        l1_manager_config=L1ManagerConfig(
            memory_config=L1MemoryManagerConfig(
                size_in_bytes=16 * 1024 * 1024,
                use_lazy=False,
            ),
        ),
        eviction_config=EvictionConfig(eviction_policy="LRU"),
        l2_adapter_config=L2AdaptersConfig(adapters=[]),
        unfull_chunk_l1_size_in_bytes=UNFULL_CHUNK_L1_SIZE,
    )


@pytest.fixture
def storage_manager():
    manager = StorageManager(_l1_only_storage_config())
    yield manager
    manager.close()


@pytest.fixture
def lookup_module(storage_manager):
    hasher = TokenHasher(chunk_size=CHUNK_SIZE)
    ctx = mock.Mock()
    ctx.default_chunk_size = CHUNK_SIZE
    ctx.storage_manager = storage_manager
    ctx.default_token_hasher = hasher
    ctx.session_manager = SessionManager(hasher, cleanup_interval=None)
    # As MPCacheServerContext.get_read_owners with the unfull-chunk L1 beside
    # the main one: the L1 owners the request's current lookup recorded.
    ctx.get_read_owners.side_effect = lambda request_id: (
        ctx.session_manager.get(request_id).get_prefetch_owners()
    )
    ctx.event_bus.has_subscribers.return_value = False
    ctx.layout_desc_registry = LayoutDescRegistry()
    ctx.layout_desc_registry.register(
        MODEL, 1, LAYOUT, CHUNK_SIZE, hasher.hash_algorithm_name
    )
    return LookupModule(ctx), storage_manager, hasher


def test_reregister_with_smaller_chunk_does_not_hit_an_old_unfull_chunk() -> None:
    """A tail stored under one chunk size cannot become a full-chunk hit
    after the same model is re-registered with a smaller chunk size."""
    ctx = MPCacheServerContext(_l1_only_storage_config(), chunk_size=CHUNK_SIZE)
    try:
        larger_chunk_size = 2 * CHUNK_SIZE
        larger_layout = MemoryLayoutDesc(
            shapes=[torch.Size([larger_chunk_size, 1, 8])],
            dtypes=[torch.uint8],
        )
        ctx.layout_desc_registry.register(
            MODEL,
            1,
            larger_layout,
            chunk_size=larger_chunk_size,
            hash_algorithm=ctx.hash_algorithm_name,
        )

        tokens = list(range(CHUNK_SIZE))
        store_key = replace(_key(tokens, 0, len(tokens), "store-32"), worker_id=0)
        hasher = ctx.layout_desc_registry.get_token_hasher(MODEL, 1)
        tail_keys = ctx.resolve_unfull_chunk_obj_keys(store_key, [0], hasher)
        reserved, owners = ctx.storage_manager.reserve_write(tail_keys, larger_layout)
        assert set(reserved) == set(tail_keys)
        ctx.storage_manager.finish_write(tail_keys, owners)

        ctx.layout_desc_registry.unregister(MODEL, 1)
        ctx.layout_desc_registry.register(
            MODEL,
            1,
            LAYOUT,
            chunk_size=CHUNK_SIZE,
            hash_algorithm=ctx.hash_algorithm_name,
        )

        assert (
            _lookup(LookupModule(ctx), tokens, len(tokens), request_id="lookup-16") == 0
        )
    finally:
        ctx.close()


def test_lookup_hits_the_unfull_chunk_and_free_deletes_a_temporary_one(
    lookup_module,
):
    module, storage_manager, hasher = lookup_module
    tokens = list(range(2 * CHUNK_SIZE + 5))
    lookup_tokens = len(tokens)
    _write(storage_manager, _chunk_keys(hasher, tokens, 2), is_temporary=False)
    unfull_keys = _unfull_keys(hasher, tokens, lookup_tokens)
    _write(storage_manager, unfull_keys, is_temporary=True)

    # A lookup that asks for the unfull chunk is answered in tokens.
    assert _lookup(module, tokens, lookup_tokens, request_id="r1") == lookup_tokens

    module.free_lookup_locks(_key(tokens, 0, lookup_tokens, request_id="r1"), tp_size=1)
    # Read once: releasing the lookup's last lock deleted the object.
    assert _lookup(module, tokens, lookup_tokens, request_id="r2") == 2 * CHUNK_SIZE


def test_aligned_lookup_without_a_grid_ignores_the_unfull_chunk(lookup_module):
    """A connector that does not load unfull chunks sends an aligned end and
    no grid hint, so it is never handed one."""
    module, storage_manager, hasher = lookup_module
    tokens = list(range(CHUNK_SIZE + 3))
    _write(storage_manager, _chunk_keys(hasher, tokens, 1), is_temporary=False)
    _write(
        storage_manager, _unfull_keys(hasher, tokens, len(tokens)), is_temporary=True
    )

    assert _lookup(module, tokens, CHUNK_SIZE, request_id="r1") == CHUNK_SIZE
    # Never locked, so still there for a lookup that sends its full length.
    assert _lookup(module, tokens, len(tokens), request_id="r2") == len(tokens)


def test_unfull_chunk_extends_only_the_hit_prefix(lookup_module):
    module, storage_manager, hasher = lookup_module
    tokens = list(range(2 * CHUNK_SIZE + 5))
    # Chunk 0 only: an unfull chunk inside chunk 2 cannot extend the hit.
    _write(storage_manager, _chunk_keys(hasher, tokens, 1), is_temporary=False)
    _write(
        storage_manager, _unfull_keys(hasher, tokens, len(tokens)), is_temporary=False
    )
    assert _lookup(module, tokens, len(tokens), request_id="r1") == CHUNK_SIZE

    _write(storage_manager, _chunk_keys(hasher, tokens, 2)[1:], is_temporary=False)
    # Without a grid only the lookup's own length is probed.
    assert _lookup(module, tokens, len(tokens) - 1, request_id="r2") == 2 * CHUNK_SIZE
    assert _lookup(module, tokens, len(tokens), request_id="r3") == len(tokens)


def test_grid_lookup_hits_the_longest_unfull_chunk_within_the_lookup(lookup_module):
    module, storage_manager, hasher = lookup_module
    tokens = list(range(3 * CHUNK_SIZE))
    _write(storage_manager, _chunk_keys(hasher, tokens, 2), is_temporary=False)
    for boundary in (2 * CHUNK_SIZE + 4, 2 * CHUNK_SIZE + 8):
        _write(
            storage_manager, _unfull_keys(hasher, tokens, boundary), is_temporary=False
        )

    assert _lookup(module, tokens, 2 * CHUNK_SIZE + 11, "r1", grid=4) == (
        2 * CHUNK_SIZE + 8
    )
    assert _lookup(module, tokens, 2 * CHUNK_SIZE + 7, "r2", grid=4) == (
        2 * CHUNK_SIZE + 4
    )


def test_lookup_locks_only_the_longest_tail_it_finds(lookup_module):
    """Shorter tails on the grid are never locked once a longer one hits, so
    a read-once one survives that lookup."""
    module, storage_manager, hasher = lookup_module
    tokens = list(range(3 * CHUNK_SIZE))
    shorter_tail, longer_tail = 2 * CHUNK_SIZE + 4, 2 * CHUNK_SIZE + 8
    _write(storage_manager, _chunk_keys(hasher, tokens, 2), is_temporary=False)
    for boundary in (shorter_tail, longer_tail):
        _write(
            storage_manager, _unfull_keys(hasher, tokens, boundary), is_temporary=True
        )

    assert _lookup(module, tokens, 2 * CHUNK_SIZE + 11, "r1", grid=4) == longer_tail
    module.free_lookup_locks(_key(tokens, 2 * CHUNK_SIZE, longer_tail, "r1"), tp_size=1)

    # Without a grid only the lookup's own length is a candidate: the read
    # longer tail is gone, the shorter one is still there.
    assert _lookup(module, tokens, longer_tail, "r2") == 2 * CHUNK_SIZE
    assert _lookup(module, tokens, shorter_tail, "r3") == shorter_tail


def test_exact_unfull_chunk_wins_over_the_grid(lookup_module):
    """A disaggregated prefill stores its exact tail; the decode's lookup ends
    there and hits it before any grid boundary."""
    module, storage_manager, hasher = lookup_module
    tokens = list(range(2 * CHUNK_SIZE + 9))
    _write(storage_manager, _chunk_keys(hasher, tokens, 2), is_temporary=False)
    for boundary in (2 * CHUNK_SIZE + 8, len(tokens)):
        _write(
            storage_manager, _unfull_keys(hasher, tokens, boundary), is_temporary=False
        )

    assert _lookup(module, tokens, len(tokens), "r1", grid=4) == len(tokens)


def test_identical_prompt_resuming_before_its_last_token_hits_its_tail(
    lookup_module,
):
    """A prompt of P tokens stores its tail at floor((P - 1) / g) * g, and the
    same prompt's lookup stops at P - 1 (the engine recomputes the last
    token): the grid makes the two meet."""
    module, storage_manager, hasher = lookup_module
    num_prompt_tokens, grid = 2 * CHUNK_SIZE + 9, 4
    tokens = list(range(num_prompt_tokens))
    tail_boundary = (num_prompt_tokens - 1) // grid * grid
    _write(storage_manager, _chunk_keys(hasher, tokens, 2), is_temporary=False)
    _write(
        storage_manager, _unfull_keys(hasher, tokens, tail_boundary), is_temporary=False
    )

    hit = _lookup(module, tokens, num_prompt_tokens - 1, "r1", grid=grid)

    assert hit == tail_boundary


@pytest.mark.parametrize(
    ("lookup_end", "grid", "expected_hit"),
    [
        # The repeat of the prompt: its lookup stops at P - 1 and the grid
        # rounds it down to the stored tail.
        (CHUNK_SIZE - 6, 4, 8),
        # A lookup ending exactly at the stored tail.
        (8, 0, 8),
    ],
    ids=["grid", "exact"],
)
def test_prompt_shorter_than_one_chunk_hits_its_tail(
    lookup_module, lookup_end, grid, expected_hit
):
    """A prompt with no full chunk has no full-chunk hash, yet the tail it
    stored inside chunk 0 is found on a repeat (#6745)."""
    module, storage_manager, hasher = lookup_module
    tokens = list(range(CHUNK_SIZE - 5))
    _write(storage_manager, _unfull_keys(hasher, tokens, 8), is_temporary=False)

    assert _lookup(module, tokens, lookup_end, "r1", grid=grid) == expected_hit


def test_aligned_lookup_of_a_short_prompt_ignores_its_tail(lookup_module):
    """A connector that does not load unfull chunks floors a short prompt's
    lookup to 0 tokens: nothing is probed or locked."""
    module, storage_manager, hasher = lookup_module
    tokens = list(range(CHUNK_SIZE - 5))
    _write(storage_manager, _unfull_keys(hasher, tokens, 8), is_temporary=True)

    assert _lookup(module, tokens, 0, "r1", grid=4) == 0
    # Never locked, so still there for a lookup that asks for it.
    assert _lookup(module, tokens, 8, "r2") == 8


def test_next_round_hits_the_previous_rounds_tail(lookup_module):
    """Round 2 extends round 1's prompt: its full-chunk hit stops at round 1's
    last chunk boundary, and the tail stored there extends it."""
    module, storage_manager, hasher = lookup_module
    round_2 = list(range(4 * CHUNK_SIZE))
    round_1_tail = CHUNK_SIZE + 8
    _write(storage_manager, _chunk_keys(hasher, round_2, 1), is_temporary=False)
    _write(
        storage_manager, _unfull_keys(hasher, round_2, round_1_tail), is_temporary=False
    )

    assert _lookup(module, round_2, len(round_2) - 1, "r1", grid=4) == round_1_tail


def test_server_without_an_unfull_chunk_l1_does_not_probe_for_tails(lookup_module):
    """Without an unfull-chunk L1 no tail can be stored, so the lookup skips
    the tail probes and returns the full-chunk hit."""
    module, storage_manager, hasher = lookup_module
    tokens = list(range(4 * CHUNK_SIZE))
    _write(storage_manager, _chunk_keys(hasher, tokens, 1), is_temporary=False)
    _write(storage_manager, _unfull_keys(hasher, tokens, CHUNK_SIZE + 8), False)
    module._ctx.stores_unfull_chunks = False

    with mock.patch.object(
        storage_manager,
        "submit_prefetch_task",
        wraps=storage_manager.submit_prefetch_task,
    ) as submit:
        assert _lookup(module, tokens, len(tokens) - 1, "r1", grid=4) == CHUNK_SIZE
    assert submit.call_count == 1


def test_free_releases_the_unfull_chunk_at_the_hit_boundary(lookup_module):
    module, storage_manager, hasher = lookup_module
    tokens = list(range(2 * CHUNK_SIZE + 9))
    hit = 2 * CHUNK_SIZE + 8
    _write(storage_manager, _chunk_keys(hasher, tokens, 2), is_temporary=False)
    _write(storage_manager, _unfull_keys(hasher, tokens, hit), is_temporary=True)
    assert _lookup(module, tokens, len(tokens), "r1", grid=4) == hit

    # A free ending at a chunk boundary releases the full chunks only.
    module.free_lookup_locks(_key(tokens, 0, 2 * CHUNK_SIZE, "r1"), tp_size=1)
    assert _lookup(module, tokens, len(tokens), "r2", grid=4) == hit

    # Ending at the hit releases the unfull chunk; with both lookups' locks
    # gone the read-once object is deleted.
    module.free_lookup_locks(_key(tokens, 2 * CHUNK_SIZE, hit, "r1"), tp_size=1)
    module.free_lookup_locks(_key(tokens, 0, hit, "r2"), tp_size=1)
    assert _lookup(module, tokens, len(tokens), "r3", grid=4) == 2 * CHUNK_SIZE


@pytest.mark.parametrize(
    "relocks_the_tail", [True, False], ids=["relocked", "not_relocked"]
)
def test_free_releases_an_abandoned_lookups_unfull_chunk(
    lookup_module, relocks_the_tail: bool
) -> None:
    """The connector abandons a lookup whose start the engine no longer
    covers and looks the request up again from token 0. The next free names
    the abandoned lookup's range as an extra range ending at its hit; the free
    releases that range's chunks and tail whether or not the re-lookup locked
    them again, each on the L1 that holds it."""
    module, storage_manager, hasher = lookup_module
    tokens = list(range(3 * CHUNK_SIZE + 5))
    chunks = _chunk_keys(hasher, tokens, 3)
    # Without chunk 0 in LMCache the re-lookup misses from its first chunk.
    _write(storage_manager, chunks if relocks_the_tail else chunks[1:], False)
    _write(storage_manager, _unfull_keys(hasher, tokens, len(tokens)), True)

    covered = CHUNK_SIZE
    abandoned_hit = _lookup(module, tokens, len(tokens), "r1", start=covered)
    assert abandoned_hit == len(tokens)
    hit = _lookup(module, tokens, len(tokens), "r1")
    assert hit == (len(tokens) if relocks_the_tail else 0)

    module.free_lookup_locks(
        _key(tokens, 0, hit, "r1"),
        tp_size=1,
        extra_ranges=((covered, abandoned_hit),),
    )
    # Read once: with every lock gone the tail is deleted.
    assert _lookup(module, tokens, len(tokens), "r2", start=covered) == (3 * CHUNK_SIZE)


def test_free_releases_the_unfull_chunk_of_a_full_hit_held_back(lookup_module):
    """A full-prompt hit the connector reports only up to its full chunks
    frees the rest, the tail alone, as an extra range."""
    module, storage_manager, hasher = lookup_module
    tokens = list(range(3 * CHUNK_SIZE + 5))
    _write(storage_manager, _chunk_keys(hasher, tokens, 3), is_temporary=False)
    _write(storage_manager, _unfull_keys(hasher, tokens, len(tokens)), True)
    assert _lookup(module, tokens, len(tokens), "r1") == len(tokens)

    full_chunks = 3 * CHUNK_SIZE
    module.free_lookup_locks(
        _key(tokens, 0, full_chunks, "r1"),
        tp_size=1,
        extra_ranges=((full_chunks, len(tokens)),),
    )
    assert _lookup(module, tokens, len(tokens), "r2") == full_chunks


@pytest.mark.parametrize("store_tail", [True, False], ids=["tail_hit", "tail_miss"])
def test_tail_hit_is_counted_in_the_lookup_event(lookup_module, store_tail):
    """The unfull chunk's tokens join both sides of the hit rate: the
    denominator whenever it is probed, the L1 hit only when it hits."""
    module, storage_manager, hasher = lookup_module
    tokens = list(range(2 * CHUNK_SIZE + 5))
    _write(storage_manager, _chunk_keys(hasher, tokens, 2), is_temporary=False)
    if store_tail:
        _write(
            storage_manager,
            _unfull_keys(hasher, tokens, len(tokens)),
            is_temporary=False,
        )

    hit = _lookup(module, tokens, len(tokens), "r1")

    meta = _end_metadata(module, "r1")
    assert hit == (len(tokens) if store_tail else 2 * CHUNK_SIZE)
    assert meta["requested_tokens"] == len(tokens)
    assert meta["hit_tokens"] == hit
    assert meta["l1_hit_tokens"] == hit
    assert meta["l2_hit_tokens"] == 0
    assert meta["request_hit_tokens"] == hit
    assert meta["hit_tokens"] <= meta["requested_tokens"]


def test_tail_hit_after_a_partial_full_chunk_hit_is_counted(lookup_module):
    """Round 2 hits round 1's chunk and its grid tail: only the tail's
    tokens past the full-chunk hit are added, and the ratio stays below 1."""
    module, storage_manager, hasher = lookup_module
    round_2 = list(range(4 * CHUNK_SIZE))
    round_1_tail = CHUNK_SIZE + 8
    _write(storage_manager, _chunk_keys(hasher, round_2, 1), is_temporary=False)
    _write(
        storage_manager, _unfull_keys(hasher, round_2, round_1_tail), is_temporary=False
    )

    assert _lookup(module, round_2, len(round_2) - 1, "r1", grid=4) == round_1_tail

    meta = _end_metadata(module, "r1")
    assert meta["requested_tokens"] == len(round_2) - 1
    assert meta["hit_tokens"] == round_1_tail
    assert meta["l1_hit_tokens"] == round_1_tail
    assert meta["l2_hit_tokens"] == 0
    assert meta["hit_tokens"] <= meta["requested_tokens"]


def test_tail_hit_past_an_engine_covered_prefix_is_counted(lookup_module):
    """When the engine holds every full chunk, only the tail is looked up:
    it is both the denominator and the hit, and the covered prefix is
    reported apart."""
    module, storage_manager, hasher = lookup_module
    tokens = list(range(2 * CHUNK_SIZE + 5))
    _write(storage_manager, _chunk_keys(hasher, tokens, 2), is_temporary=False)
    _write(
        storage_manager, _unfull_keys(hasher, tokens, len(tokens)), is_temporary=False
    )

    module.lookup(_key(tokens, 2 * CHUNK_SIZE, len(tokens), "r1"), tp_size=1)

    assert module.wait_prefetch_status("r1", timeout=5.0) == len(tokens)
    meta = _end_metadata(module, "r1")
    assert meta["apc_covered_tokens"] == 2 * CHUNK_SIZE
    assert meta["requested_tokens"] == 5
    assert meta["hit_tokens"] == 5
    assert meta["l1_hit_tokens"] == 5
    assert meta["request_hit_tokens"] == len(tokens)


@pytest.fixture
def server_context():
    """A server context with a real L1-only storage manager and ``MODEL``
    registered."""
    ctx = MPCacheServerContext(_l1_only_storage_config(), chunk_size=CHUNK_SIZE)
    ctx.layout_desc_registry.register(
        MODEL,
        1,
        LAYOUT,
        chunk_size=CHUNK_SIZE,
        hash_algorithm=ctx.hash_algorithm_name,
    )
    yield ctx
    ctx.close()


# A request's earlier prompt: two full chunks and 8 tokens.
_EARLIER_PROMPT = list(range(2 * CHUNK_SIZE + 8))


@pytest.mark.parametrize(
    "num_new_tokens", [4, 12], ids=["same_last_chunk", "one_more_full_chunk"]
)
@pytest.mark.parametrize(
    "engine_holds_full_chunks", [False, True], ids=["from_0", "engine_covered"]
)
@pytest.mark.parametrize(
    "earlier_store",
    ["none", "before_status", "before_free", "before_free_without_status"],
)
def test_lookup_and_free_name_their_own_tokens_while_an_earlier_store_lands(
    server_context, num_new_tokens, engine_holds_full_chunks, earlier_store
):
    """A request is looked up with its longer prompt while a store of its
    earlier, shorter prompt is still to be handled. However the store
    interleaves, the lookup answers for the tokens it was given and the free
    releases exactly what the lookup locked."""
    ctx = server_context
    module = LookupModule(ctx)
    hasher = ctx.layout_desc_registry.get_token_hasher(MODEL, 1)
    prompt = _EARLIER_PROMPT + [1000 + i for i in range(num_new_tokens)]
    full_tokens = len(prompt) - len(prompt) % CHUNK_SIZE
    _write(
        ctx.storage_manager,
        _chunk_keys(hasher, prompt, full_tokens // CHUNK_SIZE),
        is_temporary=False,
    )
    # Read once: deleted when the last read lock on it is released.
    _write(
        ctx.storage_manager,
        _unfull_keys(hasher, prompt, len(prompt)),
        is_temporary=True,
    )

    def store_earlier_prompt() -> None:
        # The store's key resolution hands the session the tokens it carries.
        store_key = replace(
            _key(_EARLIER_PROMPT, 0, len(_EARLIER_PROMPT), "r1"), worker_id=0
        )
        ctx.resolve_obj_keys(store_key, [0], hasher)
        ctx.resolve_unfull_chunk_obj_keys(store_key, [0], hasher)

    lookup_start = full_tokens if engine_holds_full_chunks else 0
    module.lookup(_key(prompt, lookup_start, len(prompt), "r1"), tp_size=1)
    if earlier_store in ("before_status", "before_free_without_status"):
        store_earlier_prompt()
    if earlier_store != "before_free_without_status":
        assert module.wait_prefetch_status("r1", timeout=5.0) == len(prompt)
    if earlier_store == "before_free":
        store_earlier_prompt()
    module.free_lookup_locks(_key(prompt, 0, len(prompt), "r1"), tp_size=1)

    l1_statuses = ctx.storage_manager.report_status()["l1_managers"].values()
    assert all(status["read_locked_count"] == 0 for status in l1_statuses)
    # The lookup read the tail, so releasing it deleted it.
    assert _lookup(module, prompt, len(prompt), "r2") == full_tokens


def _end_metadata(module: LookupModule, request_id: str) -> dict:
    """The metadata of ``request_id``'s ``MP_LOOKUP_PREFETCH_END`` event."""
    publish = cast(mock.Mock, module._ctx.event_bus.publish)
    for call in publish.call_args_list:
        event = call.args[0]
        if (
            event.event_type is EventType.MP_LOOKUP_PREFETCH_END
            and event.session_id == request_id
        ):
            return event.metadata
    raise AssertionError(f"no MP_LOOKUP_PREFETCH_END event for {request_id}")


def _key(
    tokens: list[int],
    start: int,
    end: int,
    request_id: str,
    grid: int = 0,
) -> IPCCacheServerKey:
    return IPCCacheServerKey(
        model_name=MODEL,
        world_size=1,
        worker_id=None,
        token_bytes=pack_token_ids(tokens),
        start=start,
        end=end,
        request_id=request_id,
        request_configs={"lmcache.hint.unfull_chunk_grid": grid} if grid else None,
    )


def _chunk_keys(
    hasher: TokenHasher, tokens: list[int], num_chunks: int
) -> list[ObjectKey]:
    hashes = hasher.compute_chunk_hashes(tokens, end=num_chunks * CHUNK_SIZE)
    return ipc_key_to_object_keys(
        _key(tokens, 0, num_chunks * CHUNK_SIZE, "writer"),
        hashes,
        [0],
        DEFAULT_SHARD_REPLICATION_DESC,
    )[0]


def _unfull_keys(
    hasher: TokenHasher, tokens: list[int], boundary: int
) -> list[ObjectKey]:
    full = boundary - boundary % CHUNK_SIZE
    prefix = None
    for start in range(0, full, CHUNK_SIZE):
        prefix = hasher.hash_tokens(tokens[start : start + CHUNK_SIZE], prefix)
    unfull_hash = TokenHasher.hash_to_bytes(
        hasher.hash_tokens(tokens[full:boundary], prefix)
    )
    keys = ipc_key_to_object_keys(
        _key(tokens, full, boundary, "writer"),
        [unfull_hash],
        [0],
        DEFAULT_SHARD_REPLICATION_DESC,
        chunk_size=CHUNK_SIZE,
    )[0]
    # Marked as the server marks the tails it stores.
    for key in keys:
        key.extra_attributes[UNFULL_CHUNK_ATTRIBUTE] = True
    return keys


def _write(
    storage_manager: StorageManager, keys: list[ObjectKey], is_temporary: bool
) -> None:
    reserved, owners = storage_manager.reserve_write(
        keys, LAYOUT, is_temporary=is_temporary
    )
    assert set(reserved) == set(keys)
    storage_manager.finish_write(keys, owners)


def _lookup(
    module: LookupModule,
    tokens: list[int],
    end: int,
    request_id: str,
    grid: int = 0,
    start: int = 0,
) -> int:
    module.lookup(_key(tokens, start, end, request_id, grid), tp_size=1)
    hits = module.wait_prefetch_status(request_id, timeout=5.0)
    assert hits is not None
    return hits


_NUM_LAYERS, _NUM_BLOCKS, _BLOCK_SIZE, _NUM_HEADS, _HEAD_SIZE = 2, 8, 4, 2, 8
_HIDDEN = _NUM_HEADS * _HEAD_SIZE


class _StubCacheContext:
    """CPU cache context double for unfull-chunk transfers: one object group
    of one kernel group per window in ``windows``, every group with 4-token
    blocks over its own paged layers (``paged_layers[group]``)."""

    lmcache_tokens_per_chunk = CHUNK_SIZE
    device = torch.device("cpu")
    stream = object()
    max_batch_size = 1

    def __init__(self, windows: tuple[int, ...]) -> None:
        self.windows = windows
        self.paged_layers: list[list[torch.Tensor]] = []
        self.staging_buffer = torch.zeros(1 << 20, dtype=torch.uint8)
        self.kv_layer_groups_manager = SimpleNamespace(
            num_kernel_groups=len(windows),
            object_groups=[
                SimpleNamespace(kernel_group_indices=tuple(range(len(windows))))
            ],
            kernel_groups=[
                SimpleNamespace(
                    tokens_per_block=_BLOCK_SIZE, slots_per_block=_BLOCK_SIZE
                )
                for _ in windows
            ],
            get_subchunk_sw_size_tokens=lambda group: min(CHUNK_SIZE, windows[group]),
        )

    def calculate_num_blocks(self, num_tokens: int, kernel_group_idx: int) -> int:
        return num_tokens // _BLOCK_SIZE

    def get_slots_per_chunk_in_sw(self, kernel_group_idx: int) -> int:
        return min(CHUNK_SIZE, self.windows[kernel_group_idx])

    def get_kernel_group_shape_dtype(
        self, num_tokens: int, kernel_group_idx: int
    ) -> tuple[torch.Size, torch.dtype]:
        slots = self.get_slots_per_chunk_in_sw(kernel_group_idx)
        return torch.Size((2, _NUM_LAYERS, slots, _HIDDEN)), torch.float32

    def stage_block_ids(self, block_ids: list[list[int]]) -> list[torch.Tensor]:
        return [torch.tensor(group_block_ids) for group_block_ids in block_ids]

    def get_temp_staging_buffer(self, num_bytes: int) -> torch.Tensor | None:
        if num_bytes > self.staging_buffer.numel():
            return None
        return self.staging_buffer[:num_bytes]

    def get_kernel_group_kv_pointers(self, kernel_group_idx: int) -> list[torch.Tensor]:
        return self.paged_layers[kernel_group_idx]

    def get_kernel_group_kv_pointer_list(
        self, kernel_group_idx: int
    ) -> list[torch.Tensor]:
        return self.paged_layers[kernel_group_idx]

    def get_shape_desc(self, kernel_group_idx: int) -> torch_ops.PageBufferShapeDesc:
        shape_desc = torch_ops.PageBufferShapeDesc()
        shape_desc.nl = _NUM_LAYERS
        shape_desc.nb = _NUM_BLOCKS
        shape_desc.bs = _BLOCK_SIZE
        shape_desc.nh = _NUM_HEADS
        shape_desc.hs = _HEAD_SIZE
        shape_desc.element_size = 4
        shape_desc.kv_size = 2
        return shape_desc

    def get_engine_kv_format(self, kernel_group_idx: int) -> object:
        return lmcache_native.EngineKVFormat.NL_X_TWO_NB_BS_NH_HS


class _CountingStubCacheContext(_StubCacheContext):
    """``_StubCacheContext`` that records the block id lists it stages."""

    def __init__(self, windows: tuple[int, ...]) -> None:
        super().__init__(windows)
        self.staged_block_ids: list[list[list[int]]] = []

    def stage_block_ids(self, block_ids: list[list[int]]) -> list[torch.Tensor]:
        self.staged_block_ids.append([list(ids) for ids in block_ids])
        return super().stage_block_ids(block_ids)


def _stub_context(windows: tuple[int, ...]) -> BaseCacheContext:
    return cast(BaseCacheContext, _StubCacheContext(windows))


def _paged_layers(fill) -> list[torch.Tensor]:
    return [
        fill(2, _NUM_BLOCKS, _BLOCK_SIZE, _NUM_HEADS, _HEAD_SIZE)
        for _ in range(_NUM_LAYERS)
    ]


def _assert_moved(
    prefill: list[list[torch.Tensor]],
    decode: list[list[torch.Tensor]],
    moved: dict[int, dict[int, int]],
) -> None:
    """Every decode block in ``moved`` holds its prefill block; others are 0."""
    for group, block_map in moved.items():
        for layer in range(_NUM_LAYERS):
            for dst, src in block_map.items():
                assert torch.equal(
                    decode[group][layer][:, dst], prefill[group][layer][:, src]
                )
            untouched = [b for b in range(_NUM_BLOCKS) if b not in block_map]
            assert not decode[group][layer][:, untouched].any()


# ------------------------------------------------------------------ #
#  a new unfull chunk names the one its request read                  #
# ------------------------------------------------------------------ #

_GRID = 4
# Round 1's prompt: two full chunks and an unfull chunk of 8 tokens.
_ROUND_1 = list(range(2 * CHUNK_SIZE + 8))


def _next_round(prompt: list[int], more: int) -> list[int]:
    """``prompt`` grown by ``more`` tokens."""
    return prompt + [1000 + index for index in range(more)]


@pytest.fixture
def server():
    """A server context over a real storage manager with an unfull-chunk L1,
    and a lookup module on it."""
    config = StorageManagerConfig(
        l1_manager_config=L1ManagerConfig(
            memory_config=L1MemoryManagerConfig(
                size_in_bytes=16 * 1024 * 1024, use_lazy=False
            ),
        ),
        eviction_config=EvictionConfig(eviction_policy="LRU"),
        l2_adapter_config=L2AdaptersConfig(adapters=[]),
        unfull_chunk_l1_size_in_bytes=UNFULL_CHUNK_L1_SIZE,
    )
    with mock.patch("lmcache.v1.multiprocess.engine_context.get_event_bus"):
        ctx = MPCacheServerContext(config, chunk_size=CHUNK_SIZE)
    ctx.layout_desc_registry.register(
        MODEL,
        1,
        LAYOUT,
        chunk_size=CHUNK_SIZE,
        hash_algorithm=ctx.hash_algorithm_name,
    )
    yield ctx, LookupModule(ctx)
    ctx.close()


def _store(
    ctx: MPCacheServerContext,
    tokens: list[int],
    end: int,
    request_id: str,
) -> list[ObjectKey]:
    """What a store of ``tokens[:end]`` resolves and writes, less the GPU
    copies. Returns its unfull chunk's keys. Like the connector's store, the
    key carries no grid hint: only the lookup's key does."""
    key = replace(_key(tokens, 0, end, request_id), worker_id=0)
    hasher = ctx.layout_desc_registry.get_token_hasher(MODEL, 1)
    keys = ctx.resolve_obj_keys(key, [0], hasher)[0]
    unfull_keys = ctx.resolve_unfull_chunk_obj_keys(key, [0], hasher)
    reserved, owners = ctx.storage_manager.reserve_write(keys + unfull_keys, LAYOUT)
    ctx.storage_manager.finish_write(list(reserved), owners)
    return unfull_keys


def _read(lookup: LookupModule, tokens: list[int], request_id: str) -> int:
    """A request's lookup on the grid; its locks are released as its
    retrieve does once its copies have run."""
    hit = _lookup(lookup, tokens, len(tokens), request_id, grid=_GRID)
    lookup.free_lookup_locks(_key(tokens, 0, hit, request_id), tp_size=1)
    return hit


def _replaced(unfull_keys: list[ObjectKey]) -> list[object]:
    return [
        key.extra_attributes.get(REPLACES_UNFULL_CHUNK_ATTRIBUTE) for key in unfull_keys
    ]


def _hash_of_round_1_tail() -> bytes:
    hasher = TokenHasher(chunk_size=CHUNK_SIZE)
    return _unfull_keys(hasher, _ROUND_1, len(_ROUND_1))[0].chunk_hash


def test_a_longer_unfull_chunk_names_the_one_its_request_read(server):
    """Round 2 reads round 1's unfull chunk and stores its own, one grid
    step longer: the new keys name the old chunk's hash."""
    ctx, lookup = server
    _store(ctx, _ROUND_1, len(_ROUND_1), "round-1")
    round_2 = _next_round(_ROUND_1, 6)

    assert _read(lookup, round_2, "round-2") == len(_ROUND_1)
    new_keys = _store(ctx, round_2, len(_ROUND_1) + _GRID, "round-2")

    assert _replaced(new_keys) == [_hash_of_round_1_tail()]


def test_an_unfull_chunk_in_a_later_chunk_names_the_one_its_request_read(server):
    """Round 2 fills the chunk round 1's unfull chunk lies in and ends in
    the next one: the old chunk extends no hit any more."""
    ctx, lookup = server
    _store(ctx, _ROUND_1, len(_ROUND_1), "round-1")
    round_2 = _next_round(_ROUND_1, CHUNK_SIZE)

    assert _read(lookup, round_2, "round-2") == len(_ROUND_1)
    new_keys = _store(ctx, round_2, 3 * CHUNK_SIZE + _GRID, "round-2")

    assert _replaced(new_keys) == [_hash_of_round_1_tail()]


def test_the_unfull_chunk_a_request_read_names_nothing(server):
    """Round 2 grows by less than one grid step, so the chunk it stores (or
    retrieves) is the one it read: that one is still the live one."""
    ctx, lookup = server
    _store(ctx, _ROUND_1, len(_ROUND_1), "round-1")
    round_2 = _next_round(_ROUND_1, 3)

    assert _read(lookup, round_2, "round-2") == len(_ROUND_1)
    assert _replaced(_store(ctx, round_2, len(_ROUND_1), "round-2")) == [None]


def test_an_unfull_chunk_off_the_grid_names_nothing(server):
    """An exact unfull chunk (the prompt's own end) is found only by the
    same prompt, so the grid one under it stays for the next round."""
    ctx, lookup = server
    _store(ctx, _ROUND_1, len(_ROUND_1), "round-1")
    round_2 = _next_round(_ROUND_1, 6)

    assert _read(lookup, round_2, "round-2") == len(_ROUND_1)
    assert _replaced(_store(ctx, round_2, len(round_2), "round-2")) == [None]


def test_an_unfull_chunk_names_only_what_its_own_lookup_locked(server):
    """A request whose lookup found no unfull chunk (or that looked up
    nothing) names none, however its tokens extend another request's."""
    ctx, lookup = server
    _store(ctx, _ROUND_1, len(_ROUND_1), "round-1")
    round_2 = _next_round(_ROUND_1, 6)

    assert _lookup(lookup, round_2, 2 * CHUNK_SIZE, "aligned") == 2 * CHUNK_SIZE
    assert _replaced(_store(ctx, round_2, len(_ROUND_1) + _GRID, "aligned")) == [None]
    assert _replaced(_store(ctx, round_2, len(_ROUND_1) + _GRID, "no-lookup")) == [None]


def test_the_commit_payload_keeps_the_replaced_hash(server):
    """The store commits through a host callback whose payload is msgpack:
    the name must reach ``finish_write`` and so the eviction policy."""
    ctx, lookup = server
    _store(ctx, _ROUND_1, len(_ROUND_1), "round-1")
    round_2 = _next_round(_ROUND_1, 6)
    assert _read(lookup, round_2, "round-2") == len(_ROUND_1)
    key = replace(_key(round_2, 0, len(_ROUND_1) + _GRID, "round-2"), worker_id=0)
    hasher = ctx.layout_desc_registry.get_token_hasher(MODEL, 1)
    new_keys = ctx.resolve_unfull_chunk_obj_keys(key, [0], hasher)

    decoded = msgspec.msgpack.Decoder(type=dict[ObjectKey, int]).decode(
        msgspec.msgpack.encode({k: 0 for k in new_keys})
    )

    assert _replaced(list(decoded)) == [_hash_of_round_1_tail()]


@pytest.mark.parametrize(
    "bad_grid",
    ["x", [], None, -1, True, False, 1.5, float("inf"), float("-inf"), {}, [1, 2]],
)
def test_non_integer_unfull_chunk_grid_does_not_hang_or_leak(lookup_module, bad_grid):
    """When a lookup request carries an invalid unfull_chunk_grid hint,
    the lookup should safely ignore the hint (fallback to 0), resolve full-chunk
    hits without error, clean up the prefetch job, and allow locks to be freed."""
    module, storage_manager, hasher = lookup_module
    tokens = list(range(2 * CHUNK_SIZE + 5))
    lookup_tokens = len(tokens)
    _write(storage_manager, _chunk_keys(hasher, tokens, 2), is_temporary=False)

    key = IPCCacheServerKey(
        model_name=MODEL,
        world_size=1,
        worker_id=None,
        token_bytes=pack_token_ids(tokens),
        start=0,
        end=lookup_tokens,
        request_id="bad-grid-test",
        request_configs={"lmcache.hint.unfull_chunk_grid": bad_grid},
    )
    module.lookup(key, tp_size=1)
    # Prefetch status resolves to full chunks (32 tokens) without ValueError
    status = module.query_prefetch_status("bad-grid-test")
    assert status.restorable_hit_tokens == 2 * CHUNK_SIZE

    # The job must be removed from active prefetch jobs immediately
    assert "bad-grid-test" not in module._prefetch_jobs

    # Subsequent queries must return 0 (already consumed), never None (hang)
    assert module.query_prefetch_status("bad-grid-test").restorable_hit_tokens == 0

    # Read locks are recorded on the session and can be freed without error
    session = module._ctx.session_manager.get_or_create("bad-grid-test")
    assert session.prefetch_hit_chunks == 2
    module.free_lookup_locks(key, tp_size=1)


@pytest.mark.parametrize(
    "bad_engine_tokens",
    ["x", [], None, -5, True, False, 1.5, float("inf"), float("-inf"), {}, [1, 2]],
)
def test_non_integer_engine_computed_tokens_does_not_crash(
    lookup_module, bad_engine_tokens
):
    """When a lookup request carries an invalid engine_computed_tokens hint,
    the lookup should safely default to 0 and resolve without crashing or leaking."""
    module, storage_manager, hasher = lookup_module
    tokens = list(range(2 * CHUNK_SIZE + 5))
    lookup_tokens = len(tokens)
    _write(storage_manager, _chunk_keys(hasher, tokens, 2), is_temporary=False)

    key = IPCCacheServerKey(
        model_name=MODEL,
        world_size=1,
        worker_id=None,
        token_bytes=pack_token_ids(tokens),
        start=0,
        end=lookup_tokens,
        request_id="bad-engine-test",
        request_configs={"lmcache.hint.engine_computed_tokens": bad_engine_tokens},
    )
    module.lookup(key, tp_size=1)
    status = module.query_prefetch_status("bad-engine-test")
    assert status.restorable_hit_tokens == 2 * CHUNK_SIZE
    assert "bad-engine-test" not in module._prefetch_jobs
    module.free_lookup_locks(key, tp_size=1)


@pytest.mark.parametrize("bad_configs", ["not_a_mapping", [1, 2], 123])
def test_non_mapping_request_configs_does_not_crash(lookup_module, bad_configs):
    """When request_configs is not a Mapping (e.g. string or list),
    lookup hint parsers should safely treat it as absent."""
    module, storage_manager, hasher = lookup_module
    tokens = list(range(2 * CHUNK_SIZE + 5))
    lookup_tokens = len(tokens)
    _write(storage_manager, _chunk_keys(hasher, tokens, 2), is_temporary=False)

    key = IPCCacheServerKey(
        model_name=MODEL,
        world_size=1,
        worker_id=None,
        token_bytes=pack_token_ids(tokens),
        start=0,
        end=lookup_tokens,
        request_id="bad-configs-test",
        request_configs=bad_configs,
    )
    module.lookup(key, tp_size=1)
    status = module.query_prefetch_status("bad-configs-test")
    assert status.restorable_hit_tokens == 2 * CHUNK_SIZE
    assert "bad-configs-test" not in module._prefetch_jobs
    module.free_lookup_locks(key, tp_size=1)


def test_concurrent_query_and_free_lookup_locks(lookup_module):
    """When query_prefetch_status and free_lookup_locks compete for a job,
    consume_lock ensures exactly-once retrieval from storage_manager and
    neither call hangs or leaks locks."""
    module, storage_manager, hasher = lookup_module
    tokens = list(range(2 * CHUNK_SIZE + 5))
    lookup_tokens = len(tokens)
    _write(storage_manager, _chunk_keys(hasher, tokens, 2), is_temporary=False)

    key = IPCCacheServerKey(
        model_name=MODEL,
        world_size=1,
        worker_id=None,
        token_bytes=pack_token_ids(tokens),
        start=0,
        end=lookup_tokens,
        request_id="race-test",
        request_configs={"lmcache.hint.unfull_chunk_grid": 16},
    )
    module.lookup(key, tp_size=1)
    with module._prefetch_job_lock:
        job = module._prefetch_jobs["race-test"]

    # Verify that multiple calls to _consume_prefetch_result return the cached hit
    res1 = module._consume_prefetch_result(job)
    assert res1 is not None
    assert res1.restorable_hit_tokens == 2 * CHUNK_SIZE
    assert job.consumed
    res2 = module._consume_prefetch_result(job)
    assert res2 == res1

    # free_lookup_locks runs cleanly
    module.free_lookup_locks(key, tp_size=1)


def test_consume_prefetch_result_fallback_when_fold_fails(lookup_module, monkeypatch):
    """If fold_unfold_grouped fails before session.record_prefetch_result,
    the fallback handler must immediately release result.l1_owners so
    L1 read locks are never orphaned even if the client disconnects."""
    module, storage_manager, hasher = lookup_module
    tokens = list(range(2 * CHUNK_SIZE + 5))
    lookup_tokens = len(tokens)
    _write(storage_manager, _chunk_keys(hasher, tokens, 2), is_temporary=False)

    released_keys = []
    original_finish = storage_manager.finish_read

    def _spy_finish(keys, *args, **kwargs):
        released_keys.extend(keys)
        return original_finish(keys, *args, **kwargs)

    monkeypatch.setattr(storage_manager, "finish_read", _spy_finish)

    # First Party
    import lmcache.v1.multiprocess.modules.lookup as lookup_mod

    def _fail_fold(*args, **kwargs):
        raise RuntimeError("simulated fold failure")

    monkeypatch.setattr(lookup_mod, "fold_unfold_grouped", _fail_fold)

    key = IPCCacheServerKey(
        model_name=MODEL,
        world_size=1,
        worker_id=None,
        token_bytes=pack_token_ids(tokens),
        start=0,
        end=lookup_tokens,
        request_id="fold-fail-test",
        request_configs={"lmcache.hint.unfull_chunk_grid": 16},
    )
    module.lookup(key, tp_size=1)
    with pytest.raises(RuntimeError, match="simulated fold failure"):
        module.query_prefetch_status("fold-fail-test")

    # The fallback handler immediately released the L1 read locks
    assert len(released_keys) > 0

    session = module._ctx.session_manager.get_or_create("fold-fail-test")
    assert session.prefetch_hit_chunks == 0
    assert "fold-fail-test" not in module._prefetch_jobs
    # free_lookup_locks runs cleanly without error or double-free
    module.free_lookup_locks(key, tp_size=1)


def test_consume_prefetch_result_fallback_releases_unfull_chunk_owners(
    lookup_module, monkeypatch
):
    """If an exception occurs after _lock_unfull_chunk acquires unfull chunk
    locks (e.g. during event_bus.publish), the fallback handler must release
    both full-chunk and unfull-chunk L1 read locks using finish_lookup_read."""
    module, storage_manager, hasher = lookup_module
    tokens = list(range(CHUNK_SIZE + 5))
    lookup_tokens = len(tokens)
    _write(storage_manager, _chunk_keys(hasher, tokens, 1), is_temporary=False)
    _write(
        storage_manager, _unfull_keys(hasher, tokens, lookup_tokens), is_temporary=True
    )

    released_keys = []
    original_finish = storage_manager.finish_read

    def _spy_finish(keys, *args, **kwargs):
        released_keys.extend(keys)
        return original_finish(keys, *args, **kwargs)

    monkeypatch.setattr(storage_manager, "finish_read", _spy_finish)

    def _fail_publish(event, *args, **kwargs):
        if getattr(event, "event_type", None) == EventType.MP_LOOKUP_PREFETCH_END:
            raise RuntimeError("simulated publish failure")
        return None

    monkeypatch.setattr(module._ctx.event_bus, "publish", _fail_publish)

    key = IPCCacheServerKey(
        model_name=MODEL,
        world_size=1,
        worker_id=None,
        token_bytes=pack_token_ids(tokens),
        start=0,
        end=lookup_tokens,
        request_id="unfull-fail-test",
        request_configs={"lmcache.hint.unfull_chunk_grid": 1},
    )
    module.lookup(key, tp_size=1)
    with pytest.raises(RuntimeError, match="simulated publish failure"):
        module.query_prefetch_status("unfull-fail-test")

    # Both full chunk and unfull chunk locks were released
    assert len(released_keys) >= 2
    session = module._ctx.session_manager.get_or_create("unfull-fail-test")
    assert session.prefetch_hit_chunks == 0
    module.free_lookup_locks(key, tp_size=1)


def test_wait_prefetch_status_returns_cached_hit_when_already_consumed(
    lookup_module, monkeypatch
):
    """When wait_prefetch_status is called on a job where job.consumed is True
    or job.finished.wait returns False because results were already consumed,
    wait_prefetch_status must return the cached hit tokens."""
    module, storage_manager, hasher = lookup_module
    tokens = list(range(2 * CHUNK_SIZE + 5))
    lookup_tokens = len(tokens)
    _write(storage_manager, _chunk_keys(hasher, tokens, 2), is_temporary=False)

    key = IPCCacheServerKey(
        model_name=MODEL,
        world_size=1,
        worker_id=None,
        token_bytes=pack_token_ids(tokens),
        start=0,
        end=lookup_tokens,
        request_id="wait-race-test",
        request_configs={"lmcache.hint.unfull_chunk_grid": 16},
    )
    module.lookup(key, tp_size=1)
    with module._prefetch_job_lock:
        job = module._prefetch_jobs["wait-race-test"]

    # Mark job as consumed and simulate job.finished.wait returning False
    job.consumed = True
    job.consumed_status = PrefetchStatus(restorable_hit_tokens=2 * CHUNK_SIZE)
    monkeypatch.setattr(job.finished, "wait", lambda timeout: False)

    # Calling wait_prefetch_status should return the cached hit tokens instead of None
    assert module.wait_prefetch_status("wait-race-test", timeout=0.1) == 2 * CHUNK_SIZE
    module.free_lookup_locks(key, tp_size=1)


def test_unfull_chunk_grid_candidate_budget_capped(lookup_module, monkeypatch):
    """When grid is very small (e.g. 1) across a large unfull tail,
    the candidate boundaries probed must be capped at 32."""
    module, _storage_manager, _ = lookup_module
    layout_64 = MemoryLayoutDesc(shapes=[torch.Size([64, 1, 8])], dtypes=[torch.uint8])
    module._ctx.layout_desc_registry.register("model-64", 1, layout_64, 64, "sha256")
    registration = module._ctx.layout_desc_registry.get_registration("model-64", 1)
    assert registration is not None

    l1_unfull_probes = []
    original_submit = module._ctx.storage_manager.submit_prefetch_task

    def _spy_submit(spec, external_request_id):
        if spec.allowed_l2_memory_tags == frozenset():
            l1_unfull_probes.append(spec)
        return original_submit(spec, external_request_id=external_request_id)

    monkeypatch.setattr(
        module._ctx.storage_manager, "submit_prefetch_task", _spy_submit
    )

    # 64-token chunk + 100 extra tokens creates an unfull chunk spanning tokens 64..127.
    # With grid=1, range(127, 64, -1) would produce 63 candidates.
    tokens = list(range(64 + 100))
    key = IPCCacheServerKey(
        model_name="model-64",
        world_size=1,
        worker_id=None,
        token_bytes=pack_token_ids(tokens),
        start=0,
        end=len(tokens),
        request_id="cap-test",
        request_configs={"lmcache.hint.unfull_chunk_grid": 1},
    )
    _boundary, probes, _owners = module._lock_unfull_chunk(
        key, hit_chunks=1, registration=registration
    )
    # The grid generated 63 candidates (> 32); capping limits probes to exactly 32
    assert probes == 32
    assert len(l1_unfull_probes) == 32
    module.free_lookup_locks(key, tp_size=1)


def test_unfull_chunk_lock_exception_does_not_leak_or_hang(lookup_module, monkeypatch):
    """If _lock_unfull_chunk raises an unexpected exception, the lookup
    should log a warning, preserve full-chunk hits, pop the prefetch job,
    and record session locks so they can be freed."""
    module, storage_manager, hasher = lookup_module
    tokens = list(range(2 * CHUNK_SIZE + 5))
    lookup_tokens = len(tokens)
    _write(storage_manager, _chunk_keys(hasher, tokens, 2), is_temporary=False)

    def _raise(*args, **kwargs):
        raise RuntimeError("simulated unfull chunk lock failure")

    monkeypatch.setattr(module, "_lock_unfull_chunk", _raise)

    key = IPCCacheServerKey(
        model_name=MODEL,
        world_size=1,
        worker_id=None,
        token_bytes=pack_token_ids(tokens),
        start=0,
        end=lookup_tokens,
        request_id="exc-test",
        request_configs={"lmcache.hint.unfull_chunk_grid": 16},
    )
    module.lookup(key, tp_size=1)
    status = module.query_prefetch_status("exc-test")
    # Returns the full-chunk hit count
    assert status.restorable_hit_tokens == 2 * CHUNK_SIZE
    # Job was popped
    assert "exc-test" not in module._prefetch_jobs
    # Session recorded the 2 hit chunks
    session = module._ctx.session_manager.get_or_create("exc-test")
    assert session.prefetch_hit_chunks == 2
    # free_lookup_locks frees the locks cleanly
    module.free_lookup_locks(key, tp_size=1)


@pytest.mark.parametrize(
    "first,second", [("query", "query"), ("query", "free"), ("free", "query")]
)
def test_overlapping_consumers_keep_one_shot_result_and_release_real_l1(
    lookup_module, monkeypatch, first, second
):
    # Standard
    import sys
    import threading

    module, storage_manager, hasher = lookup_module
    tokens = list(range(2 * CHUNK_SIZE))
    _write(storage_manager, _chunk_keys(hasher, tokens, 2), is_temporary=True)
    key = _key(tokens, 0, len(tokens), "overlap")
    entered, release, second_captured_job = (
        threading.Event(),
        threading.Event(),
        threading.Event(),
    )
    original_query = storage_manager.query_prefetch_status
    calls, results, errors = [], {}, []

    def hold_completed_result(handle):
        calls.append(handle)
        if len(calls) != 1:
            return original_query(handle)
        deadline = time.monotonic() + 5
        result = original_query(handle)
        while result is None and time.monotonic() < deadline:
            time.sleep(0.01)
            result = original_query(handle)
        assert result is not None
        entered.set()
        assert release.wait(5)
        return result

    monkeypatch.setattr(storage_manager, "query_prefetch_status", hold_completed_result)
    module.lookup(key, tp_size=1)

    def invoke(label, operation):
        def observe(frame, event, arg):
            # Observe entry only: the actual job/lock and handler stay unchanged.
            # This prevents releasing the first consumer before the second has
            # obtained the same live job through its public handler.
            if event == "call" and frame.f_code.co_name == "_consume_prefetch_result":
                second_captured_job.set()

        try:
            if label == "second":
                sys.setprofile(observe)
            if operation == "query":
                results[label] = module.query_prefetch_status(
                    key.request_id
                ).restorable_hit_tokens
            else:
                results[label] = module.free_lookup_locks(key, tp_size=1)
        except BaseException as error:
            errors.append(error)
        finally:
            sys.setprofile(None)

    one = threading.Thread(target=invoke, args=("first", first))
    two = threading.Thread(target=invoke, args=("second", second))
    try:
        one.start()
        assert entered.wait(5)
        two.start()
        assert second_captured_job.wait(5)
        # Give an incorrectly unlocked consumer time to finish while the first
        # holds the real one-shot result; the correct consumer remains blocked.
        two.join(0.1)
    finally:
        release.set()
        one.join(5)
        if two.ident is not None:
            two.join(5)
    assert not one.is_alive() and not two.is_alive()
    assert not errors
    assert len(calls) == 1
    for label, operation in [("first", first), ("second", second)]:
        assert results[label] == (len(tokens) if operation == "query" else None)
    monkeypatch.setattr(storage_manager, "query_prefetch_status", original_query)
    if first == second == "query":
        module.free_lookup_locks(key, tp_size=1)
    # Real temporary L1 objects disappear after their final lookup lock releases.
    assert _lookup(module, tokens, len(tokens), request_id="after-release") == 0
