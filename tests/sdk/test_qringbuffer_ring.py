# SPDX-License-Identifier: Apache-2.0
"""Unit tests for the paged-Q ring buffer's block accounting and scatter.
Covers QRingBuffer's allocator invariants, scatter semantics, attention
layer selection, and the ring-state reports SDK transfers rely on.
"""

# Standard
from types import SimpleNamespace
from unittest.mock import MagicMock

# Third Party
import pytest
import torch

# First Party
from lmcache.integration.vllm.experimental.qringbuffer import (
    QRingBuffer,
    QRingBufferAdapter,
    QRingBufferCapture,
    attention_layer_names_from_vllm,
    get_tensor,
)

BLOCK_SIZE = 8
HIDDEN_DIM = 16


def _ring(
    num_layers: int = 2, num_blocks: int = 4, dtype: torch.dtype = torch.float32
) -> QRingBuffer:
    """A small CPU ring: 2 layers x 4 blocks x 8 tokens x 16 features."""
    return QRingBuffer(
        num_layers=num_layers,
        num_blocks=num_blocks,
        block_size=BLOCK_SIZE,
        hidden_dim=HIDDEN_DIM,
        dtype=dtype,
        device=torch.device("cpu"),
    )


def test_allocate_zero_returns_empty_without_consuming() -> None:
    """Check that a zero-length allocation returns an empty list and does not
    reduce the free count."""
    ring = _ring()

    assert ring.allocate(0) == []
    assert ring.num_free_blocks() == 4


def test_allocate_debits_distinct_blocks() -> None:
    """Check that allocated ids are distinct, in range, and reducing free
    count."""
    ring = _ring()

    first = ring.allocate(3)

    assert first is not None
    assert len(set(first)) == 3
    assert all(0 <= b < 4 for b in first)
    assert ring.num_free_blocks() == 1
    assert set(ring.allocate(1) or []).isdisjoint(first)


def test_allocate_beyond_capacity_leaves_free_list_intact() -> None:
    """Check that if the request exceeds the number of free blocks,
    None is returned and the free list is unchanged."""
    ring = _ring()

    assert ring.allocate(5) is None
    assert ring.num_free_blocks() == 4
    assert ring.allocate(4) is not None  # capacity was not consumed


def test_free_drops_double_and_out_of_range_frees() -> None:
    """Check that freeing a block that is already free or does not exist is
    logged and dropped."""
    ring = _ring()
    blocks = ring.allocate(2)
    assert blocks is not None
    ring.free(blocks)

    ring.free([blocks[0]])  # one id, it's already free
    ring.free([99])  # id out of range
    ring.free(blocks)  # both ids free
    assert ring.num_free_blocks() == 4


def test_scatter_writes_only_valid_slots() -> None:
    """Checks that the ring's scatter method writes only to the slots that are
    not -1."""
    ring = _ring()
    ring.tensors["lmcache_q_layer_0"].zero_()
    query = torch.arange(3 * HIDDEN_DIM, dtype=torch.float32).reshape(
        3, 2, HIDDEN_DIM // 2
    )
    slots = torch.tensor([0, -1, BLOCK_SIZE + 2], dtype=torch.int64)
    ring.scatter(0, query, slots)
    layer = ring.tensors["lmcache_q_layer_0"]
    assert torch.equal(layer[0, 0], query[0].reshape(-1))
    assert torch.equal(layer[1, 2], query[2].reshape(-1))
    assert layer[0, 1].abs().sum() == 0  # the dropped row wrote nothing


def test_scatter_all_dropped_leaves_ring_untouched() -> None:
    """An all -1 mapping returns early without touching the ring."""
    ring = _ring()
    ring.tensors["lmcache_q_layer_0"].zero_()
    before = ring.tensors["lmcache_q_layer_0"].clone()
    ring.scatter(0, torch.ones(2, HIDDEN_DIM), torch.tensor([-1, -1]))
    assert torch.equal(ring.tensors["lmcache_q_layer_0"], before)


def test_scatter_width_mismatch_raises() -> None:
    """Check that for query tensors that flatten to a width different
    from the ring's hidden_dim, a ValueError is raised."""
    ring = _ring()
    query = torch.ones(2, 4, HIDDEN_DIM)  # flattens to 4 * 16
    with pytest.raises(ValueError, match="flattens to width"):
        ring.scatter(0, query, torch.tensor([0, 1]))


def test_scatter_casts_query_dtype_to_ring_dtype() -> None:
    """Check that the ring's scatter method casts the query tensor to the
    ring's dtype before writing. See QRingBuffer.scatter."""
    ring = _ring(num_layers=1, num_blocks=1, dtype=torch.bfloat16)
    query = torch.full((1, HIDDEN_DIM), 0.5, dtype=torch.float32)

    ring.scatter(0, query, torch.tensor([0]))

    stored = ring.tensors["lmcache_q_layer_0"][0, 0]
    assert stored.dtype == torch.bfloat16
    assert torch.allclose(stored.float(), query[0], atol=1e-2)


def test_scatter_accepts_flat_and_head_shaped_query() -> None:
    """Check that both [T, hidden] and [T, heads, head_size] shaped query
    tensors are accepted by the ring's scatter."""
    ring = _ring()
    flat = torch.ones(1, HIDDEN_DIM)
    shaped = torch.ones(1, 2, HIDDEN_DIM // 2)

    ring.scatter(0, flat, torch.tensor([0]))
    ring.scatter(0, shaped, torch.tensor([1]))

    layer = ring.tensors["lmcache_q_layer_0"]
    assert torch.equal(layer[0, 0], layer[0, 1])


def test_get_tensor_prefers_the_first_matching_name() -> None:
    """Checks that kv_transfer_utils.py in vLLM uses the known query tensor
    names, which is leveraged by get_tensor to find the matching tensor."""
    q, query = torch.zeros(1), torch.ones(1)

    assert get_tensor({"q": q, "query": query}, ["q", "query"]) is q
    assert get_tensor({"query": query}, ["q", "query"]) is query
    assert get_tensor({"k": q}, ["q", "query"]) is None


def _attention_spec() -> object:
    """Build an attention spec for layer selection across vLLM versions."""
    kv_iface = pytest.importorskip("vllm.v1.kv_cache_interface")
    spec_cls = getattr(kv_iface, "FullAttentionSpec", kv_iface.AttentionSpec)
    return spec_cls(block_size=16, num_kv_heads=8, head_size=64, dtype=torch.bfloat16)


def _caches(*names: str) -> dict[str, torch.Tensor]:
    """Registers a fake kv_caches dict for testing
    attention_layer_names_from_vllm()."""
    return {name: torch.zeros(1) for name in names}


@pytest.mark.parametrize("config", [None, SimpleNamespace(kv_cache_groups=[])])
def test_layer_names_fall_back_to_kv_cache_order(config) -> None:
    """Check that if the vLLM config has no groups, the layer names are
    taken from the kv_caches dict in order."""
    caches = _caches("layer.2", "layer.0", "layer.1")

    assert attention_layer_names_from_vllm(config, caches) == list(caches)


def test_only_the_first_full_attention_group_is_selected() -> None:
    """Check that a hybrid model's other groups (here an unknown spec) are
    skipped, and only the first full-attention group's layers are returned,
    in kv_caches order."""
    config = SimpleNamespace(
        kv_cache_groups=[
            SimpleNamespace(layer_names=["layer.3"], kv_cache_spec=object()),
            SimpleNamespace(
                layer_names=["layer.2", "layer.0"], kv_cache_spec=_attention_spec()
            ),
            SimpleNamespace(layer_names=["layer.1"], kv_cache_spec=_attention_spec()),
        ]
    )
    caches = _caches("layer.0", "layer.1", "layer.2", "layer.3")

    # assert attention_layer_names_from_vllm(config, caches) == ["layer.0", "layer.2"]
    # config.kv_cache_groups[1:] = []
    # assert attention_layer_names_from_vllm(config, caches) == []
    with pytest.raises(ValueError, match="found 2"):
        attention_layer_names_from_vllm(config, caches)

    config.kv_cache_groups.pop()
    assert attention_layer_names_from_vllm(config, caches) == ["layer.0", "layer.2"]

    config.kv_cache_groups.pop()
    assert attention_layer_names_from_vllm(config, caches) == []


def test_manager_config_selection_skips_empty_and_non_full_attention_groups() -> None:
    """Post-#61452 KVCacheGroup selection reads ManagerConfig and skips empty
    pipeline-projected groups as well as non-full-attention managers."""

    class FullAttentionManager:
        pass

    class SlidingWindowManager:
        pass

    config = SimpleNamespace(
        kv_cache_groups=[
            SimpleNamespace(
                layer_names=[],
                kv_cache_specs={},
                block_size=16,
                manager_config=SimpleNamespace(manager_cls=FullAttentionManager),
            ),
            SimpleNamespace(
                layer_names=["layer.3"],
                kv_cache_specs={"layer.3": object()},
                block_size=16,
                manager_config=SimpleNamespace(manager_cls=SlidingWindowManager),
            ),
            SimpleNamespace(
                layer_names=["layer.2", "layer.0"],
                kv_cache_specs={"layer.2": object(), "layer.0": object()},
                block_size=32,
                manager_config=SimpleNamespace(manager_cls=FullAttentionManager),
            ),
        ]
    )
    caches = _caches("layer.0", "layer.2", "layer.3")

    assert attention_layer_names_from_vllm(config, caches) == ["layer.0", "layer.2"]


def test_setup_q_ring_reads_block_size_from_modern_kv_cache_group() -> None:
    """setup_q_ring reads group.block_size on post-#61452 KVCacheGroup objects
    that no longer carry kv_cache_spec."""

    class FullAttentionManager:
        pass

    class SlidingWindowManager:
        pass

    kv_cache_config = SimpleNamespace(
        kv_cache_groups=[
            SimpleNamespace(
                layer_names=["layer.0"],
                kv_cache_specs={"layer.0": object()},
                block_size=16,
                manager_config=SimpleNamespace(manager_cls=SlidingWindowManager),
            ),
            SimpleNamespace(
                layer_names=["layer.1"],
                kv_cache_specs={"layer.1": object()},
                block_size=32,
                manager_config=SimpleNamespace(manager_cls=FullAttentionManager),
            ),
        ]
    )
    extra_config = {"lmcache.mp.q.ring_depth": 2}
    vllm_config = SimpleNamespace(
        cache_config=SimpleNamespace(block_size=16),
        model_config=SimpleNamespace(
            get_num_attention_heads=lambda parallel: 4,
            get_head_size=lambda: 64,
            dtype=torch.bfloat16,
        ),
        parallel_config=SimpleNamespace(),
        scheduler_config=SimpleNamespace(max_num_batched_tokens=64),
        kv_transfer_config=SimpleNamespace(
            get_from_extra_config=lambda key, default=None: extra_config.get(
                key, default
            )
        ),
    )
    q_ring_adapter = MagicMock()
    capture = QRingBufferCapture(MagicMock(), q_ring_adapter)

    capture.setup_q_ring(
        _caches("layer.0", "layer.1"),
        kv_cache_config,  # type: ignore[arg-type]
        vllm_config,  # type: ignore[arg-type]
    )

    assert capture.q_engine_group_idx == 1
    assert capture.q_layer_index == {"layer.1": 0}
    q_ring_adapter.register_q_ring.assert_called_once()
    kwargs = q_ring_adapter.register_q_ring.call_args.kwargs
    assert kwargs["block_size"] == 32
    assert kwargs["num_ring_blocks"] == 4


# Ring-state reports


def test_allocate_and_free_mark_the_ring_changed() -> None:
    ring = _ring()
    ring.dirty = False

    ring.allocate(0)
    assert not ring.dirty
    blocks = ring.allocate(2)
    assert ring.dirty and blocks is not None
    assert ring.used_block_ids() == sorted(blocks)

    ring.dirty = False
    ring.free(blocks)
    assert ring.dirty
    assert ring.used_block_ids() == []


def _reporting_adapter() -> tuple[QRingBufferAdapter, MagicMock]:
    worker = SimpleNamespace(req_client=MagicMock(), instance_id=11, worker_id=1)
    adapter = QRingBufferAdapter(worker, "m##query")  # type: ignore[arg-type]
    adapter.q_ring = _ring()
    return adapter, worker.req_client


def test_publish_reports_only_steps_that_changed_the_ring() -> None:
    adapter, client = _reporting_adapter()
    assert adapter.q_ring is not None

    adapter.publish_state()  # initial state
    adapter.publish_state()  # nothing changed
    taken = adapter.q_ring.allocate(1)
    adapter.publish_state()

    reports = [c.args for c in client.report_q_ring_state.call_args_list]
    assert reports == [(11, 1, [], 0), (11, 1, taken, 1)]


def test_only_allocations_count_toward_num_alloc() -> None:
    """Frees only add to the blocks an SDK may use, so they leave the count;
    an empty allocation takes nothing."""
    adapter, client = _reporting_adapter()
    ring = adapter.q_ring
    assert ring is not None

    blocks = ring.allocate(2)
    ring.allocate(0)
    assert blocks is not None and ring.num_alloc == 1
    adapter.publish_state()
    ring.free(blocks)
    adapter.publish_state()

    reports = [c.args for c in client.report_q_ring_state.call_args_list]
    assert [(r[2], r[3]) for r in reports] == [(sorted(blocks), 1), ([], 1)]


def test_publish_without_a_ring_is_a_no_op() -> None:
    adapter, client = _reporting_adapter()
    adapter.q_ring = None
    adapter.publish_state()
    client.report_q_ring_state.assert_not_called()


def test_batched_submit_qstore_requests_event_none_frees_ring_blocks() -> None:
    """When event is None (e.g. unhealthy adapter), completed store ring blocks
    must be returned to the ring instead of leaking."""
    adapter, _ = _reporting_adapter()
    ring = adapter.q_ring
    assert ring is not None

    capture = QRingBufferCapture(adapter._adapter, adapter)
    blocks = ring.allocate(2)
    assert blocks is not None
    assert ring.num_free_blocks() == 2

    capture.q_step_state = SimpleNamespace(
        stores=[SimpleNamespace(ring_block_ids=blocks)]
    )  # type: ignore[assignment]
    capture.q_step_disabled = True

    capture.batched_submit_qstore_requests(event=None)

    assert capture.q_step_state is None
    assert capture.q_step_disabled is False
    assert ring.num_free_blocks() == 4


def test_batched_submit_qstore_requests_event_none_multi_store_reuse() -> None:
    """Multiple completed stores must return only their own blocks on event=None,
    leaving unrelated live allocations intact, allowing reuse, and avoiding
    double-free on a subsequent call with no step state."""
    adapter, _ = _reporting_adapter()
    ring = adapter.q_ring
    assert ring is not None

    capture = QRingBufferCapture(adapter._adapter, adapter)
    store1_blocks = ring.allocate(1)
    live_blocks = ring.allocate(1)
    store2_blocks = ring.allocate(2)
    assert store1_blocks is not None
    assert live_blocks is not None
    assert store2_blocks is not None
    assert ring.num_free_blocks() == 0

    capture.q_step_state = SimpleNamespace(
        stores=[
            SimpleNamespace(ring_block_ids=store1_blocks),
            SimpleNamespace(ring_block_ids=store2_blocks),
        ]
    )  # type: ignore[assignment]
    capture.q_step_disabled = True

    capture.batched_submit_qstore_requests(event=None)

    assert capture.q_step_state is None
    assert capture.q_step_disabled is False
    # Only the 3 completed store blocks are returned; live_blocks stays allocated.
    assert ring.num_free_blocks() == 3

    # Returned blocks can be reallocated without touching live_blocks.
    reused = ring.allocate(3)
    assert reused is not None
    assert set(reused) == set(store1_blocks) | set(store2_blocks)
    assert set(reused).isdisjoint(set(live_blocks))
    assert ring.num_free_blocks() == 0

    # A follow-up submission with no step state is a no-op (no double-free).
    capture.batched_submit_qstore_requests(event=None)
    assert ring.num_free_blocks() == 0
